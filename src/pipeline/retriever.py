"""
Hybrid search retriever for the glm-ocr pipeline.

:func:`search` is the single public entry point.  It accepts a list of natural-
language query strings, embeds them with the same Qwen3-Embedding-0.6B model
used during indexing, runs both **semantic** (vector cosine) and **keyword**
(PostgreSQL full-text) searches against the ``paragraphs`` table in Supabase,
and fuses the two ranked lists per query using **Reciprocal Rank Fusion (RRF)**.
Results from multiple queries are merged and deduplicated by ``(doc_name,
section_idx, paragraph_idx)``, then the top ``top_k`` are returned.

Intended for use as a tool callable by an LLM agent::

    from src.pipeline.retriever import search, SearchResult

    results: list[SearchResult] = search(
        queries=["青铜鼎 西周", "ritual bronze vessel Western Zhou"],
        language="zh",
        top_k=5,
    )
    for r in results:
        print(r.doc_name, r.page_idx, r.text)

Language parameter
------------------
``"zh"``
    FTS against ``zh_fts`` (``'simple'`` dictionary).
    ``text`` field in results is populated from ``zh_text``.
``"en"``
    FTS against ``en_fts`` (``'english'`` dictionary).
    ``text`` field in results is populated from ``en_text``.
``"both"`` (default)
    FTS against both ``zh_fts`` AND ``en_fts`` (results are the union).
    ``text`` field is ``full_text``.

Semantic search always uses the shared ``embedding`` column regardless of
language, because the Qwen3 model is multilingual.

Environment variables
---------------------
* ``SUPABASE_URL``              — Supabase project URL
* ``SUPABASE_PUBLISHABLE_KEY``  — anon / publishable key

RPC functions required
----------------------
Run ``supabase/migrations/002_search_functions.sql`` in the Supabase SQL Editor
once before using this module.
"""

from __future__ import annotations

import logging
import os
from typing import Literal

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, Field

load_dotenv(find_dotenv(), override=True)

logger = logging.getLogger(__name__)

# Number of candidates fetched per search arm (semantic OR keyword) per query
# before RRF fusion.  Larger values improve recall at the cost of latency.
_CANDIDATES_PER_ARM: int = 20

# RRF constant — 60 is the standard value from the original paper.
_RRF_K: int = 60

Language = Literal["zh", "en", "both"]


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


class SearchResult(BaseModel):
    """A single retrieval result, suitable for returning to an LLM tool call.

    The ``text`` field is populated according to the ``language`` parameter
    passed to :func:`search`:

    * ``"zh"``   → ``zh_text``
    * ``"en"``   → ``en_text``
    * ``"both"`` → ``full_text`` (bilingual)
    """

    doc_name: str = Field(description="Document name (PDF stem without extension)")
    section_idx: int = Field(description="0-based section index within the document")
    paragraph_idx: int = Field(description="0-based paragraph index within the section")
    page_idx: int = Field(description="0-based page index within the document")
    text: str = Field(description="Paragraph text in the requested language")
    zh_text: str = Field(description="Chinese text of the paragraph (may be empty)")
    en_text: str = Field(description="English text of the paragraph (may be empty)")
    score: float = Field(description="RRF fusion score (higher = more relevant)")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def search(
    queries: list[str],
    language: Language = "both",
    top_k: int = 10,
) -> list[SearchResult]:
    """Hybrid search over the indexed paragraph corpus.

    For each query string the function:

    1. Embeds the query with Qwen3-Embedding-0.6B (``prompt_name="query"``).
    2. Runs semantic (vector) search via the ``match_paragraphs_any`` RPC.
    3. Runs keyword (FTS) search via ``text_search()`` on the appropriate
       ``*_fts`` column(s) depending on ``language``.
    4. Fuses the two ranked lists with RRF (k=60).

    Results from all queries are merged, deduplicated by
    ``(doc_name, section_idx, paragraph_idx)``, and the top ``top_k`` entries
    by RRF score are returned.

    Args:
        queries: One or more natural-language query strings.  Must not be empty.
        language: Which language index to search.  ``"zh"`` uses the Chinese FTS
                  index; ``"en"`` uses the English FTS index; ``"both"`` (default)
                  searches both and takes the union.
        top_k: Maximum number of results to return.

    Returns:
        List of :class:`SearchResult` objects ordered by descending relevance
        score, length at most ``top_k``.

    Raises:
        ValueError: If ``queries`` is empty or ``top_k < 1``.
        RuntimeError: If Supabase environment variables are missing.
    """
    if not queries:
        raise ValueError("`queries` must not be empty.")
    if top_k < 1:
        raise ValueError("`top_k` must be at least 1.")

    client = _get_supabase_client()
    embedder = _get_text_embedder()

    # Embed all queries in one batch (prompt_name="query" for retrieval context)
    query_vectors = _embed_queries(embedder, queries)

    # Accumulate per-row RRF scores across all queries
    # key: (doc_name, section_idx, paragraph_idx)
    accumulated: dict[tuple, dict] = {}

    for query_text, query_vec in zip(queries, query_vectors):
        logger.debug("[retriever] processing query: %r", query_text[:80])

        # --- Semantic arm ---
        sem_rows = _semantic_search(client, query_vec, _CANDIDATES_PER_ARM)

        # --- Keyword arm(s) ---
        kw_rows = _keyword_search(client, query_text, language, _CANDIDATES_PER_ARM)

        # --- RRF fusion for this query ---
        _rrf_merge(sem_rows, kw_rows, accumulated, language)

    # Sort all accumulated results by score descending, take top_k
    sorted_items = sorted(accumulated.values(), key=lambda d: d["score"], reverse=True)[
        :top_k
    ]

    return [_row_to_result(item, language) for item in sorted_items]


# ---------------------------------------------------------------------------
# Lazy singletons (avoid re-loading models on every call)
# ---------------------------------------------------------------------------

_supabase_client = None
_text_embedder = None


def _get_supabase_client():
    global _supabase_client
    if _supabase_client is None:
        url = os.getenv("SUPABASE_URL")
        key = os.getenv("SUPABASE_PUBLISHABLE_KEY")
        if not url:
            raise RuntimeError("SUPABASE_URL environment variable is not set.")
        if not key:
            raise RuntimeError(
                "SUPABASE_PUBLISHABLE_KEY environment variable is not set."
            )
        from supabase import create_client

        _supabase_client = create_client(url, key)
        logger.info("[retriever] Supabase client initialised.")
    return _supabase_client


def _get_text_embedder():
    global _text_embedder
    if _text_embedder is None:
        from .embedder import TextEmbedder

        _text_embedder = TextEmbedder()
        logger.info("[retriever] TextEmbedder initialised.")
    return _text_embedder


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _embed_queries(embedder, queries: list[str]) -> list[list[float]]:
    """Embed query strings with the *query* prompt (not the document prompt)."""
    model = embedder._load()
    import numpy as np

    vecs = model.encode(
        queries,
        prompt_name="query",
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [v.tolist() for v in vecs]


def _semantic_search(
    client,
    query_vec: list[float],
    limit: int,
) -> list[dict]:
    """Call the match_paragraphs_any RPC and return raw row dicts.

    Requires ``supabase/migrations/002_search_functions.sql`` to have been run
    in the Supabase SQL Editor.  If the function is missing a clear error is
    logged and an empty list is returned so FTS results are still usable.
    """
    try:
        response = client.rpc(
            "match_paragraphs_any",
            {"query_embedding": query_vec, "match_count": limit},
        ).execute()
        return response.data or []
    except Exception as exc:
        msg = str(exc)
        if "PGRST202" in msg or "match_paragraphs_any" in msg:
            logger.error(
                "[retriever] match_paragraphs_any RPC not found. "
                "Run supabase/migrations/002_search_functions.sql in the "
                "Supabase SQL Editor and reload the schema cache."
            )
        else:
            logger.warning("[retriever] semantic search failed: %s", exc)
        return []


def _keyword_search(
    client,
    query_text: str,
    language: Language,
    limit: int,
) -> list[dict]:
    """Run FTS search on the appropriate tsvector column(s).

    For ``language="both"``, searches zh_fts and en_fts separately and merges
    by ``id``, keeping each row once (deduped by primary key).
    """
    cols = "id,doc_name,section_idx,paragraph_idx,page_idx,zh_text,en_text,full_text"

    def _fts(fts_col: str, ts_query: str) -> list[dict]:
        try:
            # .wfts() maps to PostgREST's websearch_to_tsquery(), which
            # accepts natural-language phrases like "what is Porcelain".
            # .fts() uses plain to_tsquery() and requires pre-tokenised
            # tsquery syntax (word1 & word2), which breaks on sentences.
            resp = (
                client.table("paragraphs")
                .select(cols)
                .wfts(fts_col, ts_query)
                .limit(limit)
                .execute()
            )
            return resp.data or []
        except Exception as exc:
            logger.warning("[retriever] FTS on %s failed: %s", fts_col, exc)
            return []

    if language == "zh":
        return _fts("zh_fts", query_text)
    if language == "en":
        return _fts("en_fts", query_text)

    # "both": union by id, preserving order (zh results first)
    zh_rows = _fts("zh_fts", query_text)
    en_rows = _fts("en_fts", query_text)
    seen: set[int] = {r["id"] for r in zh_rows}
    combined = list(zh_rows)
    for r in en_rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            combined.append(r)
    return combined[:limit]


def _row_key(row: dict) -> tuple:
    return (row["doc_name"], row["section_idx"], row["paragraph_idx"])


def _rrf_merge(
    sem_rows: list[dict],
    kw_rows: list[dict],
    accumulated: dict[tuple, dict],
    language: Language,
) -> None:
    """Apply RRF scores from one (semantic, keyword) pair into ``accumulated``.

    RRF score contribution = 1 / (k + rank),  rank is 1-based.
    Rows appearing in both arms get contributions from both.
    Scores from multiple queries are summed.
    """

    def _add(rows: list[dict], start_rank: int = 1) -> None:
        for rank_offset, row in enumerate(rows):
            key = _row_key(row)
            rrf_score = 1.0 / (_RRF_K + start_rank + rank_offset)
            if key not in accumulated:
                accumulated[key] = {**row, "score": 0.0}
            accumulated[key]["score"] += rrf_score

    _add(sem_rows)
    _add(kw_rows)


def _row_to_result(row: dict, language: Language) -> SearchResult:
    """Convert a raw DB row dict (with accumulated score) to a SearchResult."""
    if language == "zh":
        text = row.get("zh_text", "")
    elif language == "en":
        text = row.get("en_text", "")
    else:
        text = row.get("full_text", "")

    return SearchResult(
        doc_name=row["doc_name"],
        section_idx=row["section_idx"],
        paragraph_idx=row["paragraph_idx"],
        page_idx=row["page_idx"],
        text=text,
        zh_text=row.get("zh_text", ""),
        en_text=row.get("en_text", ""),
        score=row["score"],
    )

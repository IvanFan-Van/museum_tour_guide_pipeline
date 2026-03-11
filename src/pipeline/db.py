"""
Supabase persistence layer for the glm-ocr pipeline.

:class:`SupabaseStore` wraps the ``supabase-py`` REST client and provides
bulk-upsert methods for the three tables defined in
``supabase/migrations/001_init.sql``:

* ``sections``   — one row per :class:`~document.Section`
* ``paragraphs`` — one row per :class:`~document.Paragraph`
* ``images``     — one row per :class:`~image_extractor.ImageChunk`

The schema must be created manually by running the SQL migration in the
Supabase dashboard before using this class.

Environment variables (read automatically if not passed explicitly):

* ``SUPABASE_URL``              — project URL, e.g. ``https://xyz.supabase.co``
* ``SUPABASE_PUBLISHABLE_KEY``  — anon / publishable key
"""

from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Maximum number of rows sent in a single REST request.  Supabase's default
# request-body limit is 2 MB; 100 rows with a 1024-dim float vector is
# roughly 400 KB, safely under that limit.
_CHUNK_SIZE = 100

# Image rows carry a base64-encoded JPEG/PNG blob (up to ~300 KB each) on top
# of the 768-dim embedding.  A chunk of 100 images can easily exceed 10 MB and
# trigger Supabase's statement timeout.  Use a much smaller chunk size so each
# request stays well under both the 2 MB body limit and the DB timeout.
_IMAGE_CHUNK_SIZE = 5


class SupabaseStoreError(RuntimeError):
    """Raised when a Supabase upsert operation fails."""


class SupabaseStore:
    """
    Thin wrapper around the ``supabase-py`` REST client.

    Provides bulk-upsert methods that serialise embeddings as plain Python
    float lists (``pgvector`` accepts JSON arrays over the REST API) and
    image bytes as base64-encoded strings.

    Args:
        url: Supabase project URL.  Defaults to the ``SUPABASE_URL``
             environment variable.
        key: Supabase anon/publishable key.  Defaults to the
             ``SUPABASE_PUBLISHABLE_KEY`` environment variable.

    Raises:
        EnvironmentError: If ``url`` or ``key`` cannot be resolved.

    Example::

        store = SupabaseStore()          # reads from environment
        store.upsert_sections([{
            "doc_name": "catalogue_2024",
            "section_idx": 0,
            "page_idx": 0,
            "title": "青铜鼎",
            "language": "bilingual",
            "zh_text": "此器为青铜鼎。",
            "en_text": "This is a bronze ding.",
            "full_text": "此器为青铜鼎。\\nThis is a bronze ding.",
            "embedding": [0.01, 0.02, ...],   # len 1024
        }])
    """

    def __init__(
        self,
        url: str | None = None,
        key: str | None = None,
    ) -> None:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(), override=True)

        resolved_url = url or os.getenv("SUPABASE_URL")
        resolved_key = key or os.getenv("SUPABASE_PUBLISHABLE_KEY")

        if not resolved_url:
            raise EnvironmentError(
                "Supabase URL not provided and SUPABASE_URL environment variable is not set."
            )
        if not resolved_key:
            raise EnvironmentError(
                "Supabase key not provided and SUPABASE_PUBLISHABLE_KEY environment variable is not set."
            )

        from supabase import create_client

        self._client = create_client(resolved_url, resolved_key)
        logger.info("[SupabaseStore] connected to %s", resolved_url)

    # ------------------------------------------------------------------
    # Public upsert API
    # ------------------------------------------------------------------

    def upsert_sections(self, rows: list[dict[str, Any]]) -> None:
        """Upsert a list of section rows.

        Conflict resolution key: ``(doc_name, section_idx)``.

        Args:
            rows: Each dict must contain at minimum ``doc_name`` and
                  ``section_idx``.  See module docstring for full schema.
        """
        self._bulk_upsert("sections", rows, on_conflict="doc_name,section_idx")

    def upsert_paragraphs(self, rows: list[dict[str, Any]]) -> None:
        """Upsert a list of paragraph rows.

        Conflict resolution key: ``(doc_name, section_idx, paragraph_idx)``.
        """
        self._bulk_upsert(
            "paragraphs", rows, on_conflict="doc_name,section_idx,paragraph_idx"
        )

    def upsert_images(self, rows: list[dict[str, Any]]) -> None:
        """Upsert a list of image rows.

        Conflict resolution key: ``(doc_name, page_idx, image_idx)``.
        """
        self._bulk_upsert(
            "images",
            rows,
            on_conflict="doc_name,page_idx,image_idx",
            chunk_size=_IMAGE_CHUNK_SIZE,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _bulk_upsert(
        self,
        table: str,
        rows: list[dict[str, Any]],
        on_conflict: str,
        chunk_size: int = _CHUNK_SIZE,
    ) -> None:
        """Send ``rows`` to ``table`` in chunks, upserting on ``on_conflict``."""
        if not rows:
            return

        total = len(rows)
        for start in range(0, total, chunk_size):
            chunk = rows[start : start + chunk_size]
            end = start + len(chunk)
            logger.debug(
                "[SupabaseStore] upserting %s rows %d–%d into '%s' …",
                table,
                start,
                end - 1,
                table,
            )
            try:
                self._client.table(table).upsert(
                    chunk, on_conflict=on_conflict
                ).execute()
            except Exception as exc:
                raise SupabaseStoreError(
                    f"Failed to upsert rows {start}–{end - 1} into '{table}': {exc}"
                ) from exc

        logger.info("[SupabaseStore] upserted %d rows into '%s'.", total, table)


# ---------------------------------------------------------------------------
# Utility: read image bytes and base64-encode for BYTEA/TEXT transport
# ---------------------------------------------------------------------------


def encode_image_file(image_path: str | Path) -> str | None:
    """Read an image file and return its bytes as a base64-encoded string.

    Used when storing raw image bytes in the ``images.image_data`` column.
    Returns ``None`` if the file does not exist or cannot be read.

    Args:
        image_path: Path to the image file.

    Returns:
        Base64-encoded string, or ``None`` on failure.
    """
    p = Path(image_path)
    if not p.exists():
        logger.warning("[encode_image_file] file not found: %s", image_path)
        return None
    try:
        return base64.b64encode(p.read_bytes()).decode("ascii")
    except Exception as exc:
        logger.warning("[encode_image_file] could not read %s: %s", image_path, exc)
        return None

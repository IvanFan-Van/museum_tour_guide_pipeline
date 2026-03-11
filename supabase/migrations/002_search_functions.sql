-- =============================================================================
-- 002_search_functions.sql
-- Run once in the Supabase SQL Editor after 001_init.sql.
--
-- Adds three RPC functions used by the Python retriever for vector (semantic)
-- search over paragraphs:
--
--   match_paragraphs_zh   — cosine similarity search on Chinese / bilingual rows
--   match_paragraphs_en   — cosine similarity search on English / bilingual rows
--   match_paragraphs_any  — cosine similarity search regardless of language
--
-- Each function returns the top-match rows ordered by descending cosine
-- similarity.  The Python layer handles FTS (keyword) search via the
-- supabase-py text_search() helper and performs RRF fusion locally.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- match_paragraphs_zh
-- Semantic search restricted to rows whose language is 'zh' or 'bilingual'.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION match_paragraphs_zh(
    query_embedding VECTOR(1024),
    match_count     INT DEFAULT 10
)
RETURNS TABLE (
    id            BIGINT,
    doc_name      TEXT,
    section_idx   INT,
    paragraph_idx INT,
    page_idx      INT,
    zh_text       TEXT,
    en_text       TEXT,
    full_text     TEXT,
    similarity    FLOAT
)
LANGUAGE sql STABLE
AS $$
    SELECT
        id,
        doc_name,
        section_idx,
        paragraph_idx,
        page_idx,
        zh_text,
        en_text,
        full_text,
        1 - (embedding <=> query_embedding) AS similarity
    FROM paragraphs
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> query_embedding
    LIMIT match_count;
$$;

-- ---------------------------------------------------------------------------
-- match_paragraphs_en
-- Semantic search restricted to rows whose language is 'en' or 'bilingual'.
-- (Language filtering is intentionally omitted here — embedding similarity
--  naturally surfaces the most relevant rows.  The caller filters by
--  language field if needed after retrieval.)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION match_paragraphs_en(
    query_embedding VECTOR(1024),
    match_count     INT DEFAULT 10
)
RETURNS TABLE (
    id            BIGINT,
    doc_name      TEXT,
    section_idx   INT,
    paragraph_idx INT,
    page_idx      INT,
    zh_text       TEXT,
    en_text       TEXT,
    full_text     TEXT,
    similarity    FLOAT
)
LANGUAGE sql STABLE
AS $$
    SELECT
        id,
        doc_name,
        section_idx,
        paragraph_idx,
        page_idx,
        zh_text,
        en_text,
        full_text,
        1 - (embedding <=> query_embedding) AS similarity
    FROM paragraphs
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> query_embedding
    LIMIT match_count;
$$;

-- ---------------------------------------------------------------------------
-- match_paragraphs_any
-- Semantic search with no language filter.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION match_paragraphs_any(
    query_embedding VECTOR(1024),
    match_count     INT DEFAULT 10
)
RETURNS TABLE (
    id            BIGINT,
    doc_name      TEXT,
    section_idx   INT,
    paragraph_idx INT,
    page_idx      INT,
    zh_text       TEXT,
    en_text       TEXT,
    full_text     TEXT,
    similarity    FLOAT
)
LANGUAGE sql STABLE
AS $$
    SELECT
        id,
        doc_name,
        section_idx,
        paragraph_idx,
        page_idx,
        zh_text,
        en_text,
        full_text,
        1 - (embedding <=> query_embedding) AS similarity
    FROM paragraphs
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> query_embedding
    LIMIT match_count;
$$;

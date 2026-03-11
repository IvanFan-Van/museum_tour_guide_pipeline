-- =============================================================================
-- 001_init.sql
-- Run once in the Supabase SQL Editor before using the Pipeline.
--
-- Tables
--   sections    — one row per Section (text embeddings, bilingual FTS)
--   paragraphs  — one row per Paragraph (text embeddings, bilingual FTS)
--   images      — one row per ImageChunk (image embeddings + raw bytes)
--
-- Requires: pgvector extension (enabled by default on Supabase)
-- Postgres: 15+ (Supabase default)
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------------------
-- sections
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sections (
    id            BIGSERIAL    PRIMARY KEY,
    doc_name      TEXT         NOT NULL,
    section_idx   INT          NOT NULL,
    page_idx      INT          NOT NULL,
    title         TEXT         NOT NULL DEFAULT '',
    language      TEXT         NOT NULL DEFAULT 'unknown',
    zh_text       TEXT         NOT NULL DEFAULT '',
    en_text       TEXT         NOT NULL DEFAULT '',
    full_text     TEXT         NOT NULL DEFAULT '',
    -- Qwen3-Embedding-0.6B output dimension: 1024
    embedding     VECTOR(1024),
    -- Generated FTS columns (Postgres 12+)
    zh_fts        TSVECTOR     GENERATED ALWAYS AS (to_tsvector('simple',  zh_text))  STORED,
    en_fts        TSVECTOR     GENERATED ALWAYS AS (to_tsvector('english', en_text))  STORED,
    UNIQUE (doc_name, section_idx)
);

-- ---------------------------------------------------------------------------
-- paragraphs
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS paragraphs (
    id            BIGSERIAL    PRIMARY KEY,
    doc_name      TEXT         NOT NULL,
    section_idx   INT          NOT NULL,
    paragraph_idx INT          NOT NULL,
    page_idx      INT          NOT NULL,
    zh_text       TEXT         NOT NULL DEFAULT '',
    en_text       TEXT         NOT NULL DEFAULT '',
    full_text     TEXT         NOT NULL DEFAULT '',
    -- Qwen3-Embedding-0.6B output dimension: 1024
    embedding     VECTOR(1024),
    zh_fts        TSVECTOR     GENERATED ALWAYS AS (to_tsvector('simple',  zh_text))  STORED,
    en_fts        TSVECTOR     GENERATED ALWAYS AS (to_tsvector('english', en_text))  STORED,
    UNIQUE (doc_name, section_idx, paragraph_idx)
);

-- ---------------------------------------------------------------------------
-- images
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS images (
    id             BIGSERIAL   PRIMARY KEY,
    doc_name       TEXT        NOT NULL,
    page_idx       INT         NOT NULL,
    image_idx      INT         NOT NULL,
    image_path     TEXT        NOT NULL,
    -- Raw image bytes stored as base64-encoded text (supabase-py REST transport)
    image_data     TEXT,
    zh_description TEXT        NOT NULL DEFAULT '',
    en_description TEXT        NOT NULL DEFAULT '',
    -- DINOv2-base CLS token dimension: 768
    embedding      VECTOR(768),
    UNIQUE (doc_name, page_idx, image_idx)
);

-- ---------------------------------------------------------------------------
-- GIN indexes for full-text search
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS sections_zh_fts_idx    ON sections    USING GIN (zh_fts);
CREATE INDEX IF NOT EXISTS sections_en_fts_idx    ON sections    USING GIN (en_fts);
CREATE INDEX IF NOT EXISTS paragraphs_zh_fts_idx  ON paragraphs  USING GIN (zh_fts);
CREATE INDEX IF NOT EXISTS paragraphs_en_fts_idx  ON paragraphs  USING GIN (en_fts);

-- ---------------------------------------------------------------------------
-- HNSW indexes for approximate nearest-neighbour vector search
-- (cosine distance — embeddings are L2-normalised by both models)
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS sections_emb_idx    ON sections    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS paragraphs_emb_idx  ON paragraphs  USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS images_emb_idx      ON images      USING hnsw (embedding vector_cosine_ops);

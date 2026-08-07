-- Chunk-level embeddings of weather_documents.narrative_text.
--
-- Mirrors ticker_news_chunk_embeddings from the day-2 news pipeline, with two
-- deliberate changes: a real foreign key (day-2 has none, so deleting an
-- article leaves orphan vectors), and the assignment's column names
-- (`document_id`, `created_at`).
--
-- Run this in the Databricks SQL Editor against the Lakebase instance.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS weather_embeddings (
    id          TEXT PRIMARY KEY,          -- '<document_id>#<chunk_index>'
    document_id TEXT NOT NULL REFERENCES weather_documents (id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    chunk_text  TEXT NOT NULL,
    embedding   VECTOR(384) NOT NULL,      -- all-MiniLM-L6-v2 produces 384 dimensions
    model_name  TEXT NOT NULL,             -- so a model swap is detectable after the fact
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

-- The retrieval index. Three things must agree for a semantic search to use it:
-- this opclass (vector_cosine_ops), the query operator (<=>), and an
-- `ORDER BY <distance> ... LIMIT n` query shape. If any disagree the query still
-- returns correct rows - it just sequential-scans every vector to do it.
--
-- hnsw over ivfflat because hnsw needs no training pass and can be built on an
-- empty table, which suits a pipeline where documents arrive before vectors.
CREATE INDEX IF NOT EXISTS idx_weather_embeddings_embedding
ON weather_embeddings
USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_weather_embeddings_document_id
ON weather_embeddings (document_id);

-- Verify.
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 'weather_embeddings'
ORDER BY ordinal_position;

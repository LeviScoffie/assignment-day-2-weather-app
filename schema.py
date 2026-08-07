"""
DDL and migrations for the weather tables.

One place that defines what `weather_documents` and `weather_embeddings` look
like, so the schema is reviewable without reading a Flask route. Every statement
is idempotent, so applying this to a live database is safe and repeatable.

Apply everything from a terminal:

    python schema.py

The SQL files in `sql/` mirror these statements for hand-running in the
Databricks SQL Editor, which is how day-2 does it. This module exists so the
schema is also executable from Python.

Split by privilege, deliberately:
  - `ensure_weather_documents()` is safe to call from a request handler, and
    `app.py` does exactly that at the top of /weather/sync. Plain CREATE TABLE
    IF NOT EXISTS, cheap after the first call.
  - `ensure_weather_embeddings()` runs CREATE EXTENSION and builds an hnsw
    index. That needs elevated rights and can take real time on a large table,
    so it is never called from a route - only from `python schema.py` or a
    notebook.
"""

import os

import lakebase

DOCUMENTS_TABLE = os.environ.get("WEATHER_DOCUMENTS_TABLE", "weather_documents")
EMBEDDINGS_TABLE = os.environ.get("WEATHER_EMBEDDINGS_TABLE", "weather_embeddings")

# all-MiniLM-L6-v2. Change this and EMBEDDING_MODEL_NAME together, or the
# VECTOR(n) column will reject every insert.
EMBEDDING_DIMENSIONS = int(os.environ.get("EMBEDDING_DIMENSIONS", "384"))


WEATHER_DOCUMENTS_DDL = [
    f"""
    CREATE TABLE IF NOT EXISTS {DOCUMENTS_TABLE} (
        id             TEXT PRIMARY KEY,
        location       TEXT NOT NULL,
        latitude       DOUBLE PRECISION,
        longitude      DOUBLE PRECISION,
        source_type    TEXT NOT NULL,
        event          TEXT,
        headline       TEXT,
        narrative_text TEXT NOT NULL,
        severity       TEXT,
        area_desc      TEXT,
        issued_at      TIMESTAMPTZ,
        effective_at   TIMESTAMPTZ,
        expires_at     TIMESTAMPTZ,
        payload        JSONB NOT NULL,
        synced_at      TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    # `location` is the partition/filter key, playing the role `ticker` plays in
    # the day-2 news tables.
    f"CREATE INDEX IF NOT EXISTS idx_{DOCUMENTS_TABLE}_location "
    f"ON {DOCUMENTS_TABLE} (location)",
    f"CREATE INDEX IF NOT EXISTS idx_{DOCUMENTS_TABLE}_source_type "
    f"ON {DOCUMENTS_TABLE} (source_type)",
]


WEATHER_EMBEDDINGS_DDL = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    f"""
    CREATE TABLE IF NOT EXISTS {EMBEDDINGS_TABLE} (
        id          TEXT PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES {DOCUMENTS_TABLE} (id) ON DELETE CASCADE,
        chunk_index INT NOT NULL,
        chunk_text  TEXT NOT NULL,
        embedding   VECTOR({EMBEDDING_DIMENSIONS}) NOT NULL,
        model_name  TEXT NOT NULL,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (document_id, chunk_index)
    )
    """,
    # The retrieval index. Three things must agree for a semantic search to use
    # it: this opclass (vector_cosine_ops), the query operator (<=>), and an
    # `ORDER BY <distance> ... LIMIT n` query shape. Disagree on any one and the
    # query still returns correct rows - it just scans every vector to do it.
    f"CREATE INDEX IF NOT EXISTS idx_{EMBEDDINGS_TABLE}_embedding "
    f"ON {EMBEDDINGS_TABLE} USING hnsw (embedding vector_cosine_ops)",
    f"CREATE INDEX IF NOT EXISTS idx_{EMBEDDINGS_TABLE}_document_id "
    f"ON {EMBEDDINGS_TABLE} (document_id)",
]


# Migrations for databases created by an earlier version. Idempotent, so they
# are safe to re-run; ADD COLUMN IF NOT EXISTS is a no-op once the column is
# there. New columns go here rather than only in the CREATE TABLE above, or an
# existing database would never receive them.
MIGRATIONS = [
    f"ALTER TABLE {DOCUMENTS_TABLE} ADD COLUMN IF NOT EXISTS severity TEXT",
    f"ALTER TABLE {DOCUMENTS_TABLE} ADD COLUMN IF NOT EXISTS area_desc TEXT",
    f"ALTER TABLE {DOCUMENTS_TABLE} ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ",
    f"ALTER TABLE {DOCUMENTS_TABLE} ADD COLUMN IF NOT EXISTS latitude DOUBLE PRECISION",
    f"ALTER TABLE {DOCUMENTS_TABLE} ADD COLUMN IF NOT EXISTS longitude DOUBLE PRECISION",
]


def _apply(statements: list[str]) -> None:
    for statement in statements:
        lakebase.run_write(statement)


def ensure_weather_documents() -> None:
    """Create weather_documents and its indexes. Safe to call per-request."""
    _apply(WEATHER_DOCUMENTS_DDL)


def ensure_weather_embeddings() -> None:
    """Create weather_embeddings, the pgvector extension, and the hnsw index.

    Needs privileges an application role may not have, and index builds are not
    instant - keep this out of the request path.
    """
    _apply(WEATHER_EMBEDDINGS_DDL)


def migrate() -> None:
    """Bring an existing database up to the current column set."""
    _apply(MIGRATIONS)


def ensure_all() -> None:
    """Apply everything, in dependency order.

    Documents first: weather_embeddings carries a foreign key referencing it, so
    the reverse order fails.
    """
    ensure_weather_documents()
    print(f"applied {DOCUMENTS_TABLE}")
    ensure_weather_embeddings()
    print(f"applied {EMBEDDINGS_TABLE} (vector({EMBEDDING_DIMENSIONS}) + hnsw)")
    migrate()
    print("applied migrations")


if __name__ == "__main__":
    ensure_all()
    print("done")

# Databricks notebook source
# MAGIC %md
# MAGIC # Ingest weather embeddings
# MAGIC
# MAGIC Chunks `weather_documents.narrative_text`, embeds each chunk with
# MAGIC `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), and writes the vectors
# MAGIC into `weather_embeddings`.
# MAGIC
# MAGIC **Runs two ways:**
# MAGIC - Imported into Databricks as a notebook and run in the UI (cells below).
# MAGIC - From a terminal: `python notebooks/ingest_weather_embeddings.py`
# MAGIC
# MAGIC **Deliberately psycopg2-only — no Spark.** Spark JDBC cannot write pgvector's
# MAGIC `VECTOR` type, cannot run `ON CONFLICT`, and is documented as unreliable against
# MAGIC Lakebase, so the entire write path is plain Python.
# MAGIC
# MAGIC **Reads unembedded rows only.** An anti-join (`LEFT JOIN ... WHERE e.id IS NULL`)
# MAGIC selects documents with no embedding yet, so the model only ever sees new text and
# MAGIC a re-run costs time proportional to new data. `ON CONFLICT (id) DO NOTHING` on the
# MAGIC write stays as a second line of defence.
# MAGIC
# MAGIC ### Prerequisites
# MAGIC 1. `sql/01_setup_weather_documents.sql` and `sql/02_setup_weather_embeddings.sql`
# MAGIC    have been run against the Lakebase instance.
# MAGIC 2. `POST /weather/sync` has put some documents in `weather_documents`.

# COMMAND ----------

# MAGIC %pip install -q psycopg2-binary sentence-transformers databricks-sdk

# COMMAND ----------

# Restart so the freshly-installed wheels are importable. No-op outside Databricks.
try:
    dbutils.library.restartPython()  # noqa: F821
except NameError:
    pass

# COMMAND ----------

# DBTITLE 1,Configuration
import os

# Are we inside a Databricks notebook? Decides widgets vs environment variables,
# and whether `dbutils` exists at all.
try:
    dbutils  # noqa: B018, F821
    IN_DATABRICKS = True
except NameError:
    IN_DATABRICKS = False


def _param(name: str, default: str) -> str:
    """Read config from a notebook widget in Databricks, else an env var."""
    if IN_DATABRICKS:
        dbutils.widgets.text(name, default)  # noqa: F821
        return dbutils.widgets.get(name) or default  # noqa: F821
    return os.environ.get(name, default)


LAKEBASE_SECRET_SCOPE = _param("LAKEBASE_SECRET_SCOPE", "weather-app")
LAKEBASE_SECRET_KEY = _param("LAKEBASE_SECRET_KEY", "lakebase-url")
DOCUMENTS_TABLE = _param("WEATHER_DOCUMENTS_TABLE", "weather_documents")
EMBEDDINGS_TABLE = _param("WEATHER_EMBEDDINGS_TABLE", "weather_embeddings")
EMBEDDING_MODEL_NAME = _param(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)

# Character-based sliding window, matching the day-2 news pipeline. NWS narratives
# measure roughly 58-700 characters, so in practice most documents produce exactly
# one chunk and the window only engages on long combined alert
# description+instruction text. Kept at 800 anyway: shrinking it would fragment
# already-short narratives, which hurts retrieval rather than helping.
CHUNK_SIZE = int(_param("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(_param("CHUNK_OVERLAP", "100"))

# Documents pulled from Postgres per round trip. Bounded so memory stays flat as
# the corpus grows, instead of one fetchall() over the whole table.
READ_PAGE_SIZE = int(_param("READ_PAGE_SIZE", "500"))

# Chunks handed to the model per encode() call.
ENCODE_BATCH_SIZE = int(_param("ENCODE_BATCH_SIZE", "32"))

# HuggingFace reads these at IMPORT time to compute its cache paths, so they must
# be set before `sentence_transformers` is first imported - setting them later
# silently has no effect. Databricks executors and App containers do not reliably
# have a writable home directory; /tmp always does.
HF_CACHE_DIR = _param("HF_CACHE_DIR", "/tmp/.cache/huggingface")
os.environ["HF_HOME"] = HF_CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE_DIR
os.environ["HF_HUB_CACHE"] = HF_CACHE_DIR
os.environ["SENTENCE_TRANSFORMERS_HOME"] = HF_CACHE_DIR

print(f"model={EMBEDDING_MODEL_NAME}")
print(f"tables={DOCUMENTS_TABLE} -> {EMBEDDINGS_TABLE}")
print(f"chunk_size={CHUNK_SIZE} overlap={CHUNK_OVERLAP} cache={HF_CACHE_DIR}")
print(f"running {'in Databricks' if IN_DATABRICKS else 'as a plain script'}")

# COMMAND ----------

# DBTITLE 1,Lakebase connection
import base64
import sys
from contextlib import contextmanager

import psycopg2
from psycopg2.extras import RealDictCursor, execute_values

# Prefer the repo's lakebase.py so there is one connection helper. A Databricks
# notebook often cannot see sibling modules, so fall back to an inline copy
# rather than failing - same secret, same behaviour.
try:
    _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    # __file__ does not exist in a notebook; try the working directory's parent.
    _repo_root = os.path.dirname(os.getcwd())

if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

try:
    from lakebase import get_connection

    print("using lakebase.get_connection()")
except ImportError as err:
    # Only fall back when lakebase.py itself is unreachable. If the failure is a
    # missing dependency, re-raise it - otherwise "pip install databricks-sdk"
    # gets buried under a confusing second traceback from the fallback.
    if err.name != "lakebase":
        raise

    from databricks.sdk import WorkspaceClient

    _w = WorkspaceClient()

    @contextmanager
    def get_connection():
        """Inline fallback: same secret, same RealDictCursor, no repo import."""
        secret = _w.secrets.get_secret(scope=LAKEBASE_SECRET_SCOPE, key=LAKEBASE_SECRET_KEY)
        url = base64.b64decode(secret.value).decode("utf-8")
        conn = psycopg2.connect(url, cursor_factory=RealDictCursor)
        try:
            yield conn
        finally:
            conn.close()

    print("lakebase.py not importable here - using the inline connection helper")

# COMMAND ----------

# DBTITLE 1,Model dimensions


def model_dimensions(model_name: str) -> int:
    """Return the embedding width for a known model.

    Raises rather than guessing. A wrong dimension is rejected by the VECTOR(n)
    column anyway, but failing here names the actual problem.
    """
    match model_name:
        case "sentence-transformers/all-MiniLM-L6-v2":
            return 384
        case "sentence-transformers/all-MiniLM-L12-v2":
            return 384
        case "sentence-transformers/all-mpnet-base-v2":
            return 768
        case "sentence-transformers/paraphrase-MiniLM-L6-v2":
            return 384
        case "BAAI/bge-small-en-v1.5":
            return 384
        case "BAAI/bge-base-en-v1.5":
            return 768
        case "BAAI/bge-large-en-v1.5":
            return 1024
        case "thenlper/gte-small":
            return 384
        case "thenlper/gte-base":
            return 768
        case _:
            raise ValueError(
                f"Unknown embedding model '{model_name}'. Add its dimension here and "
                f"update the VECTOR(n) column in sql/02_setup_weather_embeddings.sql."
            )


print(f"{EMBEDDING_MODEL_NAME} -> {model_dimensions(EMBEDDING_MODEL_NAME)} dimensions")

# COMMAND ----------

# DBTITLE 1,Chunking


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list[str]:
    """Split text into overlapping character windows.

    The overlap exists so a sentence straddling a boundary still appears whole in
    one of the two chunks - without it, text at a cut point belongs to neither
    chunk's meaning.
    """
    chunk_size = chunk_size or CHUNK_SIZE
    overlap = overlap or CHUNK_OVERLAP

    text = (text or "").strip()
    if not text:
        return []

    chunks = []
    stride = chunk_size - overlap
    for start in range(0, len(text), stride):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(text):
            break
    return chunks


# Quick self-check, so a broken window is caught before it reaches the database.
assert len(chunk_text("x" * 60)) == 1
assert [len(c) for c in chunk_text("x" * 801)] == [800, 101]
print("chunker OK — 801 chars -> [800, 101] (the 101 is the overlap tail)")

# COMMAND ----------

# DBTITLE 1,Read unembedded documents


def fetch_unembedded(conn, page_size: int = None) -> list[dict]:
    """Read one page of documents that have no embeddings yet.

    An anti-join: LEFT JOIN keeps every document whether or not it has a matching
    embedding, and `WHERE e.id IS NULL` then keeps only the ones that found no
    match. `e.id` is a PRIMARY KEY, so it is never NULL for a real row - a NULL
    there can only mean "no partner existed".

    This filters BEFORE the model runs, which is the whole point: model.encode()
    is the expensive step, and day-2's pipeline pays it for every document on
    every run, discarding the duplicates afterwards via ON CONFLICT DO NOTHING.
    Deduplicating at write time cannot refund work already done.

    No OFFSET, deliberately. Each pass embeds and commits the documents it read,
    so those rows stop matching this query - the result set shrinks on its own
    and re-querying from the top is correct. An OFFSET here would be a bug: it
    would skip past rows that had never been processed.
    """
    page_size = page_size or READ_PAGE_SIZE
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT d.id, d.narrative_text
            FROM {DOCUMENTS_TABLE} d
            LEFT JOIN {EMBEDDINGS_TABLE} e ON e.document_id = d.id
            WHERE e.id IS NULL
              AND d.narrative_text IS NOT NULL
              AND d.narrative_text <> ''
            ORDER BY d.id
            LIMIT %s
            """,
            (page_size,),
        )
        return cur.fetchall()


# COMMAND ----------

# DBTITLE 1,Load the model


def load_model():
    """Load the sentence-transformer once, with a writable cache directory."""
    import torch
    from sentence_transformers import SentenceTransformer

    # torch sizes its thread pools from the HOST's core count, not the container's
    # cgroup limit - dozens of thread arenas allocated to encode short strings.
    torch.set_num_threads(1)

    print(f"loading {EMBEDDING_MODEL_NAME} (cache: {HF_CACHE_DIR})")
    return SentenceTransformer(EMBEDDING_MODEL_NAME, cache_folder=HF_CACHE_DIR)


# COMMAND ----------

# DBTITLE 1,Write embeddings


def write_embeddings(conn, rows: list[tuple]) -> int:
    """Insert embedding rows in one batched statement.

    The `%s::vector` cast puts a Python list straight into a pgvector column,
    skipping the double precision[] round-trip (and the follow-up UPDATE) that
    day-2 needs. The literal uses SQUARE brackets - '[0.1,0.2]' - not the curly
    braces an array literal takes.
    """
    if not rows:
        return 0

    with conn.cursor() as cur:
        # RETURNING + fetch=True to count what actually landed, rather than
        # what was attempted. cur.rowcount would NOT work here: execute_values
        # splits the list into pages and runs one statement per page, so
        # rowcount reflects only the final page.
        #
        # ON CONFLICT DO NOTHING can silently skip rows. The anti-join upstream
        # should already make that impossible, so a gap between attempted and
        # inserted means the two disagree - worth surfacing, not hiding.
        inserted = execute_values(
            cur,
            f"""
            INSERT INTO {EMBEDDINGS_TABLE} (
                id, document_id, chunk_index, chunk_text, embedding, model_name
            ) VALUES %s
            ON CONFLICT (id) DO NOTHING
            RETURNING id
            """,
            rows,
            template="(%s, %s, %s, %s, %s::vector, %s)",
            page_size=100,
            fetch=True,
        )
        conn.commit()

    if len(inserted) != len(rows):
        print(
            f"  note: attempted {len(rows)} chunks, inserted {len(inserted)} "
            f"- the rest already existed"
        )
    return len(inserted)


# COMMAND ----------

# DBTITLE 1,Run the pipeline


def main() -> None:
    model_dimensions(EMBEDDING_MODEL_NAME)  # fail fast on an unknown model

    model = None  # loaded lazily - nothing to embed means nothing to download
    total_documents = 0
    total_chunks = 0
    single_chunk_documents = 0

    with get_connection() as conn:
        while True:
            documents = fetch_unembedded(conn)
            if not documents:
                break

            # Flatten the page into chunks first, so one encode() call covers the
            # whole page rather than one call per document.
            chunk_rows: list[tuple[str, int, str]] = []
            for doc in documents:
                pieces = chunk_text(doc["narrative_text"])
                if len(pieces) == 1:
                    single_chunk_documents += 1
                for index, piece in enumerate(pieces):
                    chunk_rows.append((doc["id"], index, piece))

            if not chunk_rows:
                break

            if model is None:
                model = load_model()

            vectors = model.encode(
                [piece for _, _, piece in chunk_rows],
                batch_size=ENCODE_BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            insert_rows = [
                (
                    f"{document_id}#{index}",
                    document_id,
                    index,
                    piece,
                    "[" + ",".join(str(float(x)) for x in vector) + "]",
                    EMBEDDING_MODEL_NAME,
                )
                for (document_id, index, piece), vector in zip(chunk_rows, vectors)
            ]

            written = write_embeddings(conn, insert_rows)
            total_documents += len(documents)
            total_chunks += written
            print(f"  embedded {len(documents)} documents -> {written} chunks")

            # A short page means the source is exhausted.
            if len(documents) < READ_PAGE_SIZE:
                break

    print(
        f"done: {total_documents} documents -> {total_chunks} chunks "
        f"({single_chunk_documents} produced exactly one chunk)"
    )


main()

# COMMAND ----------

# DBTITLE 1,Verify
# MAGIC %md
# MAGIC Run this against the Lakebase instance to confirm the write landed and the
# MAGIC index is real. `orphans` must be 0.
# MAGIC
# MAGIC ```sql
# MAGIC SELECT (SELECT count(*) FROM weather_documents)  AS docs,
# MAGIC        (SELECT count(*) FROM weather_embeddings) AS chunks,
# MAGIC        (SELECT count(*) FROM weather_embeddings e
# MAGIC           LEFT JOIN weather_documents d ON d.id = e.document_id
# MAGIC          WHERE d.id IS NULL)                     AS orphans;
# MAGIC
# MAGIC -- Look for "Index Scan using idx_weather_embeddings_embedding".
# MAGIC -- A "Seq Scan" means the opclass, operator, or query shape disagree.
# MAGIC EXPLAIN ANALYZE
# MAGIC SELECT id FROM weather_embeddings
# MAGIC ORDER BY embedding <=> (SELECT embedding FROM weather_embeddings LIMIT 1)
# MAGIC LIMIT 5;
# MAGIC ```

"""
Databricks App: weather intelligence over Lakebase + pgvector.

Three things happen here:
  POST /weather/sync    harvest NWS alerts and forecasts into weather_documents
  POST /weather/search  semantic search over weather_embeddings via pgvector
  GET  /                a small UI for both

The embedding pipeline that fills weather_embeddings lives in
notebooks/ingest_weather_embeddings.py - it is a batch job, not a request.
"""

import logging
import os

# These MUST be set before sentence_transformers (or anything that imports
# huggingface_hub) is first imported - HF reads them at import time to compute
# its cache paths, so setting them afterwards silently has no effect. The App
# container's home directory is not reliably writable; /tmp always is.
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", "/tmp/.cache/huggingface")
os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
os.environ.setdefault("TRANSFORMERS_CACHE", HF_CACHE_DIR)
os.environ.setdefault("HF_HUB_CACHE", HF_CACHE_DIR)
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", HF_CACHE_DIR)

import requests
from flask import Flask, jsonify, render_template, request

import lakebase
import schema
import weather_client

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("weather-app")

app = Flask(__name__)

DOCUMENTS_TABLE = os.environ.get("WEATHER_DOCUMENTS_TABLE", "weather_documents")
EMBEDDINGS_TABLE = os.environ.get("WEATHER_EMBEDDINGS_TABLE", "weather_embeddings")
EMBEDDING_MODEL_NAME = os.environ.get(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)

DEFAULT_LOCATIONS = [
    loc.strip()
    for loc in os.environ.get("WEATHER_LOCATIONS", "Chicago, IL;Austin, TX").split(";")
    if loc.strip()
]

# Which source_type values /weather/search accepts as a filter. Read from the
# environment rather than hardcoded so combining a second data source is an
# app.yaml change, not a code change - the column is plain TEXT, so the schema
# already accommodates any value. Whitelisted rather than passed through
# because source_type reaches a SQL WHERE clause.
SOURCE_TYPES = tuple(
    s.strip()
    for s in os.environ.get("WEATHER_SOURCE_TYPES", "alert,forecast").split(",")
    if s.strip()
)

# top_k bounds. Clamped rather than rejected - a caller asking for 500 results
# has a preference, not a bug.
MIN_TOP_K = 1
MAX_TOP_K = 20


@app.errorhandler(Exception)
def handle_exception(err):
    """Return JSON for any unhandled error so clients never get an HTML page."""
    logger.exception("Unhandled exception while processing request")
    status_code = getattr(err, "code", 500)
    if not isinstance(status_code, int):
        status_code = 500
    return jsonify({"error": str(err)}), status_code


# Latched once weather_documents is confirmed present, so the check below costs
# one catalog lookup per process rather than one per request - Lakebase round
# trips are not free. Cleared by a restart, which is the right granularity: a
# table dropped underneath a running app is not a case worth polling for.
_documents_table_ready = False


def _table_exists(table: str) -> bool:
    """Return True if `table` is visible on the current search_path.

    to_regclass() resolves a name to an OID or NULL rather than raising, and it
    needs no privilege on the table beyond being able to see the catalog - which
    is exactly why it is safe to ask before attempting any DDL.
    """
    rows = lakebase.run_query("SELECT to_regclass(%s) IS NOT NULL AS present", (table,))
    return bool(rows and rows[0]["present"])


def ensure_weather_documents_table() -> None:
    """Make sure weather_documents is usable before a route writes to it.

    The DDL itself lives in schema.py so there is exactly one definition of what
    these tables look like.

    The embeddings table is deliberately NOT created here: it needs
    CREATE EXTENSION and builds an hnsw index, which want privileges and time a
    request handler should not spend. Run `python schema.py` for that.

    PRIVILEGE NOTE: calling schema.ensure_weather_documents() unconditionally
    fails against a database provisioned by hand from sql/01, because the app
    connects as a role that does not OWN the table. CREATE INDEX checks
    ownership when it opens the relation, before IF NOT EXISTS can skip the
    work - so a statement that would do nothing at all still raises
    "must be owner of table weather_documents".

    So: ask first, and only issue DDL for a table that is genuinely absent.
    """
    global _documents_table_ready
    if _documents_table_ready:
        return

    if _table_exists(DOCUMENTS_TABLE):
        _documents_table_ready = True
        return

    # Absent - so this is a fresh database (a local Postgres, or a Lakebase
    # instance where sql/01 was never run) and creating it is worth attempting.
    try:
        schema.ensure_weather_documents()
    except Exception as err:
        # Do not swallow this. A missing table would otherwise surface later as
        # a baffling INSERT failure; naming the provisioning step here is the
        # difference between a two-minute fix and an afternoon.
        raise RuntimeError(
            f"{DOCUMENTS_TABLE} does not exist, and this app's database role "
            f"cannot create it: {err}. Run sql/01_setup_weather_documents.sql "
            f"in the Databricks SQL Editor, then retry."
        ) from err

    _documents_table_ready = True


@app.route("/healthz")
def healthz():
    """Liveness probe - does not touch the database or load the model."""
    return jsonify({"status": "ok"})


@app.route("/")
def index():
    """Serve the search UI."""
    return render_template("index.html")


@app.route("/weather/sync", methods=["POST"])
def sync_weather():
    """Harvest NWS alerts + forecasts for each location into weather_documents.

    Body: {"locations": ["Chicago, IL", "Austin, TX"], "limit": 50}

    Alerts are fetched per state and forecasts per grid point, so a location
    resolves to both. Zero alerts is a normal outcome for a quiet state, which is
    why forecast documents are always synced too - otherwise a working pipeline
    can look broken.
    """
    ensure_weather_documents_table()
    client = weather_client.WeatherClient()

    body = request.json if request.is_json else {}
    locations = body.get("locations") or DEFAULT_LOCATIONS
    locations = [loc.strip() for loc in locations if isinstance(loc, str) and loc.strip()]
    if not locations:
        return jsonify({"error": "locations must be a non-empty list of strings"}), 400

    try:
        limit = int(body.get("limit", 50))
    except (TypeError, ValueError):
        return jsonify({"error": "limit must be an integer"}), 400
    limit = max(1, limit)

    documents: list[dict] = []
    skipped: list[dict] = []
    alert_count = 0
    forecast_count = 0

    resolved: list[str] = []

    for typed in locations:
        try:
            # Canonical name, not the typed one: it is stored on every row and
            # forecast ids are hashed from it, so "chicago" and "Chicago, IL"
            # have to converge here or they become two locations forever.
            location, latitude, longitude = weather_client.resolve_location(typed)
        except weather_client.UnknownLocationError as err:
            skipped.append({"location": typed, "reason": str(err)})
            continue

        if location in resolved:
            continue  # same place typed twice, under two spellings
        resolved.append(location)

        try:
            point = client.resolve_point(latitude, longitude)
            periods = client.get_forecast(point)
        except requests.HTTPError as err:
            skipped.append({"location": location, "reason": f"NWS error: {err}"})
            continue

        for period in periods[:limit]:
            doc = weather_client.normalize_forecast_period(period, location, point)
            if doc:
                documents.append(doc)
                forecast_count += 1

        # Alerts are issued per state, not per grid point.
        state = point.get("state")
        if state:
            try:
                alerts = client.get_alerts(state)
            except requests.HTTPError as err:
                skipped.append({"location": location, "reason": f"NWS alerts error: {err}"})
                alerts = []

            for alert in alerts[:limit]:
                doc = weather_client.normalize_alert(alert, location, point)
                if doc:
                    documents.append(doc)
                    alert_count += 1

    synced = _upsert_documents(documents)
    logger.info(
        f"synced {synced} documents ({alert_count} alerts, {forecast_count} forecast periods) "
        f"across {len(resolved)} locations"
    )

    return jsonify(
        {
            "synced": synced,
            # What was actually harvested, canonicalized - so the UI can show
            # that "chicago" became "Chicago, IL" rather than echoing the input.
            "locations": resolved,
            "requested": locations,
            "alerts": alert_count,
            "forecast_periods": forecast_count,
            "skipped": skipped,
        }
    )


@app.route("/weather/locations", methods=["GET"])
def weather_locations():
    """Canonical city names the sync form can offer as suggestions.

    Served from weather_client so the picker and the resolver cannot drift: add
    a city to _CITY_COORDS and it appears here with no UI change.
    """
    return jsonify({"cities": weather_client.known_cities()})


def _upsert_documents(documents: list[dict]) -> int:
    """Insert or refresh weather documents, keyed on the upstream id."""
    import json as _json

    if not documents:
        return 0

    count = 0
    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            for doc in documents:
                cur.execute(
                    f"""
                    INSERT INTO {DOCUMENTS_TABLE} (
                        id, location, latitude, longitude, source_type, event,
                        headline, narrative_text, severity, area_desc,
                        issued_at, effective_at, expires_at, payload, synced_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (id) DO UPDATE
                        SET location       = EXCLUDED.location,
                            latitude       = EXCLUDED.latitude,
                            longitude      = EXCLUDED.longitude,
                            source_type    = EXCLUDED.source_type,
                            event          = EXCLUDED.event,
                            headline       = EXCLUDED.headline,
                            narrative_text = EXCLUDED.narrative_text,
                            severity       = EXCLUDED.severity,
                            area_desc      = EXCLUDED.area_desc,
                            issued_at      = EXCLUDED.issued_at,
                            effective_at   = EXCLUDED.effective_at,
                            expires_at     = EXCLUDED.expires_at,
                            payload        = EXCLUDED.payload,
                            synced_at      = EXCLUDED.synced_at
                    """,
                    (
                        doc["id"],
                        doc["location"],
                        doc["latitude"],
                        doc["longitude"],
                        doc["source_type"],
                        doc["event"],
                        doc["headline"],
                        doc["narrative_text"],
                        doc["severity"],
                        doc["area_desc"],
                        doc["issued_at"],
                        doc["effective_at"],
                        doc["expires_at"],
                        _json.dumps(doc["payload"]),
                    ),
                )
                count += 1
            conn.commit()
    return count


@app.route("/weather/stats", methods=["GET"])
def weather_stats():
    """Corpus counters for the dashboard cards.

    The two tables are counted separately on purpose: sql/02 is run by hand, so
    weather_embeddings may not exist yet. A missing embeddings table should show
    as "0 embeddings", not blank out the documents count too.
    """
    stats = {
        "documents": 0,
        "embeddings": 0,
        "locations": 0,
        "alerts": 0,
        "forecasts": 0,
        "location_list": [],
        "model": EMBEDDING_MODEL_NAME,
        "dimensions": 384,
        "embeddings_table_ready": False,
        # The UI builds its source chips from this, so adding a data source
        # shows up in the filter bar without touching the template.
        "source_types": list(SOURCE_TYPES),
    }

    try:
        row = lakebase.run_query(
            f"""
            SELECT count(*)                                              AS documents,
                   count(DISTINCT location)                              AS locations,
                   count(*) FILTER (WHERE source_type = 'alert')         AS alerts,
                   count(*) FILTER (WHERE source_type = 'forecast')      AS forecasts
            FROM {DOCUMENTS_TABLE}
            """
        )[0]
        stats.update(row)
        stats["location_list"] = [
            r["location"]
            for r in lakebase.run_query(
                f"SELECT DISTINCT location FROM {DOCUMENTS_TABLE} ORDER BY location"
            )
        ]
    except Exception:  # noqa: BLE001 - table may not exist yet; zeros are the honest answer
        logger.info(f"{DOCUMENTS_TABLE} not queryable yet")

    try:
        stats["embeddings"] = lakebase.run_query(
            f"SELECT count(*) AS n FROM {EMBEDDINGS_TABLE}"
        )[0]["n"]
        stats["embeddings_table_ready"] = True
    except Exception:  # noqa: BLE001 - sql/02_*.sql has not been run yet
        logger.info(f"{EMBEDDINGS_TABLE} not queryable yet - run sql/02_*.sql")

    return jsonify(stats)


@app.route("/weather/documents", methods=["GET"])
def list_documents():
    """List synced documents, newest first. Handy for confirming a sync landed."""
    try:
        limit = min(int(request.args.get("limit", 50)), 500)
    except (TypeError, ValueError):
        limit = 50

    rows = lakebase.run_query(
        f"SELECT id, location, source_type, event, headline, "
        f"       left(narrative_text, 200) AS narrative_preview, synced_at "
        f"FROM {DOCUMENTS_TABLE} ORDER BY synced_at DESC LIMIT %s",
        (limit,),
    )
    return jsonify(rows)


# ── retrieval ────────────────────────────────────────────────────────────────

# Module-level cache: the model is loaded once per process, not once per
# request. Populated lazily rather than at import, because the first load
# downloads ~90MB and a slow import would fail the App's startup health check
# and loop the container.
_model = None


def _get_model():
    """Return the shared SentenceTransformer, loading it on first use."""
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        # torch sizes its thread pools from the HOST's core count, not the
        # container's cgroup limit - which on a large node means dozens of
        # thread arenas allocated to encode one short string.
        torch.set_num_threads(1)

        logger.info(f"loading {EMBEDDING_MODEL_NAME} into {HF_CACHE_DIR}")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME, cache_folder=HF_CACHE_DIR)
        logger.info("model loaded")
    return _model


def embed_query(text: str) -> str:
    """Embed a query string and render it as a pgvector literal.

    pgvector's text input for VECTOR uses SQUARE brackets - '[0.1,0.2]'. Note
    this differs from the day-2 news notebook, which builds '{0.1,0.2}' because
    it casts to double precision[] first. Feeding curly braces to a ::vector
    cast fails.
    """
    vector = _get_model().encode(
        [text],
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


@app.route("/weather/search", methods=["POST"])
def search_weather():
    """Semantic search over the embedded weather documents.

    Body: {"query": "risk of flooding near rivers", "top_k": 5}
    """
    body = request.json if request.is_json else {}

    # Validate before touching the model. Otherwise a typo would trigger a
    # ~30s model load and then return 400, which reads as a hang.
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "query is required and must be a non-empty string"}), 400
    query = query.strip()

    try:
        top_k = int(body.get("top_k", 5))
    except (TypeError, ValueError):
        top_k = 5
    top_k = max(MIN_TOP_K, min(top_k, MAX_TOP_K))

    # An empty corpus is a valid state, not an error - returning 500 here would
    # look like a bug in search rather than "you haven't ingested anything yet".
    total = lakebase.run_query(f"SELECT count(*) AS n FROM {EMBEDDINGS_TABLE}")[0]["n"]
    if total == 0:
        return jsonify(
            {
                "query": query,
                "top_k": top_k,
                "model": EMBEDDING_MODEL_NAME,
                "results": [],
                "note": (
                    "No weather embeddings yet - run POST /weather/sync, then "
                    "notebooks/ingest_weather_embeddings.py."
                ),
            }
        )

    # Optional narrowing. Both are additive - the assignment's {query, top_k}
    # body still works unchanged.
    filters: list[str] = []
    filter_params: list = []

    source_type = body.get("source_type")
    if source_type in SOURCE_TYPES:
        filters.append("d.source_type = %s")
        filter_params.append(source_type)

    location = body.get("location")
    if isinstance(location, str) and location.strip():
        filters.append("d.location = %s")
        filter_params.append(location.strip())

    where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""

    vector = embed_query(query)

    # The vector is bound twice on purpose: once for the similarity projection,
    # once for the ordering. The ORDER BY must carry the bare <=> expression for
    # the hnsw index to be usable - ordering by `1 - (...)` instead would sort on
    # a computed column and force a sequential scan over every vector.
    #
    # A WHERE clause here is a post-filter: pgvector walks the hnsw graph for
    # nearest neighbours and then discards the ones that fail the predicate, so a
    # very selective filter can return fewer than top_k rows. Fine at this corpus
    # size; a large one would want a partial index per source_type.
    rows = lakebase.run_query(
        f"""
        SELECT d.id, d.location, d.headline, d.narrative_text, d.source_type,
               d.event, d.severity, d.effective_at, e.chunk_text,
               1 - (e.embedding <=> %s::vector) AS similarity
        FROM {EMBEDDINGS_TABLE} e
        JOIN {DOCUMENTS_TABLE} d ON d.id = e.document_id
        {where_clause}
        ORDER BY e.embedding <=> %s::vector
        LIMIT %s
        """,
        (vector, *filter_params, vector, top_k),
    )

    for row in rows:
        row["similarity"] = round(float(row["similarity"]), 4)

    return jsonify(
        {
            "query": query,
            "top_k": top_k,
            "model": EMBEDDING_MODEL_NAME,
            "source_type": source_type if source_type in SOURCE_TYPES else None,
            "location": location if filters and "d.location = %s" in filters else None,
            "results": rows,
        }
    )


if __name__ == "__main__":
    host = os.getenv("FLASK_RUN_HOST", "0.0.0.0")
    # DATABRICKS_APP_PORT is provided when deployed; 8000 for local dev.
    port = int(os.getenv("DATABRICKS_APP_PORT", os.getenv("FLASK_RUN_PORT", "8000")))
    logger.info(f"Starting Flask app on http://{host}:{port}")
    app.run(debug=True, host=host, port=port)

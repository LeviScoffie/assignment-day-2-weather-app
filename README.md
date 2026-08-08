# Weather Intelligence — Unstructured Data → Lakebase Vector Search → REST API

Day-2 homework. Harvests free-text weather narratives from the National Weather
Service, embeds them into `pgvector` columns in Lakebase, and serves semantic
search over them from a Flask REST API.

```
NWS API ──▶ weather_client.py ──▶ POST /weather/sync ──▶ weather_documents
                                                              │
                                    ingest_weather_embeddings.py (chunk + embed)
                                                              ▼
                                                       weather_embeddings
                                                              │
                            POST /weather/search ◀── pgvector <=> cosine search
```

## Files

| File | Role |
| --- | --- |
| `weather_client.py` | NWS API client + normalization into the document schema |
| `app.py` | Flask API — `/weather/sync`, `/weather/search`, `/weather/documents` |
| `lakebase.py` | Postgres connection helper; reads the URL from a Databricks secret |
| `schema.py` | **DDL + migrations** for both tables, executable as `python schema.py` |
| `notebooks/ingest_weather_embeddings.py` | Chunk + embed batch job (psycopg2, no Spark) |
| `sql/01_setup_weather_documents.sql` | `weather_documents` DDL, for hand-running in the SQL Editor |
| `sql/02_setup_weather_embeddings.sql` | `weather_embeddings` DDL — pgvector + hnsw index |
| `setup_secrets.py` | One-time secret creation + ACL |
| `databricks.yml` + `resources/` | Asset Bundle wiring the ingest notebook up as a scheduled Workflow |
| `templates/index.html` | Dashboard UI — corpus counters, filter bar, sync and search |

## Endpoints

| Method | Route | Purpose |
| --- | --- | --- |
| `POST` | `/weather/sync` | Harvest NWS alerts + forecasts into `weather_documents` |
| `POST` | `/weather/search` | Semantic search — the assignment's retrieval endpoint |
| `GET` | `/weather/stats` | Corpus counters for the dashboard cards |
| `GET` | `/weather/documents` | List synced documents, newest first |
| `GET` | `/healthz` | Liveness probe — touches neither the database nor the model |
| `GET` | `/` | The UI |

The UI is plain HTML/CSS/JS served by Flask — no React, no build step. Everything
on the page (stat cards, filter chips, result rows) is straightforward DOM, and
adding a bundler would mean Databricks Apps has to run a node build at deploy
time for no gain.

---

## Which data source, and why

**National Weather Service (`api.weather.gov`).** Three reasons:

1. **No API key.** Nothing to store, rotate, or leak — the whole auth path that
   `massive_client.py` needs simply doesn't exist here. The work stays on
   harvesting, vectorizing, and retrieval.
2. **The text is genuinely unstructured.** Alerts carry a `description` (what is
   happening) and an `instruction` (what to do about it), both written by
   meteorologists for humans. Forecast periods carry a `detailedForecast`
   sentence. This is prose, which is what sentence-transformers was trained on —
   as opposed to the numeric fields most weather APIs lead with.
3. **Two document types from one source.** Alerts and forecasts have different
   shapes and different lifetimes, which makes `source_type` a real column rather
   than a decorative one, and gives retrieval something to discriminate between.

One caveat worth stating plainly: **weather is mostly a numeric domain**, and
embeddings are not obviously the right tool for "what is the temperature in
Chicago" — a `WHERE` clause answers that better and cheaper. Semantic search
earns its place on the *narrative* questions: "should I evacuate", "is it safe to
drive tonight", "flash flood risk this weekend" — phrasings that share no
keywords with the text that answers them.

### The one gotcha

NWS returns **403 to any request without a `User-Agent` header**, and asks that
it identify your application with a contact address. It is set in
`weather_client.py` and overridable via `NWS_USER_AGENT`. This is the single most
likely cause of a confusing failure.

---

## Schema decisions

### `weather_documents`

One row per embeddable piece of text: an active alert, or one period of a
forecast. Modelled on day-2's `ticker_news_documents`.

| Column | Notes |
| --- | --- |
| `id` | Alerts carry a stable `properties.id` from NWS. Forecast periods have no natural id, so it is `sha256(location \| startTime \| periodName)` — stable across re-syncs of the same forecast, distinct once the forecast rolls forward. |
| `location` | The partition/filter key, playing the role `ticker` plays in the news tables. Indexed. |
| `source_type` | `'alert'` or `'forecast'`. Indexed. |
| `narrative_text` | **The field that gets embedded.** For alerts this is `description` + `instruction` joined — a query like "should I evacuate" only matches the second. |
| `issued_at` / `effective_at` / `expires_at` | Weather has three meaningful timestamps where news has one `published_utc`. |
| `payload` | The raw API object, kept whole. House convention from day-2: flattened columns for querying, full JSON for provenance. |

### `weather_embeddings`

Modelled on day-2's `ticker_news_chunk_embeddings`, with three deliberate changes:

- **A real foreign key.** `document_id REFERENCES weather_documents(id) ON DELETE CASCADE`.
  Day-2 has no FK at all, so deleting an article strands its vectors.
- **The assignment's column names** — `document_id` and `created_at`, where day-2
  uses `article_id` and `embedded_at`.
- **A literal `VECTOR(384)`** instead of day-2's `{{EMBEDDING_DIM}}` placeholder,
  which you must remember to hand-replace before running.

**One embedding table, not two.** Day-2 keeps both a document-level table
(title + description) and a chunk-level one (article body). That split exists
because news articles have a short summary *and* a long body — genuinely
different texts deserving different vectors. Weather has no such split: given
narratives of 58–700 characters, a document-level vector and its single chunk
vector would be near-identical, so the second table would be stored duplicates.

### Chunking: `CHUNK_SIZE=800`, `CHUNK_OVERLAP=100`

Same character-based sliding window as the news pipeline. **Measured NWS text
lengths**, sampled live from the API:

| Source | Length |
| --- | --- |
| Alert `description` | ≈ 351 chars |
| Alert `instruction` | ≈ 334 chars |
| Alert combined (what we embed) | ≈ 687 chars |
| Forecast `detailedForecast` | min 58 / median 92 / max 277 chars |

**So chunking almost never fires.** Nearly every document produces exactly one
chunk; the window only engages on unusually long combined alert text. That is
stated rather than hidden because it is the honest result:

- The assignment asks embeddings to stay compatible with the news pipeline's
  conventions, and 800/100 is what that pipeline uses.
- Shrinking the window would *fragment* already-short narratives, splitting "what
  is happening" from "what to do" — which hurts retrieval rather than helping it.
- The ingest script reports how many documents produced exactly one chunk, so the
  claim is verifiable on your own data rather than taken on trust.

### Embedding model

`sentence-transformers/all-MiniLM-L6-v2`, **384 dimensions** — the same model as
the day-2 news pipeline, so both corpora stay queryable under the same distance
conventions. `model_name` is stored on every row, so a model swap is detectable
after the fact rather than silently producing meaningless comparisons.

### The index

```sql
CREATE INDEX ... USING hnsw (embedding vector_cosine_ops);
```

Three things must agree for semantic search to use this index:

| Piece | Value |
| --- | --- |
| Index type | `hnsw` |
| Operator class | `vector_cosine_ops` |
| Query operator | `<=>` (cosine distance) |

**If any disagree, the query still returns correct rows — it just sequential-scans
every vector to do it.** There is no error. Two further conditions: the index is
only consulted for `ORDER BY <distance> ... LIMIT n` (a `WHERE similarity > 0.5`
filter won't touch it), and the query vector must be cast with `%s::vector`.

That silence is why the verification section below runs `EXPLAIN ANALYZE` — a
correct-looking result set is not evidence the index did anything.

**hnsw over ivfflat** because hnsw needs no training pass and can be built on an
empty table, which suits a pipeline where documents arrive before vectors.
ivfflat must be built after data exists to cluster sensibly, and rebuilt as the
corpus grows.

---

## Running it end to end

### 0. One-time setup

```bash
pip install -r requirements.txt
```

Then, in the Databricks UI:

1. Create a Lakebase instance and a native-password role.
2. Store the connection URL as a secret:
   ```bash
   python setup_secrets.py
   ```
   This creates scope `weather-app-database`, key `lakebase-url`, **and grants READ to
   `users`**. That ACL is load-bearing — the scope's creator gets MANAGE and
   nobody else gets anything, so without it the deployed app returns 403 on a
   secret that is plainly visible in the workspace UI.
3. Create the tables. Either way works — they apply the same statements:

   ```bash
   python schema.py          # applies both tables, indexes and migrations
   ```

   …or run the SQL by hand in the Databricks SQL Editor, which is how day-2
   does it and what you want if the app's role lacks `CREATE EXTENSION` rights:
   - `sql/01_setup_weather_documents.sql`
   - `sql/02_setup_weather_embeddings.sql`  ← carries `CREATE EXTENSION vector`

   `schema.py` is the single definition of the schema; the `.sql` files mirror
   it for hand-running. Everything in it is idempotent, so re-running is safe.
   `app.py` calls `schema.ensure_weather_documents()` at the top of
   `/weather/sync`, so the documents table self-heals — but the embeddings
   table never gets created from a request, since `CREATE EXTENSION` and an
   hnsw index build want privileges and time a request handler shouldn't spend.

### 1. Harvest

```bash
python app.py     # http://localhost:8000
```

```bash
curl -sX POST localhost:8000/weather/sync \
  -H 'Content-Type: application/json' \
  -d '{"locations":["Chicago, IL","Austin, TX"],"limit":50}'
```

```jsonc
{ "synced": 33, "locations": ["Chicago, IL", "Austin, TX"],
  "requested": ["chicago", "austin"],
  "alerts": 5, "forecast_periods": 28, "skipped": [] }
```

**NWS does not geocode**, so city names resolve through a built-in coordinate
table. What you may type:

| Input | Resolves to |
|---|---|
| `"Chicago, IL"` | `Chicago, IL` |
| `"chicago"` | `Chicago, IL` — bare name, when it matches one city |
| `"chicago , il"` / `"CHICAGO,IL"` | `Chicago, IL` — spacing and case are folded |
| `"41.8800, -87.6300"` | `41.88,-87.63` |
| `"portland"`, if both Portlands were listed | *error* naming both, rather than a guess |

`GET /weather/locations` returns the canonical list; the sync form's picker is
populated from it, so adding a city to `_CITY_COORDS` needs no UI change.

Note the response distinguishes `requested` from `locations`. **The canonical
name is what gets stored** — it lands in the `location` column and forecast
document ids are hashed from it, so `"chicago"` and `"Chicago, IL"` must
converge before the write or the same forecast is filed twice under two names
that never merge.

`"alerts": 0` is a normal result, not a failure: it means those states have no
active weather alerts right now. Forecasts are always synced too, so the pipeline
never looks broken on a quiet day.

### 2. Vectorize

```bash
python notebooks/ingest_weather_embeddings.py
```

Reads **only unembedded rows**, via an anti-join:

```sql
SELECT d.id, d.narrative_text
FROM weather_documents d
LEFT JOIN weather_embeddings e ON e.document_id = d.id
WHERE e.id IS NULL
```

`LEFT JOIN` keeps every document whether or not it has a matching embedding, and
`e.id IS NULL` then keeps only the ones with no match — `e.id` is a `PRIMARY KEY`,
so a NULL there can only mean "no partner existed".

This filters *before* the model runs, which is the point: `model.encode()` is the
expensive step. Day-2's notebook reads its whole table every run and discards the
duplicates at write time with `ON CONFLICT DO NOTHING` — same end state, but the
embedding cost was already paid. Deduplicating after the fact cannot refund work
already done. `ON CONFLICT DO NOTHING` is kept here anyway as a second line of
defence, and the run reports any gap between chunks attempted and inserted.

### 3. Retrieve

```bash
curl -sX POST localhost:8000/weather/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"flash flood risk this weekend","top_k":5}'
```

```jsonc
{
  "query": "flash flood risk this weekend",
  "top_k": 5,
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "results": [
    { "location": "Austin, TX", "headline": "Flood Watch issued …",
      "chunk_text": "…", "similarity": 0.6213 }
  ]
}
```

| Edge case | Behaviour |
| --- | --- |
| `query` missing, not a string, or blank | `400 {"error": "query is required…"}`, checked **before** the model loads so a typo doesn't look like a hang |
| `top_k` absent / non-integer / out of range | Defaults to 5, clamped to **1–20** |
| `weather_embeddings` empty | `200` with `"results": []` and a `note` — an empty corpus is a valid state, not an error |

**Optional filters.** `source_type` (`"alert"` or `"forecast"`) and `location`
narrow the search. Both are additive — the assignment's `{query, top_k}` body
works unchanged. They power the filter bar in the UI.

One caveat worth knowing: a `WHERE` clause on a vector search is a **post-filter**.
pgvector walks the hnsw graph for nearest neighbours and *then* discards the ones
failing the predicate, so a very selective filter can return fewer than `top_k`
rows even when more matching documents exist. Harmless at this corpus size; a
large one would want a partial index per `source_type`.

---

## Scheduling the embedding job (optional)

Everything above runs by hand. To have the embedding step run on a schedule,
`databricks.yml` and `resources/ingest_weather_embeddings_job.yml` define an
Asset Bundle:

```bash
# set the workspace host in databricks.yml first
databricks bundle deploy -t dev
databricks bundle run ingest_weather_embeddings_job -t dev   # run once manually
```

The schedule ships **paused** — unpause it in the Workflows UI once a manual run
has succeeded.

Two deliberate differences from day-2's equivalent job:

- **Single node** (`num_workers: 0`). This notebook is pure Python — psycopg2 for
  read and write, sentence-transformers on the driver, no Spark anywhere. Day-2's
  job provisions two workers because it reads via `spark.read.jdbc` and embeds
  with `mapInPandas`. We do neither, so workers would sit idle and still be billed.
- **`base_parameters` keys are uppercase**, matching the notebook's widget names.
  Those names double as environment variables when the notebook runs as a plain
  script, so one config surface serves both execution contexts. A mismatched key
  is not an error — the widget silently falls back to its default, which is worse
  than failing.

**The job only embeds.** Nothing in it harvests from NWS — that's
`POST /weather/sync`. A run with nothing new exits cleanly having done nothing,
so check the printed document and chunk counts rather than the exit status.

## Adding a second data source

The pipeline is built so combining sources is configuration, not code. Alerts and
forecasts already share one `weather_documents` schema and one embedding table,
distinguished only by `source_type` — a plain `TEXT` column, so it accepts any
value the schema never has to change for.

**1 · Declare the new type.** `app.yaml`:

```yaml
- name: WEATHER_SOURCE_TYPES
  value: "alert,forecast,discussion"
```

`app.py` reads this into `SOURCE_TYPES` and `/weather/stats` publishes it, so the
UI's filter chips and the `/weather/search` whitelist both pick it up with no
code change. It is a whitelist rather than a pass-through because `source_type`
reaches a SQL `WHERE` clause.

**2 · If the source needs an API key**, give it its own secret scope — the block
is stubbed out in `setup_secrets.py`:

```python
w.secrets.create_scope(scope="weather-app-openweather")
w.secrets.put_secret(scope="weather-app-openweather", key="api-key",
                     string_value=getpass.getpass("Paste your API key: "))
w.secrets.put_acl(scope="weather-app-openweather",
                  principal="users", permission=workspace.AclPermission.READ)
```

Then in the new client module, mirroring day-2's `massive_client.py`:

```python
_SCOPE = os.environ.get("OPENWEATHER_SECRET_SCOPE", "weather-app-openweather")

def _get_api_key() -> str:
    secret = _w.secrets.get_secret(scope=_SCOPE, key="api-key")
    return base64.b64decode(secret.value).decode("utf-8")
```

Add the scope/key names to `app.yaml` so the deployed App can find them. **One
scope per source** — a leaked key stays contained to that source, and you can
grant the App access to some sources but not others.

**3 · Write a `normalize_*` function** returning the same document dict, with
`source_type` set to the new value. Nothing downstream changes: the same chunker,
the same model, the same table, the same `<=>` query. Retrieval filters by
`source_type` and the corpus is searchable across all sources at once.

What this does *not* handle: two sources describing the same event produce two
documents and two vectors, so a query can return near-duplicates. Deduplicating
across sources needs a similarity threshold at retrieval time, which isn't built.

## Verification

```sql
-- Counts line up and every embedding resolves to a document
SELECT (SELECT count(*) FROM weather_documents)  AS docs,
       (SELECT count(*) FROM weather_embeddings) AS chunks,
       (SELECT count(*) FROM weather_embeddings e
          LEFT JOIN weather_documents d ON d.id = e.document_id
         WHERE d.id IS NULL)                     AS orphans;   -- must be 0

-- The hnsw index is actually used. Look for
-- "Index Scan using idx_weather_embeddings_embedding".
-- A "Seq Scan" means opclass, operator, or query shape disagree.
EXPLAIN ANALYZE
SELECT id FROM weather_embeddings
ORDER BY embedding <=> (SELECT embedding FROM weather_embeddings LIMIT 1)
LIMIT 5;
```

**Retrieval sanity check.** The real test is whether results are *semantically*
right, not merely returned. With a Heat Advisory in the corpus, "dangerous heat"
should rank it first, and "flash flood risk" should score it low.

---

## Known limitations, and what I'd do next

- **Weather is a numeric domain wearing a text coat.** Embeddings shine on the
  narrative questions and add nothing over a `WHERE` clause for "what's the high
  today". A production version would route between the two rather than pretending
  vector search is always the answer.
- **Chunking is effectively inert** at this text length, as measured above. It is
  retained for pipeline compatibility and would matter immediately on a
  longer-form source — NOAA's Climate Prediction Center discussion products run
  to thousands of words and would exercise the window properly.
- **No recency weighting.** A forecast from four days ago ranks identically to one
  issued an hour ago. Weather is unusually time-sensitive, so a real system would
  blend similarity with `expires_at` — filtering expired alerts out entirely, or
  decaying the score by age.
- **Expired alerts are never cleaned up.** `/weather/sync` upserts but never
  deletes, so the corpus grows monotonically. A periodic
  `DELETE FROM weather_documents WHERE expires_at < now() - interval '30 days'`
  would keep it bounded (the FK cascade removes the vectors).
- **Cities are a hardcoded lookup table.** NWS takes coordinates only. A real
  version would call a geocoder (the Census Bureau's is free and needs no key).
- **The model loads inside the Flask process.** `sentence-transformers` pulls in
  torch (~800MB), which is heavy for an App container. It is loaded lazily and
  pinned to one thread, with the HuggingFace cache forced to `/tmp` since the
  container's home directory is not reliably writable. If a deployment OOMs, the
  fallback is to embed queries in a Databricks job and pass the vector in.
- **No retrieval quality measurement.** Nothing here reports recall@k or compares
  against a keyword baseline, so "the results look right" is currently an
  eyeball judgement. That is the first thing I would add given more time.

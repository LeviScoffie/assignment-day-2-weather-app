# SQL Setup Files for Lakebase

Run these by hand in the Databricks SQL Editor, against the Lakebase instance,
**before** running `/weather/sync` or the ingest script.

## Setup order

### 1. `01_setup_weather_documents.sql`
Creates `weather_documents` — the raw NWS alerts and forecast periods, one row
per piece of embeddable free text.

`app.py` also creates this table on demand via `ensure_weather_documents_table()`,
so the app will not fall over if you skip this step. The file exists so the
schema is reviewable in one place, and so the indexes get created too.

### 2. `02_setup_weather_embeddings.sql`
Creates `weather_embeddings` with a `VECTOR(384)` column and the hnsw index.

**This one is not optional.** It carries `CREATE EXTENSION vector`, the pgvector
`VECTOR` type, and the hnsw index — none of which belong in a request handler.

The dimension is written as a literal `384` rather than day-2's `{{EMBEDDING_DIM}}`
placeholder. One model is pinned for this project (`all-MiniLM-L6-v2`), and a
placeholder you must remember to hand-replace is a footgun. If you change models,
change the number here and in `EMBEDDING_MODEL_NAME`:

| Model | Dimensions |
| --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 |
| `sentence-transformers/all-mpnet-base-v2` | 768 |
| `BAAI/bge-small-en-v1.5` | 384 |
| `BAAI/bge-base-en-v1.5` | 768 |
| `BAAI/bge-large-en-v1.5` | 1024 |

## Why manual setup?

`CREATE EXTENSION` needs privileges an application role often lacks, and pgvector
DDL is exactly what day-2 documents as unreliable through automated paths. Keeping
schema changes that require elevated rights out of the request path means a route
can never half-migrate your database.

## No post-processing step

Day-2 requires a follow-up `UPDATE ... SET embedding = embedding::vector` after
its notebook runs, because it writes `double precision[]` arrays and casts
afterwards. This pipeline writes `VECTOR` directly — the ingest script casts with
`%s::vector` at insert time — so there is nothing to fix up afterwards.

Note the literal format differs between the two routes: `::vector` takes **square**
brackets (`'[0.1,0.2]'`), while day-2's `::double precision[]` takes **curly**
braces (`'{0.1,0.2}'`).

## Verify

```sql
SELECT (SELECT count(*) FROM weather_documents)  AS docs,
       (SELECT count(*) FROM weather_embeddings) AS chunks,
       (SELECT count(*) FROM weather_embeddings e
          LEFT JOIN weather_documents d ON d.id = e.document_id
         WHERE d.id IS NULL)                     AS orphans;   -- must be 0
```

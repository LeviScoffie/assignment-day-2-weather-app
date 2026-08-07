-- Raw weather documents harvested from the National Weather Service API.
--
-- One row per embeddable piece of free text: an active alert, or a single
-- period of a multi-day forecast. Mirrors ticker_news_documents from the day-2
-- news pipeline - flattened columns for querying, plus the whole raw API object
-- in `payload` so nothing is lost.
--
-- Run this in the Databricks SQL Editor against the Lakebase instance.

CREATE TABLE IF NOT EXISTS weather_documents (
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
);

-- `location` is the partition/filter key, playing the role `ticker` plays in
-- the news tables.
CREATE INDEX IF NOT EXISTS idx_weather_documents_location
ON weather_documents (location);

CREATE INDEX IF NOT EXISTS idx_weather_documents_source_type
ON weather_documents (source_type);

-- Verify.
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 'weather_documents'
ORDER BY ordinal_position;

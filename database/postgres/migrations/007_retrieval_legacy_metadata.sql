-- Preserve audit fields produced by the legacy retrieval pipeline while the
-- new RRF/reranking score fields remain authoritative.  This is operational
-- compatibility only: it adds no billing, subscription, payment, or usage
-- accounting data.

ALTER TABLE retrieval_runs
    ADD COLUMN legacy_metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

ALTER TABLE retrieval_candidates
    ADD COLUMN legacy_metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

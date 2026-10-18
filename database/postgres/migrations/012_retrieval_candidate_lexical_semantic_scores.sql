-- retrieval_candidates recorded rrf/rerank/final scores but silently dropped
-- the lexical and semantic component scores the processor already computed
-- and attempted to pass through.  Without them, a retrieval regression (a
-- dominant, correct candidate rejected by remote review) could only be
-- diagnosed by cross-referencing the final score against opaque final-only
-- numbers; the individual signals that produced it were unrecoverable after
-- the fact.

ALTER TABLE retrieval_candidates
    ADD COLUMN lexical_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    ADD COLUMN semantic_score DOUBLE PRECISION NOT NULL DEFAULT 0;

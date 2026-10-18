-- r29: upsert_learned_memory()'s PostgreSQL identity lookup was missing
-- target_note_id (SQLite's equivalent already includes it, treating a NULL
-- target as its own bucket via COALESCE(target_note_id,-1)). Without it,
-- the same (kind, normalized_key) pair — e.g. an "artifact_feedback"
-- memory keyed on a search query's own text — matched across UNRELATED
-- notes: reusing the same query phrase against a different note later
-- silently overwrote the first memory's target_note_id and blended their
-- reinforcement_count/rejection_count together. Postgres' own unique index
-- had the identical gap, since NULL columns are never considered equal to
-- each other by a plain UNIQUE index, so adding target_note_id directly
-- would have let unlimited NULL-target rows coexist instead of colliding
-- into one identity the way SQLite's COALESCE sentinel does — the
-- expression index below reproduces that same NULL-collapsing behavior
-- with a reserved all-zero UUID standing in for "no target note".
DROP INDEX learned_memories_active_identity_idx;

CREATE UNIQUE INDEX learned_memories_active_identity_idx
    ON learned_memories (
        tenant_id,
        kind,
        normalized_key,
        COALESCE(target_note_id, '00000000-0000-0000-0000-000000000000'::uuid)
    )
    WHERE status = 'active';

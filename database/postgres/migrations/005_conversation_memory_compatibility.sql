-- Preserve the existing application contracts while UUID keys and tenant RLS
-- remain authoritative.  These are operational/context fields only; this
-- migration intentionally adds no billing, subscription, entitlement, or
-- usage-accounting data.

ALTER TABLE assistant_tasks DROP CONSTRAINT IF EXISTS assistant_tasks_status_check;
ALTER TABLE assistant_tasks
    ADD CONSTRAINT assistant_tasks_status_check
    CHECK (status IN ('active', 'completed', 'cancelled', 'expired', 'superseded'));

ALTER TABLE temporal_items
    ADD COLUMN start_at TIMESTAMPTZ,
    ADD COLUMN end_at TIMESTAMPTZ,
    ADD COLUMN all_day BOOLEAN NOT NULL DEFAULT false,
    ADD COLUMN timezone TEXT NOT NULL DEFAULT 'Asia/Taipei',
    ADD COLUMN original_expression TEXT NOT NULL DEFAULT '',
    ADD COLUMN confidence DOUBLE PRECISION,
    ADD COLUMN deleted_at TIMESTAMPTZ;

CREATE INDEX temporal_items_scope_active_time_idx
    ON temporal_items (tenant_id, status, due_at, start_at)
    WHERE deleted_at IS NULL;

ALTER TABLE learned_memories
    ADD COLUMN memory_key TEXT NOT NULL DEFAULT '',
    ADD COLUMN target_note_id UUID,
    ADD COLUMN reinforcement_count INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN rejection_count INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN source_message_id TEXT;

ALTER TABLE learned_memories
    ADD CONSTRAINT learned_memories_target_note_fk
    FOREIGN KEY (tenant_id, target_note_id)
    REFERENCES notes(tenant_id, id) ON DELETE RESTRICT;

CREATE INDEX learned_memories_scope_target_idx
    ON learned_memories (tenant_id, target_note_id)
    WHERE status = 'active';

ALTER TABLE dialogue_references
    ADD COLUMN payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN expires_at TIMESTAMPTZ;

CREATE INDEX dialogue_references_scope_expiry_idx
    ON dialogue_references (tenant_id, expires_at);

CREATE UNIQUE INDEX conversation_sessions_one_scope_idx
    ON conversation_sessions (tenant_id);

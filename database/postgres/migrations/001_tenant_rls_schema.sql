-- PostgreSQL production schema for LINE AI Notebook.
--
-- This migration is deliberately separate from the legacy SQLite schema. Run
-- it with a migration role before switching the service to APP_ENVIRONMENT=
-- production. The application role must not be a superuser and must not have
-- BYPASSRLS.

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS app;

DO $$
BEGIN
    CREATE TYPE app.tenant_scope_type AS ENUM ('direct', 'group', 'room');
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

CREATE TABLE IF NOT EXISTS app.schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    checksum TEXT NOT NULL
);

-- The service sets these per transaction through SET LOCAL. A missing or
-- malformed setting produces NULL / an error, never an unscoped result.
CREATE OR REPLACE FUNCTION app.current_tenant_id()
RETURNS UUID
LANGUAGE sql
STABLE
AS $$
    SELECT NULLIF(current_setting('app.tenant_id', true), '')::UUID
$$;

CREATE OR REPLACE FUNCTION app.current_actor_user_id()
RETURNS UUID
LANGUAGE sql
STABLE
AS $$
    SELECT NULLIF(current_setting('app.actor_user_id', true), '')::UUID
$$;

CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    line_user_id TEXT NOT NULL UNIQUE,
    display_name TEXT,
    timezone TEXT NOT NULL DEFAULT 'Asia/Taipei',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at TIMESTAMPTZ
);

CREATE TABLE tenant_scopes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    scope_type app.tenant_scope_type NOT NULL,
    line_scope_id TEXT NOT NULL,
    direct_user_id UUID REFERENCES users(id) ON DELETE RESTRICT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    archived_at TIMESTAMPTZ,
    UNIQUE (scope_type, line_scope_id),
    CHECK (
        (scope_type = 'direct' AND direct_user_id IS NOT NULL)
        OR (scope_type IN ('group', 'room') AND direct_user_id IS NULL)
    )
);

CREATE UNIQUE INDEX tenant_scopes_one_direct_scope_per_user
    ON tenant_scopes(direct_user_id)
    WHERE scope_type = 'direct';

CREATE TABLE tenant_memberships (
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    member_role TEXT NOT NULL DEFAULT 'member'
        CHECK (member_role IN ('owner', 'member')),
    joined_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    left_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, user_id)
);

-- All content-bearing and workflow records carry tenant_id. Composite foreign
-- keys prevent a record in one scope from referring to an object in another.
CREATE TABLE notes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    created_by_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    webhook_event_id TEXT,
    line_message_id TEXT,
    kind TEXT NOT NULL CHECK (kind IN ('text', 'image', 'file', 'link', 'audio', 'video')),
    original_text TEXT NOT NULL DEFAULT '',
    extracted_text TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    file_name TEXT,
    mime_type TEXT,
    file_size BIGINT CHECK (file_size IS NULL OR file_size >= 0),
    sha256 TEXT,
    storage_provider TEXT,
    storage_reference JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'processing'
        CHECK (status IN ('processing', 'ready', 'failed', 'deleted')),
    error_message TEXT,
    importance_score DOUBLE PRECISION NOT NULL DEFAULT 0
        CHECK (importance_score >= 0 AND importance_score <= 1),
    valid_from TIMESTAMPTZ,
    valid_until TIMESTAMPTZ,
    superseded_by UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at TIMESTAMPTZ,
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, line_message_id),
    FOREIGN KEY (tenant_id, superseded_by) REFERENCES notes(tenant_id, id)
        DEFERRABLE INITIALLY DEFERRED
);

CREATE INDEX notes_scope_created_idx ON notes (tenant_id, created_at DESC);
CREATE INDEX notes_scope_sha_idx ON notes (tenant_id, sha256) WHERE sha256 IS NOT NULL;

CREATE TABLE note_assets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL,
    note_id UUID NOT NULL,
    storage_provider TEXT NOT NULL,
    storage_reference JSONB NOT NULL,
    file_name TEXT,
    mime_type TEXT,
    file_size BIGINT CHECK (file_size IS NULL OR file_size >= 0),
    sha256 TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at TIMESTAMPTZ,
    UNIQUE (tenant_id, note_id),
    FOREIGN KEY (tenant_id, note_id) REFERENCES notes(tenant_id, id) ON DELETE CASCADE
);

CREATE TABLE content_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL,
    note_id UUID NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    content TEXT NOT NULL,
    content_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('simple', content)
    ) STORED,
    -- Dimensions are validated against the embedding metadata rather than
    -- hard-coded here so a deliberate model migration can coexist during
    -- reindexing.  pgvector remains the authoritative similarity index.
    embedding VECTOR,
    embedding_provider TEXT,
    embedding_model TEXT,
    embedding_dimensions INTEGER,
    index_version INTEGER NOT NULL DEFAULT 1,
    importance_score DOUBLE PRECISION NOT NULL DEFAULT 0
        CHECK (importance_score >= 0 AND importance_score <= 1),
    valid_from TIMESTAMPTZ,
    valid_until TIMESTAMPTZ,
    superseded_by UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, note_id, ordinal),
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, note_id) REFERENCES notes(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, superseded_by) REFERENCES content_chunks(tenant_id, id)
        DEFERRABLE INITIALLY DEFERRED,
    CHECK (
        (embedding IS NULL AND embedding_provider IS NULL AND embedding_model IS NULL)
        OR (embedding IS NOT NULL AND embedding_provider IS NOT NULL AND embedding_model IS NOT NULL)
    ),
    CHECK (embedding_dimensions IS NULL OR embedding_dimensions > 0)
);

CREATE INDEX content_chunks_scope_note_idx
    ON content_chunks (tenant_id, note_id, ordinal);
CREATE INDEX content_chunks_tsv_idx ON content_chunks USING GIN (content_tsv);
-- pgvector only permits HNSW/IVFFlat indexes on a fixed-dimension vector.
-- This service deliberately accepts more than one embedding model while a
-- reindex is in progress, so use a scope-and-model identity index to narrow
-- the pgvector distance scan without rejecting valid legacy embeddings.
CREATE INDEX content_chunks_scope_embedding_identity_idx
    ON content_chunks (tenant_id, embedding_provider, embedding_model, embedding_dimensions)
    WHERE embedding IS NOT NULL;

CREATE TABLE conversation_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    last_intent TEXT,
    last_activity_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id)
);

CREATE TABLE conversation_turns (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL,
    session_id UUID,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    content TEXT NOT NULL,
    source_message_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, role, source_message_id),
    FOREIGN KEY (tenant_id, session_id)
        REFERENCES conversation_sessions(tenant_id, id) ON DELETE RESTRICT
);

CREATE INDEX conversation_turns_scope_recent_idx
    ON conversation_turns (tenant_id, created_at DESC);

CREATE TABLE conversation_contexts (
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    context_key TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    expires_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, context_key)
);

CREATE TABLE conversation_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    event_type TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    intent TEXT,
    entities JSONB NOT NULL DEFAULT '{}'::jsonb,
    action_status TEXT,
    source_message_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, role, source_message_id)
);

CREATE INDEX conversation_events_scope_recent_idx
    ON conversation_events (tenant_id, created_at DESC);

CREATE TABLE response_receipts (
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    source_message_id TEXT NOT NULL,
    response_text TEXT NOT NULL,
    intent TEXT,
    action_status TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, source_message_id)
);

CREATE TABLE assistant_tasks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    task_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'completed', 'cancelled', 'expired')),
    slots JSONB NOT NULL DEFAULT '{}'::jsonb,
    missing_slots JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_line_message_id TEXT,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);

CREATE UNIQUE INDEX assistant_tasks_one_active_scope_idx
    ON assistant_tasks (tenant_id) WHERE status = 'active';

CREATE TABLE reminders (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    created_by_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    source_line_message_id TEXT,
    content TEXT NOT NULL,
    due_at TIMESTAMPTZ NOT NULL,
    timezone TEXT NOT NULL DEFAULT 'Asia/Taipei',
    target_line_user_id TEXT,
    resolution JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'scheduled'
        CHECK (status IN ('scheduled', 'queued', 'leased', 'sending', 'sent', 'failed', 'cancelled')),
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    sent_at TIMESTAMPTZ,
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, source_line_message_id)
);

CREATE INDEX reminders_scope_due_idx
    ON reminders (tenant_id, status, due_at);

CREATE TABLE reminder_deliveries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL,
    reminder_id UUID NOT NULL,
    line_target_id TEXT NOT NULL,
    payload JSONB NOT NULL,
    retry_key UUID NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'scheduled'
        CHECK (status IN ('scheduled', 'queued', 'leased', 'sending', 'sent', 'failed', 'cancelled')),
    available_at TIMESTAMPTZ NOT NULL,
    lease_until TIMESTAMPTZ,
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    first_attempt_at TIMESTAMPTZ,
    last_attempt_at TIMESTAMPTZ,
    accepted_at TIMESTAMPTZ,
    sent_at TIMESTAMPTZ,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, reminder_id),
    FOREIGN KEY (tenant_id, reminder_id)
        REFERENCES reminders(tenant_id, id) ON DELETE CASCADE
);

CREATE INDEX reminder_deliveries_ready_idx
    ON reminder_deliveries (status, available_at, id)
    WHERE status IN ('scheduled', 'queued');
CREATE INDEX reminder_deliveries_expired_lease_idx
    ON reminder_deliveries (lease_until)
    WHERE status IN ('leased', 'sending');

CREATE TABLE reminder_delivery_attempts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL,
    delivery_id UUID NOT NULL,
    attempt_number INTEGER NOT NULL CHECK (attempt_number > 0),
    outcome TEXT NOT NULL CHECK (outcome IN ('accepted', 'sent', 'retryable_failure', 'permanent_failure')),
    error_message TEXT,
    attempted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, delivery_id)
        REFERENCES reminder_deliveries(tenant_id, id) ON DELETE CASCADE,
    UNIQUE (tenant_id, delivery_id, attempt_number)
);

CREATE TABLE webhook_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    payload JSONB NOT NULL,
    received_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, event_id)
);

CREATE TABLE jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    job_type TEXT NOT NULL DEFAULT 'line_event',
    payload JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'leased', 'processing', 'completed', 'failed', 'cancelled')),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    lease_until TIMESTAMPTZ,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, event_id)
);

CREATE INDEX jobs_ready_idx ON jobs (status, available_at, id)
    WHERE status = 'queued';

CREATE TABLE retrieval_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    original_query TEXT NOT NULL,
    rewritten_query TEXT,
    source_kinds TEXT[] NOT NULL DEFAULT '{}',
    historical_query BOOLEAN NOT NULL DEFAULT false,
    outcome TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id)
);

CREATE TABLE retrieval_candidates (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL,
    retrieval_run_id UUID NOT NULL,
    note_id UUID,
    chunk_id UUID,
    source_kind TEXT NOT NULL,
    retrieval_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    rerank_score DOUBLE PRECISION,
    freshness_bonus DOUBLE PRECISION NOT NULL DEFAULT 0,
    importance_bonus DOUBLE PRECISION NOT NULL DEFAULT 0,
    temporal_match_bonus DOUBLE PRECISION NOT NULL DEFAULT 0,
    stale_penalty DOUBLE PRECISION NOT NULL DEFAULT 0,
    conflict_penalty DOUBLE PRECISION NOT NULL DEFAULT 0,
    superseded_penalty DOUBLE PRECISION NOT NULL DEFAULT 0,
    final_score DOUBLE PRECISION,
    selected_for_context BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, retrieval_run_id)
        REFERENCES retrieval_runs(tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, note_id) REFERENCES notes(tenant_id, id) ON DELETE RESTRICT,
    FOREIGN KEY (tenant_id, chunk_id) REFERENCES content_chunks(tenant_id, id) ON DELETE RESTRICT
);

CREATE INDEX retrieval_candidates_scope_run_idx
    ON retrieval_candidates (tenant_id, retrieval_run_id, final_score DESC NULLS LAST);

CREATE TABLE learned_memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    created_by_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    kind TEXT NOT NULL CHECK (kind IN ('preference', 'alias', 'fact', 'artifact_feedback')),
    normalized_key TEXT NOT NULL,
    value TEXT NOT NULL,
    evidence JSONB NOT NULL DEFAULT '{}'::jsonb,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (confidence BETWEEN 0 AND 1),
    importance_score DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (importance_score BETWEEN 0 AND 1),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'retracted', 'superseded')),
    superseded_by UUID,
    valid_from TIMESTAMPTZ,
    valid_until TIMESTAMPTZ,
    last_used_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, superseded_by)
        REFERENCES learned_memories(tenant_id, id) DEFERRABLE INITIALLY DEFERRED
);

CREATE UNIQUE INDEX learned_memories_active_identity_idx
    ON learned_memories (tenant_id, kind, normalized_key)
    WHERE status = 'active';

CREATE TABLE temporal_items (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    note_id UUID,
    item_type TEXT NOT NULL,
    title TEXT NOT NULL,
    due_at TIMESTAMPTZ,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, note_id) REFERENCES notes(tenant_id, id) ON DELETE RESTRICT
);

CREATE TABLE dialogue_references (
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    reference_key TEXT NOT NULL,
    note_id UUID,
    reminder_id UUID,
    temporal_item_id UUID,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, reference_key),
    FOREIGN KEY (tenant_id, note_id) REFERENCES notes(tenant_id, id) ON DELETE RESTRICT,
    FOREIGN KEY (tenant_id, reminder_id) REFERENCES reminders(tenant_id, id) ON DELETE RESTRICT
);

CREATE TABLE operation_log (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    operation TEXT NOT NULL,
    target_kind TEXT NOT NULL,
    target_id UUID,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    idempotency_key TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE storage_deletions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL,
    note_id UUID NOT NULL,
    storage_reference JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'leased', 'sending', 'completed', 'failed', 'cancelled')),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    lease_until TIMESTAMPTZ,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    FOREIGN KEY (tenant_id, note_id) REFERENCES notes(tenant_id, id) ON DELETE CASCADE,
    UNIQUE (tenant_id, note_id)
);

CREATE TABLE data_export_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    requested_by_user_id UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'processing', 'completed', 'failed', 'cancelled')),
    storage_reference JSONB,
    expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);

CREATE TABLE data_deletion_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    requested_by_user_id UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'awaiting_grace_period', 'processing', 'completed', 'cancelled', 'failed')),
    requested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    execute_after TIMESTAMPTZ NOT NULL,
    completed_at TIMESTAMPTZ,
    last_error TEXT
);

-- Enforce the product boundary: data export and deletion are only available
-- for a direct user scope. Group/room governance is deliberately unavailable.
CREATE OR REPLACE FUNCTION app.assert_direct_data_governance_scope()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    direct_user UUID;
BEGIN
    SELECT direct_user_id INTO direct_user
    FROM tenant_scopes
    WHERE id = NEW.tenant_id AND scope_type = 'direct';
    IF direct_user IS NULL OR direct_user <> NEW.requested_by_user_id THEN
        RAISE EXCEPTION 'data governance is only available to the direct scope owner';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER data_export_direct_scope_only
    BEFORE INSERT OR UPDATE OF tenant_id, requested_by_user_id ON data_export_requests
    FOR EACH ROW EXECUTE FUNCTION app.assert_direct_data_governance_scope();
CREATE TRIGGER data_deletion_direct_scope_only
    BEFORE INSERT OR UPDATE OF tenant_id, requested_by_user_id ON data_deletion_requests
    FOR EACH ROW EXECUTE FUNCTION app.assert_direct_data_governance_scope();

-- Tenant RLS applies to every tenant-bearing table. FORCE ROW LEVEL SECURITY
-- protects against accidental owner bypass; deployment must still use a
-- non-superuser application role without BYPASSRLS.
DO $$
DECLARE
    table_name TEXT;
BEGIN
    FOREACH table_name IN ARRAY ARRAY[
        'notes', 'note_assets', 'content_chunks', 'conversation_sessions',
        'conversation_turns', 'conversation_contexts', 'conversation_events',
        'response_receipts', 'assistant_tasks', 'reminders',
        'reminder_deliveries', 'reminder_delivery_attempts', 'webhook_events',
        'jobs', 'retrieval_runs', 'retrieval_candidates', 'learned_memories',
        'temporal_items', 'dialogue_references', 'operation_log',
        'storage_deletions', 'data_export_requests', 'data_deletion_requests',
        'tenant_memberships'
    ]
    LOOP
        EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY', table_name);
        EXECUTE format('ALTER TABLE public.%I FORCE ROW LEVEL SECURITY', table_name);
        EXECUTE format(
            'CREATE POLICY tenant_isolation ON public.%I '
            || 'USING (tenant_id = app.current_tenant_id()) '
            || 'WITH CHECK (tenant_id = app.current_tenant_id())',
            table_name
        );
    END LOOP;
END $$;

ALTER TABLE tenant_scopes ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_scopes FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_scope_isolation ON tenant_scopes
    USING (id = app.current_tenant_id())
    WITH CHECK (id = app.current_tenant_id());

ALTER TABLE users ENABLE ROW LEVEL SECURITY;
ALTER TABLE users FORCE ROW LEVEL SECURITY;
CREATE POLICY user_actor_isolation ON users
    USING (id = app.current_actor_user_id())
    WITH CHECK (id = app.current_actor_user_id());

-- This query is a deployment/readiness check. It must return every listed
-- table with rowsecurity=true and forcerowsecurity=true before cutover.
CREATE OR REPLACE VIEW app.rls_status AS
SELECT c.relname AS table_name, c.relrowsecurity AS row_security_enabled,
       c.relforcerowsecurity AS row_security_forced
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public'
  AND c.relname IN (
      'users', 'tenant_scopes', 'tenant_memberships', 'notes', 'note_assets',
      'content_chunks', 'conversation_sessions', 'conversation_turns',
      'conversation_contexts', 'conversation_events', 'response_receipts',
      'assistant_tasks', 'reminders', 'reminder_deliveries',
      'reminder_delivery_attempts', 'webhook_events', 'jobs',
      'retrieval_runs', 'retrieval_candidates', 'learned_memories',
      'temporal_items', 'dialogue_references', 'operation_log',
      'storage_deletions', 'data_export_requests', 'data_deletion_requests'
  )
ORDER BY c.relname;

COMMIT;

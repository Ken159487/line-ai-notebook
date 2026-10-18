-- Tenant-scope the remaining operational state that existed in the legacy
-- SQLite implementation.  These tables intentionally contain no billing,
-- subscription, payment, entitlement, or usage accounting data.

CREATE TABLE pending_actions (
    tenant_id UUID PRIMARY KEY REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    action TEXT NOT NULL,
    note_id UUID NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, note_id) REFERENCES notes(tenant_id, id) ON DELETE CASCADE
);

CREATE TABLE chat_members (
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    member_user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    member_line_user_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, member_user_id),
    UNIQUE (tenant_id, member_line_user_id)
);

CREATE INDEX chat_members_scope_name_idx
    ON chat_members (tenant_id, normalized_name, display_name);

CREATE TABLE pending_chat_messages (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    sender_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    sender_line_user_id TEXT,
    line_message_id TEXT NOT NULL,
    webhook_event_id TEXT,
    message_type TEXT NOT NULL,
    text_content TEXT NOT NULL DEFAULT '',
    file_name TEXT,
    file_size BIGINT CHECK (file_size IS NULL OR file_size >= 0),
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    storage_reference JSONB,
    consumed_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, line_message_id)
);

CREATE INDEX pending_chat_messages_scope_active_idx
    ON pending_chat_messages (tenant_id, created_at DESC)
    WHERE consumed_at IS NULL;
CREATE INDEX pending_chat_messages_expiry_idx
    ON pending_chat_messages (expires_at);

CREATE TABLE pending_chat_actions (
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    action_key TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, action_key)
);

CREATE INDEX pending_chat_actions_expiry_idx ON pending_chat_actions (expires_at);

-- General scheduled LINE deliveries (for example a sticker delivery) use the
-- same durable state semantics as reminder deliveries.  Reminder deliveries
-- themselves stay in reminder_deliveries so their one-delivery-per-reminder
-- invariant remains explicit.
CREATE TABLE delivery_outbox (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    reminder_id UUID,
    kind TEXT NOT NULL,
    payload JSONB NOT NULL,
    idempotency_key UUID NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'scheduled'
        CHECK (status IN ('scheduled', 'queued', 'leased', 'sending', 'sent', 'failed', 'cancelled')),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    available_at TIMESTAMPTZ NOT NULL,
    lease_until TIMESTAMPTZ,
    first_attempt_at TIMESTAMPTZ,
    last_attempt_at TIMESTAMPTZ,
    accepted_at TIMESTAMPTZ,
    sent_at TIMESTAMPTZ,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, reminder_id)
        REFERENCES reminders(tenant_id, id) ON DELETE CASCADE
);

CREATE INDEX delivery_outbox_ready_idx
    ON delivery_outbox (status, available_at, id)
    WHERE status IN ('scheduled', 'queued');
CREATE INDEX delivery_outbox_expired_lease_idx
    ON delivery_outbox (lease_until)
    WHERE status IN ('leased', 'sending');

CREATE TABLE delivery_attempts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL,
    outbox_id UUID NOT NULL,
    attempt_number INTEGER NOT NULL CHECK (attempt_number > 0),
    outcome TEXT NOT NULL CHECK (outcome IN ('accepted', 'sent', 'retryable_failure', 'permanent_failure')),
    error_message TEXT,
    attempted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, outbox_id)
        REFERENCES delivery_outbox(tenant_id, id) ON DELETE CASCADE,
    UNIQUE (tenant_id, outbox_id, attempt_number)
);

CREATE TABLE tool_proposals (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    source_message_id TEXT,
    intent TEXT NOT NULL,
    proposal JSONB NOT NULL DEFAULT '{}'::jsonb,
    evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
    confidence DOUBLE PRECISION CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
    model TEXT,
    prompt_version TEXT,
    status TEXT NOT NULL DEFAULT 'proposed',
    rejection_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, source_message_id)
);

CREATE TABLE tool_executions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    proposal_id UUID,
    actor_user_id UUID REFERENCES users(id) ON DELETE SET NULL,
    action TEXT NOT NULL,
    target_kind TEXT,
    target_id TEXT,
    arguments JSONB NOT NULL DEFAULT '{}'::jsonb,
    idempotency_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    result JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    FOREIGN KEY (tenant_id, proposal_id)
        REFERENCES tool_proposals(tenant_id, id) ON DELETE RESTRICT,
    UNIQUE (tenant_id, idempotency_key)
);

DO $$
DECLARE
    table_name TEXT;
BEGIN
    FOREACH table_name IN ARRAY ARRAY[
        'pending_actions', 'chat_members', 'pending_chat_messages',
        'pending_chat_actions', 'delivery_outbox', 'delivery_attempts',
        'tool_proposals', 'tool_executions'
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
      'storage_deletions', 'data_export_requests', 'data_deletion_requests',
      'pending_actions', 'chat_members', 'pending_chat_messages',
      'pending_chat_actions', 'delivery_outbox', 'delivery_attempts',
      'tool_proposals', 'tool_executions'
  )
ORDER BY c.relname;

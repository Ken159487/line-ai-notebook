-- Outbound message IDs for the bot's own note save-confirmation sends, so a
-- LINE quote-reply to the bot's own message can resolve back to the note it
-- confirmed. Previously nothing recorded outbound message ids at all, so a
-- quote of the bot's own message was indistinguishable from an unrelated new
-- message, in both group and direct chats.

CREATE TABLE outbound_note_messages (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenant_scopes(id) ON DELETE CASCADE,
    line_message_id TEXT NOT NULL,
    note_id UUID NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, line_message_id),
    FOREIGN KEY (tenant_id, note_id) REFERENCES notes(tenant_id, id) ON DELETE CASCADE
);

DO $$
BEGIN
    ALTER TABLE public.outbound_note_messages ENABLE ROW LEVEL SECURITY;
    ALTER TABLE public.outbound_note_messages FORCE ROW LEVEL SECURITY;
    CREATE POLICY tenant_isolation ON public.outbound_note_messages
        USING (tenant_id = app.current_tenant_id())
        WITH CHECK (tenant_id = app.current_tenant_id());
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
      'tool_proposals', 'tool_executions', 'outbound_note_messages'
  )
ORDER BY c.relname;

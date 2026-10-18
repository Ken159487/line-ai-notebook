-- The worker control plane is deliberately tiny and auditable.  A worker must
-- discover due work across tenants before it can set that tenant's RLS context.
-- These SECURITY DEFINER functions do only that atomic claim; every subsequent
-- read/write uses the returned tenant in a normal forced-RLS transaction.

CREATE OR REPLACE FUNCTION app.claim_next_job(
    maximum_attempts INTEGER,
    lease_seconds INTEGER DEFAULT 120
)
RETURNS TABLE (
    id UUID,
    tenant_id UUID,
    scope_type app.tenant_scope_type,
    line_scope_id TEXT,
    event_id TEXT,
    payload JSONB,
    attempt_count INTEGER,
    lease_until TIMESTAMPTZ,
    available_at TIMESTAMPTZ
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, app
AS $$
BEGIN
    UPDATE public.jobs AS expired
    SET status = 'queued', lease_until = NULL, updated_at = now()
    WHERE expired.status IN ('leased', 'processing')
      AND expired.lease_until < now();

    RETURN QUERY
    WITH candidate AS (
        SELECT queued.id
        FROM public.jobs AS queued
        WHERE queued.status = 'queued'
          AND queued.available_at <= now()
          AND queued.attempt_count < maximum_attempts
        ORDER BY queued.available_at, queued.id
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    ), claimed AS (
        UPDATE public.jobs AS job
        SET status = 'processing',
            attempt_count = job.attempt_count + 1,
            lease_until = now() + make_interval(secs => lease_seconds),
            updated_at = now()
        FROM candidate
        WHERE job.id = candidate.id
        RETURNING job.id, job.tenant_id, job.event_id, job.payload,
                  job.attempt_count, job.lease_until, job.available_at
    )
    SELECT claimed.id, claimed.tenant_id, scope.scope_type, scope.line_scope_id,
           claimed.event_id, claimed.payload, claimed.attempt_count,
           claimed.lease_until, claimed.available_at
    FROM claimed
    JOIN public.tenant_scopes AS scope ON scope.id = claimed.tenant_id;
END;
$$;

CREATE OR REPLACE FUNCTION app.claim_next_delivery(
    maximum_attempts INTEGER,
    lease_seconds INTEGER DEFAULT 60
)
RETURNS TABLE (
    delivery_source TEXT,
    id UUID,
    tenant_id UUID,
    scope_type app.tenant_scope_type,
    line_scope_id TEXT,
    line_target_id TEXT,
    kind TEXT,
    payload JSONB,
    retry_key TEXT,
    attempt_count INTEGER,
    lease_until TIMESTAMPTZ,
    available_at TIMESTAMPTZ
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, app
AS $$
BEGIN
    UPDATE public.reminder_deliveries AS expired
    SET status = 'queued', lease_until = NULL, updated_at = now()
    WHERE expired.status IN ('leased', 'sending')
      AND expired.lease_until < now();
    UPDATE public.reminders AS reminder
    SET status = 'queued', updated_at = now()
    FROM public.reminder_deliveries AS delivery
    WHERE delivery.reminder_id = reminder.id
      AND delivery.status = 'queued'
      AND reminder.status IN ('leased', 'sending');
    UPDATE public.reminder_deliveries
    SET status = 'queued', updated_at = now()
    WHERE status = 'scheduled' AND available_at <= now();

    RETURN QUERY
    WITH candidate AS (
        SELECT delivery.id
        FROM public.reminder_deliveries AS delivery
        WHERE delivery.status = 'queued'
          AND delivery.available_at <= now()
          AND delivery.attempt_count < maximum_attempts
        ORDER BY delivery.available_at, delivery.id
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    ), claimed AS (
        UPDATE public.reminder_deliveries AS delivery
        SET status = 'leased',
            attempt_count = delivery.attempt_count + 1,
            lease_until = now() + make_interval(secs => lease_seconds),
            first_attempt_at = COALESCE(delivery.first_attempt_at, now()),
            last_attempt_at = now(),
            updated_at = now()
        FROM candidate
        WHERE delivery.id = candidate.id
        RETURNING delivery.id, delivery.tenant_id, delivery.reminder_id,
                  delivery.line_target_id, delivery.payload, delivery.retry_key::TEXT,
                  delivery.attempt_count, delivery.lease_until, delivery.available_at
    ), marked_reminder AS (
        UPDATE public.reminders AS reminder
        SET status = 'leased', updated_at = now()
        FROM claimed
        WHERE reminder.id = claimed.reminder_id
          AND reminder.status IN ('scheduled', 'queued')
        RETURNING reminder.id
    )
    SELECT 'reminder'::TEXT, claimed.id, claimed.tenant_id,
           scope.scope_type, scope.line_scope_id, claimed.line_target_id,
           'reminder'::TEXT, claimed.payload,
           claimed.retry_key, claimed.attempt_count, claimed.lease_until,
           claimed.available_at
    FROM claimed
    JOIN public.tenant_scopes AS scope ON scope.id = claimed.tenant_id;
    IF FOUND THEN
        RETURN;
    END IF;

    UPDATE public.delivery_outbox AS expired
    SET status = 'queued', lease_until = NULL, updated_at = now()
    WHERE expired.status IN ('leased', 'sending')
      AND expired.lease_until < now();
    UPDATE public.delivery_outbox
    SET status = 'queued', updated_at = now()
    WHERE status = 'scheduled' AND available_at <= now();

    RETURN QUERY
    WITH candidate AS (
        SELECT delivery.id
        FROM public.delivery_outbox AS delivery
        WHERE delivery.status = 'queued'
          AND delivery.available_at <= now()
          AND delivery.attempt_count < maximum_attempts
        ORDER BY delivery.available_at, delivery.id
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    ), claimed AS (
        UPDATE public.delivery_outbox AS delivery
        SET status = 'leased',
            attempt_count = delivery.attempt_count + 1,
            lease_until = now() + make_interval(secs => lease_seconds),
            first_attempt_at = COALESCE(delivery.first_attempt_at, now()),
            last_attempt_at = now(),
            updated_at = now()
        FROM candidate
        WHERE delivery.id = candidate.id
        RETURNING delivery.id, delivery.tenant_id, delivery.kind, delivery.payload,
                  delivery.idempotency_key::TEXT, delivery.attempt_count,
                  delivery.lease_until, delivery.available_at
    ), scope AS (
        SELECT claimed.*, tenant_scopes.scope_type, tenant_scopes.line_scope_id
        FROM claimed
        JOIN public.tenant_scopes ON tenant_scopes.id = claimed.tenant_id
    )
    SELECT 'outbox'::TEXT, scope.id, scope.tenant_id, scope.scope_type,
           scope.line_scope_id, scope.line_scope_id, scope.kind, scope.payload,
           scope.idempotency_key,
           scope.attempt_count, scope.lease_until, scope.available_at
    FROM scope;
END;
$$;

CREATE OR REPLACE FUNCTION app.claim_next_storage_deletion(
    maximum_attempts INTEGER,
    lease_seconds INTEGER DEFAULT 120
)
RETURNS TABLE (
    id UUID,
    tenant_id UUID,
    scope_type app.tenant_scope_type,
    line_scope_id TEXT,
    note_id UUID,
    storage_reference JSONB,
    attempt_count INTEGER,
    lease_until TIMESTAMPTZ,
    available_at TIMESTAMPTZ
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, app
AS $$
BEGIN
    UPDATE public.storage_deletions AS expired
    SET status = 'queued', lease_until = NULL, updated_at = now()
    WHERE expired.status IN ('leased', 'sending')
      AND expired.lease_until < now();

    RETURN QUERY
    WITH candidate AS (
        SELECT deletion.id
        FROM public.storage_deletions AS deletion
        WHERE deletion.status = 'queued'
          AND deletion.available_at <= now()
          AND deletion.attempt_count < maximum_attempts
        ORDER BY deletion.available_at, deletion.id
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    ), claimed AS (
        UPDATE public.storage_deletions AS deletion
        SET status = 'sending',
            attempt_count = deletion.attempt_count + 1,
            lease_until = now() + make_interval(secs => lease_seconds),
            updated_at = now()
        FROM candidate
        WHERE deletion.id = candidate.id
        RETURNING deletion.id, deletion.tenant_id, deletion.note_id,
                  deletion.storage_reference, deletion.attempt_count,
                  deletion.lease_until, deletion.available_at
    )
    SELECT claimed.id, claimed.tenant_id, scope.scope_type, scope.line_scope_id,
           claimed.note_id, claimed.storage_reference, claimed.attempt_count,
           claimed.lease_until, claimed.available_at
    FROM claimed
    JOIN public.tenant_scopes AS scope ON scope.id = claimed.tenant_id;
END;
$$;

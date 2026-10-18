-- Cross-tenant maintenance discovers only tenant scope identifiers.  It does
-- not expose content: each subsequent repository operation must establish the
-- returned tenant's normal RLS context before reading or writing its records.

CREATE OR REPLACE FUNCTION app.list_tenant_scopes_for_maintenance()
RETURNS TABLE (
    scope_type app.tenant_scope_type,
    line_scope_id TEXT
)
LANGUAGE sql
SECURITY DEFINER
SET search_path = pg_catalog, public, app
AS $$
    SELECT scope.scope_type, scope.line_scope_id
    FROM public.tenant_scopes AS scope
    WHERE scope.archived_at IS NULL
    ORDER BY scope.created_at, scope.id
$$;

-- SECURITY DEFINER functions are the only intentional cross-tenant control
-- plane. Do not leave them executable by every database role. The deployment
-- grants EXECUTE to its named ordinary runtime role after migrations apply.
REVOKE ALL ON FUNCTION app.claim_next_job(INTEGER, INTEGER) FROM PUBLIC;
REVOKE ALL ON FUNCTION app.claim_next_delivery(INTEGER, INTEGER) FROM PUBLIC;
REVOKE ALL ON FUNCTION app.claim_next_storage_deletion(INTEGER, INTEGER) FROM PUBLIC;
REVOKE ALL ON FUNCTION app.list_tenant_scopes_for_maintenance() FROM PUBLIC;

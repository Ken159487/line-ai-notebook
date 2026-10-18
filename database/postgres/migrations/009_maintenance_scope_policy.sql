-- The control-plane owner is intentionally not a superuser and cannot bypass
-- RLS.  It may only enumerate non-archived scope identifiers inside its
-- SECURITY DEFINER maintenance function; subsequent work must re-establish
-- the ordinary tenant context before it can access any tenant-bearing data.
CREATE POLICY tenant_scope_maintenance_control ON tenant_scopes
    FOR SELECT
    USING (current_user = 'line_notebook_control');

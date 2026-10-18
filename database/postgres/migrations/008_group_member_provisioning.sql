-- A signed LINE group/room event can reveal an observed member or a member
-- returned by LINE's group-members API.  Preserve the existing group mention
-- and name-resolution behaviour by allowing the runtime to create that
-- member's formal users row only while it is already operating inside the
-- current group/room tenant.  Reads remain actor-only.

DROP POLICY IF EXISTS user_actor_isolation ON users;

CREATE POLICY user_actor_isolation ON users
    USING (id = app.current_actor_user_id())
    WITH CHECK (
        id = app.current_actor_user_id()
        OR EXISTS (
            SELECT 1
            FROM tenant_scopes AS scope
            WHERE scope.id = app.current_tenant_id()
              AND scope.scope_type IN ('group', 'room')
        )
    );

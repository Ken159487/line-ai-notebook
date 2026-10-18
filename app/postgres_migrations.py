"""Deterministic PostgreSQL migration discovery and checksum verification."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

DEFAULT_MIGRATIONS_DIRECTORY = (
    Path(__file__).parents[1] / "database" / "postgres" / "migrations"
)
PROJECT_MIGRATIONS_RELATIVE_PATH = Path("database") / "postgres" / "migrations"

# Keep this in code as well as the SQL view.  A view that accidentally omits a
# newly added tenant table would otherwise make a deployment look healthy.
REQUIRED_RLS_TABLES = frozenset(
    {
        "users",
        "tenant_scopes",
        "tenant_memberships",
        "notes",
        "note_assets",
        "content_chunks",
        "conversation_sessions",
        "conversation_turns",
        "conversation_contexts",
        "conversation_events",
        "response_receipts",
        "assistant_tasks",
        "reminders",
        "reminder_deliveries",
        "reminder_delivery_attempts",
        "webhook_events",
        "jobs",
        "retrieval_runs",
        "retrieval_candidates",
        "learned_memories",
        "temporal_items",
        "dialogue_references",
        "operation_log",
        "storage_deletions",
        "data_export_requests",
        "data_deletion_requests",
        "pending_actions",
        "chat_members",
        "pending_chat_messages",
        "pending_chat_actions",
        "delivery_outbox",
        "delivery_attempts",
        "tool_proposals",
        "tool_executions",
        "outbound_note_messages",
        "outbound_reminder_messages",
        "ledger_entries",
        "ledger_category_rules",
        "ledger_budgets",
        "ledger_budget_alerts",
    }
)

CONTROL_PLANE_FUNCTIONS = frozenset(
    {
        "claim_next_job",
        "claim_next_delivery",
        "claim_next_storage_deletion",
        "list_tenant_scopes_for_maintenance",
    }
)
CONTROL_PLANE_OWNER = "line_notebook_control"


@dataclass(frozen=True, slots=True)
class Migration:
    version: str
    path: Path
    checksum: str
    sql: str


def migration_directory() -> Path:
    """Locate migrations when the app is installed as a wheel or run from source."""

    project_directory = Path.cwd() / PROJECT_MIGRATIONS_RELATIVE_PATH
    if project_directory.is_dir():
        return project_directory
    return DEFAULT_MIGRATIONS_DIRECTORY


def discover_migrations(directory: Path | None = None) -> list[Migration]:
    directory = directory or migration_directory()
    migrations: list[Migration] = []
    for path in sorted(directory.glob("*.sql")):
        sql = path.read_text(encoding="utf-8")
        migrations.append(
            Migration(
                version=path.stem,
                path=path,
                checksum=sha256(sql.encode("utf-8")).hexdigest(),
                sql=sql,
            )
        )
    if not migrations:
        raise RuntimeError(f"No PostgreSQL migrations found in {directory}")
    return migrations


def apply_migrations(connection: Any, migrations: list[Migration]) -> list[str]:
    """Apply pending immutable migrations and reject a changed history."""

    with connection.cursor() as cursor:
        cursor.execute(
            """
            CREATE SCHEMA IF NOT EXISTS app;
            CREATE TABLE IF NOT EXISTS app.schema_migrations (
                version TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                checksum TEXT NOT NULL
            )
            """
        )
        cursor.execute("SELECT version, checksum FROM app.schema_migrations")
        applied = {str(version): str(checksum) for version, checksum in cursor.fetchall()}

    completed: list[str] = []
    for migration in migrations:
        previous_checksum = applied.get(migration.version)
        if previous_checksum is not None:
            if previous_checksum != migration.checksum:
                raise RuntimeError(
                    f"Migration {migration.version} checksum changed after it was applied"
                )
            continue
        with connection.cursor() as cursor:
            cursor.execute(migration.sql)
            cursor.execute(
                "INSERT INTO app.schema_migrations(version, checksum) VALUES (%s, %s)",
                (migration.version, migration.checksum),
            )
        connection.commit()
        completed.append(migration.version)
    return completed


def validate_applied_migrations(connection: Any, migrations: list[Migration]) -> None:
    """Require every known migration and its immutable checksum at startup."""

    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT version, checksum FROM app.schema_migrations"
        )
        applied = {str(version): str(checksum) for version, checksum in cursor.fetchall()}
    missing = [migration.version for migration in migrations if migration.version not in applied]
    changed = [
        migration.version
        for migration in migrations
        if applied.get(migration.version) not in {None, migration.checksum}
    ]
    if missing or changed:
        details: list[str] = []
        if missing:
            details.append(f"missing migrations: {', '.join(missing)}")
        if changed:
            details.append(f"checksum mismatches: {', '.join(changed)}")
        raise RuntimeError("PostgreSQL migration readiness failed: " + "; ".join(details))


def rls_status(connection: Any) -> list[dict[str, object]]:
    """Return the RLS readiness rows used by deployment checks."""

    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT table_name, row_security_enabled, row_security_forced
            FROM app.rls_status
            ORDER BY table_name
            """
        )
        rows = cursor.fetchall()
        description = [column.name for column in cursor.description]
    return [dict(zip(description, row, strict=True)) for row in rows]


def validate_rls_status(rows: list[dict[str, object]]) -> None:
    """Fail a cutover when any tenant-bearing table lacks forced RLS."""

    by_table = {str(row["table_name"]): row for row in rows}
    missing = sorted(REQUIRED_RLS_TABLES.difference(by_table))
    invalid = [
        table
        for table in sorted(REQUIRED_RLS_TABLES.intersection(by_table))
        if not bool(by_table[table].get("row_security_enabled"))
        or not bool(by_table[table].get("row_security_forced"))
    ]
    if missing or invalid:
        parts: list[str] = []
        if missing:
            parts.append(f"missing RLS status rows: {', '.join(missing)}")
        if invalid:
            parts.append(f"RLS not enabled and forced: {', '.join(invalid)}")
        raise RuntimeError("; ".join(parts))


def application_role_security_status(connection: Any) -> dict[str, object]:
    """Return the safeguards required for the ordinary runtime DB role."""

    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT r.rolname, r.rolsuper, r.rolbypassrls
            FROM pg_roles AS r
            WHERE r.rolname = current_user
            """
        )
        row = cursor.fetchone()
        description = [column.name for column in cursor.description]
    if row is None:
        raise RuntimeError("Could not inspect the current PostgreSQL role")
    return dict(zip(description, row, strict=True))


def validate_application_role_security(status: dict[str, object]) -> None:
    """Reject a role that can bypass the tenant policy boundary."""

    if bool(status.get("rolsuper")) or bool(status.get("rolbypassrls")):
        raise RuntimeError(
            "The PostgreSQL application role must not be a superuser or have BYPASSRLS"
        )


def control_plane_security_status(connection: Any) -> list[dict[str, object]]:
    """Inspect EXECUTE grants and owners of cross-tenant worker primitives."""

    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT p.proname AS function_name,
                   has_function_privilege(current_user, p.oid, 'EXECUTE') AS executable,
                   owner.rolname AS owner_name,
                   owner.rolsuper AS owner_is_superuser,
                   owner.rolbypassrls AS owner_bypasses_rls
            FROM pg_proc AS p
            JOIN pg_namespace AS namespace ON namespace.oid = p.pronamespace
            JOIN pg_roles AS owner ON owner.oid = p.proowner
            WHERE namespace.nspname = 'app'
              AND p.proname = ANY(%s)
            ORDER BY p.proname
            """,
            (sorted(CONTROL_PLANE_FUNCTIONS),),
        )
        rows = cursor.fetchall()
        description = [column.name for column in cursor.description]
    return [dict(zip(description, row, strict=True)) for row in rows]


def validate_control_plane_security(rows: list[dict[str, object]]) -> None:
    """Require a narrow, non-login cross-tenant worker control-plane role."""

    by_name = {str(row["function_name"]): row for row in rows}
    missing = sorted(CONTROL_PLANE_FUNCTIONS.difference(by_name))
    inaccessible = sorted(
        name for name, row in by_name.items() if not bool(row.get("executable"))
    )
    invalid_owners = sorted(
        name
        for name, row in by_name.items()
        if (
            row.get("owner_name") != CONTROL_PLANE_OWNER
            or bool(row.get("owner_is_superuser"))
            # Every tenant table is FORCE ROW LEVEL SECURITY.  These four
            # SECURITY DEFINER primitives are the deliberately small control
            # plane that must claim due work before the normal application
            # transaction establishes its tenant context.  Their NOLOGIN
            # owner therefore requires BYPASSRLS; the runtime app role never
            # receives it and may execute only these named functions.
            or not bool(row.get("owner_bypasses_rls"))
        )
    )
    if missing or inaccessible or invalid_owners:
        parts: list[str] = []
        if missing:
            parts.append(f"missing control-plane functions: {', '.join(missing)}")
        if inaccessible:
            parts.append(f"missing runtime EXECUTE grants: {', '.join(inaccessible)}")
        if invalid_owners:
            parts.append(
                "invalid SECURITY DEFINER owners: " + ", ".join(invalid_owners)
            )
        raise RuntimeError("PostgreSQL control-plane readiness failed: " + "; ".join(parts))

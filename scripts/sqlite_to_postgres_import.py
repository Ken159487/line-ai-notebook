"""Inventory or safely import a verified SQLite backup into PostgreSQL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import Settings
from app.postgres import connect
from app.postgres_migrations import (
    application_role_security_status,
    control_plane_security_status,
    discover_migrations,
    rls_status,
    validate_application_role_security,
    validate_applied_migrations,
    validate_control_plane_security,
    validate_rls_status,
)
from app.sqlite_import import ScopedCoreImporter, build_sqlite_inventory, scope_type


def _inventory_payload(source: Path) -> dict[str, object]:
    inventory = build_sqlite_inventory(source)
    return {
        "source": str(inventory.source_path),
        "total_rows": inventory.total_rows,
        "table_counts": inventory.table_counts,
        "scope_counts": {
            scope: {"scope_type": scope_type(scope).value, **counts}
            for scope, counts in inventory.scope_counts.items()
        },
        "attachment_count": inventory.attachment_count,
        "indexed_chunk_count": inventory.indexed_chunk_count,
        "unresolved_tables": list(inventory.unresolved_tables),
    }


def _require_empty_target(connection: object) -> None:
    """Prevent an import from silently merging into an existing tenant set."""

    with connection.cursor() as cursor:  # type: ignore[attr-defined]
        cursor.execute("SELECT 1 FROM app.list_tenant_scopes_for_maintenance() LIMIT 1")
        if cursor.fetchone() is not None:
            raise RuntimeError(
                "SQLite import requires an empty PostgreSQL tenant set; use a new target database"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="verified SQLite backup to inventory")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the scoped copy after PostgreSQL readiness gates pass",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the tenant reconciliation manifest as JSON",
    )
    arguments = parser.parse_args()
    payload = _inventory_payload(arguments.source)
    if not arguments.apply:
        if arguments.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"SQLite migration inventory: {payload['source']}")
            print(
                "Rows: "
                f"{payload['total_rows']}; scopes: {len(payload['scope_counts'])}"
            )
            print(
                "Attachments: "
                f"{payload['attachment_count']}; indexed chunks: {payload['indexed_chunk_count']}"
            )
            unresolved = payload["unresolved_tables"]
            if unresolved:
                print(
                    "Requires relationship-based scope resolution: " + ", ".join(unresolved)
                )
        return 0

    settings = Settings()
    if not settings.database_url or settings.tenant_namespace_uuid is None:
        raise RuntimeError("DATABASE_URL and TENANT_NAMESPACE_UUID are required for --apply")
    connection = connect(
        settings.database_url,
        connect_timeout_seconds=settings.database_connect_timeout_seconds,
    )
    try:
        migrations = discover_migrations()
        validate_applied_migrations(connection, migrations)
        validate_rls_status(rls_status(connection))
        validate_application_role_security(application_role_security_status(connection))
        validate_control_plane_security(control_plane_security_status(connection))
        _require_empty_target(connection)
        result = ScopedCoreImporter(
            arguments.source,
            connection,
            tenant_namespace=settings.tenant_namespace_uuid,
        ).run()
    finally:
        connection.close()
    payload["import"] = {
        "inserted": result.inserted,
        "skipped": result.skipped,
        "total_inserted": result.total_inserted,
    }
    if arguments.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"Scoped SQLite import completed: {payload['source']}")
        print(f"Imported rows: {result.total_inserted}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Apply and verify PostgreSQL migrations for the production notebook database."""

from __future__ import annotations

import argparse
import sys

from app.config import Settings
from app.postgres import connect
from app.postgres_migrations import (
    application_role_security_status,
    apply_migrations,
    control_plane_security_status,
    discover_migrations,
    rls_status,
    validate_application_role_security,
    validate_control_plane_security,
    validate_rls_status,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify RLS without applying changes")
    arguments = parser.parse_args()
    settings = Settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL must point to PostgreSQL")

    connection = connect(
        settings.database_url,
        connect_timeout_seconds=settings.database_connect_timeout_seconds,
    )
    try:
        if not arguments.check:
            completed = apply_migrations(connection, discover_migrations())
            print("Applied migrations:" if completed else "No pending migrations")
            for version in completed:
                print(version)
        rows = rls_status(connection)
        validate_rls_status(rows)
        if arguments.check:
            validate_application_role_security(application_role_security_status(connection))
            validate_control_plane_security(control_plane_security_status(connection))
        print(f"RLS ready for {len(rows)} tables")
        return 0
    finally:
        connection.close()


if __name__ == "__main__":
    sys.exit(main())

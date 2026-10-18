"""SQLite backup and restore-drill helpers used before PostgreSQL cutover."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SQLiteSnapshot:
    path: Path
    table_counts: dict[str, int]


@contextmanager
def _readonly_connection(path: Path) -> Iterator[sqlite3.Connection]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite source database does not exist: {resolved}")
    connection = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
    try:
        yield connection
    finally:
        connection.close()


def inspect_sqlite_snapshot(path: Path) -> SQLiteSnapshot:
    """Verify SQLite integrity and capture stable row counts for reconciliation."""

    with _readonly_connection(path) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()
        if integrity is None or str(integrity[0]).lower() != "ok":
            raise RuntimeError(f"SQLite integrity check failed: {integrity}")
        tables = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()
        counts: dict[str, int] = {}
        for row in tables:
            name = str(row[0])
            quoted_name = name.replace('"', '""')
            result = connection.execute(
                f'SELECT COUNT(*) FROM "{quoted_name}"'
            ).fetchone()
            counts[name] = int(result[0])
    return SQLiteSnapshot(path=path.resolve(), table_counts=counts)


def create_sqlite_backup(source: Path, destination: Path) -> SQLiteSnapshot:
    """Create an atomic backup without overwriting an existing snapshot."""

    source_snapshot = inspect_sqlite_snapshot(source)
    target = destination.resolve()
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing backup: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.partial")
    if temporary.exists():
        raise FileExistsError(f"Refusing to overwrite partial backup: {temporary}")
    try:
        with _readonly_connection(source_snapshot.path) as source_connection:
            destination_connection = sqlite3.connect(temporary)
            try:
                source_connection.backup(destination_connection)
                destination_connection.commit()
            finally:
                destination_connection.close()
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    backup_snapshot = inspect_sqlite_snapshot(target)
    if backup_snapshot.table_counts != source_snapshot.table_counts:
        raise RuntimeError("SQLite backup row counts differ from the source database")
    return backup_snapshot


def run_sqlite_restore_drill(backup: Path, restore_target: Path) -> SQLiteSnapshot:
    """Restore to a new path and prove integrity/count parity without touching live data."""

    backup_snapshot = inspect_sqlite_snapshot(backup)
    target = restore_target.resolve()
    if target.exists():
        raise FileExistsError(f"Restore drill target already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with _readonly_connection(backup_snapshot.path) as source_connection:
        destination_connection = sqlite3.connect(target)
        try:
            source_connection.backup(destination_connection)
            destination_connection.commit()
        finally:
            destination_connection.close()
    restored_snapshot = inspect_sqlite_snapshot(target)
    if restored_snapshot.table_counts != backup_snapshot.table_counts:
        raise RuntimeError("Restore drill row counts differ from the backup")
    return restored_snapshot

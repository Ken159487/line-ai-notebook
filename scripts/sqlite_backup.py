"""Create a SQLite backup and optional non-destructive restore drill."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.backup import create_sqlite_backup, run_sqlite_restore_drill


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="existing SQLite notebook database")
    parser.add_argument("destination", type=Path, help="new backup file; must not exist")
    parser.add_argument(
        "--restore-drill-target",
        type=Path,
        help="new path for a verified restore copy; must not exist",
    )
    arguments = parser.parse_args()

    snapshot = create_sqlite_backup(arguments.source, arguments.destination)
    print(f"Created verified backup: {snapshot.path}")
    print(f"Tables reconciled: {len(snapshot.table_counts)}")
    if arguments.restore_drill_target is not None:
        restored = run_sqlite_restore_drill(snapshot.path, arguments.restore_drill_target)
        print(f"Restore drill verified: {restored.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

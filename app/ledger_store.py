"""Where 記帳 entries are kept (r136): the same methods for SQLite and
PostgreSQL, mixed into each database class.

Entries are read back as plain dicts: `id` is the number shown as #E215,
`amount_minor` hundredths of a dollar, `occurred_on` a date and `created_at`
an aware datetime. Totals are added up by the caller from the entries of a
period -- a year of entries is a few thousand rows.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from datetime import UTC, date, datetime
from typing import Any

ENTRY_FIELDS = ("kind", "amount_minor", "category", "subcategory", "item", "merchant",
                "account", "occurred_on")
MAX_PERIOD_ENTRIES = 5000

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    payer_user_id TEXT,
    kind TEXT NOT NULL CHECK (kind IN ('expense', 'income')),
    amount_minor INTEGER NOT NULL CHECK (amount_minor > 0 AND amount_minor <= 999999999),
    currency TEXT NOT NULL DEFAULT 'TWD' CHECK (length(currency) = 3),
    category TEXT NOT NULL CHECK (length(category) BETWEEN 1 AND 20),
    subcategory TEXT NOT NULL DEFAULT '' CHECK (length(subcategory) <= 20),
    item TEXT NOT NULL DEFAULT '' CHECK (length(item) <= 80),
    merchant TEXT NOT NULL DEFAULT '' CHECK (length(merchant) <= 40),
    account TEXT NOT NULL DEFAULT '' CHECK (length(account) <= 20),
    occurred_on TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'text' CHECK (source IN ('text', 'photo', 'recurring')),
    source_line_message_id TEXT,
    source_index INTEGER NOT NULL DEFAULT 0 CHECK (source_index BETWEEN 0 AND 9),
    receipt_note_id INTEGER,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deleted')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    UNIQUE (scope_id, source_line_message_id, source_index),
    FOREIGN KEY(scope_id) REFERENCES users(user_id),
    FOREIGN KEY(receipt_note_id) REFERENCES notes(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_entries_scope_day
    ON ledger_entries(scope_id, status, occurred_on);
CREATE INDEX IF NOT EXISTS idx_ledger_entries_scope_category
    ON ledger_entries(scope_id, category, occurred_on);

CREATE TABLE IF NOT EXISTS ledger_category_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    keyword TEXT NOT NULL CHECK (length(keyword) BETWEEN 1 AND 40),
    kind TEXT NOT NULL CHECK (kind IN ('expense', 'income')),
    category TEXT NOT NULL CHECK (length(category) BETWEEN 1 AND 20),
    subcategory TEXT NOT NULL DEFAULT '' CHECK (length(subcategory) <= 20),
    hits INTEGER NOT NULL DEFAULT 1 CHECK (hits >= 1),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (scope_id, keyword),
    FOREIGN KEY(scope_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS ledger_budgets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '' CHECK (length(category) <= 20),
    amount_minor INTEGER NOT NULL CHECK (amount_minor > 0 AND amount_minor <= 999999999),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (scope_id, category),
    FOREIGN KEY(scope_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS ledger_budget_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '' CHECK (length(category) <= 20),
    month_start TEXT NOT NULL,
    threshold INTEGER NOT NULL CHECK (threshold IN (80, 100)),
    sent_at TEXT NOT NULL,
    UNIQUE (scope_id, category, month_start, threshold),
    FOREIGN KEY(scope_id) REFERENCES users(user_id)
);
"""


def _day(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _moment(value: Any) -> datetime | None:
    if value is None:
        return None
    moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _entry(row: dict[str, Any], scope_id: str) -> dict[str, Any]:
    entry = {
        "id": int(row["legacy_id"] if "legacy_id" in row else row["id"]),
        "scope_id": scope_id,
        "kind": str(row["kind"]),
        "amount_minor": int(row["amount_minor"]),
        "currency": str(row.get("currency") or "TWD"),
        "category": str(row["category"]),
        "subcategory": str(row.get("subcategory") or ""),
        "item": str(row.get("item") or ""),
        "merchant": str(row.get("merchant") or ""),
        "account": str(row.get("account") or ""),
        "occurred_on": _day(row["occurred_on"]),
        "source": str(row.get("source") or "text"),
        "status": str(row.get("status") or "active"),
        "payer_user_id": row.get("payer_user_id") or row.get("payer_line_user_id"),
        "receipt_note_id": row.get("receipt_note_legacy_id", row.get("receipt_note_id")),
        "created_at": _moment(row.get("created_at")),
    }
    if entry["receipt_note_id"] is not None and not isinstance(entry["receipt_note_id"], int):
        entry["receipt_note_id"] = None
    return entry


def _clean_fields(fields: dict[str, Any]) -> dict[str, Any]:
    unknown = set(fields) - set(ENTRY_FIELDS)
    if unknown:
        raise ValueError(f"Unknown ledger fields: {sorted(unknown)}")
    return {
        key: (value.isoformat() if isinstance(value, date) else value)
        for key, value in fields.items()
    }


class SqliteLedger:
    """The ledger methods of the SQLite database (tests, local runs)."""

    @staticmethod
    def _apply_ledger_migration(connection: sqlite3.Connection, now: str) -> None:
        applied = connection.execute(
            "SELECT 1 FROM schema_migrations WHERE version = 9"
        ).fetchone()
        connection.executescript(SQLITE_SCHEMA)
        if applied is None:
            connection.execute(
                "INSERT INTO schema_migrations(version, name, applied_at) VALUES (9, 'ledger', ?)",
                (now,),
            )

    def add_ledger_entries(
        self,
        user_id: str,
        entries: Iterable[dict[str, Any]],
        *,
        source_line_message_id: str | None,
        payer_user_id: str | None = None,
        source: str = "text",
        receipt_note_id: int | None = None,
    ) -> list[dict[str, Any]]:
        now = datetime.now(UTC).isoformat()
        stored: list[dict[str, Any]] = []
        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            self._upsert_user(connection, user_id)  # type: ignore[attr-defined]
            for index, values in enumerate(entries):
                fields = _clean_fields(values)
                connection.execute(
                    """
                    INSERT INTO ledger_entries(
                        scope_id, payer_user_id, kind, amount_minor, category, subcategory,
                        item, merchant, account, occurred_on, source, source_line_message_id,
                        source_index, receipt_note_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope_id, source_line_message_id, source_index) DO NOTHING
                    """,
                    (
                        user_id, payer_user_id, fields["kind"], int(fields["amount_minor"]),
                        fields["category"], fields.get("subcategory", ""), fields.get("item", ""),
                        fields.get("merchant", ""), fields.get("account", ""),
                        fields["occurred_on"], source, source_line_message_id, index,
                        receipt_note_id, now, now,
                    ),
                )
                if source_line_message_id is None:
                    row = connection.execute(
                        "SELECT * FROM ledger_entries WHERE id = last_insert_rowid()"
                    ).fetchone()
                else:
                    row = connection.execute(
                        """
                        SELECT * FROM ledger_entries
                        WHERE scope_id = ? AND source_line_message_id = ? AND source_index = ?
                        """,
                        (user_id, source_line_message_id, index),
                    ).fetchone()
                stored.append(_entry(dict(row), user_id))
        return stored

    def get_ledger_entry(self, user_id: str, entry_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            row = connection.execute(
                "SELECT * FROM ledger_entries WHERE scope_id = ? AND id = ?",
                (user_id, int(entry_id)),
            ).fetchone()
        return _entry(dict(row), user_id) if row else None

    def update_ledger_entry(
        self, user_id: str, entry_id: int, **fields: Any
    ) -> dict[str, Any] | None:
        values = _clean_fields(fields)
        if not values:
            return self.get_ledger_entry(user_id, entry_id)
        assignments = ", ".join(f"{key} = ?" for key in values)
        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            cursor = connection.execute(
                f"""
                UPDATE ledger_entries SET {assignments}, updated_at = ?
                WHERE scope_id = ? AND id = ? AND status = 'active'
                """,
                (*values.values(), datetime.now(UTC).isoformat(), user_id, int(entry_id)),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_ledger_entry(user_id, entry_id)

    def set_ledger_entry_status(
        self, user_id: str, entry_id: int, status: str
    ) -> dict[str, Any] | None:
        """Soft delete ('deleted') or restore ('active'). None when there is
        no such entry or it already has that status."""

        if status not in {"active", "deleted"}:
            raise ValueError("Unknown ledger entry status")
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            cursor = connection.execute(
                """
                UPDATE ledger_entries
                SET status = ?, deleted_at = ?, updated_at = ?
                WHERE scope_id = ? AND id = ? AND status <> ?
                """,
                (status, now if status == "deleted" else None, now, user_id, int(entry_id),
                 status),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_ledger_entry(user_id, entry_id)

    def ledger_entries_between(
        self, user_id: str, start: date, end: date, *, limit: int = MAX_PERIOD_ENTRIES
    ) -> list[dict[str, Any]]:
        """The active entries from `start` up to (not including) `end`,
        newest first."""

        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            rows = connection.execute(
                """
                SELECT * FROM ledger_entries
                WHERE scope_id = ? AND status = 'active' AND occurred_on >= ? AND occurred_on < ?
                ORDER BY occurred_on DESC, created_at DESC, id DESC LIMIT ?
                """,
                (user_id, start.isoformat(), end.isoformat(), int(limit)),
            ).fetchall()
        return [_entry(dict(row), user_id) for row in rows]

    def upsert_ledger_rule(
        self, user_id: str, keyword: str, kind: str, category: str, subcategory: str = ""
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            self._upsert_user(connection, user_id)  # type: ignore[attr-defined]
            connection.execute(
                """
                INSERT INTO ledger_category_rules(
                    scope_id, keyword, kind, category, subcategory, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope_id, keyword) DO UPDATE SET
                    kind = excluded.kind, category = excluded.category,
                    subcategory = excluded.subcategory, hits = ledger_category_rules.hits + 1,
                    updated_at = excluded.updated_at
                """,
                (user_id, keyword, kind, category, subcategory, now, now),
            )

    def list_ledger_rules(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            rows = connection.execute(
                """
                SELECT keyword, kind, category, subcategory FROM ledger_category_rules
                WHERE scope_id = ? ORDER BY updated_at DESC LIMIT 500
                """,
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_ledger_budget(self, user_id: str, category: str, amount_minor: int) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            self._upsert_user(connection, user_id)  # type: ignore[attr-defined]
            connection.execute(
                """
                INSERT INTO ledger_budgets(scope_id, category, amount_minor, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope_id, category) DO UPDATE SET
                    amount_minor = excluded.amount_minor, updated_at = excluded.updated_at
                """,
                (user_id, category, int(amount_minor), now, now),
            )

    def delete_ledger_budget(self, user_id: str, category: str) -> bool:
        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            cursor = connection.execute(
                "DELETE FROM ledger_budgets WHERE scope_id = ? AND category = ?",
                (user_id, category),
            )
            return cursor.rowcount > 0

    def list_ledger_budgets(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            rows = connection.execute(
                """
                SELECT category, amount_minor FROM ledger_budgets
                WHERE scope_id = ? ORDER BY category
                """,
                (user_id,),
            ).fetchall()
        return [{"category": str(row["category"]), "amount_minor": int(row["amount_minor"])}
                for row in rows]

    def record_ledger_budget_alert(
        self, user_id: str, category: str, month_start: date, threshold: int
    ) -> bool:
        """True the first time this threshold is reached this month."""

        with self._lock, self._connect() as connection:  # type: ignore[attr-defined]
            self._upsert_user(connection, user_id)  # type: ignore[attr-defined]
            cursor = connection.execute(
                """
                INSERT INTO ledger_budget_alerts(
                    scope_id, category, month_start, threshold, sent_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope_id, category, month_start, threshold) DO NOTHING
                """,
                (user_id, category, month_start.isoformat(), int(threshold),
                 datetime.now(UTC).isoformat()),
            )
            return cursor.rowcount > 0


class PostgresLedger:
    """The ledger methods of the PostgreSQL database (production)."""

    def add_ledger_entries(
        self,
        user_id: str,
        entries: Iterable[dict[str, Any]],
        *,
        source_line_message_id: str | None,
        payer_user_id: str | None = None,
        source: str = "text",
        receipt_note_id: int | None = None,
    ) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        stored: list[dict[str, Any]] = []
        with self._transaction(context) as cursor:  # type: ignore[attr-defined]
            receipt_uuid = None
            if receipt_note_id is not None:
                cursor.execute("SELECT id FROM notes WHERE legacy_id = %s", (receipt_note_id,))
                note = cursor.fetchone()
                receipt_uuid = note["id"] if note else None
            for index, values in enumerate(entries):
                fields = _clean_fields(values)
                cursor.execute(
                    """
                    INSERT INTO ledger_entries(
                        tenant_id, created_by_user_id, payer_line_user_id, kind, amount_minor,
                        category, subcategory, item, merchant, account, occurred_on, source,
                        source_line_message_id, source_index, receipt_note_id
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, source_line_message_id, source_index) DO NOTHING
                    RETURNING *
                    """,
                    (
                        context.tenant_id, context.actor_user_id, payer_user_id, fields["kind"],
                        int(fields["amount_minor"]), fields["category"],
                        fields.get("subcategory", ""), fields.get("item", ""),
                        fields.get("merchant", ""), fields.get("account", ""),
                        fields["occurred_on"], source, source_line_message_id, index, receipt_uuid,
                    ),
                )
                row = cursor.fetchone()
                if row is None:
                    cursor.execute(
                        """
                        SELECT * FROM ledger_entries
                        WHERE source_line_message_id = %s AND source_index = %s
                        """,
                        (source_line_message_id, index),
                    )
                    row = cursor.fetchone()
                entry = dict(row)
                entry["receipt_note_legacy_id"] = receipt_note_id if receipt_uuid else None
                stored.append(_entry(entry, user_id))
        return stored

    _SELECT = """
        SELECT e.*, n.legacy_id AS receipt_note_legacy_id
        FROM ledger_entries AS e LEFT JOIN notes AS n ON n.id = e.receipt_note_id
    """

    def get_ledger_entry(self, user_id: str, entry_id: int) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context, bootstrap=False) as cursor:  # type: ignore[attr-defined]
            cursor.execute(self._SELECT + " WHERE e.legacy_id = %s", (int(entry_id),))
            row = cursor.fetchone()
        return _entry(dict(row), user_id) if row else None

    def update_ledger_entry(
        self, user_id: str, entry_id: int, **fields: Any
    ) -> dict[str, Any] | None:
        values = _clean_fields(fields)
        if not values:
            return self.get_ledger_entry(user_id, entry_id)
        assignments = ", ".join(f"{key} = %s" for key in values)
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context, bootstrap=False) as cursor:  # type: ignore[attr-defined]
            cursor.execute(
                f"""
                UPDATE ledger_entries SET {assignments}, updated_at = now()
                WHERE legacy_id = %s AND status = 'active'
                RETURNING id
                """,
                (*values.values(), int(entry_id)),
            )
            if cursor.fetchone() is None:
                return None
        return self.get_ledger_entry(user_id, entry_id)

    def set_ledger_entry_status(
        self, user_id: str, entry_id: int, status: str
    ) -> dict[str, Any] | None:
        if status not in {"active", "deleted"}:
            raise ValueError("Unknown ledger entry status")
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context, bootstrap=False) as cursor:  # type: ignore[attr-defined]
            cursor.execute(
                """
                UPDATE ledger_entries
                SET status = %s,
                    deleted_at = CASE WHEN %s = 'deleted' THEN now() ELSE NULL END,
                    updated_at = now()
                WHERE legacy_id = %s AND status <> %s
                RETURNING id
                """,
                (status, status, int(entry_id), status),
            )
            if cursor.fetchone() is None:
                return None
        return self.get_ledger_entry(user_id, entry_id)

    def ledger_entries_between(
        self, user_id: str, start: date, end: date, *, limit: int = MAX_PERIOD_ENTRIES
    ) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context, bootstrap=False) as cursor:  # type: ignore[attr-defined]
            cursor.execute(
                self._SELECT
                + """
                WHERE e.status = 'active' AND e.occurred_on >= %s AND e.occurred_on < %s
                ORDER BY e.occurred_on DESC, e.created_at DESC, e.legacy_id DESC LIMIT %s
                """,
                (start, end, int(limit)),
            )
            rows = cursor.fetchall()
        return [_entry(dict(row), user_id) for row in rows]

    def upsert_ledger_rule(
        self, user_id: str, keyword: str, kind: str, category: str, subcategory: str = ""
    ) -> None:
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context) as cursor:  # type: ignore[attr-defined]
            cursor.execute(
                """
                INSERT INTO ledger_category_rules(tenant_id, keyword, kind, category, subcategory)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, keyword) DO UPDATE SET
                    kind = EXCLUDED.kind, category = EXCLUDED.category,
                    subcategory = EXCLUDED.subcategory, hits = ledger_category_rules.hits + 1,
                    updated_at = now()
                """,
                (context.tenant_id, keyword, kind, category, subcategory),
            )

    def list_ledger_rules(self, user_id: str) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context, bootstrap=False) as cursor:  # type: ignore[attr-defined]
            cursor.execute(
                """
                SELECT keyword, kind, category, subcategory FROM ledger_category_rules
                ORDER BY updated_at DESC LIMIT 500
                """
            )
            rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def set_ledger_budget(self, user_id: str, category: str, amount_minor: int) -> None:
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context) as cursor:  # type: ignore[attr-defined]
            cursor.execute(
                """
                INSERT INTO ledger_budgets(tenant_id, category, amount_minor)
                VALUES (%s, %s, %s)
                ON CONFLICT (tenant_id, category) DO UPDATE SET
                    amount_minor = EXCLUDED.amount_minor, updated_at = now()
                """,
                (context.tenant_id, category, int(amount_minor)),
            )

    def delete_ledger_budget(self, user_id: str, category: str) -> bool:
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context, bootstrap=False) as cursor:  # type: ignore[attr-defined]
            cursor.execute(
                "DELETE FROM ledger_budgets WHERE category = %s RETURNING id", (category,)
            )
            return cursor.fetchone() is not None

    def list_ledger_budgets(self, user_id: str) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context, bootstrap=False) as cursor:  # type: ignore[attr-defined]
            cursor.execute(
                "SELECT category, amount_minor FROM ledger_budgets ORDER BY category"
            )
            rows = cursor.fetchall()
        return [{"category": str(row["category"]), "amount_minor": int(row["amount_minor"])}
                for row in rows]

    def record_ledger_budget_alert(
        self, user_id: str, category: str, month_start: date, threshold: int
    ) -> bool:
        context = self._context_for_scope(user_id)  # type: ignore[attr-defined]
        with self._transaction(context) as cursor:  # type: ignore[attr-defined]
            cursor.execute(
                """
                INSERT INTO ledger_budget_alerts(tenant_id, category, month_start, threshold)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (tenant_id, category, month_start, threshold) DO NOTHING
                RETURNING id
                """,
                (context.tenant_id, category, month_start, int(threshold)),
            )
            return cursor.fetchone() is not None

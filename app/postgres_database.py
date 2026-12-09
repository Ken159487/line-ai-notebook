"""PostgreSQL repository primitives for the tenant-isolated runtime.

This repository keeps the legacy application-facing integer IDs as opaque
``legacy_id`` values while PostgreSQL UUID keys and Row-Level Security are the
actual isolation boundary.  Every ordinary operation opens a transaction that
sets ``app.tenant_id`` before SQL is executed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4, uuid5

from app.config import Settings
from app.dialogue import reminder_delivery_text
from app.group_context import normalize_member_name
from app.ledger_store import PostgresLedger
from app.postgres import TenantBootstrapRepository, connect, tenant_transaction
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
from app.reminder_repeat import moved_series, repeat_of, with_series
from app.tenancy import ScopeType, TenantContext, tenant_context_from_line_event

_ACTIVE_CONTEXT: ContextVar[TenantContext | None] = ContextVar(
    "postgres_active_tenant_context", default=None
)
_ACTIVE_DELIVERY_SOURCE: ContextVar[str | None] = ContextVar(
    "postgres_active_delivery_source", default=None
)

# Stands in for a NULL target_note_id in learned_memories identity
# comparisons, matching migration 013's expression index and SQLite's own
# COALESCE(target_note_id,-1) lookup — collapses every "no target note"
# memory of the same (kind, normalized_key) into one identity instead of
# letting Postgres' NULL-is-never-equal-to-NULL semantics treat each as
# distinct.
_NULL_TARGET_NOTE_SENTINEL = "00000000-0000-0000-0000-000000000000"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return default


def _row(row: Any) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


# How an assistant task can end -- the CHECK of assistant_tasks (migration
# 005). r134: 'superseded' was missing here, so a new request made while a
# reminder was half-asked crashed (2026-10-10 「…」).
FINAL_TASK_STATUSES = frozenset({"completed", "cancelled", "expired", "superseded"})


class PostgresDatabase(PostgresLedger):
    """Tenant-scoped PostgreSQL data access used once the cutover is enabled."""

    def __init__(self, settings: Settings) -> None:
        if not settings.database_url or settings.tenant_namespace_uuid is None:
            raise ValueError("PostgreSQL requires DATABASE_URL and TENANT_NAMESPACE_UUID")
        self.settings = settings
        self.namespace = settings.tenant_namespace_uuid
        self._pool: Any = None

    def _ensure_pool(self) -> Any:
        """Create the connection pool on first use, not at import/construction.

        Every data operation used to open (and then fully close) its own new
        connection -- database_pool_min_size/max_size existed in Settings but
        were never read anywhere (r60 audit finding: measured ~40x per-query
        overhead versus reuse). ``tenant_transaction()``'s ``SET LOCAL`` is
        already transaction-scoped specifically so a pooled connection cannot
        leak one tenant's identity into the next checkout (see its
        docstring in app/postgres.py) -- pooling was designed for from the
        start, just never wired up.
        """

        if self._pool is None:
            try:
                from psycopg.rows import dict_row
                from psycopg_pool import ConnectionPool
            except ImportError as error:  # pragma: no cover - deployment dependency
                raise RuntimeError(
                    "PostgreSQL support requires the psycopg[pool] package. "
                    "Install project dependencies first."
                ) from error
            self._pool = ConnectionPool(
                self.settings.database_url,
                min_size=self.settings.database_pool_min_size,
                max_size=self.settings.database_pool_max_size,
                kwargs={
                    "connect_timeout": self.settings.database_connect_timeout_seconds,
                    "row_factory": dict_row,
                },
                open=True,
            )
        return self._pool

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        pool = self._ensure_pool()
        connection = pool.getconn()
        try:
            yield connection
        finally:
            pool.putconn(connection)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    @contextmanager
    def _transaction(
        self,
        context: TenantContext,
        *,
        bootstrap: bool = True,
    ) -> Iterator[Any]:
        with self._connection() as connection:
            try:
                if bootstrap:
                    TenantBootstrapRepository.ensure_context(connection, context)
                with tenant_transaction(connection, context) as cursor:
                    yield cursor
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def initialize(self) -> None:
        """Validate, but never mutate, production schema at application startup."""

        # Migration/readiness helpers deliberately consume ordinary tuple rows.
        # The repository's data operations use ``dict_row``; passing that row
        # factory here makes a mapping iterate over its keys and can therefore
        # falsely report every applied migration as missing.
        connection = connect(
            self.settings.database_url,
            connect_timeout_seconds=self.settings.database_connect_timeout_seconds,
        )
        try:
            validate_applied_migrations(connection, discover_migrations())
            validate_rls_status(rls_status(connection))
            validate_application_role_security(application_role_security_status(connection))
            validate_control_plane_security(control_plane_security_status(connection))
        finally:
            connection.close()

    @staticmethod
    def _scope_type(scope_id: str) -> ScopeType:
        if scope_id.startswith("C"):
            return ScopeType.GROUP
        if scope_id.startswith("R"):
            return ScopeType.ROOM
        return ScopeType.DIRECT

    def _context_for_scope(self, scope_id: str) -> TenantContext:
        normalized = scope_id.strip()
        if not normalized:
            raise ValueError("A tenant scope is required")
        active = _ACTIVE_CONTEXT.get()
        if active is not None:
            if active.line_scope_id != normalized:
                raise ValueError("Attempted cross-scope database operation")
            return active
        scope_type = self._scope_type(normalized)
        actor_line_user_id = normalized if scope_type is ScopeType.DIRECT else None
        actor_user_id = (
            uuid5(self.namespace, f"line-user:{actor_line_user_id}")
            if actor_line_user_id
            else None
        )
        return TenantContext(
            tenant_id=uuid5(self.namespace, f"line-scope:{scope_type}:{normalized}"),
            scope_type=scope_type,
            line_scope_id=normalized,
            actor_user_id=actor_user_id,
            actor_line_user_id=actor_line_user_id,
        )

    @staticmethod
    def _require_active_context() -> TenantContext:
        context = _ACTIVE_CONTEXT.get()
        if context is None:
            raise ValueError(
                "A worker-scoped PostgreSQL operation requires its claimed tenant context"
            )
        return context

    @contextmanager
    def activate_job_context(self, job: dict[str, Any]) -> Iterator[None]:
        context = job.get("tenant_context")
        if not isinstance(context, TenantContext):
            raise ValueError("PostgreSQL worker job is missing its tenant context")
        token = _ACTIVE_CONTEXT.set(context)
        try:
            yield
        finally:
            _ACTIVE_CONTEXT.reset(token)

    @contextmanager
    def activate_delivery_context(self, delivery: dict[str, Any]) -> Iterator[None]:
        context = delivery.get("tenant_context")
        if not isinstance(context, TenantContext):
            raise ValueError("PostgreSQL delivery is missing its tenant context")
        source = str(delivery.get("delivery_source") or "")
        if source not in {"reminder", "outbox"}:
            raise ValueError("PostgreSQL delivery is missing its delivery source")
        token = _ACTIVE_CONTEXT.set(context)
        source_token = _ACTIVE_DELIVERY_SOURCE.set(source)
        try:
            yield
        finally:
            _ACTIVE_DELIVERY_SOURCE.reset(source_token)
            _ACTIVE_CONTEXT.reset(token)

    @contextmanager
    def activate_storage_deletion_context(self, deletion: dict[str, Any]) -> Iterator[None]:
        context = deletion.get("tenant_context")
        if not isinstance(context, TenantContext):
            raise ValueError("PostgreSQL storage deletion is missing its tenant context")
        token = _ACTIVE_CONTEXT.set(context)
        try:
            yield
        finally:
            _ACTIVE_CONTEXT.reset(token)

    def cleanup_bot_command_artifacts(self) -> dict[str, int]:
        # New schemas never create notes from cached bot command messages.
        return {"cached_commands": 0, "deleted_notes": 0}

    def requeue_refused_storage_deletions(self) -> int:
        """r167: the originals Telegram refused to delete (over 48 hours old)
        failed for good; delete_message overwrites those now, so they are
        queued again, chat by chat. Once: a later failure says something
        else."""

        requeued = 0
        for scope in self.list_user_ids():
            context = self._context_for_scope(str(scope))
            with self._transaction(context, bootstrap=False) as cursor:
                cursor.execute(
                    """
                    UPDATE storage_deletions
                    SET status = 'queued', attempt_count = 0, available_at = now(),
                        lease_until = NULL, last_error = NULL, updated_at = now()
                    WHERE tenant_id = %s AND status = 'failed'
                      AND lower(last_error) LIKE %s
                    """,
                    (context.tenant_id, "%can't be deleted%"),
                )
                requeued += max(cursor.rowcount, 0)
        return requeued

    def scope_storage_message_ids(self, user_id: str) -> list[int]:
        """r167: the Telegram store messages of every note of the chat, deleted
        ones too (their originals may still be waiting to be removed)."""

        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT (storage_reference->>'telegram_message_id')::bigint AS message_id
                FROM notes
                WHERE tenant_id = %s AND storage_reference ? 'telegram_message_id'
                """,
                (context.tenant_id,),
            )
            rows = [_row(row) for row in cursor.fetchall()]
        return [int(row["message_id"]) for row in rows if row and row.get("message_id")]

    def purge_scope(self, user_id: str) -> dict[str, int]:
        """r167: every row of one chat, table by table, in one transaction
        (app/data_deletion.py). Each statement names the tenant as well as
        running under its row security, so no other chat's rows can go. A
        table a foreign key holds back is tried again after the others; the
        identity rows (tenant_scopes, tenant_memberships, users) stay."""

        from psycopg import errors

        from app.data_deletion import POSTGRES_PURGE_TABLES

        context = self._context_for_scope(user_id)
        if context.scope_type is not ScopeType.DIRECT:
            raise ValueError("Only a chat with one person deletes its data")
        counts: dict[str, int] = {}
        with self._transaction(context, bootstrap=False) as cursor:
            left = list(POSTGRES_PURGE_TABLES)
            while left:
                progress = False
                for table in list(left):
                    cursor.execute("SAVEPOINT purge_step")
                    try:
                        cursor.execute(
                            f"DELETE FROM {table} WHERE tenant_id = %s",  # noqa: S608 -- fixed names
                            (context.tenant_id,),
                        )
                    except errors.ForeignKeyViolation:
                        cursor.execute("ROLLBACK TO SAVEPOINT purge_step")
                        continue
                    deleted = max(cursor.rowcount, 0)  # before RELEASE resets it
                    cursor.execute("RELEASE SAVEPOINT purge_step")
                    counts[table] = deleted
                    left.remove(table)
                    progress = True
                if not progress:
                    raise RuntimeError(f"These tables could not be emptied: {left}")
        return counts

    def enqueue_event(self, event_id: str, payload: dict[str, Any]) -> bool:
        event = payload.get("event")
        if not isinstance(event, dict):
            raise ValueError("Webhook event payload is required for tenant routing")
        context = tenant_context_from_line_event(
            event,
            namespace=self.namespace,
            request_id=str(payload.get("request_id") or "") or None,
        )
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO webhook_events(tenant_id, event_id, payload)
                VALUES (%s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, event_id) DO NOTHING
                RETURNING id
                """,
                (context.tenant_id, event_id, json.dumps(payload, ensure_ascii=False)),
            )
            inserted = cursor.fetchone()
            if inserted is None:
                return False
            cursor.execute(
                """
                INSERT INTO jobs(tenant_id, event_id, payload)
                VALUES (%s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, event_id) DO NOTHING
                """,
                (context.tenant_id, event_id, json.dumps(payload, ensure_ascii=False)),
            )
            # Wakes idle workers waiting on LISTEN instead of polling; NOTIFY
            # only reaches other sessions once this transaction commits (the
            # _transaction() context manager below), so a rollback here never
            # wakes anyone for a job that was never actually queued.
            cursor.execute(
                "SELECT pg_notify(%s, '')", (self.settings.job_notify_channel,)
            )
            return True

    def claim_next_job(self, max_attempts: int) -> dict[str, Any] | None:
        with self._connection() as connection:
            try:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT * FROM app.claim_next_job(%s)", (max_attempts,))
                    result = _row(cursor.fetchone())
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        if result is None:
            return None
        payload = _json(result.pop("payload"), {})
        event = payload.get("event") if isinstance(payload, dict) else None
        if not isinstance(event, dict):
            raise RuntimeError("Claimed job does not contain a LINE event")
        context = tenant_context_from_line_event(
            event,
            namespace=self.namespace,
            request_id=str(payload.get("request_id") or "") or None,
        )
        if str(context.tenant_id) != str(result["tenant_id"]):
            raise RuntimeError("Claimed job tenant does not match its verified LINE source")
        if (
            context.scope_type.value != str(result["scope_type"])
            or context.line_scope_id != str(result["line_scope_id"])
        ):
            raise RuntimeError("Claimed job scope does not match its verified LINE source")
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                "SELECT legacy_id FROM jobs WHERE id = %s",
                (result["id"],),
            )
            legacy = _row(cursor.fetchone())
        if legacy is None:
            raise RuntimeError("Claimed job could not be resolved in its tenant scope")
        return {
            "id": int(legacy["legacy_id"]),
            "payload": payload,
            "attempts": int(result["attempt_count"]),
            "available_at": result["available_at"],
            "lease_until": result["lease_until"],
            "tenant_context": context,
        }

    def renew_job_lease(
        self, job_id: int, current_lease_until: datetime, *, lease_seconds: int = 120
    ) -> datetime | None:
        """Extend a still-processing job's lease so a slow AI/network call doesn't
        let another worker's claim_next_job() reap and re-claim it mid-flight.

        Fenced on the caller's own last-known lease_until: if that no longer
        matches (the lease already expired and got reclaimed by someone else),
        this returns None instead of silently renewing a claim that isn't ours
        anymore, so the caller can stop and log instead of proceeding unaware.
        """

        context = self._require_active_context()
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE jobs
                SET lease_until = now() + make_interval(secs => %s), updated_at = now()
                WHERE legacy_id = %s AND status = 'processing' AND lease_until = %s
                RETURNING lease_until
                """,
                (lease_seconds, job_id, current_lease_until),
            )
            row = _row(cursor.fetchone())
        return row["lease_until"] if row else None

    def complete_job(self, job_id: int, *, lease_until: datetime | None = None) -> None:
        context = self._require_active_context()
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE jobs
                SET status = 'completed', lease_until = NULL, updated_at = now()
                WHERE legacy_id = %s AND status = 'processing'
                  AND (%s::timestamptz IS NULL OR lease_until = %s)
                """,
                (job_id, lease_until, lease_until),
            )

    def fail_job(
        self,
        job_id: int,
        attempts: int,
        error: str,
        max_attempts: int,
        *,
        lease_until: datetime | None = None,
    ) -> None:
        context = self._require_active_context()
        status = "failed" if attempts >= max_attempts else "queued"
        available_at = _utc_now() + timedelta(seconds=min(300, 2**min(attempts, 8)))
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE jobs
                SET status = %s, available_at = %s, lease_until = NULL,
                    last_error = %s, updated_at = now()
                WHERE legacy_id = %s AND status = 'processing'
                  AND (%s::timestamptz IS NULL OR lease_until = %s)
                """,
                (status, available_at, error[:2000], job_id, lease_until, lease_until),
            )

    def create_note(
        self,
        *,
        user_id: str,
        kind: str,
        webhook_event_id: str | None = None,
        line_message_id: str | None = None,
        original_text: str = "",
        file_name: str | None = None,
        file_size: int | None = None,
    ) -> dict[str, Any]:
        context = self._context_for_scope(user_id)
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO notes(
                    tenant_id, created_by_user_id, kind, webhook_event_id,
                    line_message_id, original_text, file_name, file_size
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, line_message_id) DO UPDATE
                SET updated_at = now()
                RETURNING *
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    kind,
                    webhook_event_id,
                    line_message_id,
                    original_text,
                    file_name,
                    file_size,
                ),
            )
            note = _row(cursor.fetchone())
        if note is None:
            raise RuntimeError("Note was not created")
        return self._note_result(note, user_id)

    def update_note(self, note_id: int, user_id: str, **fields: Any) -> dict[str, Any]:
        allowed = {
            "original_text",
            "extracted_text",
            "summary",
            "tags_json",
            "file_name",
            "mime_type",
            "file_size",
            "sha256",
            "telegram_chat_id",
            "telegram_message_id",
            "telegram_file_id",
            "embedding_json",
            "status",
            "error_message",
        }
        invalid = set(fields).difference(allowed)
        if invalid:
            raise ValueError(f"Unsupported note fields: {sorted(invalid)}")
        context = self._context_for_scope(user_id)
        assignments: list[str] = []
        params: list[Any] = []
        # A single UPDATE statement cannot assign to the same column twice
        # ("multiple assignments to same column"). embedding_json and the
        # telegram_* fields all live inside storage_reference, so every one
        # of them present in this call must merge into exactly one
        # jsonb_build_object() rather than one assignment per field —
        # the normal call right after a Telegram upload finishes sets
        # telegram_chat_id, telegram_message_id, and telegram_file_id
        # together, which previously always produced this error.
        storage_reference_pairs: list[tuple[str, str, Any]] = []
        for key, value in fields.items():
            if key == "tags_json":
                assignments.append("tags = %s::jsonb")
                params.append(value if isinstance(value, str) else json.dumps(value))
            elif key == "embedding_json":
                # Chunk vectors are authoritative in PostgreSQL. The legacy
                # note-level embedding is retained only as metadata.
                storage_reference_pairs.append(
                    ("legacy_embedding", "jsonb", value if value else "null")
                )
            elif key in {"telegram_chat_id", "telegram_message_id"}:
                # Same class of bug fixed in r5 for update_cached_chat_file:
                # jsonb_build_object(%s, %s) leaves psycopg no way to infer a
                # bare parameter's type, so a NULL value here (a note whose
                # Telegram upload has not attached a chat/message id yet)
                # made every subsequent note update on that image/file fail
                # with "could not determine data type of parameter $1" —
                # blocking the whole attachment, not just this one field.
                storage_reference_pairs.append((key, "bigint", value))
            elif key == "telegram_file_id":
                storage_reference_pairs.append((key, "text", value))
            else:
                assignments.append(f"{key} = %s")
                params.append(value)
        if storage_reference_pairs:
            pieces = []
            for reference_key, cast, reference_value in storage_reference_pairs:
                pieces.append(f"%s::text, %s::{cast}")
                params.append(reference_key)
                params.append(reference_value)
            assignments.append(
                "storage_reference = storage_reference || jsonb_build_object("
                + ", ".join(pieces)
                + ")"
            )
        if not assignments:
            return self.get_note(note_id, user_id, include_deleted=True) or {}
        assignments.append("updated_at = now()")
        with self._transaction(context) as cursor:
            cursor.execute(
                f"""
                UPDATE notes SET {', '.join(assignments)}
                WHERE legacy_id = %s
                RETURNING *
                """,
                (*params, note_id),
            )
            note = _row(cursor.fetchone())
        if note is None:
            raise ValueError("Cannot update a missing, deleted, or foreign note")
        return self._note_result(note, user_id)

    def get_note(
        self,
        note_id: int,
        user_id: str,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        deleted_clause = "" if include_deleted else "AND deleted_at IS NULL"
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                f"""
                SELECT legacy_id AS id, * FROM notes
                WHERE legacy_id = %s {deleted_clause}
                """,
                (note_id,),
            )
            note = _row(cursor.fetchone())
        return self._note_result(note, user_id) if note else None

    def get_note_for_user(self, note_id: int, user_id: str) -> dict[str, Any] | None:
        return self.get_note(note_id, user_id)

    def record_outbound_note_message(
        self, scope_id: str, line_message_id: str, note_id: int
    ) -> None:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute("SELECT id FROM notes WHERE legacy_id = %s", (note_id,))
            target = _row(cursor.fetchone())
            if target is None:
                raise ValueError(
                    "Outbound note message target does not belong to tenant scope"
                )
            cursor.execute(
                """
                INSERT INTO outbound_note_messages(tenant_id, line_message_id, note_id)
                VALUES (%s, %s, %s)
                ON CONFLICT (tenant_id, line_message_id) DO UPDATE
                SET note_id = EXCLUDED.note_id
                """,
                (context.tenant_id, line_message_id, target["id"]),
            )

    def get_outbound_note_message(
        self, scope_id: str, line_message_id: str
    ) -> int | None:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT n.legacy_id AS note_id FROM outbound_note_messages AS m
                JOIN notes AS n ON n.id = m.note_id
                WHERE m.tenant_id = %s AND m.line_message_id = %s
                """,
                (context.tenant_id, line_message_id),
            )
            row = _row(cursor.fetchone())
        return int(row["note_id"]) if row else None

    def record_outbound_reminder_message(
        self, scope_id: str, line_message_id: str, reminder_id: int
    ) -> None:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute("SELECT id FROM reminders WHERE legacy_id = %s", (reminder_id,))
            target = _row(cursor.fetchone())
            if target is None:
                raise ValueError(
                    "Outbound reminder message target does not belong to tenant scope"
                )
            cursor.execute(
                """
                INSERT INTO outbound_reminder_messages(tenant_id, line_message_id, reminder_id)
                VALUES (%s, %s, %s)
                ON CONFLICT (tenant_id, line_message_id) DO UPDATE
                SET reminder_id = EXCLUDED.reminder_id
                """,
                (context.tenant_id, line_message_id, target["id"]),
            )

    def get_outbound_reminder_message(
        self, scope_id: str, line_message_id: str
    ) -> int | None:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT r.legacy_id AS reminder_id FROM outbound_reminder_messages AS m
                JOIN reminders AS r ON r.id = m.reminder_id
                WHERE m.tenant_id = %s AND m.line_message_id = %s
                """,
                (context.tenant_id, line_message_id),
            )
            row = _row(cursor.fetchone())
        return int(row["reminder_id"]) if row else None

    def get_note_by_line_message(
        self,
        line_message_id: str,
        user_id: str,
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT legacy_id AS id, * FROM notes
                WHERE line_message_id = %s
                """,
                (line_message_id,),
            )
            note = _row(cursor.fetchone())
        return self._note_result(note, user_id) if note else None

    def get_conversation_turn_by_source_message_id(
        self,
        user_id: str,
        source_message_id: str,
    ) -> dict[str, Any] | None:
        """Return a prior direct-chat user turn addressed by its LINE id."""

        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT role, content, source_message_id, created_at
                FROM conversation_turns
                WHERE tenant_id = %s
                  AND actor_user_id = %s
                  AND role = 'user'
                  AND source_message_id = %s
                ORDER BY id DESC
                LIMIT 1
                """,
                (context.tenant_id, context.actor_user_id, source_message_id),
            )
            return _row(cursor.fetchone())

    def _note_result(self, note: dict[str, Any], user_id: str) -> dict[str, Any]:
        result = dict(note)
        result["id"] = int(result["legacy_id"])
        result["user_id"] = user_id
        reference = _json(result.get("storage_reference"), {})
        result["tags_json"] = json.dumps(_json(result.get("tags"), []), ensure_ascii=False)
        result["telegram_chat_id"] = reference.get("telegram_chat_id")
        result["telegram_message_id"] = reference.get("telegram_message_id")
        result["telegram_file_id"] = reference.get("telegram_file_id")
        result["embedding_json"] = (
            json.dumps(reference["legacy_embedding"])
            if "legacy_embedding" in reference
            else None
        )
        return result

    def set_note_error(self, note_id: int, user_id: str, error: str) -> None:
        self.update_note(note_id, user_id, status="failed", error_message=error[:2000])

    def find_duplicate(self, user_id: str, sha256: str, exclude_id: int) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT legacy_id AS id, * FROM notes
                WHERE sha256 = %s AND legacy_id <> %s AND deleted_at IS NULL AND status = 'ready'
                ORDER BY created_at DESC LIMIT 1
                """,
                (sha256, exclude_id),
            )
            note = _row(cursor.fetchone())
        return self._note_result(note, user_id) if note else None

    def recent_notes(self, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        return self._ready_notes(user_id, limit)

    def list_active_notes(self, user_id: str) -> list[dict[str, Any]]:
        """Every note not deleted, newest first -- still being saved or left
        failed too, as in SQLite. r169: only the ready ones came back here,
        at most 3,000, so 「…」 and 「…」 missed the notes
        that failed but kept the user's words (7 from August). Who wants only
        the ready ones asks for them (index maintenance does)."""

        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT legacy_id AS id, * FROM notes
                WHERE deleted_at IS NULL
                ORDER BY created_at DESC
                """
            )
            rows = [dict(row) for row in cursor.fetchall()]
        return [self._note_result(row, user_id) for row in rows]

    def _ready_notes(self, user_id: str, limit: int) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT legacy_id AS id, * FROM notes
                WHERE deleted_at IS NULL AND status = 'ready'
                ORDER BY created_at DESC LIMIT %s
                """,
                (limit,),
            )
            rows = [dict(row) for row in cursor.fetchall()]
        return [self._note_result(row, user_id) for row in rows]

    @staticmethod
    def _vector_literal(values: list[float] | None) -> str | None:
        if values is None:
            return None
        return "[" + ",".join(format(float(value), ".17g") for value in values) + "]"

    @staticmethod
    def _vector_json(value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, list):
            return json.dumps(value)
        text = str(value).strip()
        if not text:
            return None
        if text.startswith("[") and text.endswith("]"):
            try:
                return json.dumps([float(item) for item in text[1:-1].split(",") if item])
            except ValueError:
                return None
        return None

    @staticmethod
    def _chunk_constraints(
        target_kinds: set[str] | list[str] | tuple[str, ...] | None,
        *,
        embedding_provider: str | None,
        embedding_model: str | None,
        embedding_dimensions: int | None,
        index_version: int | None,
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if target_kinds:
            requested = set(target_kinds)
            kind_clauses: list[str] = []
            if "image" in requested:
                kind_clauses.append("(n.kind = 'image' OR n.mime_type LIKE 'image/%%')")
            if "file" in requested:
                kind_clauses.append(
                    "(n.kind IN ('file', 'audio', 'video') "
                    "AND COALESCE(n.mime_type, '') NOT LIKE 'image/%%')"
                )
            if "link" in requested:
                kind_clauses.append("n.kind = 'link'")
            if "note" in requested:
                kind_clauses.append("n.kind = 'text'")
            clauses.append("(" + " OR ".join(kind_clauses) + ")" if kind_clauses else "FALSE")
        for column, value in (
            ("embedding_provider", embedding_provider),
            ("embedding_model", embedding_model),
            ("embedding_dimensions", embedding_dimensions),
            ("index_version", index_version),
        ):
            if value is not None:
                clauses.append(f"c.{column} = %s")
                parameters.append(value)
        return clauses, parameters

    def replace_content_chunks(
        self,
        note_id: int,
        user_id: str,
        chunks: list[tuple[str, list[float] | None]],
        *,
        embedding_provider: str | None = None,
        embedding_model: str | None = None,
        embedding_dimensions: int | None = None,
        index_version: int = 1,
    ) -> None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT id FROM notes
                WHERE legacy_id = %s AND deleted_at IS NULL
                FOR UPDATE
                """,
                (note_id,),
            )
            note = _row(cursor.fetchone())
            if note is None:
                raise ValueError("Cannot index a missing, deleted, or foreign note")
            cursor.execute("DELETE FROM content_chunks WHERE note_id = %s", (note["id"],))
            for ordinal, (content, embedding) in enumerate(chunks):
                # content_chunks_check requires embedding/provider/model to be
                # NULL together or non-NULL together, per row. A caller that
                # passes embedding_provider/model at the function level (every
                # _index_content_chunks call does, via embedding_identity)
                # while some rows in this same batch have no embedding used
                # to apply that provider/model to those rows anyway, violating
                # the constraint and rolling back the entire batch -- this is
                # not hypothetical, it reliably broke _handle_binary's first,
                # lexical-only indexing pass (whole_embedding=None) every
                # single time, silently leaving the note with zero chunks
                # once the caller's retry took the already-"ready" shortcut
                # that never re-indexes (confirmed via a live reproduction
                # and a real production job's captured CheckViolation,
                # 2026-08-18). Deciding provider/model per row, not per call,
                # fixes the all-None batch, the all-present batch, and a
                # partially-failed per-chunk embedding batch alike.
                if embedding is None:
                    dimensions = None
                    provider = None
                    model = None
                else:
                    dimensions = (
                        embedding_dimensions
                        if embedding_dimensions is not None
                        else len(embedding)
                    )
                    provider = embedding_provider or "legacy"
                    model = embedding_model or "unknown"
                cursor.execute(
                    """
                    INSERT INTO content_chunks(
                        tenant_id, note_id, ordinal, content, embedding,
                        embedding_provider, embedding_model, embedding_dimensions,
                        index_version
                    ) VALUES (%s, %s, %s, %s, CAST(%s AS vector), %s, %s, %s, %s)
                    """,
                    (
                        context.tenant_id,
                        note["id"],
                        ordinal,
                        content,
                        self._vector_literal(embedding),
                        provider,
                        model,
                        dimensions,
                        index_version,
                    ),
                )

    def _chunk_result(self, row: dict[str, Any], user_id: str) -> dict[str, Any]:
        result = dict(row)
        result["id"] = int(result["note_legacy_id"])
        result["note_id"] = int(result["note_legacy_id"])
        result["chunk_id"] = int(result["chunk_legacy_id"])
        result["user_id"] = user_id
        reference = _json(result.get("storage_reference"), {})
        result["tags_json"] = json.dumps(_json(result.get("tags"), []), ensure_ascii=False)
        result["telegram_chat_id"] = reference.get("telegram_chat_id")
        result["telegram_message_id"] = reference.get("telegram_message_id")
        result["telegram_file_id"] = reference.get("telegram_file_id")
        result["chunk_embedding_json"] = self._vector_json(result.get("chunk_embedding"))
        result["chunk_embedding_provider"] = result.get("embedding_provider")
        result["chunk_embedding_model"] = result.get("embedding_model")
        result["chunk_embedding_dimensions"] = result.get("embedding_dimensions")
        result["chunk_index_version"] = result.get("index_version")
        return result

    def _search_chunks(
        self,
        user_id: str,
        *,
        clause: str = "",
        parameters: list[Any] | None = None,
        order_parameters: list[Any] | None = None,
        select_extra: str = "",
        select_parameters: list[Any] | None = None,
        limit: int,
        target_kinds: set[str] | list[str] | tuple[str, ...] | None,
        embedding_provider: str | None,
        embedding_model: str | None,
        embedding_dimensions: int | None,
        index_version: int | None,
        order_by: str,
    ) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)
        constraints, constraint_parameters = self._chunk_constraints(
            target_kinds,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            index_version=index_version,
        )
        filters = ["n.deleted_at IS NULL", "n.status = 'ready'"]
        if clause:
            filters.append(clause)
        filters.extend(constraints)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                f"""
                SELECT
                    c.legacy_id AS chunk_legacy_id,
                    c.content AS chunk_content,
                    c.embedding AS chunk_embedding,
                    c.ordinal,
                    c.embedding_provider,
                    c.embedding_model,
                    c.embedding_dimensions,
                    c.index_version,
                    n.legacy_id AS note_legacy_id,
                    n.*
                    {select_extra}
                FROM content_chunks AS c
                JOIN notes AS n ON n.id = c.note_id
                WHERE {' AND '.join(filters)}
                ORDER BY {order_by}
                LIMIT %s
                """,
                (
                    *(select_parameters or []),
                    *(parameters or []),
                    *constraint_parameters,
                    *(order_parameters or []),
                    limit,
                ),
            )
            rows = [_row(row) for row in cursor.fetchall()]
        return [self._chunk_result(row, user_id) for row in rows if row is not None]

    def search_chunk_pool(
        self,
        user_id: str,
        limit: int = 10_000,
        target_kinds: set[str] | list[str] | tuple[str, ...] | None = None,
        *,
        embedding_provider: str | None = None,
        embedding_model: str | None = None,
        embedding_dimensions: int | None = None,
        index_version: int | None = None,
    ) -> list[dict[str, Any]]:
        return self._search_chunks(
            user_id,
            limit=limit,
            target_kinds=target_kinds,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            index_version=index_version,
            order_by="n.created_at DESC, c.ordinal",
        )

    def search_chunks_fts(
        self,
        user_id: str,
        match_query: str,
        limit: int = 200,
        target_kinds: set[str] | list[str] | tuple[str, ...] | None = None,
        *,
        embedding_provider: str | None = None,
        embedding_model: str | None = None,
        embedding_dimensions: int | None = None,
        index_version: int | None = None,
    ) -> list[dict[str, Any]]:
        if not match_query.strip():
            return []
        return self._search_chunks(
            user_id,
            clause="c.content_tsv @@ websearch_to_tsquery('simple', %s)",
            parameters=[match_query],
            order_parameters=[match_query],
            limit=limit,
            target_kinds=target_kinds,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            index_version=index_version,
            order_by=(
                "ts_rank_cd(c.content_tsv, websearch_to_tsquery('simple', %s)) DESC, "
                "n.created_at DESC, c.ordinal"
            ),
        )

    def search_chunks_vector(
        self,
        user_id: str,
        query_embedding: list[float],
        limit: int = 200,
        target_kinds: set[str] | list[str] | tuple[str, ...] | None = None,
        *,
        embedding_provider: str | None = None,
        embedding_model: str | None = None,
        embedding_dimensions: int | None = None,
        index_version: int | None = None,
    ) -> list[dict[str, Any]]:
        vector = self._vector_literal(query_embedding)
        if vector is None:
            return []
        rows = self._search_chunks(
            user_id,
            clause="c.embedding IS NOT NULL",
            limit=limit,
            target_kinds=target_kinds,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            index_version=index_version,
            select_extra=", c.embedding <=> CAST(%s AS vector) AS vector_distance",
            select_parameters=[vector],
            order_by="c.embedding <=> CAST(%s AS vector), n.created_at DESC, c.ordinal",
            order_parameters=[vector],
        )
        for row in rows:
            try:
                row["vector_similarity"] = 1.0 - float(row["vector_distance"])
            except (KeyError, TypeError, ValueError):
                row["vector_similarity"] = 0.0
        return rows

    @staticmethod
    def _reminder_result(reminder: dict[str, Any], user_id: str) -> dict[str, Any]:
        result = dict(reminder)
        result["id"] = int(result["legacy_id"])
        result["user_id"] = user_id
        resolution = _json(result.get("resolution"), {})
        result["resolution_json"] = json.dumps(resolution, ensure_ascii=False)
        result["original_time_text"] = resolution.get("original_time_text", "")
        result["target_user_id"] = resolution.get("target_user_id")
        result["target_display_name"] = resolution.get("target_display_name")
        result["target_name"] = resolution.get("target_name")
        result["retry_key"] = resolution.get("retry_key")
        return result

    @staticmethod
    def _reminder_payload(
        content: str,
        *,
        delivery_text: str | None,
        target_user_id: str | None,
        target_display_name: str | None,
        target_name: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": delivery_text or reminder_delivery_text(content)}
        if target_user_id:
            payload["mentions"] = [
                {
                    "user_id": target_user_id,
                    "display_name": target_display_name or target_name or target_user_id,
                }
            ]
        elif target_name:
            payload["text"] = f"{target_name} {str(payload['text']).lstrip()}"
        return payload

    def create_reminder(
        self,
        *,
        user_id: str,
        source_line_message_id: str | None,
        content: str,
        due_at: datetime,
        delivery_text: str | None = None,
        timezone: str = "Asia/Taipei",
        original_time_text: str = "",
        resolution: dict[str, Any] | None = None,
        target_user_id: str | None = None,
        target_display_name: str | None = None,
        target_name: str | None = None,
    ) -> dict[str, Any]:
        context = self._context_for_scope(user_id)
        due = due_at if due_at.tzinfo is not None else due_at.replace(tzinfo=UTC)
        retry_key = uuid4()
        resolution_value = dict(resolution or {})
        resolution_value.update(
            {
                "original_time_text": original_time_text,
                "target_user_id": target_user_id,
                "target_display_name": target_display_name,
                "target_name": target_name,
                "retry_key": str(retry_key),
            }
        )
        payload = self._reminder_payload(
            content,
            delivery_text=delivery_text,
            target_user_id=target_user_id,
            target_display_name=target_display_name,
            target_name=target_name,
        )
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO reminders(
                    tenant_id, created_by_user_id, source_line_message_id, content,
                    due_at, timezone, target_line_user_id, resolution
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, source_line_message_id) DO UPDATE
                SET updated_at = now()
                RETURNING *
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    source_line_message_id,
                    content,
                    due.astimezone(UTC),
                    timezone,
                    user_id,
                    json.dumps(resolution_value, ensure_ascii=False),
                ),
            )
            reminder = _row(cursor.fetchone())
            if reminder is None:
                raise RuntimeError("Reminder was not created")
            payload = with_series(payload, resolution_value, reminder.get("legacy_id"))
            cursor.execute(
                """
                INSERT INTO reminder_deliveries(
                    tenant_id, reminder_id, line_target_id, payload, retry_key, available_at
                ) VALUES (%s, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT DO NOTHING
                """,
                (
                    context.tenant_id,
                    reminder["id"],
                    user_id,
                    json.dumps(payload, ensure_ascii=False),
                    retry_key,
                    due.astimezone(UTC),
                ),
            )
            cursor.execute(
                """
                INSERT INTO operation_log(
                    tenant_id, actor_user_id, operation, target_kind, target_id,
                    details, idempotency_key
                ) VALUES (%s, %s, 'create_reminder', 'reminder', %s, %s::jsonb, %s)
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    reminder["id"],
                    json.dumps({"due_at": due.isoformat(), "timezone": timezone}),
                    f"reminder:create:{retry_key}",
                ),
            )
            # Same commit-gated NOTIFY pattern as enqueue_event()/soft_delete():
            # wakes the reminder loop promptly for a new delivery instead of
            # leaving it to the next fallback poll (r60). This does not make
            # the loop event-driven the way the job queue became in r55 --
            # due_at simply arriving is not a write this transaction can
            # notify about -- it only shortens the delay for the delivery
            # this call just created.
            cursor.execute(
                "SELECT pg_notify(%s, '')", (self.settings.reminder_notify_channel,)
            )
        return self._reminder_result(reminder, user_id)

    def get_reminder(self, reminder_id: int, user_id: str) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute("SELECT * FROM reminders WHERE legacy_id = %s", (reminder_id,))
            reminder = _row(cursor.fetchone())
        return self._reminder_result(reminder, user_id) if reminder else None

    def list_pending_reminders(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT * FROM reminders
                WHERE status IN ('scheduled', 'queued')
                ORDER BY due_at, legacy_id LIMIT %s
                """,
                (limit,),
            )
            reminders = [_row(row) for row in cursor.fetchall()]
        return [self._reminder_result(row, user_id) for row in reminders if row is not None]

    def cancel_reminder(self, reminder_id: int, user_id: str) -> bool:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE reminders SET status = 'cancelled', updated_at = now()
                WHERE legacy_id = %s AND status IN ('scheduled', 'queued')
                RETURNING id
                """,
                (reminder_id,),
            )
            reminder = _row(cursor.fetchone())
            if reminder is None:
                return False
            cursor.execute(
                """
                UPDATE reminder_deliveries SET status = 'cancelled', updated_at = now()
                WHERE reminder_id = %s AND status IN ('scheduled', 'queued')
                """,
                (reminder["id"],),
            )
            cursor.execute(
                "DELETE FROM dialogue_references WHERE reminder_id = %s",
                (reminder["id"],),
            )
            cursor.execute(
                """
                INSERT INTO operation_log(
                    tenant_id, actor_user_id, operation, target_kind, target_id, details
                ) VALUES (%s, %s, 'cancel_reminder', 'reminder', %s, '{}'::jsonb)
                """,
                (context.tenant_id, context.actor_user_id, reminder["id"]),
            )
        return True

    def reschedule_reminder(
        self,
        reminder_id: int,
        user_id: str,
        due_at: datetime,
        *,
        timezone: str | None = None,
        original_time_text: str | None = None,
        resolution: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        due = due_at if due_at.tzinfo is not None else due_at.replace(tzinfo=UTC)
        retry_key = uuid4()
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                "SELECT * FROM reminders WHERE legacy_id = %s FOR UPDATE",
                (reminder_id,),
            )
            old = _row(cursor.fetchone())
            if old is None or old["status"] not in {"scheduled", "queued"}:
                return None
            merged_resolution = _json(old.get("resolution"), {})
            if resolution is not None:
                merged_resolution.update(resolution)
            if original_time_text is not None:
                merged_resolution["original_time_text"] = original_time_text
            merged_resolution["retry_key"] = str(retry_key)
            # r115: a series keeps its days; the new time sets its time of day.
            rule = repeat_of(merged_resolution)
            if rule is not None:
                rule, due = moved_series(rule, due)
                merged_resolution["repeat"] = rule.as_dict()
            cursor.execute(
                """
                UPDATE reminders
                SET due_at = %s, status = 'scheduled', last_error = NULL,
                    timezone = COALESCE(%s, timezone), resolution = %s::jsonb,
                    updated_at = now()
                WHERE id = %s
                RETURNING *
                """,
                (
                    due.astimezone(UTC),
                    timezone,
                    json.dumps(merged_resolution, ensure_ascii=False),
                    old["id"],
                ),
            )
            reminder = _row(cursor.fetchone())
            payload = with_series(
                self._reminder_payload(
                    str(old["content"]),
                    delivery_text=None,
                    target_user_id=merged_resolution.get("target_user_id"),
                    target_display_name=merged_resolution.get("target_display_name"),
                    target_name=merged_resolution.get("target_name"),
                ),
                merged_resolution,
                old.get("legacy_id"),
            )
            cursor.execute(
                """
                UPDATE reminder_deliveries
                SET line_target_id = %s, payload = %s::jsonb, retry_key = %s,
                    available_at = %s, lease_until = NULL, attempt_count = 0,
                    first_attempt_at = NULL, last_attempt_at = NULL, accepted_at = NULL,
                    sent_at = NULL, last_error = NULL, status = 'scheduled', updated_at = now()
                WHERE reminder_id = %s
                  AND status IN ('scheduled', 'queued', 'leased', 'sending')
                RETURNING id
                """,
                (
                    old["target_line_user_id"],
                    json.dumps(payload, ensure_ascii=False),
                    retry_key,
                    due.astimezone(UTC),
                    old["id"],
                ),
            )
            if cursor.fetchone() is None:
                cursor.execute(
                    """
                    INSERT INTO reminder_deliveries(
                        tenant_id, reminder_id, line_target_id, payload, retry_key, available_at
                    ) VALUES (%s, %s, %s, %s::jsonb, %s, %s)
                    """,
                    (
                        context.tenant_id,
                        old["id"],
                        old["target_line_user_id"],
                        json.dumps(payload, ensure_ascii=False),
                        retry_key,
                        due.astimezone(UTC),
                    ),
                )
            cursor.execute(
                "SELECT pg_notify(%s, '')", (self.settings.reminder_notify_channel,)
            )
        return self._reminder_result(reminder, user_id) if reminder else None

    def _context_from_claim(self, row: dict[str, Any]) -> TenantContext:
        scope_type = ScopeType(str(row["scope_type"]))
        line_scope_id = str(row["line_scope_id"])
        actor_line_user_id = line_scope_id if scope_type is ScopeType.DIRECT else None
        actor_user_id = (
            uuid5(self.namespace, f"line-user:{actor_line_user_id}")
            if actor_line_user_id
            else None
        )
        return TenantContext(
            tenant_id=row["tenant_id"],
            scope_type=scope_type,
            line_scope_id=line_scope_id,
            actor_user_id=actor_user_id,
            actor_line_user_id=actor_line_user_id,
        )

    @staticmethod
    def _active_delivery_source() -> str:
        source = _ACTIVE_DELIVERY_SOURCE.get()
        if source not in {"reminder", "outbox"}:
            raise ValueError("A delivery mutation requires a claimed delivery context")
        return source

    def claim_next_delivery(self, max_attempts: int) -> dict[str, Any] | None:
        with self._connection() as connection:
            try:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT * FROM app.claim_next_delivery(%s)", (max_attempts,)
                    )
                    claimed = _row(cursor.fetchone())
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        if claimed is None:
            return None
        context = self._context_from_claim(claimed)
        source = str(claimed["delivery_source"])
        table = "reminder_deliveries" if source == "reminder" else "delivery_outbox"
        key_column = "retry_key" if source == "reminder" else "idempotency_key"
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                f"""
                SELECT legacy_id, {key_column}::text AS idempotency_key
                FROM {table} WHERE id = %s
                """,
                (claimed["id"],),
            )
            legacy = _row(cursor.fetchone())
        if legacy is None:
            raise RuntimeError("Claimed delivery could not be resolved in its tenant scope")
        return {
            "id": int(legacy["legacy_id"]),
            "user_id": str(claimed["line_target_id"]),
            "kind": str(claimed["kind"]),
            "payload": _json(claimed["payload"], {}),
            "idempotency_key": str(legacy["idempotency_key"]),
            "attempts": int(claimed["attempt_count"]),
            "lease_until": claimed["lease_until"],
            "available_at": claimed["available_at"],
            "delivery_source": source,
            "tenant_context": context,
        }

    def _delivery_tables(self) -> tuple[str, str, str, str]:
        source = self._active_delivery_source()
        if source == "reminder":
            return (
                "reminder_deliveries",
                "reminder_delivery_attempts",
                "delivery_id",
                "retry_key",
            )
        return ("delivery_outbox", "delivery_attempts", "outbox_id", "idempotency_key")

    def begin_delivery(self, delivery_id: int) -> bool:
        context = self._require_active_context()
        table, _, _, _ = self._delivery_tables()
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                f"""
                SELECT id, reminder_id FROM {table}
                WHERE legacy_id = %s AND status = 'leased' AND lease_until >= now()
                FOR UPDATE
                """,
                (delivery_id,),
            )
            delivery = _row(cursor.fetchone())
            if delivery is None:
                return False
            # Refresh the lease from the moment sending actually starts, not
            # from whenever claim_next_delivery originally ran — this gives
            # the LINE push call its full lease window instead of whatever
            # was left over, so a slow API response doesn't make the lease
            # look expired to another worker's reap-and-reclaim step.
            cursor.execute(
                f"""
                UPDATE {table}
                SET status = 'sending', lease_until = now() + interval '60 seconds',
                    last_attempt_at = now(), updated_at = now()
                WHERE id = %s
                """,
                (delivery["id"],),
            )
            if delivery.get("reminder_id") is not None:
                cursor.execute(
                    """
                    UPDATE reminders SET status = 'sending', updated_at = now()
                    WHERE id = %s AND status = 'leased'
                    """,
                    (delivery["reminder_id"],),
                )
        return True

    def mark_delivery_accepted(self, delivery_id: int) -> None:
        context = self._require_active_context()
        table, attempts_table, attempts_column, _ = self._delivery_tables()
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                f"""
                SELECT id, attempt_count FROM {table}
                WHERE legacy_id = %s AND status = 'sending'
                FOR UPDATE
                """,
                (delivery_id,),
            )
            delivery = _row(cursor.fetchone())
            if delivery is None:
                return
            cursor.execute(
                f"""
                UPDATE {table}
                SET accepted_at = COALESCE(accepted_at, now()), updated_at = now()
                WHERE id = %s
                """,
                (delivery["id"],),
            )
            cursor.execute(
                f"""
                INSERT INTO {attempts_table}(
                    tenant_id, {attempts_column}, attempt_number, outcome
                ) VALUES (%s, %s, %s, 'accepted')
                ON CONFLICT (tenant_id, {attempts_column}, attempt_number) DO NOTHING
                """,
                (context.tenant_id, delivery["id"], delivery["attempt_count"]),
            )

    def complete_delivery(self, delivery_id: int) -> None:
        context = self._require_active_context()
        table, attempts_table, attempts_column, _ = self._delivery_tables()
        with self._transaction(context, bootstrap=False) as cursor:
            # The lease_until >= now() check is a fencing guard: if it has
            # already expired, claim_next_delivery()'s reap step may already
            # have reset (and possibly re-claimed) this row, so this worker's
            # own send should not be trusted as authoritative anymore.
            cursor.execute(
                f"""
                SELECT id, reminder_id, attempt_count FROM {table}
                WHERE legacy_id = %s AND status = 'sending' AND lease_until >= now()
                FOR UPDATE
                """,
                (delivery_id,),
            )
            delivery = _row(cursor.fetchone())
            if delivery is None:
                return
            cursor.execute(
                f"""
                UPDATE {table}
                SET status = 'sent', accepted_at = COALESCE(accepted_at, now()),
                    sent_at = now(), lease_until = NULL, last_error = NULL, updated_at = now()
                WHERE id = %s
                """,
                (delivery["id"],),
            )
            cursor.execute(
                f"""
                INSERT INTO {attempts_table}(
                    tenant_id, {attempts_column}, attempt_number, outcome
                ) VALUES (%s, %s, %s, 'sent')
                ON CONFLICT (tenant_id, {attempts_column}, attempt_number) DO NOTHING
                """,
                (context.tenant_id, delivery["id"], delivery["attempt_count"]),
            )
            if delivery.get("reminder_id") is not None and not self._continue_series(
                cursor, context, table, delivery
            ):
                cursor.execute(
                    """
                    UPDATE reminders
                    SET status = 'sent', sent_at = now(), last_error = NULL, updated_at = now()
                    WHERE id = %s AND status IN ('scheduled', 'queued', 'leased', 'sending')
                    """,
                    (delivery["reminder_id"],),
                )
                cursor.execute(
                    "DELETE FROM dialogue_references WHERE reminder_id = %s",
                    (delivery["reminder_id"],),
                )

    def _continue_series(
        self,
        cursor: Any,
        context: TenantContext,
        table: str,
        delivery: dict[str, Any],
        *,
        error: str | None = None,
    ) -> bool:
        """r115: a repeating reminder is not over when one delivery is. The
        same row moves to the series' next time and gets a new delivery, in
        the caller's transaction (the finished delivery is already out of
        the one-active-delivery index). False for a one-off, or a series
        cancelled meanwhile: the caller then finishes it as before."""

        if table != "reminder_deliveries":
            return False
        cursor.execute(
            """
            SELECT legacy_id, due_at, status, resolution FROM reminders
            WHERE id = %s FOR UPDATE
            """,
            (delivery["reminder_id"],),
        )
        reminder = _row(cursor.fetchone())
        if reminder is None or reminder["status"] == "cancelled":
            return False
        resolution = _json(reminder.get("resolution"), {})
        rule = repeat_of(resolution)
        if rule is None:
            return False
        next_due = rule.next_after(max(_utc_now(), reminder["due_at"])).astimezone(UTC)
        retry_key = uuid4()
        resolution["retry_key"] = str(retry_key)
        cursor.execute(
            "SELECT line_target_id, payload FROM reminder_deliveries WHERE id = %s",
            (delivery["id"],),
        )
        finished = _row(cursor.fetchone()) or {}
        cursor.execute(
            """
            UPDATE reminders
            SET due_at = %s, status = 'scheduled', last_error = %s, resolution = %s::jsonb,
                sent_at = CASE WHEN %s THEN now() ELSE sent_at END, updated_at = now()
            WHERE id = %s
            """,
            (
                next_due,
                error,
                json.dumps(resolution, ensure_ascii=False),
                error is None,
                delivery["reminder_id"],
            ),
        )
        payload = with_series(_json(finished.get("payload"), {}), resolution, reminder["legacy_id"])
        cursor.execute(
            """
            INSERT INTO reminder_deliveries(
                tenant_id, reminder_id, line_target_id, payload, retry_key, available_at
            ) VALUES (%s, %s, %s, %s::jsonb, %s, %s)
            """,
            (
                context.tenant_id,
                delivery["reminder_id"],
                finished.get("line_target_id"),
                json.dumps(payload, ensure_ascii=False),
                retry_key,
                next_due,
            ),
        )
        return True

    def fail_delivery(self, delivery_id: int, error: str, max_attempts: int) -> None:
        context = self._require_active_context()
        table, attempts_table, attempts_column, _ = self._delivery_tables()
        with self._transaction(context, bootstrap=False) as cursor:
            # Same fencing guard as complete_delivery: a lease that already
            # expired may already have been reaped/reclaimed by another
            # worker, so this worker's failure report is no longer authoritative.
            cursor.execute(
                f"""
                SELECT id, reminder_id, attempt_count FROM {table}
                WHERE legacy_id = %s AND status IN ('leased', 'sending')
                  AND lease_until >= now()
                FOR UPDATE
                """,
                (delivery_id,),
            )
            delivery = _row(cursor.fetchone())
            if delivery is None:
                return
            attempts = int(delivery["attempt_count"])
            terminal = attempts >= max_attempts
            available_at = _utc_now() + timedelta(seconds=min(300, 2**min(attempts, 8)))
            status = "failed" if terminal else "queued"
            outcome = "permanent_failure" if terminal else "retryable_failure"
            cursor.execute(
                f"""
                UPDATE {table}
                SET status = %s, available_at = %s, lease_until = NULL,
                    last_error = %s, updated_at = now()
                WHERE id = %s
                """,
                (status, available_at, error[:2000], delivery["id"]),
            )
            cursor.execute(
                f"""
                INSERT INTO {attempts_table}(
                    tenant_id, {attempts_column}, attempt_number, outcome, error_message
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, {attempts_column}, attempt_number) DO NOTHING
                """,
                (context.tenant_id, delivery["id"], attempts, outcome, error[:2000]),
            )
            if delivery.get("reminder_id") is not None:
                cursor.execute(
                    """
                    UPDATE reminders
                    SET status = %s, last_error = %s, updated_at = now()
                    WHERE id = %s AND status IN ('leased', 'sending', 'queued')
                    """,
                    (status, error[:2000], delivery["reminder_id"]),
                )
                if terminal:
                    # r115: one lost day does not end a series.
                    self._continue_series(cursor, context, table, delivery, error=error[:2000])

    def schedule_delivery(
        self,
        *,
        user_id: str,
        kind: str,
        payload: dict[str, Any],
        available_at: datetime,
        idempotency_key: str,
    ) -> dict[str, Any]:
        context = self._context_for_scope(user_id)
        due = available_at if available_at.tzinfo is not None else available_at.replace(tzinfo=UTC)
        key = uuid5(self.namespace, f"delivery:{idempotency_key}")
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO delivery_outbox(
                    tenant_id, kind, payload, idempotency_key, available_at
                ) VALUES (%s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (idempotency_key) DO UPDATE
                SET updated_at = now()
                RETURNING legacy_id, kind, payload, idempotency_key, available_at, status
                """,
                (
                    context.tenant_id,
                    kind,
                    json.dumps(payload, ensure_ascii=False),
                    key,
                    due.astimezone(UTC),
                ),
            )
            delivery = _row(cursor.fetchone())
            cursor.execute(
                "SELECT pg_notify(%s, '')", (self.settings.reminder_notify_channel,)
            )
        if delivery is None:
            raise RuntimeError("Scheduled delivery was not created")
        return {
            "id": int(delivery["legacy_id"]),
            "user_id": user_id,
            "kind": delivery["kind"],
            "payload": _json(delivery["payload"], {}),
            "idempotency_key": str(delivery["idempotency_key"]),
            "available_at": delivery["available_at"],
            "status": delivery["status"],
        }

    def reminders_between(
        self,
        user_id: str,
        start_at: datetime,
        end_at: datetime,
    ) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)
        start = start_at if start_at.tzinfo is not None else start_at.replace(tzinfo=UTC)
        end = end_at if end_at.tzinfo is not None else end_at.replace(tzinfo=UTC)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT * FROM reminders
                WHERE status IN ('scheduled', 'queued') AND due_at >= %s AND due_at < %s
                ORDER BY due_at, legacy_id
                """,
                (start.astimezone(UTC), end.astimezone(UTC)),
            )
            reminders = [_row(row) for row in cursor.fetchall()]
        return [self._reminder_result(row, user_id) for row in reminders if row is not None]

    def calendar_reminders(
        self, user_id: str, since: datetime, limit: int = 500
    ) -> list[dict[str, Any]]:
        """r128: a chat's reminders for its calendar feed. r131: only those
        still to come (not sent, not cancelled), due since `since`."""

        context = self._context_for_scope(user_id)
        start = since if since.tzinfo is not None else since.replace(tzinfo=UTC)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT * FROM reminders
                WHERE status IN ('scheduled', 'queued', 'sending') AND due_at >= %s
                ORDER BY due_at, legacy_id LIMIT %s
                """,
                (start.astimezone(UTC), int(limit)),
            )
            reminders = [_row(row) for row in cursor.fetchall()]
        return [self._reminder_result(row, user_id) for row in reminders if row is not None]

    def set_reminder_calendar(
        self, reminder_id: int, user_id: str, added: bool
    ) -> dict[str, Any] | None:
        """r139: 加入行事曆 / 從行事曆移除 -- the reminder's own mark (a series'
        for every week). One statement, so a series moving to its next time
        (which locks the row) cannot lose it. None when it is not still to
        come."""

        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE reminders
                SET resolution = CASE WHEN %s
                        THEN COALESCE(resolution, '{}'::jsonb) || '{"calendar": true}'::jsonb
                        ELSE COALESCE(resolution, '{}'::jsonb) - 'calendar' END,
                    updated_at = now()
                WHERE legacy_id = %s AND status IN ('scheduled', 'queued', 'sending')
                RETURNING *
                """,
                (bool(added), reminder_id),
            )
            reminder = _row(cursor.fetchone())
        return self._reminder_result(reminder, user_id) if reminder else None

    @staticmethod
    def _chat_message_result(row: dict[str, Any], scope_id: str) -> dict[str, Any]:
        result = dict(row)
        result["id"] = int(result["legacy_id"])
        result["scope_id"] = scope_id
        result["sender_user_id"] = result.get("sender_line_user_id")
        result["payload_json"] = json.dumps(_json(result.get("payload"), {}), ensure_ascii=False)
        reference = _json(result.get("storage_reference"), {})
        result["cached_path"] = reference.get("cached_path")
        result["mime_type"] = reference.get("mime_type")
        result["error_message"] = reference.get("error_message")
        result["received_at"] = result.get("created_at")
        return result

    @staticmethod
    def _cached_payload_mentions_bot(payload: Any) -> bool:
        payload_value = _json(payload, {})
        if not isinstance(payload_value, dict):
            return False
        message = (payload_value.get("event") or {}).get("message") or {}
        mentionees = (message.get("mention") or {}).get("mentionees") or []
        return any(
            isinstance(mentionee, dict) and mentionee.get("isSelf") is True
            for mentionee in mentionees
        )

    def upsert_chat_member(
        self,
        scope_id: str,
        member_user_id: str,
        display_name: str,
    ) -> None:
        normalized_name = normalize_member_name(display_name.strip())
        if not scope_id or not member_user_id or not normalized_name:
            return
        context = self._context_for_scope(scope_id)
        # Group/room member profiles arrive from a signed LINE event or the
        # official group-members API.  They need a formal user record before
        # the scoped membership can be stored.  The RLS policy permits this
        # narrow provisioning path only while the current tenant is a group or
        # room; it never broadens user reads beyond the active LINE actor.
        member_database_id = uuid5(self.namespace, f"line-user:{member_user_id}")
        with self._transaction(context) as cursor:
            # Group/room users are intentionally not readable through the
            # actor-only users RLS policy. An existing global identity can
            # therefore make ON CONFLICT raise before chat_members is updated.
            # Isolate only that expected conflict; the scoped membership write
            # still runs under the normal tenant transaction and RLS boundary.
            cursor.execute("SAVEPOINT chat_member_user")
            try:
                cursor.execute(
                    """
                    INSERT INTO users(id, line_user_id, display_name)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    (member_database_id, member_user_id, display_name.strip()),
                )
            except Exception as error:
                cursor.execute("ROLLBACK TO SAVEPOINT chat_member_user")
                if 'row-level security policy for table "users"' not in str(error).lower():
                    raise
            finally:
                cursor.execute("RELEASE SAVEPOINT chat_member_user")
            cursor.execute(
                """
                INSERT INTO chat_members(
                    tenant_id, member_user_id, member_line_user_id,
                    display_name, normalized_name
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, member_line_user_id) DO UPDATE
                SET display_name = EXCLUDED.display_name,
                    normalized_name = EXCLUDED.normalized_name,
                    last_seen_at = now()
                """,
                (
                    context.tenant_id,
                    member_database_id,
                    member_user_id,
                    display_name.strip(),
                    normalized_name,
                ),
            )

    def list_chat_members(self, scope_id: str) -> list[dict[str, Any]]:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT member_line_user_id AS member_user_id, display_name,
                       normalized_name, first_seen_at, last_seen_at
                FROM chat_members
                ORDER BY length(display_name) DESC, display_name
                """
            )
            return [_row(row) for row in cursor.fetchall() if row is not None]

    def find_chat_members(self, scope_id: str, name: str) -> list[dict[str, Any]]:
        normalized_name = normalize_member_name(name)
        if not normalized_name:
            return []
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT member_line_user_id AS member_user_id, display_name,
                       normalized_name, first_seen_at, last_seen_at
                FROM chat_members WHERE normalized_name = %s
                ORDER BY last_seen_at DESC
                """,
                (normalized_name,),
            )
            return [_row(row) for row in cursor.fetchall() if row is not None]

    def members_named_in_text(self, scope_id: str, text: str) -> list[dict[str, Any]]:
        normalized_text = normalize_member_name(text)
        if not normalized_text:
            return []
        return [
            member
            for member in self.list_chat_members(scope_id)
            if str(member.get("normalized_name") or "") in normalized_text
        ]

    def cache_chat_message(
        self,
        *,
        scope_id: str,
        sender_user_id: str,
        line_message_id: str,
        webhook_event_id: str | None,
        message_type: str,
        text_content: str = "",
        file_name: str | None = None,
        file_size: int | None = None,
        payload: dict[str, Any] | None = None,
        ttl_seconds: int,
    ) -> dict[str, Any]:
        context = self._context_for_scope(scope_id)
        expires_at = _utc_now() + timedelta(seconds=ttl_seconds)
        sender_database_id = (
            context.actor_user_id if context.actor_line_user_id == sender_user_id else None
        )
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO pending_chat_messages(
                    tenant_id, sender_user_id, sender_line_user_id, line_message_id,
                    webhook_event_id, message_type, text_content, file_name, file_size,
                    payload, expires_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (tenant_id, line_message_id) DO UPDATE
                SET sender_user_id = EXCLUDED.sender_user_id,
                    sender_line_user_id = EXCLUDED.sender_line_user_id,
                    webhook_event_id = EXCLUDED.webhook_event_id,
                    message_type = EXCLUDED.message_type,
                    text_content = EXCLUDED.text_content,
                    file_name = EXCLUDED.file_name,
                    file_size = EXCLUDED.file_size,
                    payload = EXCLUDED.payload,
                    expires_at = EXCLUDED.expires_at,
                    updated_at = now()
                RETURNING *
                """,
                (
                    context.tenant_id,
                    sender_database_id,
                    sender_user_id,
                    line_message_id,
                    webhook_event_id,
                    message_type,
                    text_content,
                    file_name,
                    file_size,
                    json.dumps(payload or {}, ensure_ascii=False),
                    expires_at,
                ),
            )
            cached = _row(cursor.fetchone())
        if cached is None:
            raise RuntimeError("Cached LINE message was not created")
        return self._chat_message_result(cached, scope_id)

    def update_cached_chat_file(
        self,
        scope_id: str,
        line_message_id: str,
        *,
        cached_path: str | None = None,
        mime_type: str | None = None,
        file_size: int | None = None,
        error_message: str | None = None,
    ) -> None:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            # error_message is intentionally excluded from the
            # jsonb_strip_nulls merge below: cached_path/mime_type should be
            # preserved on a partial update (a None here means "unchanged"),
            # but error_message must always be overwritten — including
            # cleared to NULL on a successful retry after a prior failure —
            # matching SQLite's unconditional `error_message = ?`. Folding
            # it into jsonb_strip_nulls silently dropped a None instead of
            # clearing it, since jsonb_strip_nulls removes null-valued keys
            # from the object being merged in, so `||` never touched the
            # existing value (r30; same jsonb_build_object + intentionally-
            # None call shape as the r5/r9/r10 bugs).
            cursor.execute(
                """
                UPDATE pending_chat_messages
                SET storage_reference = COALESCE(storage_reference, '{}'::jsonb)
                    || jsonb_strip_nulls(jsonb_build_object(
                        'cached_path', %s::text,
                        'mime_type', %s::text
                    ))
                    || jsonb_build_object('error_message', %s::text),
                    file_size = COALESCE(%s::bigint, file_size), updated_at = now()
                WHERE line_message_id = %s::text
                """,
                (cached_path, mime_type, error_message, file_size, line_message_id),
            )

    def get_cached_chat_message(
        self, scope_id: str, line_message_id: str
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT * FROM pending_chat_messages
                WHERE line_message_id = %s AND expires_at > now()
                """,
                (line_message_id,),
            )
            cached = _row(cursor.fetchone())
        return self._chat_message_result(cached, scope_id) if cached else None

    def latest_cached_chat_message(
        self,
        scope_id: str,
        sender_user_id: str,
        *,
        exclude_message_id: str | None = None,
        within_seconds: int = 600,
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(scope_id)
        cutoff = _utc_now() - timedelta(seconds=within_seconds)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT * FROM pending_chat_messages
                WHERE sender_line_user_id = %s
                  AND line_message_id <> COALESCE(%s, '')
                  AND created_at >= %s AND expires_at > now() AND consumed_at IS NULL
                ORDER BY created_at DESC LIMIT 20
                """,
                (sender_user_id, exclude_message_id, cutoff),
            )
            rows = [_row(row) for row in cursor.fetchall()]
        for row in rows:
            if row is not None and not self._cached_payload_mentions_bot(row.get("payload")):
                return self._chat_message_result(row, scope_id)
        return None

    def mark_cached_chat_message_consumed(self, scope_id: str, line_message_id: str) -> None:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE pending_chat_messages
                SET consumed_at = COALESCE(consumed_at, now()), updated_at = now()
                WHERE line_message_id = %s
                """,
                (line_message_id,),
            )

    def delete_cached_chat_message(self, scope_id: str, line_message_id: str) -> str | None:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                "DELETE FROM pending_chat_messages WHERE line_message_id = %s RETURNING *",
                (line_message_id,),
            )
            row = _row(cursor.fetchone())
        if row is None:
            return None
        return str(_json(row.get("storage_reference"), {}).get("cached_path") or "") or None

    def set_pending_chat_action(
        self, scope_id: str, sender_user_id: str, action: str, ttl_seconds: int
    ) -> None:
        context = self._context_for_scope(scope_id)
        expires_at = _utc_now() + timedelta(seconds=ttl_seconds)
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO pending_chat_actions(
                    tenant_id, actor_user_id, action_key, payload, expires_at
                ) VALUES (%s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (tenant_id, action_key) DO UPDATE
                SET actor_user_id = EXCLUDED.actor_user_id, payload = EXCLUDED.payload,
                    expires_at = EXCLUDED.expires_at, updated_at = now()
                """,
                (
                    context.tenant_id,
                    context.actor_user_id if context.actor_line_user_id == sender_user_id else None,
                    sender_user_id,
                    json.dumps({"action": action}, ensure_ascii=False),
                    expires_at,
                ),
            )

    def pop_pending_chat_action(
        self, scope_id: str, sender_user_id: str
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                DELETE FROM pending_chat_actions
                WHERE action_key = %s AND expires_at > now()
                RETURNING payload, created_at, expires_at
                """,
                (sender_user_id,),
            )
            row = _row(cursor.fetchone())
        if row is None:
            return None
        result = _json(row.get("payload"), {})
        result["scope_id"] = scope_id
        result["sender_user_id"] = sender_user_id
        result["created_at"] = row.get("created_at")
        result["expires_at"] = row.get("expires_at")
        return result

    def get_response_receipt(
        self, user_id: str, source_message_id: str
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                "SELECT * FROM response_receipts WHERE source_message_id = %s",
                (source_message_id,),
            )
            return _row(cursor.fetchone())

    def save_response_receipt(
        self,
        *,
        user_id: str,
        source_message_id: str,
        response_text: str,
        intent: str | None = None,
        action_status: str | None = None,
    ) -> dict[str, Any]:
        context = self._context_for_scope(user_id)
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO response_receipts(
                    tenant_id, source_message_id, response_text, intent, action_status
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, source_message_id) DO UPDATE
                SET updated_at = now()
                RETURNING *
                """,
                (context.tenant_id, source_message_id, response_text, intent, action_status),
            )
            receipt = _row(cursor.fetchone())
        if receipt is None:
            raise RuntimeError("Response receipt was not saved")
        return receipt

    def add_conversation_turn(
        self,
        user_id: str,
        role: str,
        content: str,
        keep: int = 100,
        source_message_id: str | None = None,
    ) -> None:
        normalized = content.strip()[:4000]
        if not normalized:
            return
        context = self._context_for_scope(user_id)
        persisted_role = "system" if role == "memory" else role
        if persisted_role not in {"user", "assistant", "system", "tool"}:
            raise ValueError("Unsupported conversation turn role")
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO conversation_sessions(tenant_id, last_activity_at)
                VALUES (%s, now())
                ON CONFLICT (tenant_id) DO UPDATE SET last_activity_at = now()
                RETURNING id
                """,
                (context.tenant_id,),
            )
            session = _row(cursor.fetchone())
            if session is None:
                cursor.execute(
                    "SELECT id FROM conversation_sessions ORDER BY created_at DESC LIMIT 1"
                )
                session = _row(cursor.fetchone())
            if session is None:
                raise RuntimeError("Conversation session was not created")
            cursor.execute(
                """
                INSERT INTO conversation_turns(
                    tenant_id, session_id, actor_user_id, role, content, source_message_id
                ) VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, role, source_message_id) DO NOTHING
                """,
                (
                    context.tenant_id,
                    session["id"],
                    context.actor_user_id,
                    persisted_role,
                    normalized,
                    source_message_id,
                ),
            )
            cursor.execute(
                """
                DELETE FROM conversation_turns
                WHERE id IN (
                    SELECT id FROM conversation_turns
                    ORDER BY created_at DESC, id DESC OFFSET %s
                )
                """,
                (max(1, int(keep)),),
            )

    def add_conversation_event(
        self,
        user_id: str,
        role: str,
        content: str,
        *,
        event_type: str = "message",
        intent: str | None = None,
        entities: dict[str, Any] | None = None,
        action_status: str | None = None,
        source_message_id: str | None = None,
    ) -> None:
        context = self._context_for_scope(user_id)
        persisted_role = "tool" if role not in {"user", "assistant", "tool"} else role
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO conversation_sessions(tenant_id, last_intent, last_activity_at)
                VALUES (%s, %s, now())
                ON CONFLICT (tenant_id) DO UPDATE
                SET last_intent = COALESCE(EXCLUDED.last_intent, conversation_sessions.last_intent),
                    last_activity_at = now(), updated_at = now()
                """,
                (context.tenant_id, intent),
            )
            cursor.execute(
                """
                UPDATE conversation_sessions
                SET last_intent = COALESCE(%s, last_intent), last_activity_at = now(),
                    updated_at = now()
                """,
                (intent,),
            )
            cursor.execute(
                """
                INSERT INTO conversation_events(
                    tenant_id, actor_user_id, role, event_type, content, intent,
                    entities, action_status, source_message_id
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (tenant_id, role, source_message_id) DO NOTHING
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    persisted_role,
                    event_type,
                    content.strip()[:8000],
                    intent,
                    json.dumps(entities or {}, ensure_ascii=False),
                    action_status,
                    source_message_id,
                ),
            )

    def conversation_events_of(
        self, user_id: str, event_types: tuple[str, ...], *, limit: int = 500
    ) -> list[dict[str, Any]]:
        """r143: the events of these types (「…」…), oldest first."""

        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT role, event_type, content, intent, entities, action_status,
                       source_message_id, created_at
                FROM conversation_events
                WHERE event_type = ANY(%s)
                ORDER BY created_at DESC, id DESC LIMIT %s
                """,
                (list(event_types), max(1, int(limit))),
            )
            rows = [_row(row) for row in cursor.fetchall()]
        events = []
        for row in reversed(rows):
            if row is None:
                continue
            row["entities"] = _json(row.get("entities"), {})
            events.append(row)
        return events

    def recent_conversation(
        self,
        user_id: str,
        limit: int = 12,
        *,
        max_age_seconds: int | None = None,
    ) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)
        query = "SELECT role, content, created_at FROM conversation_turns"
        params: list[Any] = []
        if max_age_seconds is not None:
            cutoff = _utc_now() - timedelta(seconds=max_age_seconds)
            query += " WHERE created_at >= %s"
            params.append(cutoff)
        query += " ORDER BY created_at DESC, id DESC LIMIT %s"
        params.append(limit)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(query, tuple(params))
            rows = [_row(row) for row in cursor.fetchall()]
        return [row for row in reversed(rows) if row is not None]

    @staticmethod
    def _task_result(task: dict[str, Any]) -> dict[str, Any]:
        result = dict(task)
        result["id"] = int(result["legacy_id"])
        result["slots"] = _json(result.get("slots"), {})
        result["missing_slots"] = _json(result.get("missing_slots"), [])
        return result

    def start_assistant_task(
        self,
        user_id: str,
        task_type: str,
        slots: dict[str, Any],
        missing_slots: list[str],
        source_line_message_id: str | None,
        ttl_minutes: int = 120,
    ) -> dict[str, Any]:
        context = self._context_for_scope(user_id)
        expires_at = _utc_now() + timedelta(minutes=ttl_minutes)
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                UPDATE assistant_tasks
                SET status = 'superseded', completed_at = now(), updated_at = now()
                WHERE status = 'active'
                """
            )
            cursor.execute(
                """
                INSERT INTO assistant_tasks(
                    tenant_id, actor_user_id, task_type, slots, missing_slots,
                    source_line_message_id, expires_at
                ) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, %s)
                RETURNING *
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    task_type,
                    json.dumps(slots, ensure_ascii=False),
                    json.dumps(missing_slots, ensure_ascii=False),
                    source_line_message_id,
                    expires_at,
                ),
            )
            task = _row(cursor.fetchone())
        if task is None:
            raise RuntimeError("Assistant task was not created")
        return self._task_result(task)

    def get_active_assistant_task(self, user_id: str) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE assistant_tasks
                SET status = 'expired', completed_at = now(), updated_at = now()
                WHERE status = 'active' AND expires_at < now()
                """
            )
            cursor.execute(
                """
                SELECT * FROM assistant_tasks
                WHERE status = 'active' ORDER BY created_at DESC LIMIT 1
                """
            )
            task = _row(cursor.fetchone())
        return self._task_result(task) if task else None

    def update_assistant_task(
        self, task_id: int, user_id: str, slots: dict[str, Any], missing_slots: list[str]
    ) -> None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE assistant_tasks
                SET slots = %s::jsonb, missing_slots = %s::jsonb, updated_at = now()
                WHERE legacy_id = %s AND status = 'active'
                """,
                (json.dumps(slots, ensure_ascii=False), json.dumps(missing_slots), task_id),
            )

    def finish_assistant_task(
        self, task_id: int, user_id: str, status: str = "completed"
    ) -> None:
        if status not in FINAL_TASK_STATUSES:
            raise ValueError("Unsupported final assistant task status")
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE assistant_tasks
                SET status = %s, completed_at = now(), updated_at = now()
                WHERE legacy_id = %s AND status = 'active'
                """,
                (status, task_id),
            )

    def set_conversation_context(
        self, user_id: str, context_key: str, payload: dict[str, Any]
    ) -> None:
        context = self._context_for_scope(user_id)
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO conversation_contexts(tenant_id, context_key, payload, updated_at)
                VALUES (%s, %s, %s::jsonb, now())
                ON CONFLICT (tenant_id, context_key) DO UPDATE
                SET payload = EXCLUDED.payload, updated_at = now()
                """,
                (context.tenant_id, context_key, json.dumps(payload, ensure_ascii=False)),
            )

    def get_conversation_context(
        self, user_id: str, context_key: str, max_age_minutes: int = 120
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        cutoff = _utc_now() - timedelta(minutes=max_age_minutes)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                "DELETE FROM conversation_contexts WHERE context_key = %s AND updated_at < %s",
                (context_key, cutoff),
            )
            cursor.execute(
                """
                SELECT payload, updated_at FROM conversation_contexts
                WHERE context_key = %s
                """,
                (context_key,),
            )
            row = _row(cursor.fetchone())
        if row is None:
            return None
        payload = _json(row.get("payload"), {})
        if not isinstance(payload, dict):
            return None
        payload["_updated_at"] = row.get("updated_at")
        return payload

    def clear_conversation_context(self, user_id: str, context_key: str) -> None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                "DELETE FROM conversation_contexts WHERE context_key = %s",
                (context_key,),
            )

    def set_dialogue_reference(
        self,
        user_id: str,
        reference_key: str,
        *,
        note_id: int | None = None,
        reminder_id: int | None = None,
        temporal_item_id: int | None = None,
        payload: dict[str, Any] | None = None,
        ttl_minutes: int = 120,
    ) -> None:
        targets = [note_id, reminder_id, temporal_item_id]
        if sum(value is not None for value in targets) != 1:
            raise ValueError("Dialogue reference must have exactly one target")
        context = self._context_for_scope(user_id)
        resolved_targets: dict[str, Any] = {
            "note_id": None,
            "reminder_id": None,
            "temporal_item_id": None,
        }
        table_by_column = {
            "note_id": ("notes", note_id),
            "reminder_id": ("reminders", reminder_id),
            "temporal_item_id": ("temporal_items", temporal_item_id),
        }
        with self._transaction(context, bootstrap=False) as cursor:
            for column, (table, legacy_id) in table_by_column.items():
                if legacy_id is None:
                    continue
                cursor.execute(f"SELECT id FROM {table} WHERE legacy_id = %s", (legacy_id,))
                target = _row(cursor.fetchone())
                if target is None:
                    raise ValueError("Dialogue reference target does not belong to tenant scope")
                resolved_targets[column] = target["id"]
            cursor.execute(
                """
                INSERT INTO dialogue_references(
                    tenant_id, reference_key, note_id, reminder_id, temporal_item_id,
                    payload, expires_at
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (tenant_id, reference_key) DO UPDATE
                SET note_id = EXCLUDED.note_id, reminder_id = EXCLUDED.reminder_id,
                    temporal_item_id = EXCLUDED.temporal_item_id,
                    payload = EXCLUDED.payload, expires_at = EXCLUDED.expires_at,
                    updated_at = now()
                """,
                (
                    context.tenant_id,
                    reference_key,
                    resolved_targets["note_id"],
                    resolved_targets["reminder_id"],
                    resolved_targets["temporal_item_id"],
                    json.dumps(payload or {}, ensure_ascii=False),
                    _utc_now() + timedelta(minutes=ttl_minutes),
                ),
            )

    def get_dialogue_reference(
        self, user_id: str, reference_key: str
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                "DELETE FROM dialogue_references WHERE reference_key = %s AND expires_at < now()",
                (reference_key,),
            )
            cursor.execute(
                """
                SELECT r.*, n.legacy_id AS note_legacy_id,
                       rem.legacy_id AS reminder_legacy_id,
                       temporal.legacy_id AS temporal_legacy_id
                FROM dialogue_references AS r
                LEFT JOIN notes AS n ON n.id = r.note_id
                LEFT JOIN reminders AS rem ON rem.id = r.reminder_id
                LEFT JOIN temporal_items AS temporal ON temporal.id = r.temporal_item_id
                WHERE r.reference_key = %s
                """,
                (reference_key,),
            )
            reference = _row(cursor.fetchone())
        if reference is None:
            return None
        reference["note_id"] = reference.pop("note_legacy_id", None)
        reference["reminder_id"] = reference.pop("reminder_legacy_id", None)
        reference["temporal_item_id"] = reference.pop("temporal_legacy_id", None)
        reference["payload"] = _json(reference.get("payload"), {})
        return reference

    def clear_dialogue_reference(self, user_id: str, reference_key: str) -> None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                "DELETE FROM dialogue_references WHERE reference_key = %s",
                (reference_key,),
            )

    @staticmethod
    def _normalize_memory_key(value: str) -> str:
        return "".join(character.lower() for character in value if character.isalnum())[:300]

    @staticmethod
    def _memory_result(memory: dict[str, Any]) -> dict[str, Any]:
        result = dict(memory)
        result["id"] = int(result["legacy_id"])
        # r144: as SQLite has them -- the value as memory_value (the model's
        # context read that name and so never saw a learned value), and the
        # note by its number (a UUID here broke int() in _learned_search_hits).
        result["memory_value"] = result.get("value", "")
        if "target_note_legacy_id" in result:
            legacy = result.pop("target_note_legacy_id")
            result["target_note_id"] = int(legacy) if legacy is not None else None
        evidence = _json(result.get("evidence"), {})
        result["evidence_text"] = evidence.get("evidence_text", "")
        result["source_message_id"] = result.get("source_message_id") or evidence.get(
            "source_message_id"
        )
        return result

    def upsert_learned_memory(
        self,
        user_id: str,
        *,
        kind: str,
        key: str,
        value: str,
        evidence_text: str,
        target_note_id: int | None = None,
        confidence: float = 0.8,
        source_message_id: str | None = None,
        rejected: bool = False,
    ) -> dict[str, Any]:
        normalized_key = self._normalize_memory_key(key)
        if not normalized_key or not evidence_text.strip():
            raise ValueError("Learned memory requires a grounded key and evidence")
        if kind not in {"preference", "alias", "fact", "artifact_feedback"}:
            raise ValueError("Unsupported learned memory kind")
        context = self._context_for_scope(user_id)
        confidence_value = max(0.0, min(float(confidence), 1.0))
        with self._transaction(context) as cursor:
            target_note_uuid = None
            if target_note_id is not None:
                cursor.execute("SELECT id FROM notes WHERE legacy_id = %s", (target_note_id,))
                note = _row(cursor.fetchone())
                if note is None:
                    raise ValueError("Learned memory target does not belong to tenant scope")
                target_note_uuid = note["id"]
            # target_note_id is part of this identity (matching migration
            # 013's expression index and SQLite's own COALESCE(-1) lookup):
            # otherwise the same (kind, normalized_key) pair — e.g. an
            # artifact_feedback memory keyed on a search query's own text —
            # would match across unrelated notes and silently blend their
            # reinforcement/rejection counts (r29).
            cursor.execute(
                """
                SELECT * FROM learned_memories
                WHERE kind = %s AND normalized_key = %s AND status = 'active'
                  AND COALESCE(target_note_id, %s::uuid) = COALESCE(%s::uuid, %s::uuid)
                FOR UPDATE
                """,
                (
                    kind,
                    normalized_key,
                    _NULL_TARGET_NOTE_SENTINEL,
                    target_note_uuid,
                    _NULL_TARGET_NOTE_SENTINEL,
                ),
            )
            memory = _row(cursor.fetchone())
            evidence = json.dumps(
                {
                    "evidence_text": evidence_text.strip()[:1000],
                    "source_message_id": source_message_id,
                },
                ensure_ascii=False,
            )
            if memory is None:
                cursor.execute(
                    """
                    INSERT INTO learned_memories(
                        tenant_id, created_by_user_id, kind, memory_key, normalized_key,
                        value, evidence, confidence, importance_score, target_note_id,
                        reinforcement_count, rejection_count, source_message_id
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s)
                    RETURNING *
                    """,
                    (
                        context.tenant_id,
                        context.actor_user_id,
                        kind,
                        key.strip()[:300],
                        normalized_key,
                        value.strip()[:1000],
                        evidence,
                        confidence_value,
                        confidence_value,
                        target_note_uuid,
                        0 if rejected else 1,
                        1 if rejected else 0,
                        source_message_id,
                    ),
                )
                memory = _row(cursor.fetchone())
            else:
                cursor.execute(
                    """
                    UPDATE learned_memories
                    SET memory_key = %s, value = %s, evidence = %s::jsonb,
                        confidence = GREATEST(confidence, %s),
                        importance_score = GREATEST(importance_score, %s),
                        target_note_id = COALESCE(%s, target_note_id),
                        reinforcement_count = reinforcement_count + %s,
                        rejection_count = rejection_count + %s,
                        source_message_id = COALESCE(%s, source_message_id),
                        updated_at = now()
                    WHERE id = %s RETURNING *
                    """,
                    (
                        key.strip()[:300],
                        value.strip()[:1000],
                        evidence,
                        confidence_value,
                        confidence_value,
                        target_note_uuid,
                        0 if rejected else 1,
                        1 if rejected else 0,
                        source_message_id,
                        memory["id"],
                    ),
                )
                memory = _row(cursor.fetchone())
            if memory is not None and memory.get("target_note_id") is not None:
                # r144: the note by its number, as the caller knows it.
                if target_note_id is not None:
                    memory["target_note_legacy_id"] = target_note_id
                else:  # kept from before (COALESCE above)
                    cursor.execute(
                        "SELECT legacy_id FROM notes WHERE id = %s", (memory["target_note_id"],)
                    )
                    note = _row(cursor.fetchone())
                    memory["target_note_legacy_id"] = note["legacy_id"] if note else None
        if memory is None:
            raise RuntimeError("Learned memory was not saved")
        return self._memory_result(memory)

    def list_learned_memories(self, user_id: str, *, limit: int = 30) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT memory.*, note.legacy_id AS target_note_legacy_id
                FROM learned_memories AS memory
                LEFT JOIN notes AS note ON note.id = memory.target_note_id
                WHERE memory.status = 'active'
                ORDER BY memory.confidence DESC,
                         (memory.reinforcement_count - memory.rejection_count) DESC,
                         memory.updated_at DESC, memory.legacy_id DESC LIMIT %s
                """,
                (max(1, min(int(limit), 100)),),
            )
            rows = [_row(row) for row in cursor.fetchall()]
        return [self._memory_result(row) for row in rows if row is not None]

    def find_learned_memories(
        self, user_id: str, query: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        normalized_query = self._normalize_memory_key(query)
        if not normalized_query:
            return []
        matches: list[tuple[int, dict[str, Any]]] = []
        for memory in self.list_learned_memories(user_id, limit=100):
            key = str(memory.get("normalized_key") or "")
            if key in normalized_query:
                score = 3
            elif normalized_query in key:
                score = 2
            else:
                continue
            if (
                str(memory.get("kind") or "") == "artifact_feedback"
                and int(memory.get("rejection_count") or 0)
                >= int(memory.get("reinforcement_count") or 0)
            ):
                score = -1
            matches.append((score, memory))
        matches.sort(
            key=lambda item: (
                item[0],
                float(item[1].get("confidence") or 0.0),
                str(item[1].get("updated_at") or ""),
            ),
            reverse=True,
        )
        return [memory for _, memory in matches[: max(1, min(int(limit), 30))]]

    def retract_learned_memories(
        self, user_id: str, query: str, *, target_note_id: int | None = None
    ) -> int:
        context = self._context_for_scope(user_id)
        normalized_query = self._normalize_memory_key(query)
        with self._transaction(context, bootstrap=False) as cursor:
            target_note_uuid = None
            if target_note_id is not None:
                cursor.execute("SELECT id FROM notes WHERE legacy_id = %s", (target_note_id,))
                note = _row(cursor.fetchone())
                if note is None:
                    return 0
                target_note_uuid = note["id"]
            cursor.execute(
                """
                SELECT id, normalized_key FROM learned_memories
                WHERE status = 'active' AND (%s IS NULL OR target_note_id = %s)
                """,
                (target_note_uuid, target_note_uuid),
            )
            matches = [
                row["id"]
                for row in (_row(item) for item in cursor.fetchall())
                if row is not None
                and (
                    not normalized_query
                    or normalized_query in str(row["normalized_key"])
                    or str(row["normalized_key"]) in normalized_query
                )
            ]
            if not matches:
                return 0
            cursor.execute(
                "UPDATE learned_memories SET status = 'retracted', updated_at = now() "
                "WHERE id = ANY(%s)",
                (matches,),
            )
        return len(matches)

    def mark_learned_memory_used(self, user_id: str, memory_id: int) -> None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE learned_memories SET last_used_at = now(), updated_at = now()
                WHERE legacy_id = %s AND status = 'active'
                """,
                (memory_id,),
            )

    @staticmethod
    def _datetime_value(value: datetime | str | None) -> datetime | str | None:
        if value is None or isinstance(value, str):
            return value
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)

    @staticmethod
    def _temporal_result(item: dict[str, Any], user_id: str) -> dict[str, Any]:
        result = dict(item)
        result["id"] = int(result["legacy_id"])
        result["user_id"] = user_id
        if result.get("note_legacy_id") is not None:
            result["note_id"] = int(result.pop("note_legacy_id"))
        return result

    def create_temporal_item(
        self,
        *,
        user_id: str,
        item_type: str,
        title: str,
        note_id: int | None = None,
        start_at: datetime | str | None = None,
        end_at: datetime | str | None = None,
        due_at: datetime | str | None = None,
        all_day: bool = False,
        timezone: str = "Asia/Taipei",
        original_expression: str = "",
        status: str = "active",
        confidence: float | None = None,
    ) -> dict[str, Any]:
        if item_type not in {"task", "event"}:
            raise ValueError("item_type must be task or event")
        if status not in {"active", "completed", "cancelled", "deleted"}:
            raise ValueError("Unsupported temporal item status")
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            note_uuid = None
            if note_id is not None:
                cursor.execute("SELECT id FROM notes WHERE legacy_id = %s", (note_id,))
                note = _row(cursor.fetchone())
                if note is None:
                    raise ValueError("Temporal item note does not belong to tenant scope")
                note_uuid = note["id"]
                cursor.execute(
                    """
                    SELECT t.*, n.legacy_id AS note_legacy_id FROM temporal_items AS t
                    LEFT JOIN notes AS n ON n.id = t.note_id
                    WHERE t.note_id = %s AND t.item_type = %s AND t.deleted_at IS NULL
                    ORDER BY t.created_at DESC LIMIT 1
                    """,
                    (note_uuid, item_type),
                )
                existing = _row(cursor.fetchone())
                if existing is not None:
                    return self._temporal_result(existing, user_id)
            cursor.execute(
                """
                INSERT INTO temporal_items(
                    tenant_id, note_id, item_type, title, start_at, end_at, due_at,
                    all_day, timezone, original_expression, status, confidence
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *, NULL::bigint AS note_legacy_id
                """,
                (
                    context.tenant_id,
                    note_uuid,
                    item_type,
                    title.strip(),
                    self._datetime_value(start_at),
                    self._datetime_value(end_at),
                    self._datetime_value(due_at),
                    all_day,
                    timezone,
                    original_expression,
                    status,
                    confidence,
                ),
            )
            item = _row(cursor.fetchone())
        if item is None:
            raise RuntimeError("Temporal item was not created")
        if note_id is not None:
            item["note_legacy_id"] = note_id
        return self._temporal_result(item, user_id)

    def temporal_items_between(
        self, user_id: str, start_at: datetime, end_at: datetime
    ) -> list[dict[str, Any]]:
        context = self._context_for_scope(user_id)
        start = self._datetime_value(start_at)
        end = self._datetime_value(end_at)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT t.*, n.legacy_id AS note_legacy_id FROM temporal_items AS t
                LEFT JOIN notes AS n ON n.id = t.note_id
                WHERE t.status = 'active' AND t.deleted_at IS NULL
                  AND (
                    (t.due_at IS NOT NULL AND t.due_at >= %s AND t.due_at < %s)
                    OR (t.start_at IS NOT NULL AND t.start_at < %s
                        AND COALESCE(t.end_at, t.start_at) >= %s)
                  )
                ORDER BY COALESCE(t.start_at, t.due_at), t.legacy_id
                """,
                (start, end, end, start),
            )
            rows = [_row(row) for row in cursor.fetchall()]
        return [self._temporal_result(row, user_id) for row in rows if row is not None]

    def set_pending_cancel(self, user_id: str, note_id: int) -> None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute("SELECT id FROM notes WHERE legacy_id = %s", (note_id,))
            note = _row(cursor.fetchone())
            if note is None:
                raise ValueError("Pending cancellation target does not belong to tenant scope")
            cursor.execute(
                """
                INSERT INTO pending_actions(tenant_id, actor_user_id, action, note_id)
                VALUES (%s, %s, 'cancel', %s)
                ON CONFLICT (tenant_id) DO UPDATE
                SET actor_user_id = EXCLUDED.actor_user_id, action = EXCLUDED.action,
                    note_id = EXCLUDED.note_id, created_at = now()
                """,
                (context.tenant_id, context.actor_user_id, note["id"]),
            )

    def get_pending_cancel(
        self, user_id: str, max_age_minutes: int = 60
    ) -> dict[str, Any] | None:
        context = self._context_for_scope(user_id)
        cutoff = _utc_now() - timedelta(minutes=max_age_minutes)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute("DELETE FROM pending_actions WHERE created_at < %s", (cutoff,))
            cursor.execute(
                """
                SELECT action, n.legacy_id AS note_id, p.created_at
                FROM pending_actions AS p JOIN notes AS n ON n.id = p.note_id
                WHERE p.action = 'cancel'
                """
            )
            pending = _row(cursor.fetchone())
        if pending is not None:
            pending["user_id"] = user_id
        return pending

    def clear_pending_cancel(self, user_id: str) -> None:
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute("DELETE FROM pending_actions WHERE action = 'cancel'")

    def soft_delete(self, note_id: int, user_id: str | None = None) -> bool:
        if not user_id:
            raise ValueError("PostgreSQL deletion requires an explicit tenant scope")
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT id, status, storage_reference FROM notes
                WHERE legacy_id = %s AND deleted_at IS NULL FOR UPDATE
                """,
                (note_id,),
            )
            note = _row(cursor.fetchone())
            if note is None:
                return False
            cursor.execute(
                """
                UPDATE notes
                SET deleted_at = now(), updated_at = now(), status = 'deleted'
                WHERE id = %s
                """,
                (note["id"],),
            )
            storage_reference = _json(note.get("storage_reference"), {})
            if storage_reference.get("telegram_message_id"):
                cursor.execute(
                    """
                    INSERT INTO storage_deletions(tenant_id, note_id, storage_reference)
                    VALUES (%s, %s, %s::jsonb)
                    ON CONFLICT (tenant_id, note_id) DO NOTHING
                    RETURNING id
                    """,
                    (
                        context.tenant_id,
                        note["id"],
                        json.dumps(storage_reference, ensure_ascii=False),
                    ),
                )
                if cursor.fetchone() is not None:
                    # Same commit-gated NOTIFY pattern as enqueue_event(): only
                    # wakes the storage-cleanup loop once this transaction
                    # actually commits, and only when a deletion was truly
                    # queued (not on the ON CONFLICT DO NOTHING no-op path).
                    cursor.execute(
                        "SELECT pg_notify(%s, '')",
                        (self.settings.storage_cleanup_notify_channel,),
                    )
            cursor.execute("DELETE FROM content_chunks WHERE note_id = %s", (note["id"],))
            cursor.execute("DELETE FROM pending_actions WHERE note_id = %s", (note["id"],))
            cursor.execute("DELETE FROM dialogue_references WHERE note_id = %s", (note["id"],))
            cursor.execute(
                """
                UPDATE learned_memories
                SET status = 'retracted', updated_at = now()
                WHERE target_note_id = %s AND status = 'active'
                """,
                (note["id"],),
            )
            cursor.execute(
                """
                UPDATE temporal_items SET status = 'deleted', deleted_at = now(), updated_at = now()
                WHERE note_id = %s AND deleted_at IS NULL
                """,
                (note["id"],),
            )
            self._remove_note_from_conversation_contexts(cursor, note_id)
            cursor.execute(
                """
                INSERT INTO operation_log(
                    tenant_id, actor_user_id, operation, target_kind, target_id, details
                ) VALUES (%s, %s, 'delete_note', 'note', %s, %s::jsonb)
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    note["id"],
                    json.dumps({"previous_status": note["status"]}),
                ),
            )
        return True

    @staticmethod
    def _remove_note_from_conversation_contexts(cursor: Any, note_id: int) -> None:
        """PostgreSQL counterpart of Database._remove_note_from_conversation_contexts
        (r29): soft_delete() previously never scrubbed conversation_contexts here,
        so a deleted note's id could survive in last_search/active_search-style
        state (note_id/note_ids/candidate_note_ids) and get resolved by a later
        "…" instead of forcing a fresh search the way SQLite already
        does. Relies on the surrounding transaction's RLS scope for tenant
        isolation, same as every other statement in soft_delete().
        """

        cursor.execute("SELECT context_key, payload FROM conversation_contexts")
        rows = [row for row in (_row(raw) for raw in cursor.fetchall()) if row is not None]
        for row in rows:
            payload = _json(row.get("payload"), {})
            if not isinstance(payload, dict):
                continue
            if payload.get("note_id") == note_id:
                cursor.execute(
                    "DELETE FROM conversation_contexts WHERE context_key = %s",
                    (row["context_key"],),
                )
                continue
            changed = False
            for key in ("note_ids", "candidate_note_ids"):
                values = payload.get(key)
                if not isinstance(values, list):
                    continue
                filtered = [value for value in values if value != note_id]
                if len(filtered) != len(values):
                    payload[key] = filtered
                    changed = True
            if changed:
                cursor.execute(
                    """
                    UPDATE conversation_contexts
                    SET payload = %s::jsonb, updated_at = now()
                    WHERE context_key = %s
                    """,
                    (json.dumps(payload, ensure_ascii=False), row["context_key"]),
                )

    def claim_next_storage_deletion(self, max_attempts: int) -> dict[str, Any] | None:
        with self._connection() as connection:
            try:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT * FROM app.claim_next_storage_deletion(%s)",
                        (max_attempts,),
                    )
                    claimed = _row(cursor.fetchone())
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        if claimed is None:
            return None
        context = self._context_from_claim(claimed)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT legacy_id FROM storage_deletions WHERE id = %s
                """,
                (claimed["id"],),
            )
            deletion = _row(cursor.fetchone())
        if deletion is None:
            raise RuntimeError("Claimed storage deletion could not be resolved in tenant scope")
        storage_reference = _json(claimed.get("storage_reference"), {})
        try:
            storage_message_id = int(storage_reference["telegram_message_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("Storage deletion is missing its Telegram message ID") from error
        return {
            "id": int(deletion["legacy_id"]),
            "storage_message_id": storage_message_id,
            "attempts": int(claimed["attempt_count"]),
            "available_at": claimed["available_at"],
            "tenant_context": context,
        }

    def complete_storage_deletion(self, deletion_id: int) -> None:
        context = self._require_active_context()
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE storage_deletions
                SET status = 'completed', lease_until = NULL, last_error = NULL,
                    completed_at = now(), updated_at = now()
                WHERE legacy_id = %s AND status IN ('queued', 'leased', 'sending')
                """,
                (deletion_id,),
            )

    def complete_storage_deletion_for_note(self, note_id: int) -> None:
        context = self._require_active_context()
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                UPDATE storage_deletions AS deletion
                SET status = 'completed', lease_until = NULL, last_error = NULL,
                    completed_at = now(), updated_at = now()
                FROM notes AS note
                WHERE deletion.note_id = note.id AND note.legacy_id = %s
                  AND deletion.status IN ('queued', 'leased', 'sending')
                """,
                (note_id,),
            )

    def fail_storage_deletion(
        self, deletion_id: int, error: str, max_attempts: int
    ) -> None:
        context = self._require_active_context()
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT id, attempt_count FROM storage_deletions
                WHERE legacy_id = %s AND status = 'sending' FOR UPDATE
                """,
                (deletion_id,),
            )
            deletion = _row(cursor.fetchone())
            if deletion is None:
                return
            attempts = int(deletion["attempt_count"])
            status = "failed" if attempts >= max_attempts else "queued"
            available_at = _utc_now() + timedelta(seconds=min(300, 2**min(attempts, 8)))
            cursor.execute(
                """
                UPDATE storage_deletions
                SET status = %s, available_at = %s, lease_until = NULL,
                    last_error = %s, updated_at = now()
                WHERE id = %s
                """,
                (status, available_at, error[:2000], deletion["id"]),
            )

    def record_tool_proposal(
        self,
        *,
        user_id: str,
        intent: str,
        proposal: dict[str, Any],
        evidence: list[dict[str, Any]] | None = None,
        source_message_id: str | None = None,
        confidence: float | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
        status: str = "proposed",
        rejection_reason: str | None = None,
    ) -> dict[str, Any]:
        context = self._context_for_scope(user_id)
        with self._transaction(context) as cursor:
            cursor.execute(
                """
                INSERT INTO tool_proposals(
                    tenant_id, actor_user_id, source_message_id, intent, proposal,
                    evidence, confidence, model, prompt_version, status, rejection_reason
                ) VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, source_message_id) DO UPDATE
                SET updated_at = now()
                RETURNING *
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    source_message_id,
                    intent,
                    json.dumps(proposal, ensure_ascii=False),
                    json.dumps(evidence or [], ensure_ascii=False),
                    confidence,
                    model,
                    prompt_version,
                    status,
                    rejection_reason,
                ),
            )
            result = _row(cursor.fetchone())
        if result is None:
            raise RuntimeError("Tool proposal was not recorded")
        result["id"] = int(result["legacy_id"])
        result["user_id"] = user_id
        result["proposal_json"] = json.dumps(_json(result.get("proposal"), {}), ensure_ascii=False)
        result["evidence_json"] = json.dumps(_json(result.get("evidence"), []), ensure_ascii=False)
        return result

    def record_tool_execution(
        self,
        *,
        user_id: str,
        action: str,
        idempotency_key: str,
        proposal_id: int | None = None,
        target_kind: str | None = None,
        target_id: str | int | None = None,
        arguments: dict[str, Any] | None = None,
        status: str = "pending",
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        context = self._context_for_scope(user_id)
        with self._transaction(context) as cursor:
            proposal_uuid = None
            if proposal_id is not None:
                cursor.execute("SELECT id FROM tool_proposals WHERE legacy_id = %s", (proposal_id,))
                proposal = _row(cursor.fetchone())
                if proposal is None:
                    raise ValueError("Tool proposal does not belong to tenant scope")
                proposal_uuid = proposal["id"]
            cursor.execute(
                """
                INSERT INTO tool_executions(
                    tenant_id, proposal_id, actor_user_id, action, target_kind, target_id,
                    arguments, idempotency_key, status, result, error_message, completed_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (tenant_id, idempotency_key) DO UPDATE
                SET updated_at = now()
                RETURNING *
                """,
                (
                    context.tenant_id,
                    proposal_uuid,
                    context.actor_user_id,
                    action,
                    target_kind,
                    None if target_id is None else str(target_id),
                    json.dumps(arguments or {}, ensure_ascii=False),
                    idempotency_key,
                    status,
                    json.dumps(result or {}, ensure_ascii=False),
                    error_message,
                    _utc_now() if status in {"completed", "failed", "rejected"} else None,
                ),
            )
            execution = _row(cursor.fetchone())
        if execution is None:
            raise RuntimeError("Tool execution was not recorded")
        execution["id"] = int(execution["legacy_id"])
        execution["user_id"] = user_id
        execution["arguments_json"] = json.dumps(_json(execution.get("arguments"), {}))
        execution["result_json"] = json.dumps(_json(execution.get("result"), {}))
        return execution

    def record_retrieval_run(
        self,
        *,
        user_id: str,
        query: str,
        original_query: str | None = None,
        rewritten_query: str | None = None,
        target_kinds: list[str] | set[str] | tuple[str, ...] = (),
        source_kinds: list[str] | set[str] | tuple[str, ...] = (),
        embedding_provider: str | None = None,
        embedding_model: str | None = None,
        embedding_dimensions: int | None = None,
        index_version: int | None = None,
        outcome: str = "started",
        reason: str | None = None,
        candidates: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        del embedding_provider, embedding_model, embedding_dimensions, index_version
        original = (original_query or query).strip()
        rewritten = (rewritten_query or query).strip()
        context = self._context_for_scope(user_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                INSERT INTO retrieval_runs(
                    tenant_id, original_query, rewritten_query, source_kinds,
                    historical_query, outcome
                ) VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    context.tenant_id,
                    original,
                    rewritten if rewritten != original else None,
                    sorted(set(source_kinds or target_kinds)),
                    bool(re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)", original)),  # r145
                    f"{outcome}:{reason}"[:500] if reason else outcome,
                ),
            )
            run = _row(cursor.fetchone())
            if run is None:
                raise RuntimeError("Retrieval run was not recorded")
            for candidate in candidates or []:
                note_uuid = chunk_uuid = None
                note_id = candidate.get("note_id")
                if note_id is not None:
                    cursor.execute("SELECT id FROM notes WHERE legacy_id = %s", (note_id,))
                    note = _row(cursor.fetchone())
                    if note is None:
                        continue
                    note_uuid = note["id"]
                chunk_id = candidate.get("chunk_id")
                if chunk_id is not None:
                    cursor.execute(
                        "SELECT id FROM content_chunks WHERE legacy_id = %s",
                        (chunk_id,),
                    )
                    chunk = _row(cursor.fetchone())
                    if chunk is None:
                        continue
                    chunk_uuid = chunk["id"]
                cursor.execute(
                    """
                    INSERT INTO retrieval_candidates(
                        tenant_id, retrieval_run_id, note_id, chunk_id, source_kind,
                        retrieval_score, rerank_score, freshness_bonus, importance_bonus,
                        temporal_match_bonus, stale_penalty, conflict_penalty,
                        superseded_penalty, final_score, selected_for_context,
                        lexical_score, semantic_score
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s
                    )
                    """,
                    (
                        context.tenant_id,
                        run["id"],
                        note_uuid,
                        chunk_uuid,
                        str(candidate.get("source_kind") or "note"),
                        float(candidate.get("rrf_score") or 0.0),
                        candidate.get("rerank_score"),
                        float(candidate.get("freshness_bonus") or 0.0),
                        float(candidate.get("importance_bonus") or 0.0),
                        float(candidate.get("temporal_match_bonus") or 0.0),
                        float(candidate.get("stale_penalty") or 0.0),
                        float(candidate.get("conflict_penalty") or 0.0),
                        float(candidate.get("superseded_penalty") or 0.0),
                        candidate.get("final_score") or candidate.get("rrf_score"),
                        candidate.get("decision") == "accepted",
                        float(candidate.get("lexical_score") or 0.0),
                        float(candidate.get("semantic_score") or 0.0),
                    ),
                )
        run["id"] = int(run["legacy_id"])
        run["user_id"] = user_id
        run["query"] = run["original_query"]
        run["target_kinds_json"] = json.dumps(run["source_kinds"])
        run["reason"] = reason
        return run

    def retrieval_audit_candidates(
        self,
        scope_id: str,
        *,
        since_days: int = 30,
    ) -> list[dict[str, Any]]:
        """Read-only diagnostic rows for one scope's recent retrieval history.

        Used by scripts/retrieval_regression_report.py to find queries where a
        candidate ranked far ahead of the field was still rejected — the
        pattern behind the 2026-08-16 信用卡 regression. Every scope is queried
        through its own RLS transaction; this never aggregates across tenants
        in a single query.
        """

        context = self._context_for_scope(scope_id)
        with self._transaction(context, bootstrap=False) as cursor:
            cursor.execute(
                """
                SELECT r.legacy_id AS run_id, r.original_query, r.outcome,
                       r.created_at, n.legacy_id AS note_legacy_id,
                       c.source_kind, c.lexical_score, c.semantic_score,
                       c.rerank_score, c.retrieval_score AS rrf_score,
                       c.final_score, c.selected_for_context,
                       c.stale_penalty, c.conflict_penalty, c.superseded_penalty
                FROM retrieval_runs r
                JOIN retrieval_candidates c ON c.retrieval_run_id = r.id
                LEFT JOIN notes n ON n.id = c.note_id
                WHERE r.created_at >= now() - make_interval(days => %s)
                ORDER BY r.created_at, c.final_score DESC NULLS LAST
                """,
                (since_days,),
            )
            return [row for row in (_row(row) for row in cursor.fetchall()) if row is not None]

    def list_user_ids(self) -> list[str]:
        """Discover scopes through the narrow maintenance control plane only."""

        with self._connection() as connection:
            try:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT * FROM app.list_tenant_scopes_for_maintenance()")
                    rows = [_row(row) for row in cursor.fetchall()]
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return [str(row["line_scope_id"]) for row in rows if row is not None]

    def rebuild_lexical_indexes(self) -> None:
        """PostgreSQL keeps tsvector and its GIN index from canonical chunks."""

    def search_index_health(self) -> dict[str, Any]:
        missing_chunks: list[int] = []
        ready_notes = 0
        for scope_id in self.list_user_ids():
            notes = self._ready_notes(scope_id, 10_000)
            chunks = self.search_chunk_pool(scope_id)
            ready_notes += len(notes)
            chunk_note_ids = {int(chunk["note_id"]) for chunk in chunks}
            missing_chunks.extend(
                int(note["id"]) for note in notes if int(note["id"]) not in chunk_note_ids
            )
        return {
            "ready_notes": ready_notes,
            "missing_chunk_note_ids": missing_chunks,
            # content_tsv is a generated column, so PostgreSQL cannot have a
            # separate stale FTS row like the legacy SQLite virtual table.
            "missing_note_fts_note_ids": [],
            "missing_chunk_fts_ids": [],
            "deleted_indexed_note_ids": [],
            "healthy": not missing_chunks,
        }

    def clear_cached_chat_path(self, cached_path: str) -> None:
        """Evict one local cache reference through individual RLS scopes.

        The legacy caller has only a filesystem path.  It must not receive a
        broad table update, so maintenance discovers scope IDs through the
        narrow control-plane function and performs a separate tenant-bound
        update for each one.
        """

        for scope_id in self.list_user_ids():
            context = self._context_for_scope(scope_id)
            with self._transaction(context, bootstrap=False) as cursor:
                cursor.execute(
                    """
                    UPDATE pending_chat_messages
                    SET storage_reference = (COALESCE(storage_reference, '{}'::jsonb)
                        - 'cached_path')
                        || jsonb_build_object(
                            'cache_error', 'temporary cache evicted by size limit'
                        ),
                        updated_at = now()
                    WHERE storage_reference ->> 'cached_path' = %s
                    """,
                    (cached_path,),
                )

    def cleanup_expired_chat_context(self) -> list[str]:
        """Remove expired chat context using a normal RLS transaction per scope."""

        cached_paths: list[str] = []
        for scope_id in self.list_user_ids():
            context = self._context_for_scope(scope_id)
            with self._transaction(context, bootstrap=False) as cursor:
                cursor.execute(
                    """
                    SELECT storage_reference
                    FROM pending_chat_messages
                    WHERE expires_at <= now() AND storage_reference IS NOT NULL
                    """
                )
                rows = [_row(row) for row in cursor.fetchall()]
                cursor.execute(
                    "DELETE FROM pending_chat_messages WHERE expires_at <= now()"
                )
                cursor.execute("DELETE FROM pending_chat_actions WHERE expires_at <= now()")
            for row in rows:
                if row is None:
                    continue
                cached_path = _json(row.get("storage_reference"), {}).get("cached_path")
                if cached_path:
                    cached_paths.append(str(cached_path))
        return cached_paths

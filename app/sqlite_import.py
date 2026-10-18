"""Read-only SQLite migration inventory for PostgreSQL cutover reconciliation.

The inventory never changes a source database.  It classifies every legacy
table by its owning LINE scope before an importer writes anything, making it
possible to reconcile counts per direct user, group, and room rather than
claiming that a single global total proves tenant isolation.
"""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid5

from app.postgres import TenantBootstrapRepository, tenant_transaction
from app.tenancy import ScopeType, TenantContext

Domain = Literal[
    "notes",
    "attachments",
    "chunks",
    "reminders",
    "deliveries",
    "jobs",
    "conversations",
    "contexts",
    "memories",
    "temporary_state",
    "governance_audit",
    "retrieval_audit",
    "tool_audit",
]


@dataclass(frozen=True, slots=True)
class LegacyTable:
    name: str
    domain: Domain
    scope_column: str | None


LEGACY_TABLES: tuple[LegacyTable, ...] = (
    LegacyTable("notes", "notes", "user_id"),
    LegacyTable("note_assets", "attachments", "user_id"),
    LegacyTable("content_chunks", "chunks", "user_id"),
    LegacyTable("reminders", "reminders", "user_id"),
    LegacyTable("delivery_outbox", "deliveries", "user_id"),
    LegacyTable("delivery_attempts", "deliveries", None),
    LegacyTable("storage_deletions", "attachments", "user_id"),
    LegacyTable("jobs", "jobs", None),
    LegacyTable("webhook_events", "jobs", None),
    LegacyTable("conversation_turns", "conversations", "user_id"),
    LegacyTable("conversation_sessions", "conversations", "user_id"),
    LegacyTable("conversation_events", "conversations", "user_id"),
    LegacyTable("response_receipts", "conversations", "user_id"),
    LegacyTable("conversation_contexts", "contexts", "user_id"),
    LegacyTable("assistant_tasks", "contexts", "user_id"),
    LegacyTable("dialogue_references", "contexts", "user_id"),
    LegacyTable("temporal_items", "contexts", "user_id"),
    LegacyTable("learned_memories", "memories", "user_id"),
    LegacyTable("pending_actions", "temporary_state", "user_id"),
    LegacyTable("chat_members", "temporary_state", "scope_id"),
    LegacyTable("pending_chat_messages", "temporary_state", "scope_id"),
    LegacyTable("pending_chat_actions", "temporary_state", "scope_id"),
    LegacyTable("operation_log", "governance_audit", "user_id"),
    LegacyTable("retrieval_runs", "retrieval_audit", "user_id"),
    LegacyTable("retrieval_candidates", "retrieval_audit", None),
    LegacyTable("tool_proposals", "tool_audit", "user_id"),
    LegacyTable("tool_executions", "tool_audit", "user_id"),
)


@dataclass(frozen=True, slots=True)
class MigrationInventory:
    source_path: Path
    table_counts: dict[str, int]
    scope_counts: dict[str, dict[str, int]]
    unresolved_tables: tuple[str, ...]
    attachment_count: int
    indexed_chunk_count: int

    @property
    def total_rows(self) -> int:
        return sum(self.table_counts.values())


@dataclass(frozen=True, slots=True)
class ImportResult:
    """Counts written by the scoped core importer, grouped by source table."""

    inserted: dict[str, int]
    skipped: dict[str, int]

    @property
    def total_inserted(self) -> int:
        return sum(self.inserted.values())


class ImportIntegrityError(RuntimeError):
    """A source record cannot be assigned to a single tenant safely."""


def scope_type(scope_id: str) -> ScopeType:
    if scope_id.startswith("C"):
        return ScopeType.GROUP
    if scope_id.startswith("R"):
        return ScopeType.ROOM
    return ScopeType.DIRECT


def build_sqlite_inventory(source_path: Path) -> MigrationInventory:
    """Collect non-mutating per-scope counts from an existing SQLite backup."""

    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(f"SQLite migration source does not exist: {source}")
    connection = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        available = {
            str(row["name"])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        table_counts: dict[str, int] = {}
        scope_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
        unresolved: list[str] = []
        for table in LEGACY_TABLES:
            if table.name not in available:
                continue
            count = int(connection.execute(f"SELECT COUNT(*) FROM {table.name}").fetchone()[0])
            table_counts[table.name] = count
            if table.scope_column is None:
                if count:
                    unresolved.append(table.name)
                continue
            columns = {
                str(row["name"])
                for row in connection.execute(f"PRAGMA table_info({table.name})")
            }
            if table.scope_column not in columns:
                if count:
                    unresolved.append(table.name)
                continue
            rows = connection.execute(
                f"SELECT {table.scope_column} AS scope_id, COUNT(*) AS row_count "
                f"FROM {table.name} GROUP BY {table.scope_column}"
            )
            for row in rows:
                value = str(row["scope_id"] or "").strip()
                if not value:
                    unresolved.append(table.name)
                    continue
                scope_counts[value][table.domain] += int(row["row_count"])
        attachment_count = sum(
            table_counts.get(name, 0)
            for name in ("note_assets", "storage_deletions", "pending_chat_messages")
        )
        return MigrationInventory(
            source_path=source,
            table_counts=table_counts,
            scope_counts={scope: dict(counts) for scope, counts in sorted(scope_counts.items())},
            unresolved_tables=tuple(sorted(set(unresolved))),
            attachment_count=attachment_count,
            indexed_chunk_count=table_counts.get("content_chunks", 0),
        )
    finally:
        connection.close()


class ScopedCoreImporter:
    """Copy the attachment, note, chunk, and reminder core without RLS bypass.

    Every inserted row is written inside an ordinary tenant transaction.  UUID
    keys are deterministic from the configured tenant namespace and the legacy
    source ID, so a stopped-and-restarted import maps each foreign key to the
    same PostgreSQL record without relying on process-local ID maps.
    """

    _CORE_TABLES = (
        "notes",
        "note_assets",
        "content_chunks",
        "reminders",
        "delivery_outbox",
        "delivery_attempts",
        "storage_deletions",
    )

    def __init__(
        self,
        source_path: Path,
        target_connection: Any,
        *,
        tenant_namespace: UUID,
    ) -> None:
        self.source_path = Path(source_path)
        self.target_connection = target_connection
        self.tenant_namespace = tenant_namespace
        self.inserted: Counter[str] = Counter()
        self.skipped: Counter[str] = Counter()
        self._note_scopes: dict[int, str] = {}
        self._reminder_scopes: dict[int, str] = {}
        self._outbox_scopes: dict[int, str] = {}
        self._outbox_kinds: dict[int, str] = {}
        self._outbox_targets: dict[int, str] = {}
        self._temporal_scopes: dict[int, str] = {}
        self._proposal_scopes: dict[int, str] = {}
        self._retrieval_run_scopes: dict[int, str] = {}
        self._conversation_session_ids: dict[str, UUID] = {}
        self._job_scopes: dict[str, str] = {}
        self._job_payloads: dict[str, object] = {}

    @staticmethod
    def _row_value(row: sqlite3.Row, name: str, default: Any = None) -> Any:
        return row[name] if name in row.keys() and row[name] is not None else default

    @staticmethod
    def _json(value: Any, default: Any) -> Any:
        if value is None:
            return default
        if isinstance(value, (dict, list)):
            return value
        try:
            import json

            return json.loads(str(value))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _timestamp(value: Any) -> datetime:
        if isinstance(value, datetime):
            return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return datetime.now(UTC)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

    def _context(self, scope_id: str, actor_line_user_id: str | None = None) -> TenantContext:
        kind = scope_type(scope_id)
        actor = actor_line_user_id or (scope_id if kind is ScopeType.DIRECT else None)
        actor_user_id = (
            uuid5(self.tenant_namespace, f"line-user:{actor}") if actor else None
        )
        return TenantContext(
            tenant_id=uuid5(self.tenant_namespace, f"line-scope:{kind}:{scope_id}"),
            scope_type=kind,
            line_scope_id=scope_id,
            actor_user_id=actor_user_id,
            actor_line_user_id=actor,
        )

    def _legacy_id(self, table: str, scope_id: str, legacy_id: int) -> UUID:
        return uuid5(
            self.tenant_namespace,
            f"sqlite-import:{table}:{scope_id}:{legacy_id}",
        )

    def _session_id(self, scope_id: str, legacy_session_id: str) -> UUID:
        return uuid5(
            self.tenant_namespace,
            f"sqlite-import:conversation_session:{scope_id}:{legacy_session_id}",
        )

    def _source_connection(self) -> sqlite3.Connection:
        if not self.source_path.is_file():
            raise FileNotFoundError(f"SQLite migration source does not exist: {self.source_path}")
        connection = sqlite3.connect(f"file:{self.source_path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _scope_from_job_payload(payload: object) -> str | None:
        if not isinstance(payload, dict):
            return None
        event = payload.get("event", payload)
        if not isinstance(event, dict):
            return None
        source = event.get("source")
        if not isinstance(source, dict):
            return None
        source_type = source.get("type")
        key = {
            "user": "userId",
            "group": "groupId",
            "room": "roomId",
        }.get(str(source_type))
        if key is None:
            return None
        value = source.get(key)
        return str(value) if value else None

    @staticmethod
    def _table_names(connection: sqlite3.Connection) -> set[str]:
        return {
            str(row["name"])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

    def _ensure_scope(self, scope_id: str) -> TenantContext:
        context = self._context(scope_id)
        self._ensure_context(context)
        return context

    def _ensure_context(self, context: TenantContext) -> None:
        TenantBootstrapRepository.ensure_context(self.target_connection, context)

    def _execute(self, context: TenantContext, query: str, params: tuple[Any, ...]) -> None:
        self._ensure_context(context)
        with tenant_transaction(self.target_connection, context) as cursor:
            cursor.execute(query, params)

    def _missing_relationship(self, table: str, detail: str) -> None:
        self.skipped[table] += 1
        raise ImportIntegrityError(
            f"Cannot tenant-safely import {table}: unresolved legacy relationship {detail}"
        )

    def _collect_relationship_scopes(self, source: sqlite3.Connection) -> None:
        tables = self._table_names(source)
        if "notes" in tables:
            for row in source.execute("SELECT id, user_id FROM notes"):
                self._note_scopes[int(row["id"])] = str(row["user_id"])
        if "reminders" in tables:
            for row in source.execute("SELECT id, user_id FROM reminders"):
                self._reminder_scopes[int(row["id"])] = str(row["user_id"])
        if "delivery_outbox" in tables:
            for row in source.execute("SELECT id, user_id, kind FROM delivery_outbox"):
                self._outbox_scopes[int(row["id"])] = str(row["user_id"])
                self._outbox_kinds[int(row["id"])] = str(row["kind"])
        if "jobs" in tables:
            for row in source.execute("SELECT event_id, payload_json FROM jobs"):
                payload = self._json(row["payload_json"], None)
                scope_id = self._scope_from_job_payload(payload)
                if scope_id:
                    self._job_scopes[str(row["event_id"])] = scope_id
                    self._job_payloads[str(row["event_id"])] = payload

    def _assert_quiescent(self, source: sqlite3.Connection) -> None:
        """Reject state that could already be executing outside the database."""

        active_states = {
            "jobs": ("processing",),
            "reminders": ("leased", "sending"),
            "delivery_outbox": ("leased", "sending"),
            "storage_deletions": ("leased", "sending"),
        }
        tables = self._table_names(source)
        for table, states in active_states.items():
            if table not in tables:
                continue
            columns = {
                str(row["name"]) for row in source.execute(f"PRAGMA table_info({table})")
            }
            if "status" not in columns:
                continue
            placeholders = ", ".join("?" for _ in states)
            active = source.execute(
                f"SELECT COUNT(*) FROM {table} WHERE status IN ({placeholders})",
                states,
            ).fetchone()[0]
            if active:
                raise ImportIntegrityError(
                    f"SQLite source is not quiescent: {table} has {active} active worker row(s)"
                )

    def run(self) -> ImportResult:
        """Run the core copy in foreign-key order and commit only if all pass."""

        source = self._source_connection()
        try:
            tables = self._table_names(source)
            self._collect_relationship_scopes(source)
            self._assert_quiescent(source)
            for scope_id in sorted(
                set(self._note_scopes.values())
                | set(self._reminder_scopes.values())
                | set(self._outbox_scopes.values())
                | set(self._job_scopes.values())
            ):
                self._ensure_scope(scope_id)
            if "users" in tables:
                self._import_direct_user_profiles(source)
            if "notes" in tables:
                self._import_notes(source)
            if "jobs" in tables:
                self._import_jobs(source)
            if "webhook_events" in tables:
                self._import_webhook_events(source)
            if "note_assets" in tables:
                self._import_note_assets(source)
            if "content_chunks" in tables:
                self._import_chunks(source)
            if "conversation_sessions" in tables:
                self._import_conversation_sessions(source)
            if "conversation_turns" in tables:
                self._import_conversation_turns(source)
            if "conversation_contexts" in tables:
                self._import_conversation_contexts(source)
            if "conversation_events" in tables:
                self._import_conversation_events(source)
            if "response_receipts" in tables:
                self._import_response_receipts(source)
            if "reminders" in tables:
                self._import_reminders(source)
            if "delivery_outbox" in tables:
                self._import_deliveries(source)
            if "delivery_attempts" in tables:
                self._import_delivery_attempts(source)
            if "storage_deletions" in tables:
                self._import_storage_deletions(source)
            if "assistant_tasks" in tables:
                self._import_assistant_tasks(source)
            if "temporal_items" in tables:
                self._import_temporal_items(source)
            if "dialogue_references" in tables:
                self._import_dialogue_references(source)
            if "learned_memories" in tables:
                self._import_learned_memories(source)
            if "pending_actions" in tables:
                self._import_pending_actions(source)
            if "chat_members" in tables:
                self._import_chat_members(source)
            if "pending_chat_messages" in tables:
                self._import_pending_chat_messages(source)
            if "pending_chat_actions" in tables:
                self._import_pending_chat_actions(source)
            if "tool_proposals" in tables:
                self._import_tool_proposals(source)
            if "tool_executions" in tables:
                self._import_tool_executions(source)
            if "retrieval_runs" in tables:
                self._import_retrieval_runs(source)
            if "retrieval_candidates" in tables:
                self._import_retrieval_candidates(source)
            if "operation_log" in tables:
                self._import_operation_log(source)
            self.target_connection.commit()
            return ImportResult(dict(self.inserted), dict(self.skipped))
        except Exception:
            self.target_connection.rollback()
            raise
        finally:
            source.close()

    def _import_notes(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM notes ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            reference = {
                key: self._row_value(row, key)
                for key in ("telegram_chat_id", "telegram_message_id", "telegram_file_id")
                if self._row_value(row, key) is not None
            }
            legacy_embedding = self._json(self._row_value(row, "embedding_json"), None)
            if isinstance(legacy_embedding, list):
                # PostgreSQL search uses content_chunks vectors.  Retain the
                # historical note-level vector as compatibility metadata so
                # no embedding is discarded during the one-time migration.
                reference["legacy_embedding"] = legacy_embedding
            status = str(self._row_value(row, "status", "processing"))
            if status == "error":
                status = "failed"
            self._execute(
                context,
                """
                INSERT INTO notes(
                    id, legacy_id, tenant_id, created_by_user_id, webhook_event_id,
                    line_message_id, kind, original_text, extracted_text, summary, tags,
                    file_name, mime_type, file_size, sha256, storage_reference, status,
                    error_message, created_at, updated_at, deleted_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s,
                    %s, %s::jsonb, %s, %s, %s, %s, %s
                ) ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("notes", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    context.actor_user_id,
                    self._row_value(row, "webhook_event_id"),
                    self._row_value(row, "line_message_id"),
                    self._row_value(row, "kind", "text"),
                    self._row_value(row, "original_text", ""),
                    self._row_value(row, "extracted_text", ""),
                    self._row_value(row, "summary", ""),
                    json.dumps(self._json(self._row_value(row, "tags_json"), [])),
                    self._row_value(row, "file_name"),
                    self._row_value(row, "mime_type"),
                    self._row_value(row, "file_size"),
                    self._row_value(row, "sha256"),
                    json.dumps(reference),
                    status if status in {"processing", "ready", "failed", "deleted"} else "failed",
                    self._row_value(row, "error_message"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                    self._row_value(row, "deleted_at"),
                ),
            )
            self.inserted["notes"] += 1

    def _import_note_assets(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM note_assets ORDER BY note_id"):
            note_id = int(row["note_id"])
            scope_id = self._note_scopes.get(note_id)
            if scope_id is None:
                self._missing_relationship("note_assets", f"note_id={note_id}")
            context = self._context(scope_id)
            reference = {
                "storage_chat_id": self._row_value(row, "storage_chat_id"),
                "storage_message_id": self._row_value(row, "storage_message_id"),
                "storage_file_id": self._row_value(row, "storage_file_id"),
            }
            self._execute(
                context,
                """
                INSERT INTO note_assets(
                    id, tenant_id, note_id, storage_provider, storage_reference,
                    file_name, mime_type, file_size, sha256, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, note_id) DO NOTHING
                """,
                (
                    self._legacy_id("note_assets", scope_id, note_id),
                    context.tenant_id,
                    self._legacy_id("notes", scope_id, note_id),
                    self._row_value(row, "storage_provider", "telegram"),
                    json.dumps(
                        {key: value for key, value in reference.items() if value is not None}
                    ),
                    self._row_value(row, "file_name"),
                    self._row_value(row, "mime_type"),
                    self._row_value(row, "file_size"),
                    self._row_value(row, "sha256"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                ),
            )
            self.inserted["note_assets"] += 1

    def _import_chunks(self, source: sqlite3.Connection) -> None:
        for row in source.execute("SELECT * FROM content_chunks ORDER BY id"):
            legacy_id = int(row["id"])
            note_id = int(row["note_id"])
            scope_id = self._note_scopes.get(note_id)
            if scope_id is None:
                self._missing_relationship("content_chunks", f"note_id={note_id}")
            context = self._context(scope_id)
            embedding = self._json(self._row_value(row, "embedding_json"), None)
            vector = (
                "[" + ",".join(format(float(item), ".17g") for item in embedding) + "]"
                if isinstance(embedding, list)
                else None
            )
            dimensions = self._row_value(row, "embedding_dimensions")
            if dimensions is None and isinstance(embedding, list):
                dimensions = len(embedding)
            self._execute(
                context,
                """
                INSERT INTO content_chunks(
                    id, legacy_id, tenant_id, note_id, ordinal, content, embedding,
                    embedding_provider, embedding_model, embedding_dimensions, index_version,
                    created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, CAST(%s AS vector), %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("content_chunks", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    self._legacy_id("notes", scope_id, note_id),
                    self._row_value(row, "ordinal", 0),
                    self._row_value(row, "content", ""),
                    vector,
                    self._row_value(row, "embedding_provider")
                    or ("legacy" if vector else None),
                    self._row_value(row, "embedding_model")
                    or ("unknown" if vector else None),
                    dimensions,
                    self._row_value(row, "index_version", 1),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                ),
            )
            self.inserted["content_chunks"] += 1

    @staticmethod
    def _delivery_status(value: Any) -> str:
        status = str(value or "scheduled")
        return {
            "pending": "queued",
            "done": "sent",
            "error": "failed",
        }.get(status, status)

    @staticmethod
    def _storage_status(value: Any) -> str:
        status = str(value or "queued")
        return {"pending": "queued", "done": "completed", "error": "failed"}.get(
            status,
            status,
        )

    def _import_reminders(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM reminders ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            retry_key = str(self._row_value(row, "retry_key", legacy_id))
            resolution = self._json(self._row_value(row, "resolution_json"), {})
            resolution.update(
                {
                    "original_time_text": self._row_value(row, "original_time_text", ""),
                    "target_user_id": self._row_value(row, "target_user_id"),
                    "target_display_name": self._row_value(row, "target_display_name"),
                    "target_name": self._row_value(row, "target_name"),
                    "retry_key": retry_key,
                }
            )
            status = self._delivery_status(self._row_value(row, "status", "scheduled"))
            self._execute(
                context,
                """
                INSERT INTO reminders(
                    id, legacy_id, tenant_id, created_by_user_id, source_line_message_id,
                    content, due_at, timezone, target_line_user_id, resolution, status,
                    last_error, created_at, updated_at, sent_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s
                ) ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("reminders", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    context.actor_user_id,
                    self._row_value(row, "source_line_message_id"),
                    self._row_value(row, "content", ""),
                    self._timestamp(self._row_value(row, "due_at")),
                    self._row_value(row, "timezone", "Asia/Taipei"),
                    scope_id,
                    json.dumps(resolution),
                    status
                    if status
                    in {"scheduled", "queued", "leased", "sending", "sent", "failed", "cancelled"}
                    else "failed",
                    self._row_value(row, "last_error"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                    self._row_value(row, "sent_at"),
                ),
            )
            self.inserted["reminders"] += 1

    def _import_deliveries(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM delivery_outbox ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            reminder_id = self._row_value(row, "reminder_id")
            kind = str(self._row_value(row, "kind", "reminder"))
            status = self._delivery_status(self._row_value(row, "status", "scheduled"))
            key = uuid5(
                self.tenant_namespace,
                "sqlite-import:delivery-key:"
                + str(self._row_value(row, "idempotency_key", legacy_id)),
            )
            payload = json.dumps(self._json(self._row_value(row, "payload_json"), {}))
            common = (
                self._legacy_id("delivery_outbox", scope_id, legacy_id),
                legacy_id,
                context.tenant_id,
                status,
                self._row_value(row, "attempts", 0),
                self._timestamp(self._row_value(row, "available_at")),
                self._row_value(row, "lease_until"),
                self._row_value(row, "first_attempt_at"),
                self._row_value(row, "last_attempt_at"),
                self._row_value(row, "accepted_at"),
                self._row_value(row, "sent_at"),
                self._row_value(row, "last_error"),
                self._timestamp(self._row_value(row, "created_at")),
                self._timestamp(self._row_value(row, "updated_at")),
            )
            if kind == "reminder" and reminder_id is not None:
                reminder_scope = self._reminder_scopes.get(int(reminder_id))
                if reminder_scope != scope_id:
                    self._missing_relationship(
                        "delivery_outbox",
                        f"reminder_id={reminder_id} for scope={scope_id}",
                    )
                self._execute(
                    context,
                    """
                    INSERT INTO reminder_deliveries(
                        id, legacy_id, tenant_id, reminder_id, line_target_id, payload,
                        retry_key, status, attempt_count, available_at, lease_until,
                        first_attempt_at, last_attempt_at, accepted_at, sent_at, last_error,
                        created_at, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s
                    ) ON CONFLICT (id) DO NOTHING
                    """,
                    (
                        common[0],
                        common[1],
                        common[2],
                        self._legacy_id("reminders", scope_id, int(reminder_id)),
                        scope_id,
                        payload,
                        key,
                        *common[3:],
                    ),
                )
                self._outbox_targets[legacy_id] = "reminder"
            else:
                self._execute(
                    context,
                    """
                    INSERT INTO delivery_outbox(
                        id, legacy_id, tenant_id, reminder_id, kind, payload, idempotency_key,
                        status, attempt_count, available_at, lease_until, first_attempt_at,
                        last_attempt_at, accepted_at, sent_at, last_error, created_at, updated_at
                    ) VALUES (
                        %s, %s, %s, NULL, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s
                    ) ON CONFLICT (id) DO NOTHING
                    """,
                    (
                        *common[:3],
                        kind,
                        payload,
                        key,
                        *common[3:],
                    ),
                )
                self._outbox_targets[legacy_id] = "outbox"
            self.inserted["delivery_outbox"] += 1

    def _import_delivery_attempts(self, source: sqlite3.Connection) -> None:
        for row in source.execute("SELECT * FROM delivery_attempts ORDER BY id"):
            outbox_id = int(row["outbox_id"])
            scope_id = self._outbox_scopes.get(outbox_id)
            if scope_id is None:
                self._missing_relationship("delivery_attempts", f"outbox_id={outbox_id}")
            context = self._context(scope_id)
            target = self._outbox_targets.get(outbox_id)
            if target is None:
                self._missing_relationship("delivery_attempts", f"outbox_id={outbox_id}")
            table = "reminder_delivery_attempts" if target == "reminder" else "delivery_attempts"
            fk_column = "delivery_id" if target == "reminder" else "outbox_id"
            outcome = self._delivery_status(self._row_value(row, "status", "retryable_failure"))
            if outcome not in {"accepted", "sent", "retryable_failure", "permanent_failure"}:
                outcome = "retryable_failure"
            self._execute(
                context,
                f"""
                INSERT INTO {table}(
                    id, legacy_id, tenant_id, {fk_column}, attempt_number, outcome,
                    error_message, attempted_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, {fk_column}, attempt_number) DO NOTHING
                """,
                (
                    self._legacy_id("delivery_attempts", scope_id, int(row["id"])),
                    int(row["id"]),
                    context.tenant_id,
                    self._legacy_id("delivery_outbox", scope_id, outbox_id),
                    self._row_value(row, "attempt_number", 1),
                    outcome,
                    self._row_value(row, "error_message"),
                    self._timestamp(self._row_value(row, "attempted_at")),
                ),
            )
            self.inserted["delivery_attempts"] += 1

    def _import_storage_deletions(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM storage_deletions ORDER BY id"):
            note_id = int(row["note_id"])
            scope_id = self._note_scopes.get(note_id)
            if scope_id is None:
                self._missing_relationship("storage_deletions", f"note_id={note_id}")
            context = self._context(scope_id)
            legacy_id = int(row["id"])
            self._execute(
                context,
                """
                INSERT INTO storage_deletions(
                    id, legacy_id, tenant_id, note_id, storage_reference, status,
                    attempt_count, available_at, lease_until, last_error, created_at,
                    updated_at, completed_at
                ) VALUES (
                    %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s
                ) ON CONFLICT (tenant_id, note_id) DO NOTHING
                """,
                (
                    self._legacy_id("storage_deletions", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    self._legacy_id("notes", scope_id, note_id),
                    json.dumps(
                        {"telegram_message_id": self._row_value(row, "storage_message_id")}
                    ),
                    self._storage_status(self._row_value(row, "status", "queued")),
                    self._row_value(row, "attempts", 0),
                    self._timestamp(self._row_value(row, "available_at")),
                    self._row_value(row, "lease_until"),
                    self._row_value(row, "last_error"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                    self._row_value(row, "completed_at"),
                ),
            )
            self.inserted["storage_deletions"] += 1

    def _import_conversation_sessions(self, source: sqlite3.Connection) -> None:
        for row in source.execute("SELECT * FROM conversation_sessions ORDER BY user_id"):
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            session_id = self._session_id(
                scope_id,
                str(self._row_value(row, "session_id", scope_id)),
            )
            self._execute(
                context,
                """
                INSERT INTO conversation_sessions(
                    id, tenant_id, last_intent, last_activity_at, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id) DO NOTHING
                """,
                (
                    session_id,
                    context.tenant_id,
                    self._row_value(row, "last_intent"),
                    self._timestamp(self._row_value(row, "last_activity_at")),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "last_activity_at")),
                ),
            )
            self._conversation_session_ids[scope_id] = session_id
            self.inserted["conversation_sessions"] += 1

    def _session_for_scope(self, context: TenantContext) -> UUID:
        session_id = self._conversation_session_ids.get(context.line_scope_id)
        if session_id is not None:
            return session_id
        session_id = self._session_id(context.line_scope_id, context.line_scope_id)
        self._execute(
            context,
            """
            INSERT INTO conversation_sessions(
                id, tenant_id, last_activity_at, created_at, updated_at
            ) VALUES (%s, %s, now(), now(), now())
            ON CONFLICT (tenant_id) DO NOTHING
            """,
            (session_id, context.tenant_id),
        )
        self._conversation_session_ids[context.line_scope_id] = session_id
        self.inserted["conversation_sessions"] += 1
        return session_id

    def _import_conversation_turns(self, source: sqlite3.Connection) -> None:
        for row in source.execute("SELECT * FROM conversation_turns ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            legacy_role = str(self._row_value(row, "role", "user"))
            # The existing SQLite implementation stored learned conversation
            # memory as a ``memory`` turn. PostgreSQL keeps that same content
            # in the system-context role used by its runtime repository.
            role = "system" if legacy_role == "memory" else legacy_role
            if role not in {"user", "assistant", "system", "tool"}:
                self._missing_relationship(
                    "conversation_turns", f"invalid role={legacy_role}"
                )
            self._execute(
                context,
                """
                INSERT INTO conversation_turns(
                    id, legacy_id, tenant_id, session_id, actor_user_id, role, content,
                    source_message_id, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, role, source_message_id) DO NOTHING
                """,
                (
                    self._legacy_id("conversation_turns", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    self._session_for_scope(context),
                    context.actor_user_id if role == "user" else None,
                    role,
                    self._row_value(row, "content", ""),
                    self._row_value(row, "source_message_id"),
                    self._timestamp(self._row_value(row, "created_at")),
                ),
            )
            self.inserted["conversation_turns"] += 1

    def _import_conversation_contexts(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute(
            "SELECT * FROM conversation_contexts ORDER BY user_id, context_key"
        ):
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            self._execute(
                context,
                """
                INSERT INTO conversation_contexts(
                    tenant_id, context_key, payload, expires_at, updated_at
                ) VALUES (%s, %s, %s::jsonb, NULL, %s)
                ON CONFLICT (tenant_id, context_key) DO NOTHING
                """,
                (
                    context.tenant_id,
                    self._row_value(row, "context_key", ""),
                    json.dumps(self._json(self._row_value(row, "payload_json"), {})),
                    self._timestamp(self._row_value(row, "updated_at")),
                ),
            )
            self.inserted["conversation_contexts"] += 1

    def _import_conversation_events(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM conversation_events ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            role = str(self._row_value(row, "role", "user"))
            if role not in {"user", "assistant", "tool"}:
                self._missing_relationship("conversation_events", f"invalid role={role}")
            self._execute(
                context,
                """
                INSERT INTO conversation_events(
                    id, legacy_id, tenant_id, actor_user_id, role, event_type, content,
                    intent, entities, action_status, source_message_id, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                ON CONFLICT (tenant_id, role, source_message_id) DO NOTHING
                """,
                (
                    self._legacy_id("conversation_events", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    context.actor_user_id if role == "user" else None,
                    role,
                    self._row_value(row, "event_type", "message"),
                    self._row_value(row, "content", ""),
                    self._row_value(row, "intent"),
                    json.dumps(self._json(self._row_value(row, "entities_json"), {})),
                    self._row_value(row, "action_status"),
                    self._row_value(row, "source_message_id"),
                    self._timestamp(self._row_value(row, "created_at")),
                ),
            )
            self.inserted["conversation_events"] += 1

    def _import_response_receipts(self, source: sqlite3.Connection) -> None:
        for row in source.execute("SELECT * FROM response_receipts ORDER BY user_id"):
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            self._execute(
                context,
                """
                INSERT INTO response_receipts(
                    tenant_id, source_message_id, response_text, intent, action_status,
                    created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, source_message_id) DO NOTHING
                """,
                (
                    context.tenant_id,
                    self._row_value(row, "source_message_id", ""),
                    self._row_value(row, "response_text", ""),
                    self._row_value(row, "intent"),
                    self._row_value(row, "action_status"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                ),
            )
            self.inserted["response_receipts"] += 1

    def _import_assistant_tasks(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM assistant_tasks ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            status = str(self._row_value(row, "status", "active"))
            if status not in {"active", "completed", "cancelled", "expired", "superseded"}:
                self._missing_relationship("assistant_tasks", f"invalid status={status}")
            self._execute(
                context,
                """
                INSERT INTO assistant_tasks(
                    id, legacy_id, tenant_id, actor_user_id, task_type, status, slots,
                    missing_slots, source_line_message_id, expires_at, created_at,
                    updated_at, completed_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s
                ) ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("assistant_tasks", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    context.actor_user_id,
                    self._row_value(row, "task_type", "unknown"),
                    status,
                    json.dumps(self._json(self._row_value(row, "slots_json"), {})),
                    json.dumps(self._json(self._row_value(row, "missing_slots_json"), [])),
                    self._row_value(row, "source_line_message_id"),
                    self._timestamp(self._row_value(row, "expires_at")),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                    self._row_value(row, "completed_at"),
                ),
            )
            self.inserted["assistant_tasks"] += 1

    def _import_temporal_items(self, source: sqlite3.Connection) -> None:
        for row in source.execute("SELECT * FROM temporal_items ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            note_id = self._row_value(row, "note_id")
            if note_id is not None and self._note_scopes.get(int(note_id)) != scope_id:
                self._missing_relationship(
                    "temporal_items",
                    f"note_id={note_id} for scope={scope_id}",
                )
            item_type = str(self._row_value(row, "item_type", "task"))
            if item_type not in {"task", "event"}:
                self._missing_relationship("temporal_items", f"invalid item_type={item_type}")
            self._execute(
                context,
                """
                INSERT INTO temporal_items(
                    id, legacy_id, tenant_id, note_id, item_type, title, start_at, end_at,
                    due_at, all_day, timezone, original_expression, status, confidence,
                    created_at, updated_at, deleted_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                ) ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("temporal_items", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    self._legacy_id("notes", scope_id, int(note_id))
                    if note_id is not None
                    else None,
                    item_type,
                    self._row_value(row, "title", ""),
                    self._row_value(row, "start_at"),
                    self._row_value(row, "end_at"),
                    self._row_value(row, "due_at"),
                    bool(self._row_value(row, "all_day", False)),
                    self._row_value(row, "timezone", "Asia/Taipei"),
                    self._row_value(row, "original_expression", ""),
                    self._row_value(row, "status", "active"),
                    self._row_value(row, "confidence"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                    self._row_value(row, "deleted_at"),
                ),
            )
            self._temporal_scopes[legacy_id] = scope_id
            self.inserted["temporal_items"] += 1

    def _import_dialogue_references(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute(
            "SELECT * FROM dialogue_references ORDER BY user_id, reference_key"
        ):
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            note_id = self._row_value(row, "note_id")
            reminder_id = self._row_value(row, "reminder_id")
            temporal_id = self._row_value(row, "temporal_item_id")
            reference_count = sum(
                value is not None for value in (note_id, reminder_id, temporal_id)
            )
            if reference_count != 1:
                self._missing_relationship(
                    "dialogue_references",
                    f"reference_key={self._row_value(row, 'reference_key')}",
                )
            if note_id is not None and self._note_scopes.get(int(note_id)) != scope_id:
                self._missing_relationship("dialogue_references", f"note_id={note_id}")
            if reminder_id is not None and self._reminder_scopes.get(int(reminder_id)) != scope_id:
                self._missing_relationship("dialogue_references", f"reminder_id={reminder_id}")
            if temporal_id is not None and self._temporal_scopes.get(int(temporal_id)) != scope_id:
                self._missing_relationship(
                    "dialogue_references",
                    f"temporal_item_id={temporal_id}",
                )
            self._execute(
                context,
                """
                INSERT INTO dialogue_references(
                    tenant_id, reference_key, note_id, reminder_id, temporal_item_id,
                    payload, expires_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (tenant_id, reference_key) DO NOTHING
                """,
                (
                    context.tenant_id,
                    self._row_value(row, "reference_key", ""),
                    self._legacy_id("notes", scope_id, int(note_id))
                    if note_id is not None
                    else None,
                    self._legacy_id("reminders", scope_id, int(reminder_id))
                    if reminder_id is not None
                    else None,
                    self._legacy_id("temporal_items", scope_id, int(temporal_id))
                    if temporal_id is not None
                    else None,
                    json.dumps(self._json(self._row_value(row, "payload_json"), {})),
                    self._row_value(row, "expires_at"),
                    self._timestamp(self._row_value(row, "updated_at")),
                ),
            )
            self.inserted["dialogue_references"] += 1

    def _import_learned_memories(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM learned_memories ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            kind = str(self._row_value(row, "kind", "fact"))
            status = str(self._row_value(row, "status", "active"))
            note_id = self._row_value(row, "target_note_id")
            if kind not in {"preference", "alias", "fact", "artifact_feedback"}:
                self._missing_relationship("learned_memories", f"invalid kind={kind}")
            if status not in {"active", "retracted", "superseded"}:
                self._missing_relationship("learned_memories", f"invalid status={status}")
            if note_id is not None and self._note_scopes.get(int(note_id)) != scope_id:
                self._missing_relationship("learned_memories", f"target_note_id={note_id}")
            self._execute(
                context,
                """
                INSERT INTO learned_memories(
                    id, legacy_id, tenant_id, created_by_user_id, kind, memory_key,
                    normalized_key, value, evidence, confidence, importance_score, status,
                    target_note_id, reinforcement_count, rejection_count, source_message_id,
                    created_at, updated_at, last_used_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s
                ) ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("learned_memories", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    context.actor_user_id,
                    kind,
                    self._row_value(row, "memory_key", ""),
                    self._row_value(row, "normalized_key", ""),
                    self._row_value(row, "memory_value", ""),
                    json.dumps({"text": self._row_value(row, "evidence_text", "")}),
                    self._row_value(row, "confidence", 0.8),
                    0,
                    status,
                    self._legacy_id("notes", scope_id, int(note_id))
                    if note_id is not None
                    else None,
                    self._row_value(row, "reinforcement_count", 1),
                    self._row_value(row, "rejection_count", 0),
                    self._row_value(row, "source_message_id"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                    self._row_value(row, "last_used_at"),
                ),
            )
            self.inserted["learned_memories"] += 1

    def _import_pending_actions(self, source: sqlite3.Connection) -> None:
        for row in source.execute("SELECT * FROM pending_actions ORDER BY user_id"):
            scope_id = str(row["user_id"])
            note_id = int(row["note_id"])
            if self._note_scopes.get(note_id) != scope_id:
                self._missing_relationship("pending_actions", f"note_id={note_id}")
            context = self._context(scope_id)
            self._execute(
                context,
                """
                INSERT INTO pending_actions(
                    tenant_id, actor_user_id, action, note_id, created_at
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id) DO NOTHING
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    self._row_value(row, "action", ""),
                    self._legacy_id("notes", scope_id, note_id),
                    self._timestamp(self._row_value(row, "created_at")),
                ),
            )
            self.inserted["pending_actions"] += 1

    def _import_chat_members(self, source: sqlite3.Connection) -> None:
        for row in source.execute("SELECT * FROM chat_members ORDER BY scope_id, member_user_id"):
            scope_id = str(row["scope_id"])
            member_line_user_id = str(row["member_user_id"])
            context = self._context(scope_id, member_line_user_id)
            if context.actor_user_id is None:
                self._missing_relationship("chat_members", f"member_user_id={member_line_user_id}")
            self._execute(
                context,
                """
                INSERT INTO chat_members(
                    tenant_id, member_user_id, member_line_user_id, display_name,
                    normalized_name, first_seen_at, last_seen_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, member_user_id) DO NOTHING
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    member_line_user_id,
                    self._row_value(row, "display_name", ""),
                    self._row_value(row, "normalized_name", ""),
                    self._timestamp(self._row_value(row, "first_seen_at")),
                    self._timestamp(self._row_value(row, "last_seen_at")),
                ),
            )
            self.inserted["chat_members"] += 1

    def _import_pending_chat_messages(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM pending_chat_messages ORDER BY line_message_id"):
            scope_id = str(row["scope_id"])
            sender_line_user_id = str(row["sender_user_id"])
            context = self._context(scope_id, sender_line_user_id)
            payload = self._json(self._row_value(row, "payload_json"), {})
            if not isinstance(payload, dict):
                payload = {"legacy_payload": payload}
            error_message = self._row_value(row, "error_message")
            if error_message is not None:
                payload["legacy_error_message"] = error_message
            storage_reference = None
            if cached_path := self._row_value(row, "cached_path"):
                storage_reference = json.dumps({"legacy_cached_path": cached_path})
            self._execute(
                context,
                """
                INSERT INTO pending_chat_messages(
                    id, tenant_id, sender_user_id, sender_line_user_id, line_message_id,
                    webhook_event_id, message_type, text_content, file_name, file_size,
                    payload, storage_reference, consumed_at, expires_at, created_at, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb,
                    %s, %s, %s, %s
                ) ON CONFLICT (tenant_id, line_message_id) DO NOTHING
                """,
                (
                    uuid5(
                        self.tenant_namespace,
                        "sqlite-import:pending_chat_messages:"
                        + scope_id
                        + ":"
                        + str(row["line_message_id"]),
                    ),
                    context.tenant_id,
                    context.actor_user_id,
                    sender_line_user_id,
                    row["line_message_id"],
                    self._row_value(row, "webhook_event_id"),
                    self._row_value(row, "message_type", "text"),
                    self._row_value(row, "text_content", ""),
                    self._row_value(row, "file_name"),
                    self._row_value(row, "file_size"),
                    json.dumps(payload),
                    storage_reference,
                    self._row_value(row, "consumed_at"),
                    self._timestamp(self._row_value(row, "expires_at")),
                    self._timestamp(self._row_value(row, "received_at")),
                    self._timestamp(self._row_value(row, "received_at")),
                ),
            )
            self.inserted["pending_chat_messages"] += 1

    def _import_pending_chat_actions(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute(
            "SELECT * FROM pending_chat_actions ORDER BY scope_id, sender_user_id"
        ):
            scope_id = str(row["scope_id"])
            sender_line_user_id = str(row["sender_user_id"])
            context = self._context(scope_id, sender_line_user_id)
            action_key = str(self._row_value(row, "action", ""))
            self._execute(
                context,
                """
                INSERT INTO pending_chat_actions(
                    tenant_id, actor_user_id, action_key, payload, expires_at, created_at,
                    updated_at
                ) VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s)
                ON CONFLICT (tenant_id, action_key) DO NOTHING
                """,
                (
                    context.tenant_id,
                    context.actor_user_id,
                    action_key,
                    json.dumps({"legacy_sender_line_user_id": sender_line_user_id}),
                    self._timestamp(self._row_value(row, "expires_at")),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "created_at")),
                ),
            )
            self.inserted["pending_chat_actions"] += 1

    def _import_tool_proposals(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM tool_proposals ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            self._execute(
                context,
                """
                INSERT INTO tool_proposals(
                    id, legacy_id, tenant_id, actor_user_id, source_message_id, intent,
                    proposal, evidence, confidence, model, prompt_version, status,
                    rejection_reason, created_at, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s,
                    %s, %s, %s
                ) ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("tool_proposals", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    context.actor_user_id,
                    self._row_value(row, "source_message_id"),
                    self._row_value(row, "intent", ""),
                    json.dumps(self._json(self._row_value(row, "proposal_json"), {})),
                    json.dumps(self._json(self._row_value(row, "evidence_json"), [])),
                    self._row_value(row, "confidence"),
                    self._row_value(row, "model"),
                    self._row_value(row, "prompt_version"),
                    self._row_value(row, "status", "proposed"),
                    self._row_value(row, "rejection_reason"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                ),
            )
            self._proposal_scopes[legacy_id] = scope_id
            self.inserted["tool_proposals"] += 1

    def _import_tool_executions(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM tool_executions ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            proposal_id = self._row_value(row, "proposal_id")
            if proposal_id is not None and self._proposal_scopes.get(int(proposal_id)) != scope_id:
                self._missing_relationship("tool_executions", f"proposal_id={proposal_id}")
            context = self._context(scope_id)
            self._execute(
                context,
                """
                INSERT INTO tool_executions(
                    id, legacy_id, tenant_id, proposal_id, actor_user_id, action,
                    target_kind, target_id, arguments, idempotency_key, status, result,
                    error_message, created_at, updated_at, completed_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb,
                    %s, %s, %s, %s
                ) ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("tool_executions", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    self._legacy_id("tool_proposals", scope_id, int(proposal_id))
                    if proposal_id is not None
                    else None,
                    context.actor_user_id,
                    self._row_value(row, "action", ""),
                    self._row_value(row, "target_kind"),
                    self._row_value(row, "target_id"),
                    json.dumps(self._json(self._row_value(row, "arguments_json"), {})),
                    self._row_value(row, "idempotency_key", str(legacy_id)),
                    self._row_value(row, "status", "pending"),
                    json.dumps(self._json(self._row_value(row, "result_json"), {})),
                    self._row_value(row, "error_message"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                    self._row_value(row, "completed_at"),
                ),
            )
            self.inserted["tool_executions"] += 1

    def _import_retrieval_runs(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM retrieval_runs ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            target_kinds = self._json(self._row_value(row, "target_kinds_json"), [])
            if not isinstance(target_kinds, list):
                target_kinds = []
            legacy_metadata = {
                key: self._row_value(row, key)
                for key in (
                    "embedding_provider",
                    "embedding_model",
                    "embedding_dimensions",
                    "index_version",
                    "reason",
                    "completed_at",
                )
                if self._row_value(row, key) is not None
            }
            self._execute(
                context,
                """
                INSERT INTO retrieval_runs(
                    id, legacy_id, tenant_id, original_query, rewritten_query, source_kinds,
                    historical_query, outcome, legacy_metadata, created_at
                ) VALUES (%s, %s, %s, %s, NULL, %s, false, %s, %s::jsonb, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("retrieval_runs", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    self._row_value(row, "query", ""),
                    [str(item) for item in target_kinds],
                    self._row_value(row, "outcome"),
                    json.dumps(legacy_metadata),
                    self._timestamp(self._row_value(row, "created_at")),
                ),
            )
            self._retrieval_run_scopes[legacy_id] = scope_id
            self.inserted["retrieval_runs"] += 1

    def _import_retrieval_candidates(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM retrieval_candidates ORDER BY id"):
            legacy_id = int(row["id"])
            run_id = int(row["retrieval_run_id"])
            scope_id = self._retrieval_run_scopes.get(run_id)
            if scope_id is None:
                self._missing_relationship("retrieval_candidates", f"retrieval_run_id={run_id}")
            note_id = self._row_value(row, "note_id")
            chunk_id = self._row_value(row, "chunk_id")
            if note_id is not None and self._note_scopes.get(int(note_id)) != scope_id:
                self._missing_relationship("retrieval_candidates", f"note_id={note_id}")
            if chunk_id is not None:
                # A chunk's parent note is the authoritative ownership relation.
                chunk_note = source.execute(
                    "SELECT note_id FROM content_chunks WHERE id = ?", (chunk_id,)
                ).fetchone()
                if (
                    chunk_note is None
                    or self._note_scopes.get(int(chunk_note["note_id"])) != scope_id
                ):
                    self._missing_relationship("retrieval_candidates", f"chunk_id={chunk_id}")
            context = self._context(scope_id)
            metadata = {
                key: self._row_value(row, key)
                for key in (
                    "lexical_rank",
                    "sparse_rank",
                    "semantic_rank",
                    "lexical_score",
                    "sparse_score",
                    "semantic_score",
                    "decision",
                    "reason",
                )
                if self._row_value(row, key) is not None
            }
            source_kind = "chunk" if chunk_id is not None else "note"
            selected = str(self._row_value(row, "decision", "")) in {"selected", "context"}
            self._execute(
                context,
                """
                INSERT INTO retrieval_candidates(
                    id, legacy_id, tenant_id, retrieval_run_id, note_id, chunk_id,
                    source_kind, retrieval_score, rerank_score, final_score,
                    selected_for_context, legacy_metadata, created_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s
                ) ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("retrieval_candidates", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    self._legacy_id("retrieval_runs", scope_id, run_id),
                    self._legacy_id("notes", scope_id, int(note_id))
                    if note_id is not None
                    else None,
                    self._legacy_id("content_chunks", scope_id, int(chunk_id))
                    if chunk_id is not None
                    else None,
                    source_kind,
                    self._row_value(row, "rrf_score", 0),
                    self._row_value(row, "rerank_score"),
                    self._row_value(row, "rerank_score"),
                    selected,
                    json.dumps(metadata),
                    self._timestamp(self._row_value(row, "created_at")),
                ),
            )
            self.inserted["retrieval_candidates"] += 1

    def _import_operation_log(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM operation_log ORDER BY id"):
            legacy_id = int(row["id"])
            scope_id = str(row["user_id"])
            context = self._context(scope_id)
            details = self._json(self._row_value(row, "details_json"), {})
            if not isinstance(details, dict):
                details = {"legacy_details": details}
            target_id = self._row_value(row, "target_id")
            if target_id is not None:
                details["legacy_target_id"] = str(target_id)
            self._execute(
                context,
                """
                INSERT INTO operation_log(
                    id, legacy_id, tenant_id, actor_user_id, operation, target_kind,
                    target_id, details, idempotency_key, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, NULL, %s::jsonb, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    self._legacy_id("operation_log", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    context.actor_user_id,
                    self._row_value(row, "operation", "legacy"),
                    self._row_value(row, "target_kind", "legacy"),
                    json.dumps(details),
                    self._row_value(row, "idempotency_key"),
                    self._timestamp(self._row_value(row, "created_at")),
                ),
            )
            self.inserted["operation_log"] += 1

    def _import_jobs(self, source: sqlite3.Connection) -> None:
        import json

        status_map = {
            "pending": "queued",
            "queued": "queued",
            "completed": "completed",
            "done": "completed",
            "failed": "failed",
            "error": "failed",
            "cancelled": "cancelled",
        }
        for row in source.execute("SELECT * FROM jobs ORDER BY id"):
            legacy_id = int(row["id"])
            event_id = str(row["event_id"])
            scope_id = self._job_scopes.get(event_id)
            if scope_id is None:
                self._missing_relationship("jobs", f"event_id={event_id}")
            status = status_map.get(str(self._row_value(row, "status", "pending")))
            if status is None:
                self._missing_relationship(
                    "jobs",
                    f"event_id={event_id} status={self._row_value(row, 'status')}",
                )
            context = self._context(scope_id)
            self._execute(
                context,
                """
                INSERT INTO jobs(
                    id, legacy_id, tenant_id, event_id, job_type, payload, status,
                    attempt_count, available_at, lease_until, last_error, created_at,
                    updated_at
                ) VALUES (
                    %s, %s, %s, %s, 'line_event', %s::jsonb, %s, %s, %s, NULL, %s, %s, %s
                ) ON CONFLICT (tenant_id, event_id) DO NOTHING
                """,
                (
                    self._legacy_id("jobs", scope_id, legacy_id),
                    legacy_id,
                    context.tenant_id,
                    event_id,
                    json.dumps(self._job_payloads[event_id]),
                    status,
                    self._row_value(row, "attempts", 0),
                    self._timestamp(self._row_value(row, "available_at")),
                    self._row_value(row, "last_error"),
                    self._timestamp(self._row_value(row, "created_at")),
                    self._timestamp(self._row_value(row, "updated_at")),
                ),
            )
            self.inserted["jobs"] += 1

    def _import_webhook_events(self, source: sqlite3.Connection) -> None:
        import json

        for row in source.execute("SELECT * FROM webhook_events ORDER BY event_id"):
            event_id = str(row["event_id"])
            scope_id = self._job_scopes.get(event_id)
            payload = self._job_payloads.get(event_id)
            if scope_id is None or payload is None:
                self._missing_relationship("webhook_events", f"event_id={event_id}")
            context = self._context(scope_id)
            self._execute(
                context,
                """
                INSERT INTO webhook_events(id, tenant_id, event_id, payload, received_at)
                VALUES (%s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (tenant_id, event_id) DO NOTHING
                """,
                (
                    uuid5(
                        self.tenant_namespace,
                        "sqlite-import:webhook_events:" + scope_id + ":" + event_id,
                    ),
                    context.tenant_id,
                    event_id,
                    json.dumps(payload),
                    self._timestamp(self._row_value(row, "received_at")),
                ),
            )
            self.inserted["webhook_events"] += 1

    def _import_direct_user_profiles(self, source: sqlite3.Connection) -> None:
        """Carry direct-user timezone values into the formal users model."""

        for row in source.execute("SELECT * FROM users ORDER BY user_id"):
            scope_id = str(row["user_id"])
            if scope_type(scope_id) is not ScopeType.DIRECT:
                continue
            context = self._context(scope_id)
            if context.actor_user_id is None:
                self._missing_relationship("users", f"user_id={scope_id}")
            self._execute(
                context,
                """
                UPDATE users
                SET timezone = %s, updated_at = %s
                WHERE id = %s
                """,
                (
                    self._row_value(row, "timezone", "Asia/Taipei"),
                    self._timestamp(self._row_value(row, "updated_at")),
                    context.actor_user_id,
                ),
            )
            self.inserted["users"] += 1

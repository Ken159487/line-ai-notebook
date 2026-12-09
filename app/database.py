from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.dialogue import reminder_delivery_text
from app.group_context import normalize_member_name
from app.ledger_store import SqliteLedger
from app.reminder_repeat import moved_series, repeat_of, with_series
from app.text_index import canonical_file_metadata, prepare_fts_text


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Database(SqliteLedger):
    SCHEMA_VERSION = 9

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        # journal_mode is persistent database state; setting it for every
        # short-lived connection causes avoidable filesystem work on the SD
        # card.  It is initialized once in initialize().
        connection.execute("PRAGMA temp_store = MEMORY")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            if connection.in_transaction:
                connection.commit()
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _upsert_user(connection: sqlite3.Connection, user_id: str) -> None:
        now = utc_now()
        scope_type = Database._scope_type(user_id)
        connection.execute(
            """
            INSERT INTO users(user_id, scope_type, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                scope_type = excluded.scope_type
            WHERE users.scope_type <> excluded.scope_type
            """,
            (user_id, scope_type, now, now),
        )

    @staticmethod
    def _scope_type(scope_id: str) -> str:
        if scope_id.startswith("C"):
            return "group"
        if scope_id.startswith("R"):
            return "room"
        return "user"

    @contextmanager
    def activate_job_context(self, job: dict[str, Any]) -> Iterator[None]:
        """SQLite compatibility hook; PostgreSQL binds the claimed tenant here."""

        del job
        yield

    @contextmanager
    def activate_delivery_context(self, delivery: dict[str, Any]) -> Iterator[None]:
        """SQLite compatibility hook; PostgreSQL binds the claimed tenant here."""

        del delivery
        yield

    @contextmanager
    def activate_storage_deletion_context(self, deletion: dict[str, Any]) -> Iterator[None]:
        """SQLite compatibility hook; PostgreSQL binds the claimed tenant here."""

        del deletion
        yield

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as connection:
            # WAL mode persists in the database.  Configure it once at
            # startup instead of repeating the mode switch for every query.
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    webhook_event_id TEXT,
                    line_message_id TEXT UNIQUE,
                    kind TEXT NOT NULL,
                    original_text TEXT NOT NULL DEFAULT '',
                    extracted_text TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    file_name TEXT,
                    mime_type TEXT,
                    file_size INTEGER,
                    sha256 TEXT,
                    telegram_chat_id TEXT,
                    telegram_message_id INTEGER,
                    telegram_file_id TEXT,
                    embedding_json TEXT,
                    status TEXT NOT NULL DEFAULT 'processing',
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_notes_user_created
                    ON notes(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_notes_user_sha
                    ON notes(user_id, sha256);
                CREATE INDEX IF NOT EXISTS idx_notes_line_message
                    ON notes(line_message_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                    note_id UNINDEXED,
                    content,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS webhook_events (
                    event_id TEXT PRIMARY KEY,
                    received_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    available_at TEXT NOT NULL,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_ready
                    ON jobs(status, available_at, id);

                CREATE TABLE IF NOT EXISTS pending_actions (
                    user_id TEXT PRIMARY KEY,
                    action TEXT NOT NULL,
                    note_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(note_id) REFERENCES notes(id)
                );

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    source_line_message_id TEXT UNIQUE,
                    content TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'scheduled',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    available_at TEXT NOT NULL,
                    retry_key TEXT NOT NULL UNIQUE,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    sent_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_reminders_due
                    ON reminders(status, due_at, available_at, id);
                CREATE INDEX IF NOT EXISTS idx_reminders_user
                    ON reminders(user_id, status, due_at);

                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_message_id TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversation_turns_user
                    ON conversation_turns(user_id, id DESC);

                CREATE TABLE IF NOT EXISTS conversation_contexts (
                    user_id TEXT NOT NULL,
                    context_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(user_id, context_key)
                );

                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    scope_type TEXT NOT NULL DEFAULT 'user',
                    timezone TEXT NOT NULL DEFAULT 'Asia/Taipei',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversation_sessions (
                    user_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    last_intent TEXT,
                    last_activity_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS conversation_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    intent TEXT,
                    entities_json TEXT NOT NULL DEFAULT '{}',
                    action_status TEXT,
                    source_message_id TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );

                CREATE INDEX IF NOT EXISTS idx_conversation_events_user
                    ON conversation_events(user_id, id DESC);

                CREATE TABLE IF NOT EXISTS response_receipts (
                    user_id TEXT NOT NULL,
                    source_message_id TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    intent TEXT,
                    action_status TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(user_id, source_message_id),
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS assistant_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    slots_json TEXT NOT NULL DEFAULT '{}',
                    missing_slots_json TEXT NOT NULL DEFAULT '[]',
                    source_line_message_id TEXT,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_assistant_tasks_active
                    ON assistant_tasks(user_id)
                    WHERE status = 'active';

                CREATE TABLE IF NOT EXISTS note_assets (
                    note_id INTEGER PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    storage_provider TEXT NOT NULL DEFAULT 'telegram',
                    storage_chat_id TEXT,
                    storage_message_id INTEGER,
                    storage_file_id TEXT,
                    file_name TEXT,
                    mime_type TEXT,
                    file_size INTEGER,
                    sha256 TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(note_id) REFERENCES notes(id),
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS content_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    note_id INTEGER NOT NULL,
                    user_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(note_id, ordinal),
                    FOREIGN KEY(note_id) REFERENCES notes(id),
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );

                CREATE INDEX IF NOT EXISTS idx_content_chunks_user
                    ON content_chunks(user_id, note_id, ordinal);

                CREATE VIRTUAL TABLE IF NOT EXISTS content_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    content,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS delivery_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    reminder_id INTEGER,
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL DEFAULT 'scheduled',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    available_at TEXT NOT NULL,
                    lease_until TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    first_attempt_at TEXT,
                    last_attempt_at TEXT,
                    accepted_at TEXT,
                    sent_at TEXT,
                    FOREIGN KEY(reminder_id) REFERENCES reminders(id),
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );

                CREATE INDEX IF NOT EXISTS idx_delivery_outbox_ready
                    ON delivery_outbox(status, available_at, id);

                CREATE TABLE IF NOT EXISTS delivery_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    outbox_id INTEGER NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    attempted_at TEXT NOT NULL,
                    FOREIGN KEY(outbox_id) REFERENCES delivery_outbox(id)
                );

                CREATE TABLE IF NOT EXISTS storage_deletions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    note_id INTEGER NOT NULL UNIQUE,
                    user_id TEXT NOT NULL,
                    storage_message_id INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    available_at TEXT NOT NULL,
                    lease_until TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY(note_id) REFERENCES notes(id),
                    FOREIGN KEY(user_id) REFERENCES users(user_id)
                );

                CREATE INDEX IF NOT EXISTS idx_storage_deletions_ready
                    ON storage_deletions(status, available_at, id);

                """
            )
            self._apply_schema_migrations(connection)
            self._apply_chat_scope_migration(connection)
            self._apply_group_context_migration(connection)
            self._apply_learning_memory_migration(connection)
            self._apply_reminder_delivery_state_migration(connection)
            self._apply_retrieval_query_audit_migration(connection)
            self._apply_retrieval_ranking_audit_migration(connection)
            self._apply_ledger_migration(connection, utc_now())
            turn_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(conversation_turns)")
            }
            if "source_message_id" not in turn_columns:
                connection.execute(
                    "ALTER TABLE conversation_turns ADD COLUMN source_message_id TEXT"
                )
            event_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(conversation_events)")
            }
            if "source_message_id" not in event_columns:
                connection.execute(
                    "ALTER TABLE conversation_events ADD COLUMN source_message_id TEXT"
                )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_conversation_turns_source
                ON conversation_turns(user_id, role, source_message_id)
                WHERE source_message_id IS NOT NULL
                """
            )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_conversation_events_source
                ON conversation_events(user_id, role, source_message_id)
                WHERE source_message_id IS NOT NULL
                """
            )
            now = utc_now()
            # A worker can stop after claiming a webhook job but before it can
            # call complete_job()/fail_job().  This service runs one queue
            # worker, so any processing row left at startup belongs to the
            # previous process and must be made claimable again.  Keep the
            # original job/event rows so webhook idempotency is preserved, and
            # return the interrupted claim's attempt because fail_job() never
            # had a chance to classify it as an application failure.
            connection.execute(
                """
                UPDATE jobs
                SET status = 'pending',
                    attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                    available_at = ?, updated_at = ?
                WHERE status = 'processing'
                """,
                (now, now),
            )
            connection.execute(
                """
                UPDATE reminders
                SET status = 'queued',
                    attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                    available_at = ?, updated_at = ?
                WHERE status IN ('leased', 'sending')
                """,
                (now, now),
            )
            connection.execute(
                """
                UPDATE delivery_outbox
                SET status = 'queued',
                    attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                    lease_until = NULL, updated_at = ?
                WHERE status IN ('leased', 'sending')
                """,
                (now,),
            )
            connection.execute(
                """
                UPDATE storage_deletions
                SET status = 'pending',
                    attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                    lease_until = NULL, updated_at = ?
                WHERE status = 'sending'
                """,
                (now,),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO users(user_id, created_at, updated_at)
                SELECT user_id, MIN(created_at), ? FROM (
                    SELECT user_id, created_at FROM notes
                    UNION ALL
                    SELECT user_id, created_at FROM reminders
                    UNION ALL
                    SELECT user_id, created_at FROM conversation_turns
                ) GROUP BY user_id
                """,
                (now,),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO content_chunks(
                    note_id, user_id, ordinal, content, embedding_json,
                    embedding_provider, embedding_model, index_version,
                    created_at, updated_at
                )
                SELECT id, user_id, 0,
                       trim(original_text || char(10) || extracted_text || char(10) ||
                            summary || char(10) || tags_json),
                       embedding_json,
                       CASE WHEN embedding_json IS NULL THEN NULL ELSE 'legacy' END,
                       CASE WHEN embedding_json IS NULL THEN NULL ELSE 'unknown' END,
                       1, created_at, updated_at
                FROM notes
                WHERE deleted_at IS NULL AND status = 'ready'
                  AND trim(original_text || extracted_text || summary || tags_json) != ''
                """
            )
            self._backfill_embedding_metadata(connection)
            media_chunks = connection.execute(
                """
                SELECT c.id, c.content, n.mime_type, n.telegram_file_id,
                       n.original_text
                FROM content_chunks c
                JOIN notes n ON n.id = c.note_id
                WHERE n.deleted_at IS NULL AND n.status = 'ready'
                """
            ).fetchall()
            for chunk in media_chunks:
                prefix = ""
                if str(chunk["mime_type"] or "").startswith("image/"):
                    prefix = "類型：圖片 照片 相片 影像"
                elif chunk["telegram_file_id"]:
                    prefix = "類型：檔案 文件 原檔 下載"
                elif "http" in str(chunk["original_text"] or ""):
                    prefix = "類型：連結 網址 網頁 網站"
                if not prefix or str(chunk["content"]).startswith(prefix):
                    continue
                content = f"{prefix}\n{chunk['content']}"
                connection.execute(
                    "UPDATE content_chunks SET content = ?, updated_at = ? WHERE id = ?",
                    (content, now, int(chunk["id"])),
                )
                connection.execute(
                    "DELETE FROM content_chunks_fts WHERE chunk_id = ?",
                    (int(chunk["id"]),),
                )
            missing_fts_chunks = connection.execute(
                """
                SELECT c.id, c.content
                FROM content_chunks c
                WHERE NOT EXISTS (
                    SELECT 1 FROM content_chunks_fts f
                    WHERE f.chunk_id = c.id
                )
                """
            ).fetchall()
            for chunk in missing_fts_chunks:
                connection.execute(
                    "INSERT INTO content_chunks_fts(chunk_id, content) VALUES (?, ?)",
                    (int(chunk["id"]), prepare_fts_text(str(chunk["content"]))),
                )
            pending_reminders = connection.execute(
                """
                SELECT r.* FROM reminders r
                WHERE r.status IN ('scheduled', 'queued') AND NOT EXISTS (
                    SELECT 1 FROM delivery_outbox d
                    WHERE d.reminder_id = r.id
                      AND d.status IN ('scheduled', 'queued', 'leased', 'sending', 'sent')
                )
                """
            ).fetchall()
            for reminder in pending_reminders:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO delivery_outbox(
                        user_id, reminder_id, kind, payload_json,
                        idempotency_key, available_at, created_at, updated_at
                    ) VALUES (?, ?, 'reminder', ?, ?, ?, ?, ?)
                    """,
                    (
                        reminder["user_id"],
                        reminder["id"],
                        json.dumps(
                            self._reminder_delivery_payload(reminder),
                            ensure_ascii=False,
                        ),
                        reminder["retry_key"],
                        reminder["due_at"],
                        reminder["created_at"],
                        now,
                    ),
                )

    @staticmethod
    def _table_columns(
        connection: sqlite3.Connection,
        table: str,
    ) -> set[str]:
        return {
            str(row["name"])
            for row in connection.execute(f"PRAGMA table_info({table})")
        }

    @classmethod
    def _add_column_if_missing(
        cls,
        connection: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        if column not in cls._table_columns(connection, table):
            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
            )

    @classmethod
    def _apply_schema_migrations(cls, connection: sqlite3.Connection) -> None:
        """Apply additive migrations without renaming or rebuilding legacy tables."""
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO schema_migrations(version, name, applied_at)
            VALUES (1, 'legacy-baseline', ?)
            """,
            (utc_now(),),
        )

        applied = connection.execute(
            "SELECT 1 FROM schema_migrations WHERE version = 2"
        ).fetchone()
        if applied is not None:
            return

        cls._add_column_if_missing(
            connection,
            "content_chunks",
            "embedding_provider",
            "TEXT",
        )
        cls._add_column_if_missing(
            connection,
            "content_chunks",
            "embedding_model",
            "TEXT",
        )
        cls._add_column_if_missing(
            connection,
            "content_chunks",
            "embedding_dimensions",
            "INTEGER",
        )
        cls._add_column_if_missing(
            connection,
            "content_chunks",
            "index_version",
            "INTEGER NOT NULL DEFAULT 1",
        )
        cls._add_column_if_missing(
            connection,
            "reminders",
            "timezone",
            "TEXT NOT NULL DEFAULT 'Asia/Taipei'",
        )
        cls._add_column_if_missing(
            connection,
            "reminders",
            "original_time_text",
            "TEXT NOT NULL DEFAULT ''",
        )
        cls._add_column_if_missing(
            connection,
            "reminders",
            "resolution_json",
            "TEXT NOT NULL DEFAULT '{}'",
        )

        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS temporal_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                note_id INTEGER,
                item_type TEXT NOT NULL
                    CHECK(item_type IN ('task', 'event')),
                title TEXT NOT NULL,
                start_at TEXT,
                end_at TEXT,
                due_at TEXT,
                all_day INTEGER NOT NULL DEFAULT 0
                    CHECK(all_day IN (0, 1)),
                timezone TEXT NOT NULL DEFAULT 'Asia/Taipei',
                original_expression TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'completed', 'cancelled', 'deleted')),
                confidence REAL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                deleted_at TEXT,
                FOREIGN KEY(user_id) REFERENCES users(user_id),
                FOREIGN KEY(note_id) REFERENCES notes(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_temporal_items_due
                ON temporal_items(user_id, status, due_at)
                WHERE deleted_at IS NULL;
            CREATE INDEX IF NOT EXISTS idx_temporal_items_start
                ON temporal_items(user_id, status, start_at)
                WHERE deleted_at IS NULL;
            CREATE INDEX IF NOT EXISTS idx_temporal_items_note
                ON temporal_items(note_id)
                WHERE note_id IS NOT NULL;

            CREATE TABLE IF NOT EXISTS dialogue_references (
                user_id TEXT NOT NULL,
                reference_key TEXT NOT NULL,
                note_id INTEGER,
                reminder_id INTEGER,
                temporal_item_id INTEGER,
                payload_json TEXT NOT NULL DEFAULT '{}',
                expires_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(user_id, reference_key),
                CHECK(
                    (note_id IS NOT NULL) +
                    (reminder_id IS NOT NULL) +
                    (temporal_item_id IS NOT NULL) = 1
                ),
                FOREIGN KEY(user_id) REFERENCES users(user_id),
                FOREIGN KEY(note_id) REFERENCES notes(id) ON DELETE CASCADE,
                FOREIGN KEY(reminder_id) REFERENCES reminders(id) ON DELETE CASCADE,
                FOREIGN KEY(temporal_item_id)
                    REFERENCES temporal_items(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_dialogue_references_note
                ON dialogue_references(note_id)
                WHERE note_id IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_dialogue_references_reminder
                ON dialogue_references(reminder_id)
                WHERE reminder_id IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_dialogue_references_temporal
                ON dialogue_references(temporal_item_id)
                WHERE temporal_item_id IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_dialogue_references_expiry
                ON dialogue_references(expires_at);

            CREATE TABLE IF NOT EXISTS outbound_note_messages (
                line_message_id TEXT PRIMARY KEY,
                scope_id TEXT NOT NULL,
                note_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(scope_id) REFERENCES users(user_id),
                FOREIGN KEY(note_id) REFERENCES notes(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_outbound_note_messages_scope
                ON outbound_note_messages(scope_id, line_message_id);

            CREATE TABLE IF NOT EXISTS outbound_reminder_messages (
                line_message_id TEXT PRIMARY KEY,
                scope_id TEXT NOT NULL,
                reminder_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(scope_id) REFERENCES users(user_id),
                FOREIGN KEY(reminder_id) REFERENCES reminders(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_outbound_reminder_messages_scope
                ON outbound_reminder_messages(scope_id, line_message_id);

            CREATE TABLE IF NOT EXISTS tool_proposals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                source_message_id TEXT,
                intent TEXT NOT NULL,
                proposal_json TEXT NOT NULL DEFAULT '{}',
                evidence_json TEXT NOT NULL DEFAULT '[]',
                confidence REAL,
                model TEXT,
                prompt_version TEXT,
                status TEXT NOT NULL DEFAULT 'proposed',
                rejection_reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_tool_proposals_source
                ON tool_proposals(user_id, source_message_id)
                WHERE source_message_id IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_tool_proposals_user
                ON tool_proposals(user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS tool_executions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                proposal_id INTEGER,
                user_id TEXT NOT NULL,
                action TEXT NOT NULL,
                target_kind TEXT,
                target_id TEXT,
                arguments_json TEXT NOT NULL DEFAULT '{}',
                idempotency_key TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL DEFAULT 'pending',
                result_json TEXT NOT NULL DEFAULT '{}',
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT,
                FOREIGN KEY(proposal_id) REFERENCES tool_proposals(id),
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            );

            CREATE INDEX IF NOT EXISTS idx_tool_executions_user
                ON tool_executions(user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS operation_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                target_kind TEXT,
                target_id TEXT,
                details_json TEXT NOT NULL DEFAULT '{}',
                idempotency_key TEXT UNIQUE,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            );

            CREATE INDEX IF NOT EXISTS idx_operation_log_user
                ON operation_log(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_operation_log_target
                ON operation_log(target_kind, target_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS retrieval_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                query TEXT NOT NULL,
                target_kinds_json TEXT NOT NULL DEFAULT '[]',
                embedding_provider TEXT,
                embedding_model TEXT,
                embedding_dimensions INTEGER,
                index_version INTEGER,
                outcome TEXT NOT NULL DEFAULT 'started',
                reason TEXT,
                created_at TEXT NOT NULL,
                completed_at TEXT,
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            );

            CREATE INDEX IF NOT EXISTS idx_retrieval_runs_user
                ON retrieval_runs(user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS retrieval_candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                retrieval_run_id INTEGER NOT NULL,
                note_id INTEGER,
                chunk_id INTEGER,
                lexical_rank INTEGER,
                sparse_rank INTEGER,
                semantic_rank INTEGER,
                lexical_score REAL,
                sparse_score REAL,
                semantic_score REAL,
                rrf_score REAL,
                rerank_score REAL,
                decision TEXT,
                reason TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(retrieval_run_id)
                    REFERENCES retrieval_runs(id) ON DELETE CASCADE,
                FOREIGN KEY(note_id) REFERENCES notes(id),
                FOREIGN KEY(chunk_id)
                    REFERENCES content_chunks(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_retrieval_candidates_run
                ON retrieval_candidates(retrieval_run_id, id);

            CREATE INDEX IF NOT EXISTS idx_notes_active_user_kind_created
                ON notes(user_id, kind, created_at DESC)
                WHERE deleted_at IS NULL AND status = 'ready';
            CREATE INDEX IF NOT EXISTS idx_notes_active_user_sha
                ON notes(user_id, sha256)
                WHERE deleted_at IS NULL AND status = 'ready'
                  AND sha256 IS NOT NULL;
            """
        )

        cls._rebuild_fts_indexes(connection)

        rows = connection.execute(
            """
            SELECT id, embedding_json
            FROM content_chunks
            WHERE embedding_json IS NOT NULL
              AND embedding_provider IS NULL
            """
        ).fetchall()
        for row in rows:
            dimensions = None
            try:
                value = json.loads(row["embedding_json"])
                if isinstance(value, list):
                    dimensions = len(value)
            except (TypeError, json.JSONDecodeError):
                pass
            connection.execute(
                """
                UPDATE content_chunks
                SET embedding_provider = 'legacy',
                    embedding_model = 'unknown',
                    embedding_dimensions = ?, index_version = 1
                WHERE id = ?
                """,
                (dimensions, row["id"]),
            )
        connection.execute(
            """
            INSERT INTO schema_migrations(version, name, applied_at)
            VALUES (2, 'controlled-dialogue-and-retrieval', ?)
            """,
            (utc_now(),),
        )

    @classmethod
    def _apply_chat_scope_migration(cls, connection: sqlite3.Connection) -> None:
        """Move legacy group-origin records from the sender to the chat scope."""
        cls._add_column_if_missing(
            connection,
            "users",
            "scope_type",
            "TEXT NOT NULL DEFAULT 'user'",
        )
        connection.execute(
            """
            UPDATE users
            SET scope_type = CASE
                WHEN user_id LIKE 'C%' THEN 'group'
                WHEN user_id LIKE 'R%' THEN 'room'
                ELSE 'user'
            END
            """
        )
        applied = connection.execute(
            "SELECT 1 FROM schema_migrations WHERE version = 3"
        ).fetchone()
        if applied is not None:
            return

        mappings: dict[str, str] = {}
        for row in connection.execute("SELECT payload_json FROM jobs"):
            try:
                event = (json.loads(row["payload_json"]).get("event") or {})
            except (TypeError, json.JSONDecodeError):
                continue
            source = event.get("source") or {}
            message = event.get("message") or {}
            source_type = str(source.get("type") or "")
            if source_type == "group":
                scope_id = str(source.get("groupId") or "")
            elif source_type == "room":
                scope_id = str(source.get("roomId") or "")
            else:
                continue
            message_id = str(message.get("id") or "")
            if scope_id and message_id:
                mappings[message_id] = scope_id

        for message_id, scope_id in mappings.items():
            cls._upsert_user(connection, scope_id)
            cls._move_legacy_message_scope(connection, message_id, scope_id)

        connection.execute(
            """
            INSERT INTO schema_migrations(version, name, applied_at)
            VALUES (3, 'conversation-scoped-data', ?)
            """,
            (utc_now(),),
        )

    @classmethod
    def _apply_group_context_migration(cls, connection: sqlite3.Connection) -> None:
        """Add conversation-local member, quoted-message and reminder targets."""
        applied = connection.execute(
            "SELECT 1 FROM schema_migrations WHERE version = 4"
        ).fetchone()
        if applied is not None:
            return

        cls._add_column_if_missing(connection, "reminders", "target_user_id", "TEXT")
        cls._add_column_if_missing(
            connection,
            "reminders",
            "target_display_name",
            "TEXT",
        )
        cls._add_column_if_missing(connection, "reminders", "target_name", "TEXT")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS chat_members (
                scope_id TEXT NOT NULL,
                member_user_id TEXT NOT NULL,
                display_name TEXT NOT NULL,
                normalized_name TEXT NOT NULL,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                PRIMARY KEY(scope_id, member_user_id)
            );

            CREATE INDEX IF NOT EXISTS idx_chat_members_name
                ON chat_members(scope_id, normalized_name);

            CREATE TABLE IF NOT EXISTS pending_chat_messages (
                line_message_id TEXT PRIMARY KEY,
                scope_id TEXT NOT NULL,
                sender_user_id TEXT NOT NULL,
                webhook_event_id TEXT,
                message_type TEXT NOT NULL,
                text_content TEXT NOT NULL DEFAULT '',
                file_name TEXT,
                file_size INTEGER,
                mime_type TEXT,
                cached_path TEXT,
                payload_json TEXT NOT NULL DEFAULT '{}',
                received_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                consumed_at TEXT,
                error_message TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_pending_chat_recent
                ON pending_chat_messages(
                    scope_id, sender_user_id, received_at DESC
                );
            CREATE INDEX IF NOT EXISTS idx_pending_chat_expiry
                ON pending_chat_messages(expires_at);

            CREATE TABLE IF NOT EXISTS pending_chat_actions (
                scope_id TEXT NOT NULL,
                sender_user_id TEXT NOT NULL,
                action TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                PRIMARY KEY(scope_id, sender_user_id)
            );

            CREATE INDEX IF NOT EXISTS idx_pending_chat_actions_expiry
                ON pending_chat_actions(expires_at);
            """
        )
        now = utc_now()
        note_rows = connection.execute(
            """
            SELECT n.id, n.user_id, n.original_text, n.extracted_text,
                   n.summary, n.tags_json,
                   MIN(c.id) AS first_chunk_id,
                   GROUP_CONCAT(c.content, char(10)) AS indexed_content
            FROM notes n
            LEFT JOIN content_chunks c ON c.note_id = n.id
            WHERE n.deleted_at IS NULL AND n.status = 'ready'
            GROUP BY n.id
            """
        ).fetchall()
        for note in note_rows:
            indexed = str(note["indexed_content"] or "")
            missing_parts = [
                str(note[field] or "").strip()
                for field in ("original_text", "extracted_text", "summary", "tags_json")
                if str(note[field] or "").strip()
                and str(note[field] or "").strip() not in indexed
            ]
            if not missing_parts:
                continue
            addition = "\n".join(missing_parts)
            if note["first_chunk_id"] is None:
                connection.execute(
                    """
                    INSERT INTO content_chunks(
                        note_id, user_id, ordinal, content, index_version,
                        created_at, updated_at
                    ) VALUES (?, ?, 0, ?, 1, ?, ?)
                    """,
                    (note["id"], note["user_id"], addition, now, now),
                )
            else:
                connection.execute(
                    """
                    UPDATE content_chunks
                    SET content = content || char(10) || ?,
                        embedding_json = NULL,
                        embedding_provider = NULL,
                        embedding_model = NULL,
                        embedding_dimensions = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (addition, now, note["first_chunk_id"]),
                )
        cls._rebuild_fts_indexes(connection)
        connection.execute(
            """
            INSERT INTO schema_migrations(version, name, applied_at)
            VALUES (4, 'group-context-members-and-mentions', ?)
            """,
            (utc_now(),),
        )

    @classmethod
    def _apply_learning_memory_migration(
        cls,
        connection: sqlite3.Connection,
    ) -> None:
        """Add scoped, evidence-backed and reversible learned memories."""
        applied = connection.execute(
            "SELECT 1 FROM schema_migrations WHERE version = 5"
        ).fetchone()
        if applied is not None:
            return
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS learned_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                kind TEXT NOT NULL CHECK(
                    kind IN ('preference', 'alias', 'fact', 'artifact_feedback')
                ),
                memory_key TEXT NOT NULL,
                normalized_key TEXT NOT NULL,
                memory_value TEXT NOT NULL DEFAULT '',
                evidence_text TEXT NOT NULL,
                target_note_id INTEGER,
                confidence REAL NOT NULL DEFAULT 0.8,
                reinforcement_count INTEGER NOT NULL DEFAULT 1,
                rejection_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'retracted')),
                source_message_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_used_at TEXT,
                FOREIGN KEY(user_id) REFERENCES users(user_id),
                FOREIGN KEY(target_note_id) REFERENCES notes(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_learned_memories_scope
                ON learned_memories(user_id, status, kind, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_learned_memories_note
                ON learned_memories(user_id, target_note_id, status)
                WHERE target_note_id IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS idx_learned_memories_identity
                ON learned_memories(
                    user_id, kind, normalized_key, COALESCE(target_note_id, -1)
                );
            """
        )
        connection.execute(
            """
            INSERT INTO schema_migrations(version, name, applied_at)
            VALUES (5, 'scoped-learning-memory', ?)
            """,
            (utc_now(),),
        )

    @classmethod
    def _apply_reminder_delivery_state_migration(
        cls,
        connection: sqlite3.Connection,
    ) -> None:
        """Give the compatibility outbox the production delivery state contract."""

        applied = connection.execute(
            "SELECT 1 FROM schema_migrations WHERE version = 6"
        ).fetchone()
        if applied is not None:
            return
        cls._add_column_if_missing(
            connection,
            "delivery_outbox",
            "first_attempt_at",
            "TEXT",
        )
        cls._add_column_if_missing(
            connection,
            "delivery_outbox",
            "last_attempt_at",
            "TEXT",
        )
        cls._add_column_if_missing(
            connection,
            "delivery_outbox",
            "accepted_at",
            "TEXT",
        )
        connection.execute(
            "UPDATE reminders SET status = 'scheduled' WHERE status = 'pending'"
        )
        connection.execute(
            "UPDATE delivery_outbox SET status = 'scheduled' WHERE status = 'pending'"
        )
        connection.execute(
            """
            INSERT INTO schema_migrations(version, name, applied_at)
            VALUES (6, 'reminder-delivery-state-machine', ?)
            """,
            (utc_now(),),
        )

    @classmethod
    def _apply_retrieval_query_audit_migration(
        cls,
        connection: sqlite3.Connection,
    ) -> None:
        """Preserve original and rewritten search queries for retrieval audit."""

        applied = connection.execute(
            "SELECT 1 FROM schema_migrations WHERE version = 7"
        ).fetchone()
        if applied is not None:
            return
        cls._add_column_if_missing(connection, "retrieval_runs", "original_query", "TEXT")
        cls._add_column_if_missing(connection, "retrieval_runs", "rewritten_query", "TEXT")
        connection.execute(
            "UPDATE retrieval_runs SET original_query = query WHERE original_query IS NULL"
        )
        connection.execute(
            """
            INSERT INTO schema_migrations(version, name, applied_at)
            VALUES (7, 'retrieval-original-and-rewritten-query-audit', ?)
            """,
            (utc_now(),),
        )

    @classmethod
    def _apply_retrieval_ranking_audit_migration(
        cls,
        connection: sqlite3.Connection,
    ) -> None:
        """Persist the source plan and post-rerank ranking signals for audit."""

        applied = connection.execute(
            "SELECT 1 FROM schema_migrations WHERE version = 8"
        ).fetchone()
        if applied is not None:
            return
        cls._add_column_if_missing(
            connection,
            "retrieval_runs",
            "source_kinds_json",
            "TEXT NOT NULL DEFAULT '[]'",
        )
        for column in (
            "freshness_bonus",
            "importance_bonus",
            "temporal_match_bonus",
            "stale_penalty",
            "conflict_penalty",
            "superseded_penalty",
            "final_score",
        ):
            cls._add_column_if_missing(connection, "retrieval_candidates", column, "REAL")
        connection.execute(
            """
            INSERT INTO schema_migrations(version, name, applied_at)
            VALUES (8, 'retrieval-source-and-ranking-audit', ?)
            """,
            (utc_now(),),
        )

    @classmethod
    def _move_legacy_message_scope(
        cls,
        connection: sqlite3.Connection,
        message_id: str,
        scope_id: str,
    ) -> None:
        note_rows = connection.execute(
            "SELECT id, user_id FROM notes WHERE line_message_id = ?",
            (message_id,),
        ).fetchall()
        reminder_rows = connection.execute(
            "SELECT id, user_id FROM reminders WHERE source_line_message_id = ?",
            (message_id,),
        ).fetchall()
        proposal_rows = connection.execute(
            "SELECT id, user_id FROM tool_proposals WHERE source_message_id = ?",
            (message_id,),
        ).fetchall()

        owners = {
            str(row["user_id"])
            for row in (*note_rows, *reminder_rows, *proposal_rows)
            if str(row["user_id"]) != scope_id
        }
        owners.update(
            str(row["user_id"])
            for table in ("conversation_turns", "conversation_events")
            for row in connection.execute(
                f"SELECT DISTINCT user_id FROM {table} WHERE source_message_id = ?",
                (message_id,),
            )
            if str(row["user_id"]) != scope_id
        )

        for owner_id in owners:
            cls._move_conversation_window(
                connection,
                "conversation_turns",
                owner_id,
                message_id,
                scope_id,
            )
            cls._move_conversation_window(
                connection,
                "conversation_events",
                owner_id,
                message_id,
                scope_id,
            )
            connection.execute(
                "DELETE FROM conversation_sessions WHERE user_id = ?",
                (owner_id,),
            )

        connection.execute(
            """
            UPDATE OR REPLACE response_receipts
            SET user_id = ?
            WHERE source_message_id = ? AND user_id != ?
            """,
            (scope_id, message_id, scope_id),
        )
        connection.execute(
            """
            UPDATE OR REPLACE assistant_tasks
            SET user_id = ?
            WHERE source_line_message_id = ? AND user_id != ?
            """,
            (scope_id, message_id, scope_id),
        )

        for row in note_rows:
            note_id = int(row["id"])
            old_owner = str(row["user_id"])
            if old_owner == scope_id:
                continue
            temporal_ids = [
                int(item["id"])
                for item in connection.execute(
                    "SELECT id FROM temporal_items WHERE note_id = ?",
                    (note_id,),
                )
            ]
            for table in ("note_assets", "content_chunks", "storage_deletions"):
                connection.execute(
                    f"UPDATE {table} SET user_id = ? WHERE note_id = ?",
                    (scope_id, note_id),
                )
            connection.execute(
                "UPDATE temporal_items SET user_id = ? WHERE note_id = ?",
                (scope_id, note_id),
            )
            connection.execute(
                "UPDATE OR REPLACE pending_actions SET user_id = ? WHERE note_id = ?",
                (scope_id, note_id),
            )
            connection.execute(
                "UPDATE OR REPLACE dialogue_references SET user_id = ? WHERE note_id = ?",
                (scope_id, note_id),
            )
            for temporal_id in temporal_ids:
                connection.execute(
                    """
                    UPDATE OR REPLACE dialogue_references
                    SET user_id = ? WHERE temporal_item_id = ?
                    """,
                    (scope_id, temporal_id),
                )
                connection.execute(
                    """
                    UPDATE operation_log SET user_id = ?
                    WHERE target_kind IN ('task', 'event', 'temporal_item')
                      AND target_id = ?
                    """,
                    (scope_id, str(temporal_id)),
                )
            connection.execute(
                """
                UPDATE operation_log SET user_id = ?
                WHERE target_kind IN ('note', 'link', 'image', 'file')
                  AND target_id = ?
                """,
                (scope_id, str(note_id)),
            )
            connection.execute(
                "UPDATE notes SET user_id = ? WHERE id = ?",
                (scope_id, note_id),
            )
            cls._move_matching_contexts(
                connection,
                old_owner,
                scope_id,
                note_ids={note_id},
                temporal_item_ids=set(temporal_ids),
            )

        for row in reminder_rows:
            reminder_id = int(row["id"])
            old_owner = str(row["user_id"])
            if old_owner == scope_id:
                continue
            connection.execute(
                "UPDATE delivery_outbox SET user_id = ? WHERE reminder_id = ?",
                (scope_id, reminder_id),
            )
            connection.execute(
                """
                UPDATE OR REPLACE dialogue_references
                SET user_id = ? WHERE reminder_id = ?
                """,
                (scope_id, reminder_id),
            )
            connection.execute(
                """
                UPDATE operation_log SET user_id = ?
                WHERE target_kind = 'reminder' AND target_id = ?
                """,
                (scope_id, str(reminder_id)),
            )
            connection.execute(
                "UPDATE reminders SET user_id = ? WHERE id = ?",
                (scope_id, reminder_id),
            )
            cls._move_matching_contexts(
                connection,
                old_owner,
                scope_id,
                reminder_ids={reminder_id},
            )

        for row in proposal_rows:
            proposal_id = int(row["id"])
            connection.execute(
                "UPDATE tool_executions SET user_id = ? WHERE proposal_id = ?",
                (scope_id, proposal_id),
            )
            connection.execute(
                "UPDATE tool_proposals SET user_id = ? WHERE id = ?",
                (scope_id, proposal_id),
            )

    @staticmethod
    def _move_conversation_window(
        connection: sqlite3.Connection,
        table: str,
        owner_id: str,
        message_id: str,
        scope_id: str,
    ) -> None:
        start = connection.execute(
            f"""
            SELECT id FROM {table}
            WHERE user_id = ? AND role = 'user' AND source_message_id = ?
            ORDER BY id LIMIT 1
            """,
            (owner_id, message_id),
        ).fetchone()
        if start is None:
            return
        next_user = connection.execute(
            f"""
            SELECT MIN(id) AS id FROM {table}
            WHERE user_id = ? AND role = 'user' AND id > ?
            """,
            (owner_id, int(start["id"])),
        ).fetchone()
        end_id = next_user["id"] if next_user is not None else None
        if end_id is None:
            connection.execute(
                f"UPDATE OR REPLACE {table} SET user_id = ? WHERE user_id = ? AND id >= ?",
                (scope_id, owner_id, int(start["id"])),
            )
        else:
            connection.execute(
                f"""
                UPDATE OR REPLACE {table} SET user_id = ?
                WHERE user_id = ? AND id >= ? AND id < ?
                """,
                (scope_id, owner_id, int(start["id"]), int(end_id)),
            )

    @staticmethod
    def _move_matching_contexts(
        connection: sqlite3.Connection,
        owner_id: str,
        scope_id: str,
        *,
        note_ids: set[int] | None = None,
        reminder_ids: set[int] | None = None,
        temporal_item_ids: set[int] | None = None,
    ) -> None:
        note_ids = note_ids or set()
        reminder_ids = reminder_ids or set()
        temporal_item_ids = temporal_item_ids or set()
        rows = connection.execute(
            "SELECT * FROM conversation_contexts WHERE user_id = ?",
            (owner_id,),
        ).fetchall()
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            matches = (
                payload.get("note_id") in note_ids
                or payload.get("reminder_id") in reminder_ids
                or payload.get("temporal_item_id") in temporal_item_ids
            )
            if not matches:
                continue
            connection.execute(
                """
                INSERT INTO conversation_contexts(
                    user_id, context_key, payload_json, updated_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, context_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    scope_id,
                    row["context_key"],
                    row["payload_json"],
                    row["updated_at"],
                ),
            )
            connection.execute(
                """
                DELETE FROM conversation_contexts
                WHERE user_id = ? AND context_key = ?
                """,
                (owner_id, row["context_key"]),
            )

    @staticmethod
    def _backfill_embedding_metadata(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            """
            SELECT id, embedding_json, embedding_provider,
                   embedding_model, embedding_dimensions
            FROM content_chunks
            WHERE embedding_json IS NOT NULL
              AND (
                embedding_provider IS NULL OR embedding_model IS NULL
                OR embedding_dimensions IS NULL
              )
            """
        ).fetchall()
        for row in rows:
            dimensions = row["embedding_dimensions"]
            if dimensions is None:
                try:
                    value = json.loads(row["embedding_json"])
                    if isinstance(value, list):
                        dimensions = len(value)
                except (TypeError, json.JSONDecodeError):
                    pass
            connection.execute(
                """
                UPDATE content_chunks
                SET embedding_provider = COALESCE(embedding_provider, 'legacy'),
                    embedding_model = COALESCE(embedding_model, 'unknown'),
                    embedding_dimensions = ?
                WHERE id = ?
                """,
                (dimensions, row["id"]),
            )

    @staticmethod
    def _rebuild_fts_indexes(connection: sqlite3.Connection) -> None:
        connection.execute("DELETE FROM notes_fts")
        notes = connection.execute(
            """
            SELECT * FROM notes
            WHERE deleted_at IS NULL AND status = 'ready'
            """
        ).fetchall()
        for note in notes:
            try:
                tags = " ".join(json.loads(note["tags_json"] or "[]"))
            except (TypeError, json.JSONDecodeError):
                tags = str(note["tags_json"] or "")
            content = "\n".join(
                str(value)
                for value in (
                    note["original_text"],
                    note["extracted_text"],
                    note["summary"],
                    tags,
                    canonical_file_metadata(note["file_name"] or ""),
                )
                if value
            )
            connection.execute(
                "INSERT INTO notes_fts(note_id, content) VALUES (?, ?)",
                (int(note["id"]), prepare_fts_text(content)),
            )

        connection.execute("DELETE FROM content_chunks_fts")
        chunks = connection.execute(
            """
            SELECT c.id, c.content
            FROM content_chunks c
            JOIN notes n ON n.id = c.note_id
            WHERE n.deleted_at IS NULL AND n.status = 'ready'
            """
        ).fetchall()
        for chunk in chunks:
            connection.execute(
                "INSERT INTO content_chunks_fts(chunk_id, content) VALUES (?, ?)",
                (int(chunk["id"]), prepare_fts_text(str(chunk["content"]))),
            )

    def enqueue_event(self, event_id: str, payload: dict[str, Any]) -> bool:
        now = utc_now()
        with self._lock, self._connect() as connection:
            try:
                connection.execute(
                    "INSERT INTO webhook_events(event_id, received_at) VALUES (?, ?)",
                    (event_id, now),
                )
                connection.execute(
                    """
                    INSERT INTO jobs(
                        event_id, payload_json, status, attempts, available_at,
                        created_at, updated_at
                    ) VALUES (?, ?, 'pending', 0, ?, ?, ?)
                    """,
                    (event_id, json.dumps(payload, ensure_ascii=False), now, now, now),
                )
            except sqlite3.IntegrityError:
                return False
        return True

    def claim_next_job(self, max_attempts: int) -> dict[str, Any] | None:
        now = utc_now()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'pending' AND available_at <= ? AND attempts < ?
                ORDER BY id
                LIMIT 1
                """,
                (now, max_attempts),
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            connection.execute(
                """
                UPDATE jobs
                SET status = 'processing', attempts = attempts + 1, updated_at = ?
                WHERE id = ?
                """,
                (now, row["id"]),
            )
            connection.commit()
            result = dict(row)
            result["attempts"] += 1
            result["payload"] = json.loads(result.pop("payload_json"))
            return result

    def renew_job_lease(
        self, job_id: int, current_lease_until: Any, *, lease_seconds: int = 120
    ) -> None:
        """SQLite compatibility hook; there is no lease-based reap/reclaim here
        (a single process holds `self._lock` for the whole claim), so there is
        nothing to renew."""

        del job_id, current_lease_until, lease_seconds
        return None

    def complete_job(self, job_id: int, *, lease_until: Any | None = None) -> None:
        del lease_until
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'done', updated_at = ? WHERE id = ?",
                (utc_now(), job_id),
            )

    def fail_job(
        self,
        job_id: int,
        attempts: int,
        error: str,
        max_attempts: int,
        *,
        lease_until: Any | None = None,
    ) -> None:
        del lease_until
        now = datetime.now(UTC)
        terminal = attempts >= max_attempts
        available = now + timedelta(seconds=min(300, 2 ** min(attempts, 8)))
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, available_at = ?, last_error = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    "failed" if terminal else "pending",
                    available.isoformat(),
                    error[:2000],
                    now.isoformat(),
                    job_id,
                ),
            )

    def create_note(
        self,
        *,
        user_id: str,
        kind: str,
        webhook_event_id: str | None,
        line_message_id: str | None,
        original_text: str = "",
        file_name: str | None = None,
        file_size: int | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            try:
                cursor = connection.execute(
                    """
                    INSERT INTO notes(
                        user_id, kind, webhook_event_id, line_message_id, original_text,
                        file_name, file_size, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        kind,
                        webhook_event_id,
                        line_message_id,
                        original_text,
                        file_name,
                        file_size,
                        now,
                        now,
                    ),
                )
                note_id = int(cursor.lastrowid)
            except sqlite3.IntegrityError:
                row = connection.execute(
                    "SELECT * FROM notes WHERE line_message_id = ? AND user_id = ?",
                    (line_message_id, user_id),
                ).fetchone()
                if row is None:
                    raise
                return dict(row)
        return self.get_note(note_id, user_id, include_deleted=True)

    def update_note(
        self,
        note_id: int,
        user_id: str,
        **fields: Any,
    ) -> dict[str, Any]:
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
        invalid = set(fields) - allowed
        if invalid:
            raise ValueError(f"Unsupported note fields: {sorted(invalid)}")
        fields["updated_at"] = utc_now()
        search_fields = {
            "original_text",
            "extracted_text",
            "summary",
            "tags_json",
            "file_name",
            "mime_type",
            "embedding_json",
        }
        refresh_search_chunks = bool(search_fields.intersection(fields))
        assignments = ", ".join(f"{key} = ?" for key in fields)
        values = [fields[key] for key in fields]
        with self._lock, self._connect() as connection:
            connection.execute(
                f"UPDATE notes SET {assignments} WHERE id = ? AND user_id = ?",
                (*values, note_id, user_id),
            )
            if refresh_search_chunks:
                self._delete_content_chunks(connection, note_id)
            self._refresh_fts(connection, note_id)
            self._refresh_asset(connection, note_id)
            self._ensure_default_chunk(connection, note_id)
        note = self.get_note(note_id, user_id, include_deleted=True)
        if note is None:
            raise ValueError("Cannot update a missing, deleted, or foreign note")
        return note

    @staticmethod
    def _delete_content_chunks(
        connection: sqlite3.Connection,
        note_id: int,
    ) -> None:
        chunk_ids = connection.execute(
            "SELECT id FROM content_chunks WHERE note_id = ?",
            (note_id,),
        ).fetchall()
        for chunk in chunk_ids:
            connection.execute(
                "DELETE FROM content_chunks_fts WHERE chunk_id = ?",
                (chunk["id"],),
            )
        connection.execute("DELETE FROM content_chunks WHERE note_id = ?", (note_id,))

    @staticmethod
    def _embedding_size(embedding_json: str | None) -> int | None:
        if not embedding_json:
            return None
        try:
            value = json.loads(embedding_json)
        except (TypeError, json.JSONDecodeError):
            return None
        return len(value) if isinstance(value, list) else None

    def _refresh_asset(self, connection: sqlite3.Connection, note_id: int) -> None:
        row = connection.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if row is None or not any(
            row[key]
            for key in (
                "telegram_message_id",
                "telegram_file_id",
                "file_name",
                "mime_type",
                "sha256",
            )
        ):
            return
        self._upsert_user(connection, row["user_id"])
        now = utc_now()
        connection.execute(
            """
            INSERT INTO note_assets(
                note_id, user_id, storage_chat_id, storage_message_id,
                storage_file_id, file_name, mime_type, file_size, sha256,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(note_id) DO UPDATE SET
                storage_chat_id = excluded.storage_chat_id,
                storage_message_id = excluded.storage_message_id,
                storage_file_id = excluded.storage_file_id,
                file_name = excluded.file_name,
                mime_type = excluded.mime_type,
                file_size = excluded.file_size,
                sha256 = excluded.sha256,
                updated_at = excluded.updated_at
            """,
            (
                note_id,
                row["user_id"],
                row["telegram_chat_id"],
                row["telegram_message_id"],
                row["telegram_file_id"],
                row["file_name"],
                row["mime_type"],
                row["file_size"],
                row["sha256"],
                row["created_at"],
                now,
            ),
        )

    def _ensure_default_chunk(
        self,
        connection: sqlite3.Connection,
        note_id: int,
    ) -> None:
        exists = connection.execute(
            "SELECT 1 FROM content_chunks WHERE note_id = ? LIMIT 1",
            (note_id,),
        ).fetchone()
        if exists:
            return
        row = connection.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if row is None or row["deleted_at"] or row["status"] != "ready":
            return
        tags = " ".join(json.loads(row["tags_json"] or "[]"))
        content = "\n".join(
            str(value)
            for value in (
                row["original_text"],
                row["extracted_text"],
                row["summary"],
                tags,
                canonical_file_metadata(row["file_name"] or ""),
            )
            if value
        ).strip()
        if not content:
            return
        cursor = connection.execute(
            """
            INSERT INTO content_chunks(
                note_id, user_id, ordinal, content, embedding_json,
                embedding_provider, embedding_model, embedding_dimensions,
                index_version, created_at, updated_at
            ) VALUES (?, ?, 0, ?, ?, 'legacy', 'unknown', ?, 1, ?, ?)
            """,
            (
                note_id,
                row["user_id"],
                content,
                row["embedding_json"],
                self._embedding_size(row["embedding_json"]),
                row["created_at"],
                row["updated_at"],
            ),
        )
        connection.execute(
            "INSERT INTO content_chunks_fts(chunk_id, content) VALUES (?, ?)",
            (int(cursor.lastrowid), prepare_fts_text(content)),
        )

    def _refresh_fts(self, connection: sqlite3.Connection, note_id: int) -> None:
        row = connection.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        connection.execute("DELETE FROM notes_fts WHERE note_id = ?", (note_id,))
        if row is None or row["deleted_at"]:
            return
        tags = " ".join(json.loads(row["tags_json"] or "[]"))
        content = "\n".join(
            value
            for value in (
                row["original_text"],
                row["extracted_text"],
                row["summary"],
                tags,
                canonical_file_metadata(row["file_name"] or ""),
            )
            if value
        )
        connection.execute(
            "INSERT INTO notes_fts(note_id, content) VALUES (?, ?)",
            (note_id, prepare_fts_text(content)),
        )

    def get_note(
        self,
        note_id: int,
        user_id: str,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        query = "SELECT * FROM notes WHERE id = ? AND user_id = ?"
        if not include_deleted:
            query += " AND deleted_at IS NULL"
        with self._lock, self._connect() as connection:
            row = connection.execute(query, (note_id, user_id)).fetchone()
            return dict(row) if row else None

    def get_note_for_user(self, note_id: int, user_id: str) -> dict[str, Any] | None:
        return self.get_note(note_id, user_id)

    def record_outbound_note_message(
        self, scope_id: str, line_message_id: str, note_id: int
    ) -> None:
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, scope_id)
            connection.execute(
                """
                INSERT INTO outbound_note_messages(line_message_id, scope_id, note_id, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(line_message_id) DO UPDATE SET
                    scope_id = excluded.scope_id,
                    note_id = excluded.note_id,
                    created_at = excluded.created_at
                """,
                (line_message_id, scope_id, note_id, now),
            )

    def get_outbound_note_message(
        self, scope_id: str, line_message_id: str
    ) -> int | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT note_id FROM outbound_note_messages
                WHERE scope_id = ? AND line_message_id = ?
                """,
                (scope_id, line_message_id),
            ).fetchone()
            return int(row["note_id"]) if row else None

    def record_outbound_reminder_message(
        self, scope_id: str, line_message_id: str, reminder_id: int
    ) -> None:
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, scope_id)
            connection.execute(
                """
                INSERT INTO outbound_reminder_messages(
                    line_message_id, scope_id, reminder_id, created_at
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(line_message_id) DO UPDATE SET
                    scope_id = excluded.scope_id,
                    reminder_id = excluded.reminder_id,
                    created_at = excluded.created_at
                """,
                (line_message_id, scope_id, reminder_id, now),
            )

    def get_outbound_reminder_message(
        self, scope_id: str, line_message_id: str
    ) -> int | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT reminder_id FROM outbound_reminder_messages
                WHERE scope_id = ? AND line_message_id = ?
                """,
                (scope_id, line_message_id),
            ).fetchone()
            return int(row["reminder_id"]) if row else None

    def get_note_by_line_message(
        self,
        line_message_id: str,
        user_id: str,
    ) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM notes WHERE line_message_id = ? AND user_id = ?",
                (line_message_id, user_id),
            ).fetchone()
            return dict(row) if row else None

    def get_conversation_turn_by_source_message_id(
        self,
        user_id: str,
        source_message_id: str,
    ) -> dict[str, Any] | None:
        """Return a prior user turn addressed by a LINE message id."""

        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT role, content, source_message_id, created_at
                FROM conversation_turns
                WHERE user_id = ? AND role = 'user' AND source_message_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (user_id, source_message_id),
            ).fetchone()
            return dict(row) if row else None

    def find_duplicate(self, user_id: str, sha256: str, exclude_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM notes
                WHERE user_id = ? AND sha256 = ? AND id != ?
                  AND deleted_at IS NULL AND status = 'ready'
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (user_id, sha256, exclude_id),
            ).fetchone()
            return dict(row) if row else None

    def recent_notes(self, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM notes
                WHERE user_id = ? AND deleted_at IS NULL AND status = 'ready'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]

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
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            note = connection.execute(
                """
                SELECT id FROM notes
                WHERE id = ? AND user_id = ? AND deleted_at IS NULL
                """,
                (note_id, user_id),
            ).fetchone()
            if note is None:
                raise ValueError("Cannot index a missing, deleted, or foreign note")
            self._delete_content_chunks(connection, note_id)
            for ordinal, (content, embedding) in enumerate(chunks):
                # Match PostgreSQL's per-row provider/model decision (see the
                # matching comment in postgres_database.py): a caller that
                # passes embedding_provider/model at the function level while
                # some rows in this same batch have no embedding must not
                # apply that provider/model to those rows anyway. SQLite has
                # no equivalent CHECK constraint to catch this, but the same
                # inconsistent bookkeeping (provider recorded with no actual
                # embedding present) is still wrong here.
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
                cursor = connection.execute(
                    """
                    INSERT INTO content_chunks(
                        note_id, user_id, ordinal, content, embedding_json,
                        embedding_provider, embedding_model, embedding_dimensions,
                        index_version, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        note_id,
                        user_id,
                        ordinal,
                        content,
                        json.dumps(embedding) if embedding else None,
                        provider,
                        model,
                        dimensions,
                        index_version,
                        now,
                        now,
                    ),
                )
                connection.execute(
                    "INSERT INTO content_chunks_fts(chunk_id, content) VALUES (?, ?)",
                    (int(cursor.lastrowid), prepare_fts_text(content)),
                )

    @staticmethod
    def _search_constraints(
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
                kind_clauses.append("(n.kind = 'image' OR n.mime_type LIKE 'image/%')")
            if "file" in requested:
                kind_clauses.append(
                    "(n.kind IN ('file', 'audio', 'video') "
                    "AND COALESCE(n.mime_type, '') NOT LIKE 'image/%')"
                )
            if "link" in requested:
                kind_clauses.append("n.kind = 'link'")
            if "note" in requested:
                kind_clauses.append("n.kind = 'text'")
            clauses.append(
                f"({' OR '.join(kind_clauses)})" if kind_clauses else "0 = 1"
            )
        for column, value in (
            ("embedding_provider", embedding_provider),
            ("embedding_model", embedding_model),
            ("embedding_dimensions", embedding_dimensions),
            ("index_version", index_version),
        ):
            if value is not None:
                clauses.append(f"c.{column} = ?")
                parameters.append(value)
        return clauses, parameters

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
        extra_clauses, extra_parameters = self._search_constraints(
            target_kinds,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            index_version=index_version,
        )
        where_suffix = "".join(f" AND {clause}" for clause in extra_clauses)
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT c.id AS chunk_id, c.note_id, c.ordinal,
                       c.content AS chunk_content,
                       c.embedding_json AS chunk_embedding_json,
                       c.embedding_provider AS chunk_embedding_provider,
                       c.embedding_model AS chunk_embedding_model,
                       c.embedding_dimensions AS chunk_embedding_dimensions,
                       c.index_version AS chunk_index_version,
                       n.*
                FROM content_chunks c
                JOIN notes n ON n.id = c.note_id
                WHERE c.user_id = ? AND n.deleted_at IS NULL
                  AND n.status = 'ready'
                  {where_suffix}
                ORDER BY n.created_at DESC, c.ordinal
                LIMIT ?
                """,
                (user_id, *extra_parameters, limit),
            ).fetchall()
            return [dict(row) for row in rows]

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
        extra_clauses, extra_parameters = self._search_constraints(
            target_kinds,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            index_version=index_version,
        )
        where_suffix = "".join(f" AND {clause}" for clause in extra_clauses)
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT c.id AS chunk_id, c.note_id, c.ordinal,
                       c.content AS chunk_content,
                       c.embedding_json AS chunk_embedding_json,
                       c.embedding_provider AS chunk_embedding_provider,
                       c.embedding_model AS chunk_embedding_model,
                       c.embedding_dimensions AS chunk_embedding_dimensions,
                       c.index_version AS chunk_index_version,
                       bm25(content_chunks_fts) AS fts_rank,
                       n.*
                FROM content_chunks_fts
                JOIN content_chunks c ON c.id = content_chunks_fts.chunk_id
                JOIN notes n ON n.id = c.note_id
                WHERE content_chunks_fts MATCH ?
                  AND c.user_id = ? AND n.deleted_at IS NULL
                  AND n.status = 'ready'
                  {where_suffix}
                ORDER BY fts_rank
                LIMIT ?
                """,
                (match_query, user_id, *extra_parameters, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def list_active_notes(self, user_id: str) -> list[dict[str, Any]]:
        # r169: newest first, as PostgreSQL gives them.
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM notes WHERE user_id = ? AND deleted_at IS NULL "
                "ORDER BY created_at DESC, id DESC",
                (user_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def list_user_ids(self) -> list[str]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT user_id FROM users ORDER BY created_at, user_id"
            ).fetchall()
            return [str(row["user_id"]) for row in rows]

    def requeue_refused_storage_deletions(self) -> int:
        """r167: the originals Telegram refused to delete (over 48 hours old)
        failed for good; delete_message overwrites those now, so they are
        queued again. Once: a later failure says something else."""

        now = utc_now()
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE storage_deletions
                SET status = 'pending', attempts = 0, available_at = ?, lease_until = NULL,
                    last_error = NULL, updated_at = ?
                WHERE status = 'failed' AND lower(last_error) LIKE ?
                """,
                (now, now, "%can't be deleted%"),
            )
            connection.commit()
            return max(cursor.rowcount, 0)

    def scope_storage_message_ids(self, user_id: str) -> list[int]:
        """r167: the Telegram store messages of every note of the chat, deleted
        ones too (their originals may still be waiting to be removed)."""

        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT telegram_message_id FROM notes "
                "WHERE user_id = ? AND telegram_message_id IS NOT NULL",
                (user_id,),
            ).fetchall()
            return [int(row["telegram_message_id"]) for row in rows]

    def purge_scope(self, user_id: str) -> dict[str, int]:
        """r167: every row of one chat, table by table, in one transaction
        (app/data_deletion.py). A table a foreign key holds back is tried
        again after the others; the identity row (users) stays."""

        from app.data_deletion import SQLITE_PURGE

        counts: dict[str, int] = {}
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                left = list(SQLITE_PURGE)
                while left:
                    progress = False
                    for table, where in list(left):
                        connection.execute("SAVEPOINT purge_step")
                        try:
                            cursor = connection.execute(
                                f"DELETE FROM {table} WHERE {where}",  # noqa: S608 -- fixed names
                                (user_id,) * where.count("?"),
                            )
                        except sqlite3.IntegrityError:
                            connection.execute("ROLLBACK TO SAVEPOINT purge_step")
                            connection.execute("RELEASE SAVEPOINT purge_step")
                            continue
                        connection.execute("RELEASE SAVEPOINT purge_step")
                        counts[table] = max(cursor.rowcount, 0)
                        left.remove((table, where))
                        progress = True
                    if not progress:
                        raise RuntimeError(f"These tables could not be emptied: {left}")
                jobs = connection.execute(
                    "DELETE FROM jobs WHERE payload_json LIKE ?", (f'%"{user_id}"%',)
                )
                counts["jobs"] = max(jobs.rowcount, 0)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return counts

    def rebuild_lexical_indexes(self) -> None:
        """Rebuild every lexical index from canonical active-note data."""

        with self._lock, self._connect() as connection:
            ready_ids = connection.execute(
                """
                SELECT id FROM notes
                WHERE deleted_at IS NULL AND status = 'ready'
                ORDER BY id
                """
            ).fetchall()
            for row in ready_ids:
                self._ensure_default_chunk(connection, int(row["id"]))
            self._rebuild_fts_indexes(connection)

    def search_index_health(self) -> dict[str, Any]:
        """Return structural invariants for all active and deleted records."""

        with self._lock, self._connect() as connection:
            ready = int(
                connection.execute(
                    "SELECT COUNT(*) FROM notes WHERE deleted_at IS NULL AND status='ready'"
                ).fetchone()[0]
            )
            missing_chunks = [
                int(row["id"])
                for row in connection.execute(
                    """
                    SELECT n.id FROM notes n
                    LEFT JOIN content_chunks c ON c.note_id = n.id
                    WHERE n.deleted_at IS NULL AND n.status='ready'
                    GROUP BY n.id HAVING COUNT(c.id)=0
                    ORDER BY n.id
                    """
                ).fetchall()
            ]
            missing_note_fts = [
                int(row["id"])
                for row in connection.execute(
                    """
                    SELECT n.id FROM notes n
                    LEFT JOIN notes_fts f ON f.note_id = n.id
                    WHERE n.deleted_at IS NULL AND n.status='ready' AND f.note_id IS NULL
                    ORDER BY n.id
                    """
                ).fetchall()
            ]
            missing_chunk_fts = [
                int(row["id"])
                for row in connection.execute(
                    """
                    SELECT c.id FROM content_chunks c
                    JOIN notes n ON n.id = c.note_id
                    LEFT JOIN content_chunks_fts f ON f.chunk_id = c.id
                    WHERE n.deleted_at IS NULL AND n.status='ready' AND f.chunk_id IS NULL
                    ORDER BY c.id
                    """
                ).fetchall()
            ]
            deleted_indexed = [
                int(row["id"])
                for row in connection.execute(
                    """
                    SELECT DISTINCT n.id FROM notes n
                    LEFT JOIN notes_fts nf ON nf.note_id = n.id
                    LEFT JOIN content_chunks c ON c.note_id = n.id
                    WHERE n.deleted_at IS NOT NULL
                      AND (nf.note_id IS NOT NULL OR c.id IS NOT NULL)
                    ORDER BY n.id
                    """
                ).fetchall()
            ]
        return {
            "ready_notes": ready,
            "missing_chunk_note_ids": missing_chunks,
            "missing_note_fts_note_ids": missing_note_fts,
            "missing_chunk_fts_ids": missing_chunk_fts,
            "deleted_indexed_note_ids": deleted_indexed,
            "healthy": not any(
                (missing_chunks, missing_note_fts, missing_chunk_fts, deleted_indexed)
            ),
        }

    def soft_delete(self, note_id: int, user_id: str | None = None) -> bool:
        now = utc_now()
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT user_id, status, telegram_message_id
                FROM notes WHERE id = ? AND deleted_at IS NULL
                """,
                (note_id,),
            ).fetchone()
            if row is None or (user_id is not None and row["user_id"] != user_id):
                return False
            owner_id = str(row["user_id"])
            cursor = connection.execute(
                """
                UPDATE notes
                SET deleted_at = ?, updated_at = ?, status = 'deleted'
                WHERE id = ? AND user_id = ? AND deleted_at IS NULL
                """,
                (now, now, note_id, owner_id),
            )
            if cursor.rowcount != 1:
                return False
            if row["telegram_message_id"]:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO storage_deletions(
                        note_id, user_id, storage_message_id, status, attempts,
                        available_at, created_at, updated_at
                    ) VALUES (?, ?, ?, 'pending', 0, ?, ?, ?)
                    """,
                    (
                        note_id,
                        owner_id,
                        int(row["telegram_message_id"]),
                        now,
                        now,
                        now,
                    ),
                )
            connection.execute("DELETE FROM notes_fts WHERE note_id = ?", (note_id,))
            self._delete_content_chunks(connection, note_id)
            connection.execute(
                "DELETE FROM pending_actions WHERE note_id = ?",
                (note_id,),
            )
            connection.execute(
                "DELETE FROM dialogue_references WHERE note_id = ?",
                (note_id,),
            )
            connection.execute(
                """
                UPDATE learned_memories
                SET status = 'retracted', updated_at = ?
                WHERE user_id = ? AND target_note_id = ? AND status = 'active'
                """,
                (now, owner_id, note_id),
            )
            connection.execute(
                """
                UPDATE temporal_items
                SET status = 'deleted', deleted_at = ?, updated_at = ?
                WHERE note_id = ? AND deleted_at IS NULL
                """,
                (now, now, note_id),
            )
            self._remove_note_from_conversation_contexts(
                connection,
                owner_id,
                note_id,
                now,
            )
            connection.execute(
                """
                INSERT INTO operation_log(
                    user_id, operation, target_kind, target_id,
                    details_json, created_at
                ) VALUES (?, 'delete_note', 'note', ?, ?, ?)
                """,
                (
                    owner_id,
                    str(note_id),
                    json.dumps({"previous_status": row["status"]}, ensure_ascii=False),
                    now,
                ),
            )
            return True

    @staticmethod
    def _remove_note_from_conversation_contexts(
        connection: sqlite3.Connection,
        user_id: str,
        note_id: int,
        now: str,
    ) -> None:
        rows = connection.execute(
            """
            SELECT context_key, payload_json
            FROM conversation_contexts
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchall()
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get("note_id") == note_id:
                connection.execute(
                    """
                    DELETE FROM conversation_contexts
                    WHERE user_id = ? AND context_key = ?
                    """,
                    (user_id, row["context_key"]),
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
                connection.execute(
                    """
                    UPDATE conversation_contexts
                    SET payload_json = ?, updated_at = ?
                    WHERE user_id = ? AND context_key = ?
                    """,
                    (
                        json.dumps(payload, ensure_ascii=False),
                        now,
                        user_id,
                        row["context_key"],
                    ),
                )

    def set_note_error(self, note_id: int, user_id: str, error: str) -> None:
        self.update_note(note_id, user_id, status="error", error_message=error[:2000])

    def set_pending_cancel(self, user_id: str, note_id: int) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO pending_actions(user_id, action, note_id, created_at)
                VALUES (?, 'cancel', ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    action = excluded.action,
                    note_id = excluded.note_id,
                    created_at = excluded.created_at
                """,
                (user_id, note_id, utc_now()),
            )

    def get_pending_cancel(
        self,
        user_id: str,
        max_age_minutes: int = 60,
    ) -> dict[str, Any] | None:
        cutoff = (datetime.now(UTC) - timedelta(minutes=max_age_minutes)).isoformat()
        with self._lock, self._connect() as connection:
            connection.execute(
                "DELETE FROM pending_actions WHERE created_at < ?",
                (cutoff,),
            )
            row = connection.execute(
                """
                SELECT * FROM pending_actions
                WHERE user_id = ? AND action = 'cancel'
                """,
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    def clear_pending_cancel(self, user_id: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                "DELETE FROM pending_actions WHERE user_id = ? AND action = 'cancel'",
                (user_id,),
            )

    def get_response_receipt(
        self,
        user_id: str,
        source_message_id: str,
    ) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM response_receipts
                WHERE user_id = ? AND source_message_id = ?
                """,
                (user_id, source_message_id),
            ).fetchone()
            return dict(row) if row else None

    def save_response_receipt(
        self,
        *,
        user_id: str,
        source_message_id: str,
        response_text: str,
        intent: str | None = None,
        action_status: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            connection.execute(
                """
                INSERT OR IGNORE INTO response_receipts(
                    user_id, source_message_id, response_text, intent,
                    action_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    source_message_id,
                    response_text,
                    intent,
                    action_status,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                """
                SELECT * FROM response_receipts
                WHERE user_id = ? AND source_message_id = ?
                """,
                (user_id, source_message_id),
            ).fetchone()
            if row is None:
                raise RuntimeError("Response receipt was not saved")
            return dict(row)

    @staticmethod
    def _reminder_delivery_payload(reminder: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": reminder_delivery_text(str(reminder["content"])),
        }
        keys = set(reminder.keys())
        target_user_id = (
            str(reminder["target_user_id"] or "")
            if "target_user_id" in keys
            else ""
        )
        target_display_name = (
            str(reminder["target_display_name"] or "")
            if "target_display_name" in keys
            else ""
        )
        target_name = (
            str(reminder["target_name"] or "") if "target_name" in keys else ""
        )
        if target_user_id:
            payload["mentions"] = [
                {
                    "user_id": target_user_id,
                    "display_name": target_display_name or target_name or "成員",
                }
            ]
        elif target_name:
            payload["text"] = f"{target_name}，{payload['text']}"
        return payload

    def upsert_chat_member(
        self,
        scope_id: str,
        member_user_id: str,
        display_name: str,
    ) -> None:
        display_name = display_name.strip()
        if not scope_id or not member_user_id or not display_name:
            return
        normalized = normalize_member_name(display_name)
        if not normalized:
            return
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, scope_id)
            connection.execute(
                """
                INSERT INTO chat_members(
                    scope_id, member_user_id, display_name, normalized_name,
                    first_seen_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope_id, member_user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    normalized_name = excluded.normalized_name,
                    last_seen_at = excluded.last_seen_at
                WHERE chat_members.display_name <> excluded.display_name
                   OR chat_members.normalized_name <> excluded.normalized_name
                   OR julianday(chat_members.last_seen_at)
                      < julianday('now', '-10 minutes')
                """,
                (
                    scope_id,
                    member_user_id,
                    display_name,
                    normalized,
                    now,
                    now,
                ),
            )

    def list_chat_members(self, scope_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM chat_members
                WHERE scope_id = ?
                ORDER BY length(display_name) DESC, display_name
                """,
                (scope_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def find_chat_members(self, scope_id: str, name: str) -> list[dict[str, Any]]:
        normalized = normalize_member_name(name)
        if not normalized:
            return []
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM chat_members
                WHERE scope_id = ? AND normalized_name = ?
                ORDER BY last_seen_at DESC
                """,
                (scope_id, normalized),
            ).fetchall()
            return [dict(row) for row in rows]

    def members_named_in_text(
        self,
        scope_id: str,
        text: str,
    ) -> list[dict[str, Any]]:
        normalized_text = normalize_member_name(text)
        if not normalized_text:
            return []
        matches: list[dict[str, Any]] = []
        for member in self.list_chat_members(scope_id):
            normalized_name = str(member.get("normalized_name") or "")
            if normalized_name and normalized_name in normalized_text:
                matches.append(member)
        return matches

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
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        expires_at = (now_dt + timedelta(seconds=ttl_seconds)).isoformat()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, scope_id)
            connection.execute(
                """
                INSERT INTO pending_chat_messages(
                    line_message_id, scope_id, sender_user_id, webhook_event_id,
                    message_type, text_content, file_name, file_size,
                    payload_json, received_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(line_message_id) DO UPDATE SET
                    scope_id = excluded.scope_id,
                    sender_user_id = excluded.sender_user_id,
                    webhook_event_id = excluded.webhook_event_id,
                    message_type = excluded.message_type,
                    text_content = excluded.text_content,
                    file_name = excluded.file_name,
                    file_size = excluded.file_size,
                    payload_json = excluded.payload_json,
                    expires_at = excluded.expires_at
                """,
                (
                    line_message_id,
                    scope_id,
                    sender_user_id,
                    webhook_event_id,
                    message_type,
                    text_content,
                    file_name,
                    file_size,
                    json.dumps(payload or {}, ensure_ascii=False),
                    now,
                    expires_at,
                ),
            )
            row = connection.execute(
                """
                SELECT * FROM pending_chat_messages
                WHERE scope_id = ? AND line_message_id = ?
                """,
                (scope_id, line_message_id),
            ).fetchone()
            if row is None:
                raise RuntimeError("群組訊息暫存後無法讀取")
            return dict(row)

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
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE pending_chat_messages
                SET cached_path = COALESCE(?, cached_path),
                    mime_type = COALESCE(?, mime_type),
                    file_size = COALESCE(?, file_size),
                    error_message = ?
                WHERE scope_id = ? AND line_message_id = ?
                """,
                (
                    cached_path,
                    mime_type,
                    file_size,
                    error_message,
                    scope_id,
                    line_message_id,
                ),
            )

    def get_cached_chat_message(
        self,
        scope_id: str,
        line_message_id: str,
    ) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM pending_chat_messages
                WHERE scope_id = ? AND line_message_id = ? AND expires_at > ?
                """,
                (scope_id, line_message_id, utc_now()),
            ).fetchone()
            return dict(row) if row else None

    def latest_cached_chat_message(
        self,
        scope_id: str,
        sender_user_id: str,
        *,
        exclude_message_id: str | None = None,
        within_seconds: int = 600,
    ) -> dict[str, Any] | None:
        cutoff = (datetime.now(UTC) - timedelta(seconds=within_seconds)).isoformat()
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM pending_chat_messages
                WHERE scope_id = ? AND sender_user_id = ?
                  AND line_message_id != COALESCE(?, '')
                  AND received_at >= ? AND expires_at > ?
                  AND consumed_at IS NULL
                ORDER BY received_at DESC
                LIMIT 20
                """,
                (scope_id, sender_user_id, exclude_message_id, cutoff, utc_now()),
            ).fetchall()
            for row in rows:
                candidate = dict(row)
                if self._cached_payload_mentions_bot(candidate.get("payload_json")):
                    continue
                return candidate
            return None

    @staticmethod
    def _cached_payload_mentions_bot(payload_json: Any) -> bool:
        try:
            payload = json.loads(str(payload_json or "{}"))
        except (TypeError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict):
            return False
        message = (payload.get("event") or {}).get("message") or {}
        mentionees = (message.get("mention") or {}).get("mentionees") or []
        return any(
            isinstance(mentionee, dict) and mentionee.get("isSelf") is True
            for mentionee in mentionees
        )

    def cleanup_bot_command_artifacts(self) -> dict[str, int]:
        """Remove cached bot commands and any notes accidentally made from them."""

        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT line_message_id, payload_json
                FROM pending_chat_messages
                """
            ).fetchall()
            command_ids = [
                str(row["line_message_id"])
                for row in rows
                if self._cached_payload_mentions_bot(row["payload_json"])
            ]
            note_ids: list[int] = []
            if command_ids:
                placeholders = ",".join("?" for _ in command_ids)
                note_ids = [
                    int(row["id"])
                    for row in connection.execute(
                        f"""
                        SELECT id FROM notes
                        WHERE deleted_at IS NULL
                          AND line_message_id IN ({placeholders})
                        """,
                        command_ids,
                    ).fetchall()
                ]
                connection.executemany(
                    "DELETE FROM pending_chat_messages WHERE line_message_id = ?",
                    [(message_id,) for message_id in command_ids],
                )
        deleted_notes = sum(self.soft_delete(note_id) for note_id in note_ids)
        return {
            "cached_commands": len(command_ids),
            "deleted_notes": deleted_notes,
        }

    def mark_cached_chat_message_consumed(
        self,
        scope_id: str,
        line_message_id: str,
    ) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE pending_chat_messages
                SET consumed_at = COALESCE(consumed_at, ?)
                WHERE scope_id = ? AND line_message_id = ?
                """,
                (utc_now(), scope_id, line_message_id),
            )

    def set_pending_chat_action(
        self,
        scope_id: str,
        sender_user_id: str,
        action: str,
        ttl_seconds: int,
    ) -> None:
        now_dt = datetime.now(UTC)
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO pending_chat_actions(
                    scope_id, sender_user_id, action, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope_id, sender_user_id) DO UPDATE SET
                    action = excluded.action,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (
                    scope_id,
                    sender_user_id,
                    action,
                    now_dt.isoformat(),
                    (now_dt + timedelta(seconds=ttl_seconds)).isoformat(),
                ),
            )

    def pop_pending_chat_action(
        self,
        scope_id: str,
        sender_user_id: str,
    ) -> dict[str, Any] | None:
        now = utc_now()
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM pending_chat_actions
                WHERE scope_id = ? AND sender_user_id = ? AND expires_at > ?
                """,
                (scope_id, sender_user_id, now),
            ).fetchone()
            connection.execute(
                "DELETE FROM pending_chat_actions WHERE scope_id = ? AND sender_user_id = ?",
                (scope_id, sender_user_id),
            )
            return dict(row) if row else None

    def delete_cached_chat_message(
        self,
        scope_id: str,
        line_message_id: str,
    ) -> str | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT cached_path FROM pending_chat_messages
                WHERE scope_id = ? AND line_message_id = ?
                """,
                (scope_id, line_message_id),
            ).fetchone()
            connection.execute(
                """
                DELETE FROM pending_chat_messages
                WHERE scope_id = ? AND line_message_id = ?
                """,
                (scope_id, line_message_id),
            )
            if row is None:
                return None
            return str(row["cached_path"] or "") or None

    def clear_cached_chat_path(self, cached_path: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE pending_chat_messages
                SET cached_path = NULL,
                    error_message = 'temporary cache evicted by size limit'
                WHERE cached_path = ?
                """,
                (cached_path,),
            )

    def cleanup_expired_chat_context(self) -> list[str]:
        now = utc_now()
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT cached_path FROM pending_chat_messages
                WHERE expires_at <= ? AND cached_path IS NOT NULL
                """,
                (now,),
            ).fetchall()
            connection.execute(
                "DELETE FROM pending_chat_messages WHERE expires_at <= ?",
                (now,),
            )
            connection.execute(
                "DELETE FROM pending_chat_actions WHERE expires_at <= ?",
                (now,),
            )
            return [str(row["cached_path"]) for row in rows if row["cached_path"]]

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
        now = utc_now()
        normalized_due = due_at.astimezone(UTC).isoformat()
        retry_key = str(uuid4())
        delivery_payload: dict[str, Any] = {
            "text": delivery_text or reminder_delivery_text(content),
        }
        if target_user_id:
            delivery_payload["mentions"] = [
                {
                    "user_id": target_user_id,
                    "display_name": target_display_name or target_name or "成員",
                }
            ]
        elif target_name:
            delivery_payload["text"] = (
                f"{target_name}，{delivery_payload['text'].lstrip()}"
            )
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            try:
                cursor = connection.execute(
                    """
                    INSERT INTO reminders(
                        user_id, source_line_message_id, content, due_at,
                        available_at, retry_key, timezone, original_time_text,
                        resolution_json, target_user_id, target_display_name,
                        target_name, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        source_line_message_id,
                        content,
                        normalized_due,
                        now,
                        retry_key,
                        timezone,
                        original_time_text,
                        json.dumps(resolution or {}, ensure_ascii=False),
                        target_user_id,
                        target_display_name,
                        target_name,
                        now,
                        now,
                    ),
                )
                reminder_id = int(cursor.lastrowid)
                delivery_payload = with_series(delivery_payload, resolution or {}, reminder_id)
                connection.execute(
                    """
                    INSERT INTO delivery_outbox(
                        user_id, reminder_id, kind, payload_json,
                        idempotency_key, available_at, created_at, updated_at
                    ) VALUES (?, ?, 'reminder', ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        reminder_id,
                        json.dumps(
                            delivery_payload,
                            ensure_ascii=False,
                        ),
                        retry_key,
                        normalized_due,
                        now,
                        now,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO operation_log(
                        user_id, operation, target_kind, target_id,
                        details_json, idempotency_key, created_at
                    ) VALUES (?, 'create_reminder', 'reminder', ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        str(reminder_id),
                        json.dumps(
                            {
                                "due_at": normalized_due,
                                "timezone": timezone,
                                "target_user_id": target_user_id,
                                "target_name": target_name,
                            },
                            ensure_ascii=False,
                        ),
                        f"reminder:create:{retry_key}",
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                if not source_line_message_id:
                    raise
                row = connection.execute(
                    """
                    SELECT * FROM reminders
                    WHERE source_line_message_id = ?
                    """,
                    (source_line_message_id,),
                ).fetchone()
                if row is None:
                    raise
                return dict(row)
        reminder = self.get_reminder(reminder_id, user_id)
        if reminder is None:
            raise RuntimeError("提醒建立後無法讀取")
        return reminder

    def get_reminder(self, reminder_id: int, user_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM reminders WHERE id = ? AND user_id = ?",
                (reminder_id, user_id),
            ).fetchone()
            return dict(row) if row else None

    def list_pending_reminders(
        self,
        user_id: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM reminders
                WHERE user_id = ? AND status IN ('scheduled', 'queued')
                ORDER BY due_at, id
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def cancel_reminder(self, reminder_id: int, user_id: str) -> bool:
        now = utc_now()
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE reminders
                SET status = 'cancelled', updated_at = ?
                WHERE id = ? AND user_id = ? AND status = 'scheduled'
                """,
                (now, reminder_id, user_id),
            )
            if cursor.rowcount == 1:
                connection.execute(
                    """
                UPDATE delivery_outbox
                SET status = 'cancelled', updated_at = ?
                WHERE reminder_id = ? AND status IN ('scheduled', 'queued')
                    """,
                    (now, reminder_id),
                )
                connection.execute(
                    "DELETE FROM dialogue_references WHERE reminder_id = ?",
                    (reminder_id,),
                )
                connection.execute(
                    """
                    INSERT INTO operation_log(
                        user_id, operation, target_kind, target_id,
                        details_json, created_at
                    ) VALUES (?, 'cancel_reminder', 'reminder', ?, '{}', ?)
                    """,
                    (user_id, str(reminder_id), now),
                )
                return True
            return False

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
        now = utc_now()
        normalized_due = due_at.astimezone(UTC).isoformat()
        retry_key = str(uuid4())
        with self._lock, self._connect() as connection:
            # Merge into the existing resolution instead of replacing it
            # wholesale, matching PostgreSQL's reschedule_reminder — a
            # caller passing a partial update (e.g. one resolved field)
            # must not silently wipe out unrelated keys already stored
            # here. Both backends previously handled this optional dict
            # param differently (same "backends diverge on how they merge
            # a selectable dict" shape as other bugs in this codebase);
            # currently no caller passes `resolution`, so this was dormant,
            # but it would have diverged the moment one did (r30).
            merged_resolution_json = None
            existing = connection.execute(
                "SELECT resolution_json FROM reminders WHERE id = ? AND user_id = ?",
                (reminder_id, user_id),
            ).fetchone()
            existing_resolution: dict[str, Any] = {}
            if existing is not None and existing["resolution_json"]:
                try:
                    loaded = json.loads(existing["resolution_json"])
                except (TypeError, json.JSONDecodeError):
                    loaded = {}
                if isinstance(loaded, dict):
                    existing_resolution = loaded
            if resolution is not None:
                existing_resolution.update(resolution)
                merged_resolution_json = json.dumps(existing_resolution, ensure_ascii=False)
            # r115: a series keeps its days; the new time sets its time of day.
            rule = repeat_of(existing_resolution)
            if rule is not None:
                rule, due_at = moved_series(rule, due_at)
                normalized_due = due_at.astimezone(UTC).isoformat()
                existing_resolution["repeat"] = rule.as_dict()
                merged_resolution_json = json.dumps(existing_resolution, ensure_ascii=False)
            cursor = connection.execute(
                """
                UPDATE reminders
                SET due_at = ?, status = 'scheduled', attempts = 0,
                    available_at = ?, last_error = NULL, retry_key = ?,
                    timezone = COALESCE(?, timezone),
                    original_time_text = COALESCE(?, original_time_text),
                    resolution_json = COALESCE(?, resolution_json),
                    updated_at = ?
                WHERE id = ? AND user_id = ? AND status IN ('scheduled', 'queued')
                """,
                (
                    normalized_due,
                    now,
                    retry_key,
                    timezone,
                    original_time_text,
                    merged_resolution_json,
                    now,
                    reminder_id,
                    user_id,
                ),
            )
            if cursor.rowcount != 1:
                return None
            row = connection.execute(
                """
                SELECT content, target_user_id, target_display_name, target_name
                FROM reminders WHERE id = ?
                """,
                (reminder_id,),
            ).fetchone()
            connection.execute(
                """
                UPDATE delivery_outbox
                SET status = 'cancelled', updated_at = ?
                WHERE reminder_id = ? AND status IN ('scheduled', 'queued')
                """,
                (now, reminder_id),
            )
            connection.execute(
                """
                INSERT INTO delivery_outbox(
                    user_id, reminder_id, kind, payload_json,
                    idempotency_key, available_at, created_at, updated_at
                ) VALUES (?, ?, 'reminder', ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    reminder_id,
                    json.dumps(
                        with_series(
                            self._reminder_delivery_payload(row),
                            existing_resolution,
                            reminder_id,
                        ),
                        ensure_ascii=False,
                    ),
                    retry_key,
                    normalized_due,
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO operation_log(
                    user_id, operation, target_kind, target_id,
                    details_json, idempotency_key, created_at
                ) VALUES (?, 'reschedule_reminder', 'reminder', ?, ?, ?, ?)
                """,
                (
                    user_id,
                    str(reminder_id),
                    json.dumps({"due_at": normalized_due}, ensure_ascii=False),
                    f"reminder:reschedule:{retry_key}",
                    now,
                ),
            )
        return self.get_reminder(reminder_id, user_id)

    def claim_next_delivery(self, max_attempts: int) -> dict[str, Any] | None:
        """Atomically move one due delivery from queued to a leased attempt."""

        now_value = datetime.now(UTC)
        now = now_value.isoformat()
        lease_until = (now_value + timedelta(seconds=60)).isoformat()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                UPDATE delivery_outbox
                SET status = 'queued', lease_until = NULL, updated_at = ?
                WHERE status IN ('leased', 'sending') AND lease_until < ?
                """,
                (now, now),
            )
            connection.execute(
                """
                UPDATE reminders
                SET status = 'queued', updated_at = ?
                WHERE status IN ('leased', 'sending')
                  AND EXISTS (
                      SELECT 1 FROM delivery_outbox d
                      WHERE d.reminder_id = reminders.id AND d.status = 'queued'
                  )
                """,
                (now,),
            )
            connection.execute(
                """
                UPDATE delivery_outbox
                SET status = 'queued', updated_at = ?
                WHERE status = 'scheduled' AND available_at <= ?
                """,
                (now, now),
            )
            row = connection.execute(
                """
                SELECT * FROM delivery_outbox
                WHERE status = 'queued' AND available_at <= ? AND attempts < ?
                ORDER BY available_at, id
                LIMIT 1
                """,
                (now, max_attempts),
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            attempts = int(row["attempts"]) + 1
            cursor = connection.execute(
                """
                UPDATE delivery_outbox
                SET status = 'leased', attempts = ?, lease_until = ?,
                    first_attempt_at = COALESCE(first_attempt_at, ?),
                    last_attempt_at = ?, updated_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (attempts, lease_until, now, now, now, row["id"]),
            )
            if cursor.rowcount != 1:
                connection.commit()
                return None
            if row["reminder_id"] is not None:
                connection.execute(
                    """
                    UPDATE reminders
                    SET status = 'leased', attempts = ?, updated_at = ?
                    WHERE id = ? AND status IN ('scheduled', 'queued')
                    """,
                    (attempts, now, row["reminder_id"]),
                )
            connection.commit()
            result = dict(row)
            result["status"] = "leased"
            result["attempts"] = attempts
            result["lease_until"] = lease_until
            result["payload"] = json.loads(result.pop("payload_json"))
            return result

    def begin_delivery(self, outbox_id: int) -> bool:
        """Record the sending transition before a LINE API request is made."""

        now = utc_now()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT reminder_id FROM delivery_outbox
                WHERE id = ? AND status = 'leased' AND lease_until >= ?
                """,
                (outbox_id, now),
            ).fetchone()
            if row is None:
                connection.commit()
                return False
            connection.execute(
                """
                UPDATE delivery_outbox
                SET status = 'sending', last_attempt_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, now, outbox_id),
            )
            if row["reminder_id"] is not None:
                connection.execute(
                    """
                    UPDATE reminders SET status = 'sending', updated_at = ?
                    WHERE id = ? AND status = 'leased'
                    """,
                    (now, row["reminder_id"]),
                )
            connection.commit()
            return True

    def mark_delivery_accepted(self, outbox_id: int) -> None:
        """Persist LINE API acceptance before the final sent transition."""

        now = utc_now()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM delivery_outbox WHERE id = ? AND status = 'sending'",
                (outbox_id,),
            ).fetchone()
            if row is None:
                connection.commit()
                return
            connection.execute(
                """
                UPDATE delivery_outbox
                SET accepted_at = COALESCE(accepted_at, ?), updated_at = ?
                WHERE id = ?
                """,
                (now, now, outbox_id),
            )
            connection.execute(
                """
                INSERT INTO delivery_attempts(
                    outbox_id, attempt_number, status, attempted_at
                ) VALUES (?, ?, 'accepted', ?)
                """,
                (outbox_id, row["attempts"], now),
            )
            connection.commit()

    def schedule_delivery(
        self,
        *,
        user_id: str,
        kind: str,
        payload: dict[str, Any],
        available_at: datetime,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Queue a non-reminder delivery without creating a fake reminder row."""
        due = available_at
        if due.tzinfo is None:
            due = due.replace(tzinfo=UTC)
        due_text = due.astimezone(UTC).isoformat()
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            connection.execute(
                """
                INSERT OR IGNORE INTO delivery_outbox(
                    user_id, reminder_id, kind, payload_json,
                    idempotency_key, available_at, created_at, updated_at
                ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    kind,
                    json.dumps(payload, ensure_ascii=False),
                    idempotency_key,
                    due_text,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM delivery_outbox WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row is None:
                raise RuntimeError("排程傳送建立後無法讀取")
            result = dict(row)
            result["payload"] = json.loads(result.pop("payload_json"))
            return result

    def complete_delivery(self, outbox_id: int) -> None:
        now = utc_now()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM delivery_outbox WHERE id = ? AND status = 'sending'",
                (outbox_id,),
            ).fetchone()
            if row is None:
                connection.commit()
                return
            connection.execute(
                """
                UPDATE delivery_outbox
                SET status = 'sent', accepted_at = COALESCE(accepted_at, ?),
                    sent_at = ?, lease_until = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, now, now, outbox_id),
            )
            connection.execute(
                """
                INSERT INTO delivery_attempts(
                    outbox_id, attempt_number, status, attempted_at
                ) VALUES (?, ?, 'sent', ?)
                """,
                (outbox_id, row["attempts"], now),
            )
            if row["reminder_id"] is not None and not self._continue_series(
                connection, row, now
            ):
                connection.execute(
                    """
                    UPDATE reminders
                    SET status = 'sent', sent_at = ?, updated_at = ?
                    WHERE id = ? AND status IN ('scheduled', 'queued', 'leased', 'sending')
                    """,
                    (now, now, row["reminder_id"]),
                )
                reminder = connection.execute(
                    "SELECT user_id FROM reminders WHERE id = ?",
                    (row["reminder_id"],),
                ).fetchone()
                if reminder is not None:
                    connection.execute(
                        "DELETE FROM dialogue_references WHERE reminder_id = ?",
                        (row["reminder_id"],),
                    )
                    context = connection.execute(
                        """
                        SELECT payload_json FROM conversation_contexts
                        WHERE user_id = ? AND context_key = 'last_reminder'
                        """,
                        (reminder["user_id"],),
                    ).fetchone()
                    if context is not None:
                        try:
                            context_reminder_id = int(
                                json.loads(context["payload_json"]).get("reminder_id", 0)
                            )
                        except (TypeError, ValueError, json.JSONDecodeError):
                            context_reminder_id = 0
                        if context_reminder_id == int(row["reminder_id"]):
                            connection.execute(
                                """
                                DELETE FROM conversation_contexts
                                WHERE user_id = ? AND context_key = 'last_reminder'
                                """,
                                (reminder["user_id"],),
                            )
            connection.commit()

    def fail_delivery(
        self,
        outbox_id: int,
        error: str,
        max_attempts: int,
    ) -> None:
        now_value = datetime.now(UTC)
        now = now_value.isoformat()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT * FROM delivery_outbox
                WHERE id = ? AND status IN ('leased', 'sending')
                """,
                (outbox_id,),
            ).fetchone()
            if row is None:
                connection.commit()
                return
            terminal = int(row["attempts"]) >= max_attempts
            status = "failed" if terminal else "queued"
            available = now_value + timedelta(seconds=min(300, 2 ** int(row["attempts"])))
            connection.execute(
                """
                UPDATE delivery_outbox
                SET status = ?, available_at = ?, lease_until = NULL,
                    last_error = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, available.isoformat(), error[:2000], now, outbox_id),
            )
            connection.execute(
                """
                INSERT INTO delivery_attempts(
                    outbox_id, attempt_number, status, error_message, attempted_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    outbox_id,
                    row["attempts"],
                    "permanent_failure" if terminal else "retryable_failure",
                    error[:2000],
                    now,
                ),
            )
            if row["reminder_id"] is not None:
                connection.execute(
                    """
                    UPDATE reminders
                    SET status = ?, available_at = ?, last_error = ?, updated_at = ?
                    WHERE id = ? AND status IN ('leased', 'sending', 'queued')
                    """,
                    (
                        "failed" if terminal else "queued",
                        available.isoformat(),
                        error[:2000],
                        now,
                        row["reminder_id"],
                    ),
                )
                if terminal:
                    # r115: one lost day does not end a series.
                    self._continue_series(connection, row, now, error=error[:2000])
            connection.commit()

    @staticmethod
    def _continue_series(
        connection: sqlite3.Connection,
        row: Any,
        now: str,
        *,
        error: str | None = None,
    ) -> bool:
        """r115: a repeating reminder is not over when one delivery is; the
        same row moves to the series' next time with a new delivery (see
        PostgresDatabase._continue_series). False for a one-off."""

        reminder = connection.execute(
            "SELECT * FROM reminders WHERE id = ?", (row["reminder_id"],)
        ).fetchone()
        if reminder is None or reminder["status"] == "cancelled":
            return False
        rule = repeat_of(reminder["resolution_json"])
        if rule is None:
            return False
        due = datetime.fromisoformat(str(reminder["due_at"]))
        if due.tzinfo is None:
            due = due.replace(tzinfo=UTC)
        next_due = rule.next_after(max(datetime.now(UTC), due)).astimezone(UTC).isoformat()
        retry_key = str(uuid4())
        connection.execute(
            """
            UPDATE reminders
            SET due_at = ?, status = 'scheduled', attempts = 0, available_at = ?,
                retry_key = ?, last_error = ?, sent_at = COALESCE(?, sent_at), updated_at = ?
            WHERE id = ?
            """,
            (next_due, now, retry_key, error, None if error else now, now, row["reminder_id"]),
        )
        payload = with_series(
            json.loads(row["payload_json"] or "{}"),
            reminder["resolution_json"],
            row["reminder_id"],
        )
        connection.execute(
            """
            INSERT INTO delivery_outbox(
                user_id, reminder_id, kind, payload_json,
                idempotency_key, available_at, created_at, updated_at
            ) VALUES (?, ?, 'reminder', ?, ?, ?, ?, ?)
            """,
            (
                row["user_id"],
                row["reminder_id"],
                json.dumps(payload, ensure_ascii=False),
                retry_key,
                next_due,
                now,
                now,
            ),
        )
        return True

    def claim_next_storage_deletion(
        self,
        max_attempts: int,
    ) -> dict[str, Any] | None:
        now_value = datetime.now(UTC)
        now = now_value.isoformat()
        lease_until = (now_value + timedelta(seconds=60)).isoformat()
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                UPDATE storage_deletions
                SET status = 'pending', lease_until = NULL, updated_at = ?
                WHERE status = 'sending' AND lease_until < ?
                """,
                (now, now),
            )
            row = connection.execute(
                """
                SELECT * FROM storage_deletions
                WHERE status = 'pending' AND available_at <= ?
                  AND attempts < ?
                ORDER BY id
                LIMIT 1
                """,
                (now, max_attempts),
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            attempts = int(row["attempts"]) + 1
            cursor = connection.execute(
                """
                UPDATE storage_deletions
                SET status = 'sending', attempts = ?, lease_until = ?, updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (attempts, lease_until, now, row["id"]),
            )
            if cursor.rowcount != 1:
                connection.commit()
                return None
            connection.commit()
            result = dict(row)
            result["attempts"] = attempts
            return result

    def complete_storage_deletion(self, deletion_id: int) -> None:
        now = utc_now()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE storage_deletions
                SET status = 'done', lease_until = NULL, last_error = NULL,
                    completed_at = ?, updated_at = ?
                WHERE id = ? AND status IN ('pending', 'sending')
                """,
                (now, now, deletion_id),
            )

    def complete_storage_deletion_for_note(self, note_id: int) -> None:
        now = utc_now()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE storage_deletions
                SET status = 'done', lease_until = NULL, last_error = NULL,
                    completed_at = ?, updated_at = ?
                WHERE note_id = ? AND status IN ('pending', 'sending')
                """,
                (now, now, note_id),
            )

    def fail_storage_deletion(
        self,
        deletion_id: int,
        error: str,
        max_attempts: int,
    ) -> None:
        now_value = datetime.now(UTC)
        now = now_value.isoformat()
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT attempts FROM storage_deletions
                WHERE id = ? AND status = 'sending'
                """,
                (deletion_id,),
            ).fetchone()
            if row is None:
                return
            terminal = int(row["attempts"]) >= max_attempts
            available_at = now_value + timedelta(
                seconds=min(300, 2 ** min(int(row["attempts"]), 8))
            )
            connection.execute(
                """
                UPDATE storage_deletions
                SET status = ?, available_at = ?, lease_until = NULL,
                    last_error = ?, updated_at = ?
                WHERE id = ? AND status = 'sending'
                """,
                (
                    "failed" if terminal else "pending",
                    available_at.isoformat(),
                    error[:2000],
                    now,
                    deletion_id,
                ),
            )

    def calendar_reminders(
        self, user_id: str, since: datetime, limit: int = 500
    ) -> list[dict[str, Any]]:
        """r128: a chat's reminders for its calendar feed. r131: only those
        still to come (not sent, not cancelled), due since `since`."""

        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM reminders
                WHERE user_id = ? AND status IN ('scheduled', 'queued', 'sending')
                  AND due_at >= ?
                ORDER BY due_at, id LIMIT ?
                """,
                (user_id, since.astimezone(UTC).isoformat(), int(limit)),
            ).fetchall()
            return [dict(row) for row in rows]

    def set_reminder_calendar(
        self, reminder_id: int, user_id: str, added: bool
    ) -> dict[str, Any] | None:
        """r139: 加入行事曆 / 從行事曆移除 -- the reminder's own mark (a series'
        for every week). None when it is not still to come."""

        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT resolution_json FROM reminders
                WHERE id = ? AND user_id = ? AND status IN ('scheduled', 'queued', 'sending')
                """,
                (reminder_id, user_id),
            ).fetchone()
            if row is None:
                return None
            try:
                resolution = json.loads(row["resolution_json"] or "{}")
            except (TypeError, json.JSONDecodeError):
                resolution = {}
            if not isinstance(resolution, dict):
                resolution = {}
            if added:
                resolution["calendar"] = True
            else:
                resolution.pop("calendar", None)
            connection.execute(
                "UPDATE reminders SET resolution_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(resolution, ensure_ascii=False), utc_now(), reminder_id),
            )
            updated = connection.execute(
                "SELECT * FROM reminders WHERE id = ?", (reminder_id,)
            ).fetchone()
            return dict(updated) if updated else None

    def reminders_between(
        self,
        user_id: str,
        start_at: datetime,
        end_at: datetime,
    ) -> list[dict[str, Any]]:
        start = start_at.astimezone(UTC).isoformat()
        end = end_at.astimezone(UTC).isoformat()
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM reminders
                WHERE user_id = ? AND status IN ('scheduled', 'queued')
                  AND due_at >= ? AND due_at < ?
                ORDER BY due_at, id
                """,
                (user_id, start, end),
            ).fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def _datetime_text(value: datetime | str | None) -> str | None:
        if value is None or isinstance(value, str):
            return value
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.astimezone(UTC).isoformat()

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
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            if note_id is not None:
                note = connection.execute(
                    "SELECT 1 FROM notes WHERE id = ? AND user_id = ?",
                    (note_id, user_id),
                ).fetchone()
                if note is None:
                    raise ValueError("Temporal item note does not belong to user")
                existing = connection.execute(
                    """
                    SELECT * FROM temporal_items
                    WHERE note_id = ? AND user_id = ? AND item_type = ?
                      AND deleted_at IS NULL
                    ORDER BY id DESC LIMIT 1
                    """,
                    (note_id, user_id, item_type),
                ).fetchone()
                if existing is not None:
                    return dict(existing)
            cursor = connection.execute(
                """
                INSERT INTO temporal_items(
                    user_id, note_id, item_type, title, start_at, end_at,
                    due_at, all_day, timezone, original_expression, status,
                    confidence, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    note_id,
                    item_type,
                    title.strip(),
                    self._datetime_text(start_at),
                    self._datetime_text(end_at),
                    self._datetime_text(due_at),
                    int(all_day),
                    timezone,
                    original_expression,
                    status,
                    confidence,
                    now,
                    now,
                ),
            )
            item_id = int(cursor.lastrowid)
            row = connection.execute(
                "SELECT * FROM temporal_items WHERE id = ?",
                (item_id,),
            ).fetchone()
            if row is None:
                raise RuntimeError("Temporal item was not created")
            return dict(row)

    def temporal_items_between(
        self,
        user_id: str,
        start_at: datetime,
        end_at: datetime,
    ) -> list[dict[str, Any]]:
        start = self._datetime_text(start_at)
        end = self._datetime_text(end_at)
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM temporal_items
                WHERE user_id = ? AND status = 'active' AND deleted_at IS NULL
                  AND (
                    (due_at IS NOT NULL AND due_at >= ? AND due_at < ?)
                    OR
                    (start_at IS NOT NULL AND start_at < ?
                     AND COALESCE(end_at, start_at) >= ?)
                  )
                ORDER BY COALESCE(start_at, due_at), id
                """,
                (user_id, start, end, end, start),
            ).fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def _normalize_memory_key(value: str) -> str:
        return "".join(character.lower() for character in value if character.isalnum())[:300]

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
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            if target_note_id is not None:
                owned = connection.execute(
                    "SELECT 1 FROM notes WHERE id = ? AND user_id = ? AND deleted_at IS NULL",
                    (target_note_id, user_id),
                ).fetchone()
                if owned is None:
                    raise ValueError("Learned memory target does not belong to scope")
            row = connection.execute(
                """
                SELECT id FROM learned_memories
                WHERE user_id = ? AND kind = ? AND normalized_key = ?
                  AND COALESCE(target_note_id, -1) = COALESCE(?, -1)
                """,
                (user_id, kind, normalized_key, target_note_id),
            ).fetchone()
            if row is None:
                cursor = connection.execute(
                    """
                    INSERT INTO learned_memories(
                        user_id, kind, memory_key, normalized_key, memory_value,
                        evidence_text, target_note_id, confidence,
                        reinforcement_count, rejection_count, status,
                        source_message_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                    """,
                    (
                        user_id,
                        kind,
                        key.strip()[:300],
                        normalized_key,
                        value.strip()[:1000],
                        evidence_text.strip()[:1000],
                        target_note_id,
                        max(0.0, min(float(confidence), 1.0)),
                        0 if rejected else 1,
                        1 if rejected else 0,
                        source_message_id,
                        now,
                        now,
                    ),
                )
                memory_id = int(cursor.lastrowid)
            else:
                memory_id = int(row["id"])
                connection.execute(
                    """
                    UPDATE learned_memories
                    SET memory_key = ?, memory_value = ?, evidence_text = ?,
                        confidence = MAX(confidence, ?),
                        reinforcement_count = reinforcement_count + ?,
                        rejection_count = rejection_count + ?, status = 'active',
                        source_message_id = COALESCE(?, source_message_id),
                        updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (
                        key.strip()[:300],
                        value.strip()[:1000],
                        evidence_text.strip()[:1000],
                        max(0.0, min(float(confidence), 1.0)),
                        0 if rejected else 1,
                        1 if rejected else 0,
                        source_message_id,
                        now,
                        memory_id,
                        user_id,
                    ),
                )
            result = connection.execute(
                "SELECT * FROM learned_memories WHERE id = ? AND user_id = ?",
                (memory_id, user_id),
            ).fetchone()
            if result is None:
                raise RuntimeError("Learned memory could not be read after saving")
            return dict(result)

    def list_learned_memories(
        self,
        user_id: str,
        *,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM learned_memories
                WHERE user_id = ? AND status = 'active'
                ORDER BY confidence DESC,
                         (reinforcement_count - rejection_count) DESC,
                         updated_at DESC, id DESC
                LIMIT ?
                """,
                (user_id, max(1, min(int(limit), 100))),
            ).fetchall()
            return [dict(row) for row in rows]

    def find_learned_memories(
        self,
        user_id: str,
        query: str,
        *,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        normalized_query = self._normalize_memory_key(query)
        if not normalized_query:
            return []
        matches: list[tuple[int, dict[str, Any]]] = []
        for row in self.list_learned_memories(user_id, limit=100):
            normalized_key = str(row.get("normalized_key") or "")
            if not normalized_key:
                continue
            if normalized_key in normalized_query:
                score = 3
            elif normalized_query in normalized_key:
                score = 2
            else:
                continue
            if int(row.get("rejection_count") or 0) >= int(
                row.get("reinforcement_count") or 0
            ) and str(row.get("kind") or "") == "artifact_feedback":
                score = -1
            matches.append((score, row))
        matches.sort(
            key=lambda item: (
                item[0],
                float(item[1].get("confidence") or 0.0),
                str(item[1].get("updated_at") or ""),
            ),
            reverse=True,
        )
        return [row for _, row in matches[: max(1, min(int(limit), 30))]]

    def retract_learned_memories(
        self,
        user_id: str,
        query: str,
        *,
        target_note_id: int | None = None,
    ) -> int:
        normalized_query = self._normalize_memory_key(query)
        now = utc_now()
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, normalized_key FROM learned_memories
                WHERE user_id = ? AND status = 'active'
                  AND (? IS NULL OR target_note_id = ?)
                """,
                (user_id, target_note_id, target_note_id),
            ).fetchall()
            ids = [
                int(row["id"])
                for row in rows
                if not normalized_query
                or normalized_query in str(row["normalized_key"])
                or str(row["normalized_key"]) in normalized_query
            ]
            if not ids:
                return 0
            placeholders = ",".join("?" for _ in ids)
            connection.execute(
                f"""
                UPDATE learned_memories
                SET status = 'retracted', updated_at = ?
                WHERE user_id = ? AND id IN ({placeholders})
                """,
                (now, user_id, *ids),
            )
            return len(ids)

    def mark_learned_memory_used(self, user_id: str, memory_id: int) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE learned_memories SET last_used_at = ?
                WHERE id = ? AND user_id = ? AND status = 'active'
                """,
                (utc_now(), memory_id, user_id),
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
        now_value = datetime.now(UTC)
        now = now_value.isoformat()
        expires_at = (now_value + timedelta(minutes=ttl_minutes)).isoformat()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            checks = (
                ("notes", note_id),
                ("reminders", reminder_id),
                ("temporal_items", temporal_item_id),
            )
            for table, target_id in checks:
                if target_id is None:
                    continue
                target = connection.execute(
                    f"SELECT 1 FROM {table} WHERE id = ? AND user_id = ?",
                    (target_id, user_id),
                ).fetchone()
                if target is None:
                    raise ValueError("Dialogue reference target does not belong to user")
            connection.execute(
                """
                INSERT INTO dialogue_references(
                    user_id, reference_key, note_id, reminder_id,
                    temporal_item_id, payload_json, expires_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, reference_key) DO UPDATE SET
                    note_id = excluded.note_id,
                    reminder_id = excluded.reminder_id,
                    temporal_item_id = excluded.temporal_item_id,
                    payload_json = excluded.payload_json,
                    expires_at = excluded.expires_at,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    reference_key,
                    note_id,
                    reminder_id,
                    temporal_item_id,
                    json.dumps(payload or {}, ensure_ascii=False),
                    expires_at,
                    now,
                ),
            )

    def get_dialogue_reference(
        self,
        user_id: str,
        reference_key: str,
    ) -> dict[str, Any] | None:
        now = utc_now()
        with self._lock, self._connect() as connection:
            connection.execute(
                "DELETE FROM dialogue_references WHERE expires_at < ?",
                (now,),
            )
            row = connection.execute(
                """
                SELECT * FROM dialogue_references
                WHERE user_id = ? AND reference_key = ?
                """,
                (user_id, reference_key),
            ).fetchone()
            if row is None:
                return None
            result = dict(row)
            try:
                result["payload"] = json.loads(result.pop("payload_json") or "{}")
            except json.JSONDecodeError:
                result["payload"] = {}
                result.pop("payload_json", None)
            return result

    def clear_dialogue_reference(self, user_id: str, reference_key: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                DELETE FROM dialogue_references
                WHERE user_id = ? AND reference_key = ?
                """,
                (user_id, reference_key),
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
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO tool_proposals(
                    user_id, source_message_id, intent, proposal_json,
                    evidence_json, confidence, model, prompt_version, status,
                    rejection_reason, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    source_message_id,
                    intent,
                    json.dumps(proposal, ensure_ascii=False),
                    json.dumps(evidence or [], ensure_ascii=False),
                    confidence,
                    model,
                    prompt_version,
                    status,
                    rejection_reason,
                    now,
                    now,
                ),
            )
            if cursor.rowcount:
                proposal_id = int(cursor.lastrowid)
            else:
                row = connection.execute(
                    """
                    SELECT id FROM tool_proposals
                    WHERE user_id = ? AND source_message_id = ?
                    """,
                    (user_id, source_message_id),
                ).fetchone()
                if row is None:
                    raise RuntimeError("Tool proposal was not recorded")
                proposal_id = int(row["id"])
            row = connection.execute(
                "SELECT * FROM tool_proposals WHERE id = ?",
                (proposal_id,),
            ).fetchone()
            return dict(row)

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
        now = utc_now()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            connection.execute(
                """
                INSERT INTO tool_executions(
                    proposal_id, user_id, action, target_kind, target_id,
                    arguments_json, idempotency_key, status, result_json,
                    error_message, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(idempotency_key) DO NOTHING
                """,
                (
                    proposal_id,
                    user_id,
                    action,
                    target_kind,
                    None if target_id is None else str(target_id),
                    json.dumps(arguments or {}, ensure_ascii=False),
                    idempotency_key,
                    status,
                    json.dumps(result or {}, ensure_ascii=False),
                    error_message,
                    now,
                    now,
                    now if status in {"completed", "failed", "rejected"} else None,
                ),
            )
            row = connection.execute(
                "SELECT * FROM tool_executions WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row is None or row["user_id"] != user_id:
                raise ValueError("Tool execution key belongs to another user")
            return dict(row)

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
        original = (original_query or query).strip()
        rewritten = (rewritten_query or query).strip()
        now = utc_now()
        completed_at = None if outcome == "started" else now
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            cursor = connection.execute(
                """
                INSERT INTO retrieval_runs(
                    user_id, query, original_query, rewritten_query, target_kinds_json,
                    source_kinds_json, embedding_provider, embedding_model, embedding_dimensions,
                    index_version,
                    outcome, reason, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    rewritten,
                    original,
                    rewritten if rewritten != original else None,
                    json.dumps(sorted(set(target_kinds)), ensure_ascii=False),
                    json.dumps(
                        sorted(set(source_kinds or target_kinds)),
                        ensure_ascii=False,
                    ),
                    embedding_provider,
                    embedding_model,
                    embedding_dimensions,
                    index_version,
                    outcome,
                    reason,
                    now,
                    completed_at,
                ),
            )
            run_id = int(cursor.lastrowid)
            for candidate in candidates or []:
                connection.execute(
                    """
                    INSERT INTO retrieval_candidates(
                        retrieval_run_id, note_id, chunk_id, lexical_rank,
                        sparse_rank, semantic_rank, lexical_score, sparse_score,
                        semantic_score, rrf_score, rerank_score, decision,
                        reason, freshness_bonus, importance_bonus, temporal_match_bonus,
                        stale_penalty, conflict_penalty, superseded_penalty, final_score,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        candidate.get("note_id"),
                        candidate.get("chunk_id"),
                        candidate.get("lexical_rank"),
                        candidate.get("sparse_rank"),
                        candidate.get("semantic_rank"),
                        candidate.get("lexical_score"),
                        candidate.get("sparse_score"),
                        candidate.get("semantic_score"),
                        candidate.get("rrf_score"),
                        candidate.get("rerank_score"),
                        candidate.get("decision"),
                        candidate.get("reason"),
                        candidate.get("freshness_bonus"),
                        candidate.get("importance_bonus"),
                        candidate.get("temporal_match_bonus"),
                        candidate.get("stale_penalty"),
                        candidate.get("conflict_penalty"),
                        candidate.get("superseded_penalty"),
                        candidate.get("final_score"),
                        now,
                    ),
                )
            row = connection.execute(
                "SELECT * FROM retrieval_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            return dict(row)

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
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO conversation_turns(
                    user_id, role, content, source_message_id, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, role, normalized, source_message_id, utc_now()),
            )
            if cursor.rowcount == 0:
                return
            connection.execute(
                """
                DELETE FROM conversation_turns
                WHERE user_id = ? AND id NOT IN (
                    SELECT id FROM conversation_turns
                    WHERE user_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                """,
                (user_id, user_id, keep),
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
        now = utc_now()
        normalized = content.strip()[:8000]
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            connection.execute(
                """
                INSERT INTO conversation_sessions(
                    user_id, session_id, last_intent, last_activity_at, created_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    last_intent = COALESCE(excluded.last_intent, last_intent),
                    last_activity_at = excluded.last_activity_at
                """,
                (user_id, str(uuid4()), intent, now, now),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO conversation_events(
                    user_id, role, event_type, content, intent,
                    entities_json, action_status, source_message_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    role,
                    event_type,
                    normalized,
                    intent,
                    json.dumps(entities or {}, ensure_ascii=False),
                    action_status,
                    source_message_id,
                    now,
                ),
            )

    def start_assistant_task(
        self,
        user_id: str,
        task_type: str,
        slots: dict[str, Any],
        missing_slots: list[str],
        source_line_message_id: str | None,
        ttl_minutes: int = 120,
    ) -> dict[str, Any]:
        now_value = datetime.now(UTC)
        now = now_value.isoformat()
        expires = (now_value + timedelta(minutes=ttl_minutes)).isoformat()
        with self._lock, self._connect() as connection:
            self._upsert_user(connection, user_id)
            connection.execute(
                """
                UPDATE assistant_tasks
                SET status = 'superseded', completed_at = ?, updated_at = ?
                WHERE user_id = ? AND status = 'active'
                """,
                (now, now, user_id),
            )
            cursor = connection.execute(
                """
                INSERT INTO assistant_tasks(
                    user_id, task_type, slots_json, missing_slots_json,
                    source_line_message_id, expires_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    task_type,
                    json.dumps(slots, ensure_ascii=False),
                    json.dumps(missing_slots, ensure_ascii=False),
                    source_line_message_id,
                    expires,
                    now,
                    now,
                ),
            )
            task_id = int(cursor.lastrowid)
        task = self.get_active_assistant_task(user_id)
        if task is None or int(task["id"]) != task_id:
            raise RuntimeError("對話任務建立後無法讀取")
        return task

    def get_active_assistant_task(self, user_id: str) -> dict[str, Any] | None:
        now = utc_now()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE assistant_tasks
                SET status = 'expired', completed_at = ?, updated_at = ?
                WHERE user_id = ? AND status = 'active' AND expires_at < ?
                """,
                (now, now, user_id, now),
            )
            row = connection.execute(
                """
                SELECT * FROM assistant_tasks
                WHERE user_id = ? AND status = 'active'
                ORDER BY id DESC LIMIT 1
                """,
                (user_id,),
            ).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["slots"] = json.loads(result.pop("slots_json") or "{}")
            result["missing_slots"] = json.loads(
                result.pop("missing_slots_json") or "[]"
            )
            return result

    def update_assistant_task(
        self,
        task_id: int,
        user_id: str,
        slots: dict[str, Any],
        missing_slots: list[str],
    ) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE assistant_tasks
                SET slots_json = ?, missing_slots_json = ?, updated_at = ?
                WHERE id = ? AND user_id = ? AND status = 'active'
                """,
                (
                    json.dumps(slots, ensure_ascii=False),
                    json.dumps(missing_slots, ensure_ascii=False),
                    utc_now(),
                    task_id,
                    user_id,
                ),
            )

    def finish_assistant_task(
        self,
        task_id: int,
        user_id: str,
        status: str = "completed",
    ) -> None:
        from app.postgres_database import FINAL_TASK_STATUSES

        if status not in FINAL_TASK_STATUSES:  # r134: as Postgres does
            raise ValueError("Unsupported final assistant task status")
        now = utc_now()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE assistant_tasks
                SET status = ?, completed_at = ?, updated_at = ?
                WHERE id = ? AND user_id = ? AND status = 'active'
                """,
                (status, now, now, task_id, user_id),
            )

    def conversation_events_of(
        self, user_id: str, event_types: tuple[str, ...], *, limit: int = 500
    ) -> list[dict[str, Any]]:
        """r143: the events of these types (「…」…), oldest first."""

        marks = ", ".join("?" for _ in event_types)
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT role, event_type, content, intent, entities_json, action_status,
                       source_message_id, created_at
                FROM conversation_events
                WHERE user_id = ? AND event_type IN ({marks})
                ORDER BY id DESC LIMIT ?
                """,
                (user_id, *event_types, max(1, int(limit))),
            ).fetchall()
        events = []
        for row in reversed(rows):
            event = dict(row)
            try:
                event["entities"] = json.loads(event.pop("entities_json") or "{}")
            except json.JSONDecodeError:
                event["entities"] = {}
            events.append(event)
        return events

    def recent_conversation(
        self,
        user_id: str,
        limit: int = 12,
        *,
        max_age_seconds: int | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT role, content, created_at
            FROM conversation_turns
            WHERE user_id = ?
        """
        params: list[Any] = [user_id]
        if max_age_seconds is not None:
            cutoff = (datetime.now(UTC) - timedelta(seconds=max_age_seconds)).isoformat()
            query += " AND created_at >= ?"
            params.append(cutoff)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock, self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
            return [dict(row) for row in reversed(rows)]

    def set_conversation_context(
        self,
        user_id: str,
        context_key: str,
        payload: dict[str, Any],
    ) -> None:
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO conversation_contexts(
                    user_id, context_key, payload_json, updated_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, context_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                WHERE conversation_contexts.payload_json <> excluded.payload_json
                """,
                (
                    user_id,
                    context_key,
                    payload_json,
                    utc_now(),
                ),
            )

    def get_conversation_context(
        self,
        user_id: str,
        context_key: str,
        max_age_minutes: int = 120,
    ) -> dict[str, Any] | None:
        cutoff = (datetime.now(UTC) - timedelta(minutes=max_age_minutes)).isoformat()
        with self._lock, self._connect() as connection:
            # r145: only this chat's own key, as Postgres does -- it deleted
            # every chat's every context older than this caller's limit.
            connection.execute(
                "DELETE FROM conversation_contexts "
                "WHERE user_id = ? AND context_key = ? AND updated_at < ?",
                (user_id, context_key, cutoff),
            )
            row = connection.execute(
                """
                SELECT payload_json, updated_at
                FROM conversation_contexts
                WHERE user_id = ? AND context_key = ?
                """,
                (user_id, context_key),
            ).fetchone()
            if row is None:
                return None
            try:
                payload = json.loads(row["payload_json"])
            except json.JSONDecodeError:
                return None
            if not isinstance(payload, dict):
                return None
            payload["_updated_at"] = row["updated_at"]
            return payload

    def clear_conversation_context(self, user_id: str, context_key: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                DELETE FROM conversation_contexts
                WHERE user_id = ? AND context_key = ?
                """,
                (user_id, context_key),
            )

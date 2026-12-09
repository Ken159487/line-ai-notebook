"""「…」: everything Nota keeps for one person, removed after a
week's wait (r167).

The user (2026-11-28) asked for the half-built deletion (governance.py's
request queue, which nothing called and nothing carried out) to be made
real. What happens:

1. Asked in a chat with one person, Nota says what will go and asks for
   the button 「…」 (ten minutes).
2. Confirmed, it is scheduled GRACE_DAYS ahead (conversation_contexts
   ``data_deletion``); 「…」 until then stops it.
3. When due (run_due_deletions, every ten minutes): the originals are removed
   from the Telegram store (deleted, or overwritten when Telegram no longer
   lets them be deleted -- after 48 hours), then every row of that chat,
   table by table (``purge_scope`` in each database -- each statement
   limited to the chat, by tenant in PostgreSQL as well as by its row
   security), its download cache and exports; then one message says what
   was done. An original that cannot be removed stops it for ten minutes,
   STORE_TRIES times; after that the rest goes anyway, the message says how
   many originals are left, and the log keeps their ids for the channel's
   owner.

Kept: the identity rows (the tenant and user records LINE ids map to), so
a later message starts afresh. The nightly database backups still hold the
data until they age out (BACKUP_DAYS), which the confirmation says.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

LOGGER = logging.getLogger(__name__)

DELETION_KEY = "data_deletion"
GRACE_DAYS = 7
ASK_MINUTES = 10
# scripts/nota_db_backup.sh keeps a dump this long (NOTA_BACKUP_KEEP_DAYS).
BACKUP_DAYS = 30
STATE_MINUTES = (GRACE_DAYS + 30) * 24 * 60

# PostgreSQL: every tenant table but the identity ones, children first. The
# purge retries a table a foreign key holds back until nothing is left.
POSTGRES_PURGE_TABLES = (
    "retrieval_candidates", "retrieval_runs", "dialogue_references", "temporal_items",
    "learned_memories", "tool_executions", "tool_proposals", "conversation_turns",
    "conversation_sessions", "conversation_events", "conversation_contexts",
    "assistant_tasks", "pending_actions", "response_receipts", "operation_log",
    "reminder_delivery_attempts", "reminder_deliveries", "delivery_attempts",
    "delivery_outbox", "outbound_reminder_messages", "outbound_note_messages",
    "ledger_budget_alerts", "ledger_budgets", "ledger_category_rules", "ledger_entries",
    "storage_deletions", "note_assets", "content_chunks", "reminders", "notes",
    "pending_chat_actions", "pending_chat_messages", "chat_members", "jobs",
    "webhook_events", "data_export_requests", "data_deletion_requests",
)
POSTGRES_KEPT_TABLES = ("tenant_scopes", "tenant_memberships", "users")

# SQLite: (table, WHERE clause); every ? is the chat's id.
SQLITE_PURGE = (
    ("retrieval_candidates",
     "retrieval_run_id IN (SELECT id FROM retrieval_runs WHERE user_id = ?)"
     " OR note_id IN (SELECT id FROM notes WHERE user_id = ?)"),
    ("retrieval_runs", "user_id = ?"),
    ("dialogue_references", "user_id = ?"),
    ("temporal_items", "user_id = ?"),
    ("learned_memories", "user_id = ?"),
    ("tool_executions", "user_id = ?"),
    ("tool_proposals", "user_id = ?"),
    ("conversation_turns", "user_id = ?"),
    ("conversation_sessions", "user_id = ?"),
    ("conversation_events", "user_id = ?"),
    ("conversation_contexts", "user_id = ?"),
    ("assistant_tasks", "user_id = ?"),
    ("pending_actions", "user_id = ?"),
    ("response_receipts", "user_id = ?"),
    ("operation_log", "user_id = ?"),
    ("delivery_attempts", "outbox_id IN (SELECT id FROM delivery_outbox WHERE user_id = ?)"),
    ("delivery_outbox", "user_id = ?"),
    ("outbound_reminder_messages", "scope_id = ?"),
    ("outbound_note_messages", "scope_id = ?"),
    ("ledger_budget_alerts", "scope_id = ?"),
    ("ledger_budgets", "scope_id = ?"),
    ("ledger_category_rules", "scope_id = ?"),
    ("ledger_entries", "scope_id = ?"),
    ("storage_deletions", "user_id = ?"),
    ("note_assets", "user_id = ?"),
    ("content_chunks_fts", "chunk_id IN (SELECT id FROM content_chunks WHERE user_id = ?)"),
    ("content_chunks", "user_id = ?"),
    ("reminders", "user_id = ?"),
    ("notes_fts", "note_id IN (SELECT id FROM notes WHERE user_id = ?)"),
    ("notes", "user_id = ?"),
    ("pending_chat_actions", "scope_id = ?"),
    ("pending_chat_messages", "scope_id = ?"),
    ("chat_members", "scope_id = ?"),
)


def deletion_state(database: Any, user_id: str) -> dict[str, Any] | None:
    return database.get_conversation_context(user_id, DELETION_KEY,
                                             max_age_minutes=STATE_MINUTES)


def scheduled_for(state: dict[str, Any] | None) -> datetime | None:
    if not state or state.get("state") != "scheduled":
        return None
    try:
        moment = datetime.fromisoformat(str(state.get("execute_after")))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


class StoreNotEmptied(RuntimeError):
    """Some originals are still in the store; nothing else was deleted, so
    the notes still say where they are for the next try."""

    def __init__(self, left: list[int]) -> None:
        super().__init__(f"{len(left)} originals are still in the store")
        self.left = left


async def delete_everything(database: Any, telegram: Any, settings: Any,
                            user_id: str, *, store_must_empty: bool = True) -> dict[str, int]:
    """Remove one person's data now; what was removed, by table. The
    originals go first, while the notes still say where they are: one that
    cannot be removed (Telegram down, flood control) stops the deletion
    (StoreNotEmptied) unless store_must_empty is False -- the last try,
    which goes on and logs the ids of what is left for the channel's owner."""

    if not str(user_id).startswith("U"):
        raise ValueError("Only a chat with one person deletes its data")
    removed, overwritten, left = 0, 0, []
    for message_id in database.scope_storage_message_ids(user_id):
        try:
            outcome = await telegram.delete_message(int(message_id))
        except Exception:
            LOGGER.warning("An original could not be removed from the store", exc_info=True)
            left.append(int(message_id))
            continue
        removed += 1
        overwritten += outcome == "overwritten"
    if left and store_must_empty:
        raise StoreNotEmptied(left)
    if left:
        LOGGER.warning("data deletion: originals left in the store channel message_ids=%s", left)
    note_ids = [int(note["id"]) for note in database.list_active_notes(user_id)
                if note.get("id") is not None]
    counts = database.purge_scope(user_id)
    counts["telegram_originals"] = removed
    counts["telegram_overwritten"] = overwritten
    counts["telegram_left"] = len(left)
    _remove_files(settings, user_id, note_ids)
    return counts


def _remove_files(settings: Any, user_id: str, note_ids: list[int]) -> None:
    from pathlib import Path

    from app.data_export import export_dir, export_path

    prefix = export_path(settings, user_id, 0).name.split("-")[0]
    folder = export_dir(settings)
    if folder.exists():
        for path in folder.glob(f"{prefix}-*.zip"):
            path.unlink(missing_ok=True)
    # Cached originals live for a download link's ten minutes anyway
    # (DownloadCache: <note id>.bin).
    cache = Path(settings.download_cache_dir)
    for note_id in note_ids:
        (cache / f"{note_id}.bin").unlink(missing_ok=True)


_TAIL = f"每天的資料庫備份會在 {BACKUP_DAYS} 天內輪替掉。之後再傳訊息，Nota 會從頭開始。"
DONE_TEXT = ("已依你的要求刪除你在 Nota 的所有資料：記事與照片、提醒、帳、記得的事與對話紀錄，"
             "檔案原檔也已從 Nota 的儲存區移除。" + _TAIL)
# Removing the originals is tried this many times, ten minutes apart, before
# the rest is deleted anyway and what is left is said.
STORE_TRIES = 6


def done_text(counts: dict[str, int]) -> str:
    """What was done, as it was: an original left in the store is said."""

    left = int(counts.get("telegram_left") or 0)
    if not left:
        return DONE_TEXT
    return ("已依你的要求刪除你在 Nota 的所有資料：記事與照片、提醒、帳、記得的事與對話紀錄。"
            f"另有 {left} 個檔案原檔沒能從 Nota 的儲存區移除，已記錄下來交給管理者處理。" + _TAIL)


async def run_due_deletions(database: Any, telegram: Any, line: Any, settings: Any,
                            now: datetime | None = None) -> int:
    """Carry out the deletions whose week is up; how many."""

    now = now or datetime.now(UTC)
    done = 0
    for scope in database.list_user_ids():
        scope = str(scope)
        if not scope.startswith("U"):
            continue
        try:
            state = deletion_state(database, scope)
            due = scheduled_for(state)
        except Exception:
            LOGGER.warning("Could not read a deletion request", exc_info=True)
            continue
        if state is None or due is None or due > now:
            continue
        tries = int(state.get("store_tries") or 0) + 1
        try:
            counts = await delete_everything(database, telegram, settings, scope,
                                             store_must_empty=tries < STORE_TRIES)
        except StoreNotEmptied as error:
            LOGGER.warning("data deletion: %s originals not removed yet (try %s of %s)",
                           len(error.left), tries, STORE_TRIES)
            try:
                # Not over a 「…」 said meanwhile.
                if scheduled_for(deletion_state(database, scope)) == due:
                    database.set_conversation_context(scope, DELETION_KEY,
                                                      {**state, "store_tries": tries})
            except Exception:
                LOGGER.warning("Could not count a deletion try", exc_info=True)
            continue
        except Exception:
            LOGGER.exception("A scheduled deletion failed; it stays scheduled")
            continue
        done += 1
        LOGGER.info("data deletion done tables=%s", {k: v for k, v in counts.items() if v})
        try:
            await line.push_text(scope, done_text(counts))
        except Exception:
            LOGGER.warning("The deletion was done but could not be told", exc_info=True)
    return done


def grace_end(now: datetime | None = None) -> datetime:
    return (now or datetime.now(UTC)) + timedelta(days=GRACE_DAYS)

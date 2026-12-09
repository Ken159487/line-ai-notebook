"""「…」: everything Nota keeps for one person, in one ZIP (r166).

The user (2026-11-28) asked for the half-built data export (governance.py's
request queue, which nothing called and nothing carried out) to be made
real. It reads only through the database methods every other part of Nota
already uses, so it changes nothing it reads:

- notes.csv: every note (text, summary, link, file name, when saved);
- reminders.csv: every reminder, waiting or done;
- ledger.csv: every ledger entry;
- budgets.csv: the monthly budgets (r170);
- memories.csv: what Nota remembers (habits, own words, facts);
- files/: the original photos and files, from the Telegram store, up to
  MAX_FILES_BYTES in all (the rest are listed in README.txt);
- README.txt: what each file holds.

The ZIP is written under data/exports and served by a signed link for
EXPORT_TTL_SECONDS (/export/<token>); older ones are removed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from app.security import DownloadSigner

LOGGER = logging.getLogger(__name__)

EXPORT_SALT = "nota-data-export"
EXPORT_TTL_SECONDS = 24 * 60 * 60
MAX_FILES_BYTES = 100 * 1024 * 1024
_SAFE_NAME_RE = re.compile(r"[^\w.\-（）() 㐀-鿿]+")


@dataclass
class ExportSummary:
    notes: int = 0
    reminders: int = 0
    ledger: int = 0
    budgets: int = 0
    memories: int = 0
    files: int = 0
    files_bytes: int = 0
    files_left_out: list[str] = field(default_factory=list)
    path: Path | None = None


def export_signer(settings: Any) -> DownloadSigner:
    return DownloadSigner(settings.download_signing_key, EXPORT_TTL_SECONDS, salt=EXPORT_SALT)


def export_dir(settings: Any) -> Path:
    return Path(settings.data_dir) / "exports"


def export_path(settings: Any, user_id: str, number: int) -> Path:
    owner = hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:16]
    return export_dir(settings) / f"{owner}-{number}.zip"


def remove_old_exports(settings: Any, now: datetime | None = None) -> int:
    """Delete exports past their link's life; how many were removed."""

    folder = export_dir(settings)
    if not folder.exists():
        return 0
    cutoff = (now or datetime.now(UTC)).timestamp() - EXPORT_TTL_SECONDS
    removed = 0
    for path in folder.glob("*.zip"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _csv(rows: list[dict[str, Any]], columns: list[str]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_text(row.get(column)) for column in columns])
    # A BOM so that Excel opens the Chinese as Chinese.
    return ("﻿" + buffer.getvalue()).encode("utf-8")


def _safe_name(name: str, fallback: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name or "").strip(" ._")
    return (cleaned or fallback)[:80]


NOTE_COLUMNS = ["id", "kind", "created_at", "file_name", "mime_type", "summary",
                "original_text", "extracted_text", "tags_json", "status"]
REMINDER_COLUMNS = ["id", "status", "due_at", "content", "original_time_text", "created_at"]
LEDGER_COLUMNS = ["id", "occurred_on", "kind", "amount", "category", "subcategory", "item",
                  "merchant", "account", "status", "created_at"]
MEMORY_COLUMNS = ["kind", "memory_key", "memory_value", "evidence_text", "created_at",
                  "updated_at"]
BUDGET_COLUMNS = ["category", "amount"]


async def build_export(
    database: Any, telegram: Any, user_id: str, path: Path, *, now: datetime | None = None
) -> ExportSummary:
    """Write the ZIP for one person to `path` and say what went in."""

    now = now or datetime.now(UTC)
    summary = ExportSummary(path=path)
    notes = list(database.list_active_notes(user_id))
    notes.sort(key=lambda note: _text(note.get("created_at")))
    reminders = list(database.reminders_between(
        user_id, datetime(2000, 1, 1, tzinfo=UTC), datetime(2100, 1, 1, tzinfo=UTC)))
    ledger_rows = []
    if hasattr(database, "ledger_entries_between"):
        for entry in database.ledger_entries_between(user_id, date(2000, 1, 1), date(2100, 1, 1)):
            row = dict(entry)
            row["amount"] = int(row.get("amount_minor") or 0) / 100
            ledger_rows.append(row)
    memories = list(database.list_learned_memories(user_id, limit=100)) if hasattr(
        database, "list_learned_memories") else []
    budgets = [{"category": b["category"], "amount": int(b["amount_minor"]) / 100}
               for b in database.list_ledger_budgets(user_id)] if hasattr(
        database, "list_ledger_budgets") else []
    summary.budgets = len(budgets)
    summary.notes, summary.reminders = len(notes), len(reminders)
    summary.ledger, summary.memories = len(ledger_rows), len(memories)

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("notes.csv", _csv(notes, NOTE_COLUMNS))
        archive.writestr("reminders.csv", _csv(reminders, REMINDER_COLUMNS))
        archive.writestr("ledger.csv", _csv(ledger_rows, LEDGER_COLUMNS))
        archive.writestr("memories.csv", _csv(memories, MEMORY_COLUMNS))
        archive.writestr("budgets.csv", _csv(budgets, BUDGET_COLUMNS))
        for note in notes:
            file_id = note.get("telegram_file_id")
            if not file_id or telegram is None:
                continue
            size = int(note.get("file_size") or 0)
            name = _safe_name(str(note.get("file_name") or ""), f"note-{note.get('id')}")
            label = f"{note.get('id')}-{name}"
            if summary.files_bytes + size > MAX_FILES_BYTES:
                summary.files_left_out.append(label)
                continue
            try:
                content, _ = await telegram.get_file_bytes(str(file_id))
            except Exception:
                LOGGER.warning("An original was not added to the export", exc_info=True)
                summary.files_left_out.append(label)
                continue
            if summary.files_bytes + len(content) > MAX_FILES_BYTES:
                summary.files_left_out.append(label)
                continue
            archive.writestr(f"files/{label}", content)
            summary.files += 1
            summary.files_bytes += len(content)
        archive.writestr("README.txt", _readme(summary, now))
    partial.replace(path)
    return summary


def _readme(summary: ExportSummary, now: datetime) -> str:
    lines = [
        "Nota 匯出的資料",
        f"匯出時間（UTC）：{now:%Y-%m-%d %H:%M}",
        "",
        f"notes.csv      記事 {summary.notes} 筆（文字、摘要、檔名、存的時間）",
        f"reminders.csv  提醒 {summary.reminders} 筆（等待中與已完成的）",
        f"ledger.csv     帳 {summary.ledger} 筆（金額以元為單位）",
        f"memories.csv   記得的事 {summary.memories} 項（習慣、用語、說過的事）",
        f"budgets.csv    每月預算 {summary.budgets} 項（金額以元為單位，分類空白是總預算）",
        f"files/         照片與檔案原檔 {summary.files} 個（檔名開頭是記事編號）",
        "",
        "CSV 用 UTF-8 存，Excel 可以直接開。",
    ]
    if summary.files_left_out:
        lines += ["", f"超過 {MAX_FILES_BYTES // (1024 * 1024)} MB 或讀不到、沒有放進來的原檔"
                  "（可以在 Nota 裡用編號或內容再找一次）："]
        lines += [f"- {label}" for label in summary.files_left_out]
    return "\n".join(lines) + "\n"


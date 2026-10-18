"""Durable per-message measurements (r111).

The Pi keeps its system journal in memory (/run/log/journal), so every
reboot erased the message_timing and intent_shadow lines -- the data the
open proposals (save-first for media, local intents, lower token caps) were
waiting to accumulate. The same records now also go, one JSON object per
line, to data/metrics/<kind>-YYYY-MM-DD.jsonl, which lives on the SSD.

Only ids, labels, durations and sizes: never message text. Files older than
KEEP_DAYS are removed. Recording never raises into the caller.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from app.reminders import TAIPEI

LOGGER = logging.getLogger(__name__)
KEEP_DAYS = 90
_LOCK = threading.Lock()
_pruned_on: dict[Path, date] = {}


def metrics_dir(settings: Any) -> Path:
    return Path(settings.data_dir) / "metrics"


def append(
    folder: Path, kind: str, record: dict[str, Any], *, now: datetime | None = None
) -> None:
    try:
        moment = now or datetime.now(TAIPEI)
        line = json.dumps(
            {"at": moment.isoformat(timespec="seconds"), **record}, ensure_ascii=False
        )
        with _LOCK:
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f"{kind}-{moment:%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as out:
                out.write(line + "\n")
            if _pruned_on.get(folder) != moment.date():
                _prune(folder, moment.date())
                _pruned_on[folder] = moment.date()
    except Exception:
        LOGGER.warning("Could not record a %s measurement", kind, exc_info=True)


def _prune(folder: Path, today: date) -> None:
    oldest = today - timedelta(days=KEEP_DAYS)
    for path in folder.glob("*-????-??-??.jsonl"):
        try:
            day = date.fromisoformat(path.stem[-10:])
        except ValueError:
            continue
        if day < oldest:
            path.unlink(missing_ok=True)


def read(folder: Path, kind: str) -> list[dict[str, Any]]:
    """Every record of one kind, oldest first (for reports and tests)."""

    records = []
    for path in sorted(folder.glob(f"{kind}-????-??-??.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records

"""Summarise Nota's durable measurements (r111).

usage: python scripts/metrics_report.py [METRICS_DIR] [--days N]

Reads data/metrics/*.jsonl and prints counts and percentiles only: reply
time per intent, time and failures per AI call and provider, and how often
the local intent guess agreed with the remote one.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path


def _records(folder: Path, kind: str, since: date) -> list[dict]:
    rows = []
    for path in sorted(folder.glob(f"{kind}-????-??-??.jsonl")):
        if date.fromisoformat(path.stem[-10:]) < since:
            continue
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows


def _pct(values: list[float], share: float) -> float | None:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))] if ordered else None


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = Path(args[0] if args else "data/metrics")
    days = int(sys.argv[sys.argv.index("--days") + 1]) if "--days" in sys.argv else 30
    since = date.today() - timedelta(days=days)

    timings = _records(folder, "message_timing", since)
    print(f"messages: {len(timings)} in the last {days} days")
    by_intent: dict[str, list[float]] = defaultdict(list)
    for row in timings:
        if row.get("reply_ms") is not None:
            by_intent[f"{row.get('kind')}/{row.get('intent')}"].append(row["reply_ms"])
    for key, values in sorted(by_intent.items(), key=lambda kv: -len(kv[1])):
        print(f"  reply {key}: n={len(values)} p50={_pct(values, .5)} p90={_pct(values, .9)}")

    calls: dict[str, list[dict]] = defaultdict(list)
    for row in timings:
        for call in row.get("calls") or []:
            calls[f"{call['op']}:{call['provider']}"].append(call)
    print("calls:")
    for key, items in sorted(calls.items(), key=lambda kv: -sum(c["ms"] for c in kv[1])):
        ms = [c["ms"] for c in items]
        fails = sum(1 for c in items if not c.get("ok", True))
        print(f"  {key}: n={len(items)} p50={_pct(ms, .5)} p90={_pct(ms, .9)} failed={fails}")

    shadow = _records(folder, "intent_shadow", since)
    agree = sum(1 for row in shadow if row.get("agree"))
    print(f"intent shadow: {agree}/{len(shadow)} agree")
    confident = [row for row in shadow if row.get("share", 0) >= 0.8]
    if confident:
        sure = sum(1 for row in confident if row.get("agree"))
        print(f"  share >= 0.8: {sure}/{len(confident)} agree")


if __name__ == "__main__":
    main()

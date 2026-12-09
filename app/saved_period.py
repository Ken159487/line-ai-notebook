"""When something was saved, as a search says it (r163): 「…」
「…」「…」「…」.

Item 6 of the open-source comparison (docs/ai/OSS_COMPARISON_2026-11-28.md):
mem0 ranks memories by time as well as meaning. Nota's search ranked by
words and meaning only, so 「…」 counted for nothing. The time is
read here, locally; the search puts what was saved then first and keeps the
rest after it -- a misremembered month must not hide the note. The words of
time are taken out of what is searched for.

Only a period followed by 的 (with 存／傳／拍… before it, or not) counts:
「…」「…」. Times are Taipei time; a week starts on Monday.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.reminders import TAIPEI

_NUMBERS = {
    "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
    "九": 9, "十": 10, "十一": 11, "十二": 12,
}
_SAVED_RE = re.compile(
    r"(?P<period>今天|今日|昨天|昨日|前天|這週|這周|本週|本周|這禮拜|這個禮拜|上週|上周|上禮拜|"
    r"上個禮拜|這個月|本月|上個月|上月|前陣子|前幾天|最近(?P<days>[1-9][0-9]?|十|[一二兩三四五六七八九])天|"
    r"最近|(?:(?P<year>20\d{2})年)?(?P<month>1[0-2]|0?[1-9]|十[一二]?|[一二三四五六七八九])月份?)"
    r"(?:初|底|中)?(?:我|你)?(?:有)?(?:存|傳|拍|記|寄|貼|丟|收|轉)?(?:給你|進來|下來|起來|過)?的"
)
# How far back 「…」「…」「…」 reach.
RECENT_DAYS = 14
FEW_DAYS = 7
WHILE_AGO_DAYS = 45


@dataclass(frozen=True)
class SavedPeriod:
    label: str
    start: datetime
    end: datetime
    span: tuple[int, int]


def _number(text: str) -> int:
    return int(text) if text.isdigit() else _NUMBERS[text]


def _month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1, tzinfo=TAIPEI)


def _next_month(first: datetime) -> datetime:
    return _month_start(first.year + 1, 1) if first.month == 12 else _month_start(
        first.year, first.month + 1
    )


def saved_period(text: str, now: datetime | None = None) -> SavedPeriod | None:
    """The period a search names for when the thing was saved, or None."""

    match = _SAVED_RE.search(text or "")
    if match is None:
        return None
    now = (now or datetime.now(TAIPEI)).astimezone(TAIPEI)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    tomorrow = today + timedelta(days=1)
    period = match.group("period")
    monday = today - timedelta(days=today.weekday())
    if period in {"今天", "今日"}:
        start, end = today, tomorrow
    elif period in {"昨天", "昨日"}:
        start, end = today - timedelta(days=1), today
    elif period == "前天":
        start, end = today - timedelta(days=2), today - timedelta(days=1)
    elif period in {"這週", "這周", "本週", "本周", "這禮拜", "這個禮拜"}:
        start, end = monday, tomorrow
    elif period in {"上週", "上周", "上禮拜", "上個禮拜"}:
        start, end = monday - timedelta(weeks=1), monday
    elif period in {"這個月", "本月"}:
        start, end = _month_start(today.year, today.month), tomorrow
    elif period in {"上個月", "上月"}:
        this_month = _month_start(today.year, today.month)
        start = _month_start(this_month.year - 1, 12) if this_month.month == 1 else (
            _month_start(this_month.year, this_month.month - 1)
        )
        end = this_month
    elif period == "前幾天":
        start, end = today - timedelta(days=FEW_DAYS), today
    elif period == "前陣子":
        start, end = today - timedelta(days=WHILE_AGO_DAYS), today - timedelta(days=3)
    elif period == "最近":
        start, end = today - timedelta(days=RECENT_DAYS - 1), tomorrow
    elif match.group("days"):
        days = _number(match.group("days"))
        start, end = today - timedelta(days=days - 1), tomorrow
    else:
        month = _number(match.group("month"))
        year = int(match.group("year")) if match.group("year") else today.year
        if not match.group("year") and month > today.month:
            year -= 1
        start = _month_start(year, month)
        end = min(_next_month(start), tomorrow)
        if start >= tomorrow:
            return None
    return SavedPeriod(period, start, end, match.span())


def without_period(text: str, period: SavedPeriod) -> str:
    """The search words without 「…」, when anything is left."""

    start, end = period.span
    rest = (text[:start] + " " + text[end:]).strip()
    rest = re.sub(r"\s+", " ", rest)
    return rest if len(re.sub(r"\s+", "", rest)) >= 2 else text


def saved_in(note: dict, period: SavedPeriod) -> bool:
    value = note.get("created_at")
    if isinstance(value, datetime):
        moment = value
    else:
        try:
            moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return period.start <= moment < period.end


def saved_first(hits: list, period: SavedPeriod) -> list:
    """Hits saved in the period first, each group in its own order."""

    inside = [hit for hit in hits if saved_in(getattr(hit, "note", {}) or {}, period)]
    if not inside:
        return hits
    return inside + [hit for hit in hits if hit not in inside]

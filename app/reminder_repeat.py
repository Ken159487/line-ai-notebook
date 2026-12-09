"""Repeating reminders (r115): 「…」.

A rule lives in the reminder's own resolution JSON, so neither database
needs a new column::

    {"every": "day" | "week" | "month", "hour": 8, "minute": 0,
     "days": [0, 2, 4],   # weeks only; Monday is 0
     "day": 5}            # months only; a month without that day uses its last

One reminder row is the whole series. Each time its delivery is sent (or
finally fails) the same row moves to the next time and gets a new
delivery, so 「…」 stops the series and its number never changes.
Times are Taipei time.
"""

from __future__ import annotations

import calendar
import json
import re
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Any

from app.colloquial import informal_times
from app.reminders import (
    _DAY_OFFSETS,
    _DAY_PATTERNS,
    _PERIOD_RE,
    _RELATIVE_RE,
    _REMINDER_TERMS,
    _RESCHEDULE_TERMS,
    _TIME_RE,
    TAIPEI,
    _adjust_hour,
    _clock_details,
    _is_cancel_request,
    _normalize,
    colloquial_reminder,
    format_due_at,
    parse_reminder_command,
)

_WEEKDAY_NAMES = "一二三四五六日"
_EVERY = {"day", "week", "month"}


def clock_label(hour: int, minute: int) -> str:
    """「…」 -- format_due_at's wording without the day."""

    moment = datetime(2000, 1, 3, hour, minute, tzinfo=TAIPEI)
    return re.sub(r"^今天", "", format_due_at(moment, now=moment))


@dataclass(frozen=True, slots=True)
class RepeatRule:
    every: str
    hour: int
    minute: int
    days: tuple[int, ...] = ()
    day: int = 0

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"every": self.every, "hour": self.hour, "minute": self.minute}
        if self.every == "week":
            data["days"] = list(self.days)
        if self.every == "month":
            data["day"] = self.day
        return data

    @classmethod
    def from_dict(cls, data: Any) -> RepeatRule | None:
        if not isinstance(data, dict):
            return None
        try:
            every = str(data["every"])
            hour, minute = int(data["hour"]), int(data["minute"])
            if every not in _EVERY or not (0 <= hour < 24 and 0 <= minute < 60):
                return None
            if every == "week":
                days = tuple(sorted({int(day) for day in data["days"]}))
                if not days or any(day not in range(7) for day in days):
                    return None
                return cls(every, hour, minute, days=days)
            if every == "month":
                day = int(data["day"])
                return cls(every, hour, minute, day=day) if 1 <= day <= 31 else None
            return cls(every, hour, minute)
        except (KeyError, TypeError, ValueError):
            return None

    def with_time(self, hour: int, minute: int) -> RepeatRule:
        return replace(self, hour=hour, minute=minute)

    def falls_on(self, day: date) -> bool:
        if self.every == "week":
            return day.weekday() in self.days
        if self.every == "month":
            return day.day == min(self.day, calendar.monthrange(day.year, day.month)[1])
        return True

    def next_after(self, moment: datetime) -> datetime:
        """The first time of the series strictly after ``moment``."""

        local = moment.astimezone(TAIPEI)
        for offset in range(63):  # a monthly rule comes round within 62 days
            day = local.date() + timedelta(days=offset)
            if self.falls_on(day):
                at = datetime(day.year, day.month, day.day, self.hour, self.minute, tzinfo=TAIPEI)
                if at > local:
                    return at
        raise ValueError(f"no next time for {self.as_dict()}")

    def days_label(self) -> str:
        if self.every == "week":
            if self.days == (0, 1, 2, 3, 4):
                return "平日（週一到週五）"
            if self.days == (5, 6):
                return "週末"
            return "每週" + "、".join(_WEEKDAY_NAMES[day] for day in self.days)
        if self.every == "month":
            return f"每月 {self.day} 日"
        return "每天"

    def label(self) -> str:
        """「…」「…」."""

        text = f"{self.days_label()}{clock_label(self.hour, self.minute)}"
        if self.every == "month" and self.day > 28:
            text += f"（沒有 {self.day} 日的月份在月底）"
        return text


def repeat_of(resolution: Any) -> RepeatRule | None:
    """The rule kept in a reminder's resolution (a dict or its JSON text)."""

    if isinstance(resolution, str):
        try:
            resolution = json.loads(resolution or "{}")
        except json.JSONDecodeError:
            return None
    if not isinstance(resolution, dict):
        return None
    return RepeatRule.from_dict(resolution.get("repeat"))


def reminder_repeat(reminder: dict[str, Any] | None) -> RepeatRule | None:
    if not reminder:
        return None
    return repeat_of(reminder.get("resolution_json") or reminder.get("resolution"))


def with_series(payload: dict[str, Any], resolution: Any, reminder_id: Any) -> dict[str, Any]:
    """A delivery payload that also names its series, for the 「…」 card."""

    rule = repeat_of(resolution)
    if rule is None or reminder_id is None:
        return payload
    return {**payload, "repeat": rule.as_dict(), "reminder_id": int(reminder_id)}


def moved_series(rule: RepeatRule, due: datetime) -> tuple[RepeatRule, datetime]:
    """改時間 on a series: the time of day follows the new time; the days stay
    the series' own, so the next time is the first of them from ``due`` on."""

    local = due.astimezone(TAIPEI)
    moved = rule.with_time(local.hour, local.minute)
    return moved, moved.next_after(local - timedelta(seconds=1))


@dataclass(frozen=True, slots=True)
class RepeatRequest:
    """What a message asked for. ``missing`` names what it left out:
    "" (complete), "time", "content", "day" or "unsupported"."""

    rule: RepeatRule | None
    content: str
    first_due: datetime | None
    missing: str
    days_label: str
    draft: RepeatRule | None = None  # the days, before a time is known (r116)
    period: str = ""  # 「…」 said without a clock
    after: datetime | None = None  # the series starts after this
    # r140: 「…」 names no day; what it did say
    # (week or month, the clock) is kept while Nota asks which day.
    every: str = ""
    clock: tuple[int, int] | None = None


def period_of(text: str) -> str:
    match = _PERIOD_RE.search(text)
    return match.group(0) if match else ""


def clock_of(text: str, period_hint: str = "") -> tuple[int, int] | None:
    """「…」「…」 as (hour, minute). A period said earlier
    (「…」, then 「…」) applies when this text names none;
    a clock without any period is taken as written (「…」 is 8:00).
    r142: informal clocks first -- 「…」「…」「…」 -- as the
    one-off parser reads them (「…」 was 9 in the morning).
    r148: the weekday is not part of the hour -- 「…」 was 17:00
    where the model's reading of a repeat took its clock from the words."""

    text = _WEEKDAY_WORDS_RE.sub(" ", informal_times(text))
    hour, minute, _ = _clock_details(text)
    if hour is None:
        return None
    period = period_of(text) or period_hint
    if period:
        hour = _adjust_hour(hour, period)
    hour = 0 if hour == 24 else hour
    minute = minute or 0
    if not (0 <= hour < 24 and 0 <= minute < 60):
        return None
    return hour, minute


def clock_is_open(text: str) -> bool:
    """r149: the words name an hour but not the part of the day (「…」,
    not 「…」「…」「…」), so a morning and an evening reading of
    it can both be right."""

    hour, _, ambiguous = _clock_details(_WEEKDAY_WORDS_RE.sub(" ", informal_times(text)))
    return hour is not None and ambiguous


def without_clock(text: str) -> str:
    """r149: 「…」 as 「…」 -- a model may put the clock in
    its repeat words, and Nota adds the clock itself (it became 9:09)."""

    return _PERIOD_RE.sub("", _TIME_RE.sub("", informal_times(text))).strip()


_WEEK = r"(?:週|周|星期|禮拜)"
_DAY_CHARS = "一二三四五六日天"
# r148: 「…」「…」「…」 -- days, taken out before the
# clock is read. Days run together only with a mark between them: in
# 「…」 the 三 is the hour.
_WEEKDAY_WORDS_RE = re.compile(
    rf"{_WEEK}[{_DAY_CHARS}](?:(?:[、,，和跟及與]|到|至|~|～|-){_WEEK}?[{_DAY_CHARS}])*"
)
_KINDS = (
    ("weekdays", re.compile(rf"(?:每個?)?(?:平日|工作日)|每?{_WEEK}一(?:到|至|~|～|-){_WEEK}?五")),
    # r149: not 「…」「…」 -- one weekend (reminders._WEEKDAY_RE).
    ("weekend", re.compile(r"(?<![這下上本個])(?:每個?)?(?:週末|周末)")),
    ("week", re.compile(
        rf"每個?{_WEEK}(?P<days>[{_DAY_CHARS}](?:[、,，和跟及與]?{_WEEK}?[{_DAY_CHARS}])*)"
    )),
    ("month", re.compile(r"每個?月的?(?P<day>[0-9]{1,2}|[一二三四五六七八九十]{1,3})(?:號|日)")),
    ("day", re.compile(r"每天|每日|天天|每一天|每晚")),
)
_LOOSE_RE = re.compile(rf"每個?{_WEEK}|每個?月")
_INTERVAL_RE = re.compile(
    r"每隔|每(?:[0-9]+|[兩二三四五六七八九十]+)個?(?:小時|鐘頭|分鐘|天|週|周|星期|禮拜|月)"
)
_START_RE = re.compile(r"從?(?P<day>大後天|今天|明天|後天)(?:開始|起)")
_FILLER_RE = re.compile(r"以後|之後|從現在開始|從現在起")
_VERB_RE = re.compile(r"提醒|通知|叫醒|叫|喊|敲")
_CHINESE_NUMBERS = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _month_day(text: str) -> int:
    if text.isdigit():
        return int(text)
    if text.startswith("十"):
        return 10 + _CHINESE_NUMBERS.get(text[1:], 0)
    if "十" in text:
        tens, _, ones = text.partition("十")
        return _CHINESE_NUMBERS[tens] * 10 + _CHINESE_NUMBERS.get(ones, 0)
    return _CHINESE_NUMBERS[text]


def _rule_days(kind: str, match: re.Match[str]) -> tuple[str, int, tuple[int, ...]]:
    if kind == "weekdays":
        return "week", 0, (0, 1, 2, 3, 4)
    if kind == "weekend":
        return "week", 0, (5, 6)
    if kind == "week":
        chars = re.sub(rf"[、,，和跟及與]|{_WEEK}", "", match.group("days"))
        return "week", 0, tuple(sorted({_WEEKDAY_NAMES.index("日" if c == "天" else c)
                                         for c in chars}))
    if kind == "month":
        return "month", _month_day(match.group("day")), ()
    return "day", 0, ()


def parse_repeat_reminder(text: str, now: datetime | None = None) -> RepeatRequest | None:
    """A request for a repeating reminder, or None for anything else.

    The repeat words must come before 「…」 or right after 「…」:
    「…」 is a one-off about a weekly report. Questions,
    cancellations, changes and a one-off day (「…」)
    are left to the reminder flow as before."""

    compact = colloquial_reminder(re.sub(r"\s+", "", _normalize(text)))  # r119
    if not any(term in compact for term in _REMINDER_TERMS):
        return None
    if compact.endswith(("嗎", "?", "？")) or "為什麼" in compact or "怎麼" in compact:
        return None
    if _is_cancel_request(compact) or any(term in compact for term in _RESCHEDULE_TERMS):
        return None
    verb = _VERB_RE.search(compact)
    if verb is None:
        return None

    def placed(match: re.Match[str]) -> bool:
        if match.start() < verb.start():
            return True
        if match.start() < verb.end():
            return False
        between = compact[verb.end() : match.start()]
        return re.fullmatch(r"(?:我們|我|大家)?要?", between) is not None

    interval = _INTERVAL_RE.search(compact)
    if interval is not None and placed(interval):
        return RepeatRequest(None, "", None, "unsupported", "")
    found = next(
        (
            (kind, match)
            for kind, pattern in _KINDS
            for match in [pattern.search(compact)]
            if match is not None and placed(match)
        ),
        None,
    )
    local_now = (now or datetime.now(TAIPEI)).astimezone(TAIPEI)
    if found is None:
        loose = _LOOSE_RE.search(compact)
        if loose is not None and placed(loose):
            # r140: keep what it did say -- the clock and what to remind.
            rest = _FILLER_RE.sub("", compact[: loose.start()] + compact[loose.end():])
            command = parse_reminder_command(rest, now=local_now)
            content = (command.content if command.action == "set" else "").strip()
            content = re.sub(r"^(?:都|也|要|記得)+", "", content).strip()
            return RepeatRequest(
                None, content, None, "day", loose.group(0), period=period_of(rest),
                every="month" if "月" in loose.group(0) else "week", clock=clock_of(rest),
            )
        return None
    kind, match = found
    every, month_day, days = _rule_days(kind, match)
    if every == "month" and not 1 <= month_day <= 31:
        return None
    rest = compact[: match.start()] + ("晚上" if match.group(0) == "每晚" else "") + compact[
        match.end():
    ]
    after = local_now
    start = _START_RE.search(rest)
    if start is not None:
        offset = _DAY_OFFSETS[start.group("day")]
        first_day = local_now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
            days=offset
        )
        after = max(local_now, first_day - timedelta(microseconds=1))
        rest = rest[: start.start()] + rest[start.end():]
    rest = _FILLER_RE.sub("", rest)
    if _RELATIVE_RE.search(rest) or any(pattern.search(rest) for pattern in _DAY_PATTERNS):
        return None

    draft = RepeatRule(every, 0, 0, days=days, day=month_day)
    days_label = draft.days_label()
    command = parse_reminder_command(rest, now=local_now)
    content = (command.content if command.action == "set" else "").strip()
    content = re.sub(r"^(?:都|也|要|記得)+", "", content).strip()
    clock = clock_of(rest)
    if clock is None:
        if _clock_details(rest)[0] is not None:
            return None  # a clock that is not a time of day
        return RepeatRequest(
            None, content, None, "time", days_label, draft, period_of(rest), after
        )
    rule = draft.with_time(*clock)
    missing = "" if content else "content"
    first_due = rule.next_after(after)
    return RepeatRequest(rule, content, first_due, missing, days_label, draft, "", after)


_ANSWER_TAIL_RE = re.compile(
    r"(?:的)?(?:(?:早上|上午|中午|下午|晚上|傍晚|凌晨|半夜|早|晚)"
    r"|[0-9０-９一二兩三四五六七八九十]+(?:點|:|：)).*|(?:都|也)?(?:好|可以|吧)?"
)


def days_answer(text: str) -> tuple[str, int, tuple[int, ...]] | None:
    """r140: the days said in answer to 「…」 or 「…」 --
    「…」「…」「…」「…」「…」「…」「…」 -- as
    (every, month day, weekdays), read from the start of the answer; None
    when it names none."""

    compact = re.sub(r"\s+", "", _normalize(text))
    compact = re.sub(r"^(?:那就|那|就|嗯|恩|喔|改成|是)+", "", compact)
    compact = re.sub(r"[。.!！~～]+$", "", compact)
    for candidate in (compact, f"每{compact}", f"每週{compact}", f"每月{compact}"):
        for kind, pattern in _KINDS:
            match = pattern.match(candidate)
            # After the days only a time may follow: 「…」 is not Monday.
            if match is None or not _ANSWER_TAIL_RE.fullmatch(candidate[match.end():]):
                continue
            every, month_day, days = _rule_days(kind, match)
            if every == "month" and not 1 <= month_day <= 31:
                return None
            return every, month_day, days
    return None

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from app.colloquial import (
    ADVANCE_RE,
    CLEAR_REMINDER_RE,
    NEGATION_RE,
    PREFIX_FILLER_RE,
    REPEAT_WORDS_RE,
    SPAN_RE,
    SPOKEN_REMINDER_RE,
    TRAILING_REQUEST_RE,
    WAKE_ME_RE,
    informal_times,
    spoken_times,
)

TAIPEI = ZoneInfo("Asia/Taipei")
ReminderAction = Literal["none", "set", "cancel", "reschedule", "list"]

_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
_CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "兩": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
# r150: digits or Chinese numerals, never a mix -- 「…」 was read as the
# hour 「…」 and raised KeyError; no reminder was set and nothing was said.
_NUMBER = r"(?:[0-9０-９]+|[一二兩三四五六七八九十百〇零]+)"
_RELATIVE_RE = re.compile(
    rf"(?P<number>{_NUMBER})\s*"
    r"(?P<unit>秒鐘?|分鐘?|分|小時|鐘頭|天)\s*(?:後|以後)"
)
_TIME_RE = re.compile(
    rf"(?P<hour>{_NUMBER})\s*"
    rf"(?:(?P<separator>[:：.．])\s*(?P<minute>{_NUMBER})"
    rf"|[點时時](?:(?P<half>半)|(?P<minute_words>{_NUMBER})?\s*分?)?)"
)
_EXPLICIT_PERIOD_HOUR_RE = re.compile(
    rf"(?:凌晨|早上|上午|中午|下午|傍晚|晚上|今晚)\s*"
    rf"(?P<hour>{_NUMBER})\s*(?:[點时時]|整)?\s*[.．。]?"
    rf"(?![0-9０-９])"
)
_STANDALONE_HOUR_RE = re.compile(
    rf"^(?:(?:大後天|今天|明天|後天|今晚)\s*)?"
    rf"(?:(?:凌晨|早上|上午|中午|下午|傍晚|晚上)\s*)?"
    rf"(?P<hour>{_NUMBER})\s*(?:[點时時]|整)?\s*[.．。]?$"
)
_DATE_RE = re.compile(
    r"(?:(?P<year>[0-9０-９]{4})\s*年\s*)?"
    r"(?P<month>[0-9０-９]{1,2})\s*月\s*"
    r"(?P<day>[0-9０-９]{1,2})\s*[日號]?"
)
# r124: 「…」「…」「…」 too; 「…」 is not a Monday.
# r149: 「…」「…」 -- one weekend, its Saturday; Groq read
# 「…」 as Saturday and this reader, without it, as tomorrow.
_WEEKDAY_RE = re.compile(
    r"(?P<next>(?:下個?){0,2})(?:這個?|本)?(?:(?:週|周|星期|禮拜)"
    r"(?P<weekday>[一二三四五六日天])(?![次遍回])|(?P<weekend>週末|周末))"
)
# r150: 「…」 is Wednesday at ten -- the hour was read as 「…」 (no
# hour; 「…」 as 20:00 on another day), with 「…」 left in what to do.
# The weekday ends before a clock.
_WEEKDAY_THEN_CLOCK_RE = re.compile(
    r"((?:週|周|星期|禮拜)[一二三四五六日天])"
    r"(?=(?:[0-9]{1,2}|十[一二]?|[一二兩三四五六七八九])\s*[點时時:：])"
)
_PERIOD_RE = re.compile(r"凌晨|早上|上午|中午|下午|傍晚|晚上|今晚")
_DAY_WORD_RE = re.compile(r"大後天|今天|明天|後天|今晚")
_DAY_OFFSETS = {"今天": 0, "今晚": 0, "明天": 1, "後天": 2, "大後天": 3}
# r124: 「…」 (this month, or next once it has passed), 「…」,
# 「…」. Not 「…」「…」「…」: what may follow the day is
# a time, a reminder word or the end of a phrase.
_DAY_NUMBER = (
    r"3[01]|[12][0-9]|0?[1-9]"
    r"|三十一?|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九]"
)
_MONTH_DAY_RE = re.compile(
    r"(?:(?P<which>下下個?|下個?|這個?|本)月\s*|(?<![0-9第A-Za-z月./\-]))"
    rf"(?P<day>{_DAY_NUMBER})\s*[號日]"
    r"(?=$|[\s，,。！!？?、~～:：（(0-9]|凌晨|早|上午|中午|下午|傍晚|晚|今晚|半夜|"
    r"提醒|叫|敲|喊|call|要|去|前|之前|以前|的|那天|當天|記得|繳|交|到|有|是|再|開|跟|和|會)"
)
# r124: 「…」「…」「…」, of this month (next once it has passed),
# 「…」, or a named one (「…」). Not 「…」「…」.
_MONTH_PART_RE = re.compile(
    r"(?:(?P<month>1[0-2]|0?[1-9])|(?P<which>下下個?|下個?|這個?|本)"
    r"|(?<![上個每0-9一二三四五六七八九十兩歲]))"
    r"月(?P<part>底|初|中)旬?"
)
_REMINDER_TERMS = (
    "提醒",
    "通知我",
    "叫我",
    "叫醒我",
    "敲我",
    "喊我",
    "鬧鐘",
)
_RESCHEDULE_TERMS = ("改到", "改成", "改為", "延到", "延後到", "換到", "挪到", "提前到")
# r133: 「…」「…」 -- 改 straight before a time.
RESCHEDULE_CHANGE_RE = re.compile(
    r"改(?:成|到|為)?(?=(?:早上|上午|中午|下午|晚上|半夜|凌晨|今天|明天|後天|大後天|週|星期|禮拜)"
    r"|[0-9０-９一二三四五六七八九十兩]{1,3}\s*(?:點|:|：|時|號|/))"
)
_LIST_TERMS = ("什麼", "哪些", "列表", "還有", "目前", "有沒有", "查看")
# r133: the list asked for in other words -- 「…」「…」「…
# 」 -- and nothing else (「…」 is a reminder).
LIST_REQUEST_RE = re.compile(
    r"^(?:我的|目前的?|所有的?|全部的?)?(?:提醒|鬧鐘)(?:的)?(?:清單|列表|總覽)?[?？。]*$"
    r"|^(?:幫我)?(?:列出|列一下|看一下|看看|查一下|查看|顯示|給我看)"
    r"(?:我的|目前的?|所有的?|全部的?)?(?:提醒|鬧鐘)(?:清單|列表)?[?？。]*$"
    r"|(?:提醒|鬧鐘)(?:的)?(?:清單|列表)"
    # 「…」「…」「…」「…」「…」「…」.
    r"|^(?:幫我)?(?:叫出|秀一下|秀出|查|查詢|打開|開啟)(?:我的|目前的?|所有的?|全部的?)?"
    r"(?:提醒|鬧鐘)(?:清單|列表)?[?？。]*$"
    r"|^(?:我的|那)?(?:提醒|鬧鐘)呢[?？。]*$"
    r"|(?:有|設了?|還有)(?:設)?了?(?:幾個|多少個?|什麼|哪些)(?:提醒|鬧鐘)"
)


@dataclass(frozen=True, slots=True)
class ReminderCommand:
    action: ReminderAction
    content: str = ""
    query: str = ""
    due_at: datetime | None = None
    error: str = ""
    clock_hour: int | None = None
    clock_minute: int | None = None
    ambiguous_period: bool = False
    # r119: 「…」 -- the deadline (「…」); due_at is earlier.
    deadline: str = ""
    # r132: 「…」 -- when the thing itself is (「…
    # 」); due_at is that much earlier.
    event_label: str = ""


@dataclass(frozen=True, slots=True)
class TemporalFragments:
    date_text: str = ""
    period_text: str = ""
    clock_text: str = ""
    relative_text: str = ""


@dataclass(frozen=True, slots=True)
class TemporalItemResolution:
    title: str
    start_at: datetime | None
    due_at: datetime | None
    all_day: bool
    timezone: str
    original_expression: str
    resolution_policy: str


def extract_temporal_fragments(text: str) -> TemporalFragments:
    """Extract independent time slots so later turns never erase earlier ones."""
    # r132: how early (「…」) is not a time: 「…」 there is no clock.
    normalized = ADVANCE_RE.sub("", _normalize(text))
    relative = _RELATIVE_RE.search(normalized)
    date = next(
        (match for pattern in _DAY_PATTERNS for match in [pattern.search(normalized)] if match),
        None,
    )
    period = _PERIOD_RE.search(normalized)
    clock = _TIME_RE.search(normalized)
    contextual_clock = "" if clock else _contextual_clock_text(normalized)
    return TemporalFragments(
        date_text=date.group(0) if date else "",
        period_text=period.group(0) if period else "",
        clock_text=clock.group(0) if clock else contextual_clock,
        relative_text=relative.group(0) if relative else "",
    )


_SCHEDULE_DAY_WORDS = (("大後天", 3), ("今天", 0), ("明天", 1), ("後天", 2))


def schedule_day(text: str, now: datetime | None = None) -> tuple[date, str] | None:
    """r156: the day a question about plans names, and how to say it:
    今天／明天／後天, or any date the reminder reader knows (「…」「…」
    「…」「…」「…」). None when it names no day."""

    today = (now or datetime.now(TAIPEI)).astimezone(TAIPEI).date()
    for word, offset in _SCHEDULE_DAY_WORDS:
        if word in text:
            return today + timedelta(days=offset), word
    day, _ = _target_date(_normalize(text), today)  # 「…」 as 12月29日
    if day is None:
        return None
    return day, f"{day.month}/{day.day}（{'一二三四五六日'[day.weekday()]}）"


_WEEKDAY_SAID_RE = re.compile(r"(?:禮拜|星期|週|周)([一二三四五六日天])")


def day_as_said(text: str, day: date, now: datetime | None = None) -> date:
    """r179: the model says which day; the weekday in the words is arithmetic,
    so it is checked. 「…」 (12/1) came back as 12/2, a Wednesday: then
    the day the words name is meant. Which week stays the model's call."""

    said = _WEEKDAY_SAID_RE.search(text)
    if said is None or day.weekday() == "一二三四五六日".find(said[1].replace("天", "日")):
        return day
    named = schedule_day(text, now)
    return named[0] if named is not None else day


def time_left_half_read(text: str) -> bool:
    """r150: a character or two caught between the day and the clock that is
    neither -- 「…」 (live 2026-11-05) was set for 10:00
    with 「…」 as what to do. The words of the time were not all
    read, so the sentence is the model's to read, not the rules'."""

    normalized = ADVANCE_RE.sub("", _normalize(text))
    day = next(
        (match for pattern in _DAY_PATTERNS for match in [pattern.search(normalized)] if match),
        None,
    )
    clock = _TIME_RE.search(normalized)
    if day is None or clock is None or clock.start() < day.end():
        return False
    between = _PERIOD_RE.sub("", normalized[day.end() : clock.start()])
    return 0 < len(re.sub(r"[\s，,、的]", "", between)) <= 2


def open_day_readings(
    text: str,
    *,
    now: datetime | None = None,
    timezone: ZoneInfo = TAIPEI,
) -> list[tuple[str, str]]:
    """r151: 「…」 names a day and an hour, not which half of
    the day. With no day the nearest one ahead decides; on a named day both
    are ahead and the earlier was taken, so it was set for 3 at night. The
    words cannot say which, so the user picks: the time to show for each half
    (「…」「…」) with the same sentence said that way
    (「…」「…」). Empty when the words do say (a part of
    the day, 「…」, 「…」), when the day is today, and when the rules
    did not read the sentence whole. 「…」 on a named day is noon (r150)."""

    local_now = (now or datetime.now(timezone)).astimezone(timezone)
    base = colloquial_reminder(_normalize(text))
    said = parse_reminder_command(base, now=local_now, timezone=timezone)
    if (
        said.action != "set"
        or said.due_at is None
        or said.error
        or not said.ambiguous_period
        or said.clock_hour is None
        or not 1 <= said.clock_hour <= 11
        or REPEAT_WORDS_RE.search(base)  # a series has its own questions
    ):
        return []
    day, _ = _target_date(base, local_now.date())
    if day is None:
        return []
    if day == local_now.date():
        # r153: both halves of today are behind and the words name a next
        # such day (「…」 on a Friday night): that day is the one meant,
        # and it is open. With one half still ahead the nearest decides.
        later = _named_again(base, day)
        evening = datetime(
            day.year,
            day.month,
            day.day,
            said.clock_hour + 12,
            said.clock_minute or 0,
            tzinfo=timezone,
        )
        if later is not None and evening <= local_now:
            day = later
    if day <= local_now.date():
        return []
    # The clock the reminder was read from: 「…」 has an
    # 「…」 before it that is no time.
    clock = next(
        (
            match
            for match in _TIME_RE.finditer(base)
            if _parse_number(match.group("hour")) == said.clock_hour
        ),
        None,
    )
    if clock is None:
        return []
    halves: list[tuple[str, str]] = []
    for period, hour in (("上午", said.clock_hour), ("下午", said.clock_hour + 12)):
        moment = datetime(
            day.year, day.month, day.day, hour, said.clock_minute or 0, tzinfo=timezone
        )
        halves.append(
            (
                format_due_at(moment, now=local_now, timezone=timezone),
                f"{base[: clock.start()]}{period}{base[clock.start() :]}",
            )
        )
    return halves


def merge_temporal_slots(
    slots: dict[str, object],
    text: str,
    *,
    now: datetime | None = None,
    timezone: ZoneInfo = TAIPEI,
) -> tuple[datetime | None, str, int | None, int | None, bool]:
    """Merge a turn into persistent slots, then resolve only when time is complete."""
    fragments = extract_temporal_fragments(text)
    if fragments.relative_text:
        slots["relative_text"] = fragments.relative_text
        slots.pop("date_text", None)
        slots.pop("period_text", None)
        slots.pop("clock_text", None)
    else:
        slots.pop("relative_text", None)
        for key, value in (
            ("date_text", fragments.date_text),
            ("period_text", fragments.period_text),
            ("clock_text", fragments.clock_text),
        ):
            if value:
                slots[key] = value

    relative_text = str(slots.get("relative_text") or "")
    clock_text = str(slots.get("clock_text") or "")
    if not relative_text and not clock_text:
        return None, "", None, None, False
    expression = relative_text or " ".join(
        str(slots.get(key) or "")
        for key in ("date_text", "period_text", "clock_text")
    )
    return parse_due_expression(expression, now=now, timezone=timezone)


_URL_RE = re.compile(r"https?://[!-~]+")
# r119: 「…」 is reminded this long before 5:00.
DEADLINE_LEAD_MINUTES = 30


def _time_patterns() -> tuple[re.Pattern[str], ...]:
    return (
        _RELATIVE_RE,
        _TIME_RE,
        _EXPLICIT_PERIOD_HOUR_RE,
        _DATE_RE,
        _MONTH_DAY_RE,
        _MONTH_PART_RE,
        _WEEKDAY_RE,
        _PERIOD_RE,
        _DAY_WORD_RE,
        REPEAT_WORDS_RE,
    )


def colloquial_reminder(text: str) -> str:
    """r119: spoken Taiwanese ways of asking for a reminder, as 「…」.

    「…」→「…」, 「…
」→「…」, 「…」→「…
」. Only when nothing but a time, a link, repeat words or politeness
    stands before the verb: 「…」 and 「…」 are left
    as they are. 「…」「…」… (SPOKEN_REMINDER_RE) also need the message
    to say when -- 「…」 is not a reminder."""

    text = _trailing_request(spoken_times(text))
    found = [
        (match, clear, replacement)
        for pattern, clear, replacement in (
            (CLEAR_REMINDER_RE, True, "提醒我"),
            (SPOKEN_REMINDER_RE, False, "提醒我"),
            (WAKE_ME_RE, False, "提醒我起床"),
        )
        for match in [pattern.search(text)]
        if match is not None
    ]
    if not found:
        return text
    match, clear, replacement = min(found, key=lambda found: found[0].start())
    without_links = _URL_RE.sub(" ", text)
    if not clear and not any(pattern.search(without_links) for pattern in _time_patterns()):
        return text
    prefix = text[: match.start()]
    rest = _URL_RE.sub("", prefix)
    for pattern in _time_patterns():
        rest = pattern.sub("", rest)
    if re.sub(r"[\s，,、。：:]", "", PREFIX_FILLER_RE.sub("", rest)):
        return text
    return f"{PREFIX_FILLER_RE.sub('', prefix)}{replacement}{text[match.end():]}"


def _trailing_request(text: str) -> str:
    """r132: 「…」→「…」:
    the request said last, after what it is about, put first. The words
    between (記得、到時候、時間到) go; 「…」 stays with the verb. Not
    「…」, and a 叫我/敲我 only as a request -- with 記得／到時候 or
    after a pause (「…」 is not one) and with a time."""

    match = TRAILING_REQUEST_RE.search(text)
    if match is None or match.start() == 0:
        return text
    prefix = text[: match.start()]
    if NEGATION_RE.search(prefix) or not prefix.strip(" ，,。、"):
        return text
    if match.group("tell") and not match.group("lead"):
        return text  # 「…」 only as 「…」, and with a time
    if match.group("tell") or match.group("verb") not in {None, "提醒", "通知"}:
        if not (match.group("lead") or match.group("sep")):
            return text
        if not any(pattern.search(_URL_RE.sub(" ", prefix)) for pattern in _time_patterns()):
            return text
    return f"{match.group('advance') or ''}提醒我{prefix}"


def _span_minutes(words: str) -> int | None:
    match = SPAN_RE.search(words)
    if match is None:
        return None
    unit = match.group("unit")
    if match.group("half") and unit in {"小時", "鐘頭"}:
        return 90 if match.group("half") == "一個半" else 30
    amount = _parse_number(match.group("n")) if match.group("n") else 1
    return amount * {"分鐘": 1, "分": 1, "小時": 60, "鐘頭": 60, "天": 24 * 60}[unit]


def _advance(text: str) -> tuple[str, int | None, bool]:
    """r132: 「…」: the text without how early, the minutes
    early (30 when it does not say), and whether it is 「…」 (the
    evening before, at 9)."""

    match = ADVANCE_RE.search(text)
    if match is None:
        return text, None, False
    words = match.group("advance")
    rest = text[: match.start()] + text[match.end() :]
    if words in {"前一晚", "前一天晚上"}:
        return rest, None, True
    if words == "前一天":
        return rest, 24 * 60, False
    return rest, _span_minutes(words) or DEADLINE_LEAD_MINUTES, False


def reschedule_on_its_day(
    text: str, original: datetime, *, now: datetime, timezone: ZoneInfo = TAIPEI
) -> datetime | None:
    """r133: a new clock with no day (「…」) on the reminder's own day:
    of 9:00 and 21:00, the one nearest its old time that is still to come.
    None when the words name a day or a span, or no such time is left."""

    normalized = colloquial_reminder(_normalize(text))
    if _RELATIVE_RE.search(normalized) or any(p.search(normalized) for p in _DAY_PATTERNS):
        return None
    hour, minute, ambiguous = _clock_details(normalized)
    if hour is None or minute is None:
        return None
    period = _PERIOD_RE.search(normalized)
    if period:
        hours = [_adjust_hour(hour, period.group(0))]
    elif ambiguous and 1 <= hour <= 11:
        hours = [hour, hour + 12]
    elif hour == 12:
        hours = [0, 12]
    else:
        hours = [hour]
    old = (original if original.tzinfo else original.replace(tzinfo=UTC)).astimezone(timezone)
    local_now = now.astimezone(timezone)
    times = [
        old.replace(hour=value, minute=minute, second=0, microsecond=0)
        for value in hours
        if 0 <= value <= 23 and 0 <= minute <= 59
    ]
    ahead = [moment for moment in times if moment > local_now]
    if not ahead:
        return None
    return min(ahead, key=lambda moment: abs((moment - old).total_seconds())).astimezone(UTC)


def advance_phrase(text: str) -> str:
    """r132: how early the message asks to be reminded (「…」), as said,
    or "" -- for a reminder rebuilt from its parts, which must keep it."""

    match = ADVANCE_RE.search(colloquial_reminder(_normalize(text)))
    return match.group("advance") if match else ""


def _deadline(text: str) -> tuple[str, bool]:
    """「…」 / 「…」: the clock without 「…」, and that it was one."""

    for match in _TIME_RE.finditer(text):
        after = text[match.end() :]
        for word in ("之前", "前"):
            if after.startswith(word):
                return text[: match.end()] + after[len(word) :], True
    return text, False


def parse_reminder_command(
    text: str,
    *,
    now: datetime | None = None,
    timezone: ZoneInfo = TAIPEI,
) -> ReminderCommand:
    normalized = colloquial_reminder(_normalize(text))
    if not normalized:
        return ReminderCommand("none")
    has_reminder_term = any(term in normalized for term in _REMINDER_TERMS)
    if not has_reminder_term:
        return ReminderCommand("none")

    if _is_cancel_request(normalized):
        return ReminderCommand(
            "cancel",
            query=_clean_content(normalized, action="cancel"),
        )

    if any(term in normalized for term in _RESCHEDULE_TERMS) or (
        RESCHEDULE_CHANGE_RE.search(normalized) and not re.search(r"提醒我|叫我|通知我", normalized)
    ):
        due_at, error = _parse_due_at(normalized, now=now, timezone=timezone)
        clock_hour, clock_minute, ambiguous_period = _clock_details(normalized)
        return ReminderCommand(
            "reschedule",
            query=_clean_content(normalized, action="reschedule"),
            due_at=due_at,
            error=error,
            clock_hour=clock_hour,
            clock_minute=clock_minute,
            ambiguous_period=ambiguous_period,
        )

    if any(term in normalized for term in _LIST_TERMS) and not _has_time(normalized):
        return ReminderCommand("list")
    if LIST_REQUEST_RE.search(re.sub(r"\s+", "", normalized)):
        return ReminderCommand("list")

    normalized, deadline = _deadline(normalized)
    normalized, lead_minutes, night_before = _advance(normalized)
    due_at, error = _parse_due_at(normalized, now=now, timezone=timezone)
    clock_hour, clock_minute, ambiguous_period = _clock_details(normalized)
    content = _clean_content(normalized, action="set")
    event_label = ""
    if (lead_minutes or night_before) and due_at is not None:
        # r132: reminded that much before the thing; the thing's own time is
        # added to the words when the reminder is made, as a deadline is.
        local_now = (now or datetime.now(timezone)).astimezone(timezone)
        event = due_at.astimezone(timezone)
        event_label = format_due_at(event, now=event - timedelta(days=1000))
        if night_before:
            earlier = (event - timedelta(days=1)).replace(hour=21, minute=0, second=0)
        else:
            earlier = event - timedelta(minutes=lead_minutes or 0)
        if earlier > local_now:
            due_at = earlier.astimezone(UTC)
    deadline_label = ""
    if deadline and due_at is not None:
        # r119: 「…」 is reminded before the deadline. The
        # words stay the user's own (the dialogue evidence check reads them
        # against the message); the deadline is added when it is created.
        local_now = (now or datetime.now(timezone)).astimezone(timezone)
        deadline_label = re.sub(
            r"^(?:今天|明天|後天|\d+月\d+日)", "", format_due_at(due_at, now=local_now)
        )
        earlier = due_at - timedelta(minutes=DEADLINE_LEAD_MINUTES)
        if earlier > local_now:
            due_at = earlier
    return ReminderCommand(
        "set",
        content=content,
        deadline=deadline_label,
        event_label=event_label,
        due_at=due_at,
        error=error,
        clock_hour=clock_hour,
        clock_minute=clock_minute,
        ambiguous_period=ambiguous_period,
    )


def parse_reminder_followup(
    text: str,
    *,
    previous_due_at: str,
    clock_hour: int | None,
    clock_minute: int | None,
    ambiguous_period: bool,
    now: datetime | None = None,
    timezone: ZoneInfo = TAIPEI,
) -> tuple[datetime | None, str]:
    normalized = _normalize(text)
    if not _is_time_correction(normalized):
        return None, ""
    previous = datetime.fromisoformat(previous_due_at).astimezone(timezone)
    supplied_time = _TIME_RE.search(normalized)
    if supplied_time:
        time_text = supplied_time.group(0)
    else:
        hour = clock_hour
        minute = clock_minute
        if hour is None or minute is None:
            if ambiguous_period:
                hour = previous.hour % 12 or 12
            else:
                hour = previous.hour
            minute = previous.minute
        time_text = f"{hour}:{minute:02d}"

    has_day = any(pattern.search(normalized) for pattern in _DAY_PATTERNS)
    day_text = "" if has_day else f"{previous.month}月{previous.day}日"
    period_match = _PERIOD_RE.search(normalized)
    if period_match:
        period_text = period_match.group(0)
    elif ambiguous_period:
        period_text = ""
    elif previous.hour >= 12:
        period_text = "下午"
    else:
        period_text = "上午"
    synthetic = f"{normalized} {day_text} {period_text}{time_text} 提醒"
    return _parse_due_at(synthetic, now=now, timezone=timezone)


def parse_due_expression(
    text: str,
    *,
    now: datetime | None = None,
    timezone: ZoneInfo = TAIPEI,
) -> tuple[datetime | None, str, int | None, int | None, bool]:
    """Parse a standalone time answer while preserving structured clock metadata."""
    normalized = _normalize(text)
    if not _has_time(normalized):
        return None, "", None, None, False
    due_at, error = _parse_due_at(normalized, now=now, timezone=timezone)
    hour, minute, ambiguous = _clock_details(normalized)
    return due_at, error, hour, minute, ambiguous


def resolve_temporal_item(
    text: str,
    *,
    now: datetime | None = None,
    timezone: ZoneInfo = TAIPEI,
) -> TemporalItemResolution | None:
    """Resolve a task/event time without turning it into a proactive reminder."""
    # r132: how early to be reminded (「…」) is not part of its title.
    normalized = ADVANCE_RE.sub("", _normalize(text))
    fragments = extract_temporal_fragments(normalized)
    if not any(
        (
            fragments.date_text,
            fragments.clock_text,
            fragments.relative_text,
        )
    ):
        return None
    title = _clean_content(normalized, action="set")
    if not title:
        return None
    expression = " ".join(
        part
        for part in (
            fragments.date_text,
            fragments.period_text,
            fragments.clock_text,
            fragments.relative_text,
        )
        if part
    )
    local_now = now or datetime.now(timezone)
    if local_now.tzinfo is None:
        local_now = local_now.replace(tzinfo=timezone)
    else:
        local_now = local_now.astimezone(timezone)

    if fragments.relative_text or fragments.clock_text:
        due_at, error, _, _, ambiguous = parse_due_expression(
            expression,
            now=local_now,
            timezone=timezone,
        )
        if due_at is None or error:
            return None
        if fragments.relative_text:
            policy = "relative"
        elif ambiguous:
            policy = "nearest_future"
        else:
            policy = "explicit_datetime"
        return TemporalItemResolution(
            title=title,
            start_at=None,
            due_at=due_at,
            all_day=False,
            timezone=timezone.key,
            original_expression=expression,
            resolution_policy=policy,
        )

    target_date, error = _target_date(normalized, local_now.date())
    if target_date is None or error:
        return None
    start = datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        tzinfo=timezone,
    ).astimezone(UTC)
    return TemporalItemResolution(
        title=title,
        start_at=start,
        due_at=None,
        all_day=True,
        timezone=timezone.key,
        original_expression=expression,
        resolution_policy="explicit_date",
    )


def format_due_at(
    due_at: str | datetime,
    *,
    now: datetime | None = None,
    timezone: ZoneInfo = TAIPEI,
) -> str:
    value = datetime.fromisoformat(due_at) if isinstance(due_at, str) else due_at
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    local_due = value.astimezone(timezone)
    local_now = (now or datetime.now(timezone)).astimezone(timezone)
    day_delta = (local_due.date() - local_now.date()).days
    if day_delta == 0:
        day_label = "今天"
    elif day_delta == 1:
        day_label = "明天"
    elif day_delta == 2:
        day_label = "後天"
    else:
        day_label = f"{local_due.month}月{local_due.day}日"
    if local_due.hour < 6:
        period = "凌晨"
    elif local_due.hour < 12:
        period = "上午"
    elif local_due.hour == 12:
        period = "中午"
    elif local_due.hour < 18:
        period = "下午"
    else:
        period = "晚上"
    hour = local_due.hour % 12 or 12
    return f"{day_label}{period} {hour}:{local_due.minute:02d}"


def _parse_due_at(
    text: str,
    *,
    now: datetime | None,
    timezone: ZoneInfo,
) -> tuple[datetime | None, str]:
    local_now = now or datetime.now(timezone)
    if local_now.tzinfo is None:
        local_now = local_now.replace(tzinfo=timezone)
    else:
        local_now = local_now.astimezone(timezone)

    relative = _RELATIVE_RE.search(text)
    if relative:
        amount = _parse_number(relative.group("number"))
        unit = relative.group("unit")
        if amount <= 0:
            return None, "提醒時間必須晚於現在。"
        if unit.startswith("秒"):
            delta = timedelta(seconds=amount)
        elif unit in {"分", "分鐘"}:
            delta = timedelta(minutes=amount)
        elif unit in {"小時", "鐘頭"}:
            delta = timedelta(hours=amount)
        else:
            delta = timedelta(days=amount)
        return (local_now + delta).astimezone(UTC), ""

    time_match = _TIME_RE.search(text)
    if not time_match:
        contextual_clock = _contextual_clock_text(text)
        time_match = _TIME_RE.search(contextual_clock) if contextual_clock else None
    if not time_match:
        return None, "請告訴我要在什麼時間提醒你。"
    raw_hour = _parse_number(time_match.group("hour"))
    minute_text = time_match.group("minute") or time_match.group("minute_words")
    minute = 30 if time_match.group("half") else _parse_number(minute_text or "0")
    period_match = _PERIOD_RE.search(text)
    period = period_match.group(0) if period_match else ""
    bare_twelve = False
    if period:
        hours = [_adjust_hour(raw_hour, period)]
    elif _written_24_hour(time_match):
        hours = [raw_hour]
    elif 1 <= raw_hour <= 11:
        hours = [raw_hour, raw_hour + 12]
    elif raw_hour == 12:
        hours = [0, 12]
        bare_twelve = True
    else:
        hours = [raw_hour]
    hours = sorted(set(hours))
    if any(not 0 <= hour <= 23 for hour in hours) or not 0 <= minute <= 59:
        return None, "這個時間格式無法辨識，請例如輸入「下午三點半」。"

    named_date, error = _target_date(text, local_now.date())
    if error:
        return None, error
    explicit_day = named_date is not None
    target_date = named_date or local_now.date()
    if period in {"晚上", "今晚"} and raw_hour == 12:
        # r150: 「…」 is the midnight that evening ends in -- 0:00 of
        # the day after. It was set for noon.
        target_date += timedelta(days=1)

    candidates = [
        datetime(
            target_date.year,
            target_date.month,
            target_date.day,
            hour,
            minute,
            tzinfo=timezone,
        )
        for hour in hours
    ]
    future = [candidate for candidate in candidates if candidate > local_now]
    if bare_twelve:
        # r150: 「…」「…」 is noon -- the earlier of the two
        # was taken, so it was set for midnight, the start of that day (live
        # 2026-11-04; the user moved it to noon by hand). Both are ahead only
        # on a named day; with none the nearest still decides (「…」 said
        # at 23:00 is midnight).
        future = [candidate for candidate in future if candidate.hour == 12] or future
    if future:
        return min(future).astimezone(UTC), ""
    if explicit_day:
        later = _named_again(text, named_date)
        if later is None:
            return None, PAST_TIME
        # r153: 「…」 said on a Friday after seven is
        # next Friday's -- it was taken for today, found past, and the time
        # was asked again (「…」).
        moved = [candidate + (later - named_date) for candidate in candidates]
        if bare_twelve:
            moved = [candidate for candidate in moved if candidate.hour == 12] or moved
        return min(moved).astimezone(UTC), ""
    tomorrow = target_date + timedelta(days=1)
    candidates = [
        datetime(
            tomorrow.year,
            tomorrow.month,
            tomorrow.day,
            hour,
            minute,
            tzinfo=timezone,
        )
        for hour in hours
    ]
    return min(candidates).astimezone(UTC), ""


_DAY_PATTERNS = (_DATE_RE, _DAY_WORD_RE, _WEEKDAY_RE, _MONTH_DAY_RE, _MONTH_PART_RE)
PAST_TIME = "這個提醒時間已經過了，請告訴我新的時間。"


def _named_again(text: str, named: date) -> date | None:
    """r153: the next day the same words name, once the time on ``named``
    has passed: a weekday said on its own (「…」「…」) is next week's,
    a day of the month on its own (「…」) next month's -- as 「…」 said on
    the 20th already is. None for words that mean that one day: 「…」, a
    date (「…」), 「…」「…」「…」."""

    if _DATE_RE.search(text) or _DAY_WORD_RE.search(text):
        return None
    weekday = _WEEKDAY_RE.search(text)
    if weekday:
        if weekday.group("weekday") and not re.search(r"這|本", weekday.group(0)):
            return named + timedelta(days=7)
        return None
    month_day = _MONTH_DAY_RE.search(text)
    if month_day and not month_day.group("which"):
        year, month = _months_later(named, 1)
        try:
            return date(year, month, named.day)
        except ValueError:  # 「…」 has no next month's
            return None
    return None


_NO_SUCH_DATE = "這個日期不存在，請重新告訴我提醒日期。"


def _months_later(today: date, months: int) -> tuple[int, int]:
    total = today.year * 12 + today.month - 1 + months
    return total // 12, total % 12 + 1


def _month_end(year: int, month: int) -> int:
    following_year, following_month = _months_later(date(year, month, 1), 1)
    return (date(following_year, following_month, 1) - timedelta(days=1)).day


def _target_date(text: str, today: date) -> tuple[date | None, str]:
    """The day a message names, or None; the error when no such day exists.

    r124: one reading for reminders and for tasks, with the informal ways of
    saying a day: 「…」, 「…」, 「…」, 「…」, 「…」."""

    date_match = _DATE_RE.search(text)
    if date_match:
        year_text = date_match.group("year")
        year = int(year_text.translate(_FULLWIDTH_DIGITS)) if year_text else today.year
        month = int(date_match.group("month").translate(_FULLWIDTH_DIGITS))
        day = int(date_match.group("day").translate(_FULLWIDTH_DIGITS))
        try:
            target = date(year, month, day)
            if not year_text and target < today:
                target = date(year + 1, month, day)
        except ValueError:
            return None, _NO_SUCH_DATE
        return target, ""
    day_match = _DAY_WORD_RE.search(text)
    if day_match:
        return today + timedelta(days=_DAY_OFFSETS[day_match.group(0)]), ""
    weekday_match = _WEEKDAY_RE.search(text)
    if weekday_match:
        named = weekday_match.group("weekday") or "六"  # a weekend is its Saturday
        target_weekday = "一二三四五六日".index(named.replace("天", "日"))
        weeks = weekday_match.group("next").count("下")
        if weeks:
            # 「…」 is the Wednesday of next week (weeks start on Monday),
            # whatever day it is said on.
            monday = today - timedelta(days=today.weekday())
            return monday + timedelta(weeks=weeks, days=target_weekday), ""
        return today + timedelta(days=(target_weekday - today.weekday()) % 7), ""
    for pattern in (_MONTH_DAY_RE, _MONTH_PART_RE):
        match = pattern.search(text)
        if match is None:
            continue
        which = match.group("which") or ""
        months = which.count("下")
        if pattern is _MONTH_PART_RE and match.group("month"):
            year, month = today.year, int(match.group("month"))
        else:
            year, month = _months_later(today, months)
        if pattern is _MONTH_DAY_RE:
            day = _parse_number(match.group("day"))
        else:
            day = {"初": 1, "中": 15}.get(match.group("part")) or _month_end(year, month)
        try:
            target = date(year, month, day)
        except ValueError:
            if pattern is not _MONTH_DAY_RE or which:
                return None, _NO_SUCH_DATE
            # r153: 「…」 said in a month of 30 days is the 31st of the
            # next one -- it was answered 「…」. (No two months
            # in a row lack the same day, so the next one has it.)
            year, month = _months_later(date(year, month, 1), 1)
            target = date(year, month, day)
        if target < today and not which:
            # 「…」 said on the 20th is next month's; 「…」 said in
            # December after the 15th is next year's.
            if pattern is _MONTH_PART_RE and match.group("month"):
                year += 1
            else:
                year, month = _months_later(today, 1)
            if pattern is _MONTH_PART_RE and match.group("part") == "底":
                day = _month_end(year, month)
            try:
                target = date(year, month, day)
            except ValueError:
                return None, _NO_SUCH_DATE
        return target, ""
    return None, ""


def _adjust_hour(hour: int, period: str) -> int:
    if period in {"晚上", "今晚"} and hour == 12:
        # r150: 「…」 is midnight, not noon (_parse_due_at moves the day).
        return 0
    if period in {"下午", "傍晚", "晚上", "今晚"} and hour < 12:
        return hour + 12
    if period in {"凌晨", "早上", "上午"} and hour == 12:
        return 0
    if period == "中午" and hour < 11:
        return hour + 12
    return hour


def _parse_number(value: str) -> int:
    normalized = value.translate(_FULLWIDTH_DIGITS)
    if normalized.isdigit():
        return int(normalized)
    if normalized == "百":
        return 100
    if "百" in normalized:
        before, after = normalized.split("百", 1)
        hundreds = _CHINESE_DIGITS.get(before, 1)
        return hundreds * 100 + _parse_number(after or "0")
    if "十" in normalized:
        before, after = normalized.split("十", 1)
        tens = _CHINESE_DIGITS.get(before, 1)
        return tens * 10 + _CHINESE_DIGITS.get(after, 0)
    result = 0
    for character in normalized:
        result = result * 10 + _CHINESE_DIGITS[character]
    return result


def _is_cancel_request(text: str) -> bool:
    return bool(
        re.search(r"(?:取消|刪除|移除|停止).{0,20}提醒", text)
        or re.search(r"(?:不要|不用|別)(?:再)?提醒", text)
        # r133: 「…」「…」「…」 --
        # but 「…」 is a reminder to delete something.
        or re.search(r"(?:停掉|關掉|拿掉|刪掉|刪)[^。！？?]{0,12}提醒(?![我你])", text)
        or re.search(
            r"提醒(?![我你])[^。！？?]{0,6}(?:取消|刪除|刪掉|刪|拿掉|停掉|關掉|不要了|不用了)", text
        )
    )


def _has_time(text: str) -> bool:
    return bool(
        _RELATIVE_RE.search(text)
        or _TIME_RE.search(text)
        or any(pattern.search(text) for pattern in _DAY_PATTERNS)
        or _contextual_clock_text(text)
    )


def _clock_details(text: str) -> tuple[int | None, int | None, bool]:
    time_match = _TIME_RE.search(text)
    if not time_match:
        contextual_clock = _contextual_clock_text(text)
        time_match = _TIME_RE.search(contextual_clock) if contextual_clock else None
    if not time_match:
        return None, None, False
    hour = _parse_number(time_match.group("hour"))
    minute_text = time_match.group("minute") or time_match.group("minute_words")
    minute = 30 if time_match.group("half") else _parse_number(minute_text or "0")
    ambiguous = (
        _PERIOD_RE.search(text) is None and 1 <= hour <= 12 and not _written_24_hour(time_match)
    )
    return hour, minute, ambiguous


def _written_24_hour(time_match: re.Match[str]) -> bool:
    """r147: 「…」「…」 -- two digits with a leading zero are a
    24-hour clock, the morning; 「…」 was set for 18:00."""

    return bool(time_match.group("separator")) and re.fullmatch(
        r"0\d", time_match.group("hour")
    ) is not None


def _is_time_correction(text: str) -> bool:
    if _is_cancel_request(text) or re.search(
        r"(?:取消|刪除|移除|刪掉|拿掉|停止|不要了|不用了|不用提醒|別提醒)",
        text,
    ):
        return False
    if any(term in text for term in _REMINDER_TERMS) and not any(
        phrase in text
        for phrase in ("我是說", "不是", "改成", "改到", "改為", "應該是", "時間是")
    ):
        return False
    has_time_fragment = bool(
        _TIME_RE.search(text)
        or _contextual_clock_text(text)
        or any(pattern.search(text) for pattern in _DAY_PATTERNS)
        or _PERIOD_RE.search(text)
    )
    correction = any(
        phrase in text
        for phrase in (
            "我是說",
            "不是",
            "改成",
            "改到",
            "改為",
            "應該是",
            "時間是",
        )
    )
    return has_time_fragment and (correction or len(text) <= 20)


def _clean_content(text: str, *, action: ReminderAction) -> str:
    cleaned = text
    if action == "reschedule":
        # r133: 「…」 -- read before the time itself is taken out.
        cleaned = RESCHEDULE_CHANGE_RE.sub(" ", cleaned)
    for pattern in (
        _RELATIVE_RE,
        _TIME_RE,
        _EXPLICIT_PERIOD_HOUR_RE,
        _DATE_RE,
        _MONTH_DAY_RE,
        _MONTH_PART_RE,
        _WEEKDAY_RE,
        _PERIOD_RE,
        _DAY_WORD_RE,
    ):
        cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"^(?:等等|等一下|請|麻煩|幫我|請幫我)\s*", "", cleaned)
    # r133: 「…」「…」「…」 --
    # what is left around the time before 提醒我 is not what it is about.
    cleaned = re.sub(
        r"^\s*(?:[在於])?\s*(?:的)?(?:時候|時)?\s*(?:到了?|一到)?\s*(?:就|再)?\s*"
        r"(?=(?:請|幫我)?(?:提醒|通知|叫醒|叫|敲|喊)我)",
        "",
        cleaned,
    )
    if action == "cancel":
        cleaned = re.sub(
            # r133: 「…」「…」「…」「…」 too.
            r"(?:取消|刪除|刪掉|移除|停止|停掉|關掉|拿掉|不要了|不用了|刪|不要|不用|別|再|"
            r"那個|這個|一下|^把|^將)",
            " ",
            cleaned,
        )
    if action == "reschedule":
        cleaned = re.sub(r"(?:把|將|想把|那個|這個|(?:的)?時間)", " ", cleaned)
        for term in _RESCHEDULE_TERMS:
            cleaned = cleaned.replace(term, " ")
    cleaned = re.sub(
        r"(?:請)?(?:幫我)?(?:提醒|通知|叫醒|叫|敲|喊)我(?:要|記得)?",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"(?:提醒|通知|鬧鐘)", " ", cleaned)
    cleaned = re.sub(r"^\s*(?:我)?要\s*", "", cleaned)
    cleaned = re.sub(r"^\s*我\s*(?=[\u4e00-\u9fff])", "", cleaned)
    cleaned = re.sub(r"(?:的)?\s*(?:事情|事項)?\s*[了啦]?\s*$", "", cleaned)
    # r133: 「…」 -- the 喔 is how it was said.
    cleaned = re.sub(r"(?:喔|哦|唷|喲|囉|呦|～|~)+[\s，,。！!]*$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ，,。；;：:！？!?")
    return cleaned


def _normalize(text: str) -> str:
    # r124: the informal dates and clocks (「…」, 「…」, 「…」, 「…
    # 」) are read as the plain ones on every parsing path.
    plain = informal_times(re.sub(r"\s+", " ", text.translate(_FULLWIDTH_DIGITS)).strip())
    return _WEEKDAY_THEN_CLOCK_RE.sub(r"\1 ", plain)


def _contextual_clock_text(text: str) -> str:
    """Interpret an hour-only reply without treating numbers in prose as time."""
    normalized = _normalize(text)
    match = _EXPLICIT_PERIOD_HOUR_RE.search(normalized)
    if match is None:
        match = _STANDALONE_HOUR_RE.fullmatch(normalized)
    if match is None:
        return ""
    return f"{_parse_number(match.group('hour'))}:00"

"""「…」「…」: a period of photos, read locally (r114).

Only a message that is nothing but a period and the word for photos (with
「…」 and the like around it) is read here. Anything more --
「…」 -- names content too, and stays with the normal search.
Times are Taipei time; a week starts on Monday.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from app.reminders import TAIPEI

MAX_RECENT_DAYS = 60
_NUMBERS = {
    "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
    "九": 9, "十": 10, "十一": 11, "十二": 12,
}
_PERIOD = (
    r"(?P<period>今天|昨天|這週|這周|本週|本周|上週|上周|這個月|本月|上個月|"
    r"(?:(?P<year>\d{4})年)?(?P<month>1[0-2]|0?[1-9]|十[一二]?|[一二三四五六七八九])月份?|"
    r"最近(?P<days>[1-9][0-9]?|十|[一二兩三四五六七八九])天)"
)
_REQUEST_RE = re.compile(
    r"(?:請|麻煩)?(?:幫我)?(?:傳給我|給我看|給我|我要看|看一下|看|列出|顯示|找)?"
    + _PERIOD
    + r"(?:拍|存|傳)?的?(?:所有|全部)?(?:照片|相片|圖片)"
    r"(?:傳給我|給我看|給我)?[。！!～~]*"
)


@dataclass(frozen=True)
class PhotoPeriod:
    label: str
    start: datetime
    end: datetime


def _number(text: str) -> int:
    return int(text) if text.isdigit() else _NUMBERS[text]


def _next_month(first: datetime) -> datetime:
    return first.replace(year=first.year + 1, month=1) if first.month == 12 else first.replace(
        month=first.month + 1
    )


def _previous_month(first: datetime) -> datetime:
    return first.replace(year=first.year - 1, month=12) if first.month == 1 else first.replace(
        month=first.month - 1
    )


def parse_photo_period(text: str, now: datetime | None = None) -> PhotoPeriod | None:
    match = _REQUEST_RE.fullmatch(re.sub(r"\s+", "", text))
    if match is None:
        return None
    now = (now or datetime.now(TAIPEI)).astimezone(TAIPEI)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    period = match.group("period")
    if period == "今天":
        return PhotoPeriod("今天", today, today + timedelta(days=1))
    if period == "昨天":
        return PhotoPeriod("昨天", today - timedelta(days=1), today)
    monday = today - timedelta(days=today.weekday())
    if period in {"這週", "這周", "本週", "本周"}:
        return PhotoPeriod("這週", monday, monday + timedelta(days=7))
    if period in {"上週", "上周"}:
        return PhotoPeriod("上週", monday - timedelta(days=7), monday)
    first = today.replace(day=1)
    if period in {"這個月", "本月"}:
        return PhotoPeriod("這個月", first, _next_month(first))
    if period == "上個月":
        return PhotoPeriod("上個月", _previous_month(first), first)
    if match.group("days"):
        days = _number(match.group("days"))
        if days > MAX_RECENT_DAYS:
            return None
        return PhotoPeriod(
            f"最近 {days} 天", now - timedelta(days=days), now + timedelta(seconds=1)
        )
    month = _number(match.group("month"))
    if match.group("year"):
        year = int(match.group("year"))
        label = f"{year} 年 {month} 月"
    else:
        # A month not reached yet this year is last year's (「…」 in October).
        year = now.year if month <= now.month else now.year - 1
        label = f"{month} 月"
    start = datetime(year, month, 1, tzinfo=TAIPEI)
    return PhotoPeriod(label, start, _next_month(start))

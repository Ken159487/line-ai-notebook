"""Each user's own habits (r144): what their 「…」 means as a time, and their
own words for things (「…」).

The user (2026-10-21), on letting Nota remember habits: 「…
」. So a habit belongs to whoever said it -- the person in a
private chat, and in a group each member by their LINE user id -- and is kept
as a learned memory (kind "preference") in that chat's own scope.

This module only reads words; app/flows/habits.py keeps and uses them."""

from __future__ import annotations

import re
from dataclasses import dataclass

# The parts of day a reminder is said with, and the one each stands for.
PERIODS = {
    "早上": "早上", "上午": "早上", "早晨": "早上", "清晨": "早上",
    "中午": "中午", "下午": "下午", "傍晚": "傍晚",
    "晚上": "晚上", "今晚": "晚上", "凌晨": "凌晨",
}
_PERIOD = "|".join(sorted(PERIODS, key=len, reverse=True))
_PERIOD_RE = re.compile(_PERIOD)
# A clock said this many times with a part of day, and most of the times it
# was said, is used when only the part of day is said.
LEARN_AFTER = 2
SHARE = 0.6

_CLOCK = (
    r"[0-9０-９一二兩三四五六七八九十]{1,3}"
    r"(?:[:：.．][0-9０-９]{2}|點(?:半|[0-9０-９一二三四五六七八九十]{1,3}分?)?)"
)
# 「…」「…」「…」.
_TEACH_TIME_RE = re.compile(
    rf"^(?:以後|之後|我說的?|我講的?|我的)*(?P<period>{_PERIOD})(?:的話|的時候|的提醒)?"
    rf"(?:就是|都是|是指|指的是|一律|固定|都)(?:在)?(?P<clock>{_CLOCK})(?:就好|好了|吧|喔|哦|。)?$"
)
# 「…」「…」.
_TEACH_WORD_RE = re.compile(
    r"^(?:以後|之後)?我(?:說|講)的?[「『\"]?(?P<word>[^「」『』\"，,。\s]{1,12}?)[」』\"]?"
    r"(?:就是|是指|指的是|＝|=)[「『\"]?(?P<meaning>[^「」『』\"]{1,60}?)[」』\"]?[。！!]?$"
)
_FORGET_RE = re.compile(
    r"^(?:請|幫我)?(?:忘記|忘掉|不要再記|別再記)(?:我的?)?[「『\"]?(?P<what>[^「」『』\"]{1,14}?)[」』\"]?"
    r"(?:的)?(?P<habit>習慣|用語|說法|時間)?(?:吧|喔|。)?$"
    r"|^(?:刪除|刪掉|取消)(?:我的?)?[「『\"]?(?P<what2>[^「」『』\"]{1,14}?)[」』\"]?(?:的)?"
    r"(?P<habit2>習慣|用語|說法)$"
)
_LIST_RE = re.compile(
    r"^(?:我的|看|列出|查看|看看)?(?:個人)?(?:習慣|用語)(?:有哪些|清單|列表)?[?？]?$"
    r"|^你(?:記得|知道)我(?:的)?(?:哪些|什麼)(?:習慣|用語)[?？]?$"
    # r159: and what Nota remembers about them.
    r"|^你(?:還)?(?:記得|知道)(?:我|關於我)(?:的)?(?:什麼|哪些)(?:事情?)?(?:嗎)?[?？]?$"
    r"|^你(?:還)?(?:記得|知道)(?:關於我的|我的)(?:事|什麼|哪些事)(?:嗎)?[?？]?$"
)
_EVERYTHING = {"所有", "全部", "所有的", "全部的", "所有習慣", "全部習慣"}


@dataclass(frozen=True)
class HabitRequest:
    action: str  # "teach_time" | "teach_word" | "forget" | "list"
    period: str = ""
    clock: str = ""
    word: str = ""
    meaning: str = ""
    everything: bool = False


def period_in(text: str) -> str:
    """The part of day a message names, as the one it stands for, or ""."""

    match = _PERIOD_RE.search(text)
    return PERIODS[match.group(0)] if match else ""


def habit_request(text: str) -> HabitRequest | None:
    """A message about habits themselves, or None for anything else."""

    compact = re.sub(r"\s+", "", text)
    if not compact or len(compact) > 70:
        return None
    if _LIST_RE.fullmatch(compact):
        return HabitRequest("list")
    taught = _TEACH_TIME_RE.fullmatch(compact)
    if taught:
        return HabitRequest("teach_time", period=PERIODS[taught.group("period")],
                            clock=taught.group("clock"))
    word = _TEACH_WORD_RE.fullmatch(text.strip())
    if word and not _PERIOD_RE.fullmatch(word.group("word")):
        return HabitRequest("teach_word", word=word.group("word").strip(),
                            meaning=word.group("meaning").strip())
    forget = _FORGET_RE.fullmatch(compact)
    if forget:
        what = (forget.group("what") or forget.group("what2") or "").strip()
        named = forget.group("habit") or forget.group("habit2")
        if what in _EVERYTHING or (what == "" and named):
            return HabitRequest("forget", everything=True)
        period = PERIODS.get(what.removesuffix("的"), "")
        if period:
            return HabitRequest("forget", period=period)
        return HabitRequest("forget", word=what)  # kept only if it is one of theirs
    return None


def clock_text(hour: int, minute: int) -> str:
    return f"{hour}:{minute:02d}"

"""Everyday Taiwanese wording, read the same way as the plain form (r119).

Collected 2026-10-03 from how people in Taiwan actually ask: 「…
」, 「…」, 「…」, 「…」,
「…」. Spoken relative times become the plain ones the reminder parser
reads; spoken ways of saying 「…」 become 「…」.

「…」「…」「…」 are deliberately not turned into a time: in Taiwan
they mean "later", not a set time, so a reminder said that way is asked for
its time.
"""

from __future__ import annotations

import re

_DIGITS = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
           "九": 9, "十": 10}
_COUNT = r"[0-9]+|十[一二三四五六七八九]?|[一二兩三四五六七八九]十?[一二三四五六七八九]?"
_LATER = r"(?=後|以後|之後)"
_HOURS_AND_HALF_RE = re.compile(rf"(?P<count>{_COUNT})個半(?:小時|鐘頭){_LATER}")
_HALF_HOUR_RE = re.compile(rf"半個?(?:小時|鐘頭){_LATER}")
_HOURS_RE = re.compile(rf"(?P<count>{_COUNT})個(?:小時|鐘頭){_LATER}")
_QUARTER_RE = re.compile(rf"一刻鐘{_LATER}")
_DAY_PARTS = (
    (re.compile(r"明天一早|明早"), "明天早上"),
    (re.compile(r"明晚"), "明天晚上"),
    (re.compile(r"今早"), "今天早上"),
)

# Ways of saying 「…」 that only ever mean it (the plain one too, so a
# 「…」 in front of it is dropped the same way). r142: a 「…」 after it
# stays with what follows -- 「…」 is about 「…」.
CLEAR_REMINDER_RE = re.compile(
    r"(?:記得|要記得)(?:叫|提醒|通知|敲|call|Call|CALL)我(?:一下下?|一聲)?(?:要)?"
    r"|提醒(?:一下下?)?我(?:一下下?|一聲)?(?:要)?"
    r"|(?:別|不要)讓我忘(?:記|了)(?:要)?"
    # r132: 「…」「…」「…」.
    r"|(?:幫我)?設(?:定|一?個)?(?:一?個)?提醒(?:我)?"
)
# r132: how early, said just before 「…」: 「…」「…」
# 「…」「…」「…」「…」「…」.
_SPAN = (
    r"(?:一個半(?:小時|鐘頭)|半個?(?:小時|鐘頭)"
    r"|(?:[0-9]+|[一二兩三四五六七八九十]+)\s*個?(?:分鐘|分|小時|鐘頭|天))"
)
ADVANCE = (
    rf"(?:提前|提早|預先){_SPAN}?|早一?(?:點|些)|前一(?:天晚上|晚|天)"
    rf"|(?:前|早){_SPAN}|{_SPAN}之?前"
)
ADVANCE_RE = re.compile(rf"(?P<advance>{ADVANCE})(?=(?:提醒|通知)我)")
SPAN_RE = re.compile(
    r"(?P<half>一個半|半個?)?(?P<n>[0-9]+|[一二兩三四五六七八九十]+)?\s*個?"
    r"(?P<unit>分鐘|分|小時|鐘頭|天)"
)
# r132: the request at the end, after what it is about: 「…」
# 「…」「…」「…」.
TRAILING_REQUEST_RE = re.compile(
    r"(?P<sep>[，,、。；;：:\s]*)"
    # r133: 「…」「…」.
    r"(?P<lead>(?:要記得|記得|到時候?|時間到了?|屆時|請|麻煩|幫我|再|"
    r"別忘了|別忘記|不要忘了|不要忘記)*)"
    rf"(?P<advance>{ADVANCE})?"
    r"(?:(?P<verb>提醒|通知|叫|敲|喊|call|Call|CALL)我(?:一下下?|一聲)?"
    # r133: 「…」「…」「…」.
    r"|(?P<plain>提醒|通知)(?:一下下?|一聲)"
    r"|(?P<forget>(?:別|不要)讓我忘(?:記|了)(?:了)?)"
    r"|(?P<tell>(?<=[到時候了])(?:再)?跟我(?:說|講)(?:一下下?|一聲)?))"
    r"(?:吧|喔|哦|啦|唷|喲|囉|呦|～|~|！|!|。|\.)*\s*$"
)
NEGATION_RE = re.compile(r"(?:不要|不用|不必|不需要|別|免|勿)\s*$")
# Ways that also have other meanings (「…」); they count as
# 「…」 only when the message also says when.
SPOKEN_REMINDER_RE = re.compile(
    r"(?:敲|戳|揪|喊|叫|call|Call|CALL|line|Line|LINE|賴)我(?:一下下?|一聲)?(?:要)?"
)
# 「…」 with nothing after it is 「…」.
WAKE_ME_RE = re.compile(r"(?:叫|鬧|吵)醒我(?:一下下?)?(?=[。！!～~]*$)")

# What may stand before such a verb in a request: politeness and
# 「…」-style words (no time of their own).
PREFIX_FILLER_RE = re.compile(r"請|麻煩|幫我|記得|等等|等一下|等下|待會兒?|晚點|晚一點|欸|喂")
# Repeat words (r115) may stand there too: 「…」.
REPEAT_WORDS_RE = re.compile(
    r"每個?(?:天|日|晚|週|周|星期|禮拜|月)[一二三四五六日天0-9十、，,和跟及與號的]*"
    r"|天天|平日|工作日|週末|周末|以後|從?(?:大後天|今天|明天|後天)(?:開始|起)"
)


# r120: what people in Taiwan call the platforms a saved link comes from,
# turned into the name the link's own summary and address use. 「…」 is
# Threads only where it is said as a place (「…」「…」「…」) --
# 乾脆、酥脆、脆皮 stay as they are; 「…」 likewise (串串香 is food).
_PLATFORMS = (
    (re.compile(r"(?<=[在從滑逛刷])脆|脆(?=上|文|友|串|看到|發的|分享|[pP][oO]|的(?:那篇|文|貼文|連結|網址|那個|那則))"),
     "Threads"),
    (re.compile(r"(?<=[在從滑逛刷])串串|串串(?=上|文|看到|的(?:那篇|文|貼文|連結|網址))"),
     "Threads"),
    (re.compile(r"哀居|(?<![A-Za-z])[iI][gG](?![A-Za-z])"), "Instagram"),
    (re.compile(r"臉書|(?<![A-Za-z])[fF][bB](?![A-Za-z])"), "Facebook"),
    (re.compile(r"油管|(?<![A-Za-z])[yY][tT](?![A-Za-z])"), "YouTube"),
    (re.compile(r"推特"), "Twitter"),
    (re.compile(r"低卡|(?<![A-Za-z])[dD]卡"), "Dcard"),
    (re.compile(r"批踢踢"), "PTT"),
    (re.compile(r"噗浪"), "Plurk"),
)


def with_platform_names(text: str) -> str:
    """「…」→「…」, 「…」→「…」."""

    for pattern, name in _PLATFORMS:
        text = pattern.sub(name, text)
    return text


def _count(text: str) -> int:
    if text.isdigit():
        return int(text)
    if text.startswith("十"):
        return 10 + _DIGITS.get(text[1:], 0)
    if "十" in text:
        tens, _, ones = text.partition("十")
        return _DIGITS[tens] * 10 + _DIGITS.get(ones, 0)
    return _DIGITS[text]


# r124: informal dates and times, as the reminder parser reads them. The
# user asked (2026-10-04) that Nota understand informal ways of saying when,
# after 「…」 was set for that same evening.
#
# 「…」「…」 and the Minguo year Taiwan uses (「…」 is
# 2026-10-06) are dates. Not inside an address (「…」, 「…」) and
# not a fraction of something counted (「…」).
_SLASH_DATE_RE = re.compile(
    r"(?<![A-Za-z0-9/.:%_=&?#-])"
    r"(?:(?P<year>(?:19|20)\d{2}|1[0-4]\d)\s*/\s*)?"
    r"(?P<month>1[0-2]|0?[1-9])\s*/\s*(?P<day>3[01]|[12][0-9]|0?[1-9])"
    # r132: 「…」 is the date too; r133: and a clock may follow it
    # straight away (「…」).
    r"(?:\s*[號日](?![後內前])"
    r"|(?![A-Za-z0-9/.%_]|\s*[顆杯打份碗匙包片條個瓶罐盒張次]))"
)
# r133: the weekday written after a date (「…」「…」) says
# nothing the date does not; it is dropped so it is not taken as words.
_WEEKDAY_NOTE_RE = re.compile(
    r"(?P<date>\d{1,2}月\d{1,2}日)\s*"
    r"(?:[（(]\s*(?:週|周|星期|禮拜)?[一二三四五六日天]\s*[）)]|(?:週|周|星期|禮拜)[一二三四五六日天])"
)
# r133: 「…」 is 7點 (「…」 keeps its 整理).
_ON_THE_HOUR_RE = re.compile(r"(?<=[點時])整(?![理齊個天體修頓合])")
_MINGUO_RE = re.compile(r"民國\s*(?P<year>1[0-4]\d|[1-9]\d)\s*年")
# 「…」「…」「…」 (「…」 keeps its own 「…」).
_AM_PM_RE = re.compile(
    r"(?P<said>(?:凌晨|早上|上午|中午|下午|傍晚|晚上)\s*)?"
    r"(?<![0-9])(?P<hour>1[0-2]|0?[1-9])(?::(?P<minute>[0-5][0-9]))?\s*"
    r"(?P<half>am|pm|a\.m\.|p\.m\.)(?![a-z])",
    re.IGNORECASE,
)
# r142: the half said first -- 「…」「…」「…」. Only with a
# clock after it, so 「…」「…」 stay air quality.
_HALF_FIRST_RE = re.compile(
    r"(?<![a-z])(?P<half>am|pm|a\.m\.|p\.m\.)\s*"
    r"(?P<hour>1[0-2]|0?[1-9])(?:[:：](?P<minute>[0-5][0-9])(?![0-9])|\s*[點時])",
    re.IGNORECASE,
)
_HOUR_WORD =r"[0-9]{1,2}|十[一二]?|[一二兩三四五六七八九十]"
# 「…」 is 2:00; 「…」 and 「…」 are 23:00; 「…」 is 0:00.
_NIGHT_RE = re.compile(rf"(?:半夜|深夜|午夜)\s*(?P<hour>{_HOUR_WORD})(?=\s*[點時:：])")
_MIDNIGHT_RE = re.compile(r"午夜(?:12點|十二點)?")
_EARLY_RE = re.compile(r"清晨|早晨|一大早")
# 「…」: reminded at 7 -- early rather than late.
_ABOUT_RE = re.compile(rf"(?P<hour>{_HOUR_WORD})點多")
# 「…」 is 「…」.
_CHINESE_MONTH = r"十[一二]?|[一二三四五六七八九]"
_CHINESE_DAY = r"三十一?|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九]"
_CHINESE_DATE_RE = re.compile(
    rf"(?<![一二三四五六七八九十兩個每])(?P<month>{_CHINESE_MONTH})月"
    rf"(?:(?P<day>{_CHINESE_DAY})[日號]|(?=[底初中]))"
)
_UNIT = r"(?:秒鐘?|分鐘?|個?小時|個?鐘頭|天)"
_COUNT_WORD = r"[0-9]+|[一二兩三四五六七八九十百]+"
# 「…」「…」「…」.
_MINUTES_RE = re.compile(r"(?P<n>[0-9]+)\s*(?:mins?|minutes?)(?![a-z])", re.IGNORECASE)
_HOURS_EN_RE = re.compile(r"(?P<n>[0-9]+)\s*(?:hrs?|hours?)(?![a-z])", re.IGNORECASE)
# 「…」 is 90 minutes (「…」 alone is a clock, 10:30).
_DECIMAL_SPAN_RE = re.compile(
    r"(?<![0-9.])(?P<n>[0-9]+\.[0-9]+)\s*(?P<unit>個?小時|個?鐘頭|天|分鐘?)"
)
# 「…」 is 「…」; 「…」「…」 too.
_AFTERWARDS_RE = re.compile(rf"(?P<span>(?:{_COUNT_WORD})\s*{_UNIT})\s*之後")
# Only where 再/過 starts the phrase: 「…」 is not 「…」.
_AGAIN_RE = re.compile(
    r"(?<![^\s，,。！!？?~～我你就那請煩])"
    rf"(?:再|過)\s*(?P<span>(?:{_COUNT_WORD})\s*{_UNIT}|半個?(?:小時|鐘頭))"
    r"(?!\s*(?:後|以後|之後))"
)


def slash_dates(text: str) -> str:
    """「…」→「…」, 「…」→「…」,
    「…」→「…」, 「…」→「…」, 「…」→
    「…」."""

    def plain(match: re.Match[str]) -> str:
        year = match.group("year")
        if year:
            year = f"{int(year) + 1911 if len(year) == 3 else year}年"
        return f"{year or ''}{int(match.group('month'))}月{int(match.group('day'))}日"

    def chinese(match: re.Match[str]) -> str:
        day = f"{_count(match.group('day'))}日" if match.group("day") else ""
        return f"{_count(match.group('month'))}月{day}"

    text = _MINGUO_RE.sub(lambda m: f"{int(m.group('year')) + 1911}年", text)
    text = _CHINESE_DATE_RE.sub(chinese, text)
    return _SLASH_DATE_RE.sub(plain, text)


def _hour(word: str) -> int:
    return int(word) if word.isdigit() else _count(word)


def informal_times(text: str) -> str:
    """The informal clock and span words, as plain ones: 「…」→「…」,
    「…」→「…」, 「…」→「…」, 「…」→「…」,
    「…」→「…」, 「…」→「…」, 「…」→「…」,
    「…」/「…」→「…」."""

    text = slash_dates(text)
    text = _WEEKDAY_NOTE_RE.sub(lambda m: m.group("date"), text)
    text = _ON_THE_HOUR_RE.sub("", text)
    text = _MINUTES_RE.sub(lambda m: f"{m.group('n')}分鐘", text)
    text = _HOURS_EN_RE.sub(lambda m: f"{m.group('n')}小時", text)

    def decimal(match: re.Match[str]) -> str:
        amount = float(match.group("n"))
        unit = match.group("unit")
        if unit.startswith("分"):
            return f"{round(amount * 60)}秒"
        if unit == "天":
            return f"{round(amount * 24)}小時"
        return f"{round(amount * 60)}分鐘"

    text = _DECIMAL_SPAN_RE.sub(decimal, text)

    def am_pm(match: re.Match[str]) -> str:
        hour = int(match.group("hour"))
        minute = f"{int(match.group('minute'))}分" if match.group("minute") else ""
        said = match.groupdict().get("said")
        if said:
            period = said.strip()
        elif match.group("half").lower().startswith("a"):
            period = "凌晨" if hour == 12 else "上午"
        else:
            period = "中午" if hour == 12 else "下午" if hour < 6 else "晚上"
        return f"{period}{hour}點{minute}"

    text = _AM_PM_RE.sub(am_pm, text)
    text = _HALF_FIRST_RE.sub(am_pm, text)

    def night(match: re.Match[str]) -> str:
        hour = _hour(match.group("hour"))
        return f"晚上{hour}" if 6 <= hour <= 11 else f"凌晨{hour}"

    text = _NIGHT_RE.sub(night, text)
    text = _MIDNIGHT_RE.sub("凌晨12點", text)
    text = _EARLY_RE.sub("早上", text)
    text = _ABOUT_RE.sub(lambda m: f"{m.group('hour')}點", text)
    text = _AFTERWARDS_RE.sub(lambda m: f"{m.group('span')}後", text)
    return _AGAIN_RE.sub(lambda m: f"{m.group('span')}後", text)


def spoken_times(text: str) -> str:
    """「…」→「…」, 「…」→「…」, 「…」→
    「…」, 「…」→「…」, 「…」→「…」, and the
    informal dates and clocks of informal_times() (r124)."""

    text = informal_times(text)
    text = _HOURS_AND_HALF_RE.sub(lambda m: f"{_count(m.group('count')) * 60 + 30}分鐘", text)
    text = _HALF_HOUR_RE.sub("30分鐘", text)
    text = _HOURS_RE.sub(lambda m: f"{_count(m.group('count'))}小時", text)
    text = _QUARTER_RE.sub("15分鐘", text)
    for pattern, plain in _DAY_PARTS:
        text = pattern.sub(plain, text)
    return text

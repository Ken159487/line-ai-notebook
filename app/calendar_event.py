"""「…」 on a reminder card (r126): the reminder as a calendar event.

The user asked (2026-10-05) for their reminders in Apple's calendar and
chose, of three ways, a button on the reminder card.

r127: the button opens a small page, PUBLIC_BASE_URL/calendar/<token>, in the
phone's own browser (LINE's openExternalBrowser=1). The page hands the event
(/calendar/<token>/event, text/calendar) to the browser, at once and by its
button. r126 linked the .ics itself, and an iPhone took a link ending in .ics
as a calendar to subscribe to -- the user got 「…」 instead of
adding the one event. The old .ics links on cards already sent still work.

- The link is signed with its own salt, so it cannot open a download or a
  thumbnail, nor they it. It names the reminder and its chat, and lasts
  about a year, like the card it sits on.
- It only ever returns the event of a reminder still waiting to be sent;
  a cancelled or already sent one gets a short note instead.
- A repeating reminder becomes a repeating event (RRULE).
- The event has no alarm of its own: Nota already reminds in LINE, so the
  phone would ring twice.

r128: the user found leaving LINE for each reminder too much and chose a
subscription instead: 「…」 gives each LINE account its own feed,
PUBLIC_BASE_URL/calendar/feed/<token>.ics, which the phone's calendar
fetches again by itself. The reminder cards no longer carry the button.

- The feed holds only the reminders and dated to-dos of that person's own
  chat with Nota (a scope starting with U). A group's never go in, nor
  anyone else's: the token names one person, and a group gets no feed.
- Its token is signed with its own salt and does not expire, as a
  subscription is meant to last.
- Cancelled reminders leave the feed. r131: so do sent ones -- the user
  found a reminder that had already gone off still in the calendar and
  asked for it gone; the calendar holds what is still to come.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from itsdangerous import BadSignature, URLSafeSerializer

from app.cards import CARD_COLOURS
from app.dialogue import normalize_reminder_content
from app.reminder_repeat import RepeatRule, reminder_repeat
from app.security import DownloadSigner

TAIPEI = ZoneInfo("Asia/Taipei")
CALENDAR_SALT = "nota-calendar-event"
CALENDAR_TTL_SECONDS = 400 * 24 * 60 * 60
EVENT_MINUTES = 15
FEED_SALT = "nota-calendar-feed"
FEED_HISTORY_DAYS = 30
FEED_AHEAD_DAYS = 400
MAX_FEED_EVENTS = 500
# r129: a calendar fetching the feed means it is subscribed; the reminder
# cards then say so instead of offering 加入行事曆 again (an iPhone would add
# a second, duplicate subscription). Fetched every 15 minutes to a few hours.
FEED_SEEN_KEY = "calendar_feed_seen"
FEED_SEEN_DAYS = 3
_CALENDAR_CLIENT_RE = re.compile(r"dataaccessd|calendar|ical", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s<>\"']+")
_TRAILING = "，,。.!！?？：:；;）)」』"
_WEEKDAYS = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")
# Taiwan keeps one offset all year, so one STANDARD block describes it.
_TIMEZONE = (
    "BEGIN:VTIMEZONE",
    "TZID:Asia/Taipei",
    "BEGIN:STANDARD",
    "DTSTART:19700101T000000",
    "TZOFFSETFROM:+0800",
    "TZOFFSETTO:+0800",
    "TZNAME:CST",
    "END:STANDARD",
    "END:VTIMEZONE",
)


def calendar_signer(settings: Any) -> DownloadSigner:
    return DownloadSigner(settings.download_signing_key, CALENDAR_TTL_SECONDS, salt=CALENDAR_SALT)


def calendar_url(settings: Any, reminder_id: int, owner_id: str) -> str:
    """The 「…」 link, or "" when Nota has no public address."""

    base = str(getattr(settings, "public_base_url", "") or "").rstrip("/")
    if not base or not owner_id:
        return ""
    token = calendar_signer(settings).create(int(reminder_id), owner_id)
    # LINE opens a link that carries openExternalBrowser=1 in the phone's own
    # browser. No .ics at the end: an iPhone would subscribe to it (r127).
    return f"{base}/calendar/{token}?openExternalBrowser=1"


def _links(content: str) -> list[str]:
    found: list[str] = []
    for match in _URL_RE.finditer(content):
        url = match.group(0).rstrip(_TRAILING)
        if url and url not in found:
            found.append(url)
    return found


def _escape(value: str) -> str:
    """iCalendar TEXT: backslash, semicolon and comma escaped, newlines as \\n."""

    value = value.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
    return value.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n")


def _fold(line: str) -> list[str]:
    """Lines of at most 75 octets; a continuation starts with a space."""

    pieces: list[str] = []
    current, size, limit = "", 0, 75
    for character in line:
        width = len(character.encode("utf-8"))
        if size + width > limit:
            pieces.append(current)
            current, size, limit = " ", 1, 75
        current += character
        size += width
    pieces.append(current)
    return pieces


def rrule(rule: RepeatRule) -> str:
    """The repeat as an RRULE. A monthly day past the 28th falls on the month's
    last day in shorter months, as Nota does (BYSETPOS=-1)."""

    if rule.every == "week":
        return "FREQ=WEEKLY;BYDAY=" + ",".join(_WEEKDAYS[day] for day in rule.days)
    if rule.every == "month":
        if rule.day <= 28:
            return f"FREQ=MONTHLY;BYMONTHDAY={rule.day}"
        days = ",".join(str(day) for day in range(28, rule.day + 1))
        return f"FREQ=MONTHLY;BYMONTHDAY={days};BYSETPOS=-1"
    return "FREQ=DAILY"


def reminder_title(content: str) -> str:
    """What the reminder is about, as on its card: the words without links."""

    links = _links(content)
    wording = " ".join(_URL_RE.sub(" ", content).split()).strip(" ，,。：:；;")
    title = normalize_reminder_content(wording).rstrip("。")
    return title or ("看這個連結" if links else "提醒")


def _moment(value: Any) -> datetime:
    moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(TAIPEI)


def _reminder_event(reminder: dict[str, Any], *, now: datetime, target: str = "") -> list[str]:
    start = _moment(reminder["due_at"])
    end = start + timedelta(minutes=EVENT_MINUTES)
    content = str(reminder.get("content") or "")
    links = _links(content)
    reminder_id = int(reminder["id"])
    notes = [f"對象：{target}"] if target else []
    notes += links
    notes.append(f"Nota 提醒 #{reminder_id}，時間到會在 LINE 提醒你。")
    lines = [
        "BEGIN:VEVENT",
        f"UID:nota-reminder-{reminder_id}@nota",
        f"DTSTAMP:{now.astimezone(UTC):%Y%m%dT%H%M%SZ}",
        f"DTSTART;TZID=Asia/Taipei:{start:%Y%m%dT%H%M%S}",
        f"DTEND;TZID=Asia/Taipei:{end:%Y%m%dT%H%M%S}",
        f"SUMMARY:{_escape(reminder_title(content))}",
    ]
    rule = reminder_repeat(reminder)
    if rule is not None:
        lines.append(f"RRULE:{rrule(rule)}")
    if links:
        lines.append(f"URL:{links[0]}")
    return [*lines, f"DESCRIPTION:{_escape(chr(10).join(notes))}", "END:VEVENT"]


def _item_event(item: dict[str, Any], *, now: datetime) -> list[str]:
    """A dated to-do or event (r128): a whole-day one on its day(s), a timed
    one at its time."""

    kind = "行程" if item.get("item_type") == "event" else "待辦"
    lines = [
        "BEGIN:VEVENT",
        f"UID:nota-item-{int(item['id'])}@nota",
        f"DTSTAMP:{now.astimezone(UTC):%Y%m%dT%H%M%SZ}",
    ]
    start_value = item.get("start_at") or item.get("due_at")
    start = _moment(start_value)
    if item.get("all_day") and item.get("start_at"):
        last = _moment(item.get("end_at") or start_value).date()
        lines += [
            f"DTSTART;VALUE=DATE:{start.date():%Y%m%d}",
            f"DTEND;VALUE=DATE:{last + timedelta(days=1):%Y%m%d}",
        ]
    else:
        end = _moment(item["end_at"]) if item.get("end_at") else start
        end = max(end, start + timedelta(minutes=EVENT_MINUTES))
        lines += [
            f"DTSTART;TZID=Asia/Taipei:{start:%Y%m%dT%H%M%S}",
            f"DTEND;TZID=Asia/Taipei:{end:%Y%m%dT%H%M%S}",
        ]
    title = " ".join(str(item.get("title") or "").split()) or kind
    note = f"Nota {kind} #{int(item['id'])}"
    return [*lines, f"SUMMARY:{_escape(title)}", f"DESCRIPTION:{_escape(note)}", "END:VEVENT"]


def _document(events: list[list[str]], header: list[str] | None = None) -> str:
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Nota//LINE AI Notebook//ZH-TW",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        *(header or []),
        *_TIMEZONE,
        *[line for event in events for line in event],
        "END:VCALENDAR",
    ]
    return "".join(f"{piece}\r\n" for line in lines for piece in _fold(line))


def reminder_ics(reminder: dict[str, Any], *, now: datetime, target: str = "") -> str:
    """One reminder as an iCalendar file with one event."""

    return _document([_reminder_event(reminder, now=now, target=target)])


# --- r128: the subscription ----------------------------------------------------


def is_personal_chat(scope_id: str) -> bool:
    """A LINE user's own chat with Nota. Groups (C...) and rooms (R...) are not."""

    return scope_id.startswith("U")


def _feed_serializer(settings: Any) -> URLSafeSerializer:
    return URLSafeSerializer(settings.download_signing_key, salt=FEED_SALT)


def feed_url(settings: Any, user_id: str) -> str:
    """This person's own subscription address; "" for a group or without a
    public address."""

    base = str(getattr(settings, "public_base_url", "") or "").rstrip("/")
    if not base or not is_personal_chat(user_id):
        return ""
    return f"{base}/calendar/feed/{_feed_serializer(settings).dumps({'feed': user_id})}.ics"


def feed_owner(settings: Any, token: str) -> str | None:
    """Whose feed a token opens; None for anything else (another kind of
    link, a group, a forgery)."""

    try:
        payload = _feed_serializer(settings).loads(token)
    except BadSignature:
        return None
    owner = payload.get("feed") if isinstance(payload, dict) else None
    return owner if isinstance(owner, str) and is_personal_chat(owner) else None


def is_calendar_client(user_agent: str) -> bool:
    """An iPhone's or Mac's Calendar, Google Calendar and the like -- not a
    browser someone opened the address in."""

    return bool(_CALENDAR_CLIENT_RE.search(user_agent)) and not user_agent.startswith("Mozilla/")


def feed_ics(
    reminders: list[dict[str, Any]],
    items: list[dict[str, Any]],
    *,
    now: datetime,
    target_of: Callable[[dict[str, Any]], str] = lambda reminder: "",
) -> str:
    """A person's calendar: their reminders and dated to-dos, as events."""

    events = [
        _reminder_event(reminder, now=now, target=target_of(reminder))
        for reminder in reminders[:MAX_FEED_EVENTS]
    ]
    events += [_item_event(item, now=now) for item in items[: MAX_FEED_EVENTS - len(events)]]
    header = [
        "X-WR-CALNAME:Nota 提醒",
        f"X-WR-CALDESC:{_escape('你在 LINE 跟 Nota 設定的提醒和待辦')}",
        "X-WR-TIMEZONE:Asia/Taipei",
        "REFRESH-INTERVAL;VALUE=DURATION:PT15M",
        "X-PUBLISHED-TTL:PT15M",
    ]
    return _document(events, header)


_PAGE = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>加入行事曆 · Nota</title>
<style>
body{margin:0;background:#F2F3F6;font-family:-apple-system,"PingFang TC","Noto Sans TC",sans-serif;
color:#1B1F27;display:flex;justify-content:center;padding:32px 16px}
main{width:100%;max-width:360px}
.card{background:__COLOUR__;color:#FFFFFF;border-radius:20px;padding:24px}
.label{font-size:13px;color:#F3D9E2;margin:0}
h1{font-size:22px;line-height:1.45;margin:6px 0 4px}
.when{font-size:16px;font-weight:700;margin:0}
.note{font-size:13px;color:#F3D9E2;margin:10px 0 0}
a.add{display:block;margin-top:22px;height:48px;line-height:48px;border-radius:24px;
background:#FFFFFF;color:__COLOUR__;font-size:16px;font-weight:700;text-align:center;
text-decoration:none}
.hint{font-size:13px;line-height:1.6;color:#4A5160;margin:16px 0 0}
</style>
</head>
<body>
<main>
<div class="card">
<p class="label">Nota 提醒</p>
<h1>__TITLE__</h1>
<p class="when">__WHEN__</p>
__REPEAT__
<a class="add" id="add" href="__EVENT__">加入行事曆</a>
</div>
<p class="hint">iPhone 會跳出這個行程，按「加入」或「全部加入」就好。
沒有跳出來的話，點上面的按鈕。</p>
</main>
<script>
setTimeout(function () { location.href = document.getElementById("add").href; }, 400);
</script>
</body>
</html>
"""


def calendar_page(reminder: dict[str, Any], *, event_path: str, when: str) -> str:
    """The page the button opens: what and when, and 「…」, which the
    page also follows by itself once, so one tap on the card is enough where
    the browser allows it."""

    repeat = (
        '<p class="note">這是重複的提醒，會加成重複的行程。</p>'
        if reminder_repeat(reminder) is not None
        else ""
    )
    page = _PAGE.replace("__COLOUR__", CARD_COLOURS["reminder"])
    page = page.replace("__REPEAT__", repeat)
    page = page.replace("__EVENT__", html.escape(event_path, quote=True))
    page = page.replace("__WHEN__", html.escape(when))
    title = reminder_title(str(reminder.get("content") or ""))
    return page.replace("__TITLE__", html.escape(title))

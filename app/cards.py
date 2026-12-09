"""LINE Flex cards for Nota's replies.

r102 added the plumbing; r104 is the design the user signed off on
2026-09-29 (canvas "…"): a navy card that reads the same in
LINE's light and dark chat rooms, a white icon tile, and lines only where
they do a job -- the button bar under the content, an outline around what
opens, and rules between list rows.

The text reply is always kept. It is the card's altText (notification
preview, chat list), what the conversation history stores, and what is sent
instead whenever a card cannot be: a mention in a group, a card that is too
large, LINE rejecting it.

r174: the cards follow the Apple design system the user asked for
(2026-11-29, styles.refero.design), on its dark surfaces -- a white card
glared in LINE's dark mode: a carbon card, light type, hairlines, one blue
for actions, pill buttons, no shadows. Each kind of card keeps a colour of
its own as the deep circle behind its icon (WASHES); THEME reads the colours
of the card being built.

Buttons are LINE "message" actions: tapping one sends a short command such
as 「…」 as the user, so it goes through the ordinary text
handling and its ownership checks -- nothing trusts a hidden payload.
Links use "uri" actions (LINE's in-app browser).
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

# LINE limits: altText 400 characters, action label 20, message action text
# 300, uri 1000. A bubble may be up to 30 KB; stay under it.
MAX_ALT_TEXT = 400
MAX_LABEL = 20
MAX_ACTION_TEXT = 300
MAX_URI = 1000
MAX_CARD_BYTES = 24_000
# Longer notes still get a card, cut here, rather than falling back to the
# one-line text reply.
MAX_BODY_CHARS = 2_000

# r174: the system's tokens. LINE Flex cannot set a font or letter spacing
# and has only regular and bold; on an iPhone its face is SF already. Nor can
# a card follow the phone's light or dark mode: it is one card for both, and
# the user found the white one too bright in the dark (2026-11-29).
CARD = "#1D1D1F"  # Carbon
FROST = "#F5F5F7"  # text
ASH = "#A1A1A6"  # secondary text: 4.5:1 or better on CARD and SURFACE
HAIRLINE = "#424245"
SURFACE = "#2C2C2E"  # what opens, is copied or is quoted
TRACK = "#48484A"  # the track under a bar
# Filled buttons only.
APPLE_BLUE = "#0071E3"
ON_FILL = "#FFFFFF"
# Outlined buttons and links: the system's blue for dark surfaces.
SIGNAL_BLUE = "#2997FF"
# Not in the system, kept on purpose: 確定刪除 cannot be undone, so it must
# not look like every other blue button.
ALERT = "#D6343B"
# The deep circle behind each kind's icon. Related cards share one: 提醒 and
# 時間到, 照片 and 找照片, a link and its 摘要.
WASHES = {
    "note": "#353470",  # 靛藍
    "link": "#13504C",  # 青綠
    "photo": "#4B2F6B",  # 紫
    "file": "#5A4026",  # 駝
    "reminder": "#0D486E",  # 天藍
    "found": "#25502A",  # 綠
    "not_found": SURFACE,
    "delete": "#552327",  # 紅
    "ledger": "#5C4A08",  # 黃
}


def theme_for(kind: str) -> dict[str, str]:
    """The colours of one kind of card: the same everywhere but its wash."""

    return {
        "card": CARD,
        "text": FROST,
        "muted": ASH,
        "line": HAIRLINE,
        "inset": SURFACE,
        "track": TRACK,
        "action": APPLE_BLUE,
        "link": SIGNAL_BLUE,
        "on_action": ON_FILL,
        "danger": ALERT,
        "tile": WASHES[kind],
        "alert_tile": WASHES["delete"],
    }


_CURRENT_THEME: ContextVar[dict[str, str]] = ContextVar("nota_card_theme")
# Outside a builder (and after one) THEME is the note's colours.
DEFAULT_THEME = theme_for("note")


class _Theme(Mapping[str, str]):
    """The colours of the card being built; the note's outside a builder."""

    def __getitem__(self, key: str) -> str:
        return _CURRENT_THEME.get(DEFAULT_THEME)[key]

    def __iter__(self) -> Iterator[str]:
        return iter(_CURRENT_THEME.get(DEFAULT_THEME))

    def __len__(self) -> int:
        return len(_CURRENT_THEME.get(DEFAULT_THEME))


THEME: Mapping[str, str] = _Theme()


def _themed(kind: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Build the decorated card in the colours of `kind`."""

    def decorate(builder: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(builder)
        def build(*args: Any, **kwargs: Any) -> Any:
            token = _CURRENT_THEME.set(theme_for(kind))
            try:
                return builder(*args, **kwargs)
            finally:
                _CURRENT_THEME.reset(token)

        return build

    return decorate


# Bump when an icon file changes: LINE caches images by URL.
ICON_VERSION = "6"
# r105: the tile icon moves once when the card appears (APNG, num_plays 1).
# LINE plays at most 10 animated images per message, so a carousel must not
# animate every bubble. False shows the same icons still.
ANIMATED_ICONS = True

# The commands the card buttons send. Kept here so the group gate that lets
# them through without an @ mention and the handler that reads them agree
# exactly.
CARD_COMMAND_RE = re.compile(
    r"^(刪除這筆|確定刪除|保留|看摘要|取消提醒|傳原檔)\s*#\s*(\d{1,9})$"
)
# r106: a picker button (改時間) answers with a postback, not a message. Only
# postbacks carrying this prefix are Nota's own; anything else is dropped.
POSTBACK_PREFIX = "nota:"
# r107 adds the 「…」 card's buttons: 10 分鐘後 / 1 小時後 carry the
# reminder's words (LINE postback data holds up to 300 characters), and
# 知道了 only acknowledges. r130: 加入行事曆 (calendar:<reminder id>). r139:
# 從行事曆移除 (uncalendar:<reminder id>). r143: 不對？ (wrong:<kind>:<id>).
_POSTBACK_RE = re.compile(
    r"nota:(?:(reschedule|calendar|uncalendar):(\d{1,9})|(snooze):(10|60):(.{1,200})|(ack)"
    r"|(wrong):(note|reminder|search|list|ledger):(\d{1,9}))",
    re.S,
)
MAX_POSTBACK_DATA = 300
MAX_CAROUSEL_BYTES = 45_000
MAX_CAROUSEL_PHOTOS = 10
_URL_RE = re.compile(r"https?://\S+")
# A value worth copying on its own: letters and digits with at least one
# digit, five or more characters -- 「…」, 「…」, a phone
# number. Dates are left out.
_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9][A-Za-z0-9-]{3,}[A-Za-z0-9](?![A-Za-z0-9])")
_DATE_RE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}")
MAX_CLIPBOARD = 1000

Tone = Literal["normal", "primary", "danger", "danger_primary"]


@dataclass(frozen=True, slots=True)
class Action:
    label: str
    kind: Literal["message", "uri", "datetime", "clipboard", "postback"]
    value: str
    tone: Tone = "normal"
    initial: str = ""
    minimum: str = ""
    display: str = ""


def say(label: str, text: str, tone: Tone = "normal") -> Action:
    return Action(label, "message", text, tone)


def open_link(label: str, url: str, tone: Tone = "normal") -> Action:
    return Action(label, "uri", url, tone)


def pick_time(label: str, data: str, *, initial: str, minimum: str) -> Action:
    """LINE's date-and-time picker; the choice comes back as a postback."""

    return Action(label, "datetime", data, "primary", initial, minimum)


def copy(label: str, text: str, tone: Tone = "normal") -> Action:
    return Action(label, "clipboard", text, tone)


def send_back(label: str, data: str, display: str, tone: Tone = "normal") -> Action:
    """A postback: LINE shows `display` as the user's message and sends
    `data` to Nota without it appearing in the chat."""

    return Action(label, "postback", data, tone, display=display)


ACK_DATA = "nota:ack"


def snooze_data(minutes: int, content: str) -> str:
    return f"{POSTBACK_PREFIX}snooze:{minutes}:{content}"


def snooze_content(delivery_text: str) -> str:
    """The reminder's own words back from its delivery text: 「…」 ->
    「…」, links kept."""

    text = " ".join(delivery_text.replace("：\n", " ").split())
    for lead in ("記得", "別忘了", "不要忘記"):
        if text.startswith(lead):
            text = text[len(lead):]
            break
    return text.strip(" 。！!：:")


def reschedule_data(reminder_id: int) -> str:
    return f"{POSTBACK_PREFIX}reschedule:{reminder_id}"


def calendar_data(reminder_id: int) -> str:
    return f"{POSTBACK_PREFIX}calendar:{reminder_id}"


def uncalendar_data(reminder_id: int) -> str:
    return f"{POSTBACK_PREFIX}uncalendar:{reminder_id}"


def wrong_data(kind: str, item_id: int) -> str:
    """r143: 「…」 under a card. `kind` is what the card was about (note,
    reminder, search, list, ledger); the number is its note, reminder or
    ledger entry, 0 for a search or a list."""

    return f"{POSTBACK_PREFIX}wrong:{kind}:{item_id}"


def calendar_button(reminder_id: int, *, added: bool) -> Action:
    """…"""

    if added:
        return send_back("從行事曆移除", uncalendar_data(reminder_id), "從行事曆移除")
    return send_back("加入行事曆", calendar_data(reminder_id), "加入行事曆")


def parse_postback(data: str) -> tuple[str, int, str] | None:
    """(action, number, words): ("reschedule", reminder id, ""), ("calendar",
    reminder id, ""), ("uncalendar", reminder id, ""), ("snooze", minutes, the
    reminder's words), ("wrong", item id, its kind) or ("ack", 0, "")."""

    match = _POSTBACK_RE.fullmatch(data.strip())
    if match is None:
        return None
    if match.group(1):
        return (match.group(1), int(match.group(2)), "")
    if match.group(3):
        return (match.group(3), int(match.group(4)), match.group(5).strip())
    if match.group(7):
        return ("wrong", int(match.group(9)), match.group(8))
    return ("ack", 0, "")


def is_nota_postback(event: dict[str, Any]) -> bool:
    data = str((event.get("postback") or {}).get("data") or "")
    return event.get("type") == "postback" and parse_postback(data) is not None


def find_code(text: str) -> str:
    """The one code-like value in a short note, or "" when there is none or
    more than one (then the whole text is what gets copied)."""

    found: list[str] = []
    for token in _CODE_RE.findall(text):
        if not any(ch.isdigit() for ch in token) or _DATE_RE.fullmatch(token):
            continue
        if token not in found:
            found.append(token)
    return found[0] if len(found) == 1 else ""


def card_command(text: str) -> tuple[str, int] | None:
    match = CARD_COMMAND_RE.fullmatch(re.sub(r"\s+", " ", text.strip()))
    return (match.group(1), int(match.group(2))) if match else None


def is_card_command(text: str) -> bool:
    """r136: the ledger cards' buttons too (「…」「…」)."""

    from app.ledger import is_ledger_button

    return card_command(text) is not None or is_ledger_button(text)


def icon_url(base_url: str, name: str) -> str:
    return f"{base_url.rstrip('/')}/icons/{name}.png?v={ICON_VERSION}" if base_url else ""


def tile_icon(base_url: str, name: str) -> str:
    """The icon for a card's header tile: the animated one when enabled."""

    return icon_url(base_url, f"{name}-anim" if ANIMATED_ICONS else name)


def _openable(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme in {"http", "https"} and bool(parts.netloc) and len(url) <= MAX_URI


def _text(value: str, **style: Any) -> dict[str, Any]:
    return {"type": "text", "text": value or " ", "wrap": True, **style}


def _action(action: Action) -> dict[str, Any]:
    label = action.label[:MAX_LABEL]
    if action.kind == "uri":
        return {"type": "uri", "label": label, "uri": action.value}
    if action.kind == "datetime":
        picker = {
            "type": "datetimepicker",
            "label": label,
            "data": action.value,
            "mode": "datetime",
        }
        if action.initial:
            picker["initial"] = action.initial
        if action.minimum:
            picker["min"] = action.minimum
        return picker
    if action.kind == "clipboard":
        return {"type": "clipboard", "label": label, "clipboardText": action.value[:MAX_CLIPBOARD]}
    if action.kind == "postback":
        postback = {"type": "postback", "label": label, "data": action.value[:MAX_POSTBACK_DATA]}
        if action.display:
            postback["displayText"] = action.display[:MAX_ACTION_TEXT]
        return postback
    return {"type": "message", "label": label, "text": action.value[:MAX_ACTION_TEXT]}


def _tile(
    icon: str, background: str, *, size: int = 48, outline: bool = False
) -> dict[str, Any]:
    glyph = round(size * 0.5)
    image: dict[str, Any] = {
        "type": "image", "url": icon, "size": f"{glyph}px", "aspectRatio": "1:1"
    }
    if "-anim.png" in icon:
        image["animated"] = True
    tile: dict[str, Any] = {
        "type": "box",
        "layout": "vertical",
        "flex": 0,
        "width": f"{size}px",
        "height": f"{size}px",
        "cornerRadius": f"{size // 2}px",
        "backgroundColor": background,
        "justifyContent": "center",
        "alignItems": "center",
        "contents": [image],
    }
    if outline:
        # 查不到: an outlined circle, empty like the result.
        tile["backgroundColor"] = THEME["card"]
        tile["borderWidth"] = "1px"
        tile["borderColor"] = THEME["line"]
    return tile


def _header(
    icon: str, title: str, meta: str = "", *, tile: str | None = None, outline: bool = False
) -> dict[str, Any]:
    """r174: the icon, the title and the small line under it, stacked on the
    card's one left edge -- everything below starts there too."""

    texts = [_text(title, size="21px", weight="bold", color=THEME["text"])]
    if meta:
        texts.append(_text(meta, size="12px", color=THEME["muted"]))
    column = {"type": "box", "layout": "vertical", "spacing": "4px", "contents": texts}
    contents = (
        [_tile(icon, tile or THEME["tile"], outline=outline), column] if icon else [column]
    )
    return {
        "type": "box",
        "layout": "vertical",
        "spacing": "12px",
        "paddingTop": "24px",
        "paddingStart": "24px",
        "paddingEnd": "24px",
        "contents": contents,
    }


def _section(*contents: dict[str, Any], top: str = "16px") -> dict[str, Any]:
    return {
        "type": "box",
        "layout": "vertical",
        "spacing": "12px",
        "paddingTop": top,
        "paddingStart": "24px",
        "paddingEnd": "24px",
        "contents": list(contents),
    }


def _chip(*labels: str) -> dict[str, Any]:
    """Small pills (「…」) side by side, each as wide as its words."""

    chips: list[dict[str, Any]] = [
        {
            "type": "box",
            "layout": "vertical",
            "flex": 0,
            "cornerRadius": "12px",
            "backgroundColor": THEME["inset"],
            "paddingTop": "4px",
            "paddingBottom": "4px",
            "paddingStart": "12px",
            "paddingEnd": "12px",
            "contents": [_text(label, size="12px", color=THEME["text"], wrap=False)],
        }
        for label in labels
    ]
    return {
        "type": "box",
        "layout": "horizontal",
        "spacing": "8px",
        "contents": [*chips, {"type": "filler"}],
    }


def _paragraph(value: str, size: str = "17px") -> dict[str, Any]:
    if len(value) > MAX_BODY_CHARS:
        value = value[: MAX_BODY_CHARS - 1] + "…"
    return _text(value, size=size, color=THEME["text"], lineSpacing="6px")


# r110: social posts are titled by their author (「…」);
# their subject is the post itself, carried in the page description.
_SOCIAL_HOSTS = {"threads.com", "threads.net", "instagram.com", "facebook.com", "x.com",
                 "twitter.com"}
_GENERIC_SUBJECTS = {"threads", "instagram", "facebook", "x", "twitter", "登入", "log in",
                     "login", "threads • 登入"}
_AUTHOR_RE = re.compile(r"上的\s*(.+?)\s*（@|^(.+?) \(@[^)]*\) on ")
MAX_SUBJECT = 80


def link_subject(url: str, title: str, description: str) -> tuple[str, str]:
    """(主旨, 來源) for a link box: the page title, or for a social post its
    first line of text, with the site (and the author, when known) below.
    An empty subject means the box shows the address as before."""

    host = (urlsplit(url).hostname or "").lower().removeprefix("www.").removeprefix("m.")
    title = " ".join(title.split())
    if host in _SOCIAL_HOSTS:
        line = next((part.strip() for part in description.splitlines() if part.strip()), "")
        author_match = _AUTHOR_RE.search(title)
        author = next((g for g in author_match.groups() if g), "") if author_match else ""
        subject = " ".join(line.split()) or title
        source = f"{host} · {author}" if author else host
    else:
        subject, source = title, host
    if subject.lower() in _GENERIC_SUBJECTS:
        subject = ""
    if len(subject) > MAX_SUBJECT:
        subject = subject[: MAX_SUBJECT - 1].rstrip() + "…"
    return subject, source


def _link_box(url: str, icon_base: str, subject: str = "", source: str = "") -> dict[str, Any]:
    parts = urlsplit(url)
    host = parts.netloc.removeprefix("www.") or url
    rest = (parts.path.strip("/") + (f"?{parts.query}" if parts.query else "")) or "/"
    lines = (
        [
            _text(subject, size="14px", weight="bold", color=THEME["text"], maxLines=2),
            _text(source or host, size="12px", color=THEME["muted"], maxLines=1),
        ]
        if subject
        else [
            _text(host, size="14px", weight="bold", color=THEME["text"], maxLines=1),
            _text(rest, size="12px", color=THEME["muted"], maxLines=1),
        ]
    )
    column = {
        "type": "box",
        "layout": "vertical",
        "flex": 1,
        "spacing": "4px",
        "contents": lines,
    }
    contents: list[dict[str, Any]] = [column]
    if icon_base:
        contents.append(
            {
                "type": "image",
                "url": icon_url(icon_base, "open-muted"),
                "size": "18px",
                "aspectRatio": "1:1",
                "flex": 0,
            }
        )
    box: dict[str, Any] = {
        "type": "box",
        "layout": "horizontal",
        "spacing": "12px",
        "alignItems": "center",
        "backgroundColor": THEME["inset"],
        "cornerRadius": "8px",
        "paddingAll": "12px",
        "contents": contents,
    }
    if _openable(url):
        box["action"] = _action(open_link("開啟連結", url))
    return box


def _inset(*contents: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "box",
        "layout": "vertical",
        "spacing": "4px",
        "backgroundColor": THEME["inset"],
        "cornerRadius": "8px",
        "paddingAll": "16px",
        "contents": list(contents),
    }


def _pill(action: Action, size: str = "17px") -> dict[str, Any]:
    """One button, a 44px pill: the card's main action filled blue, 確定刪除
    filled red, every other one outlined in link blue."""

    outlined = action.tone not in {"primary", "danger_primary"}
    if action.tone == "danger_primary":
        background, colour = THEME["danger"], THEME["on_action"]
    elif action.tone == "primary":
        background, colour = THEME["action"], THEME["on_action"]
    else:
        background, colour = THEME["card"], THEME["link"]
    pill: dict[str, Any] = {
        "type": "box",
        "layout": "vertical",
        "flex": 1,
        "height": "44px",
        "cornerRadius": "22px",
        "backgroundColor": background,
        "justifyContent": "center",
        "paddingStart": "8px",
        "paddingEnd": "8px",
        "action": _action(action),
        "contents": [
            _text(
                action.label,
                size=size,
                align="center",
                color=colour,
                wrap=False,
                adjustMode="shrink-to-fit",
            )
        ],
    }
    if outlined:
        pill["borderWidth"] = "1px"
        pill["borderColor"] = THEME["link"]
    return pill


def _footer(actions: list[Action], more: list[Action] | None = None) -> list[dict[str, Any]]:
    """r125: the buttons as pills side by side; four go in two rows of two.
    r126: `more` is a row of its own below them (「…」)."""

    rows = [actions[i : i + 2] for i in range(0, len(actions), 2)] if len(actions) > 3 else [
        actions
    ]
    if more:
        rows.append(more)
    return [
        {
            "type": "box",
            "layout": "vertical",
            "spacing": "8px",
            "paddingTop": "20px",
            "paddingStart": "24px",
            "paddingEnd": "24px",
            "contents": [
                {
                    "type": "box",
                    "layout": "horizontal",
                    "spacing": "8px",
                    "contents": [
                        _pill(action, "14px" if len(row) > 2 else "17px") for action in row
                    ],
                }
                for row in rows
            ],
        }
    ]


def _wrong_link(kind: str, item_id: int) -> dict[str, Any]:
    """r143: a quiet 「…」 under the card, for when Nota got it wrong. It
    sends a postback; LINE shows 「…」 as the user's message."""

    action = send_back("不對？", wrong_data(kind, item_id), "不對")
    return {
        "type": "box",
        "layout": "horizontal",
        "paddingTop": "16px",
        "paddingStart": "24px",
        "paddingEnd": "24px",
        "contents": [
            _text("不對？", size="12px", color=THEME["link"], flex=0, wrap=False,
                  action=_action(action)),
            {"type": "filler"},
        ],
    }


def _bubble(
    sections: list[dict[str, Any]],
    actions: list[Action],
    *,
    hero: dict[str, Any] | None = None,
    size: str = "mega",
    more: list[Action] | None = None,
    wrong: tuple[str, int] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "type": "box",
        "layout": "vertical",
        "paddingAll": "0px",
        "paddingBottom": "24px",
        "backgroundColor": THEME["card"],
        "contents": list(sections),
    }
    if actions:
        body["contents"].extend(_footer(actions, more))
    if wrong is not None:
        body["contents"].append(_wrong_link(*wrong))
    bubble: dict[str, Any] = {
        "type": "bubble",
        "size": size,
        "body": body,
        "styles": {"body": {"backgroundColor": THEME["card"]}},
    }
    if hero is not None:
        bubble["hero"] = hero
        bubble["styles"]["hero"] = {"backgroundColor": THEME["inset"]}
    return bubble


@_themed("note")
def note_saved(
    *, text: str, note_id: int, saved_at: str, icon_base: str, title: str = "已記下"
) -> dict[str, Any]:
    """「…」: the whole note as sent -- no copy hint, no 「…」.
    r122: 「…」 shows a note with the words just added to it."""

    meta = " · ".join(part for part in (saved_at, f"#{note_id}") if part)
    return _bubble(
        [
            _header(tile_icon(icon_base, "note"), title, meta),
            _section(_paragraph(text.strip())),
        ],
        [say("刪除這筆", f"刪除這筆 #{note_id}", "danger")],
        wrong=("note", note_id),
    )


@_themed("link")
def link_saved(
    *,
    urls: list[str],
    remark: str,
    note_id: int,
    saved_at: str,
    icon_base: str,
    subjects: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """「…」: each link in an outlined box that opens it, named by its
    subject when the page was read in time (r110), then the user's own
    words. The page summary comes later (看摘要)."""

    meta = " · ".join(part for part in (saved_at, f"#{note_id}") if part)
    known = subjects or {}
    parts = [_link_box(url, icon_base, *known.get(url, ("", ""))) for url in urls[:3]]
    if remark.strip():
        parts.append(_paragraph(remark.strip()))
    return _bubble(
        [_header(tile_icon(icon_base, "link"), "連結已保存", meta), _section(*parts)],
        [
            say("看摘要", f"看摘要 #{note_id}", "primary"),
            say("刪除", f"刪除這筆 #{note_id}", "danger"),
        ],
        wrong=("note", note_id),
    )


@_themed("link")
def link_summary(
    *, summary: str, url: str, saved_on: str, note_id: int, icon_base: str
) -> dict[str, Any]:
    host = urlsplit(url).netloc.removeprefix("www.")
    meta = " · ".join(
        part for part in (host, f"{saved_on} 存的" if saved_on else "", f"#{note_id}") if part
    )
    actions = [say("刪除", f"刪除這筆 #{note_id}", "danger")]
    if _openable(url):
        actions.insert(0, open_link("開啟連結", url, "primary"))
    return _bubble(
        [
            _header(tile_icon(icon_base, "summary"), "連結摘要", meta),
            _section(_paragraph(summary.strip())),
        ],
        actions,
    )


@_themed("delete")
def delete_confirm(
    *, label: str, kind: str, saved_on: str, note_id: int, icon_base: str
) -> dict[str, Any]:
    """…"""

    meta = " · ".join(part for part in (kind, saved_on, f"#{note_id}") if part)
    return _bubble(
        [
            _header(
                tile_icon(icon_base, "trash-alert"),
                "要刪除這筆嗎？",
                meta,
                tile=THEME["alert_tile"],
            ),
            _section(_inset(_text(label, size="14px", color=THEME["text"], lineSpacing="5px"))),
            _section(_text("刪除後無法從 LINE 復原", size="12px", color=THEME["muted"]),
                     top="12px"),
        ],
        [
            say("確定刪除", f"確定刪除 #{note_id}", "danger_primary"),
            say("保留", f"保留 #{note_id}"),
        ],
    )


def _ruled(parts: list[dict[str, Any]], spacing: str = "12px") -> dict[str, Any]:
    """r174: parts under hairlines, on the card itself -- no panel."""

    contents: list[dict[str, Any]] = []
    for part in parts:
        contents += [{"type": "separator", "color": THEME["line"]}, part]
    return {"type": "box", "layout": "vertical", "spacing": spacing, "contents": contents}


# With a value longer than this on a card, its values all go under their
# labels instead of beside them.
MAX_BESIDE = 16


def _row(label: str, value: str, *, beside: bool) -> dict[str, Any]:
    """Label left and value right, or the value on the left edge below, so no
    value ever starts somewhere in the middle."""

    return {
        "type": "box",
        "layout": "horizontal" if beside else "vertical",
        "spacing": "16px" if beside else "4px",
        "contents": [
            _text(label, size="14px", color=THEME["muted"], flex=0),
            _text(value, size="14px", color=THEME["text"],
                  **({"flex": 1, "align": "end"} if beside else {})),
        ],
    }


def _rows(rows: list[tuple[str, str]]) -> dict[str, Any]:
    """Label/value rows, each under a hairline; one way for the whole card."""

    beside = all(len(value) <= MAX_BESIDE for _, value in rows)
    return _section(_ruled([_row(label, value, beside=beside) for label, value in rows]))


@_themed("reminder")
def reminder_set(
    *,
    title: str,
    day_label: str,
    time_label: str,
    countdown: str,
    what: str,
    links: list[str],
    target: str,
    reminder_id: int,
    picker_initial: str,
    picker_minimum: str,
    icon_base: str,
    repeat: str = "",
    calendar: bool = False,
    in_calendar: bool = False,
    habit: str = "",
) -> dict[str, Any]:
    """「…」 / 「…」: the time large, what and for whom in
    rows, any link in its own box. 改時間 opens LINE's date-time picker;
    取消提醒 sends 「…」. r115: a repeating reminder shows how it
    repeats, its next time, and 停止重複 (the same 「…」).
    r129: 加入行事曆, on a row of its own. r130: the button asks Nota when
    tapped (a postback) -- a card does not change once sent, so it cannot
    know. r137: no 「…」 label: the user read it as something
    they had done ("…"). r139: tapping it
    is what puts the reminder in the calendar; a card for one already in
    (改時間 after adding it) offers 從行事曆移除 instead."""

    if repeat:
        day_label = f"下次 · {day_label}"
    # 「…」: the period beside the clock, the clock large (r125).
    period, _, clock = time_label.rpartition(" ")
    clock_line: list[dict[str, Any]] = []
    if period:
        clock_line.append(_text(period, size="17px", weight="bold", color=THEME["text"],
                                flex=0, wrap=False))
    clock_line.append(_text(clock or time_label, size="56px", weight="bold",
                            color=THEME["text"], flex=0, wrap=False))
    when_parts: list[dict[str, Any]] = [
        _text(day_label, size="14px", color=THEME["muted"]),
        {"type": "box", "layout": "baseline", "spacing": "8px", "contents": clock_line},
    ]
    if countdown:
        chip = _chip(countdown)
        chip["margin"] = "12px"
        when_parts.append(chip)
    when = {
        "type": "box",
        "layout": "vertical",
        "spacing": "4px",
        "paddingTop": "16px",
        "paddingStart": "24px",
        "paddingEnd": "24px",
        "contents": when_parts,
    }
    rows = [("重複", repeat)] if repeat else []
    rows.append(("內容", what))
    if target:
        rows.append(("對象", target))
    sections = [_header(tile_icon(icon_base, "bell"), title, f"#{reminder_id}"), when, _rows(rows)]
    if links:
        sections.append(_section(*[_link_box(url, icon_base) for url in links[:3]], top="12px"))
    if habit:  # r144: the time came from the user's own habit
        sections.append(_section(_text(habit, size="12px", color=THEME["muted"],
                                       lineSpacing="4px"), top="12px"))
    return _bubble(
        sections,
        [
            pick_time(
                "改時間",
                reschedule_data(reminder_id),
                initial=picker_initial,
                minimum=picker_minimum,
            ),
            say("停止重複" if repeat else "取消提醒", f"取消提醒 #{reminder_id}", "danger"),
        ],
        more=[calendar_button(reminder_id, added=in_calendar)] if calendar else None,
        wrong=("reminder", reminder_id),
    )


@_themed("reminder")
def time_choice(*, what: str, choices: list[str], icon_base: str) -> dict[str, Any]:
    """r149: 「…」 -- the model and Nota's own reader took two
    different times from the same words. Each button sends its time as the
    user's answer to the question; one to a row, so a long day fits."""

    first, *rest = [say(choice, choice) for choice in choices]
    return _bubble(
        [
            _header(tile_icon(icon_base, "bell"), "要哪一個時間？", what),
            _section(
                _text("這句話的時間有兩種讀法，請選一個。", size="14px",
                      color=THEME["muted"], lineSpacing="4px"),
                top="12px",
            ),
        ],
        [first],
        more=rest,
    )


@_themed("reminder")
def in_calendar(*, when: str, what: str, reminder_id: int, icon_base: str) -> dict[str, Any]:
    """r139: 加入行事曆 done for someone already subscribed -- it shows up at
    the calendar's next refresh; 從行事曆移除 takes it out again."""

    note = "手機行事曆下次更新就會出現，大約 15 分鐘到 1 小時。Nota 在 LINE 的提醒照常準時。"
    return _bubble(
        [
            _header(tile_icon(icon_base, "bell"), "已加入行事曆", f"#{reminder_id}"),
            _rows([("時間", when), ("內容", what)]),
            _section(_text(note, size="12px", color=THEME["muted"], lineSpacing="4px"), top="12px"),
        ],
        [calendar_button(reminder_id, added=True)],
    )


@_themed("reminder")
def out_of_calendar(*, when: str, what: str, reminder_id: int, icon_base: str) -> dict[str, Any]:
    """r139: 從行事曆移除 -- the reminder itself stays; only the calendar
    loses it, at its next refresh."""

    note = "手機行事曆下次更新就會拿掉。提醒沒有取消，時間到 Nota 一樣會在 LINE 提醒你。"
    return _bubble(
        [
            _header(tile_icon(icon_base, "bell"), "已從行事曆移除", f"#{reminder_id}"),
            _rows([("時間", when), ("內容", what)]),
            _section(_text(note, size="12px", color=THEME["muted"], lineSpacing="4px"), top="12px"),
        ],
        [calendar_button(reminder_id, added=False)],
    )


@_themed("reminder")
def calendar_feed(
    *, feed_url: str, icon_base: str, subscribed: bool = False, waiting: str = ""
) -> dict[str, Any]:
    """「…」 (r128): the person's own calendar subscription. 訂閱 opens
    it on the phone -- an iPhone shows 「…」; 複製網址 is for
    other calendars. r129: once a calendar fetches it, the card says it is
    done, so it is not subscribed twice. r139: the calendar holds only the
    reminders added with 加入行事曆; `waiting` names one just added before
    subscribing, which appears once the subscription is in."""

    steps = (
        "1. 點下面的「訂閱」\n"
        "2. iPhone 會打開行事曆，按「尋找」\n"
        "3. 再按右上角的「加入」\n"
        "之後在提醒卡按「加入行事曆」，那則提醒就會出現在行事曆。"
    )
    if waiting:
        steps += f"\n「{waiting}」已經記下來了，訂閱好就會出現。"
    if subscribed:
        steps = (
            "你的行事曆已經訂閱好了，不用再按一次（再按會多出一份一樣的）。\n"
            "想放進行事曆的提醒，在提醒卡按「加入行事曆」就好。"
            "換手機或要加到別的行事曆時才需要再訂閱。"
        )
    note = (
        "行事曆大約 15 分鐘到 1 小時更新一次，Nota 在 LINE 的提醒照常準時。"
        "這個網址只屬於你，別人拿到就看得到你加入的提醒，請不要分享。"
    )
    return _bubble(
        [
            _header(
                tile_icon(icon_base, "bell"),
                "已訂閱行事曆" if subscribed else "訂閱行事曆",
                "只放你按「加入行事曆」的提醒",
            ),
            _section(_inset(_text(steps, size="14px", color=THEME["text"], lineSpacing="6px"))),
            _section(_text(note, size="12px", color=THEME["muted"], lineSpacing="4px"), top="12px"),
        ],
        [
            open_link(
                "再訂閱一次" if subscribed else "訂閱",
                f"{feed_url}?openExternalBrowser=1",
                "normal" if subscribed else "primary",
            ),
            copy("複製網址", feed_url),
        ],
    )


@_themed("found")
def found_answer(*, text: str, saved_on: str, note_id: int, icon_base: str) -> dict[str, Any]:
    """「…」: a stored value asked for by name. A single code in it is
    shown large and copied with one tap; otherwise the whole text is."""

    code = find_code(text)
    saved = f"{saved_on} 存的" if saved_on else ""
    meta = " · ".join(part for part in (saved, f"#{note_id}") if part)
    hint_icon = (
        [{"type": "image", "url": icon_url(icon_base, "copy-muted"), "size": "16px",
          "aspectRatio": "1:1", "flex": 0}]
        if icon_base
        else []
    )
    hint = {
        "type": "box",
        "layout": "horizontal",
        "spacing": "8px",
        "alignItems": "center",
        "contents": [
            *hint_icon,
            _text("點一下複製" if code else "點一下複製全文", size="12px",
                  color=THEME["muted"], flex=1),
        ],
    }
    shown = code or text.strip()
    # r125: what the code is (「…」) stands above it in the same panel;
    # a longer note is shown whole below instead.
    label = " ".join(text.replace(code, " ").split()).strip(" ：:，,") if code else ""
    inside: list[dict[str, Any]] = []
    if label and len(label) <= 30:
        inside.append(_text(label, size="14px", color=THEME["muted"], maxLines=2))
    inside += [
        _text(
            shown,
            size="28px" if code else "17px",
            weight="bold" if code else "regular",
            color=THEME["text"],
            lineSpacing="6px",
        ),
        hint,
    ]
    block = _inset(*inside)
    block["paddingAll"] = "16px"
    block["spacing"] = "8px"
    hint["margin"] = "8px"
    block["action"] = _action(copy("複製", shown))
    parts = [block]
    if label and len(label) > 30:
        parts.append(_paragraph(text.strip(), size="14px"))
    return _bubble(
        [_header(tile_icon(icon_base, "search"), "找到了", meta), _section(*parts)],
        [],
        wrong=("note", note_id),
    )


def aspect_ratio(width: int, height: int) -> str:
    """A photo's own proportions for LINE, which allows a height of at most
    three times the width."""

    if width <= 0 or height <= 0:
        return "4:3"
    return f"{width}:{min(height, width * 3)}"


def _image(url: str, *, ratio: str = "1:1", action: Action | None = None) -> dict[str, Any]:
    image: dict[str, Any] = {
        "type": "image", "url": url, "size": "full", "aspectMode": "cover", "aspectRatio": ratio
    }
    if action is not None:
        image["action"] = _action(action)
    return image


def _badge(label: str) -> dict[str, Any]:
    return {
        "type": "box",
        "layout": "vertical",
        "position": "absolute",
        "offsetTop": "8px",
        "offsetStart": "8px",
        "height": "24px",
        "cornerRadius": "12px",
        "paddingStart": "8px",
        "paddingEnd": "8px",
        "backgroundColor": THEME["text"],
        "justifyContent": "center",
        "contents": [
            _text(
                label, size="12px", weight="bold", color=THEME["card"], align="center",
                wrap=False,
            )
        ],
    }


@_themed("photo")
def photo_saved(
    *, thumb_url: str, ratio: str, description: str, saved_at: str, note_id: int,
    icon_base: str,
) -> dict[str, Any]:
    """「…」: the photo large on top in its own proportions; a tap,
    like 傳原檔, sends the original into the chat."""

    meta = " · ".join(part for part in (saved_at, f"#{note_id}") if part)
    hero = None
    if thumb_url:
        hero = {
            "type": "box",
            "layout": "vertical",
            "paddingAll": "0px",
            "contents": [
                _image(thumb_url, ratio=ratio, action=say("看大圖", f"傳原檔 #{note_id}")),
                {
                    "type": "box",
                    "layout": "vertical",
                    "position": "absolute",
                    "offsetBottom": "12px",
                    "offsetEnd": "12px",
                    "backgroundColor": "#00000099",
                    "cornerRadius": "14px",
                    "paddingTop": "4px",
                    "paddingBottom": "4px",
                    "paddingStart": "12px",
                    "paddingEnd": "12px",
                    "contents": [
                        _text("點一下看大圖", size="12px", color=THEME["on_action"], wrap=False)
                    ],
                },
            ],
        }
    sections = [_header(tile_icon(icon_base, "photo"), "照片已保存", meta)]
    if description.strip():
        sections.append(_section(_paragraph(description.strip(), size="14px"), top="12px"))
    return _bubble(
        sections,
        [
            say("傳原檔", f"傳原檔 #{note_id}", "primary"),
            say("刪除", f"刪除這筆 #{note_id}", "danger"),
        ],
        hero=hero,
        wrong=("note", note_id),
    )


@_themed("file")
def file_saved(
    *, file_name: str, extension: str, size_label: str, summary: str, saved_at: str,
    note_id: int, icon_base: str,
) -> dict[str, Any]:
    """「…」: the file as a document with its type, name and size."""

    meta = " · ".join(part for part in (saved_at, f"#{note_id}") if part)
    parts = [_file_block(file_name, extension, size_label)]
    if summary.strip():
        parts.append(_paragraph(summary.strip(), size="14px"))
    return _bubble(
        [_header(tile_icon(icon_base, "file"), "檔案已保存", meta), _section(*parts)],
        [
            say("傳原檔", f"傳原檔 #{note_id}", "primary"),
            say("刪除", f"刪除這筆 #{note_id}", "danger"),
        ],
        wrong=("note", note_id),
    )


def _file_block(file_name: str, extension: str, size_label: str) -> dict[str, Any]:
    """A file as a document: its type on a page, then its name and size."""

    badge = {
        "type": "box",
        "layout": "vertical",
        "flex": 0,
        "width": "40px",
        "height": "48px",
        "cornerRadius": "8px",
        "borderWidth": "1px",
        "borderColor": THEME["muted"],
        "backgroundColor": THEME["card"],
        "justifyContent": "flex-end",
        "paddingBottom": "8px",
        "contents": [
            _text(extension[:4] or "檔案", size="12px", weight="bold", color=THEME["text"],
                  align="center", wrap=False)
        ],
    }
    info = [_text(file_name or "檔案", size="14px", weight="bold", color=THEME["text"], maxLines=2)]
    if size_label:
        info.append(_text(size_label, size="12px", color=THEME["muted"]))
    return {
        "type": "box",
        "layout": "horizontal",
        "spacing": "12px",
        "alignItems": "center",
        "backgroundColor": THEME["inset"],
        "cornerRadius": "8px",
        "paddingAll": "12px",
        "contents": [
            badge,
            {"type": "box", "layout": "vertical", "flex": 1, "spacing": "4px", "contents": info},
        ],
    }


def _ratio_of(photo: dict[str, Any]) -> float:
    """A photo's width / height from its "ratio" ("800:1000"); 1 when unknown."""

    try:
        width, height = (float(part) for part in str(photo.get("ratio") or "").split(":"))
    except ValueError:
        return 1.0
    return width / height if width > 0 and height > 0 else 1.0


def _ratio_text(value: float) -> str:
    return "1:1" if abs(value - 1) < 0.005 else f"{round(value * 100)}:100"


def _photo_row(numbered: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    """r112: photos side by side at one height, each in its own proportions:
    a tile's share of the width follows its width / height, so a portrait
    photo is narrow and a landscape one wide. Beyond 1:2 or 2:1 a photo is
    cropped, so no tile becomes a sliver."""

    tiles = []
    for index, photo in numbered:
        ratio = min(max(_ratio_of(photo), 0.5), 2.0)
        tiles.append(_photo_tile(index, photo, _ratio_text(ratio), flex=round(ratio * 100)))
    return {"type": "box", "layout": "horizontal", "spacing": "12px", "contents": tiles}


def _shared_ratio(photos: list[dict[str, Any]]) -> str:
    """r112: one shape for a carousel -- LINE gives its bubbles one height --
    following what most of the photos are: portrait, landscape or neither."""

    portrait = sum(1 for photo in photos if _ratio_of(photo) < 0.9)
    landscape = sum(1 for photo in photos if _ratio_of(photo) > 1.1)
    if portrait * 2 > len(photos):
        return "3:4"
    if landscape * 2 > len(photos):
        return "4:3"
    return "1:1"


def _photo_tile(
    index: int, photo: dict[str, Any], ratio: str, *, flex: int = 1
) -> dict[str, Any]:
    return {
        "type": "box",
        "layout": "vertical",
        "flex": flex,
        "spacing": "8px",
        "action": _action(say("傳原圖", f"傳原檔 #{photo['note_id']}")),
        "contents": [
            {
                "type": "box",
                "layout": "vertical",
                "cornerRadius": "8px",
                "contents": [_image(photo["url"], ratio=ratio), _badge(str(index))],
            },
            _text(photo["caption"], size="14px", color=THEME["text"], maxLines=1),
            _text(photo["date"] or " ", size="12px", color=THEME["muted"]),
        ],
    }


@_themed("photo")
def photo_choices(
    *, photos: list[dict[str, Any]], icon_base: str, title: str = ""
) -> dict[str, Any]:
    """Several photos matched: 2 side by side, 3 as one large and two small,
    4 as two rows of two, 5 or more as a row of cards to swipe. r112: each
    photo keeps its own proportions (a photo's "ratio", when known). Tapping
    a photo sends 「…」, which sends that original."""

    count = len(photos)
    if count >= 5:
        return _photo_carousel(photos, icon_base, title)
    rows: list[dict[str, Any]] = []
    numbered = list(enumerate(photos, start=1))
    if count == 3:
        # The large one in its own shape, between 4:5 and 2:1.
        lead = min(max(_ratio_of(photos[0]), 0.8), 2.0)
        rows.append(_photo_tile(1, photos[0], _ratio_text(lead)))
        numbered = numbered[1:]
    for start in range(0, len(numbered), 2):
        rows.append(_photo_row(numbered[start : start + 2]))
    return _bubble(
        [
            _header(
                tile_icon(icon_base, "photos"), title or f"找到 {count} 張照片",
                "點照片就傳原圖給你",
            ),
            _section(*rows),
            {
                "type": "box",
                "layout": "vertical",
                "paddingTop": "16px",
                "paddingStart": "24px",
                "paddingEnd": "24px",
                "contents": [
                    _text("都不是？直接換個說法描述", size="12px", color=THEME["muted"])
                ],
            },
        ],
        [],
    )


def _photo_carousel(
    photos: list[dict[str, Any]], icon_base: str, title: str = ""
) -> dict[str, Any]:
    count = len(photos)
    shown = photos[:MAX_CAROUSEL_PHOTOS]
    shape = _shared_ratio(shown)
    lead_parts: list[dict[str, Any]] = []
    if icon_base:
        lead_parts.append(_tile(tile_icon(icon_base, "photos"), THEME["tile"]))
    lead_parts += [
        _text(title or f"找到 {count} 張照片", size="21px", weight="bold", color=THEME["text"]),
        _text("往左滑看全部，點照片就傳原圖給你", size="14px", color=THEME["muted"],
              lineSpacing="4px"),
        _text("往左滑 →", size="14px", weight="bold", color=THEME["text"]),
    ]
    lead = {
        "type": "bubble",
        "size": "kilo",
        "body": {
            "type": "box",
            "layout": "vertical",
            "spacing": "16px",
            "paddingAll": "24px",
            "justifyContent": "center",
            "backgroundColor": THEME["card"],
            "contents": lead_parts,
        },
        "styles": {"body": {"backgroundColor": THEME["card"]}},
    }
    bubbles = [lead]
    for index, photo in enumerate(shown, start=1):
        tap = say("傳原圖", f"傳原檔 #{photo['note_id']}")
        hero = {
            "type": "box",
            "layout": "vertical",
            "paddingAll": "0px",
            "contents": [
                _image(photo["url"], ratio=shape, action=tap),
                _badge(f"{index} / {count}"),
            ],
        }
        caption = {
            "type": "box",
            "layout": "vertical",
            "spacing": "4px",
            "paddingTop": "16px",
            "paddingStart": "24px",
            "paddingEnd": "24px",
            "contents": [
                _text(
                    photo["caption"], size="14px", weight="bold", color=THEME["text"],
                    maxLines=2,
                ),
                _text(photo["date"] or " ", size="12px", color=THEME["muted"]),
            ],
        }
        bubbles.append(
            _bubble([caption], [say("傳原圖", tap.value, "primary")], hero=hero, size="kilo")
        )
    if count > len(shown):
        more = {
            "type": "bubble",
            "size": "kilo",
            "body": {
                "type": "box",
                "layout": "vertical",
                "paddingAll": "24px",
                "justifyContent": "center",
                "backgroundColor": THEME["card"],
                "contents": [
                    _text(f"還有 {count - len(shown)} 張", size="17px", weight="bold",
                          color=THEME["text"]),
                    _text("換個說法可以縮小範圍", size="14px", color=THEME["muted"]),
                ],
            },
            "styles": {"body": {"backgroundColor": THEME["card"]}},
        }
        bubbles.append(more)
    return {"type": "carousel", "contents": bubbles}


@_themed("reminder")
def reminder_due(
    *,
    text: str,
    time_label: str,
    snooze: str,
    icon_base: str,
    repeat: str = "",
    reminder_id: int | None = None,
    late: str = "",
) -> dict[str, Any]:
    """「…」: centred, the reminder in large type, any link in its own
    box; 10 分鐘後 / 1 小時後 make a new reminder with the same words,
    知道了 only acknowledges. r115: a repeating one says when it comes again
    and offers 停止重複 (「…」). r162: one sent late says when it
    was due (`late`, 「…」)."""

    links = _URL_RE.findall(text)
    wording = _URL_RE.sub(" ", text)
    wording = " ".join(wording.split()).strip(" 。：:")
    top: list[dict[str, Any]] = []
    if icon_base:
        top.append(_tile(tile_icon(icon_base, "alarm"), THEME["tile"], size=56))
    top += [
        _text(f"時間到了 · {time_label}" if time_label else "時間到了", size="14px",
              color=THEME["muted"]),
        _text(wording or "時間到了", size="28px" if len(wording) <= 24 else "21px",
              weight="bold", color=THEME["text"], lineSpacing="8px"),
    ]
    if late:
        top.append(_text(late, size="12px", color=THEME["muted"]))
    if repeat:
        top.append(_text(f"{repeat}會再提醒", size="12px", color=THEME["muted"]))
    sections: list[dict[str, Any]] = [
        {
            "type": "box",
            "layout": "vertical",
            "spacing": "12px",
            "paddingTop": "24px",
            "paddingStart": "24px",
            "paddingEnd": "24px",
            "contents": top,
        }
    ]
    if links:
        sections.append(_section(*[_link_box(url, icon_base) for url in links[:3]], top="16px"))
    actions: list[Action] = [send_back("知道了", ACK_DATA, "知道了", "primary")]
    if snooze and len(snooze_data(60, snooze)) <= MAX_POSTBACK_DATA:
        actions += [
            send_back("10 分鐘後", snooze_data(10, snooze), "10 分鐘後再提醒我"),
            send_back("1 小時後", snooze_data(60, snooze), "1 小時後再提醒我"),
        ]
    if repeat and reminder_id is not None:
        actions.append(say("停止重複", f"取消提醒 #{reminder_id}"))
    return _bubble(sections, actions)


@_themed("not_found")
def not_found(*, title: str, tips: list[str], icon_base: str) -> dict[str, Any]:
    """「…」: an outlined, empty tile; how to ask again; and a row that
    shows what was saved lately."""

    advice = "可以換個說法再找，例如：" + "".join(f"\n・{tip}" for tip in tips)
    return _bubble(
        [
            _header(tile_icon(icon_base, "searchx-light"), title, "換個說法可能就找得到",
                    outline=True),
            _section(_inset(_text(advice, size="14px", color=THEME["text"],
                                  lineSpacing="6px"))),
        ],
        [say("看最近存了什麼", "最近存了什麼")],
        wrong=("search", 0),
    )


# r121: every reply that hands something back is a card too -- the user
# asked (2026-10-04) that every function use its card, not only saving.


def _found_meta(saved_on: str, note_id: int | None) -> str:
    saved = f"{saved_on} 存的" if saved_on else ""
    number = f"#{note_id}" if note_id is not None else ""
    return " · ".join(part for part in (saved, number) if part)


@_themed("link")
def link_found(
    *, url: str, subject: str, source: str, saved_on: str, note_id: int | None, icon_base: str,
    title: str = "找到的連結", more_urls: list[str] | None = None,
) -> dict[str, Any]:
    """A link found or asked for: its box (named by its subject, r110) opens
    it, so the button copies it (r180, the user: 「…」);
    看摘要 brings the page summary. r123: a link from past conversation has no
    note (no 看摘要) and may come with two more."""

    actions = [say("看摘要", f"看摘要 #{note_id}")] if note_id is not None else []
    if _openable(url):
        actions.insert(0, copy("複製連結", url, "primary"))
    boxes = [_link_box(url, icon_base, subject, source)]
    boxes += [_link_box(other, icon_base) for other in (more_urls or [])[:2]]
    return _bubble(
        [
            _header(tile_icon(icon_base, "link"), title, _found_meta(saved_on, note_id)),
            _section(*boxes),
        ],
        actions,
        wrong=("note", note_id) if note_id is not None else ("search", 0),
    )


@_themed("file")
def file_found(
    *, file_name: str, extension: str, size_label: str, saved_on: str, note_id: int,
    download_url: str, valid_minutes: int, icon_base: str, title: str = "找到的檔案",
) -> dict[str, Any]:
    """A file found or asked for, downloaded with one tap."""

    parts = [_file_block(file_name, extension, size_label)]
    if valid_minutes > 0:
        parts.append(_text(f"下載連結 {valid_minutes} 分鐘內有效", size="12px",
                           color=THEME["muted"]))
    actions = [open_link("下載檔案", download_url, "primary")] if _openable(download_url) else []
    return _bubble(
        [
            _header(tile_icon(icon_base, "file"), title, _found_meta(saved_on, note_id)),
            _section(*parts),
        ],
        actions,
        wrong=("note", note_id),
    )


@_themed("note")
def note_found(
    *, text: str, saved_on: str, note_id: int | None, icon_base: str, title: str = "記事原文"
) -> dict[str, Any]:
    """A note's own words, copied whole with one tap."""

    body = text.strip() or "沒有文字內容"
    return _bubble(
        [
            _header(tile_icon(icon_base, "note"), title, _found_meta(saved_on, note_id)),
            _section(_paragraph(body)),
        ],
        [copy("複製全文", body)],
        wrong=("note", note_id) if note_id is not None else ("search", 0),
    )


_CHOICE_ICONS = {"link": "link", "file": "file", "note": "note", "image": "photo"}
_CHOICE_HINTS = {
    "link": "點一筆就傳連結給你",
    "file": "點一筆就傳檔案給你",
    "note": "點一筆看全文",
}
MAX_CHOICES = 10


def _choice_row(index: int, item: dict[str, Any], icon_base: str) -> dict[str, Any]:
    number = {
        "type": "box",
        "layout": "vertical",
        "flex": 0,
        "width": "26px",
        "height": "26px",
        "cornerRadius": "13px",
        "backgroundColor": THEME["inset"],
        "justifyContent": "center",
        "contents": [_text(str(index), size="12px", weight="bold", color=THEME["text"],
                           align="center", wrap=False)],
    }
    lines = [_text(str(item.get("label") or "這一筆"), size="14px", weight="bold",
                   color=THEME["text"], maxLines=2)]
    if item.get("meta"):
        lines.append(_text(str(item["meta"]), size="12px", color=THEME["muted"], maxLines=1))
    contents: list[dict[str, Any]] = [
        number,
        {"type": "box", "layout": "vertical", "flex": 1, "spacing": "4px", "contents": lines},
    ]
    if icon_base:
        contents.append({"type": "image", "url": icon_url(icon_base, "chevron-muted"),
                         "size": "16px", "aspectRatio": "1:1", "flex": 0})
    return {
        "type": "box",
        "layout": "horizontal",
        "spacing": "12px",
        "alignItems": "center",
        "paddingTop": "12px",
        "paddingBottom": "12px",
        "action": _action(say(f"第 {index} 筆", f"傳原檔 #{int(item['note_id'])}")),
        "contents": contents,
    }


def _result_choices(
    items: list[dict[str, Any]], kind: str, title: str, hint: str, icon_base: str
) -> dict[str, Any]:
    shown = items[:MAX_CHOICES]
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(shown, start=1):
        if index > 1:
            rows.append({"type": "separator", "color": THEME["line"]})
        rows.append(_choice_row(index, item, icon_base))
    return _bubble(
        [
            _header(tile_icon(icon_base, _CHOICE_ICONS.get(kind, "search")),
                    title or f"找到 {len(items)} 筆可能符合", hint),
            {"type": "box", "layout": "vertical", "paddingTop": "8px", "paddingStart": "24px",
             "paddingEnd": "24px", "contents": rows},
            {
                "type": "box",
                "layout": "vertical",
                "paddingTop": "12px",
                "paddingStart": "24px",
                "paddingEnd": "24px",
                "contents": [_text("都不是？直接換個說法描述", size="12px",
                                   color=THEME["muted"])],
            },
        ],
        [],
        wrong=("search", 0),
    )


def result_choices(
    *, items: list[dict[str, Any]], icon_base: str, title: str = ""
) -> dict[str, Any]:
    """Several links, files or notes matched: one row each -- its number,
    what it is and when it was saved; tapping it sends 「…」. In the
    colour of their kind when they are all one kind, else 找到了's."""

    kinds = {str(item.get("kind") or "note") for item in items}
    kind = kinds.pop() if len(kinds) == 1 else "found"
    theme = {"link": "link", "file": "file", "note": "note", "image": "photo"}.get(kind, "found")
    hint = _CHOICE_HINTS.get(kind, "點一筆就傳給你")
    return _themed(theme)(_result_choices)(items, kind, title, hint, icon_base)


@_themed("reminder")
def reminder_list(
    *, items: list[dict[str, Any]], icon_base: str, title: str = "目前的提醒",
    empty: str = "目前沒有尚未發送的提醒", tap_to_cancel: bool = False,
) -> dict[str, Any]:
    """「…」: one row each -- when, what, and how it repeats (r115).
    r122: also 「…」, and a card when there is nothing."""

    rows: list[dict[str, Any]] = []
    for index, item in enumerate(items[:MAX_CHOICES]):
        if index:
            rows.append({"type": "separator", "color": THEME["line"]})
        lines = [
            _text(str(item.get("when") or ""), size="12px", color=THEME["muted"]),
            _text(str(item.get("content") or "這件事"), size="14px", weight="bold",
                  color=THEME["text"], maxLines=2),
        ]
        detail = " · ".join(
            part for part in (str(item.get("repeat") or ""), f"#{item['id']}") if part
        )
        lines.append(_text(detail, size="12px", color=THEME["muted"], maxLines=1))
        row: dict[str, Any] = {
            "type": "box",
            "layout": "vertical",
            "spacing": "4px",
            "paddingTop": "12px",
            "paddingBottom": "12px",
            "contents": lines,
        }
        if tap_to_cancel and item.get("id") not in (None, ""):
            # r123: 「…」 -- tapping a row cancels that one.
            row["action"] = _action(say("取消這個", f"取消提醒 #{item['id']}"))
        rows.append(row)
    if not items:
        rows.append(_section(_text(empty, size="14px", color=THEME["muted"]), top="8px"))
    more = len(items) - len(items[:MAX_CHOICES])
    meta = "點一個就取消它" if tap_to_cancel else f"共 {len(items)} 個"
    sections = [
        _header(tile_icon(icon_base, "bell"), title, meta),
        {"type": "box", "layout": "vertical", "paddingTop": "8px", "paddingStart": "24px",
         "paddingEnd": "24px", "contents": rows},
    ]
    if more > 0:
        sections.append(_section(_text(f"還有 {more} 個沒列出", size="12px",
                                       color=THEME["muted"]), top="4px"))
    return _bubble(sections, [], wrong=("list", 0))


# r122: what an action did, as a card too.


@_themed("delete")
def deleted(
    *, label: str, kind: str, saved_on: str, note_id: int, icon_base: str
) -> dict[str, Any]:
    """…"""

    meta = " · ".join(part for part in (kind, saved_on, f"#{note_id}") if part)
    return _bubble(
        [
            _header(tile_icon(icon_base, "trash-alert"), "已刪除", "之後搜尋不會再找到",
                    tile=THEME["alert_tile"]),
            _section(_inset(
                _text(label, size="14px", weight="bold", color=THEME["text"], maxLines=3),
                _text(meta, size="12px", color=THEME["muted"]),
            )),
        ],
        [],
    )


@_themed("note")
def kept(*, label: str, note_id: int, icon_base: str) -> dict[str, Any]:
    """…"""

    return _bubble(
        [
            _header(tile_icon(icon_base, "note"), "已保留", f"#{note_id} 不會刪除"),
            _section(_paragraph(label, size="14px")),
        ],
        [],
    )


@_themed("reminder")
def reminder_cancelled(
    *, content: str, repeat: str, reminder_id: int, icon_base: str, due: str = ""
) -> dict[str, Any]:
    """「…」 / 「…」. r135: with the time it was for."""

    title = "已停止重複提醒" if repeat else "提醒已取消"
    rows = [("重複", repeat)] if repeat else []
    if due:
        rows.append(("時間", due))
    rows.append(("內容", content or "這件事"))
    return _bubble(
        [_header(tile_icon(icon_base, "bell"), title, f"#{reminder_id}"), _rows(rows)],
        [],
        wrong=("reminder", reminder_id),
    )


@_themed("note")
def habits_list(
    *, times: list[tuple[str, str]], words: list[tuple[str, str]], icon_base: str,
    facts: list[str] | None = None,
) -> dict[str, Any]:
    """r144: 「…」 -- what each part of day means to them, and their own
    words; how to forget one. r159: and what they said that stays true."""

    facts = list(facts or [])[:12]
    count = len(times) + len(words) + len(facts)
    sections: list[dict[str, Any]] = [
        _header(tile_icon(icon_base, "note"), "記得你的事" if facts else "你的習慣",
                f"{count} 項" if count else "還沒有"),
    ]
    if times:
        sections.append(_rows([(f"{period}提醒", value) for period, value in times]))
    if words:
        sections.append(_rows([(f"「{word}」", meaning) for word, meaning in words]))
    if facts:
        sections.append(_section(
            _text("你說過的事", size="12px", color=THEME["muted"]),
            *[_text(f"・{fact}", size="14px", color=THEME["text"]) for fact in facts],
            top="12px",
        ))
    if facts:
        hint = "說「忘記我對花生過敏」這樣，就會刪掉那一項。"
    elif times or words:
        hint = "說「忘記早上的習慣」或「忘記某個用語」就會刪掉。"
    else:
        hint = "說「我說早上就是7點」或「我說老地方就是公司樓下的星巴克」，我就會記住。"
    sections.append(_section(_text(hint, size="12px", color=THEME["muted"], lineSpacing="4px"),
                             top="12px"))
    return _bubble(sections, [])


@_themed("delete")
def delete_all_confirm(*, days: int, confirm: str, cancel: str, icon_base: str) -> dict[str, Any]:
    """r167: 「…」 -- what goes, the wait, one button."""

    return _bubble(
        [
            _header(tile_icon(icon_base, "trash-alert"), "要刪除所有資料嗎？",
                    f"確定後等 {days} 天才刪，這段時間可以取消", tile=THEME["alert_tile"]),
            _rows([
                ("會刪掉", "記事與照片、檔案原檔、提醒、帳、記得的事、對話紀錄"),
                ("找不回來", "刪除後無法復原"),
            ]),
            _section(_text("想先留一份，可以說「匯出我的資料」。", size="12px",
                           color=THEME["muted"]), top="12px"),
        ],
        [say("確定刪除", confirm, "danger_primary"), say("不要刪", cancel)],
    )


@_themed("delete")
def delete_all_scheduled(
    *, when: str, cancel: str, backup_days: int, icon_base: str
) -> dict[str, Any]:
    """r167: 「…」 -- the day, and how to stop it."""

    return _bubble(
        [
            _header(tile_icon(icon_base, "trash-alert"), "已排定刪除所有資料", when,
                    tile=THEME["alert_tile"]),
            _section(_text(f"在那之前說「{cancel}」就不會刪。刪除後，每天的資料庫備份會在 "
                           f"{backup_days} 天內輪替掉。", size="14px", color=THEME["text"],
                           lineSpacing="4px"), top="12px"),
        ],
        [say("取消刪除", cancel, "primary")],
    )


@_themed("note")
def data_export(*, counts: dict[str, Any], url: str, hours: int, icon_base: str) -> dict[str, Any]:
    """r166: 「…」 -- what is in the ZIP, and the link."""

    rows = [
        ("記事", f"{counts.get('notes', 0)} 筆"),
        ("提醒", f"{counts.get('reminders', 0)} 筆"),
        ("帳", f"{counts.get('ledger', 0)} 筆"),
        ("記得的事", f"{counts.get('memories', 0)} 項"),
        ("照片與檔案原檔", f"{counts.get('files', 0)} 個（約 {counts.get('files_mb', 0)} MB）"),
    ]
    sections: list[dict[str, Any]] = [
        _header(tile_icon(icon_base, "file"), "你的資料", f"ZIP · 連結 {hours} 小時內有效"),
        _rows(rows),
    ]
    if counts.get("left_out"):
        sections.append(_section(_text(
            f"有 {counts['left_out']} 個原檔太大或讀不到，沒有放進來（清單在 README.txt）。",
            size="12px", color=THEME["muted"]), top="12px"))
    sections.append(_section(_text("裡面是 CSV（Excel 可以直接開）與原檔；只有你拿得到這個連結。",
                                   size="12px", color=THEME["muted"]), top="12px"))
    return _bubble(sections, [open_link("下載", url, "primary")])


@_themed("note")
def fresh_start(*, icon_base: str) -> dict[str, Any]:
    """r164: 「…」 -- what stops being used, and what is kept."""

    return _bubble(
        [
            _header(tile_icon(icon_base, "note"), "重新開始", "前面的對話不再參考"),
            _rows([
                ("不再參考", "前面聊的內容、較早對話的摘要、問到一半的事"),
                ("都還在", "記事、提醒、帳、記得你的事"),
            ]),
            _section(_text("要刪掉記得的事，請說「忘記…」。", size="12px",
                           color=THEME["muted"]), top="12px"),
        ],
        [],
    )


@_themed("note")
def usage_card(*, who: str, usage: dict[str, Any], amount: str, icon_base: str) -> dict[str, Any]:
    """r161: 「…」 -- the model's readings for this chat and for everyone."""

    month = usage.get("month")
    rows = [
        (f"{who}今天", f"{usage['chat_today']} 次"),
        (f"{who}{month} 月", f"{usage['chat_month']} 次 · {amount}"),
        ("Nota 全部今天", f"{usage['all_today']} / {usage['daily_cap']} 次"),
        (f"Nota 全部{month} 月", f"{usage['all_month']} 次"),
    ]
    if usage.get("paid"):
        spent, cap_cents = round(usage["spent_usd"] * 100), round(usage["monthly_usd"] * 100)
        rows.append((f"{month} 月估計花費", f"{spent} / {cap_cents} 美分"))
    cap = max(int(usage.get("daily_cap") or 0), 1)
    share = min(int(usage.get("all_today") or 0) / cap, 1.0)
    note = ("Groq 免費額度，不會產生費用。" if not usage.get("paid") else "依預估價格計算。")
    sections: list[dict[str, Any]] = [
        _header(tile_icon(icon_base, "summary"), "用量", "模型讀訊息的次數"),
        _rows(rows),
        _section(
            _text(f"今天已用每日上限的 {round(share * 100)}%", size="12px",
                  color=THEME["muted"]),
            {
                "type": "box",
                "layout": "vertical",
                "height": "6px",
                "cornerRadius": "3px",
                "backgroundColor": THEME["track"],
                "contents": [{
                    "type": "box",
                    "layout": "vertical",
                    "height": "6px",
                    "width": f"{max(round(share * 100), 1)}%",
                    "cornerRadius": "3px",
                    "backgroundColor": THEME["text"],
                    "contents": [],
                }],
            },
            top="12px",
        ),
        _section(_text(f"{note}整理摘要、照片與檔案的分析另外計算。", size="12px",
                       color=THEME["muted"], lineSpacing="4px"), top="12px"),
    ]
    return _bubble(sections, [])


def card_fits(bubble: dict[str, Any]) -> bool:
    limit = MAX_CAROUSEL_BYTES if bubble.get("type") == "carousel" else MAX_CARD_BYTES
    return len(json.dumps(bubble, ensure_ascii=False).encode("utf-8")) <= limit


def alt_text(text: str) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= MAX_ALT_TEXT else compact[: MAX_ALT_TEXT - 1] + "…"


def flex_message(text: str, bubble: dict[str, Any]) -> dict[str, Any]:
    return {"type": "flex", "altText": alt_text(text) or "Nota", "contents": bubble}

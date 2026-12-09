"""記帳's cards (r136): the amount the largest thing on the card, and an
animated icon that moves once when the card first appears (like the
reminder's bell). r174: the same white card as every other; 記帳's own colour
is the gold circle behind its icon.

Buttons send what a user could type: 「…」「…」
「…」. Income is told by 「…」 and the word 收入, not by red and
green (in Taiwan red means up on the stock market).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from typing import Any

from app.cards import (
    THEME,
    Action,
    _bubble,
    _chip,
    _header,
    _inset,
    _pill,
    _rows,
    _ruled,
    _section,
    _text,
    _themed,
    say,
    tile_icon,
)
from app.ledger import (
    EXPENSE_CATEGORIES,
    INCOME_CATEGORIES,
    WEEKDAYS,
    entry_label,
    from_minor,
    money,
)

MAX_LIST_ROWS = 12
# LINE moves at most ten images in one message (it refuses more).
MAX_ANIMATED = 10
# The card's width inside its padding.
CONTENT_WIDTH = 252

# How a card names a moving image (app.ledger_art.ArtLinks): spec -> (url,
# width, height). Without one -- no public address -- the amounts and bars
# are plain card text and boxes, still.
Art = Callable[[Sequence[Any]], tuple[str, int, int]]
_ART: ContextVar[Art | None] = ContextVar("ledger_card_art", default=None)


@contextmanager
def drawn_with(art: Art | None) -> Iterator[None]:
    """Build the cards inside with moving amounts and bars."""

    token = _ART.set(art)
    try:
        yield
    finally:
        _ART.reset(token)


def _hex(colour: str) -> str:
    return colour.lstrip("#")[:6]


def _moving(spec: Sequence[Any], *, full: bool) -> dict[str, Any] | None:
    art = _ART.get()
    if art is None:
        return None
    url, width, height = art(spec)
    image: dict[str, Any] = {
        "type": "image",
        "url": url,
        "aspectRatio": f"{width}:{height}",
        "aspectMode": "fit",
        "animated": True,
    }
    if full:
        image["size"] = "full"
    else:
        image.update(size=f"{width}px", align="start", flex=0)
    return image


def _over(image: dict[str, Any], label: str, *, size: str, colour: str) -> dict[str, Any]:
    """The image with words over its top left (the image draws only digits)."""

    return {
        "type": "box",
        "layout": "vertical",
        "contents": [
            image,
            {
                "type": "box",
                "layout": "vertical",
                "position": "absolute",
                "offsetTop": "0px",
                "offsetStart": "0px",
                "contents": [_text(label, size=size, color=colour, wrap=False)],
            },
        ],
    }
TOP_CATEGORIES = 5
# The quick picks when an entry's category was not known.
QUICK_CATEGORIES = ("餐飲", "交通", "購物", "娛樂", "居住")
QUICK_INCOME_CATEGORIES = ("薪資", "獎金", "兼職接案", "投資", "退款")


def _icon(base: str, name: str) -> str:
    return tile_icon(base, f"{name}-ink")


def _amount(minor: int, *, income: bool = False, size: str = "40px") -> dict[str, Any]:
    """「…」: the currency a size smaller, the digits the largest text.
    The digits roll and stop on the amount when the card first appears."""

    moving = _moving(
        ["a", "+NT$ " if income else "NT$ ", money(from_minor(minor)), _hex(THEME["card"]),
         _hex(THEME["text"]), int(size.removesuffix("px"))],
        full=False,
    )
    if moving is not None:
        return moving
    return {
        "type": "text",
        "text": f"NT$ {money(from_minor(minor))}",
        "wrap": False,
        "color": THEME["text"],
        "contents": [
            {"type": "span", "text": "+NT$ " if income else "NT$ ", "size": "17px",
             "weight": "bold", "color": THEME["text"]},
            {"type": "span", "text": money(from_minor(minor)), "size": size, "weight": "bold",
             "color": THEME["text"]},
        ],
    }


def _bar(share: float, *, height: str = "6px") -> dict[str, Any]:
    """A progress bar: the ink fill over a light track."""

    share = max(0.0, min(1.0, share))
    fill: list[dict[str, Any]] = []
    if share > 0:
        fill.append(
            {
                "type": "box",
                "layout": "vertical",
                "flex": 0,
                "width": f"{max(2, round(share * 100))}%",
                "height": height,
                "cornerRadius": height,
                "backgroundColor": THEME["text"],
                "contents": [],
            }
        )
    return {
        "type": "box",
        "layout": "horizontal",
        "height": height,
        "cornerRadius": height,
        "backgroundColor": THEME["track"],
        "contents": fill or [{"type": "filler"}],
    }


def _split_line(left: str, right: str, *, size: str = "12px", muted: bool = True) -> dict[str, Any]:
    colour = THEME["muted"] if muted else THEME["text"]
    return {
        "type": "box",
        "layout": "horizontal",
        "contents": [
            _text(left, size=size, color=colour, flex=1, wrap=False),
            _text(right, size=size, color=colour, flex=0, align="end", wrap=False),
        ],
    }


def day_text(day: date) -> str:
    return f"{day.month}/{day.day}（{WEEKDAYS[day.weekday()]}）"


def category_text(entry: dict[str, Any]) -> str:
    return " · ".join(part for part in (entry["category"], entry.get("subcategory")) if part)


def entry_text(entry: dict[str, Any]) -> str:
    """「…」 -- for altTexts and replies."""

    what = entry.get("item") or entry["category"]
    sign = "+" if entry["kind"] == "income" else ""
    return f"{what} {sign}NT${money(from_minor(entry['amount_minor']))}（{category_text(entry)}）"


def _month_line(label: str, spent_minor: int, budget_minor: int | None) -> list[dict[str, Any]]:
    """「…」 and its bar, growing; without a budget the
    figure alone."""

    tail = f" / {money(from_minor(budget_minor))}" if budget_minor else ""
    moving = _moving(
        ["r", money(from_minor(spent_minor)), tail,
         spent_minor / budget_minor if budget_minor else 0, _hex(THEME["card"]),
         _hex(THEME["muted"]), _hex(THEME["muted"]), _hex(THEME["text"]), _hex(THEME["track"]),
         CONTENT_WIDTH, 12, 6 if budget_minor else 0, 0, False],
        full=True,
    )
    if moving is not None:
        return [_over(moving, label, size="12px", colour=THEME["muted"])]
    if budget_minor:
        return [
            _split_line(label, f"{money(from_minor(spent_minor))} / "
                               f"{money(from_minor(budget_minor))}"),
            _bar(spent_minor / budget_minor),
        ]
    return [_split_line(label, money(from_minor(spent_minor)))]


@_themed("ledger")
def recorded(
    *,
    entry: dict[str, Any],
    icon_base: str,
    title: str = "",
    month_label: str = "",
    category_spent_minor: int = 0,
    budget_minor: int | None = None,
    month_income_minor: int = 0,
    month_expense_minor: int = 0,
    ask_category: bool = False,
) -> dict[str, Any]:
    """「…」 / 「…」: the amount, its category, the day, the item
    and how it was paid, then the month so far. When the category was not
    known it asks 「…」 with the common ones as buttons."""

    income = entry["kind"] == "income"
    label = entry_label(int(entry["id"]))
    heading = title or ("已記收入" if income else "已記帳")
    sections: list[dict[str, Any]] = [
        _header(_icon(icon_base, "wallet" if income else "receipt"), heading,
                f"{'收入' if income else '支出'} · {label}"),
        _section(_amount(entry["amount_minor"], income=income), _chip(category_text(entry)),
                 top="16px"),
    ]
    rows = [("日期", day_text(entry["occurred_on"]))]
    if entry.get("item") and entry["item"] != entry.get("subcategory"):
        rows.append(("品項", entry["item"]))
    if entry.get("account"):
        rows.append(("存入" if income else "付款", entry["account"]))
    sections.append(_rows(rows))
    actions = [say("改分類", f"改分類 {label}", "primary"), say("刪除", f"刪除 {label}")]
    if ask_category:
        sections.append(_section(_text("這筆算哪一類？", size="14px", weight="bold",
                                       color=THEME["text"]), top="16px"))
        quick = QUICK_INCOME_CATEGORIES if income else QUICK_CATEGORIES
        picks = [say(name, f"改分類 {label} {name}") for name in quick]
        picks.append(say("其他…", f"改分類 {label}"))
        actions = picks
        return _bubble(sections, actions, more=[say("刪除", f"刪除 {label}")],
                       wrong=("ledger", int(entry["id"])))
    if income:
        balance = month_income_minor - month_expense_minor
        figures = [money(from_minor(month_income_minor)), money(from_minor(month_expense_minor)),
                   money(from_minor(balance), sign=True) if balance > 0
                   else money(from_minor(balance))]
        moving = _moving(["s", figures, _hex(THEME["card"]), _hex(THEME["text"]),
                          CONTENT_WIDTH], full=True)
        if moving is not None:
            labels = {
                "type": "box",
                "layout": "horizontal",
                "spacing": "8px",
                "contents": [
                    _text(word, size="12px", color=THEME["muted"], flex=1, wrap=False)
                    for word in (f"{month_label}收入", f"{month_label}支出", "結餘")
                ],
            }
            sections.append(_section(labels, moving))
            sections[-1]["spacing"] = "4px"
            return _bubble(sections, actions, wrong=("ledger", int(entry["id"])))
        sections.append(
            _section(
                {
                    "type": "box",
                    "layout": "horizontal",
                    "spacing": "8px",
                    "contents": [
                        _stat(f"{month_label}收入", money(from_minor(month_income_minor))),
                        _stat(f"{month_label}支出", money(from_minor(month_expense_minor))),
                        _stat("結餘", money(from_minor(balance), sign=True)
                              if balance > 0 else money(from_minor(balance))),
                    ],
                }
            )
        )
    elif month_label:
        sections.append(_section(*_month_line(f"{month_label}{entry['category']}",
                                              category_spent_minor, budget_minor)))
    return _bubble(sections, actions, wrong=("ledger", int(entry["id"])))


def _stat(label: str, value: str) -> dict[str, Any]:
    return {
        "type": "box",
        "layout": "vertical",
        "flex": 1,
        "spacing": "4px",
        "contents": [
            _text(label, size="12px", color=THEME["muted"], wrap=False),
            _text(value, size="17px", weight="bold", color=THEME["text"], wrap=False),
        ],
    }


@_themed("ledger")
def several_recorded(
    *, entries: Sequence[dict[str, Any]], icon_base: str
) -> dict[str, Any]:
    """「…」 for 「…」: each one a row that
    opens it, and the total."""

    expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
    income = sum(e["amount_minor"] for e in entries if e["kind"] == "income")
    days = sorted({e["occurred_on"] for e in entries})
    if len(days) > 1:
        # r157: a list by day -- the span, each row with its day, and the
        # whole list can go at once (_batch_commands).
        sections = [
            _header(_icon(icon_base, "receipt"), f"已記 {len(entries)} 筆帳",
                    f"{span_text(days[0], days[-1])} · {len(days)} 天"),
            _section(_amount(expense or income, income=not expense), top="16px"),
            _section(_entry_list(entries, show="day")),
        ]
        if len(entries) > MAX_LIST_ROWS:
            sections.append(_note(f"只列前 {MAX_LIST_ROWS} 筆，還有 "
                                  f"{len(entries) - MAX_LIST_ROWS} 筆"))
        span = f"{days[0].month}/{days[0].day}–{days[-1].month}/{days[-1].day}"
        return _bubble(sections, [say("看明細", f"看{span}明細", "primary"),
                                  say(f"刪除這 {len(entries)} 筆", f"刪除這 {len(entries)} 筆帳")],
                       wrong=("ledger", int(entries[-1]["id"])))
    sections = [
        _header(_icon(icon_base, "receipt"), f"已記 {len(entries)} 筆帳",
                day_text(entries[0]["occurred_on"])),
        _section(_amount(expense or income, income=not expense), top="16px"),
        _section(_entry_list(entries, show="category")),
    ]
    last = entry_label(int(entries[-1]["id"]))
    return _bubble(sections, [say("看今天的帳", "看今天的帳", "primary"),
                              say("刪除最後一筆", f"刪除 {last}")],
                   wrong=("ledger", int(entries[-1]["id"])))


def span_text(first: date, last: date) -> str:
    """「…」."""

    return f"{day_text(first)}–{day_text(last)}" if first != last else day_text(first)


@_themed("ledger")
def batch_offer(
    *, entries: Sequence[dict[str, Any]], icon_base: str, earlier: bool = False
) -> dict[str, Any]:
    """r157: 「…」 for a list by day the message did not ask
    to record (or one said earlier): what it holds, then one tap. The rows
    are not stored yet, so they open nothing."""

    days = sorted({e["occurred_on"] for e in entries})
    expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
    income = sum(e["amount_minor"] for e in entries if e["kind"] == "income")
    sections = [
        _header(_icon(icon_base, "receipt"),
                f"{'剛剛那段' if earlier else ''}要記這 {len(entries)} 筆帳嗎？",
                f"{span_text(days[0], days[-1])} · {len(days)} 天"),
        _section(_text("支出" if expense else "收入", size="14px", color=THEME["muted"]),
                 _amount(expense or income, income=not expense), top="16px"),
        _section(_entry_list(entries, show="day", tappable=False)),
    ]
    sections[1]["spacing"] = "4px"
    if len(entries) > MAX_LIST_ROWS:
        sections.append(_note(f"只列前 {MAX_LIST_ROWS} 筆，還有 "
                              f"{len(entries) - MAX_LIST_ROWS} 筆"))
    return _bubble(sections, [say(f"記下這 {len(entries)} 筆", f"記下這 {len(entries)} 筆帳",
                                  "primary"),
                              say("不用記", "不用記這些帳")])


@_themed("delete")
def batch_delete_confirm(
    *, entries: Sequence[dict[str, Any]], icon_base: str
) -> dict[str, Any]:
    """r157: 「…」 for the list just recorded."""

    days = sorted({e["occurred_on"] for e in entries})
    expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
    sections = [
        _header(tile_icon(icon_base, "trash-alert"), f"要刪除這 {len(entries)} 筆帳嗎？",
                f"{span_text(days[0], days[-1])} · 支出 {money(from_minor(expense))}",
                tile=THEME["alert_tile"]),
        _section(_entry_list(entries, show="day", tappable=False)),
    ]
    if len(entries) > MAX_LIST_ROWS:
        sections.append(_note(f"還有 {len(entries) - MAX_LIST_ROWS} 筆也會一起刪除"))
    return _bubble(sections, [
        say("確定刪除", f"確定刪除這 {len(entries)} 筆帳", "danger_primary"),
        say("保留", "保留這些帳"),
    ])


@_themed("ledger")
def tally(
    *,
    title: str,
    meta: str,
    rows: Sequence[tuple[str, int, int]],
    icon_base: str,
    details_phrase: str,
    entries: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """r157: 「…」 -- what, how many times, how much, most first;
    or 「…」 with each time listed (`entries`)."""

    sections: list[dict[str, Any]] = [_header(_icon(icon_base, "list"), title, meta)]
    if entries:
        sections.append(_section(_entry_list(entries, show="day"), top="16px"))
        if len(entries) > MAX_LIST_ROWS:
            sections.append(_note(f"只列最近 {MAX_LIST_ROWS} 筆，還有 "
                                  f"{len(entries) - MAX_LIST_ROWS} 筆"))
    elif rows:
        lines: list[dict[str, Any]] = []
        for index, (name, times, minor) in enumerate(rows[:MAX_LIST_ROWS]):
            if index:
                lines.append({"type": "separator", "color": THEME["line"]})
            lines.append({
                "type": "box",
                "layout": "horizontal",
                "spacing": "12px",
                "alignItems": "center",
                "paddingTop": "12px",
                "paddingBottom": "12px",
                "contents": [
                    _column(_text(str(index + 1), size="12px", color=THEME["muted"],
                                  wrap=False), "16px"),
                    _text(name, size="14px", color=THEME["text"], flex=1, maxLines=1),
                    _column(_text(f"{times} 次", size="14px", weight="bold",
                                  color=THEME["text"], align="end", wrap=False), "48px"),
                    _column(_text(money(from_minor(minor)), size="12px", color=THEME["muted"],
                                  align="end", wrap=False), "56px"),
                ],
            })
        panel = {"type": "box", "layout": "vertical",
                 "contents": [{"type": "separator", "color": THEME["line"]}, *lines]}
        sections.append(_section(panel, top="16px"))
    else:
        sections.append(_note("這段時間沒有記到。"))
    return _bubble(sections, [say("看明細", details_phrase, "primary")], wrong=("ledger", 0))


def _entry_list(
    entries: Sequence[dict[str, Any]], *, show: str, tappable: bool = True
) -> dict[str, Any]:
    """Rows of entries in an inset panel; tapping one opens it. `show` is
    what the left column holds: 'time', 'day' or 'category' only. Rows of
    entries not stored yet (r157, no id) open nothing."""

    rows: list[dict[str, Any]] = []
    for index, entry in enumerate(entries[:MAX_LIST_ROWS]):
        if index:
            rows.append({"type": "separator", "color": THEME["line"]})
        income = entry["kind"] == "income"
        what = entry.get("item") or entry["category"]
        left: list[dict[str, Any]] = []
        if show == "time":
            moment = entry.get("created_at")
            clock = moment.astimezone(_taipei()).strftime("%H:%M") if moment else ""
            left.append(_column(_text(clock or " ", size="12px", color=THEME["muted"],
                                      wrap=False)))
        elif show == "day":
            day = entry["occurred_on"]
            left.append(_column(_text(f"{day.month}/{day.day}", size="12px",
                                      color=THEME["muted"], wrap=False)))
        row: dict[str, Any] = {
            "type": "box",
            "layout": "horizontal",
            "spacing": "12px",
            "alignItems": "center",
            "paddingTop": "12px",
            "paddingBottom": "12px",
        }
        if tappable and entry.get("id"):
            row["action"] = {
                "type": "message",
                "label": "看這筆",
                "text": f"看這筆 {entry_label(int(entry['id']))}",
            }
        rows.append(
            {
                **row,
                "contents": [
                    *left,
                    {
                        "type": "box",
                        "layout": "vertical",
                        "flex": 1,
                        "spacing": "4px",
                        "contents": [
                            _text(what, size="14px", color=THEME["text"], maxLines=1),
                            _text(("收入 · " if income else "") + category_text(entry),
                                  size="12px", color=THEME["muted"], maxLines=1),
                        ],
                    },
                    _text(money(from_minor(entry["amount_minor"]), sign=income), size="17px",
                          weight="bold", color=THEME["text"], flex=0, wrap=False),
                ],
            }
        )
    return {"type": "box", "layout": "vertical",
            "contents": [{"type": "separator", "color": THEME["line"]}, *rows]}


def _column(text: dict[str, Any], width: str = "40px") -> dict[str, Any]:
    """A column of one width, so what follows starts at the same place on
    every row."""

    return {"type": "box", "layout": "vertical", "flex": 0, "width": width, "contents": [text]}


def _blank() -> dict[str, Any]:
    """An empty cell of a grid, as wide as a pill: the same padding and
    border, or the pills beside it come out wider."""

    return {"type": "box", "layout": "vertical", "flex": 1, "paddingStart": "8px",
            "paddingEnd": "8px", "borderWidth": "1px", "borderColor": THEME["card"],
            "contents": []}


def _taipei() -> Any:
    from app.reminders import TAIPEI

    return TAIPEI


@_themed("ledger")
def day(
    *,
    label: str,
    day_value: date,
    entries: Sequence[dict[str, Any]],
    icon_base: str,
    month_phrase: str,
) -> dict[str, Any]:
    """「…」: the total spent, then each entry with the time it was
    recorded, what it was and how much."""

    expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
    income = sum(e["amount_minor"] for e in entries if e["kind"] == "income")
    title = f"{label}的帳" if label in {"今天", "昨天"} else f"{day_text(day_value)}的帳"
    sections: list[dict[str, Any]] = [
        _header(_icon(icon_base, "list"), title, f"{day_text(day_value)} · {len(entries)} 筆"),
        _section(_amount(expense), top="16px"),
    ]
    if income:
        sections.append(_section(_text(f"收入 {money(from_minor(income))}", size="14px",
                                       color=THEME["muted"]), top="8px"))
    if entries:
        sections.append(_section(_entry_list(entries, show="time")))
        if len(entries) > MAX_LIST_ROWS:
            sections.append(_note(f"還有 {len(entries) - MAX_LIST_ROWS} 筆沒列出"))
        sections.append(_note("點一筆可以改或刪"))
    else:
        sections.append(_note("這天還沒有記帳。說「午餐 120」就能記一筆。"))
    return _bubble(sections, [say("看本月", month_phrase, "primary")], wrong=("ledger", 0))


def _note(words: str) -> dict[str, Any]:
    return _section(_text(words, size="12px", color=THEME["muted"]), top="12px")


@_themed("ledger")
def period(
    *,
    label: str,
    span: str,
    entries: Sequence[dict[str, Any]],
    icon_base: str,
    details_phrase: str,
    previous_phrase: str = "",
    budget_minor: int | None = None,
) -> dict[str, Any]:
    """「…」: spending, income and the balance, the budget used, and
    the five largest categories with their share."""

    expense_entries = [e for e in entries if e["kind"] == "expense"]
    expense = sum(e["amount_minor"] for e in expense_entries)
    income = sum(e["amount_minor"] for e in entries if e["kind"] == "income")
    balance = income - expense
    title = f"{label}帳本" if label.endswith("月") or label.endswith("年") else f"{label}的帳"
    sections: list[dict[str, Any]] = [
        _header(_icon(icon_base, "pie"), title, f"{span} · {len(entries)} 筆"),
        _section(
            _text("支出", size="14px", color=THEME["muted"]),
            _amount(expense),
            _text(f"收入 {money(from_minor(income))} · 結餘 "
                  f"{money(from_minor(balance), sign=True)}",
                  size="14px", color=THEME["muted"]),
            top="16px",
        ),
    ]
    sections[1]["spacing"] = "4px"
    if budget_minor:
        used = expense / budget_minor
        label = f"總預算 {money(from_minor(budget_minor))}"
        moving = _moving(
            ["r", str(round(used * 100)), "%", used, _hex(THEME["card"]), _hex(THEME["muted"]),
             _hex(THEME["muted"]), _hex(THEME["text"]), _hex(THEME["track"]), CONTENT_WIDTH, 12,
             6, 0, False],
            full=True,
        )
        if moving is not None:
            sections.append(_section(_over(moving, label, size="12px", colour=THEME["muted"]),
                                     top="16px"))
        else:
            sections.append(
                _section(_split_line(label, f"已用 {round(used * 100)}%"), _bar(used), top="16px")
            )
    totals: dict[str, int] = {}
    for entry in expense_entries:
        totals[entry["category"]] = totals.get(entry["category"], 0) + entry["amount_minor"]
    top = sorted(totals.items(), key=lambda item: -item[1])[:TOP_CATEGORIES]
    if top:
        rows = []
        for index, (name, minor) in enumerate(top):
            share = minor / expense if expense else 0
            moving = _moving(
                ["r", money(from_minor(minor)), f"  {round(share * 100)}%", share,
                 _hex(THEME["card"]), _hex(THEME["text"]), _hex(THEME["muted"]),
                 _hex(THEME["text"]), _hex(THEME["track"]), CONTENT_WIDTH, 14, 4, index + 1,
                 False],
                full=True,
            )
            if moving is not None:
                rows.append(_over(moving, name, size="14px", colour=THEME["text"]))
                continue
            rows.append(
                {
                    "type": "box",
                    "layout": "vertical",
                    "spacing": "4px",
                    "contents": [
                        {
                            "type": "box",
                            "layout": "horizontal",
                            "contents": [
                                _text(name, size="14px", color=THEME["text"], flex=1),
                                {
                                    "type": "text",
                                    "text": f"{money(from_minor(minor))} {round(share * 100)}%",
                                    "flex": 0,
                                    "wrap": False,
                                    "contents": [
                                        {"type": "span", "text": money(from_minor(minor)),
                                         "size": "14px", "color": THEME["text"]},
                                        {"type": "span", "text": f"  {round(share * 100)}%",
                                         "size": "12px", "color": THEME["muted"]},
                                    ],
                                },
                            ],
                        },
                        _bar(share, height="4px"),
                    ],
                }
            )
        sections.append(_section(_ruled(rows)))
    elif not entries:
        sections.append(_note("這段時間還沒有記帳。"))
    actions = [say("看明細", details_phrase, "primary")]
    if previous_phrase:
        actions.append(say("上個月", previous_phrase))
    return _bubble(sections, actions, wrong=("ledger", 0))


@_themed("ledger")
def category(
    *,
    label: str,
    name: str,
    entries: Sequence[dict[str, Any]],
    period_expense_minor: int,
    icon_base: str,
    details_phrase: str,
    month_phrase: str,
    compare: str = "",
    weeks: Sequence[tuple[str, int]] = (),
    budget_minor: int | None = None,
) -> dict[str, Any]:
    """「…」: the category's total, its share of spending, how it
    compares with the month before, each week as a bar and its parts."""

    total = sum(e["amount_minor"] for e in entries)
    share = total / period_expense_minor if period_expense_minor else 0
    meta = f"佔支出 {round(share * 100)}% · {len(entries)} 筆" if period_expense_minor else (
        f"{len(entries)} 筆")
    income = bool(entries) and all(e["kind"] == "income" for e in entries)
    sections: list[dict[str, Any]] = [
        _header(_icon(icon_base, "tag"), f"{label}{name}", meta),
        _section(_amount(total, income=income), top="16px"),
    ]
    if compare:
        sections[-1]["contents"].append(_text(compare, size="14px", color=THEME["muted"]))
        sections[-1]["spacing"] = "8px"
    if budget_minor:
        sections.append(
            _section(*_month_line("預算", total, budget_minor), top="16px")
        )
    if weeks and any(minor for _, minor in weeks):
        highest = max(minor for _, minor in weeks) or 1
        moving = _moving(
            ["w", [[label, money(from_minor(minor)), round(minor / highest, 3)]
                   for label, minor in weeks], len(weeks) - 1, _hex(THEME["card"]),
             _hex(THEME["text"]), _hex(THEME["muted"]), _hex(THEME["track"]), CONTENT_WIDTH],
            full=True,
        )
        weeks = [] if moving is not None else weeks
        if moving is not None:
            sections.append(_section(moving, top="16px"))
    if weeks and any(minor for _, minor in weeks):
        highest = max(minor for _, minor in weeks) or 1
        columns = []
        for index, (week_label, minor) in enumerate(weeks):
            height = max(4, round(56 * minor / highest))
            columns.append(
                {
                    "type": "box",
                    "layout": "vertical",
                    "flex": 1,
                    "spacing": "8px",
                    "justifyContent": "flex-end",
                    "contents": [
                        _text(money(from_minor(minor)), size="12px", color=THEME["text"],
                              align="center", wrap=False),
                        {
                            "type": "box",
                            "layout": "vertical",
                            "height": f"{height}px",
                            "cornerRadius": "6px",
                            "backgroundColor": THEME["text"] if index == len(weeks) - 1
                            else THEME["track"],
                            "contents": [],
                        },
                        _text(week_label, size="12px", color=THEME["muted"], align="center",
                              wrap=False),
                    ],
                }
            )
        sections.append(
            _section(
                {
                    "type": "box",
                    "layout": "horizontal",
                    "spacing": "16px",
                    "height": "100px",
                    "alignItems": "flex-end",
                    "contents": columns,
                },
                top="16px",
            )
        )
    parts: dict[str, int] = {}
    for entry in entries:
        key = entry.get("subcategory") or entry.get("item") or entry["category"]
        parts[key] = parts.get(key, 0) + entry["amount_minor"]
    if parts:
        rows = [
            _split_line(part, money(from_minor(minor)), size="14px", muted=False)
            for part, minor in sorted(parts.items(), key=lambda item: -item[1])[:6]
        ]
        sections.append(_section(_ruled(rows, "8px"), top="16px"))
    else:
        sections.append(_note("這段時間沒有這一類的帳。"))
    return _bubble(sections, [say(f"看 {len(entries)} 筆", details_phrase, "primary"),
                              say("看本月", month_phrase)], wrong=("ledger", 0))


@_themed("ledger")
def listed(
    *,
    title: str,
    entries: Sequence[dict[str, Any]],
    icon_base: str,
    summary_phrase: str,
) -> dict[str, Any]:
    """「…」: the entries newest first, with their day."""

    expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
    sections: list[dict[str, Any]] = [
        _header(_icon(icon_base, "list"), title, f"{len(entries)} 筆 · 支出 "
                f"{money(from_minor(expense))}"),
    ]
    if entries:
        sections.append(_section(_entry_list(entries, show="day"), top="16px"))
        if len(entries) > MAX_LIST_ROWS:
            sections.append(_note(f"只列最近 {MAX_LIST_ROWS} 筆，還有 "
                                  f"{len(entries) - MAX_LIST_ROWS} 筆"))
        sections.append(_note("點一筆可以改或刪"))
    else:
        sections.append(_note("這段時間還沒有記帳。"))
    return _bubble(sections, [say("看帳本", summary_phrase, "primary")], wrong=("ledger", 0))


@_themed("ledger")
def pick_category(*, entry: dict[str, Any], icon_base: str) -> dict[str, Any]:
    """「…」: every category as a button."""

    label = entry_label(int(entry["id"]))
    names = INCOME_CATEGORIES if entry["kind"] == "income" else EXPENSE_CATEGORIES
    what = entry.get("item") or entry["category"]
    sections = [
        _header(_icon(icon_base, "tag"), "要改成哪一類？",
                f"{label} · {what} NT${money(from_minor(entry['amount_minor']))}"),
        _section(_text(f"現在是「{category_text(entry)}」。也可以直接打字，例如「改成交通」。",
                       size="14px", color=THEME["muted"]), top="12px"),
    ]
    picks: list[Action] = [say(name, f"改分類 {label} {name}") for name in names
                           if name != entry["category"]]
    rows = [picks[i : i + 3] for i in range(0, len(picks), 3)]
    grid = {
        "type": "box",
        "layout": "vertical",
        "spacing": "8px",
        "paddingTop": "16px",
        "paddingStart": "24px",
        "paddingEnd": "24px",
        "contents": [
            {
                "type": "box",
                "layout": "horizontal",
                "spacing": "8px",
                "contents": [_pill(action, "14px") for action in row]
                + [_blank() for _ in range(3 - len(row))],
            }
            for row in rows
        ],
    }
    sections.append(grid)
    return _bubble(sections, [])


@_themed("delete")
def delete_confirm(
    *, entry: dict[str, Any], icon_base: str, after_minor: int | None = None,
    month_label: str = "",
) -> dict[str, Any]:
    """「…」, with the delete cards' red circle."""

    label = entry_label(int(entry["id"]))
    income = entry["kind"] == "income"
    what = entry.get("item") or entry["category"]
    day = entry["occurred_on"]
    sections = [
        _header(tile_icon(icon_base, "trash-alert"), "要刪除這筆帳嗎？",
                f"{'收入' if income else '支出'} · {label}", tile=THEME["alert_tile"]),
        _section(_inset(_split_line(f"{day.month}/{day.day} {what}",
                                    f"{'+' if income else ''}NT$"
                                    f"{money(from_minor(entry['amount_minor']))}",
                                    size="14px", muted=False))),
    ]
    if after_minor is not None and month_label:
        sections.append(_note(f"刪除後，{month_label}{entry['category']}變成 "
                              f"{money(from_minor(after_minor))}"))
    return _bubble(sections, [say("確定刪除", f"確定刪除 {label}", "danger_primary"),
                              say("保留", f"保留 {label}")])


@_themed("delete")
def deleted(*, entry: dict[str, Any], icon_base: str) -> dict[str, Any]:
    """…"""

    label = entry_label(int(entry["id"]))
    income = entry["kind"] == "income"
    what = entry.get("item") or entry["category"]
    day = entry["occurred_on"]
    return _bubble(
        [
            _header(tile_icon(icon_base, "trash-alert"), "已刪除這筆帳",
                    f"{'收入' if income else '支出'} · {label}", tile=THEME["alert_tile"]),
            _section(_inset(_split_line(f"{day.month}/{day.day} {what}",
                                        f"{'+' if income else ''}NT$"
                                        f"{money(from_minor(entry['amount_minor']))}",
                                        size="14px", muted=False))),
        ],
        [say("復原", f"復原 {label}", "primary")],
    )


EXAMPLES = (
    ("午餐 120", "記支出"),
    ("昨天加油 1200 刷卡", "補記"),
    ("薪水 52000", "記收入"),
    ("早餐60 午餐120", "一次記幾筆"),
    ("今天花了多少", "查今天"),
    ("這個月吃飯花多少", "查一類"),
    ("改成交通 · 記錯了", "記完馬上改或刪"),
    ("餐飲預算 5000", "設每月預算"),
)


@_themed("ledger")
def help_card(
    *, icon_base: str, month_phrase: str, examples: Sequence[tuple[str, str]] = EXAMPLES
) -> dict[str, Any]:
    """「…」: what to say, each with what it does."""

    rows = [
        {
            "type": "box",
            "layout": "horizontal",
            "spacing": "12px",
            "cornerRadius": "8px",
            "backgroundColor": THEME["inset"],
            "paddingAll": "12px",
            "paddingStart": "12px",
            "paddingEnd": "12px",
            "contents": [
                _text(said, size="14px", color=THEME["text"], flex=1),
                _text(does, size="12px", color=THEME["muted"], flex=0, wrap=False),
            ],
        }
        for said, does in examples
    ]
    return _bubble(
        [
            _header(_icon(icon_base, "book"), "記帳這樣說就好", "一句話記一筆"),
            {
                "type": "box",
                "layout": "vertical",
                "spacing": "8px",
                "paddingTop": "20px",
                "paddingStart": "24px",
                "paddingEnd": "24px",
                "contents": rows,
            },
        ],
        [say("看本月", month_phrase, "primary"), say("今天的帳", "看今天的帳")],
    )


# --- budgets (r170) -----------------------------------------------------------------
# What the plan's card 4 says (docs/ai/LEDGER_PLAN.md): how much is used, the
# bar, spent / budget / left and about how much a day is left. The list's
# bars are drawn still: a message moves at most ten images.

MAX_BUDGET_ROWS = 8


def budget_name(category: str) -> str:
    """「…」, and 「…」 for all spending."""

    return f"{category}預算" if category else "總預算"


def _spending(category: str) -> str:
    return f"本月{category}" if category else "本月支出"


def budget_left_words(spent_minor: int, budget_minor: int, days_left: int) -> str:
    """「…」, or how far over it is."""

    if spent_minor > budget_minor:
        return f"已超過 NT${money(from_minor(spent_minor - budget_minor))}"
    left = budget_minor - spent_minor
    if not left:
        return "剛好用完"
    per_day = left // max(days_left, 1)
    return (f"還剩 NT${money(from_minor(left))}，之後每天約可花 "
            f"NT${money(from_minor(per_day))}")


@_themed("ledger")
def budget_set(
    *, category: str, budget_minor: int, spent_minor: int, days_left: int, icon_base: str,
    details_phrase: str, changed: bool = False, note: str = "",
) -> dict[str, Any]:
    """「…」: the budget, this month against it so far."""

    sections: list[dict[str, Any]] = [
        _header(_icon(icon_base, "gauge"), "已改預算" if changed else "已設定預算",
                f"{budget_name(category)} · 每月沿用"),
        _section(_amount(budget_minor), top="16px"),
        _section(*_month_line(_spending(category), spent_minor, budget_minor), top="16px"),
        _note(budget_left_words(spent_minor, budget_minor, days_left)
              + "。用到 80% 和 100% 時會提醒。"),
    ]
    if note:
        sections.append(_note(note))
    return _bubble(sections, [say("看明細", details_phrase, "primary"),
                              say("取消預算", f"取消{budget_name(category)}")])


@_themed("ledger")
def budget_alert(
    *, category: str, budget_minor: int, spent_minor: int, days_left: int, icon_base: str,
    details_phrase: str,
) -> dict[str, Any]:
    """「…」 (80%), 「…」 or 「…」 (100%)."""

    share = spent_minor / budget_minor
    if spent_minor > budget_minor:
        title, lead, figure = "已超過預算", "超過", spent_minor - budget_minor
    elif spent_minor == budget_minor:
        title, lead, figure = "預算用完了", "剩下", 0
    else:
        title, lead, figure = "預算快用完了", "剩下", budget_minor - spent_minor
    sections: list[dict[str, Any]] = [
        _header(_icon(icon_base, "gauge"), title,
                f"{_spending(category)} · 已用 {round(share * 100)}%"),
        _section(_text(lead, size="14px", color=THEME["muted"]),
                 _amount(figure), top="16px"),
        _section(*_month_line(_spending(category), spent_minor, budget_minor), top="16px"),
        _section(_split_line("已花", f"NT${money(from_minor(spent_minor))}"),
                 _split_line("預算", f"NT${money(from_minor(budget_minor))}"), top="12px"),
        _note(budget_left_words(spent_minor, budget_minor, days_left) + "。"),
    ]
    sections[1]["spacing"] = "4px"
    sections[3]["spacing"] = "4px"
    return _bubble(sections, [say("看明細", details_phrase, "primary"),
                              say("調整預算", f"看{budget_name(category)}")])


@_themed("ledger")
def budgets(
    *, rows: Sequence[tuple[str, int, int]], days_left: int, icon_base: str, month_phrase: str,
    note: str = "",
) -> dict[str, Any]:
    """「…」: each budget and this month against it, bars still."""

    meta = f"本月 · {len(rows)} 項" if rows else "還沒有設定"
    sections: list[dict[str, Any]] = [_header(_icon(icon_base, "gauge"), "每月預算", meta)]
    for category, spent, budget in rows[:MAX_BUDGET_ROWS]:
        sections.append(_section(
            _split_line(budget_name(category),
                        f"{money(from_minor(spent))} / {money(from_minor(budget))}",
                        size="14px", muted=False),
            _bar(spent / budget),
            _text(budget_left_words(spent, budget, days_left), size="12px",
                  color=THEME["muted"]),
            top="16px",
        ))
        sections[-1]["spacing"] = "4px"
    if len(rows) > MAX_BUDGET_ROWS:
        sections.append(_note(f"還有 {len(rows) - MAX_BUDGET_ROWS} 項沒列出"))
    sections.append(_note(note or (
        "說「餐飲預算 6000」可以設定或修改，「取消餐飲預算」可以取消。" if rows else
        "說「餐飲預算 5000」或「每月預算 3 萬」就能設定，用到 80% 和 100% 時會提醒。")))
    return _bubble(sections, [say("看本月", month_phrase, "primary")])


@_themed("ledger")
def budget_pick(*, said: str, amount_minor: int, icon_base: str) -> dict[str, Any]:
    """「…」: what was said names no category."""

    amount = money(from_minor(amount_minor))
    sections = [
        _header(_icon(icon_base, "gauge"), "要設哪一類的預算？", f"每月 NT${amount}"),
        _section(_text(f"「{said}」不是記帳的分類。選一類，或選「總預算」管全部的支出。",
                       size="14px", color=THEME["muted"]), top="12px"),
    ]
    picks: list[Action] = [say("總預算", f"總預算 {amount}")] + [
        say(name, f"{name}預算 {amount}") for name in EXPENSE_CATEGORIES[:8]]
    rows = [picks[i : i + 3] for i in range(0, len(picks), 3)]
    sections.append({
        "type": "box",
        "layout": "vertical",
        "spacing": "8px",
        "paddingTop": "16px",
        "paddingStart": "24px",
        "paddingEnd": "24px",
        "contents": [
            {
                "type": "box",
                "layout": "horizontal",
                "spacing": "8px",
                "contents": [_pill(action, "14px") for action in row]
                + [_blank() for _ in range(3 - len(row))],
            }
            for row in rows
        ],
    })
    return _bubble(sections, [])


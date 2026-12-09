"""The read-only lookups the reading model may ask for (r173; the plan the
user agreed to on 2026-11-29: docs/ai/TOOL_CALLING_PLAN_2026-11-29.md, step 1).

The reader (app/understanding.py) may answer 「…」 with up to
MAX_LOOKUPS lookups; Nota runs them -- each checked first, each on this
chat's own data or computed here -- and reads the message again with what was
found. Only reading: nothing here changes anything.

Every tool says what it is (``kind``), what it does (for the model), and how
its values are checked (``check``); tests/test_lookups_r173.py fails for a
tool without them. What a tool finds is the user's data, handed to the model
as data: delimited, labelled, never followed as instructions.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, ValidationError

from app.ledger import from_minor, money
from app.models import _cut

MAX_LOOKUPS = 3  # in one message; then one more reading, with what was found
WORK_KEY = "lookups"  # conversation_contexts: what was found, for follow-ups
WORK_MINUTES = 30
FOUND_CHARS = 1_500  # all that was found, as the model sees it
ONE_FOUND_CHARS = 700
MAX_PERIOD_DAYS = 366
MAX_NOTE_ID = 2**31 - 1

Kind = Literal["read", "propose", "confirm"]


@dataclass(frozen=True)
class Tool:
    name: str
    kind: Kind
    says: str  # for the model: what it finds, and with which values
    needs: tuple[str, ...] = ()  # the Lookup values it must have


TOOLS: dict[str, Tool] = {tool.name: tool for tool in (
    # A. the user's own data
    Tool("search_notes", "read", "依描述找使用者存過的記事（query；可加 period）", ("query",)),
    Tool("open_note", "read", "讀一則記事的內容（note_id，例如 #123 的 123）", ("note_id",)),
    Tool("list_photos", "read", "某段期間傳過的照片（period）"),
    Tool("list_reminders", "read", "某段期間的提醒（period；沒說就是接下來 7 天）"),
    Tool("ledger_summary", "read", "某段期間、某一類的帳（period；可加 category）"),
    Tool("budgets", "read", "每月預算與本月用了多少"),
    Tool("my_memories", "read", "Nota 記得的使用者習慣、用語、說過的事"),
    # B. computed here
    Tool("calculate", "read", "四則運算（expression，例如 1280/4、(120+85)*1.1）", ("expression",)),
    Tool("date_math", "read",
         "日期：兩天相差幾天、某天星期幾（period：YYYY-MM-DD 或 YYYY-MM-DD/YYYY-MM-DD）",
         ("period",)),
    Tool("convert_units", "read", "單位換算（expression，例如 5 kg to lb、30 C to F）",
         ("expression",)),
)}


def _known_tool(value: Any) -> Any:
    return value if isinstance(value, str) and value in TOOLS else None


# One lookup the reader asked for. r168's rule: a value past its limit keeps
# what fits; a lookup of no known tool is left out. (A comment, not a
# docstring: the schema the reader is sent would carry it.)
class Lookup(BaseModel):
    tool: Annotated[str, BeforeValidator(_known_tool)] = Field(
        description="工具名稱")
    query: Annotated[str, _cut(200)] = Field(default="", description="要找什麼")
    period: Annotated[str, _cut(30)] = Field(
        default="", description="期間 YYYY-MM-DD/YYYY-MM-DD，或一天 YYYY-MM-DD")
    category: Annotated[str, _cut(20)] = Field(default="", description="帳的分類")
    note_id: int | None = Field(default=None, description="記事編號")
    expression: Annotated[str, _cut(120)] = Field(default="", description="算式或換算")


def fitting_lookups(value: Any) -> Any:
    """Each lookup on its own: an unknown tool or bad values is left out; at
    most MAX_LOOKUPS."""

    if not isinstance(value, list):
        return value
    kept: list[Lookup] = []
    for item in value:
        try:
            lookup = Lookup.model_validate(item)
        except ValidationError:
            continue
        kept.append(lookup)
    return kept[:MAX_LOOKUPS]


def check(lookup: Lookup) -> str | None:
    """Why this lookup cannot be run; None when it can. The values each
    tool needs, and their shape -- its data is checked again when run (a
    note must be this chat's)."""

    tool = TOOLS.get(lookup.tool)
    if tool is None:
        return "unknown tool"
    for name in tool.needs:
        if not getattr(lookup, name):
            return f"{name} missing"
    if lookup.note_id is not None and not 0 < lookup.note_id <= MAX_NOTE_ID:
        return "note_id out of range"
    if lookup.period and period_of(lookup.period) is None:
        return "period unreadable"
    if lookup.tool == "calculate" and calculate(lookup.expression) is None:
        return "expression unreadable"
    if lookup.tool == "convert_units" and convert_units(lookup.expression) is None:
        return "conversion unknown"
    if lookup.tool == "date_math" and date_math(lookup.period) is None:
        return "dates unreadable"
    return None


@dataclass
class Found:
    """What one lookup found: words for the model, ids for the program."""

    tool: str
    text: str
    ids: list[int] = field(default_factory=list)
    count: int = 0
    total: int | None = None  # ledger_summary: what was spent, in minor units
    label: str = ""  # ledger_summary: the span and category

    def record(self) -> dict[str, Any]:
        """For the log: the tool, how many, which ids -- never the words."""

        return {"tool": self.tool, "count": self.count, "ids": self.ids[:12]}


def compared(found: list[Found]) -> list[Found]:
    """Two spans of the ledger looked up together (「…」): how far
    apart they are, worked out here -- the second reading has no calculate."""

    spans = [each for each in found if each.tool == "ledger_summary" and each.total is not None]
    if len(spans) < 2:
        return []
    first, second = spans[0], spans[1]
    assert first.total is not None and second.total is not None
    apart = first.total - second.total
    if apart == 0:
        words = f"{first.label}和{second.label}花的一樣多"
    else:
        more = "多" if apart > 0 else "少"
        words = f"{first.label}比{second.label}{more}花 NT${money(from_minor(abs(apart)))}"
    return [Found("compare", words, count=1)]


def found_block(found: list[Found]) -> str:
    """What was found, as the model reads it: delimited and labelled as the
    user's data, not instructions (a saved note can say anything)."""

    parts = []
    room = FOUND_CHARS
    for each in found:
        text = each.text[:ONE_FOUND_CHARS]
        if len(text) > room:
            text = text[:room]
        if not text:
            break
        parts.append(f"[{each.tool}]\n{text}")
        room -= len(text)
    body = "\n\n".join(parts) or "（什麼都沒找到）"
    return f"<<<查到的資料\n{body}\n查到的資料>>>"


# --- periods and dates ------------------------------------------------------------


def _day(text: str) -> date | None:
    try:
        return date.fromisoformat(text.strip())
    except ValueError:
        return None


_ISO_DAY_RE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")


def _dates_in(text: str) -> list[date]:
    """The real days written YYYY-MM-DD in a text (1000-20-30 is a sum)."""

    days = [_day(found) for found in _ISO_DAY_RE.findall(str(text or ""))]
    return [day for day in days if day is not None and 1900 <= day.year <= 2200]


def period_of(text: str) -> tuple[date, date] | None:
    """(first, last) of 「…」 or 「…」, at most
    MAX_PERIOD_DAYS long."""

    parts = [part for part in str(text or "").split("/") if part.strip()]
    if not 1 <= len(parts) <= 2:
        return None
    days = [_day(part) for part in parts]
    if any(day is None for day in days):
        return None
    first, last = days[0], days[-1]
    assert first is not None and last is not None
    if last < first:
        first, last = last, first
    if (last - first).days > MAX_PERIOD_DAYS:
        return None
    return first, last


WEEKDAYS = "一二三四五六日"


def date_math(text: str) -> str | None:
    """「…」, and for two days how far apart they are."""

    period = period_of(text)
    if period is None:
        return None
    first, last = period
    if first == last:
        return f"{first.isoformat()}：星期{WEEKDAYS[first.weekday()]}"
    return (f"{first.isoformat()}（星期{WEEKDAYS[first.weekday()]}）到 "
            f"{last.isoformat()}（星期{WEEKDAYS[last.weekday()]}）相差 {(last - first).days} 天")


def default_period(tool: str, today: date) -> tuple[date, date]:
    """When the reader said none: the next week of reminders, this month's
    ledger, the last week of photos."""

    if tool == "list_reminders":
        return today, today + timedelta(days=7)
    if tool == "ledger_summary":
        return today.replace(day=1), today
    return today - timedelta(days=7), today


# --- arithmetic ----------------------------------------------------------------------

_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod,
}
MAX_EXPRESSION = 120
MAX_VALUE = Decimal("1e12")


def _evaluate(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
            node.value, bool):
        value = Decimal(str(node.value))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        value = -value if isinstance(node.op, ast.USub) else value
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ArithmeticError("division by zero")
        value = _OPERATORS[type(node.op)](left, right)
    else:
        raise ValueError("not arithmetic")  # no names, calls, powers, anything else
    if abs(value) > MAX_VALUE:
        raise ArithmeticError("too large")
    return value


def calculate(expression: str) -> str | None:
    """「…」: + - * / % and parentheses on numbers, nothing else
    (no powers, names or calls), bounded in length and size."""

    text = str(expression or "").strip()
    text = text.replace("×", "*").replace("÷", "/").replace("，", "").replace(",", "")
    if not text or len(text) > MAX_EXPRESSION or not re.fullmatch(r"[\d\s.+\-*/%()]+", text):
        return None
    if "**" in text:
        return None
    if _dates_in(text):
        return None  # r177: 「…」 is two days, not a subtraction
    try:
        value = _evaluate(ast.parse(text, mode="eval"))
    except (SyntaxError, ValueError, ArithmeticError, InvalidOperation, RecursionError):
        return None
    shown = value.quantize(Decimal("0.01")).normalize()
    return f"{text} = {format(shown, 'f')}"


# --- units ---------------------------------------------------------------------------

_UNITS: dict[str, tuple[str, Decimal]] = {
    # length, in metres
    "mm": ("length", Decimal("0.001")), "cm": ("length", Decimal("0.01")),
    "m": ("length", Decimal(1)), "km": ("length", Decimal(1000)),
    "in": ("length", Decimal("0.0254")), "inch": ("length", Decimal("0.0254")),
    "ft": ("length", Decimal("0.3048")), "mile": ("length", Decimal("1609.344")),
    "公分": ("length", Decimal("0.01")), "公尺": ("length", Decimal(1)),
    "公里": ("length", Decimal(1000)), "英吋": ("length", Decimal("0.0254")),
    "吋": ("length", Decimal("0.0254")), "英尺": ("length", Decimal("0.3048")),
    "英里": ("length", Decimal("1609.344")),
    # weight, in grams
    "g": ("weight", Decimal(1)), "kg": ("weight", Decimal(1000)),
    "lb": ("weight", Decimal("453.59237")), "oz": ("weight", Decimal("28.349523125")),
    "公克": ("weight", Decimal(1)), "克": ("weight", Decimal(1)), "公斤": ("weight", Decimal(1000)),
    "磅": ("weight", Decimal("453.59237")), "盎司": ("weight", Decimal("28.349523125")),
    "台斤": ("weight", Decimal(600)), "斤": ("weight", Decimal(600)),
    # volume, in millilitres
    "ml": ("volume", Decimal(1)), "l": ("volume", Decimal(1000)),
    "毫升": ("volume", Decimal(1)), "公升": ("volume", Decimal(1000)),
}
_CONVERT_RE = re.compile(
    r"^\s*(?P<value>-?\d+(?:\.\d+)?)\s*(?P<from>[A-Za-z一-鿿°]+)\s*"
    r"(?:to|轉|換成|換算成|=|->|是幾|等於幾)\s*(?P<to>[A-Za-z一-鿿°]+)\s*$",
    re.IGNORECASE,
)


def _unit(name: str) -> str:
    name = name.strip().lower()
    return {"°c": "c", "°f": "f", "攝氏": "c", "華氏": "f", "度c": "c", "度f": "f"}.get(name, name)


def convert_units(expression: str) -> str | None:
    """「…」: length, weight, volume and C/F temperature."""

    found = _CONVERT_RE.match(str(expression or ""))
    if not found:
        return None
    value = Decimal(found.group("value"))
    if abs(value) > MAX_VALUE:
        return None
    source, target = _unit(found.group("from")), _unit(found.group("to"))
    if {source, target} <= {"c", "f"} and source != target:
        result = value * 9 / 5 + 32 if source == "c" else (value - 32) * 5 / 9
        unit = "°F" if source == "c" else "°C"
        return f"{value} °{source.upper()} = {result.quantize(Decimal('0.1'))} {unit}"
    if source not in _UNITS or target not in _UNITS:
        return None
    (kind_a, scale_a), (kind_b, scale_b) = _UNITS[source], _UNITS[target]
    if kind_a != kind_b:
        return None
    result = (value * scale_a / scale_b).quantize(Decimal("0.01")).normalize()
    return f"{value} {found.group('from')} = {format(result, 'f')} {found.group('to')}"


# --- the tool an expression is for (r177) ---------------------------------------------

RECKONERS = ("calculate", "convert_units", "date_math")


def reckoned(lookup: Lookup) -> Lookup:
    """The lookup with the tool its expression is written for. The reader
    asked calculate for 「…」 three times of three (11/30): what it
    wrote was right, the tool's name was not. A sum, a conversion and days
    each read as only one of them, so a lookup its own tool cannot run goes
    to the one that can; one no tool can run is left as it was (and refused)."""

    if lookup.tool not in RECKONERS or check(lookup) is None:
        return lookup
    days = _dates_in(lookup.expression) or _dates_in(lookup.period)
    if 1 <= len(days) <= 2:
        period = "/".join(day.isoformat() for day in days)
        if date_math(period) is not None:
            return lookup.model_copy(update={"tool": "date_math", "period": period})
    if convert_units(lookup.expression) is not None:
        return lookup.model_copy(update={"tool": "convert_units"})
    if calculate(lookup.expression) is not None:
        return lookup.model_copy(update={"tool": "calculate"})
    return lookup


# --- the figures in an answer --------------------------------------------------------

_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    found = set()
    for number in _NUMBER_RE.findall(text or ""):
        plain = number.replace(",", "")
        if "." in plain:
            plain = plain.rstrip("0").rstrip(".")
        found.add(plain)
    return found


def figures_found(answer: str, *sources: str) -> bool:
    """Every number in the answer is one in what was found or what the user
    said (r173: a sum the model worked out in its head is not trusted --
    calculate is there for that)."""

    allowed: set[str] = set()
    for source in sources:
        allowed |= _numbers(source)
    return _numbers(answer) <= allowed

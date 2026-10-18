"""Understanding a message the local rules cannot (r138).

The user, 2026-10-17: 「…
」. Measured that day: of the 40
timed messages since 10/3 only 5 reached a model at all -- local rules decided
the rest, and the small free model behind them could only pick one of twelve
intents (bookkeeping was not one). Every phrasing the rules missed needed a
new rule.

Asked, the user chose Gemini Flash, and then: 「…
」. So the rules still answer what they are sure of, at once
and for free; a message they would have sent to the small model goes here
instead. One capable model reads it with the recent conversation and the
whole catalogue of what Nota does, and says which one thing to do with the
values already worked out (the time of a reminder, each amount of an expense)
-- or answers directly. The existing checks and handlers do the rest. When
Gemini cannot answer, or the budget is spent, the message goes the old way.
Each reading leaves an ``understanding`` metric line: labels, never text.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

LOGGER = logging.getLogger(__name__)

PROMPT_VERSION = "understanding-v1"
WEEKDAYS = "一二三四五六日"
# Measured 1-3s; past this the message goes the old way.
READ_TIMEOUT_SECONDS = 6.0
# Longest answer the model may write; a reading is ~60-200 tokens, an
# answer a few hundred. Bounds what one call can cost.
MAX_OUTPUT_TOKENS = 800
# After Google says the money or the allowance is gone (402 prepay depleted,
# 429 RESOURCE_EXHAUSTED), ask nothing for an hour.
PAUSE_AFTER_EXHAUSTED = timedelta(hours=1)

Action = Literal[
    "save_note",
    "find_notes",
    "delete_note",
    "add_reminder",
    "change_reminder",
    "cancel_reminder",
    "list_reminders",
    "record_money",
    "ask_money",
    "change_money",
    "browse_photos",
    "subscribe_calendar",
    "tell_someone",
    "help",
    "answer",
    "clarify",
]
ACTIONS: tuple[str, ...] = Action.__args__  # type: ignore[attr-defined]


class MoneyItem(BaseModel):
    item: str = Field(default="", max_length=60, description="品項或店家，用使用者的原話")
    amount: float = Field(default=0, ge=0, description="金額，新台幣元")
    kind: Literal["expense", "income"] = "expense"
    day: str = Field(default="", description="哪一天的帳，YYYY-MM-DD；沒說就是今天")


class Understanding(BaseModel):
    action: Action
    reply: str = Field(
        default="",
        max_length=1500,
        description="只有 answer、clarify 才填：直接傳給使用者的繁體中文回覆",
    )
    content: str = Field(
        default="",
        max_length=2000,
        description="add_reminder 要提醒的事；save_note 要存的內容；tell_someone 要轉告的話",
    )
    target: str = Field(
        default="",
        max_length=300,
        description="要找、刪、改、取消的對象，或要轉告的人",
    )
    when: str = Field(
        default="",
        description=(
            "add_reminder／change_reminder 的新時間，換算成 YYYY-MM-DDTHH:MM（台北時間）；"
            "只說了日期沒說幾點就只填 YYYY-MM-DD；沒說時間留空"
        ),
    )
    repeat: str = Field(
        default="", max_length=60, description="重複的說法，例如每天、每週一；不重複留空"
    )
    money: list[MoneyItem] = Field(default_factory=list, max_length=12)
    period: str = Field(
        default="",
        description="ask_money、browse_photos 的期間：YYYY-MM-DD/YYYY-MM-DD；沒說留空",
    )
    category: str = Field(
        default="", max_length=20, description="帳的分類，例如餐飲、交通；沒說留空"
    )
    wants_original: bool = Field(
        default=False, description="find_notes 時是否要拿回原本的照片、檔案或連結"
    )
    change: Literal["", "amount", "category", "day", "kind", "delete"] = Field(
        default="",
        description=(
            "change_money 要改什麼：amount 新金額放 money[0].amount；category 放 category；"
            "day 放 money[0].day；kind 放 money[0].kind；delete 是刪掉那筆"
        ),
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


CATALOGUE = (
    "Nota 能做的事（action，每句話只選一個）：\n"
    "- save_note：要記下、存起來的新資訊或備忘，例如「記一下車停B2-15」「會員編號12345」"
    "「老闆說週五交報告」、單獨一個網址。\n"
    "- find_notes：問或找以前存過的東西，例如「wifi密碼多少」「我之前存的地址」"
    "「上次那張菜單傳給我」（要拿回原本的照片、檔案、連結時 wants_original=true）。\n"
    "- delete_note：刪掉以前存的記事、照片或連結，例如「把車位那筆刪掉」。\n"
    "- add_reminder：要 Nota 到時候提醒，例如「明天8點叫我起床」「十分鐘後提醒我關火」"
    "「每天早上9點提醒吃藥」（repeat=每天）「下週三要繳電費提醒我」。\n"
    "- change_reminder：改提醒的時間或內容、延後，例如「改成9點」「延後十分鐘」"
    "「喝水的提醒改到明天」。\n"
    "- cancel_reminder：取消提醒，例如「不用提醒了」「取消喝水的提醒」。\n"
    "- list_reminders：問有哪些提醒、接下來要做什麼，例如「我明天有什麼事」「提醒清單」。\n"
    "- record_money：記帳，花了錢或收到錢，可以一次好幾筆，例如「午餐120」"
    "「昨天搭計程車250」「早餐60 咖啡85」「薪水入帳52000」（kind=income）。\n"
    "- ask_money：查帳，例如「這個月花多少」「上週吃飯花了多少」「帳本」「今天的帳」。\n"
    "- change_money：改或刪剛記的帳，例如「改成150」（change=amount）「那筆是交通」"
    "（change=category）「是昨天的」（change=day）「其實是收入」（change=kind）"
    "「記錯了」「刪掉」（change=delete）。\n"
    "- browse_photos：依時間看傳過的照片，例如「上週的照片」「10月的照片」。\n"
    "- subscribe_calendar：把提醒放進手機行事曆、訂閱行事曆。\n"
    "- tell_someone：在群組請 Nota 跟某人說一句話，例如「跟@小明說記得帶傘」。\n"
    "- help：問 Nota 會做什麼、怎麼用。\n"
    "- answer：一般問題、知識、建議、翻譯、計算、閒聊、問候、道謝——在 reply 直接回答，"
    "簡短自然，台灣繁體中文。\n"
    "- clarify：真的看不出要做什麼，或缺少做不了的必要資訊又猜不出來——"
    "在 reply 只問一個最必要的問題。\n"
)

RULES = (
    "判斷原則：\n"
    "1. 先看使用者要 Nota「做」什麼；只是問一般問題或聊天才用 answer。\n"
    "2. 使用者自己的資料不能用 answer 憑空回答：問存過的東西用 find_notes，"
    "問行程或提醒用 list_reminders，問花費用 ask_money——問到「我的」什麼（我的座位、"
    "my password、明天要幹嘛），不論用哪種語言都一樣，不可以回答「無法取得」。answer 不可以"
    "說已經存好、提醒好或查過私人資料。\n"
    "3. Nota 查不到即時資訊（天氣、匯率、股價、新聞、營業狀況、現在的路況）：answer 只能"
    "說查不到並建議去哪裡看，絕不可以編數字或狀況。\n"
    "4. 最近對話只用來理解接著上一句的話：上一句剛設提醒，「取消」「改成9點」是改那個提醒；"
    "上一句剛記帳，「改成150」「取消」「是昨天的」是改那筆帳；Nota 剛問了問題，"
    "這句多半是在回答它。和上一句無關的新要求就照新要求判斷。\n"
    "5. 口語、錯字、注音文、中英混用、表情符號都要看懂；整句英文或其他語言也照一樣的方式"
    "判斷，回覆一律用繁體中文。時間一律依「現在」換算成確切的"
    "日期時間：8pm、晚上8點、20:00、8點半、十點、下禮拜三、月底、下個月6號、"
    "後天早上；只說幾點沒說早晚時，選最近的未來那一個。\n"
    "6. 金額：120、一百二、兩百五、1.2萬、$120、NT$120 都是新台幣元。還沒發生的付款"
    "（「明天要繳房租15000」）不是記帳；有要提醒才是 add_reminder，否則是 save_note。\n"
    "7. 不要捏造：使用者沒說的值留空。\n"
    "8. confidence 是你對 action 的把握，0 到 1。\n"
)


def now_line(now: datetime) -> str:
    return (
        f"現在：{now:%Y-%m-%d}（星期{WEEKDAYS[now.weekday()]}）{now:%H:%M}，台北時間。"
    )


def understanding_prompt(text: str, context: str, now: datetime) -> str:
    return (
        "你是 Nota 的理解器。Nota 是 LINE 上的私人 AI 記事本。讀使用者這句話"
        "（和最近的對話），決定 Nota 要做哪一件事，並把需要的值填好。\n\n"
        f"{now_line(now)}\n\n{CATALOGUE}\n{RULES}\n"
        f"最近的對話：\n{context[-4000:] or '無'}\n\n"
        f"使用者這句話：\n{text[:4000]}"
    )


# --- turning a reading into Nota's own terms (r138) -------------------------------

# A reading Nota acts on. Below this it is not sure enough; the message goes
# the old way instead.
MIN_CONFIDENCE = 0.5
MONEY_ACTIONS = frozenset({"record_money", "ask_money", "change_money"})
# What the existing command pipeline (policy, routing, handlers) takes.
COMMAND_INTENTS = {
    "save_note": "save",
    "find_notes": "search",
    "delete_note": "cancel_item",
    "add_reminder": "create_reminder",
    "change_reminder": "update_reminder",
    "cancel_reminder": "cancel_reminder",
    "list_reminders": "list_reminders",
}


def when_value(when: str) -> datetime | date | None:
    """The reading's time as a naive datetime (Taipei) or a date; None when
    it is not one of the two shapes asked for."""

    value = when.strip()
    try:
        if len(value) == 10:
            return date.fromisoformat(value)
        if len(value) >= 16 and value[10] == "T":
            return datetime.fromisoformat(value[:16])
    except ValueError:
        return None
    return None


def time_phrase(when: str, now: datetime) -> str:
    """The time in words Nota's own reminder reader always gets right
    (「…」), so a reminder said any way still goes through the
    checked path. '' when there is no usable time, or it is past."""

    value = when_value(when)
    if isinstance(value, datetime):
        if value < now.replace(tzinfo=None) - timedelta(minutes=1):
            return ""
        year = f"{value.year}年" if value.year != now.year else ""
        return f"{year}{value.month}月{value.day}日 {value.hour}:{value.minute:02d}"
    if isinstance(value, date):
        if value < now.date():
            return ""
        year = f"{value.year}年" if value.year != now.year else ""
        return f"{year}{value.month}月{value.day}日"
    return ""


def period_dates(period: str) -> tuple[date, date] | None:
    """「…」 as (first day, last day)."""

    parts = [part.strip() for part in period.split("/")]
    if len(parts) != 2:
        return None
    try:
        start, end = date.fromisoformat(parts[0]), date.fromisoformat(parts[1])
    except ValueError:
        return None
    return (start, end) if start <= end else None


@dataclass(frozen=True)
class Reading:
    understanding: Understanding
    input_tokens: int = 0
    output_tokens: int = 0


class Budget:
    """What the AI reading may spend (r138).

    The user, before anything was switched on: 「…
」. Gemini here is prepaid; Google refuses calls at a zero
    balance (402) and only charges a card again through auto-reload. This
    keeps Nota far below that on its own: at most ``daily_calls`` calls a
    Taipei day and an estimated ``monthly_usd`` a month, with prices set
    above Google's so the estimate runs high and stops early. Counts live in
    data/ai-usage/, so a restart does not reset them. Calls are counted when
    taken, before the answer, so concurrent messages cannot overshoot."""

    def __init__(
        self,
        folder: Path,
        *,
        daily_calls: int,
        monthly_usd: float,
        input_usd_per_mtok: float,
        output_usd_per_mtok: float,
        provider: str = "gemini",
    ):
        self.folder = Path(folder)
        self.provider = provider
        self.daily_calls = daily_calls
        self.monthly_usd = monthly_usd
        self.input_usd_per_mtok = input_usd_per_mtok
        self.output_usd_per_mtok = output_usd_per_mtok
        self.paused_until: datetime | None = None
        self._lock = threading.Lock()

    def _path(self, now: datetime) -> Path:
        return self.folder / f"{self.provider}-{now:%Y-%m}.json"

    def _read(self, now: datetime) -> dict[str, Any]:
        try:
            data = json.loads(self._path(now).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
        return {}

    def _write(self, now: datetime, data: dict[str, Any]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(now)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)

    def spent_usd(self, data: dict[str, Any]) -> float:
        return (
            int(data.get("input_tokens") or 0) * self.input_usd_per_mtok
            + int(data.get("output_tokens") or 0) * self.output_usd_per_mtok
        ) / 1_000_000

    def take(self, now: datetime) -> str:
        """'' when a call may go ahead (and it is counted), else why not."""

        with self._lock:
            if self.paused_until is not None and now < self.paused_until:
                return "paused"
            data = self._read(now)
            calls = data.setdefault("calls", {})
            today = f"{now:%Y-%m-%d}"
            if int(calls.get(today) or 0) >= self.daily_calls:
                return "daily_cap"
            if self.spent_usd(data) >= self.monthly_usd:
                return "monthly_budget"
            calls[today] = int(calls.get(today) or 0) + 1
            try:
                self._write(now, data)
            except OSError:
                return "unwritable"
            return ""

    def spend(self, now: datetime, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            data = self._read(now)
            data["input_tokens"] = int(data.get("input_tokens") or 0) + max(input_tokens, 0)
            data["output_tokens"] = int(data.get("output_tokens") or 0) + max(output_tokens, 0)
            try:
                self._write(now, data)
            except OSError:
                LOGGER.warning("Could not record Gemini usage")

    def pause(self, now: datetime) -> None:
        self.paused_until = now + PAUSE_AFTER_EXHAUSTED


def is_exhausted(error: BaseException) -> bool:
    """Google saying the money or the allowance is gone (402 prepay
    depleted; 429 RESOURCE_EXHAUSTED) -- not an ordinary failure."""

    message = str(error).lower()
    return (
        getattr(error, "code", None) in (402, 429)
        or getattr(error, "status_code", None) in (402, 429)
        or "resource_exhausted" in message
        or "prepayment" in message
    )


def reading_record(
    message_id: str,
    result: Understanding | None,
    elapsed: float,
    error: str = "",
) -> dict[str, Any]:
    """Labels and counts only -- never the message or any value from it."""

    record: dict[str, Any] = {"message": message_id, "ms": int(elapsed * 1000)}
    if result is None:
        record.update(ok=False, error=error or "none")
        return record
    record.update(
        ok=True,
        action=result.action,
        confidence=round(result.confidence, 2),
        when=("datetime" if "T" in result.when else "date") if result.when else "",
        repeat=bool(result.repeat),
        money=len(result.money),
        income=sum(1 for item in result.money if item.kind == "income"),
        period=bool(result.period),
        original=result.wants_original,
    )
    return record


async def read_within_budget(
    understand: Callable[[], Awaitable[Reading]],
    record: Callable[[dict[str, Any]], None],
    message_id: str,
    budget: Budget,
    now: datetime,
    timeout: float = READ_TIMEOUT_SECONDS,
) -> Understanding | None:
    """Ask, if the budget allows, and record what came back. None on any
    refusal or failure, so the message goes the old way; never raises."""

    start = time.monotonic()
    refused = budget.take(now)
    if refused:
        record(reading_record(message_id, None, 0.0, refused))
        return None
    try:
        reading = await asyncio.wait_for(understand(), timeout=timeout)
        if not isinstance(reading, Reading):
            raise TypeError("not a Reading")
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 -- a reading must never fail the message
        exhausted = is_exhausted(error)
        if exhausted:
            budget.pause(now)
        LOGGER.info("understanding message=%s failed=%s", message_id, type(error).__name__)
        record(
            reading_record(
                message_id,
                None,
                time.monotonic() - start,
                "exhausted" if exhausted else type(error).__name__,
            )
        )
        return None
    budget.spend(now, reading.input_tokens, reading.output_tokens)
    entry = reading_record(message_id, reading.understanding, time.monotonic() - start)
    entry.update(input_tokens=reading.input_tokens, output_tokens=reading.output_tokens)
    LOGGER.info(
        "understanding message=%s action=%s confidence=%s ms=%s",
        message_id,
        entry["action"],
        entry["confidence"],
        entry["ms"],
    )
    record(entry)
    return reading.understanding

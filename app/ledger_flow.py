"""記帳 in the conversation (r136): recording, asking, correcting, deleting.

Everything here is read locally, so bookkeeping works the same when the
model is slow or gives nothing. The processor hands a message over twice:

- `command()` first, for what the cards' buttons send (「…」
  「…」) -- before any open question can take them as an
  answer;
- `handle()` once the open questions are settled: a reply to Nota's own
  question about an entry, a correction right after one was recorded
  (「…」「…」「…」), 「…」 for help, a question
  (「…」), or new entries (「…」).

A correction counts only while the last thing Nota said was about the
ledger, so 「…」 after a reminder still cancels the reminder.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from app import ledger_cards
from app.ledger import (
    BATCH_COMMAND_RE,
    INCOME_CATEGORIES,
    Batch,
    BudgetCommand,
    Draft,
    FollowUp,
    Learned,
    Query,
    amounts_said,
    anchor_day,
    anchor_period,
    asks_for_list,
    budget_category,
    category_named,
    classify,
    custom_category,
    day_label,
    draft_from,
    entry_label,
    find_day,
    follow_up,
    from_minor,
    has_amount,
    is_help_request,
    is_known_item,
    ledger_command,
    mentions_budget,
    money,
    month_query,
    names_year,
    next_month_start,
    parse_batch,
    parse_budget,
    parse_entries,
    parse_query,
    parse_tally,
    period_said,
    query_from,
    talks_of_spending,
    tally_key,
    tally_name,
)
from app.ledger_art import ArtLinks, art_dir
from app.reminders import TAIPEI
from app.understanding import period_dates

LOGGER = logging.getLogger(__name__)
INTENT = "ledger"
LAST_KEY = "ledger_last"
# r170: a budget is reminded of at 80% and at 100% of it, each once a month,
# and at most this many of its cards go beside a reply (a message moves at
# most ten images; the rest are in the text).
ALERT_THRESHOLDS = (80, 100)
MAX_ALERT_CARDS = 2
MAX_BUDGET_MINOR = 999_999_999
PENDING_KEY = "ledger_pending"
LAST_MINUTES = 30
_ALL_ENTRIES_RE = re.compile(r"目前|現在|全部|所有|全都|每一筆|整本")  # r180: 「…」
PENDING_MINUTES = 10
_YES_RE = re.compile(r"^(?:好|好的|確定|刪|刪掉|刪除|對|是|嗯|恩|ok|OK|Ok|沒錯|要)[。！!啊喔]*$")
_NO_RE = re.compile(r"^(?:不要|不用|保留|算了|不|先不要|不刪|別刪)[。！!啊喔了]*$")
# r157: a list by day -- the one Nota asked about, and the one just recorded.
BATCH_KEY = "ledger_batch"
DONE_BATCH_KEY = "ledger_done_batch"
BATCH_MINUTES = 30
# The entries one message id holds in the ledger tables (source_index 0-9).
PER_MESSAGE = 10
_BATCH_YES_RE = re.compile(
    r"^(?:好|好的|好啊|確定|對|是|嗯|恩|ok|OK|Ok|要|沒錯|記|記吧|記下來|幫我記|麻煩了)[。！!啊喔吧]*$"
)
# A request to record what was said before (「…」);
# not asking how (「…」 is help).
_RECORD_THAT_RE = re.compile(r"記帳|記成帳|記到帳|這(?:幾|些)筆|那(?:幾|些)筆|這些帳|那些帳")
_HOW_RE = re.compile(r"怎麼|如何|怎樣|教我|說明|可以記帳嗎|會記帳嗎")


def today() -> date:
    return datetime.now(TAIPEI).date()


def _fields(draft: Draft) -> dict[str, Any]:
    return {
        "kind": draft.kind,
        "amount_minor": draft.amount_minor,
        "category": draft.category,
        "subcategory": draft.subcategory,
        "item": draft.item,
        "merchant": draft.merchant,
        "account": draft.account,
        "occurred_on": draft.occurred_on,
    }


def _payload(draft: Draft) -> dict[str, Any]:
    fields = _fields(draft)
    fields.update(amount=str(draft.amount), occurred_on=draft.occurred_on.isoformat(),
                  known=draft.known_category)
    return fields


def _draft(payload: dict[str, Any]) -> Draft:
    return Draft(
        kind=payload["kind"],
        amount=Decimal(str(payload["amount"])),
        item=str(payload.get("item") or ""),
        category=str(payload["category"]),
        subcategory=str(payload.get("subcategory") or ""),
        merchant=str(payload.get("merchant") or ""),
        account=str(payload.get("account") or ""),
        occurred_on=date.fromisoformat(str(payload["occurred_on"])),
        known_category=bool(payload.get("known", True)),
    )


def _span(first: date, last: date) -> str:
    return f"{first.month}/{first.day}–{last.month}/{last.day}"


def _what(entry: dict[str, Any]) -> str:
    """「…」 / 「…」."""

    sign = "+" if entry["kind"] == "income" else ""
    item = entry.get("item") or entry["category"]
    return f"{item} {sign}NT${money(from_minor(entry['amount_minor']))}"


def _rule_keyword(entry: dict[str, Any]) -> str:
    """What a corrected category is remembered by: the shop (「…」 is
    日用品 from now on), or a short item Nota had no word for. Not a word
    it knows -- correcting one 午餐 must not move every 午餐."""

    if entry.get("merchant"):
        return str(entry["merchant"])
    item = str(entry.get("item") or "").strip()
    if not 1 <= len(item) <= 12 or is_known_item(item):
        return ""
    return item


class LedgerFlow:
    def __init__(self, processor: Any) -> None:
        self.processor = processor

    # --- plumbing -------------------------------------------------------------

    @property
    def database(self) -> Any:
        return self.processor.database

    @property
    def icon_base(self) -> str:
        return str(self.processor.settings.public_base_url or "")

    def available(self) -> bool:
        return hasattr(self.database, "add_ledger_entries")

    def _key(self, base: str) -> str:
        return self.processor._sender_scoped_key(base)

    def _sender(self) -> str | None:
        event = self.processor._current_event or {}
        return str((event.get("source") or {}).get("userId") or "") or None

    async def _reply(self, user_id: str, text: str, card: dict[str, Any] | None,
                     status: str = "completed", *, spent: Any = ()) -> None:
        """spent (r170): the entries just recorded or changed. A budget they
        took past 80% or 100% this month for the first time is said in the
        same message -- its card beside this one, no push of its own."""

        if spent:
            try:
                alerts = self._budget_alerts(user_id, list(spent))
            except Exception:
                LOGGER.warning("Could not check the budgets", exc_info=True)
                alerts = []
            if alerts:
                text = " ".join([text, *(words for words, _ in alerts)])
                card = _side_by_side(card, [card for _, card in alerts[:MAX_ALERT_CARDS]])
        await self.processor._respond(user_id, text, intent=INTENT, action_status=status,
                                      card=card)

    def _art(self) -> ArtLinks | None:
        """The moving amounts and bars need a public address for LINE to
        fetch them from, and the signing key."""

        secret = str(getattr(self.processor.settings, "download_signing_key", "") or "")
        return ArtLinks(self.icon_base, secret) if self.icon_base and secret else None

    def _card(self, builder: Any, **fields: Any) -> dict[str, Any] | None:
        art = self._art()
        try:
            with ledger_cards.drawn_with(art):
                card = builder(icon_base=self.icon_base, **fields)
        except Exception:
            LOGGER.warning("Could not build the ledger card; sending the text", exc_info=True)
            return None
        if art is not None and art.named:
            self._draw_ahead(art)
        return card

    def _draw_ahead(self, art: ArtLinks) -> None:
        """Draw the card's moving parts in the background, so they are ready
        when LINE fetches them (each takes a few hundred ms on the Pi)."""

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(
            asyncio.to_thread(art.draw_ahead, art_dir(self.processor.settings))
        )
        self.processor._background_tasks.add(task)
        task.add_done_callback(self.processor._background_tasks.discard)

    def _remember(self, user_id: str, entry_id: int, how: str = "changed") -> None:
        """The entry a correction goes to; `how` it came up: 'recorded',
        'changed' or 'viewed' (「…」 after only looking deletes nothing)."""

        self.database.set_conversation_context(
            user_id, self._key(LAST_KEY), {"entry_id": int(entry_id), "how": how}
        )

    def _last(self, user_id: str) -> tuple[dict[str, Any], str] | None:
        state = self.database.get_conversation_context(
            user_id, self._key(LAST_KEY), max_age_minutes=LAST_MINUTES
        )
        if not state or "entry_id" not in state:
            return None
        entry = self.database.get_ledger_entry(user_id, int(state["entry_id"]))
        if not entry or entry["status"] != "active":
            return None
        return entry, str(state.get("how") or "changed")

    def _last_said_was_ledger(self, user_id: str) -> bool:
        state = self.database.get_conversation_context(
            user_id, self.processor._sender_scoped_key("dialogue_state")
        )
        return bool(state) and state.get("last_intent") == INTENT

    def _set_pending(self, user_id: str, action: str, entry_id: int) -> None:
        self.database.set_conversation_context(
            user_id, self._key(PENDING_KEY), {"action": action, "entry_id": int(entry_id)}
        )

    def _pending(self, user_id: str) -> dict[str, Any] | None:
        return self.database.get_conversation_context(
            user_id, self._key(PENDING_KEY), max_age_minutes=PENDING_MINUTES
        )

    def _clear_pending(self, user_id: str) -> None:
        self.database.clear_conversation_context(user_id, self._key(PENDING_KEY))

    def _learned(self, user_id: str) -> list[Learned]:
        try:
            rules = self.database.list_ledger_rules(user_id)
        except Exception:
            LOGGER.warning("Could not read the learned ledger categories", exc_info=True)
            return []
        return [Learned(str(r["keyword"]), r["kind"], str(r["category"]),
                        str(r.get("subcategory") or "")) for r in rules]

    def _month_entries(self, user_id: str, day: date) -> list[dict[str, Any]]:
        start = day.replace(day=1)
        return self.database.ledger_entries_between(user_id, start, next_month_start(start))

    @staticmethod
    def _month_label(day: date, now: date) -> str:
        if (day.year, day.month) == (now.year, now.month):
            return "本月"
        return f"{day.month} 月" if day.year == now.year else f"{day.year} 年 {day.month} 月"

    def _budget(self, user_id: str, category: str) -> int | None:
        if not hasattr(self.database, "list_ledger_budgets"):
            return None
        for budget in self.database.list_ledger_budgets(user_id):
            if budget["category"] == category:
                return int(budget["amount_minor"])
        return None

    def _entry_card(self, user_id: str, entry: dict[str, Any], title: str = "",
                    ask_category: bool = False) -> dict[str, Any] | None:
        now = today()
        month = self._month_entries(user_id, entry["occurred_on"])
        spent = sum(e["amount_minor"] for e in month
                    if e["kind"] == "expense" and e["category"] == entry["category"])
        return self._card(
            ledger_cards.recorded,
            entry=entry,
            title=title,
            month_label=self._month_label(entry["occurred_on"], now),
            category_spent_minor=spent,
            budget_minor=self._budget(user_id, entry["category"]),
            month_income_minor=sum(e["amount_minor"] for e in month if e["kind"] == "income"),
            month_expense_minor=sum(e["amount_minor"] for e in month if e["kind"] == "expense"),
            ask_category=ask_category,
        )

    # --- entry points ---------------------------------------------------------

    async def command(self, user_id: str, text: str) -> bool:
        """A ledger card's button: 「…」「…」,
        and r157 a list's: 「…」「…」."""

        if not self.available():
            return False
        batch = BATCH_COMMAND_RE.fullmatch(text.strip())
        if batch is not None:
            return await self._batch_command(user_id, batch)
        parsed = ledger_command(text)
        if parsed is None:
            return False
        verb, entry_id, rest = parsed
        entry = self.database.get_ledger_entry(user_id, entry_id)
        if entry is None:
            await self._reply(user_id, f"找不到這筆帳（{entry_label(entry_id)}）。", None,
                              "failed")
            return True
        self._clear_pending(user_id)
        if verb == "復原":
            restored = self.database.set_ledger_entry_status(user_id, entry_id, "active")
            if restored is None:
                await self._reply(user_id, f"這筆帳沒有被刪除：{_what(entry)}。",
                                  self._entry_card(user_id, entry, "這筆帳"))
                return True
            self._remember(user_id, entry_id)
            await self._reply(user_id, f"好，已復原這筆帳：{_what(restored)}。",
                              self._entry_card(user_id, restored, "已復原"), spent=[restored])
            return True
        if entry["status"] != "active":
            await self._reply(user_id, f"這筆帳已經刪除了：{_what(entry)}。",
                              self._card(ledger_cards.deleted, entry=entry))
            return True
        if verb == "看這筆":
            self._remember(user_id, entry_id, "viewed")
            await self._reply(user_id, f"這筆帳：{ledger_cards.entry_text(entry)}。",
                              self._entry_card(user_id, entry, "這筆帳"))
            return True
        if verb == "刪除":
            await self._ask_delete(user_id, entry)
            return True
        if verb == "確定刪除":
            await self._delete(user_id, entry)
            return True
        if verb == "保留":
            self._remember(user_id, entry_id)
            await self._reply(user_id, f"好，這筆帳會保留：{_what(entry)}。",
                              self._entry_card(user_id, entry, "已保留"))
            return True
        if verb == "改分類":
            named = category_named(rest) if rest else None
            if named is not None:
                await self._recategorize(user_id, entry, named[0], named[1], named[2])
                return True
            custom = custom_category(rest) if rest else ""
            if custom:
                await self._recategorize(user_id, entry, entry["kind"], custom, "")
                return True
            self._remember(user_id, entry_id)
            self._set_pending(user_id, "category", entry_id)
            await self._reply(
                user_id,
                f"{_what(entry)} 要改成哪一類？",
                self._card(ledger_cards.pick_category, entry=entry),
                "clarifying",
            )
            return True
        if verb == "改金額":
            amount = _amount_in(rest) if rest else None
            if amount is not None:
                await self._change(user_id, entry, FollowUp("amount", amount=amount))
                return True
            self._remember(user_id, entry_id)
            self._set_pending(user_id, "amount", entry_id)
            await self._reply(user_id, f"{_what(entry)} 要改成多少？", None, "clarifying")
            return True
        if verb == "改日期":
            day, _ = find_day(rest, today()) if rest else (None, None)
            if day is not None:
                await self._change(user_id, entry, FollowUp("day", day=day))
                return True
            self._remember(user_id, entry_id)
            self._set_pending(user_id, "day", entry_id)
            await self._reply(user_id, f"{_what(entry)} 是哪一天的？例如「昨天」或「10/12」。",
                              None, "clarifying")
            return True
        if verb in {"改成收入", "改成支出"}:
            kind = "income" if verb == "改成收入" else "expense"
            await self._change(user_id, entry, FollowUp("kind", kind=kind))
            return True
        return False

    async def handle(self, user_id: str, text: str, *, active_task: Any) -> bool:
        """Everything else about the ledger; False leaves the message alone.
        A reading that fails leaves it alone too: bookkeeping must never cost
        a note or a reminder."""

        if not self.available():
            return False
        try:
            return await self._handle(user_id, text, active_task=active_task)
        except Exception:
            LOGGER.warning("Ledger reading failed; the message goes on as before",
                           exc_info=True)
            return False

    def recognizes(self, user_id: str, text: str, *, active_task: Any) -> bool:
        """r138: would handle() take this? Asked as the message arrives, to
        decide between the local rules and Gemini; changes nothing."""

        if not self.available():
            return False
        try:
            now = today()
            if active_task is None and self._pending(user_id):
                return True
            if (
                active_task is None
                and self._last_said_was_ledger(user_id)
                and follow_up(text, now) is not None
                and self._last(user_id) is not None
            ):
                return True
            return bool(
                is_help_request(text)
                or parse_budget(text) is not None
                or self.settles(user_id, text, active_task=active_task)
                or parse_query(text, now) is not None
                or parse_entries(text, now, self._learned(user_id))
            )
        except Exception:
            LOGGER.warning("Ledger check failed", exc_info=True)
            return False

    def settles(self, user_id: str, text: str, *, active_task: Any) -> bool:
        """r157: what the ledger reads for sure, before the model (cloud_first,
        _settled_locally): a list by day, the answer to Nota's question about
        one, a request to record the one said just before, and 「…」「…」
        about what is in the ledger. The model had filed the pasted month of
        meals as a note and answered 「…」 from the chat."""

        if not self.available():
            return False
        try:
            now = today()
            said = text.strip()
            # r170: a budget, before a model reads it as spending.
            if parse_budget(text) is not None:
                return True
            if active_task is None and self._batch(user_id) is not None and (
                _BATCH_YES_RE.fullmatch(said) or _NO_RE.fullmatch(said)
            ):
                return True
            if parse_batch(text, now, self._learned(user_id)) is not None:
                return True
            if self._wants_earlier_batch(user_id, text, now) is not None:
                return True
            return self._tally_query(user_id, text, now) is not None
        except Exception:
            LOGGER.warning("Ledger check failed", exc_info=True)
            return False

    async def handle_reading(
        self, user_id: str, text: str, reading: Any, *, active_task: Any
    ) -> bool:
        """r138: bookkeeping Gemini read in a message the local reading did
        not take (「…」). Its values are
        held to the same limits; anything off leaves the message alone."""

        if not self.available():
            return False
        try:
            if reading.action == "budget_money":
                # r170: before the local reading, which takes 「…
                # 」 for a question about this month's spending.
                command = self._budget_from_reading(text, reading)
                if command is None:
                    return False
                self._supersede(user_id, active_task)
                await self._budget_command(user_id, command)
                return True
            if reading.action == "record_money":
                self._note_two_amounts(user_id, text, reading)
            if reading.action == "change_money" and await self._delete_period(
                user_id, text, reading, active_task=active_task
            ):
                return True
            # r179: the ledger's own reader finds the amounts and the dates in
            # the words; what kind of message it is was the model's to say.
            if await self._handle(user_id, text, active_task=active_task,
                                  only=reading.action):
                return True
            now = today()
            if reading.action == "record_money" and mentions_budget(text):
                # r170: talk of a budget is no spending, whatever was read.
                return False
            if reading.action == "record_money":
                drafts = self._drafts_from(user_id, text, reading, now)
                if not drafts:
                    return False
                self._supersede(user_id, active_task)
                await self._record(user_id, drafts)
                return True
            if reading.action == "ask_money":
                dates = period_said(text, now) or period_dates(reading.period) or (
                    month_query(now.year, now.month, now).start,
                    next_month_start(now) - timedelta(days=1),
                )
                first, last = dates
                if not names_year(text):
                    first, last = anchor_period(first, last, now)
                query = query_from(first, min(last, now), reading.category, now)
                if query is None:
                    return False
                if asks_for_list(text):
                    query = replace(query, view="list")
                self._supersede(user_id, active_task)
                await self._answer(user_id, query, now)
                return True
            if reading.action == "change_money":
                last = self._last(user_id)
                change = _change_from(reading, now)
                if reading.change == "delete" and (last is None or last[1] == "viewed"):
                    return await self._ask_which_to_delete(user_id, reading, active_task)
                if last is None or change is None:
                    return False
                entry, how = last
                await self._change(user_id, entry, change)
                return True
        except Exception:
            LOGGER.warning("Ledger reading from Gemini failed; the message goes on",
                           exc_info=True)
        return False

    def _note_two_amounts(self, user_id: str, text: str, reading: Any) -> None:
        """r149: amounts the words and the model read differently are written
        down to be fixed (processor._two_readings); the words still decide."""

        drafts = parse_entries(text, today(), self._learned(user_id))
        said = [Decimal(str(item.amount)) for item in list(reading.money)]
        if not drafts or not said:
            return
        rules = sorted(draft.amount for draft in drafts)
        model = sorted(said)
        if rules != model:
            self.processor._two_readings(
                "amount", "+".join(money(a) for a in rules), "+".join(money(a) for a in model),
                "rules",
            )

    def _drafts_from(self, user_id: str, text: str, reading: Any, now: date) -> list[Draft]:
        learned = self._learned(user_id)
        drafts = []
        # r157: every item the model read (it had kept five of eight); and the
        # year where the words name none is the one they mean (Groq: 2023).
        anchor = not names_year(text)
        for said in list(reading.money):
            day = _day_of(said.day) or now
            if anchor:
                day = anchor_day(day, now)
            if day > now or day < now - timedelta(days=366):
                return []
            draft = draft_from(said.item, said.amount, said.kind, day, learned)
            if draft is None:
                return []
            drafts.append(draft)
        return drafts

    async def _delete_period(
        self, user_id: str, text: str, reading: Any, *, active_task: Any
    ) -> bool:
        """r179: 「…」 -- every entry of the period, shown first and
        deleted only on 「…」. r180: 「…」 is all of them. There
        was no such tool: the message went on to the notes (「…」)."""

        if reading.change != "delete":
            return False
        now = today()
        days = period_said(text, now) or period_dates(reading.period)
        if days is not None:
            days = anchor_period(*days, now)
        elif _ALL_ENTRIES_RE.search(text):
            days = (now - timedelta(days=366), now)
        else:
            return False
        return await self._ask_delete_span(user_id, days, reading.category, active_task)

    async def _ask_delete_span(
        self, user_id: str, days: tuple[date, date], category: str, active_task: Any
    ) -> bool:
        now = today()
        first, last = days
        if first > now or (last - first).days > 366:
            return False
        query = query_from(first, min(last, now), category, now)
        if query is None:
            return False
        entries = self.database.ledger_entries_between(user_id, query.start, query.end)
        if query.category or query.word:
            entries = [entry for entry in entries if _matches(entry, query)]
        self._supersede(user_id, active_task)
        if not entries:
            await self._reply(user_id, f"{_span(first, min(last, now))}沒有可以刪除的帳。", None,
                              "failed")
            return True
        self.database.set_conversation_context(
            user_id, self._key(DONE_BATCH_KEY), {"ids": [int(e["id"]) for e in entries]}
        )
        dates = [entry["occurred_on"] for entry in entries]
        span = _span(min(dates), max(dates))
        await self._reply(user_id, f"要刪除 {span}的 {len(entries)} 筆帳嗎？",
                          self._card(ledger_cards.batch_delete_confirm, entries=entries),
                          "clarifying")
        return True

    async def _ask_which_to_delete(
        self, user_id: str, reading: Any, active_task: Any
    ) -> bool:
        """r180: entries are to go, and the words do not say which. Asked here;
        it had gone on to the notes and looked for one to delete."""

        now = today()
        year = (now - timedelta(days=366), now)
        if not self.database.ledger_entries_between(user_id, year[0], now + timedelta(days=1)):
            return False  # no entries at all: something else is meant
        if reading.category and await self._ask_delete_span(
            user_id, year, reading.category, active_task
        ):
            return True
        self._supersede(user_id, active_task)
        await self._reply(
            user_id,
            "要刪除哪些帳？可以說「刪除上禮拜的帳」「刪除昨天的帳」或「刪除全部的帳」。",
            None, "clarifying")
        return True

    async def _handle(
        self, user_id: str, text: str, *, active_task: Any, only: str = ""
    ) -> bool:
        """The ledger's own reading. With ``only`` (the action the model read,
        r179) it records for record_money, changes for change_money and
        answers for ask_money -- nothing else."""

        now = today()
        if active_task is None and await self._answer_batch(user_id, text):
            return True
        if active_task is None and await self._answer_pending(user_id, text):
            return True
        budget = parse_budget(text)
        if budget is not None:
            self._supersede(user_id, active_task)
            await self._budget_command(user_id, budget)
            return True
        if only in ("", "change_money") and active_task is None and (
            self._last_said_was_ledger(user_id)
        ):
            change = follow_up(text, now)
            last = self._last(user_id) if change is not None else None
            if change is not None and last is not None:
                entry, how = last
                if change.action != "delete" or how != "viewed":
                    await self._change(user_id, entry, change)
                    return True
        records = only in ("", "record_money")
        batch = parse_batch(text, now, self._learned(user_id)) if records else None
        if batch is not None:
            self._supersede(user_id, active_task)
            await self._take_batch(user_id, batch)
            return True
        earlier = self._wants_earlier_batch(user_id, text, now) if records else None
        if earlier is not None:
            self._supersede(user_id, active_task)
            await self._offer_batch(user_id, list(earlier.drafts), earlier=True)
            return True
        asks = only in ("", "ask_money")
        tally = self._tally_query(user_id, text, now) if asks else None
        if tally is not None:
            self._supersede(user_id, active_task)
            await self._answer(user_id, tally, now)
            return True
        if is_help_request(text):
            await self._help(user_id, now)
            return True
        query = parse_query(text, now) if asks else None
        if query is not None:
            self._supersede(user_id, active_task)
            await self._answer(user_id, query, now)
            return True
        drafts = parse_entries(text, now, self._learned(user_id)) if records else []
        if drafts:
            self._supersede(user_id, active_task)
            await self._record(user_id, drafts)
            return True
        return False

    def _supersede(self, user_id: str, active_task: Any) -> None:
        if active_task is not None:
            self.database.finish_assistant_task(int(active_task["id"]), user_id, "superseded")

    # --- recording ----------------------------------------------------------------

    def _store(self, user_id: str, drafts: list[Draft]) -> list[dict[str, Any]]:
        """The entries, stored once per message: a message holds ten (the
        tables' source_index 0-9), so a longer list (r157) goes in tens, each
        after the first under the message id with 「…」「…」 -- a webhook
        sent twice still stores each entry once."""

        message_id = self.processor._source_message_id
        stored: list[dict[str, Any]] = []
        for start in range(0, len(drafts), PER_MESSAGE):
            part = drafts[start:start + PER_MESSAGE]
            source = message_id
            if message_id and start:
                source = f"{message_id}:{start // PER_MESSAGE}"
            stored.extend(self.database.add_ledger_entries(
                user_id,
                [_fields(draft) for draft in part],
                source_line_message_id=source,
                payer_user_id=self._sender(),
            ))
        return stored

    async def _record(self, user_id: str, drafts: list[Draft]) -> None:
        entries = self._store(user_id, drafts)
        self._clear_pending(user_id)
        self._remember(user_id, entries[-1]["id"], "recorded")
        if len({e["occurred_on"] for e in entries}) > 1:
            # r157: several days (a model reading) -- its card offers 「…」.
            self.database.set_conversation_context(
                user_id, self._key(DONE_BATCH_KEY), {"ids": [int(e["id"]) for e in entries]}
            )
        now = today()
        if len(entries) == 1:
            entry = entries[0]
            unknown = not drafts[0].known_category
            day = "" if entry["occurred_on"] == now else f"{day_label(entry['occurred_on'], now)} "
            if entry["kind"] == "income":
                text = f"已記收入：{day}{ledger_cards.entry_text(entry)}"
            else:
                text = f"已記帳：{day}{ledger_cards.entry_text(entry)}"
            if unknown:
                text += "。這筆算哪一類？"
                self._set_pending(user_id, "category", entry["id"])
            await self._reply(user_id, text, self._entry_card(user_id, entry,
                                                              ask_category=unknown),
                              spent=[entry])
            return
        total = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
        listing = "、".join(_what(e) for e in entries)
        text = f"已記 {len(entries)} 筆帳：{listing}"
        if total:
            text += f"，支出共 NT${money(from_minor(total))}"
        await self._reply(user_id, text + "。",
                          self._card(ledger_cards.several_recorded, entries=entries),
                          spent=entries)

    # --- a list by day (r157) -----------------------------------------------------------

    def _batch(self, user_id: str) -> list[Draft] | None:
        state = self.database.get_conversation_context(
            user_id, self._key(BATCH_KEY), max_age_minutes=BATCH_MINUTES
        )
        if not state or not state.get("entries"):
            return None
        try:
            return [_draft(item) for item in state["entries"]]
        except (KeyError, ValueError, ArithmeticError):
            return None

    def _not_yet_recorded(self, user_id: str, drafts: list[Draft]) -> list[Draft]:
        """The entries of a list not already in the ledger (same day, amount
        and item): a list pasted twice is recorded once."""

        first = min(draft.occurred_on for draft in drafts)
        last = max(draft.occurred_on for draft in drafts)
        held = [
            (e["occurred_on"], int(e["amount_minor"]), str(e.get("item") or ""))
            for e in self.database.ledger_entries_between(user_id, first,
                                                          last + timedelta(days=1))
        ]
        left = []
        for draft in drafts:
            key = (draft.occurred_on, draft.amount_minor, draft.item)
            if key in held:
                held.remove(key)
            else:
                left.append(draft)
        return left

    async def _take_batch(self, user_id: str, batch: Batch) -> None:
        if batch.asked:
            await self._record_batch(user_id, list(batch.drafts))
        else:
            await self._offer_batch(user_id, list(batch.drafts))

    async def _offer_batch(self, user_id: str, drafts: list[Draft], *,
                           earlier: bool = False) -> None:
        span = _span(min(d.occurred_on for d in drafts), max(d.occurred_on for d in drafts))
        left = self._not_yet_recorded(user_id, drafts)
        if not left:
            await self._answer(user_id, replace(
                query_from(min(d.occurred_on for d in drafts), max(d.occurred_on for d in drafts),
                           "", today()) or month_query(today().year, today().month, today()),
                view="list"), today())
            return
        self.database.clear_conversation_context(user_id, self._key(LAST_KEY))
        self.database.set_conversation_context(
            user_id, self._key(BATCH_KEY), {"entries": [_payload(d) for d in left]}
        )
        expense = sum(d.amount_minor for d in left if d.kind == "expense")
        days = len({d.occurred_on for d in left})
        lead = "剛剛那段" if earlier else "這段"
        text = f"{lead}有 {days} 天、{len(left)} 筆帳（{span}）"
        if expense:
            text += f"，支出共 NT${money(from_minor(expense))}"
        if len(left) < len(drafts):
            text += f"；另外 {len(drafts) - len(left)} 筆之前已經記過"
        await self._reply(user_id, text + "。要記下嗎？", self._card(
            ledger_cards.batch_offer, entries=[_fields(d) for d in left], earlier=earlier,
        ), "clarifying")

    async def _record_batch(self, user_id: str, drafts: list[Draft]) -> None:
        self.database.clear_conversation_context(user_id, self._key(BATCH_KEY))
        left = self._not_yet_recorded(user_id, drafts)
        if not left:
            first = min(d.occurred_on for d in drafts)
            last = max(d.occurred_on for d in drafts)
            await self._reply(user_id, f"這 {len(drafts)} 筆帳（{_span(first, last)}）"
                              "之前已經記過了。",
                              None)
            return
        if len({d.occurred_on for d in left}) < 2:
            await self._record(user_id, left)
            return
        entries = self._store(user_id, left)
        self._clear_pending(user_id)
        self._remember(user_id, entries[-1]["id"], "recorded")
        self.database.set_conversation_context(
            user_id, self._key(DONE_BATCH_KEY), {"ids": [int(e["id"]) for e in entries]}
        )
        first = min(e["occurred_on"] for e in entries)
        last = max(e["occurred_on"] for e in entries)
        expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
        text = f"已記 {len(entries)} 筆帳（{_span(first, last)}）"
        if expense:
            text += f"，支出共 NT${money(from_minor(expense))}"
        if len(left) < len(drafts):
            text += f"；另外 {len(drafts) - len(left)} 筆之前已經記過，沒有重複記"
        await self._reply(user_id, text + "。",
                          self._card(ledger_cards.several_recorded, entries=entries),
                          spent=entries)

    def _done_batch(self, user_id: str) -> list[dict[str, Any]]:
        state = self.database.get_conversation_context(
            user_id, self._key(DONE_BATCH_KEY), max_age_minutes=24 * 60
        )
        entries = []
        for entry_id in (state or {}).get("ids") or []:
            entry = self.database.get_ledger_entry(user_id, int(entry_id))
            if entry is not None and entry["status"] == "active":
                entries.append(entry)
        return entries

    async def _batch_command(self, user_id: str, match: re.Match[str]) -> bool:
        verb, other = match.group("verb"), match.group("other")
        if verb == "記下" or other == "不用記這些帳":
            drafts = self._batch(user_id)
            if drafts is None:
                await self._reply(user_id, "這段帳已經過了 30 分鐘沒有記，請再傳一次。", None,
                                  "failed")
                return True
            if other:
                self.database.clear_conversation_context(user_id, self._key(BATCH_KEY))
                await self._reply(user_id, f"好，這 {len(drafts)} 筆不記帳。", None, "cancelled")
                return True
            await self._record_batch(user_id, drafts)
            return True
        entries = self._done_batch(user_id)
        if other == "保留這些帳":
            await self._reply(user_id, f"好，這 {len(entries)} 筆帳會保留。" if entries
                              else "好，帳會保留。", None)
            return True
        if not entries:
            await self._reply(user_id, "找不到剛記的那幾筆帳，可能已經刪除了。", None, "failed")
            return True
        if int(match.group("count")) != len(entries):
            # r179: an older card's button; the entries kept are not the ones it showed.
            await self._reply(user_id, "這份清單已經變了，沒有刪除。要刪的話請再說一次。", None,
                              "failed")
            return True
        if verb == "刪除":
            await self._reply(user_id, f"要刪除剛記的 {len(entries)} 筆帳嗎？", self._card(
                ledger_cards.batch_delete_confirm, entries=entries), "clarifying")
            return True
        for entry in entries:
            self.database.set_ledger_entry_status(user_id, int(entry["id"]), "deleted")
        self.database.clear_conversation_context(user_id, self._key(DONE_BATCH_KEY))
        self.database.clear_conversation_context(user_id, self._key(LAST_KEY))
        expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
        await self._reply(user_id, f"好，已刪除這 {len(entries)} 筆帳（支出 NT$"
                          f"{money(from_minor(expense))}）。", None)
        return True

    async def _answer_batch(self, user_id: str, text: str) -> bool:
        """「…」「…」 or 「…」 right after Nota asked about a list."""

        said = text.strip()
        if not (_BATCH_YES_RE.fullmatch(said) or _NO_RE.fullmatch(said)):
            return False
        drafts = self._batch(user_id)
        if drafts is None or not self._last_said_was_ledger(user_id):
            return False
        if _NO_RE.fullmatch(said):
            self.database.clear_conversation_context(user_id, self._key(BATCH_KEY))
            await self._reply(user_id, f"好，這 {len(drafts)} 筆不記帳。", None, "cancelled")
            return True
        await self._record_batch(user_id, drafts)
        return True

    def _wants_earlier_batch(self, user_id: str, text: str, now: date) -> Batch | None:
        """「…」「…
」: no amount of its own, and a list by day among the user's last
        messages (an hour)."""

        if not _RECORD_THAT_RE.search(text) or _HOW_RE.search(text) or has_amount(text):
            return None
        if parse_query(text, now) is not None or not hasattr(self.database,
                                                              "recent_conversation"):
            return None
        turns = self.database.recent_conversation(user_id, 12, max_age_seconds=3600)
        since_reset = getattr(self.processor, "_since_reset", None)
        if callable(since_reset):  # r164: nothing from before 「…」
            turns = since_reset(user_id, turns)
        learned = self._learned(user_id)
        for turn in reversed(turns):
            content = str(turn.get("content") or "")
            if turn.get("role") != "user" or content.strip() == text.strip():
                continue
            batch = parse_batch(content, now, learned)
            if batch is not None:
                return batch
        return None

    # --- how often (r157) -----------------------------------------------------------

    def _tally_query(self, user_id: str, text: str, now: date) -> Query | None:
        """parse_tally's question, when it is about the ledger: 「…」 of a
        word Nota knows as spending or one in the user's entries (not
        「…」)."""

        query = parse_tally(text, now)
        if query is None or query.view != "count" or not query.word:
            return query
        if is_known_item(query.word):
            return query
        word = query.word.lower()
        recent = self.database.ledger_entries_between(user_id, now - timedelta(days=400),
                                                      now + timedelta(days=1))
        return query if any(word in str(e.get("item") or "").lower() for e in recent) else None

    async def _count(self, user_id: str, query: Query, entries: list[dict[str, Any]],
                     now: date) -> None:
        name = query.word or query.subcategory or query.category
        verb = f"{query.verb}了" if query.verb else "記了"
        total = sum(e["amount_minor"] for e in entries)
        if entries:
            days = "、".join(f"{e['occurred_on'].month}/{e['occurred_on'].day}"
                             for e in sorted(entries, key=lambda e: e["occurred_on"])[:8])
            more = "…" if len(entries) > 8 else ""
            text = (f"{query.label}{verb} {len(entries)} 次{name}：{days}{more}，"
                    f"共 NT${money(from_minor(total))}。")
        else:
            text = f"{query.label}沒有記到{name}。"
        details = Query("list", query.start, query.end, query.label, query.category,
                        query.subcategory, query.word, query.month)
        await self._reply(user_id, text, self._card(
            ledger_cards.tally, title=f"{query.label}{name} · {len(entries)} 次",
            meta=f"共 {money(from_minor(total))}", rows=[], entries=entries,
            details_phrase=details_phrase(details, now),
        ))

    async def _most(self, user_id: str, query: Query, entries: list[dict[str, Any]],
                    now: date) -> None:
        counts: dict[str, list[int]] = {}
        names: dict[str, str] = {}
        for entry in entries:
            key = tally_key(str(entry.get("item") or ""))
            if not key:
                continue
            counts.setdefault(key, [0, 0])
            counts[key][0] += 1
            counts[key][1] += int(entry["amount_minor"])
            names.setdefault(key, tally_name(str(entry.get("item") or "")) or key)
        ranked = sorted(counts.items(), key=lambda item: (-item[1][0], -item[1][1]))
        rows = [(names[key], times, minor) for key, (times, minor) in ranked]
        name = query.subcategory or query.category
        verb = query.verb or "買"
        title = f"{query.label}{name}最常{verb}"
        total = sum(e["amount_minor"] for e in entries)
        if rows:
            listing = "、".join(f"{what} {times} 次" for what, times, _ in rows[:3])
            text = (f"{title}：{listing}。{query.label}{name}共 {len(entries)} 筆、"
                    f"NT${money(from_minor(total))}。")
        elif entries:
            text = (f"{query.label}{name}有 {len(entries)} 筆，但都沒有寫品項，"
                    f"看不出最常{verb}什麼。")
        else:
            text = f"{query.label}還沒有{name}的帳。" if name else f"{query.label}還沒有記帳。"
        details = Query("list", query.start, query.end, query.label, query.category,
                        query.subcategory, "", query.month)
        await self._reply(user_id, text, self._card(
            ledger_cards.tally, title=title,
            meta=f"{len(entries)} 筆 · 支出 {money(from_minor(total))}", rows=rows,
            details_phrase=details_phrase(details, now),
        ))

    # --- changing an entry -----------------------------------------------------------

    async def _answer_pending(self, user_id: str, text: str) -> bool:
        pending = self._pending(user_id)
        if not pending:
            return False
        entry = self.database.get_ledger_entry(user_id, int(pending.get("entry_id") or 0))
        action = pending.get("action")
        if entry is None or entry["status"] != "active":
            self._clear_pending(user_id)
            return False
        said = text.strip()
        if action == "delete":
            if _YES_RE.fullmatch(said):
                await self._delete(user_id, entry)
                return True
            if _NO_RE.fullmatch(said):
                self._clear_pending(user_id)
                await self._reply(user_id, f"好，這筆帳會保留：{_what(entry)}。",
                                  self._entry_card(user_id, entry, "已保留"))
                return True
        elif action == "category":
            named = category_named(said)
            if named is not None:
                await self._recategorize(user_id, entry, *named)
                return True
            custom = custom_category(said)
            if custom and len(said) <= 8 and not parse_entries(said, today()):
                await self._recategorize(user_id, entry, entry["kind"], custom, "")
                return True
        elif action == "amount":
            amount = _amount_in(said)
            if amount is not None:
                await self._change(user_id, entry, FollowUp("amount", amount=amount))
                return True
        elif action == "day":
            day, span = find_day(said, today())
            if day is not None and span is not None:
                await self._change(user_id, entry, FollowUp("day", day=day))
                return True
        self._clear_pending(user_id)
        return False

    async def _recategorize(
        self, user_id: str, entry: dict[str, Any], kind: str, category: str, subcategory: str
    ) -> None:
        if category in INCOME_CATEGORIES:
            kind = "income"
        updated = self.database.update_ledger_entry(
            user_id, entry["id"], kind=kind, category=category, subcategory=subcategory
        )
        self._clear_pending(user_id)
        if updated is None:
            await self._reply(user_id, "這筆帳已經刪除了，沒辦法改。", None, "failed")
            return
        keyword = _rule_keyword(updated)
        learned = ""
        if keyword:
            try:
                self.database.upsert_ledger_rule(user_id, keyword, kind, category, subcategory)
                learned = f"以後「{keyword}」也記在{category}。"
            except Exception:
                LOGGER.warning("Could not remember the ledger category", exc_info=True)
        self._remember(user_id, updated["id"])
        await self._reply(
            user_id,
            f"好，已改成{ledger_cards.category_text(updated)}：{_what(updated)}。{learned}",
            self._entry_card(user_id, updated, "已改分類"),
            spent=[updated],
        )

    async def _change(self, user_id: str, entry: dict[str, Any], change: FollowUp) -> None:
        if change.action == "delete":
            await self._delete(user_id, entry)
            return
        if change.action == "category":
            await self._recategorize(user_id, entry, change.kind or entry["kind"],
                                     change.category, change.subcategory)
            return
        self._clear_pending(user_id)
        fields: dict[str, Any] = {}
        if change.action == "amount" and change.amount is not None:
            minor = int((change.amount * 100).to_integral_value())
            if not 0 < minor <= 999_999_999:
                await self._reply(user_id, "這個金額太大了，請再說一次。", None, "failed")
                return
            fields["amount_minor"] = minor
            title = "已改金額"
        elif change.action == "day" and change.day is not None:
            if change.day > today():
                await self._reply(user_id, "記帳只記已經發生的。要記未來的事，可以設提醒。",
                                  None, "failed")
                return
            fields["occurred_on"] = change.day
            title = "已改日期"
        elif change.action == "kind" and change.kind:
            if change.kind == entry["kind"]:
                kind = "收入" if change.kind == "income" else "支出"
                await self._reply(user_id, f"這筆本來就是{kind}：{_what(entry)}。",
                                  self._entry_card(user_id, entry, "這筆帳"))
                return
            fields["kind"] = change.kind
            category, subcategory = classify(str(entry.get("item") or ""), change.kind)
            fields["category"], fields["subcategory"] = category, subcategory
            title = "已改成收入" if change.kind == "income" else "已改成支出"
        else:
            return
        updated = self.database.update_ledger_entry(user_id, entry["id"], **fields)
        if updated is None:
            await self._reply(user_id, "這筆帳已經刪除了，沒辦法改。", None, "failed")
            return
        self._remember(user_id, updated["id"])
        if change.action == "amount":
            text = f"好，已改成 NT${money(from_minor(updated['amount_minor']))}：" \
                   f"{ledger_cards.entry_text(updated)}。"
        elif change.action == "day":
            text = f"好，已改到{day_label(updated['occurred_on'], today())}：{_what(updated)}。"
        else:
            text = f"好，{title}：{ledger_cards.entry_text(updated)}。"
        await self._reply(user_id, text, self._entry_card(user_id, updated, title),
                          spent=[updated])

    async def _ask_delete(self, user_id: str, entry: dict[str, Any]) -> None:
        month = self._month_entries(user_id, entry["occurred_on"])
        after = sum(e["amount_minor"] for e in month if e["kind"] == entry["kind"]
                    and e["category"] == entry["category"]) - entry["amount_minor"]
        self._remember(user_id, entry["id"])
        self._set_pending(user_id, "delete", entry["id"])
        await self._reply(
            user_id,
            f"要刪除這筆帳嗎？{day_label(entry['occurred_on'], today())} {_what(entry)}",
            self._card(ledger_cards.delete_confirm, entry=entry, after_minor=max(0, after),
                       month_label=self._month_label(entry["occurred_on"], today())),
            "clarifying",
        )

    async def _delete(self, user_id: str, entry: dict[str, Any]) -> None:
        self._clear_pending(user_id)
        deleted = self.database.set_ledger_entry_status(user_id, entry["id"], "deleted")
        if deleted is None:
            await self._reply(user_id, f"這筆帳已經刪除了：{_what(entry)}。", None)
            return
        self._remember(user_id, deleted["id"])
        await self._reply(user_id, f"好，已刪除這筆帳：{_what(deleted)}。",
                          self._card(ledger_cards.deleted, entry=deleted))

    # --- budgets (r170) ---------------------------------------------------------------

    def _own_category(self, user_id: str, command: BudgetCommand) -> BudgetCommand:
        """A word that names no default category may name one this chat
        has used (「…」); otherwise it stays unknown, to be asked."""

        word = str(command.said or "").strip().strip("的")
        # A category the chat keeps of its own wins, even where Nota files
        # the word under one of its own (寵物 is 購物's part).
        if not word or (command.category is not None and not command.subcategory):
            return command
        now = today()
        used = {str(e["category"]) for e in self.database.ledger_entries_between(
            user_id, date(now.year - 1, now.month, 1), now + timedelta(days=1))}
        used |= {str(rule["category"]) for rule in self.database.list_ledger_rules(user_id)}
        if word in used:
            return replace(command, category=word, subcategory="")
        return command

    def _budget_from_reading(self, text: str, reading: Any) -> BudgetCommand | None:
        """budget_money as the model read it, held to the words: an amount
        set must be one said, a category one Nota knows (or asked about).
        What the local reading takes, it takes."""

        local = parse_budget(text)
        if local is not None:
            return local
        if not talks_of_spending(text):
            return None
        amount = next((Decimal(str(item.amount)) for item in list(reading.money)
                       if item.amount and item.amount > 0), None)
        if reading.change == "delete":
            action = "clear"
        elif amount is not None:
            if amount not in amounts_said(text):
                return None
            action = "set"
        else:
            action = "show"
        said = str(reading.category or "")
        category, sub = budget_category(said)
        minor = int((amount * 100).to_integral_value()) if action == "set" and amount else 0
        if action == "set" and not 0 < minor <= MAX_BUDGET_MINOR:
            return None
        return BudgetCommand(action, category, said, sub, minor)

    def _spent_this_month(self, user_id: str, category: str) -> int:
        return sum(e["amount_minor"] for e in self._month_entries(user_id, today())
                   if e["kind"] == "expense" and (not category or e["category"] == category))

    @staticmethod
    def _days_left() -> int:
        now = today()
        return (next_month_start(now) - now).days

    def _budget_details(self, category: str) -> str:
        now = today()
        if not category:
            return month_phrase(now, now)
        return details_phrase(replace(month_query(now.year, now.month, now),
                                      category=category), now)

    async def _budget_command(self, user_id: str, command: BudgetCommand) -> None:
        # A budget is not an entry: 「…」 next must not change one.
        self.database.clear_conversation_context(user_id, self._key(LAST_KEY))
        command = self._own_category(user_id, command)
        if command.action == "set":
            await self._set_budget(user_id, command)
        elif command.action == "clear":
            await self._clear_budget(user_id, command)
        else:
            await self._show_budgets(user_id, command)

    async def _set_budget(self, user_id: str, command: BudgetCommand) -> None:
        if command.category is None:
            await self._reply(
                user_id,
                f"「{command.said}」不是記帳的分類，要設哪一類的預算？",
                self._card(ledger_cards.budget_pick, said=command.said,
                           amount_minor=command.amount_minor),
                "clarifying",
            )
            return
        category = command.category
        before = self._budget(user_id, category)
        self.database.set_ledger_budget(user_id, category, command.amount_minor)
        spent = self._spent_this_month(user_id, category)
        name = ledger_cards.budget_name(category)
        notes = []
        if command.subcategory:
            notes.append(f"預算以分類計算：{command.subcategory}算在{category}。")
        if not str(user_id).startswith("U"):
            notes.append("這是這個群組的預算，群組裡記的帳都算在內。")
        amount = money(from_minor(command.amount_minor))
        lead = "好，已把" if before else "好，已設定"
        text = (f"{lead}{name}{'改成' if before else '：'}每月 NT${amount}。"
                f"{ledger_cards.budget_left_words(spent, command.amount_minor, self._days_left())}"
                "。用到 80% 和 100% 時會提醒。")
        await self._reply(user_id, text + "".join(notes), self._card(
            ledger_cards.budget_set, category=category, budget_minor=command.amount_minor,
            spent_minor=spent, days_left=self._days_left(),
            details_phrase=self._budget_details(category), changed=bool(before),
            note="".join(notes),
        ))

    def _budget_rows(self, user_id: str) -> list[tuple[str, int, int]]:
        budgets = self.database.list_ledger_budgets(user_id)
        # The whole month first, then the categories as stored.
        budgets.sort(key=lambda budget: (budget["category"] != "", budget["category"]))
        return [(str(b["category"]), self._spent_this_month(user_id, str(b["category"])),
                 int(b["amount_minor"])) for b in budgets]

    def _budgets_card(self, user_id: str, note: str = "") -> dict[str, Any] | None:
        now = today()
        return self._card(ledger_cards.budgets, rows=self._budget_rows(user_id),
                          days_left=self._days_left(), month_phrase=month_phrase(now, now),
                          note=note)

    async def _show_budgets(self, user_id: str, command: BudgetCommand) -> None:
        rows = self._budget_rows(user_id)
        if command.category:
            row = next((r for r in rows if r[0] == command.category), None)
            name = ledger_cards.budget_name(command.category)
            if row is None:
                text = f"還沒有設定{name}。說「{name} 5000」就能設定。"
            else:
                _, spent, budget = row
                text = (f"{name}每月 NT${money(from_minor(budget))}，本月已花 "
                        f"NT${money(from_minor(spent))}，"
                        f"{ledger_cards.budget_left_words(spent, budget, self._days_left())}。")
        elif rows:
            text = "每月預算：" + "；".join(
                f"{ledger_cards.budget_name(category)} NT${money(from_minor(spent))} / "
                f"NT${money(from_minor(budget))}" for category, spent, budget in rows) + "。"
        else:
            text = "還沒有設定預算。說「餐飲預算 5000」或「每月預算 3 萬」就能設定。"
        await self._reply(user_id, text, self._budgets_card(user_id))

    async def _clear_budget(self, user_id: str, command: BudgetCommand) -> None:
        if command.category is None:
            await self._reply(user_id, f"沒有「{command.said}」這個預算。",
                              self._budgets_card(user_id), "failed")
            return
        name = ledger_cards.budget_name(command.category)
        if self.database.delete_ledger_budget(user_id, command.category):
            text = f"好，已取消{name}，之後不會再提醒。"
        else:
            text = f"沒有設定{name}。"
        await self._reply(user_id, text, self._budgets_card(user_id))

    def _budget_alerts(self, user_id: str,
                       spent: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any] | None]]:
        """The budgets the entries took past 80% or 100% this month, each
        threshold once a month (ledger_budget_alerts) -- both at once are
        both kept and said once. Spending on an earlier month does not."""

        now = today()
        start = now.replace(day=1)
        touched = {str(e["category"]) for e in spent
                   if e.get("kind") == "expense" and e.get("status", "active") == "active"
                   and start <= e["occurred_on"] <= now}
        if not touched or not hasattr(self.database, "list_ledger_budgets"):
            return []
        budgets = {str(b["category"]): int(b["amount_minor"])
                   for b in self.database.list_ledger_budgets(user_id)}
        found: list[tuple[str, dict[str, Any] | None]] = []
        for category in [*(c for c in sorted(touched) if c in budgets),
                         *([""] if "" in budgets else [])]:
            budget = budgets[category]
            used = self._spent_this_month(user_id, category)
            reached = [t for t in ALERT_THRESHOLDS if used * 100 >= budget * t]
            new = [t for t in reached
                   if self.database.record_ledger_budget_alert(user_id, category, start, t)]
            if not new:
                continue
            name = ledger_cards.budget_name(category)
            share = round(used * 100 / budget)
            words = (f"提醒：{name}本月已用 {share}%（NT${money(from_minor(used))} / "
                     f"NT${money(from_minor(budget))}），"
                     f"{ledger_cards.budget_left_words(used, budget, self._days_left())}。")
            found.append((words, self._card(
                ledger_cards.budget_alert, category=category, budget_minor=budget,
                spent_minor=used, days_left=self._days_left(),
                details_phrase=self._budget_details(category),
            )))
        return found

    # --- help and questions ---------------------------------------------------------

    async def _help(self, user_id: str, now: date) -> None:
        self.database.clear_conversation_context(user_id, self._key(LAST_KEY))
        text = (
            "記帳一句話就好：\n・「午餐 120」記一筆支出\n・「昨天加油 1200 刷卡」補記\n"
            "・「薪水 52000」記收入\n・「今天花了多少」「這個月吃飯花多少」查帳\n"
            "・記完說「改成交通」「改成150」「記錯了」就能改或刪"
        )
        await self._reply(user_id, text, self._card(
            ledger_cards.help_card, month_phrase=month_phrase(now, now)
        ))

    async def _answer(self, user_id: str, query: Query, now: date) -> None:
        # A correction after a question has no entry to go to.
        self.database.clear_conversation_context(user_id, self._key(LAST_KEY))
        entries = self.database.ledger_entries_between(user_id, query.start, query.end)
        if query.category or query.word:
            selected = [e for e in entries if _matches(e, query)]
        else:
            selected = entries
        if query.view == "count":
            await self._count(user_id, query, selected, now)
        elif query.view == "most":
            await self._most(user_id, query, selected, now)
        elif query.view == "day":
            await self._day(user_id, query, selected, now)
        elif query.view == "list":
            await self._list(user_id, query, selected, now)
        elif query.view == "category":
            await self._category(user_id, query, entries, selected, now)
        else:
            await self._period(user_id, query, entries, now)

    async def _day(self, user_id: str, query: Query, entries: list[dict[str, Any]],
                   now: date) -> None:
        expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
        if entries:
            text = f"{query.label}花了 NT${money(from_minor(expense))}，共 {len(entries)} 筆。"
        else:
            text = f"{query.label}還沒有記帳。"
        await self._reply(user_id, text, self._card(
            ledger_cards.day, label=query.label, day_value=query.start, entries=entries,
            month_phrase=month_phrase(query.start, now),
        ))

    async def _period(self, user_id: str, query: Query, entries: list[dict[str, Any]],
                      now: date) -> None:
        expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
        income = sum(e["amount_minor"] for e in entries if e["kind"] == "income")
        if entries:
            text = (f"{query.label}支出 NT${money(from_minor(expense))}、收入 "
                    f"NT${money(from_minor(income))}，共 {len(entries)} 筆。")
        else:
            text = f"{query.label}還沒有記帳。"
        last = min(query.end - timedelta(days=1), now)
        span = (f"{query.start.month}/{query.start.day}–{last.month}/{last.day}"
                if last >= query.start else f"{query.start.month}/{query.start.day}")
        previous = ""
        if query.month:
            before = (query.start - timedelta(days=1)).replace(day=1)
            previous = month_phrase(before, now)
        await self._reply(user_id, text, self._card(
            ledger_cards.period, label=query.label, span=span, entries=entries,
            details_phrase=details_phrase(query, now), previous_phrase=previous,
            budget_minor=self._budget(user_id, "") if query.month else None,
        ))

    async def _category(self, user_id: str, query: Query, entries: list[dict[str, Any]],
                        selected: list[dict[str, Any]], now: date) -> None:
        name = query.subcategory or query.category or query.word
        total = sum(e["amount_minor"] for e in selected)
        period_expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
        compare = ""
        weeks: list[tuple[str, int]] = []
        if query.month:
            last = min(query.end - timedelta(days=1), now)
            before_start = (query.start - timedelta(days=1)).replace(day=1)
            before_end = before_start + (last - query.start) + timedelta(days=1)
            before_end = min(before_end, query.start)
            earlier = [e for e in self.database.ledger_entries_between(
                user_id, before_start, before_end) if _matches(e, query)]
            if earlier:
                diff = total - sum(e["amount_minor"] for e in earlier)
                same = "同期" if last < query.end - timedelta(days=1) else ""
                if diff > 0:
                    compare = f"比 {before_start.month} 月{same}多 {money(from_minor(diff))}"
                elif diff < 0:
                    compare = f"比 {before_start.month} 月{same}少 {money(from_minor(-diff))}"
                else:
                    compare = f"和 {before_start.month} 月{same}一樣"
            weeks = _weeks(query.start, last, selected)
        if selected:
            verb = "收入" if all(e["kind"] == "income" for e in selected) else "花了"
            text = (f"{query.label}{name}{verb} NT${money(from_minor(total))}，"
                    f"共 {len(selected)} 筆。")
        else:
            text = f"{query.label}還沒有{name}的帳。"
        await self._reply(user_id, text, self._card(
            ledger_cards.category, label=query.label, name=name, entries=selected,
            period_expense_minor=period_expense, details_phrase=details_phrase(query, now),
            month_phrase=month_phrase(query.start, now), compare=compare, weeks=weeks,
            budget_minor=self._budget(user_id, query.category) if query.month and
            query.category and not query.subcategory else None,
        ))

    async def _list(self, user_id: str, query: Query, entries: list[dict[str, Any]],
                    now: date) -> None:
        name = query.subcategory or query.category or query.word
        title = f"{query.label}{name}明細" if name else f"{query.label}明細"
        expense = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
        if entries:
            text = f"{title}：共 {len(entries)} 筆，支出 NT${money(from_minor(expense))}。"
        else:
            text = f"{query.label}還沒有{name}的帳。" if name else f"{query.label}還沒有記帳。"
        summary = Query("category" if name else "period", query.start, query.end, query.label,
                        query.category, query.subcategory, query.word, query.month)
        await self._reply(user_id, text, self._card(
            ledger_cards.listed, title=title, entries=entries,
            summary_phrase=summary_phrase(summary, now),
        ))


def _amount_in(text: str) -> Decimal | None:
    change = follow_up(text, today())
    if change is not None and change.action == "amount":
        return change.amount
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:元|塊)?\s*", text)
    return Decimal(match.group(1)) if match else None


def _matches(entry: dict[str, Any], query: Query) -> bool:
    if query.word:
        return query.word.lower() in str(entry.get("item") or "").lower()
    if entry["category"] != query.category:
        return False
    return not query.subcategory or entry.get("subcategory") == query.subcategory


def _weeks(start: date, last: date, entries: list[dict[str, Any]]) -> list[tuple[str, int]]:
    """Calendar weeks (Monday first) from `start` to `last`, with what was
    spent in each: 「…」 1,180."""

    weeks: list[tuple[str, int]] = []
    begin = start
    while begin <= last:
        end = min(begin + timedelta(days=6 - begin.weekday()), last)
        minor = sum(e["amount_minor"] for e in entries if begin <= e["occurred_on"] <= end)
        label = f"{begin.month}/{begin.day}" if begin == end else (
            f"{begin.month}/{begin.day}–{end.day}" if begin.month == end.month
            else f"{begin.month}/{begin.day}–{end.month}/{end.day}")
        weeks.append((label, minor))
        begin = end + timedelta(days=1)
    return weeks[-5:]


def month_phrase(day: date, now: date) -> str:
    """What the 「…」 button says: 「…」."""

    query = month_query(day.year, day.month, now)
    return f"看{query.label.replace(' ', '')}帳本"


def _period_words(query: Query, now: date) -> str:
    """The period as a button says it, so it reads back the same way."""

    if query.month:
        return query.label.replace(" ", "")
    if query.end - query.start == timedelta(days=1):
        if query.label in {"今天", "昨天"}:
            return query.label
        return f"{query.start.month}/{query.start.day}"
    if (query.start, query.end) == (date(now.year, 1, 1), date(now.year + 1, 1, 1)):
        return "今年"
    if (query.start, query.end) == (date(now.year - 1, 1, 1), date(now.year, 1, 1)):
        return "去年"
    return query.label.replace(" ", "")


def details_phrase(query: Query, now: date) -> str:
    """「…」「…」「…」."""

    name = query.subcategory or query.category or query.word
    return f"看{_period_words(query, now)}{name}明細"


def summary_phrase(query: Query, now: date) -> str:
    name = query.subcategory or query.category or query.word
    if name:
        return f"看{_period_words(query, now)}{name}"
    if query.month:
        return month_phrase(query.start, now)
    return f"看{_period_words(query, now)}帳本"


# --- reading Gemini's values (r138) --------------------------------------------


def _day_of(value: str) -> date | None:
    try:
        return date.fromisoformat(str(value or "").strip()[:10])
    except ValueError:
        return None


def _change_from(reading: Any, now: date) -> FollowUp | None:
    said = reading.money[0] if reading.money else None
    if reading.change == "delete":
        return FollowUp("delete")
    if reading.change == "amount" and said is not None and said.amount > 0:
        try:
            return FollowUp("amount", amount=Decimal(str(said.amount)).quantize(Decimal("0.01")))
        except (ArithmeticError, ValueError):
            return None
    if reading.change == "category" and reading.category:
        named = category_named(reading.category)
        if named is None:
            return None
        kind, category, subcategory = named
        return FollowUp("category", kind=kind, category=category, subcategory=subcategory)
    if reading.change == "day" and said is not None:
        day = _day_of(said.day)
        return FollowUp("day", day=day) if day is not None else None
    if reading.change == "kind" and said is not None:
        return FollowUp("kind", kind=said.kind)
    return None


def _side_by_side(card: dict[str, Any] | None,
                  more: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """r170: the reply's card and the budget cards, as one message: a
    carousel when there are several."""

    bubbles: list[dict[str, Any]] = []
    for each in [card, *more]:
        if each is None:
            continue
        if each.get("type") == "carousel":
            bubbles.extend(each["contents"])
        else:
            bubbles.append(each)
    if not bubbles:
        return None
    return bubbles[0] if len(bubbles) == 1 else {"type": "carousel", "contents": bubbles}

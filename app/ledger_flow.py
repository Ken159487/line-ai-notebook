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
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from app import ledger_cards
from app.ledger import (
    INCOME_CATEGORIES,
    MAX_ENTRIES,
    Draft,
    FollowUp,
    Learned,
    Query,
    category_named,
    classify,
    custom_category,
    day_label,
    draft_from,
    entry_label,
    find_day,
    follow_up,
    from_minor,
    is_help_request,
    is_known_item,
    ledger_command,
    money,
    month_query,
    next_month_start,
    parse_entries,
    parse_query,
    query_from,
)
from app.ledger_art import ArtLinks, art_dir
from app.reminders import TAIPEI
from app.understanding import period_dates

LOGGER = logging.getLogger(__name__)
INTENT = "ledger"
LAST_KEY = "ledger_last"
PENDING_KEY = "ledger_pending"
LAST_MINUTES = 30
PENDING_MINUTES = 10
_YES_RE = re.compile(r"^(?:好|好的|確定|刪|刪掉|刪除|對|是|嗯|恩|ok|OK|Ok|沒錯|要)[。！!啊喔]*$")
_NO_RE = re.compile(r"^(?:不要|不用|保留|算了|不|先不要|不刪|別刪)[。！!啊喔了]*$")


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
                     status: str = "completed") -> None:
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
        """A ledger card's button: 「…」「…」."""

        parsed = ledger_command(text)
        if parsed is None or not self.available():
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
                              self._entry_card(user_id, restored, "已復原"))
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
                or parse_query(text, now) is not None
                or parse_entries(text, now, self._learned(user_id))
            )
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
            if await self._handle(user_id, text, active_task=active_task):
                return True
            now = today()
            if reading.action == "record_money":
                drafts = self._drafts_from(user_id, reading, now)
                if not drafts:
                    return False
                self._supersede(user_id, active_task)
                await self._record(user_id, drafts)
                return True
            if reading.action == "ask_money":
                dates = period_dates(reading.period) or (
                    month_query(now.year, now.month, now).start,
                    next_month_start(now) - timedelta(days=1),
                )
                query = query_from(dates[0], min(dates[1], now), reading.category, now)
                if query is None:
                    return False
                self._supersede(user_id, active_task)
                await self._answer(user_id, query, now)
                return True
            if reading.action == "change_money":
                last = self._last(user_id)
                change = _change_from(reading, now)
                if last is None or change is None:
                    return False
                entry, how = last
                if change.action == "delete" and how == "viewed":
                    return False
                await self._change(user_id, entry, change)
                return True
        except Exception:
            LOGGER.warning("Ledger reading from Gemini failed; the message goes on",
                           exc_info=True)
        return False

    def _drafts_from(self, user_id: str, reading: Any, now: date) -> list[Draft]:
        learned = self._learned(user_id)
        drafts = []
        for said in list(reading.money)[:MAX_ENTRIES]:
            day = _day_of(said.day) or now
            if day > now or day < now - timedelta(days=366):
                return []
            draft = draft_from(said.item, said.amount, said.kind, day, learned)
            if draft is None:
                return []
            drafts.append(draft)
        return drafts

    async def _handle(self, user_id: str, text: str, *, active_task: Any) -> bool:
        now = today()
        if active_task is None and await self._answer_pending(user_id, text):
            return True
        if active_task is None and self._last_said_was_ledger(user_id):
            change = follow_up(text, now)
            last = self._last(user_id) if change is not None else None
            if change is not None and last is not None:
                entry, how = last
                if change.action != "delete" or how != "viewed":
                    await self._change(user_id, entry, change)
                    return True
        if is_help_request(text):
            await self._help(user_id, now)
            return True
        query = parse_query(text, now)
        if query is not None:
            self._supersede(user_id, active_task)
            await self._answer(user_id, query, now)
            return True
        drafts = parse_entries(text, now, self._learned(user_id))
        if drafts:
            self._supersede(user_id, active_task)
            await self._record(user_id, drafts)
            return True
        return False

    def _supersede(self, user_id: str, active_task: Any) -> None:
        if active_task is not None:
            self.database.finish_assistant_task(int(active_task["id"]), user_id, "superseded")

    # --- recording ----------------------------------------------------------------

    async def _record(self, user_id: str, drafts: list[Draft]) -> None:
        entries = self.database.add_ledger_entries(
            user_id,
            [_fields(draft) for draft in drafts],
            source_line_message_id=self.processor._source_message_id,
            payer_user_id=self._sender(),
        )
        self._clear_pending(user_id)
        self._remember(user_id, entries[-1]["id"], "recorded")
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
                                                              ask_category=unknown))
            return
        total = sum(e["amount_minor"] for e in entries if e["kind"] == "expense")
        listing = "、".join(_what(e) for e in entries)
        text = f"已記 {len(entries)} 筆帳：{listing}"
        if total:
            text += f"，支出共 NT${money(from_minor(total))}"
        await self._reply(user_id, text + "。",
                          self._card(ledger_cards.several_recorded, entries=entries))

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
        await self._reply(user_id, text, self._entry_card(user_id, updated, title))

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
        if query.view == "day":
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

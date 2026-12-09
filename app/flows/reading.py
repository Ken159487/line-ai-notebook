"""Deciding what a message asks for: the local rules first, then the cloud
reading (app.understanding), and the tool proposal both lead to."""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from app import cards, intent_shadow, understanding
from app.dialogue import validate_user_response
from app.flows.calendar_sync import calendar_request_kind
from app.flows.earlier import with_earlier
from app.flows.search import clean_search_query, is_search_request
from app.flows.shared import DELETE_CONFIRMATION_MINUTES, REMINDER_TARGET_TERMS
from app.intent_evidence import (
    asks_for_kept_thing,
    asks_to_hand_over,
    has_explicit_reminder_intent,
    has_transfer_phrasing,
    has_verified_current_turn_evidence,
)
from app.ledger import is_help_request as is_ledger_help_request
from app.models import AssistantCommand
from app.photo_periods import PhotoPeriod, parse_photo_period
from app.policy import DialoguePolicy, explicit_delivery_requested
from app.prompts import PROMPT_VERSION
from app.reminder_repeat import (
    RepeatRequest,
    clock_is_open,
    clock_label,
    clock_of,
    parse_repeat_reminder,
    without_clock,
)
from app.reminders import (
    TAIPEI,
    colloquial_reminder,
    extract_temporal_fragments,
    format_due_at,
    open_day_readings,
    parse_reminder_command,
    resolve_temporal_item,
)
from app.search import content_words
from app.services.ai import AIService

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

# r180: 「…」 was answered 「…」.
_ONLY_AGREES_RE = re.compile(r"(?:好|好的|好啊|沒問題|可以|了解|收到|ok)[。！!～~]*", re.IGNORECASE)
# r179: words that point at what was shown last, and what else a request that
# names nothing is made of (「…」「…」「…」).
_POINTING_RE = re.compile(r"這|那|它|剛剛|剛才|上一|給我")
_NAMES_NOTHING_RE = re.compile(
    r"這|那|它|剛剛|剛才|上一|把|將|再|一次|網站|網頁|[對好啊喔嗯吧呢個的]")
# r142: a model's answer saying it cannot know something, and the live facts
# Nota really cannot look up (prompt rule 3), which stay answered that way.
_DECLINED_RE = re.compile(
    # r145: 「…」 too -- a few words may come between.
    r"無法.{0,4}(?:得知|知道|取得|查到|確定|提供|查詢|產生)|沒辦法.{0,4}(?:知道|得知|查)|無從得知"
    r"|不知道(?:你|您)|不清楚(?:你|您)|沒有(?:你|您)的.{0,8}(?:資料|資訊|紀錄)"
)
_LIVE_FACTS_RE = re.compile(r"天氣|氣溫|下雨|匯率|股價|新聞|路況|塞車|營業|即時|最新")

# A question, as opposed to a statement or a request (「…」, not
# 「…」).
_OWN_QUESTION_RE = re.compile(r"哪|多少|什麼|甚麼|幾|有沒有|是不是|[?？]\s*$|嗎\s*$")

# What the model may say Nota does, when it answers a question itself. r171:
# only what the user does with Nota -- the user (11/29): rules that hold
# anyway (a group's and a private chat's data kept apart, no storage to
# manage) are not to be said; reminders and the ledger were missing.
PUBLIC_CAPABILITY_FACTS = (
    "Nota 能做的事：\n"
    "- 記下文字、照片、檔案與連結，之後用平常的話找回來。\n"
    "- 設提醒、改提醒、取消提醒。\n"
    "- 記帳、查帳、設每月預算。\n"
    "- 回答只根據目前對話與已保存的內容；沒有可靠的依據時要說明原因。"
)
# Shown both as the greeting when a new friend adds the bot and as the
# deterministic answer to a "what can you do" style question -- a canned,
# consistent description instead of letting the model improvise one each
# time. r171: short (the user 11/29: 「…」) -- what one does with
# Nota, one example each; nothing that goes without saying.
FEATURE_INTRODUCTION = (
    "我是 Nota，你的私人記事助理：\n"
    "・傳文字、照片、檔案或連結給我，我會記下來\n"
    "・用平常的話描述，就能找回以前存的東西\n"
    "・設提醒，例如「晚上九點提醒我倒垃圾」\n"
    "・記帳，例如「午餐 120」\n"
    "直接傳訊息給我就可以開始。"
)
UNSURE_REPLY = "我還不確定你想要我做什麼，可以再說明一次嗎？"
# r147: in place of UNSURE_REPLY once the cloud has read the message -- its
# reading could not be carried out, so saying what Nota can do helps more.
CANNOT_REPLY = (
    "這件事我目前沒辦法處理。我可以幫你記下內容、找以前存的東西、設提醒和記帳，"
    "可以換個方式告訴我。"
)
# r147: what a reading was taken as, said back when it could not be done.
READ_AS = {
    "save_note": "記下內容",
    "find_notes": "找以前存的東西",
    "delete_note": "刪除記事",
    "add_reminder": "設提醒",
    "change_reminder": "改提醒",
    "cancel_reminder": "取消提醒",
    "list_reminders": "看提醒清單",
    "record_money": "記帳",
    "ask_money": "查帳",
    "change_money": "改帳",
    "budget_money": "設定或查看預算",
    "browse_photos": "看照片",
    "subscribe_calendar": "使用行事曆",
    "tell_someone": "在群組裡幫你傳話",
    "help": "看 Nota 的使用說明",
}
# r147: the model's own action names are not words for the user (only the
# ones with 「…」: 「…」「…」 can be in a translation).
_ACTION_NAME_RE = re.compile(
    r"(?<![A-Za-z_])(?:"
    + "|".join(sorted((a for a in understanding.ACTIONS if "_" in a), key=len, reverse=True))
    + r")(?![A-Za-z_])"
)
# r156: an answer saying something was done -- the model only answers: on
# 11/27 「…」 was answered 「…
# 」, and nothing had been recorded.
_CLAIMS_DONE_RE = re.compile(
    r"(?:我|已經?|都)(?:有|已經?)?(?:幫你|替你|為你)?"
    r"(?:記下|記好|記錄好|記帳|存好|存起來|保存|設定好|設好|提醒好|刪除|刪掉|整理好|加入)"
)
_OFFER_BEFORE = ("要", "可以", "能", "需", "想", "讓", "會")


def _claims_done(reply: str) -> bool:
    """r156: the reply says something was done -- not an offer or a question
    (「…」「…」)."""

    for found in _CLAIMS_DONE_RE.finditer(reply):
        before = reply[max(0, found.start() - 2) : found.start()]
        after = reply[found.end() : found.end() + 8]
        if any(word in before for word in _OFFER_BEFORE) or re.search(r"[嗎?？]", after):
            continue
        return True
    return False
# r147: 「…」 -- a condition is the model's to read; the
# reminder rule cut it to 「…」 and asked only for the time.
_CONDITION_RE = re.compile(r"如果|要是|假如|假設|萬一|若是|的話")
# r138: small talk answered on the Pi at once (the user: 「…
# 」) -- not worth a wait for any model.
SMALL_TALK_REPLIES = {
    "早安": "早安！",
    "早": "早安！",
    "午安": "午安！",
    "晚安": "晚安，早點休息！",
    "掰掰": "掰掰！",
    "拜拜": "掰掰！",
    "bye": "掰掰！",
    "在嗎": "在喔，需要什麼直接說。",
    "在不在": "在喔，需要什麼直接說。",
    "辛苦了": "不會，有需要再找我！",
}
# r135: said to acknowledge, not to ask for anything.
ACKNOWLEDGEMENT_RE = re.compile(
    r"(?:好|好的|好喔|好哦|好啊|好唷|好滴|收到|了解|瞭解|知道了|謝謝|謝啦|謝謝你|感謝|"
    r"多謝|3Q|3q|thx|thanks|Thanks|ok|OK|Ok|okay|讚|讚讚|👍|🙏|👌|嗯嗯|沒問題)"
    r"[!！~～。.]*"
)
# r138: 「…」「…」 -- a few of them together.
SEVERAL_ACKNOWLEDGEMENTS_RE = re.compile(f"(?:{ACKNOWLEDGEMENT_RE.pattern})+", re.IGNORECASE)
# r133: a question about something saved, said without ？嗎呢什麼 --
# 「…」「…」「…」.
_LOOKUP_CUE_RE = re.compile(
    r"多少|幾號|幾點|在哪|放哪|哪裡|哪一|是哪|^(?:幫我)?(?:找|搜尋|查)|傳.{0,20}給我|給我看|"
    r"之前存的|上次存的|以前存的|之前記的"
)


class ReadingFlow:
    def _locally_decided(
        self,
        text: str,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
    ) -> bool:
        """What the local rules settle without asking any model."""

        if self._understanding_on() and _CONDITION_RE.search(text):
            return False
        return bool(
            DialoguePolicy.is_reaction(text)
            or self._is_schedule_question(text)
            or self._extract_urls(text)
            or self._local_cancel_query(text) is not None
            or self._locally_complete_reminder(text)
            or self._is_reminder_list_request(text)
            or (
                (active_task is not None or reminder_referent is not None)
                and self._is_context_time_reply(text)
            )
            or self._is_bare_hour_reply(text, active_task)
            or self._is_task_answer(text, active_task)
        )

    def _routes_to_cloud(self, event: dict[str, Any], user_id: str, text: str) -> bool:
        """r138: local rules or Gemini, decided as the message arrives. The
        user: 「…
」. True when no local rule below would take it,
        so Gemini is asked at once while the checks run. A wrong guess costs
        no reply: an unneeded reading is dropped, and a message a rule
        claimed but then let go still asks Gemini where the small model was."""

        if not self._understanding_on():
            return False
        try:
            if (
                self._canned_answer(text)
                or event.get("_quoted_note_id") is not None
                or event.get("_quoted_direct_message")
                or calendar_request_kind(text)
                or self._is_habit_message(user_id, text)
                or parse_photo_period(text) is not None
                or parse_repeat_reminder(text) is not None
                or self._confirmed_cancel_note_id(text) is not None
                or self.database.get_pending_cancel(
                    user_id, max_age_minutes=DELETE_CONFIRMATION_MINUTES
                )
                is not None
            ):
                return False
            active_task = self.database.get_active_assistant_task(user_id)
            if (
                (
                    active_task is None
                    and self._pending_clarification(user_id) is None
                    and self._canned_answer(text, small_talk=True)
                )
                or self.ledger.recognizes(user_id, text, active_task=active_task)
                or self._relay_request(text) is not None
                or self._calculate_expression(text) is not None
                or self._confirmed_echoed_reminder(user_id, text)
            ):
                return False
            reminder_referent = self._last_reminder_referent(
                user_id
            ) or self._reminder_target_reference(user_id, text)
            routing_text = self._person_aware_reminder_text(text)
            active_search = self._active_search(user_id)
            if self._locally_decided(routing_text, active_task, reminder_referent):
                return False
            for fast in (self._exact_lookup_proposal, self._local_delivery_proposal):
                if (
                    fast(
                        event,
                        user_id,
                        routing_text,
                        active_task=active_task,
                        reminder_referent=reminder_referent,
                        active_search=active_search,
                    )
                    is not None
                ):
                    return False
        except Exception:
            LOGGER.debug("Upfront routing check failed; left to the local path", exc_info=True)
            return False
        return True

    def _understanding_on(self) -> bool:
        return getattr(
            getattr(self, "settings", None), "understanding_mode", "off"
        ) == "decide" and callable(getattr(self.gemini, "understand_message", None))

    def _cloud_first(self) -> bool:
        """r148: the model reads a message before the rules guess at it."""

        return self._understanding_on() and (
            getattr(self.settings, "routing_mode", "rules_first") == "cloud_first"
        )

    def _settled_locally(self, event: dict[str, Any], user_id: str, text: str) -> bool:
        """r148: what stays with the rules when the model reads first -- the
        state Nota holds (an answer to its own question, a numbered pick, a
        deletion to confirm, a quoted card) and words that mean one thing (a
        sum, a link, a fixed phrase, 「…」「…」). The rules' guesses at the
        rest -- a reminder, a search, a repeat, money -- come after the
        model, for what it could not read. Narrower than _routes_to_cloud."""

        try:
            if (
                self._canned_answer(text)
                or event.get("_quoted_note_id") is not None
                or event.get("_quoted_reminder_id") is not None
                # r176: a LINE reply to anything else is the model's to read,
                # with what it quotes (r173) -- 「…」 quoting Nota's 「…
                # 」 went to the rules and deleted by words (11/29).
                or calendar_request_kind(text)
                or self._is_habit_message(user_id, text)
                or parse_photo_period(text) is not None
                or self._confirmed_cancel_note_id(text) is not None
                or self.database.get_pending_cancel(
                    user_id, max_age_minutes=DELETE_CONFIRMATION_MINUTES
                )
                is not None
                or self._calculate_expression(text) is not None
                or self._extract_urls(text)
                or DialoguePolicy.is_reaction(text)
                or self._confirmed_echoed_reminder(user_id, text)
            ):
                return True
            active_task = self.database.get_active_assistant_task(user_id)
            if (
                active_task is None
                and self._pending_clarification(user_id) is None
                and self._canned_answer(text, small_talk=True)
            ):
                return True
            # r157: a list by day, its answer, 「…」, 「…」「…」.
            if self.ledger.settles(user_id, text, active_task=active_task):
                return True
            reminder_referent = self._last_reminder_referent(
                user_id
            ) or self._reminder_target_reference(user_id, text)
            if (
                (
                    (active_task is not None or reminder_referent is not None)
                    and self._is_context_time_reply(text)
                )
                or self._is_bare_hour_reply(text, active_task)
                or self._is_task_answer(text, active_task)
            ):
                return True
            active_search = self._active_search(user_id) or {}
            candidates = list(active_search.get("candidate_note_ids") or [])
            return bool(
                candidates
                and active_search.get("status") == "ambiguous"
                and self._parse_candidate_choice(text, len(candidates)) is not None
            )
        except Exception:
            LOGGER.debug("Settled-locally check failed; the rules take it", exc_info=True)
            return True

    async def _reading_first(
        self,
        event: dict[str, Any],
        user_id: str,
        message: dict[str, Any],
        text: str,
        prior_context: str,
        source_message_id: str | None,
    ) -> bool:
        """r148: the model's reading, carried out before any rule guesses.
        False leaves the message to the rules -- no reading, or one Nota
        cannot act on -- which then do not ask the model again."""

        reading = await self._take_reading(text, prior_context)
        if reading is None:
            return False
        active_task = self.database.get_active_assistant_task(user_id)
        if await self._act_on_reading(event, user_id, text, reading, active_task):
            return True
        if reading.action not in understanding.COMMAND_INTENTS:
            return False
        reminder_referent = self._last_reminder_referent(
            user_id
        ) or self._reminder_target_reference(user_id, text)
        routing_text = self._person_aware_reminder_text(text)
        await self._carry_out_proposal(
            event=event,
            user_id=user_id,
            message=message,
            text=text,
            routing_text=routing_text,
            prior_context=prior_context,
            source_message_id=source_message_id,
            proposal=self._command_from_reading(
                routing_text, reading, active_task, reminder_referent
            ),
            active_task=active_task,
            reminder_referent=reminder_referent,
            referent=self._current_referent(user_id),
            active_search=self._active_search(user_id),
            understood=True,
        )
        return True

    def _canned_answer(self, text: str, *, small_talk: bool = False) -> str | None:
        """The fixed answers to 「…」 and 「…」 (r133); with
        ``small_talk`` (nothing open that 「…」 could be answering), to
        「…」「…」 too (r138)."""

        answer = self._capability_question_answer(text) or self._public_system_answer(text)
        if answer or not small_talk:
            return answer
        words = "".join(ch for ch in text if unicodedata.category(ch)[0] in "LN").lower()
        if ACKNOWLEDGEMENT_RE.fullmatch(text.strip()) or (
            words and SEVERAL_ACKNOWLEDGEMENTS_RE.fullmatch(words)  # 「…」「…」
        ):
            return "好的！"
        return SMALL_TALK_REPLIES.get(words)

    def _start_early_reading(self, text: str, context: str) -> None:
        try:
            task = asyncio.create_task(self._read_message(text, context), name="understanding")
        except Exception:
            return
        self._early_reading = task
        # Kept until done: an unneeded reading still finishes, so its tokens
        # are counted against the budget.
        if not hasattr(self, "_understanding_tasks"):
            self._understanding_tasks = set()
        self._understanding_tasks.add(task)
        task.add_done_callback(self._understanding_tasks.discard)

    async def _take_reading(
        self, text: str, context: str
    ) -> understanding.Understanding | None:
        """The reading asked for as the message arrived, or -- when a rule
        claimed it and then let it go -- one asked for now. r148: one a
        message; a reading taken first and let go is not asked for again."""

        if getattr(self, "_reading_taken", False):
            reading = getattr(self, "_message_reading", None)
        else:
            task = getattr(self, "_early_reading", None)
            self._early_reading = None
            if task is not None:
                try:
                    reading = await task
                except Exception:
                    return None
            else:
                reading = await self._read_message(text, context)
            # r147: kept for this message even when too unsure to act on --
            # the reply if it ends unsure (_reply_after_reading). Set here,
            # not as the reading arrives: an early one nobody awaited may
            # finish later.
            self._message_reading = reading
            self._reading_taken = True
            self._reading_context = context  # r156: what the model saw before
        return self._handed_over(text, self._lookup_not_saved(
            text, self._own_things_searched(text, reading)))

    @staticmethod
    def _handed_over(
        text: str, reading: understanding.Understanding | None
    ) -> understanding.Understanding | None:
        """r173: a request for the original itself (「…」) is a
        search that hands it over, as before there was a look_up -- a lookup
        only answers in words."""

        if reading is None or reading.action != "look_up" or not asks_to_hand_over(text):
            return reading
        return reading.model_copy(update={"action": "find_notes", "target": text, "reply": "",
                                          "wants_original": True})

    @staticmethod
    def _lookup_not_saved(
        text: str, reading: understanding.Understanding | None
    ) -> understanding.Understanding | None:
        """r145: a request for something saved, read by the model as a new
        note or answered with a question -- Groq saved 「…」「…」
        「…」 as notes and asked 「…」 for its URL.
        Searched first; the search says when nothing is found."""

        if (
            reading is None
            or reading.action not in {"save_note", "clarify"}
            or not asks_for_kept_thing(text)
            # r179: 「…」 alone names nothing to search for; the model asked
            # which one, and was turned into a search for 「…」.
            or (reading.action == "clarify" and not content_words(text))
        ):
            return reading
        return reading.model_copy(update={"action": "find_notes", "target": text, "reply": "",
                                          "wants_original": asks_to_hand_over(text)})

    @staticmethod
    def _own_things_searched(
        text: str, reading: understanding.Understanding | None
    ) -> understanding.Understanding | None:
        """r142: a question about the user's own things that the model says
        it cannot know, or answers with a question back, is a question for
        their notes first -- 「…」 got 「…
」 from Groq once and 「…」 the next time, both
        against rule 2 of the prompt. Several matches are offered as a list
        by the search itself. Live facts (天氣、匯率…) are left as they were."""

        if (
            reading is None
            or "我" not in text
            or _LIVE_FACTS_RE.search(f"{text} {reading.reply}")
        ):
            return reading
        declined = reading.action == "answer" and _DECLINED_RE.search(reading.reply)
        # r180: 「…」 is about what Nota sent, not the user's things.
        asked_back = (reading.action == "clarify" and _OWN_QUESTION_RE.search(text)
                      and "我" in text.replace("給我", ""))
        if not (declined or asked_back):
            return reading
        return reading.model_copy(update={"action": "find_notes", "target": text, "reply": ""})

    async def _read_message(
        self, text: str, context: str, found: str = ""
    ) -> understanding.Understanding | None:
        """r138: Gemini's reading of a message the rules are not sure of
        (app/understanding.py), within the spending budget. None -- off,
        refused or failed -- sends it the old way, as _take_reading does
        with one not sure enough."""

        understand = getattr(self.gemini, "understand_message", None)
        settings = getattr(self, "settings", None)
        if (
            not callable(understand)
            or settings is None
            or getattr(settings, "understanding_mode", "off") != "decide"
        ):
            return None
        try:
            self._reading_budget()
            now = datetime.now(TAIPEI)
            # r158: the summary of what was said before the recent turns;
            # r173: one context for every reading -- that summary, what was
            # looked up lately, then the recent conversation, kept last.
            context = self._model_context(context)
            reading = await understanding.read_within_budget(
                (lambda: understand(text, context, now, found)) if found
                else (lambda: understand(text, context, now)),
                lambda entry: self._record_metric("understanding", entry),
                str(getattr(self, "_source_message_id", "") or "")[-6:] or "-",
                self._understanding_budget,
                now,
                who=str(getattr(self, "_usage_who", "") or ""),
            )
        except Exception:
            LOGGER.warning("Understanding failed; the message goes the old way", exc_info=True)
            return None
        return reading

    def _model_context(self, recent: str) -> str:
        """r173: what every model reading of a message is given: the summary
        of what was said before (r158), what was looked up lately, then the
        recent conversation -- last, so it is what stays when it is long."""

        found = str(getattr(self, "_found_before", "") or "")
        context = f"{found}\n\n{recent}".strip() if found else recent
        return with_earlier(str(getattr(self, "_earlier", "") or ""), context)

    def _reading_budget(self) -> understanding.Budget:
        """The reader's budget for the provider in use (made on first need)."""

        settings = self.settings
        provider = str(getattr(self.gemini, "understanding_provider_name", "gemini"))
        budget = getattr(self, "_understanding_budget", None)
        if budget is None or budget.provider != provider:
            # Groq's free tier costs nothing: only its daily cap counts.
            paid = provider == "gemini"
            budget = self._understanding_budget = understanding.Budget(
                Path(settings.data_dir) / "ai-usage",
                daily_calls=settings.gemini_daily_call_cap,
                monthly_usd=settings.gemini_monthly_budget_usd,
                input_usd_per_mtok=settings.gemini_input_usd_per_mtok if paid else 0.0,
                output_usd_per_mtok=settings.gemini_output_usd_per_mtok if paid else 0.0,
                provider=provider,
            )
        return budget

    async def _show_usage(self, user_id: str) -> None:
        """r161: 「…」 -- how many messages the model read for this chat and
        for everyone, today and this month (item 4 of the open-source
        comparison: n3d1117's /stats). Groq is free; Gemini, when used, shows
        what was spent against its monthly budget."""

        now = datetime.now(TAIPEI)
        usage = self._reading_budget().usage(now, understanding.usage_key(user_id))
        group = not str(user_id).startswith("U")
        who = "這個群組" if group else "這個聊天"
        tokens = usage["chat_tokens"]
        # Whole numbers: a reply's 「…」 is read as a time (validate_user_response).
        amount = f"約 {round(tokens, -2):,} tokens" if tokens >= 1_000 else f"{tokens} tokens"
        since = ""
        if usage["since"]:
            day = usage["since"][5:].replace("-", "/").lstrip("0").replace("/0", "/")
            since = f"（{day} 起分開計算）"
        lines = [
            "用量（模型讀訊息的次數）：",
            f"・{who}：今天 {usage['chat_today']} 次、"
            f"{usage['month']} 月 {usage['chat_month']} 次，{amount}{since}",
            f"・Nota 全部：今天 {usage['all_today']} 次（每天上限 {usage['daily_cap']} 次）、"
            f"{usage['month']} 月 {usage['all_month']} 次",
        ]
        if usage["paid"]:
            lines.append(f"・{usage['month']} 月估計花費約 {round(usage['spent_usd'] * 100)} 美分"
                         f"（上限 {round(usage['monthly_usd'] * 100)} 美分）")
        else:
            lines.append("・用的是 Groq 的免費額度，不會產生費用。")
        lines.append("整理摘要、照片與檔案的分析另外計算，不在這裡。")
        await self._respond(
            user_id, "\n".join(lines), intent="usage", action_status="completed",
            card=cards.usage_card(who=who, usage=usage, amount=amount,
                                  icon_base=self.settings.public_base_url),
        )

    def _reply_after_reading(self) -> str | None:
        """r147: the reply when a message the cloud read ends unsure -- its
        reading could not be carried out (「…」 read as
        tell_someone) or was too unsure to act on. The model's own words
        when they are an answer, a question or a 「…」; what it was read
        as, so a misreading shows; else what Nota can do. None when no
        reading was taken: the old reply stands."""

        reading = getattr(self, "_message_reading", None)
        if reading is None:
            return None
        if reading.action in {"answer", "clarify", "unsupported"}:
            return self._reading_reply(reading.reply) or CANNOT_REPLY
        if reading.action in READ_AS:
            return (
                f"我理解成你要{READ_AS[reading.action]}，但這句話我沒辦法照著完成，"
                "可以換個說法再告訴我一次。"
            )
        return CANNOT_REPLY

    def _reading_reply(self, reply: str) -> str:
        if (
            not (reply or "").strip()
            or _ACTION_NAME_RE.search(reply)
            or _claims_done(reply)
        ):
            # r147: validate_user_response turns nothing into 「…
            # 」 -- an empty answer was sent as that, not the old
            # way; and Groq once told the user to 「…」」.
            return ""
        # r177: the model's decimals stay decimals (「…」, not 「…」),
        # and a short answer is an answer: 「…」「…」「…」
        # had too few Chinese characters and became 「…」.
        # English prose is still not said (r47's leaked reasoning; r133's rule).
        candidate = self._sanitize_internal_response(
            validate_user_response(reply or "", clocks=False))
        return candidate if candidate and not self._looks_like_english_prose(candidate) else ""

    async def _act_on_reading(
        self,
        event: dict[str, Any],
        user_id: str,
        text: str,
        reading: understanding.Understanding,
        active_task: dict[str, Any] | None,
    ) -> bool:
        """r138: carry out a reading that is not one of the commands the
        policy checks (those go on as a proposal). False leaves the message
        to the usual path."""

        action = reading.action
        if action == "list_reminders" and await self._plans_as_read(user_id, text, reading.period):
            return True  # r179: for the days the model read
        if action == "list_notes":
            # r173: the model reads it; the newest notes are listed by the program.
            await self._list_recent_notes(user_id, text)
            return True
        if action == "show_memories":
            # r173: what Nota remembers, as kept -- never the model's own words.
            await self._show_habits(user_id)
            return True
        if action == "look_up":
            if not getattr(getattr(self, "settings", None), "lookups", False):
                return False  # r173: not offered yet; the usual way
            # r173: look things up, read again, answer (app/flows/lookups.py).
            return await self._look_up_and_answer(
                user_id, text, str(getattr(self, "_reading_context", "") or ""), reading)
        if action == "answer":
            reply = self._canned_answer(text) or self._reading_reply(reading.reply)
            if not reply:
                return False
            if _ONLY_AGREES_RE.fullmatch(reply.strip()) and "幫我" in text:
                # Asked to do something, and only agreed to: nothing does it.
                reply = CANNOT_REPLY
            await self._respond(
                user_id, reply, intent="answer_question", action_status="completed", clocks=False
            )
            return True
        if action == "help":
            if is_ledger_help_request(text) and await self.ledger.handle(
                user_id, text, active_task=active_task
            ):
                return True
            await self._respond(
                user_id,
                FEATURE_INTRODUCTION,
                intent="answer_question",
                action_status="completed",
            )
            return True
        if action == "clarify":
            reply = self._reading_reply(reading.reply)
            if not reply:
                return False
            await self._respond(user_id, reply, intent="clarify", action_status="clarifying",
                                clocks=False)
            return True
        if action == "unsupported":
            # r147: what Nota cannot do (訂票、打電話、看天氣才提醒), said
            # plainly with the nearest thing it can -- it had asked 「…
            # 」 as if it could.
            reply = self._reading_reply(reading.reply) or CANNOT_REPLY
            await self._respond(
                user_id, reply, intent="unsupported", action_status="unsupported", clocks=False
            )
            return True
        if action in understanding.MONEY_ACTIONS:
            return await self.ledger.handle_reading(user_id, text, reading, active_task=active_task)
        if action == "browse_photos":
            dates = understanding.period_dates(reading.period)
            if dates is None:
                return False
            first, last = dates
            start = datetime(first.year, first.month, first.day, tzinfo=TAIPEI)
            end = datetime(last.year, last.month, last.day, tzinfo=TAIPEI) + timedelta(days=1)
            label = (
                f"{first.month}/{first.day}"
                if first == last
                else f"{first.month}/{first.day}–{last.month}/{last.day}"
            )
            await self._photo_period(user_id, PhotoPeriod(label, start, end), text)
            return True
        if action == "subscribe_calendar":
            # r139: the reading may name the reminder (target) and whether it
            # comes out of the calendar (change=delete).
            await self._calendar_by_words(
                event, user_id, text, remove=reading.change == "delete", named=reading.target
            )
            return True
        if action == "tell_someone":
            relay = self._relay_request(text)
            if relay is None:
                return False
            await self._answer_relay(user_id, relay)
            return True
        if action == "add_reminder" and reading.repeat.strip():
            # r140: the reader saw a repeat (「…」) the rules did not; it
            # used to become a one-off.
            request = self._repeat_from_reading(text, reading)
            if request is not None:
                await self._repeat_reminder(user_id, event.get("message") or {}, text, request)
                return True
        return False

    def _clock_borrowed(self, when: str) -> bool:
        """r156: whether the model's clock for this message is a clock said
        in the conversation it saw (_reading_context), line by line."""

        moment = understanding.when_value(when)
        if not isinstance(moment, datetime):
            return False
        context = str(getattr(self, "_reading_context", "") or "")
        return any(
            clock_of(line) == (moment.hour, moment.minute)
            for line in context.splitlines()
            if line.strip()
        )

    def _two_readings(self, what: str, rules: str, model: str, then: str) -> None:
        """r149: the model and Nota's own reader took different values from
        the same words, so one of them is wrong. It is written down (the
        message id and the two values, never the text) to be fixed, where it
        used to be settled for the rules without a trace -- the way
        「…」 became 17:00."""

        self._record_metric(
            "disagreement",
            {
                "message": str(getattr(self, "_source_message_id", "") or "")[-6:] or "-",
                "what": what,
                "rules": rules,
                "model": model,
                "then": then,
            },
        )

    def _settle_two_times(
        self, intent: str, words: str, model_when: str, *, open_clock: bool
    ) -> str:
        """r149: the time for a reading, given the one Nota's own reader took
        from the words. Where the words leave the part of the day open
        (「…」) and the model read the other half of the day for a new
        reminder, neither is picked: '' leaves the time to ask, with both on
        the question (_time_choices). Groq read 「…」 at 15:20 as tomorrow
        morning; the words alone cannot say which. Any other difference keeps
        the words, as before -- the model has read 「…」 as morning and
        「…」 as a Wednesday -- and is written down either way."""

        moment = understanding.when_value(model_when)
        if not isinstance(moment, datetime):
            return words
        model = f"{moment:%Y-%m-%dT%H:%M}"
        if model == words:
            return words
        now = datetime.now(TAIPEI)
        half_a_day = abs(moment - datetime.fromisoformat(words)) == timedelta(hours=12)
        if not (
            intent == "create_reminder"
            and open_clock
            and half_a_day
            and understanding.time_phrase(model, now)
        ):
            self._two_readings("time", words, model, "rules")
            return words
        self._two_readings("time", words, model, "asked")
        self._time_choices = [
            format_due_at(datetime.fromisoformat(value).replace(tzinfo=TAIPEI), now=now)
            for value in sorted({words, model})
        ]
        return ""

    def _settled(self, phrase: str) -> str:
        """r151: the time of a reading as the reminder path gets it
        (「…」), kept so that path does not take it for words that
        leave the half of the day open -- it is already the answer."""

        self._settled_time = phrase
        return phrase

    def _repeat_from_reading(
        self, text: str, reading: understanding.Understanding
    ) -> RepeatRequest | None:
        """r140: the reading's repeat, time and content said back the way the
        rules read a series -- 「…」. The clock in
        the user's own words wins over the reader's; r149: where the words
        leave the part of the day open and the reader took the other half,
        both are offered when the time is asked (_settle_two_times). The
        repeat words lose any clock in them (「…」 became 9:09),
        and a content the reader left empty is the words' own."""

        words = without_clock(re.sub(r"\s+", "", reading.repeat))
        if not words.startswith(("每", "平日", "週末", "周末", "工作日", "天天")):
            words = f"每{words}"
        clock = clock_of(text)
        read_clock = None
        if "T" in reading.when:
            try:
                moment = datetime.fromisoformat(reading.when)
            except ValueError:
                moment = None
            if moment is not None:
                read_clock = (moment.hour, moment.minute)
        values: tuple[str, str] | None = None
        choices: list[str] = []
        if clock is not None and read_clock is not None and clock != read_clock:
            values = (f"{clock[0]:02d}:{clock[1]:02d}", f"{read_clock[0]:02d}:{read_clock[1]:02d}")
            if (
                clock_is_open(text)
                and clock[1] == read_clock[1]
                and abs(clock[0] - read_clock[0]) == 12
            ):
                choices = [clock_label(*pair) for pair in sorted({clock, read_clock})]
                clock = None
        elif clock is None:
            clock = read_clock
        time_words = f"{clock[0]}點{clock[1]}分" if clock else ""
        now = datetime.now(TAIPEI)
        content = re.sub(r"\s+", " ", reading.content).strip()
        if not content:
            said = parse_repeat_reminder(text, now)
            content = said.content if said is not None else ""
        request = parse_repeat_reminder(f"{words}{time_words}提醒我{content}", now)
        if request is None or not (
            request.rule or request.draft or request.every or request.missing == "unsupported"
        ):
            return None
        if values is not None:
            asked = bool(choices) and request.missing == "time"
            self._two_readings("clock", *values, "asked" if asked else "rules")
            if asked:
                self._time_choices = choices
        return request

    @staticmethod
    def _as_read(
        proposal: AssistantCommand, referent: dict[str, Any] | None
    ) -> AssistantCommand:
        """r179: the model's reading, carried out as it was read. It went
        through _normalize_dialogue_proposal, the word rules made for the
        small model before it, and they read the words again: 「…
」 holds 「…」, so the note just turned down was
        the answer. One thing only the program knows stays: a search that
        names nothing (「…」) is for what was shown last."""

        if (
            proposal.intent == "search"
            and proposal.relation == "new_command"
            and referent is not None
            and not _NAMES_NOTHING_RE.sub("", content_words(proposal.query))
            and (proposal.wants_delivery or _POINTING_RE.search(proposal.query))
        ):
            return proposal.model_copy(
                update={"relation": "refer_back", "target_reference": "last_artifact"}
            )
        return proposal

    def _command_from_reading(
        self,
        text: str,
        reading: understanding.Understanding,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
    ) -> AssistantCommand:
        """r138: a reading as the proposal the policy and handlers take. The
        time goes as words Nota's own reminder reader is sure of
        (「…」), so the checked path still sets the reminder."""

        intent = understanding.COMMAND_INTENTS[reading.action]
        relation = "new_command"
        if (
            active_task is not None
            and intent == "create_reminder"
            and str(active_task.get("task_type") or "") == "create_reminder"
        ):
            relation = "slot_answer"
        elif (
            reminder_referent is not None
            and intent in {"update_reminder", "cancel_reminder"}
            and not reading.target
        ):
            relation = "refer_back"
        target = reading.target.strip()
        when = reading.when
        date_text = period_text = clock_text = ""
        if intent in {"create_reminder", "update_reminder"}:
            # A time Nota's own reader finds in the words wins: Groq's 120b
            # read 「…」 at 15:20 as tomorrow 9:30, where
            # the rule is the nearest one ahead (21:30).
            said = text
            local = parse_reminder_command(said)
            if local.due_at is None and not has_explicit_reminder_intent(text):
                # r140: 「…」 alone has no 提醒 for the rules to
                # read, and Groq counted it to Wednesday 10/21; the same
                # words as a request are read exactly.
                said = f"{text}提醒我"
                local = parse_reminder_command(said)
            own = extract_temporal_fragments(said)
            if (
                intent == "create_reminder"
                and own.date_text
                and own.clock_text
                and open_day_readings(said)
            ):
                # r151: a named day and an hour, not which half of the day
                # (「…」): whatever the model took, the user is asked.
                # The day and the clock go in the user's own words, so the
                # reminder path sees they are open (_open_halves).
                when, date_text = "", own.date_text
                clock_text = f"{own.clock_text}前" if local.deadline else own.clock_text
            elif local.due_at is not None:
                when = self._settle_two_times(
                    intent,
                    f"{local.due_at.astimezone(TAIPEI):%Y-%m-%dT%H:%M}",
                    when,
                    open_clock=local.ambiguous_period,
                )
            elif (
                intent == "create_reminder"
                and not own.clock_text
                and not own.relative_text
                and clock_of(said) is None
                and self._clock_borrowed(when)
            ):
                # r156: the words name no time, and the model's clock is one
                # from the conversation before: 「…」 was
                # set for 下午 3:00, the clock of the message before. The day
                # the user said goes on (早上／晚上 stay in their words); the
                # time is asked. A clock the model read from the words
                # themselves stays (「…」, r151).
                when, date_text = "", own.date_text
                period_text = own.period_text
        if intent == "update_reminder":
            # r142: a new clock with no day (「…」) goes on the
            # reminder's own day, nearest its old time -- the r133 rule the
            # local path keeps. Worked out from now, a reminder at 20:00
            # moved to 7 the next morning. The words go as they were said.
            pieces = extract_temporal_fragments(text)
            if pieces.clock_text and not pieces.date_text and not pieces.relative_text:
                when, period_text, clock_text = "", pieces.period_text, pieces.clock_text
        return AssistantCommand(
            intent=intent,  # type: ignore[arg-type]
            content=(reading.content or (text if intent == "save" else "")).strip(),
            query=target or (text if intent in {"search", "cancel_item"} else ""),
            time_text=self._settled(understanding.time_phrase(when, datetime.now(TAIPEI))),
            date_text=date_text,
            period_text=period_text,
            clock_text=clock_text,
            wants_delivery=reading.wants_original,
            output_mode="send_original" if reading.wants_original else "text_only",
            relation=relation,  # type: ignore[arg-type]
            evidence_spans=[text],
            confidence=1.0,
        )

    def _start_intent_shadow(self, text: str) -> asyncio.Task[Any] | None:
        """r101: guess the intent locally, alongside the remote call, only to
        log it next to the remote answer. Local embeddings only -- never a
        remote embedding call for this."""

        embed = getattr(self.gemini, "embed_query", None)
        if getattr(self.gemini, "embedding_provider", "") != "local" or not callable(embed):
            return None
        # r183: only with e5 (~0.25 s a query). With Qwen3 (~1 s) it could
        # never answer inside its 0.5 s wait, yet each message's call -- and
        # the 58 examples after a restart -- would still hold the one model
        # and queue the real search behind it.
        identity = getattr(self.gemini, "embedding_identity", None)
        if identity and not str(identity[1]).startswith("multilingual-e5"):
            return None
        try:
            return asyncio.create_task(
                intent_shadow.classify(embed, text), name="intent-shadow"
            )
        except Exception:
            return None

    async def _log_intent_shadow(
        self,
        shadow: asyncio.Task[Any] | None,
        proposal: AssistantCommand | None,
    ) -> None:
        if shadow is None:
            return
        try:
            # The remote call takes seconds; the local guess ~0.2s. Never
            # hold the reply for it.
            result = await asyncio.wait_for(shadow, timeout=0.5)
        except Exception:
            shadow.cancel()
            return
        if result is None:
            return
        label, share, similarity = result
        remote = intent_shadow.REMOTE_TO_COARSE.get(proposal.intent if proposal else "", "none")
        message_id = (getattr(self, "_source_message_id", None) or "")[-6:] or "-"
        LOGGER.info(
            "intent_shadow message=%s local=%s share=%.2f sim=%.2f remote=%s agree=%s",
            message_id,
            label,
            share,
            similarity,
            remote,
            "yes" if label == remote else "no",
        )
        self._record_metric(
            "intent_shadow",
            {
                "message": message_id,
                "local": label,
                "share": round(share, 2),
                "sim": round(similarity, 2),
                "remote": remote,
                "agree": label == remote,
            },
        )

    async def _propose_dialogue(
        self,
        text: str,
        prior_context: str,
        *,
        active_task: dict[str, Any] | None = None,
        reminder_referent: dict[str, Any] | None = None,
        active_search: dict[str, Any] | None = None,
    ) -> AssistantCommand:
        if self._locally_decided(text, active_task, reminder_referent):
            seed = AssistantCommand(
                intent="chat" if DialoguePolicy.is_reaction(text) else "unknown",
                relation=(
                    "reaction" if DialoguePolicy.is_reaction(text) else "new_command"
                ),
                evidence_spans=[text],
                confidence=0.95,
            )
            if (
                active_search is not None
                and not DialoguePolicy.is_reaction(text)
                and not DialoguePolicy.has_explicit_save_intent(text)
                and not DialoguePolicy.is_information_question(text)
            ):
                seed = seed.model_copy(update={"relation": "continuation"})
            return self._normalize_dialogue_proposal(
                text,
                seed,
                active_task,
                reminder_referent,
                active_search=active_search,
            )

        proposal: AssistantCommand | None = None
        shadow = self._start_intent_shadow(text)
        if hasattr(self.gemini, "interpret_command"):
            try:
                proposal = await self.gemini.interpret_command(text, prior_context)
            except Exception:
                LOGGER.exception("Dialogue proposal failed")
        await self._log_intent_shadow(shadow, proposal)

        # Compatibility path for test doubles and a bounded safe fallback. The
        # production AIService always implements interpret_command.
        if (
            proposal is None
            and not isinstance(self.gemini, AIService)
            and hasattr(self.gemini, "understand_text")
        ):
            try:
                legacy = await self.gemini.understand_text(text, prior_context)
            except Exception:
                LOGGER.exception("Legacy dialogue proposal failed")
            else:
                intent = {
                    "save": "save",
                    "search": "search",
                    "cancel": "cancel_item",
                }.get(legacy.intent, "unknown")
                proposal = AssistantCommand(
                    intent=intent,
                    content=text if intent == "save" else "",
                    query=legacy.query,
                    target_kind=legacy.target_kind,
                    wants_delivery=legacy.wants_delivery,
                    output_mode=(
                        "send_original"
                        if legacy.wants_delivery and explicit_delivery_requested(text)
                        else "text_only"
                    ),
                    evidence_spans=[text],
                    relation="new_command",
                    confidence=0.80,
                )

        if proposal is None:
            if DialoguePolicy.is_reaction(text):
                proposal = AssistantCommand(
                    intent="chat",
                    relation="reaction",
                    evidence_spans=[text],
                    confidence=1.0,
                )
            elif ACKNOWLEDGEMENT_RE.fullmatch(text.strip()):
                # r135: 「…」「…」 were saved as notes when the model gave nothing.
                proposal = AssistantCommand(
                    intent="chat",
                    evidence_spans=[text],
                    relation="new_command",
                    confidence=1.0,
                )
            elif self._capability_question_answer(text) is not None:
                # r133: 「…」「…」 are answered, not searched or saved.
                proposal = AssistantCommand(
                    intent="chat",
                    evidence_spans=[text],
                    relation="new_command",
                    confidence=1.0,
                )
            elif DialoguePolicy.has_explicit_save_intent(text):
                proposal = AssistantCommand(
                    intent="save",
                    content=DialoguePolicy.saved_words(text),
                    evidence_spans=[text],
                    relation="new_command",
                    confidence=0.70,
                )
            elif any(
                marker in text
                for marker in ("?", "？", "嗎", "呢", "什麼", "為什麼")
            ) or _LOOKUP_CUE_RE.search(text):
                # r133: the policy tries one search for these before asking.
                proposal = AssistantCommand(
                    intent="clarify",
                    evidence_spans=[text],
                    ambiguity_reason="無法可靠判斷這個問題是否在詢問已保存資料",
                    relation="new_command",
                    confidence=0.30,
                )
            else:
                proposal = AssistantCommand(
                    intent="save",
                    content=text,
                    evidence_spans=[text],
                    confidence=0.70,
                )
        return self._normalize_dialogue_proposal(
            text,
            proposal,
            active_task,
            reminder_referent,
            active_search=active_search,
        )

    @classmethod
    def _normalize_dialogue_proposal(
        cls,
        text: str,
        proposal: AssistantCommand,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
        artifact_referent: dict[str, Any] | None = None,
        active_search: dict[str, Any] | None = None,
    ) -> AssistantCommand:
        """Apply deterministic invariants to one model proposal.

        This is not a second free-form router: it only corrects domains that can
        be proven from explicit syntax or an active structured task.
        """
        normalized = text.strip()
        evidence = [normalized] if normalized else []
        # r133: a 「…」 question the model was unsure of (or
        # took for a note) is answered with the introduction -- not searched
        # for, not saved.
        if (
            active_task is None
            and proposal.intent in {"clarify", "unknown", "save"}
            and not DialoguePolicy.has_explicit_save_intent(normalized)
            and cls._capability_question_answer(normalized) is not None
        ):
            return proposal.model_copy(
                update={
                    "intent": "chat",
                    "relation": "new_command",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )
        actionable_intents = {
            "search",
            "cancel_item",
            "create_reminder",
            "update_reminder",
            "cancel_reminder",
        }
        # A message with its own transfer-verb + target + named object
        # (「…」) is a complete, self-contained command. It must
        # not be treated as needing an already-established referent just
        # because the model classified it as some referent-dependent
        # relation instead of new_command — that misclassification alone is
        # enough to make DialoguePolicy.validate() reject an otherwise
        # perfectly clear request for lacking a referent, independent of
        # whether evidence_spans happened to verbatim-quote the text (so
        # this must run before, not inside, the evidence-gate fallback
        # below). Deliberately checks every relation except "new_command"
        # itself (not an enumerated allowlist of ones seen so far) — this
        # was originally scoped to just {refer_back, correction,
        # slot_answer} after r19's diagnosis, but a later, real
        # 2026-08-17 production case had the model call the exact same
        # kind of message "continuation" instead, which that allowlist
        # didn't cover and so wasn't corrected. The message's own
        # self-contained transfer phrasing is what actually proves this is
        # a new command; which specific wrong label the model happened to
        # attach isn't load-bearing, so nothing here should enumerate
        # labels one at a time as each new one turns up. "reaction" is
        # excluded because it is a distinct, legitimate category (a bare
        # acknowledgement like "…") that has_transfer_phrasing should
        # never actually match anyway. Only applies with no active search
        # to merge against — that merge already normalizes relation (and
        # floors confidence) on its own.
        if (
            proposal.intent == "search"
            and active_search is None
            and proposal.relation != "reaction"
            and has_transfer_phrasing(normalized)
        ):
            # AssistantCommand.confidence has no prompt description telling
            # the model what to put there (unlike every other field on this
            # model), so it is unprompted and routinely comes back as its
            # Pydantic default of 0.0 even for a proposal that is otherwise
            # entirely correct. DialoguePolicy.validate() separately rejects
            # anything under 0.45 as "proposal_confidence_too_low" — a real
            # 2026-08-17 production case had every field right (intent,
            # relation now corrected above, evidence_spans, target_reference
            # naming the exact file) yet confidence=0.0 sank it anyway.
            # Every other deterministic correction in this function already
            # floors confidence when it overrides the model's own guess with
            # a trusted structural signal; this one must too, or fixing
            # `relation` here just relocates the same rejection one gate
            # downstream instead of actually fixing it.
            #
            # The floor applies even when the model already returned
            # relation="new_command" on its own (nothing to correct there):
            # a same-night 2026-08-17 production case sent the identical
            # message text twice and got confidence=0.95 once and 0.0 the
            # other time with relation="new_command" both times — the
            # model's self-reported confidence is unreliable on its own
            # merits, independent of whether relation needed fixing, so the
            # structural evidence (has_transfer_phrasing) must floor it
            # either way rather than only when riding along with a relation
            # correction.
            updates: dict[str, Any] = {"confidence": max(proposal.confidence, 0.95)}
            if proposal.relation != "new_command":
                updates["relation"] = "new_command"
            proposal = proposal.model_copy(update=updates)
        if (
            proposal.intent in actionable_intents
            and not has_verified_current_turn_evidence(text, proposal.evidence_spans)
            # r134: 「…」 is one character, too short to count as evidence,
            # yet all there is to say to 「…」.
            and not cls._is_bare_hour_reply(normalized, active_task)
        ):
            # The model's own quoted evidence did not literally match the
            # current message. That usually means it resolved a short
            # reference (「…」naming a document by its own
            # title, or「…」bare-naming one of several candidates
            # just offered) against conversation context instead of quoting
            # the raw text — not that it fabricated the request. Two narrow,
            # purely structural signals are trusted as a fallback rather
            # than discarding an otherwise-correct proposal outright:
            #   - the current message itself uses unambiguous transfer-verb
            #     + target phrasing, regardless of whether a generic
            #     media-type noun also follows it;
            #   - the assistant just asked a clarifying/disambiguation
            #     question (an active search is awaiting an answer), so any
            #     substantive reply is presumptively an attempt to answer
            #     it, scoped the same way group_context.CONTINUATION_ACKS
            #     is scoped to an active dialogue window.
            trusts_current_text = bool(normalized) and proposal.intent == "search" and (
                has_transfer_phrasing(normalized)
                or (
                    active_search is not None
                    and active_search.get("status") in {"ambiguous", "awaiting_refinement"}
                )
            )
            if trusts_current_text:
                # DialoguePolicy.validate() separately requires a non-empty
                # query for a search proposal; the model may have left it
                # blank for the same reason its evidence_spans didn't quote
                # verbatim (uncertain about resolving the reference). The
                # raw message is a safe fallback query — SearchService's own
                # boilerplate-stripping already handles a full sentence.
                proposal = proposal.model_copy(
                    update={
                        "evidence_spans": [normalized],
                        "query": proposal.query.strip() or normalized,
                    }
                )
            else:
                return proposal.model_copy(
                    update={
                        "intent": "clarify",
                        "relation": "new_command",
                        "wants_delivery": False,
                        "output_mode": "text_only",
                        "target_reference": "",
                        "evidence_spans": [],
                        "ambiguity_reason": "目前訊息沒有可核對的動作依據。",
                    }
                )


        reminder = parse_reminder_command(normalized)
        # r119: the time as the parser read it (「…」 is 「…」),
        # and a deadline keeps its 「…」 for the reminder made from this.
        fragments = extract_temporal_fragments(colloquial_reminder(normalized))
        time_text = " ".join(
            part
            for part in (
                fragments.date_text,
                fragments.period_text,
                fragments.clock_text,
                fragments.relative_text,
            )
            if part
        )
        if reminder.deadline and time_text:
            time_text = f"{time_text}前"

        if cls._is_schedule_question(normalized):
            return cls._schedule_question_proposal(
                evidence=evidence, normalized=normalized, proposal=proposal
            )

        # A complete command in the current turn always outranks an unfinished
        # task from an older turn.  This prevents a search containing words such
        # as 「…」or a time description from being consumed as a reminder slot.
        if active_task is not None and cls._is_active_task_cancel(normalized):
            slots = dict(active_task.get("slots") or {})
            return proposal.model_copy(
                update={
                    "intent": "cancel_reminder",
                    "content": str(slots.get("content") or ""),
                    "query": str(slots.get("content") or ""),
                    "target_kind": "reminder",
                    "relation": "continuation",
                    "target_reference": "active_task",
                    "evidence_spans": evidence,
                    "confidence": 1.0,
                }
            )

        if (
            active_task is not None
            and (
                cls._is_context_time_reply(normalized)
                or cls._is_bare_hour_reply(normalized, active_task)
            )
            and not has_explicit_reminder_intent(normalized)
        ):
            return cls._time_answer_proposal(
                active_task=active_task, evidence=evidence, normalized=normalized,
                proposal=proposal, time_text=time_text
            )

        # r133: Nota asked 「…」 (the time is known) and this is
        # the answer -- taken as it is, not left to the model, which may not
        # place it (「…」).
        if (
            active_task is not None
            and active_task.get("task_type") == "create_reminder"
            and list(active_task.get("missing_slots") or []) == ["content"]
            and cls._is_context_content_reply(normalized)
        ):
            # r140: only the content; a time the model carried over from
            # earlier turns (「…」) is not in these words, and
            # failed the grounding check -- the user was asked again.
            return proposal.model_copy(
                update={
                    "intent": "create_reminder",
                    "relation": "slot_answer",
                    "content": normalized,
                    "time_text": "",
                    "date_text": "",
                    "period_text": "",
                    "clock_text": "",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        # r156: the reminder being asked about, said again corrected
        # (「…」 after 「…」): to that reminder.
        if (
            active_task is not None
            and active_task.get("task_type") == "create_reminder"
            and "due_at" in list(active_task.get("missing_slots") or [])
            and cls._restated_content(dict(active_task.get("slots") or {}), normalized)
        ):
            return proposal.model_copy(
                update={
                    "intent": "create_reminder",
                    "relation": "slot_answer",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        # r140: the days, answering 「…」 (「…」「…」).
        if cls._is_days_reply(normalized, active_task):
            return proposal.model_copy(
                update={
                    "intent": "create_reminder",
                    "relation": "slot_answer",
                    "content": "",
                    "query": "",
                    "time_text": "",
                    "date_text": "",
                    "period_text": "",
                    "clock_text": "",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        if (
            reminder_referent is not None
            and cls._is_context_time_reply(normalized)
            and not has_explicit_reminder_intent(normalized)
        ):
            return proposal.model_copy(
                update={
                    "intent": "update_reminder",
                    "relation": "correction",
                    "time_text": time_text or normalized,
                    "target_reference": "last_reminder",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        reminder_intents = {
            "set": "create_reminder",
            "reschedule": "update_reminder",
            "cancel": "cancel_reminder",
            "list": "list_reminders",
        }
        if (
            reminder.action in reminder_intents
            and cls._reminder_parser_is_authoritative(normalized, reminder)
        ):
            return cls._reminder_parse_proposal(
                evidence=evidence, fragments=fragments, normalized=normalized, proposal=proposal,
                reminder=reminder, reminder_intents=reminder_intents, time_text=time_text
            )

        cancel_query = cls._local_cancel_query(normalized)
        if cancel_query is not None:
            return cls._cancel_proposal(
                cancel_query=cancel_query, evidence=evidence, normalized=normalized,
                proposal=proposal, reminder_referent=reminder_referent
            )

        urls = cls._extract_urls(normalized)
        if (
            urls
            and not is_search_request(normalized)
            and proposal.intent not in {"chat", "answer_question"}
            and not DialoguePolicy.is_information_question(normalized)
        ):
            return proposal.model_copy(
                update={
                    "intent": "save",
                    "content": normalized,
                    "query": "",
                    "target_kind": "link",
                    "relation": "new_command",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        proximal_reference = any(
            term in normalized
            for term in (
                "剛才",
                "剛剛",
                "前面",
                "那個",
                "這個",
                "這張",
                "這份",
                "它",
                "其中",
            )
        )
        historical_search = any(
            term in normalized for term in ("以前", "之前", "上次", "曾經")
        )
        # A model may call any historical request a reference.  Only explicit
        # proximal words (剛才、這張、它...) may bypass retrieval and point to
        # the typed last-artifact reference.  「…」always means a new
        # historical search across the user's own data.
        refers_back = bool(proximal_reference and not historical_search)

        referent_kind = cls._referent_kind(artifact_referent)
        # A remembered last artifact must not swallow every later delivery
        # request that merely shares the same generic 「…」+ media-noun
        # grammar. 「…」and 「…
        # 」both satisfy that grammar yet each describes its own new
        # subject; without the same proximal/historical gate the later
        # branches already apply, this shortcut kept re-delivering whatever
        # was last sent instead of running a new search. A bare「…」has
        # no subject of its own to search for, so it still needs to fall
        # back to the referent — that case is detected generically (not by
        # naming any content) as "nothing but filler words remains" via the
        # same signal extraction used for conversation-history matching.
        has_own_search_content = bool(cls._conversation_signals(normalized))
        if (
            artifact_referent is not None
            and (refers_back or not has_own_search_content)
            and explicit_delivery_requested(
                normalized,
                referenced_kind=referent_kind,
            )
        ):
            return cls._artifact_referent_proposal(
                artifact_referent=artifact_referent, evidence=evidence, normalized=normalized,
                proposal=proposal, referent_kind=referent_kind
            )
        if explicit_delivery_requested(normalized):
            requested_kinds = cls._requested_result_kinds(normalized)
            target_kind = (
                next(iter(requested_kinds))
                if len(requested_kinds) == 1
                else proposal.target_kind
            )
            return proposal.model_copy(
                update={
                    "intent": "search",
                    "query": proposal.query or clean_search_query(normalized),
                    "target_kind": target_kind,
                    "relation": "refer_back" if refers_back else "new_command",
                    "target_reference": (
                        "last_artifact" if refers_back else ""
                    ),
                    "output_mode": "send_original",
                    "wants_delivery": True,
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )
        if is_search_request(normalized) and proposal.intent not in {
            "chat",
            "answer_question",
        }:
            return cls._search_proposal(
                evidence=evidence, normalized=normalized, proposal=proposal, refers_back=refers_back
            )

        if proposal.intent == "search" and refers_back:
            return proposal.model_copy(
                update={
                    "relation": "refer_back",
                    "target_reference": "last_artifact",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.90),
                }
            )

        if proposal.intent == "save" and proposal.target_kind == "unknown":
            if resolve_temporal_item(normalized) is not None:
                return proposal.model_copy(
                    update={
                        "target_kind": "task",
                        "confidence": max(proposal.confidence, 0.90),
                    }
                )

        if (
            active_search is not None
            and proposal.intent in {"save", "search", "clarify"}
            and (
                proposal.relation
                in {"slot_answer", "correction", "continuation", "refer_back"}
                or (proposal.intent == "save" and proposal.relation == "unknown")
            )
            and not DialoguePolicy.has_explicit_save_intent(normalized)
            and not DialoguePolicy.is_information_question(normalized)
            and not DialoguePolicy.is_reaction(normalized)
        ):
            return cls._active_search_proposal(
                active_search=active_search, evidence=evidence, normalized=normalized,
                proposal=proposal
            )

        return proposal

    @classmethod
    def _schedule_question_proposal(cls, *, evidence, normalized, proposal) -> AssistantCommand:
        """「…」: a question about plans, answered from reminders and tasks."""

        target_kind = "unknown"
        if any(term in normalized for term in REMINDER_TARGET_TERMS):
            target_kind = "reminder"
        elif any(term in normalized for term in ("待辦", "事項", "任務")):
            # r133: 安排／行程／預定 are reminders and to-dos both.
            target_kind = "task"
        day = next(
            (word for word in ("大後天", "今天", "明天", "後天") if word in normalized),
            normalized,
        )
        return proposal.model_copy(
            update={
                "intent": "search",
                "query": day,
                "target_kind": target_kind,
                "relation": "new_command",
                "output_mode": "text_only",
                "wants_delivery": False,
                "evidence_spans": evidence,
                "confidence": max(proposal.confidence, 0.95),
            }
        )

    @classmethod
    def _time_answer_proposal(
        cls, *, active_task, evidence, normalized, proposal, time_text
    ) -> AssistantCommand:
        """A time said in answer to an open reminder question (「…」「…」)."""

        relation = (
            "correction"
            if any(
                phrase in normalized
                for phrase in ("我是說", "不是", "應該是", "改成", "改到", "改為")
            )
            else "slot_answer"
        )
        task_type = str(active_task.get("task_type") or "create_reminder")
        intent = (
            task_type
            if task_type in {"create_reminder", "update_reminder"}
            else "create_reminder"
        )
        return proposal.model_copy(
            update={
                "intent": intent,
                "relation": relation,
                "time_text": time_text or normalized,
                "evidence_spans": evidence,
                "confidence": max(proposal.confidence, 0.95),
            }
        )

    @classmethod
    def _reminder_parse_proposal(
        cls, *, evidence, fragments, normalized, proposal, reminder, reminder_intents, time_text
    ) -> AssistantCommand:
        """A reminder request the local parser reads in full: its reading wins."""

        parsed_target = reminder.content or reminder.query
        model_target = (proposal.content or proposal.query).strip()
        target = (
            model_target
            if proposal.intent in {
                "create_reminder",
                "update_reminder",
                "cancel_reminder",
                "list_reminders",
            }
            and model_target
            and DialoguePolicy._value_is_grounded(model_target, normalized)
            else parsed_target
        )
        return proposal.model_copy(
            update={
                "intent": reminder_intents[reminder.action],
                "content": target,
                "query": reminder.query,
                "time_text": time_text,
                "date_text": fragments.date_text,
                "period_text": fragments.period_text,
                "clock_text": fragments.clock_text,
                "target_kind": "reminder",
                "relation": "new_command",
                "evidence_spans": evidence,
                "missing_slots": (
                    ["due_at"]
                    if reminder.action == "set" and reminder.due_at is None
                    else []
                ),
                "confidence": max(proposal.confidence, 0.95),
            }
        )

    @classmethod
    def _cancel_proposal(
        cls, *, cancel_query, evidence, normalized, proposal, reminder_referent
    ) -> AssistantCommand:
        """「…」「…」: what is being cancelled, the reminder or a note."""

        reminder_payload = dict((reminder_referent or {}).get("payload") or {})
        reminder_content = str(
            reminder_payload.get("content")
            or (reminder_referent or {}).get("content")
            or ""
        ).strip()
        reminder_targeted = bool(
            proposal.intent == "cancel_reminder"
            or proposal.target_kind == "reminder"
            or any(term in normalized for term in REMINDER_TARGET_TERMS)
            or (
                cancel_query == "剛才的內容"
                and reminder_referent is not None
            )
            or (
                reminder_content
                and (
                    reminder_content in normalized
                    or normalized in reminder_content
                )
            )
        )
        contextual_reminder = bool(reminder_targeted and reminder_referent)
        return proposal.model_copy(
            update={
                "intent": (
                    "cancel_reminder" if reminder_targeted else "cancel_item"
                ),
                "query": cancel_query,
                "content": "",
                "target_kind": (
                    "reminder" if reminder_targeted else proposal.target_kind
                ),
                "relation": (
                    "refer_back"
                    if cancel_query == "剛才的內容" or contextual_reminder
                    else "new_command"
                ),
                "target_reference": (
                    "last_reminder"
                    if contextual_reminder
                    else proposal.target_reference
                ),
                "evidence_spans": evidence,
                "confidence": max(proposal.confidence, 0.95),
            }
        )

    @classmethod
    def _artifact_referent_proposal(
        cls, *, artifact_referent, evidence, normalized, proposal, referent_kind
    ) -> AssistantCommand:
        """「…」 with an artifact just shown: that one, not a new search."""

        referent_payload = dict(artifact_referent.get("payload") or {})
        return proposal.model_copy(
            update={
                "intent": "search",
                "query": (
                    proposal.query
                    or str(referent_payload.get("query") or "")
                    or normalized
                ),
                "target_kind": (
                    referent_kind
                    if referent_kind in {"image", "file", "link", "note"}
                    else proposal.target_kind
                ),
                "relation": "refer_back",
                "target_reference": "last_artifact",
                "output_mode": "send_original",
                "wants_delivery": True,
                "evidence_spans": evidence,
                "confidence": max(proposal.confidence, 0.98),
            }
        )

    @classmethod
    def _search_proposal(cls, *, evidence, normalized, proposal, refers_back) -> AssistantCommand:
        """An explicit search (「…」「…」) the model read as something else."""

        return proposal.model_copy(
            update={
                "intent": "search",
                "query": proposal.query or clean_search_query(normalized),
                "relation": (
                    "refer_back"
                    if refers_back
                    else "new_command"
                ),
                "target_reference": (
                    "last_artifact"
                    if refers_back
                    else proposal.target_reference
                ),
                "evidence_spans": evidence,
                "confidence": max(proposal.confidence, 0.90),
            }
        )

    @classmethod
    def _active_search_proposal(
        cls, *, active_search, evidence, normalized, proposal
    ) -> AssistantCommand:
        """A refinement of the search still open (「…」「…」)."""

        return proposal.model_copy(
            update={
                "intent": "search",
                "content": "",
                "query": normalized,
                "target_kind": str(active_search.get("target_kind") or "unknown"),
                "relation": "continuation",
                "output_mode": (
                    "send_original"
                    if bool(active_search.get("wants_delivery"))
                    else "text_only"
                ),
                "wants_delivery": bool(active_search.get("wants_delivery")),
                "evidence_spans": evidence,
                "confidence": max(proposal.confidence, 0.85),
            }
        )

    async def _handle_non_tool_dialogue(
        self,
        user_id: str,
        text: str,
        prior_context: str,
        action: str,
        reason: str,
        proposal: AssistantCommand,
    ) -> None:
        if action in {"abstain", "clarify"} and await self._reminder_safety_net(user_id, text):
            return
        if action in {"abstain", "clarify"} and await self._ask_active_reminder_again(user_id):
            return
        clocks = True  # r177: off when the reply is a reading model's own words
        if DialoguePolicy.is_reaction(text):
            reply = "怎麼了？你可以直接告訴我要記下、查找、刪除或提醒什麼。"
        elif action == "unsupported":
            reply = "這個要求目前無法直接完成；你可以告訴我要保存、查找或提醒的內容。"
        elif action == "abstain" and proposal.intent in {"cancel_item", "cancel_reminder"}:
            # r135: said as people say it, with how to name one.
            reply = "要取消哪一個？可以說「取消提醒 #編號」或它的內容，例如「取消吃藥提醒」。"
        elif (
            action == "clarify"
            and proposal.ambiguity_reason
            and self._looks_like_chinese_explanation(proposal.ambiguity_reason)
            # r134: an internal check, not something to tell the user.
            and "動作依據" not in proposal.ambiguity_reason
        ):
            reply = f"我還不確定你的意思：{proposal.ambiguity_reason.rstrip('。.')}。"
        else:
            reply = UNSURE_REPLY
        capability_answer = self._capability_question_answer(text)  # r133: any action
        public_system_answer = self._public_system_answer(text)
        if capability_answer is not None:
            reply = capability_answer
        elif public_system_answer is not None:
            reply = public_system_answer
        elif hasattr(self.gemini, "answer_conversation") and action == "chat":
            answer_context = self._model_context(prior_context)  # r173: the same context
            if proposal.intent == "answer_question":
                answer_context = f"{PUBLIC_CAPABILITY_FACTS}\n\n{answer_context}".strip()
            try:
                answer = await self.gemini.answer_conversation(text, answer_context)
            except Exception:
                LOGGER.exception("Conversation answer failed")
                if proposal.intent == "answer_question":
                    reply = "目前無法回答，因為 AI 回答服務暫時不可用。"
            else:
                candidate = self._sanitize_internal_response(
                    validate_user_response(answer.answer, clocks=False)
                )
                if candidate and not self._looks_like_english_prose(candidate):  # r177
                    reply = candidate
                    clocks = False
                allowed_note_ids: set[int] = set()
                current = self._current_referent(user_id) or {}
                if current.get("note_id") is not None:
                    allowed_note_ids.add(int(current["note_id"]))
                allowed_note_ids.update(
                    int(note_id) for note_id in list(current.get("note_ids") or [])
                )
                if hasattr(self.database, "get_conversation_context"):
                    last_search = (
                        self.database.get_conversation_context(
                            user_id, self._sender_scoped_key("last_search")
                        )
                        or {}
                    )
                    allowed_note_ids.update(
                        int(note_id)
                        for note_id in list(last_search.get("note_ids") or [])
                    )
                grounded_ids = {
                    int(note_id)
                    for note_id in answer.matching_note_ids
                    if int(note_id) in allowed_note_ids
                }
                if len(grounded_ids) == 1:
                    note_id = next(iter(grounded_ids))
                    note = self.database.get_note_for_user(note_id, user_id)
                    if note is not None:
                        self._remember_artifact(
                            user_id,
                            note_id,
                            self._result_kind(note) or "note",
                            query=text,
                        )
        if reply == UNSURE_REPLY and await self._ask_active_reminder_again(user_id):
            return  # r134: nothing better to say -- the open question again
        if reply == UNSURE_REPLY and ACKNOWLEDGEMENT_RE.fullmatch(text.strip()):
            reply = "好的！"  # r135: 「…」「…」「…」 need no explaining
        if reply.startswith("我還不確定") and (after := self._reply_after_reading()):
            reply, clocks = after, False
        await self._respond(
            user_id,
            reply,
            intent=str(proposal.intent),
            action_status=action,
            clocks=clocks,
        )

    def _apply_learning_candidates(
        self,
        user_id: str,
        text: str,
        proposal: AssistantCommand,
        referent: dict[str, Any] | None,
    ) -> None:
        if not hasattr(self.database, "upsert_learned_memory"):
            return
        current_text = text.strip()
        if not current_text:
            return
        referent_payload = dict((referent or {}).get("payload") or {})
        referent_note_id = (referent or {}).get("note_id")
        if referent_note_id is None:
            note_ids = list((referent or {}).get("note_ids") or [])
            if len(note_ids) == 1:
                referent_note_id = note_ids[0]
        last_search = (
            self.database.get_conversation_context(
                user_id, self._sender_scoped_key("last_search")
            )
            if hasattr(self.database, "get_conversation_context")
            else None
        ) or {}

        for candidate in proposal.learning_candidates:
            evidence = candidate.evidence_span.strip()
            if not evidence or evidence not in current_text:
                continue
            # LearningCandidate.confidence has no prompt-visible description=
            # (like AssistantCommand.confidence before r24), so the model
            # routinely leaves it near its 0.0 default regardless of how
            # genuine the candidate is. Unlike AssistantCommand.confidence,
            # this field had no compensating floor anywhere, so a real
            # remember/forget/reinforce/reject candidate — one whose
            # evidence_span is a non-empty, verbatim quote from the current
            # message, the actual trust signal here — was silently dropped
            # by a confidence check the model was never told how to satisfy
            # (r29). Floor it the same way every AssistantCommand.confidence
            # override already does once a trusted structural signal exists,
            # and use that floored value everywhere confidence is stored so
            # it doesn't misrepresent this candidate as low-confidence later.
            confidence = max(candidate.confidence, 0.90)
            if confidence < 0.78:
                continue
            target_note_id: int | None = None
            if candidate.target_reference == "last_artifact":
                if referent_note_id is None:
                    continue
                target_note_id = int(referent_note_id)
            key = candidate.key.strip()
            value = candidate.value.strip()
            if candidate.kind == "alias":
                if target_note_id is None or not DialoguePolicy._value_is_grounded(
                    key,
                    current_text,
                ):
                    continue
                value = value if value and DialoguePolicy._value_is_grounded(
                    value,
                    current_text,
                ) else evidence
            elif candidate.kind in {"preference", "fact"}:
                value = value if value and DialoguePolicy._value_is_grounded(
                    value,
                    current_text,
                ) else evidence
                key = key or evidence
            elif candidate.kind == "artifact_feedback":
                if target_note_id is None:
                    continue
                key = str(
                    last_search.get("query")
                    or referent_payload.get("query")
                    or key
                    or evidence
                )
                value = "rejected" if candidate.operation == "reject" else "confirmed"

            try:
                if candidate.operation == "forget":
                    if hasattr(self.database, "retract_learned_memories"):
                        self.database.retract_learned_memories(
                            user_id,
                            key or value or evidence,
                            target_note_id=target_note_id,
                        )
                    continue
                if candidate.operation in {"reinforce", "reject"}:
                    if target_note_id is None:
                        continue
                    self.database.upsert_learned_memory(
                        user_id,
                        kind="artifact_feedback",
                        key=key,
                        value=value,
                        evidence_text=evidence,
                        target_note_id=target_note_id,
                        confidence=confidence,
                        source_message_id=self._source_message_id,
                        rejected=candidate.operation == "reject",
                    )
                    if candidate.operation == "reject" and hasattr(
                        self.database,
                        "clear_dialogue_reference",
                    ):
                        self.database.clear_dialogue_reference(
                            user_id,
                            self._sender_scoped_key("last_artifact"),
                        )
                    continue
                self.database.upsert_learned_memory(
                    user_id,
                    kind=candidate.kind,
                    key=key or evidence,
                    value=value,
                    evidence_text=evidence,
                    target_note_id=target_note_id,
                    confidence=confidence,
                    source_message_id=self._source_message_id,
                )
            except (ValueError, TypeError):
                LOGGER.warning("Rejected invalid learning candidate", exc_info=True)

    def _record_tool_proposal(
        self,
        user_id: str,
        source_message_id: str | None,
        proposal: AssistantCommand,
        validation_status: str,
        validation_reason: str,
    ) -> int | None:
        if not hasattr(self.database, "record_tool_proposal"):
            return None
        try:
            record = self.database.record_tool_proposal(
                user_id=user_id,
                intent=str(proposal.intent),
                source_message_id=source_message_id,
                proposal=proposal.model_dump(mode="json"),
                evidence=[{"text": span} for span in proposal.evidence_spans],
                confidence=float(proposal.confidence),
                prompt_version=PROMPT_VERSION,
                status=validation_status,
                rejection_reason=(
                    None if validation_status == "execute" else validation_reason
                ),
            )
        except Exception:
            LOGGER.exception("Could not record dialogue proposal")
            return None
        return int(record["id"])

    def _record_tool_execution(
        self,
        user_id: str,
        proposal_id: int | None,
        action: str,
        status: str,
        result: str,
    ) -> None:
        if proposal_id is None or not hasattr(self.database, "record_tool_execution"):
            return
        try:
            self.database.record_tool_execution(
                user_id=user_id,
                action=action,
                idempotency_key=f"dialogue:{proposal_id}",
                proposal_id=proposal_id,
                status=status,
                result={"reason": result},
            )
        except Exception:
            LOGGER.exception("Could not record dialogue execution")

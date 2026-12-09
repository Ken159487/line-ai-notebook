"""Setting, changing, cancelling and listing reminders, including the
questions asked when a reminder is said over several messages."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from typing import Any

from app.dialogue import (
    normalize_reminder_content,
    reminder_confirmation,
    reminder_update_confirmation,
)
from app.flows.local_intent import LocalIntent
from app.flows.shared import GENERIC_CANCEL_RE, REMINDER_TARGET_TERMS
from app.group_context import remove_person_from_text
from app.intent_evidence import has_explicit_reminder_intent
from app.models import AssistantCommand
from app.reminders import (
    LIST_REQUEST_RE,
    PAST_TIME,
    RESCHEDULE_CHANGE_RE,
    TAIPEI,
    ReminderCommand,
    colloquial_reminder,
    day_as_said,
    extract_temporal_fragments,
    format_due_at,
    merge_temporal_slots,
    open_day_readings,
    parse_reminder_command,
    parse_reminder_followup,
    reschedule_on_its_day,
    resolve_temporal_item,
    schedule_day,
    time_left_half_read,
)
from app.understanding import period_dates

MAX_PLAN_DAYS = 31  # r179: a question about plans covers at most a month

# r98: a standing preference, not a one-off reminder -- the intent model
# also extracts it as learning, so such wording stays with the model.
_REMINDER_PREFERENCE_RE = re.compile(
    r"以後|之後都|每天|每週|每周|每個|每次|每隔|都在|都要|總是|習慣|預設|固定"
)
# r150: 「…」 (live 2026-11-10) -- 「…」 says 「…
# 」; the rules kept it as part of what to do (「…」).
_POINTS_BACK_RE = re.compile(r"一樣|同樣|照舊|同上|同時")
# r151: how a request ends when it is asked nicely -- not what makes it a
# question about the day's plans.
_POLITE_TAIL_RE = re.compile(
    r"[，,、\s]*(?:好嗎|好不好|可以嗎|可不可以|行嗎|行不行|[Oo][Kk]嗎)[\s。.！!?？~～]*$"
)
# r151: a half of the day said on its own, to 「…」.
_MORNING_WORDS = frozenset({"凌晨", "清晨", "早上", "上午", "白天", "半夜"})
_AFTERNOON_WORDS = frozenset({"下午", "傍晚", "晚上", "晚間"})
# r134: 「…」「…」 --
# a reminder put back to the user as a yes/no question.
ECHOED_REMINDER_RE = re.compile(
    r"(?:好[，,]?\s*)?(?:所以)?(?:你是)?(?:要|需要|想要)?(?:我)?"
    r"(?P<request>[^？?。！!]*提醒你[^？?。！!]+?)\s*[，,]?\s*(?:是嗎|對嗎|好嗎|嗎)\s*[？?]?"
)
_LINK_IN_TEXT_RE = re.compile(r"https?://\S+")
# What a day's plans are asked about -- one list, so the question and its
# answer agree (r133: 「…」 was recognized, then answered as a search).
SCHEDULE_TOPIC_TERMS = (
    "提醒",
    "待辦",
    "事項",
    "任務",
    "行程",
    "安排",
    "預定",
    "幹嘛",
    "要做",
    "有什麼事",
    "要去哪",
    # r133: 「…」「…」「…」.
    "有事",
    "哪些事",
    "什麼事",
    "做什麼",
    "忙什麼",
)
STORAGE_TARGET_TERMS = ("記事", "內容", "資料", "照片", "圖片", "檔案", "文件", "連結", "網址")


class ReminderFlow:
    @staticmethod
    def _reminder_matches_query(reminder: dict[str, Any], query: str) -> bool:
        compact_query = re.sub(r"\s+", "", query).casefold()
        compact_content = re.sub(
            r"\s+", "", str(reminder.get("content") or "")
        ).casefold()
        if not compact_query or not compact_content:
            return True
        generic_terms = {
            "\u63d0\u9192",
            "\u8a2d\u5b9a",
            "\u67e5\u8a62",
            "reminder",
            "reminders",
            "what",
            "which",
            "about",
            "have",
            "did",
            "set",
            "the",
            "my",
            "is",
            "a",
        }
        latin_terms = set(re.findall(r"[a-z0-9]{2,}", query.casefold())) - generic_terms
        cjk = "".join(re.findall(r"[\u4e00-\u9fff]", compact_query))
        cjk_terms = {
            cjk[index : index + 2]
            for index in range(max(0, len(cjk) - 1))
            if cjk[index : index + 2] not in generic_terms
        }
        terms = latin_terms | cjk_terms
        return not terms or any(term in compact_content for term in terms)

    async def _answer_reminder_search(self, user_id: str, query: str) -> None:
        """Answer reminder-only requests without running notes/embedding retrieval."""

        reminders = [
            reminder
            for reminder in self.database.list_pending_reminders(user_id, limit=20)
            if self._reminder_matches_query(reminder, query)
        ]
        if not reminders:
            await self._respond(
                user_id,
                "我目前找不到符合的待處理提醒。",
                intent="search_reminder",
                action_status="unavailable",
            )
            return
        lines = [
            f"{format_due_at(str(reminder['due_at']))}：{reminder['content']}"
            f"{self._series_note(reminder)}"
            for reminder in reminders[:10]
        ]
        await self._respond(
            user_id,
            "\n".join(lines),
            intent="search_reminder",
            action_status="completed",
            card=self._reminder_list_card(reminders),
        )

    @staticmethod
    def _is_schedule_question(text: str) -> bool:
        # r135: a link's 「…」 is no question mark, and 「…」
        # sets a reminder -- it does not ask about tomorrow (2026-10-06 link).
        text = _LINK_IN_TEXT_RE.sub(" ", text)
        if schedule_day(text) is None:  # r156: any day, not only 今天／明天／後天
            return False
        # r151: 「…」 asks for a reminder, politely; it was
        # answered 「…」.
        request = _POLITE_TAIL_RE.sub("", text.strip())
        if re.search(r"(?:提醒|通知|叫)我", request) and not re.search(
            r"[?？嗎]|什麼|哪些", request
        ):
            command = parse_reminder_command(request)
            if command.action == "set" and command.due_at is not None:
                return False
        # r133: 「…」「…」 said as just that.
        if re.fullmatch(
            r"(?:大後天|今天|明天|後天)(?:的)?(?:行程|安排|待辦|提醒|事情?)(?:呢|有哪些|是什麼)?[?？]*",
            re.sub(r"\s+", "", text),
        ):
            return True
        if not any(term in text for term in SCHEDULE_TOPIC_TERMS):
            return False
        return any(
            term in text
            # r133: 「…」「…」.
            for term in ("有什麼", "有哪些", "幹嘛", "要做什麼", "要去哪", "嗎", "？", "?",
                         "什麼", "哪些", "有事")
        )

    @classmethod
    def _is_reminder_list_request(cls, text: str) -> bool:
        """r142: 「…」「…」 -- read in full by the parser, so it
        does not wait for a model (it waited 1-3 s for Groq's reading)."""

        reminder = parse_reminder_command(text)
        return reminder.action == "list" and cls._reminder_parser_is_authoritative(
            text, reminder
        )

    @classmethod
    def _locally_complete_reminder(cls, text: str) -> bool:
        """A reminder request the local parser reads completely (r98).

        For these _normalize_dialogue_proposal() already lets the parse
        override the intent model -- the model only ever contributes the
        wording of the content, and only when that wording is in the text --
        so asking it first just waited 2-9s (live history) for an answer
        that was then replaced. Only the plain 「…」 wording the parser
        is built for qualifies: other verbs (「…」) leave filler
        in the parsed content that the model trims, a preference
        (「…」) carries learning the model extracts, and
        a time the parser only half reads stays with the model too. A
        request with no time at all is asked for one locally.

        r119: spoken wording counts as 「…」 once colloquial_reminder()
        reads it as such (「…」), filler words gone."""

        normalized = colloquial_reminder(re.sub(r"\s+", " ", text).strip())
        if "提醒" not in normalized or _REMINDER_PREFERENCE_RE.search(normalized):
            return False
        # r150: words the rules would leave in what to do -- a piece of the
        # time they did not read (「…」), or a word that points back at
        # something said before (「…」) -- are the model's to read.
        if time_left_half_read(normalized) or _POINTS_BACK_RE.search(normalized):
            return False
        reminder = parse_reminder_command(normalized)
        if reminder.action != "set" or not cls._reminder_parser_is_authoritative(
            normalized, reminder
        ):
            return False
        content = (reminder.content or "").strip()
        if not content or re.match(r"[0-9０-９]|一下|一聲", content):
            return False
        if reminder.due_at is not None:
            return True
        return not re.search(r"[0-9０-９]", normalized)

    @staticmethod
    def _reminder_parser_is_authoritative(
        text: str,
        reminder: ReminderCommand,
    ) -> bool:
        compact = re.sub(r"\s+", "", colloquial_reminder(text))  # r119: 「…」 too
        if reminder.action == "list":
            return (
                any(
                    phrase in compact
                    for phrase in (
                        "有什麼提醒",
                        "有哪些提醒",
                        "提醒有哪些",
                        "列出提醒",
                        "目前的提醒",
                        "哪些提醒",  # r133: 「…」
                        "什麼提醒",
                        "幾個提醒",
                    )
                )
                or bool(LIST_REQUEST_RE.search(compact))  # r133: 「…」
            ) and not any(term in compact for term in ("為什麼", "誰", "怎麼用"))
        if reminder.action == "cancel":
            return LocalIntent._has_destructive_intent(compact)
        if reminder.action == "reschedule":
            return any(
                term in compact
                for term in ("改到", "改成", "改為", "延後", "提前", "換到", "延到", "挪到")
            ) or bool(RESCHEDULE_CHANGE_RE.search(compact))  # r133: 「…」
        if reminder.action != "set":
            return False
        if any(
            term in compact
            for term in ("為什麼", "怎麼用", "誰設", "提醒功能", "可以提醒我嗎")
        ):
            return False
        if compact.endswith(("嗎", "?", "？")):
            return False
        return bool(
            re.search(
                # r119: 「…」「…」「…」 count once colloquial_reminder()
                # read them as 「…」 (where a request puts them, with a
                # time) -- 「…」「…」 are not reminders.
                r"(?:提醒我|通知我|叫醒我|"
                r"到時.{0,6}(?:說|講|通知|提醒)|"
                r"(?:今天|明天|後天|今晚|凌晨|早上|上午|中午|下午|傍晚|晚上|"
                r"[0-9０-９一二兩三四五六七八九十]+(?:[:：.．點時]))"
                r".{0,8}(?:提醒|通知)|"
                r"^(?:請|麻煩|幫我|請幫我)?(?:提醒|通知)"
                r"(?:今天|明天|後天|今晚|凌晨|早上|上午|中午|下午|傍晚|晚上|"
                r"[0-9０-９一二兩三四五六七八九十]))",
                compact,
            )
        )

    async def _reminder_safety_net(self, user_id: str, text: str) -> bool:
        """r133: the message asks for a reminder and says when, yet nothing
        took it -- ask for what it is about instead of 「…」. The user
        (2026-10-08): 「…」."""

        if not has_explicit_reminder_intent(text):
            return False
        command = parse_reminder_command(text)
        if command.action != "set" or command.due_at is None or command.error:
            return False
        halves = self._open_halves(text)
        if halves:
            await self._ask_which_half(
                user_id,
                self._source_message_id,
                text,
                "",
                halves,
                {"target_user_id": "", "target_display_name": "", "target_name": ""},
            )
            return True
        self.database.start_assistant_task(
            user_id,
            "create_reminder",
            {
                "due_at": command.due_at.isoformat(),
                "clock_hour": command.clock_hour,
                "clock_minute": command.clock_minute,
                "ambiguous_period": command.ambiguous_period,
                "original_text": text,
                "target_user_id": "",
                "target_display_name": "",
                "target_name": "",
            },
            ["content"],
            self._source_message_id,
        )
        await self._respond(
            user_id,
            f"好，{format_due_at(command.due_at)} 要提醒你做什麼？",
            intent="create_reminder",
            action_status="collecting",
        )
        return True

    async def _ask_active_reminder_again(self, user_id: str) -> bool:
        """r134: a reply not understood while a reminder waits for its time or
        what it is about -- its question again, with an example, not
        「…」 (2026-10-10: 「…」 after 「…」)."""

        task = self.database.get_active_assistant_task(user_id)
        if task is None or task.get("task_type") != "create_reminder":
            return False
        slots = dict(task.get("slots") or {})
        if isinstance(slots.get("repeat"), dict):
            return False
        missing = list(task.get("missing_slots") or [])
        if "due_at" in missing:
            period = self._day_and_period(
                str(slots.get("date_text") or ""), str(slots.get("period_text") or "")
            )
            prompt = self._missing_reminder_time_prompt(
                str(slots.get("content") or "這件事"), period_text=period
            )
            example = "7點、7點半" if period else "晚上7點、明天早上8點"
            prompt = f"{prompt}\n直接回時間就可以，例如「{example}」。"
        elif "content" in missing:
            prompt = self._missing_reminder_content_prompt()
        else:
            return False
        card = None
        halves = slots.get("halves")
        if "due_at" in missing and isinstance(halves, list) and len(halves) == 2:
            # r151: the two halves are still the question -- its card again.
            self._time_choices = [str(half[0]) for half in halves]
            prompt, card = self._time_choice_reply(str(slots.get("content") or ""), prompt)
        await self._respond(
            user_id, prompt, intent="create_reminder", action_status="collecting", card=card
        )
        return True

    def _last_reminder_referent(self, user_id: str) -> dict[str, Any] | None:
        reminder_key = self._sender_scoped_key("last_reminder")
        referent: dict[str, Any] | None = None
        if hasattr(self.database, "get_dialogue_reference"):
            referent = self.database.get_dialogue_reference(user_id, reminder_key)
        if referent is None and hasattr(self.database, "get_conversation_context"):
            referent = self.database.get_conversation_context(user_id, reminder_key)
        if referent is None:
            return None
        payload = dict(referent.get("payload") or {})
        reminder_id = referent.get("reminder_id") or payload.get("reminder_id")
        # A quote-reply to this reminder's confirmation names it outright,
        # whatever the previous turn was about (r96).
        quoted = reminder_id is not None and int(reminder_id) == self._quoted_reminder_id
        if not quoted and hasattr(self.database, "get_conversation_context"):
            state = self.database.get_conversation_context(
                user_id, self._sender_scoped_key("dialogue_state")
            )
            if state is not None and str(state.get("last_intent") or "") not in {
                "create_reminder",
                "update_reminder",
                "cancel_reminder",
            }:
                return None
        if reminder_id is None or not hasattr(self.database, "get_reminder"):
            return None
        reminder = self.database.get_reminder(int(reminder_id), user_id)
        if (
            reminder is None
            or reminder.get("user_id") != user_id
            or reminder.get("status") != "scheduled"
        ):
            self._clear_last_reminder(user_id)
            return None
        return referent

    def _reminder_target_reference(
        self,
        user_id: str,
        text: str,
    ) -> dict[str, Any] | None:
        """Resolve a destructive phrase to the reminder domain without search.

        This transient reference is used only as typed policy evidence.  The
        reminder handler still performs the final date/content disambiguation,
        so a wrong date cannot make the request leak into note retrieval.
        """
        normalized = re.sub(r"\s+", "", text)
        if not self._has_destructive_intent(normalized):
            return None
        has_storage_target = any(term in normalized for term in STORAGE_TARGET_TERMS)
        has_reminder_target = any(term in normalized for term in REMINDER_TARGET_TERMS)
        if has_storage_target and not has_reminder_target:
            return None
        query = self._local_cancel_query(normalized)
        if not query or query == "剛才的內容":
            return None
        subject = re.sub(
            r"(?:大後天|今天|明天|後天|的|提醒|鬧鐘|通知|我|了|掉)",
            "",
            query,
        )
        if not subject:
            return None
        matches: list[dict[str, Any]] = []
        for reminder in self.database.list_pending_reminders(user_id):
            content = re.sub(r"\s+", "", str(reminder.get("content") or ""))
            if not content:
                continue
            score = (
                1.0
                if subject in content or content in subject
                else SequenceMatcher(None, subject, content).ratio()
            )
            if score >= 0.72:
                matches.append(reminder)
        if not matches:
            return None
        return {
            "reference_key": "reminder_candidates",
            "payload": {"content": subject},
            "candidate_reminder_ids": [int(item["id"]) for item in matches],
        }

    def _clear_last_reminder(self, user_id: str) -> None:
        reminder_key = self._sender_scoped_key("last_reminder")
        if hasattr(self.database, "clear_dialogue_reference"):
            self.database.clear_dialogue_reference(user_id, reminder_key)
        if hasattr(self.database, "clear_conversation_context"):
            self.database.clear_conversation_context(user_id, reminder_key)

    async def _handle_reminder_text(
        self,
        user_id: str,
        message: dict[str, Any],
        text: str,
    ) -> bool:
        command = parse_reminder_command(text)
        person = self._current_person_target()
        person_name = str((person or {}).get("display_name") or "").strip()
        person_slots = {
            "target_user_id": str((person or {}).get("user_id") or ""),
            "target_display_name": person_name,
            "target_name": person_name,
        }
        if command.action == "none":
            return False
        if command.action == "list":
            reminders = self.database.list_pending_reminders(user_id)
            if not reminders:
                await self._respond(
                    user_id,
                    "目前沒有尚未發送的提醒。",
                    intent="list_reminders",
                    action_status="completed",
                    card=self._reminder_list_card([]),
                )
                return True
            lines = ["目前的提醒："]
            for reminder in reminders[:10]:
                lines.append(
                    f"{format_due_at(reminder['due_at'])}｜{reminder['content']}"
                    f"{self._series_note(reminder)}"
                )
            await self._respond(
                user_id,
                "\n".join(lines),
                intent="list_reminders",
                action_status="completed",
                card=self._reminder_list_card(reminders),
            )
            return True
        habit_note = ""
        if command.action == "set" and command.due_at is None and command.content:
            # r144: 「…」 at the time their 早上 means.
            usual = self._command_at_usual_time(user_id, text, command)
            if usual is not None:
                command, habit_note = usual
        if command.action == "set" and command.due_at is not None and not command.error:
            halves = self._open_halves(text)
            if halves:
                await self._ask_which_half(
                    user_id,
                    str(message.get("id") or "") or None,
                    text,
                    normalize_reminder_content(
                        remove_person_from_text(command.content, person_name)
                    ),
                    halves,
                    person_slots,
                )
                return True
        if command.action == "set":
            if command.due_at is None:
                if command.content:
                    content = normalize_reminder_content(
                        remove_person_from_text(command.content, person_name)
                    )
                    fragments = extract_temporal_fragments(text)
                    self.database.start_assistant_task(
                        user_id,
                        "create_reminder",
                        {
                            "content": content,
                            "original_text": text,
                            "date_text": fragments.date_text,
                            "period_text": fragments.period_text,
                            "clock_text": fragments.clock_text,
                            "relative_text": fragments.relative_text,
                            **person_slots,
                        },
                        ["due_at"],
                        str(message.get("id") or "") or None,
                    )
                    reply, card = self._time_choice_reply(
                        content,
                        self._missing_reminder_time_prompt(
                            content,
                            # r134: the day and part of day already said.
                            period_text=self._day_and_period(
                                fragments.date_text, fragments.period_text
                            ),
                        ),
                    )
                    if command.error == PAST_TIME:
                        # r153: 「…」 at eight was asked
                        # 「…」 as if no time had been
                        # said. It was said, and it has passed.
                        reply = f"這個時間已經過了，{reply.removeprefix('好，')}"
                    await self._respond(
                        user_id,
                        reply,
                        intent="create_reminder",
                        action_status="collecting",
                        card=card,
                    )
                    return True
                await self._respond(
                    user_id,
                    command.error
                    or self._missing_reminder_time_prompt("這件事"),
                    intent="create_reminder",
                    action_status="collecting",
                )
                return True
            if not command.content:
                self.database.start_assistant_task(
                    user_id,
                    "create_reminder",
                    {
                        "due_at": command.due_at.isoformat(),
                        "clock_hour": command.clock_hour,
                        "clock_minute": command.clock_minute,
                        "ambiguous_period": command.ambiguous_period,
                        "original_text": text,
                        **person_slots,
                    },
                    ["content"],
                    str(message.get("id") or "") or None,
                )
                await self._respond(
                    user_id,
                    self._missing_reminder_content_prompt(),
                    intent="create_reminder",
                    action_status="collecting",
                )
                return True
            content = normalize_reminder_content(
                remove_person_from_text(command.content, person_name)
            )
            if command.deadline:
                # r119: 「…」 -- reminded before, deadline kept.
                content = f"{content}（{command.deadline} 前）"
            if command.event_label:
                # r132: 「…」 -- reminded early; the time of the
                # thing itself stays with its words.
                content = f"{content}（{command.event_label}）"
            reminder = self.database.create_reminder(
                user_id=user_id,
                source_line_message_id=str(message.get("id") or "") or None,
                content=content,
                due_at=command.due_at,
                target_user_id=person_slots["target_user_id"] or None,
                target_display_name=person_slots["target_display_name"] or None,
                target_name=person_slots["target_name"] or None,
            )
            self._remember_reminder(user_id, reminder, command, text)
            confirmation = reminder_confirmation(
                format_due_at(reminder["due_at"]),
                reminder["content"],
                self._reminder_row_target_label(reminder),
            )
            await self._respond(
                user_id,
                f"{confirmation}\n（{habit_note}）" if habit_note else confirmation,
                intent="create_reminder",
                action_status="completed",
                reminder_id=int(reminder["id"]),
                card=self._reminder_card(reminder, habit=habit_note),
            )
            return True
        reminder = self._select_pending_reminder(user_id, command)
        if reminder is None:
            await self._respond(
                user_id,
                "找不到符合的待發送提醒。",
                intent=f"{command.action}_reminder",
                action_status="unavailable",
            )
            return True
        self._activate_reminder_target(reminder)
        if command.action == "cancel":
            cancelled = self.database.cancel_reminder(reminder["id"], user_id)
            if cancelled:
                self._clear_last_reminder(user_id)
                await self._respond(
                    user_id,
                    self._cancelled_text(reminder),
                    intent="cancel_reminder",
                    action_status="completed",
                    card=self._cancelled_card(reminder),
                )
            else:
                current = self.database.get_reminder(int(reminder["id"]), user_id)
                if current and current.get("status") == "queued":
                    await self._respond(
                        user_id,
                        "這項提醒正在傳送，現在來不及取消。",
                        intent="cancel_reminder",
                        action_status="unavailable",
                    )
                else:
                    await self._respond(
                        user_id,
                        "這項提醒已經發送或取消。",
                        intent="cancel_reminder",
                        action_status="unavailable",
                    )
            return True
        if command.error:
            await self._respond(
                user_id,
                command.error,
                intent="update_reminder",
                action_status="clarifying",
            )
            return True
        if command.due_at is None:
            await self._respond(
                user_id,
                "請告訴我要改到什麼時間。",
                intent="update_reminder",
                action_status="clarifying",
            )
            return True
        # r133: 「…」 for a reminder tomorrow at 8 is tomorrow
        # at 9 -- a new clock without a day keeps the reminder's own day.
        kept = reschedule_on_its_day(
            text, datetime.fromisoformat(str(reminder["due_at"])), now=datetime.now(TAIPEI)
        )
        updated = self.database.reschedule_reminder(
            reminder["id"],
            user_id,
            kept or command.due_at,
        )
        if updated is None:
            current = self.database.get_reminder(int(reminder["id"]), user_id)
            if current and current.get("status") == "queued":
                await self._respond(
                    user_id,
                    "這項提醒正在傳送，現在來不及改期。",
                    intent="update_reminder",
                    action_status="unavailable",
                )
            else:
                await self._respond(
                    user_id,
                    "這項提醒已經發送或取消。",
                    intent="update_reminder",
                    action_status="unavailable",
                )
            return True
        self._remember_reminder(user_id, updated, command, text)
        await self._respond(
            user_id,
            reminder_update_confirmation(
                format_due_at(updated["due_at"]),
                updated["content"],
                self._reminder_row_target_label(updated),
                repeat=self._repeat_label(updated),
            ),
            intent="update_reminder",
            action_status="completed",
            reminder_id=int(updated["id"]),
            card=self._reminder_card(updated, updated=True),
        )
        return True

    def _open_halves(self, text: str) -> list[tuple[str, str]]:
        """r151: the two halves of the day a reminder may be for, when its
        words name a day and an hour and not which half (open_day_readings).
        None for a time the model and the rules already settled."""

        settled = str(getattr(self, "_settled_time", "") or "")
        if settled and settled in text:
            return []
        return open_day_readings(text)

    async def _ask_which_half(
        self,
        user_id: str,
        source_message_id: str | None,
        text: str,
        content: str,
        halves: list[tuple[str, str]],
        person_slots: dict[str, str],
    ) -> None:
        """r151: 「…」 was set for 3 at night -- the earlier of
        the two, on a day where both are ahead. Nothing is set; both are put
        on the time card (r149) and the reminder waits for the answer, with
        the sentence said each way so what else it says (「…」「…
」) is kept when one is picked."""

        fragments = extract_temporal_fragments(text)
        self.database.start_assistant_task(
            user_id,
            "create_reminder",
            {
                "content": content,
                "original_text": text,
                "date_text": fragments.date_text,
                "period_text": "",
                "clock_text": fragments.clock_text,
                "relative_text": "",
                "halves": [list(half) for half in halves],
                **person_slots,
            },
            ["due_at"],
            source_message_id,
        )
        self._time_choices = [label for label, _ in halves]
        reply, card = self._time_choice_reply(
            content, self._missing_reminder_time_prompt(content or "這件事")
        )
        await self._respond(
            user_id, reply, intent="create_reminder", action_status="collecting", card=card
        )

    @staticmethod
    def _half_chosen(slots: dict[str, Any], text: str) -> str:
        """r151: the sentence for the half of the day just picked -- its time
        tapped on the card, or 「…」「…」 on its own. '' for any other
        answer, which is read as a time the usual way."""

        halves = slots.get("halves")
        if not isinstance(halves, list) or len(halves) != 2:
            return ""
        said = re.sub(r"\s+", "", text).rstrip("。.！!～~")
        for label, sentence in halves:
            if said == re.sub(r"\s+", "", str(label)):
                return str(sentence)
        if said in _MORNING_WORDS:
            return str(halves[0][1])
        if said in _AFTERNOON_WORDS:
            return str(halves[1][1])
        return ""

    @staticmethod
    def _restated_content(slots: dict[str, Any], text: str) -> str:
        """r156: what a reminder is about, when this message says the one
        being set up again in other words; '' when it does not."""

        old = str(slots.get("content") or "").strip()
        if not old:
            return ""
        said = parse_reminder_command(f"{text}提醒我")
        new = normalize_reminder_content(said.content) if said.action == "set" else ""
        new = re.sub(r"^(?:我|要|去|會|得)+", "", new).strip()
        if not new or new == old:
            return ""
        return new if SequenceMatcher(None, old, new).ratio() >= 0.6 else ""

    async def _handle_active_task(
        self,
        user_id: str,
        message: dict[str, Any],
        text: str,
    ) -> bool:
        task = self.database.get_active_assistant_task(user_id)
        if task is None or task["task_type"] != "create_reminder":
            return False
        if self._is_active_task_cancel(text):
            self.database.finish_assistant_task(task["id"], user_id, "cancelled")
            await self._respond(
                user_id,
                "好，已取消這次設定。",
                intent="cancel_task",
                action_status="completed",
            )
            return True

        slots = dict(task["slots"])
        missing = set(task["missing_slots"])
        current_person = self._current_person_target()
        if current_person:
            slots["target_user_id"] = str(current_person.get("user_id") or "")
            slots["target_display_name"] = str(
                current_person.get("display_name") or ""
            )
            slots["target_name"] = str(current_person.get("display_name") or "")
        task_person_name = str(
            slots.get("target_display_name") or slots.get("target_name") or ""
        )
        if (
            self._current_person_target() is None
            and str(slots.get("target_user_id") or "")
        ):
            self._plain_person_target = {
                "user_id": str(slots.get("target_user_id") or ""),
                "display_name": task_person_name,
                "source": "task",
            }
        if isinstance(slots.get("repeat"), dict):
            return await self._continue_series_task(
                user_id, message, text, task, slots, missing, task_person_name
            )
        chosen = self._half_chosen(slots, text) if "due_at" in missing else ""
        if chosen:
            # r151: the reminder as it was first said, for the half picked.
            self.database.finish_assistant_task(task["id"], user_id, "superseded")
            await self._handle_reminder_text(user_id, message, chosen)
            return True
        command = parse_reminder_command(text)
        due_error = ""
        if command.action == "set":
            if command.content:
                slots["content"] = normalize_reminder_content(
                    remove_person_from_text(command.content, task_person_name)
                )
                missing.discard("content")
        elif "due_at" in missing and (restated := self._restated_content(slots, text)):
            # r156: 「…」, asked the time, then
            # 「…」 -- the same reminder corrected; it
            # was asked again, and set, with the old word.
            slots["content"] = restated
        open_labels: list[str] = []
        if "due_at" in missing:
            due_at, due_error, hour, minute, ambiguous = merge_temporal_slots(
                slots,
                text,
            )
            if due_at is not None and ambiguous:
                # r151: 「…」 then 「…」 -- a named day and an
                # hour, not which half: asked, not set for the earlier.
                expression = " ".join(
                    str(slots.get(key) or "")
                    for key in ("date_text", "period_text", "clock_text")
                )
                open_labels = [
                    label for label, _ in open_day_readings(f"{expression} 提醒我")
                ]
                if open_labels:
                    due_at = None
                    if open_labels != [
                        str(half[0]) for half in slots.get("halves") or [] if half
                    ]:
                        slots.pop("halves", None)  # another day or clock now
            if due_at is not None:
                slots["due_at"] = due_at.isoformat()
                slots["clock_hour"] = hour
                slots["clock_minute"] = minute
                slots["ambiguous_period"] = ambiguous
                missing.discard("due_at")

        if "content" in missing and "due_at" not in missing:
            candidate = normalize_reminder_content(text)
            candidate = remove_person_from_text(candidate, task_person_name)
            if candidate:
                slots["content"] = candidate
                missing.discard("content")
        elif "due_at" not in missing and not str(slots.get("content") or "").strip():
            # r151: 「…」, then its time -- what it is about is
            # still to ask; this answer was the time, not that.
            missing.add("content")

        if due_error and "due_at" in missing:
            await self._respond(
                user_id,
                due_error,
                intent="create_reminder",
                action_status="collecting",
            )
            return True
        if missing:
            self.database.update_assistant_task(
                task["id"],
                user_id,
                slots,
                sorted(missing),
            )
            prompt = (
                self._missing_reminder_time_prompt(
                    str(slots.get("content") or "這件事"),
                    period_text=self._day_and_period(
                        str(slots.get("date_text") or ""), str(slots.get("period_text") or "")
                    ),
                )
                if "due_at" in missing
                else self._missing_reminder_content_prompt()
            )
            card = None
            if open_labels:
                self._time_choices = open_labels
                prompt, card = self._time_choice_reply(str(slots.get("content") or ""), prompt)
            await self._respond(
                user_id,
                prompt,
                intent="create_reminder",
                action_status="collecting",
                card=card,
            )
            return True

        due_at = datetime.fromisoformat(str(slots["due_at"]))
        content = normalize_reminder_content(str(slots["content"]))
        reminder = self.database.create_reminder(
            user_id=user_id,
            source_line_message_id=task.get("source_line_message_id")
            or str(message.get("id") or "")
            or None,
            content=content,
            due_at=due_at,
            target_user_id=str(slots.get("target_user_id") or "") or None,
            target_display_name=(
                str(slots.get("target_display_name") or "") or None
            ),
            target_name=str(slots.get("target_name") or "") or None,
        )
        self.database.finish_assistant_task(task["id"], user_id)
        command_for_context = ReminderCommand(
            action="set",
            content=content,
            due_at=due_at,
            clock_hour=slots.get("clock_hour"),
            clock_minute=slots.get("clock_minute"),
            ambiguous_period=bool(slots.get("ambiguous_period")),
        )
        self._remember_reminder(user_id, reminder, command_for_context, text)
        await self._respond(
            user_id,
            reminder_confirmation(
                format_due_at(reminder["due_at"]),
                content,
                self._reminder_row_target_label(reminder),
            ),
            intent="create_reminder",
            action_status="completed",
            reminder_id=int(reminder["id"]),
            card=self._reminder_card(reminder),
        )
        return True

    def _resolve_person_target(
        self,
        scope_id: str,
        proposal: AssistantCommand,
        text: str,
    ) -> str | None:
        if self._mention_targets:
            if proposal.target_person_name:
                for target in self._mention_targets:
                    if not target.get("display_name"):
                        target["display_name"] = proposal.target_person_name.strip()
            return None
        if self._plain_person_target is not None:
            return None
        target_names = [
            str(item.get("display_name") or "")
            for item in self._mention_targets
            if isinstance(item, dict)
        ]
        is_reminder_request = has_explicit_reminder_intent(
            text,
            target_names=target_names,
        )
        if not is_reminder_request:
            return None
        ignored_names = {
            "我",
            "你",
            "使用者",
            "今天",
            "明天",
            "後天",
            "今晚",
            "凌晨",
            "早上",
            "上午",
            "中午",
            "下午",
            "晚上",
            "記得",
        }
        proposed_name = proposal.target_person_name.strip()
        proposed_compact = re.sub(r"[\s@＠._\-]+", "", proposed_name).casefold()
        text_compact = re.sub(r"[\s@＠._\-]+", "", text).casefold()
        name = (
            proposed_name
            if proposed_name not in ignored_names
            and proposed_compact
            and proposed_compact in text_compact
            else ""
        )
        if not name:
            return None
        if scope_id.startswith(("C", "R")):
            matches = self.database.find_chat_members(scope_id, name)
            if len(matches) > 1:
                return name
            if len(matches) == 1:
                member = matches[0]
                self._plain_person_target = {
                    "user_id": str(member["member_user_id"]),
                    "display_name": str(member["display_name"]),
                    "source": "name",
                }
                return None
        self._plain_person_target = {
            "user_id": "",
            "display_name": name,
            "source": "literal",
        }
        return None

    def _current_person_target(self) -> dict[str, str] | None:
        if self._mention_targets:
            return self._mention_targets[0]
        return self._plain_person_target

    def _person_aware_reminder_text(self, text: str) -> str:
        """Rewrite only the routing copy so existing reminder parsing stays deterministic."""
        target = self._current_person_target()
        name = str((target or {}).get("display_name") or "").strip()
        if not has_explicit_reminder_intent(text, target_names=[name] if name else []):
            return text
        rewritten = remove_person_from_text(text, name) if name else text
        rewritten = re.sub(
            r"((?:取消|刪除|移除|停止|把|將))\s*的",
            r"\1",
            rewritten,
            count=1,
        )
        rewritten = re.sub(
            r"(?<!\d)([0-9０-９一二兩三四五六七八九十]+)[.．。]"
            r"(?=\s*(?:提醒|通知|叫|敲|喊))",
            r"\1點",
            rewritten,
            count=1,
        )
        rewritten = re.sub(
            r"(?<!\d)([0-9０-９一二兩三四五六七八九十]+)[.．。]\s*$",
            r"\1點",
            rewritten,
            count=1,
        )
        if name and not self._has_destructive_intent(rewritten) and not any(
            term in rewritten
            for term in ("改到", "改成", "改為", "延到", "延後到", "換到")
        ):
            rewritten = re.sub(
                r"(提醒|通知|叫醒)(?!我)",
                r"\1我",
                rewritten,
                count=1,
            )
        return re.sub(r"\s+", " ", rewritten).strip()

    def _missing_reminder_time_prompt(
        self,
        content: str,
        *,
        period_text: str = "",
    ) -> str:
        recipient = self._reminder_target_label()
        prefix = f"{period_text}幾點" if period_text else "什麼時間"
        if recipient:
            return f"好，{prefix}提醒 {recipient} {content}？"
        return f"好，{prefix}提醒你{content}？"

    def _missing_reminder_content_prompt(self) -> str:
        recipient = self._reminder_target_label()
        if recipient:
            return f"好，要提醒 {recipient} 做什麼？"
        return "好，要提醒你做什麼？"

    def _reminder_target_label(self) -> str:
        target = self._current_person_target()
        if not target:
            return ""
        name = str(target.get("display_name") or "").strip()
        if not name:
            return ""
        return f"@{name}" if target.get("user_id") else name

    @staticmethod
    def _reminder_row_target_label(reminder: dict[str, Any]) -> str:
        name = str(
            reminder.get("target_display_name")
            or reminder.get("target_name")
            or ""
        ).strip()
        if not name:
            return ""
        return f"@{name}" if reminder.get("target_user_id") else name

    def _activate_reminder_target(self, reminder: dict[str, Any]) -> None:
        if self._mention_targets or self._plain_person_target:
            return
        user_id = str(reminder.get("target_user_id") or "")
        if not user_id:
            return
        self._plain_person_target = {
            "user_id": user_id,
            "display_name": str(
                reminder.get("target_display_name")
                or reminder.get("target_name")
                or "成員"
            ),
            "source": "reminder",
        }

    def _confirmed_echoed_reminder(self, user_id: str, text: str) -> str:
        """r134: 「…」 right after Nota asked 「…」 is
        that request, said by the user (2026-10-10, it was 「…」)."""

        if self._local_confirmation_decision(text) != "confirm" or not hasattr(
            self.database, "recent_conversation"
        ):
            return ""
        turns = self.database.recent_conversation(user_id, 4, max_age_seconds=1800)
        earlier = [turn for turn in turns if str(turn.get("role")) in {"user", "assistant"}]
        if earlier and str(earlier[-1].get("role")) == "user":
            earlier = earlier[:-1]  # the 「…」 itself
        if not earlier or str(earlier[-1].get("role")) != "assistant":
            return ""
        asked = " ".join(str(earlier[-1].get("content") or "").split())
        match = ECHOED_REMINDER_RE.fullmatch(asked)
        if match is None:
            return ""
        request = match.group("request").replace("提醒你", "提醒我")
        request = re.sub(r"^(?:在|於)", "", request).strip()
        command = parse_reminder_command(request)
        if command.action != "set" or command.due_at is None or not command.content:
            return ""
        return request

    def _remember_reminder(
        self,
        user_id: str,
        reminder: dict[str, Any],
        command: ReminderCommand,
        original_text: str,
    ) -> None:
        payload = {
            "reminder_id": int(reminder["id"]),
            "content": str(reminder["content"]),
            "due_at": str(reminder["due_at"]),
            "original_text": original_text,
            "clock_hour": command.clock_hour,
            "clock_minute": command.clock_minute,
            "ambiguous_period": command.ambiguous_period,
            "target_user_id": str(reminder.get("target_user_id") or ""),
            "target_display_name": str(
                reminder.get("target_display_name") or ""
            ),
            "target_name": str(reminder.get("target_name") or ""),
        }
        reminder_key = self._sender_scoped_key("last_reminder")
        self.database.set_conversation_context(
            user_id,
            reminder_key,
            payload,
        )
        # r144: 「…」 said again tells what their 早上 means.
        self._observe_time(user_id, original_text, reminder)
        if hasattr(self.database, "set_dialogue_reference"):
            self.database.set_dialogue_reference(
                user_id,
                reminder_key,
                reminder_id=int(reminder["id"]),
                payload=payload,
            )

    async def _handle_reminder_followup(self, user_id: str, text: str) -> bool:
        if not self._is_context_time_reply(text):
            return False
        context = self.database.get_conversation_context(
            user_id, self._sender_scoped_key("last_reminder")
        )
        if not context:
            return False
        reminder = self.database.get_reminder(int(context["reminder_id"]), user_id)
        if (
            not reminder
            or reminder.get("user_id") != user_id
            or reminder.get("status") != "scheduled"
        ):
            return False
        self._activate_reminder_target(reminder)
        due_at, error = parse_reminder_followup(
            text,
            previous_due_at=str(reminder["due_at"]),
            clock_hour=context.get("clock_hour"),
            clock_minute=context.get("clock_minute"),
            ambiguous_period=bool(context.get("ambiguous_period")),
        )
        if due_at is None and not error:
            return False
        if error:
            await self._respond(
                user_id,
                error,
                intent="update_reminder",
                action_status="clarifying",
            )
            return True
        updated = self.database.reschedule_reminder(
            int(reminder["id"]),
            user_id,
            due_at,
        )
        if updated is None:
            current = self.database.get_reminder(int(reminder["id"]), user_id)
            if current and current.get("status") == "queued":
                await self._respond(
                    user_id,
                    "這項提醒正在傳送，現在來不及改期。",
                    intent="update_reminder",
                    action_status="unavailable",
                )
            else:
                await self._respond(
                    user_id,
                    "這項提醒已經發送或取消。",
                    intent="update_reminder",
                    action_status="unavailable",
                )
            return True
        followup_command = ReminderCommand(
            action="reschedule",
            due_at=due_at,
            clock_hour=context.get("clock_hour"),
            clock_minute=context.get("clock_minute"),
            ambiguous_period=bool(context.get("ambiguous_period")),
        )
        self._remember_reminder(user_id, updated, followup_command, text)
        await self._respond(
            user_id,
            reminder_update_confirmation(
                format_due_at(updated["due_at"]),
                updated["content"],
                self._reminder_row_target_label(updated),
                repeat=self._repeat_label(updated),
            ),
            intent="update_reminder",
            action_status="completed",
            reminder_id=int(updated["id"]),
            card=self._reminder_card(updated, updated=True),
        )
        return True

    async def _handle_quoted_reminder(
        self,
        event: dict[str, Any],
        user_id: str,
        text: str,
    ) -> bool:
        """Put the reminder a quote-reply points at into context.

        Live 2026-09-29: the user quote-replied 「…」 to Nota's
        confirmation of the 19:00 reminder. Nothing recorded that
        confirmation's message id, the previous turn was a lookup, so no
        reminder was in context and the bare 「…」 fell back to the note
        just looked up (r95 now asks before deleting it). main.py resolves
        such a quote through outbound_reminder_messages. A scheduled
        reminder becomes last_reminder and passes the "previous turn was
        about reminders" gate, so the existing cancel and reschedule
        flows act on exactly it. A reminder already sent or cancelled gets
        a plain answer to a cancel request. Returns True when it replied.
        """

        quoted_id = event.get("_quoted_reminder_id")
        if quoted_id is None or not hasattr(self.database, "get_reminder"):
            return False
        reminder = self.database.get_reminder(int(quoted_id), user_id)
        if reminder is None or reminder.get("user_id") != user_id:
            return False
        # The quote says what this message is about: it does not answer an
        # open delete question (r95).
        self.database.clear_pending_cancel(user_id)
        status = str(reminder.get("status") or "")
        if status == "scheduled":
            self._quoted_reminder_id = int(reminder["id"])
            due_local = datetime.fromisoformat(str(reminder["due_at"])).astimezone(TAIPEI)
            self._remember_reminder(
                user_id,
                reminder,
                ReminderCommand(
                    action="reschedule",
                    due_at=due_local,
                    clock_hour=due_local.hour,
                    clock_minute=due_local.minute,
                ),
                str(reminder.get("content") or ""),
            )
            if self._has_destructive_intent(text):
                # The quote already names the reminder, so a cancel request
                # needs no model reading (same precedent as the quoted-note
                # shortcut in _handle_text). A storage-only target (「…
                # 」) is declined there and routed as usual.
                return await self._handle_natural_reminder_cancel(user_id, text)
            return False
        if not self._has_destructive_intent(text):
            return False
        await self._respond(
            user_id,
            "這項提醒正在傳送，現在來不及取消。"
            if status in {"queued", "leased", "sending"}
            else "這項提醒已經發送或取消。",
            intent="cancel_reminder",
            action_status="unavailable",
        )
        return True

    async def _handle_natural_reminder_cancel(
        self,
        user_id: str,
        text: str,
    ) -> bool:
        normalized = re.sub(r"\s+", "", text)
        if not self._has_destructive_intent(normalized):
            return False
        has_storage_target = any(term in normalized for term in STORAGE_TARGET_TERMS)
        has_reminder_target = any(term in normalized for term in REMINDER_TARGET_TERMS)
        if has_storage_target and not has_reminder_target:
            return False
        reminders = self.database.list_pending_reminders(user_id)
        if not reminders:
            if has_reminder_target:
                await self._respond(
                    user_id,
                    "目前沒有符合的待處理提醒。",
                    intent="cancel_reminder",
                    action_status="unavailable",
                )
                return True
            return False
        # r135: 「…」「…」「…」「…」 -- the one just
        # set, said without naming it (2026-10-06: 「…」 → 「…」).
        generic_cancel = bool(GENERIC_CANCEL_RE.fullmatch(normalized.rstrip("。.!！~～")))
        quoted = [
            item for item in reminders if int(item["id"]) == self._quoted_reminder_id
        ]
        if quoted:
            matches = quoted
            reminder_domain_claimed = True
        elif generic_cancel:
            context = self.database.get_conversation_context(
                user_id, self._sender_scoped_key("last_reminder")
            )
            if not context:
                return False
            reminder_id = int(context.get("reminder_id") or 0)
            matches = [item for item in reminders if int(item["id"]) == reminder_id]
            reminder_domain_claimed = bool(matches)
        else:
            day_offset = next(
                (
                    offset
                    for word, offset in (("大後天", 3), ("今天", 0), ("明天", 1), ("後天", 2))
                    if word in normalized
                ),
                None,
            )
            query = self._local_cancel_query(normalized) or ""
            query = re.sub(
                r"(?:大後天|今天|明天|後天|的|提醒|鬧鐘|通知|我|了|掉)",
                "",
                query,
            )
            target_date = (
                datetime.now(TAIPEI).date() + timedelta(days=day_offset)
                if day_offset is not None
                else None
            )
            ranked: list[tuple[float, dict[str, Any]]] = []
            content_ranked: list[tuple[float, dict[str, Any]]] = []
            for item in reminders:
                due_date = datetime.fromisoformat(str(item["due_at"])).astimezone(
                    TAIPEI
                ).date()
                content = re.sub(r"\s+", "", str(item["content"]))
                if not query:
                    score = 0.5
                elif query in content or content in query:
                    score = 1.0
                else:
                    score = SequenceMatcher(None, query, content).ratio()
                if score >= 0.72:
                    content_ranked.append((score, item))
                if target_date is not None and due_date != target_date:
                    continue
                if score >= 0.45:
                    ranked.append((score, item))
            ranked.sort(key=lambda pair: pair[0], reverse=True)
            content_ranked.sort(key=lambda pair: pair[0], reverse=True)
            reminder_domain_claimed = has_reminder_target or bool(content_ranked)

            # A date word can be wrong while the reminder subject is still unambiguous.
            # Keep the request in the reminder domain instead of leaking it into note search.
            if not ranked and len(content_ranked) == 1:
                ranked = content_ranked
            elif not ranked and len(content_ranked) > 1:
                choices = "、".join(
                    f"{format_due_at(item['due_at'])}的{item['content']}"
                    for _, item in content_ranked[:3]
                )
                await self._respond(
                    user_id,
                    f"我找到幾個同名提醒：{choices}。請告訴我要取消哪一個。",
                    intent="cancel_reminder",
                    action_status="clarifying",
                    card=self._reminder_list_card(
                        [item for _, item in content_ranked[:3]], title="要取消哪一個？",
                        tap_to_cancel=True,
                    ),
                )
                return True
            matches = [ranked[0][1]] if ranked else []
            if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.12:
                choices = "、".join(
                    f"{format_due_at(item['due_at'])}的{item['content']}"
                    for _, item in ranked[:3]
                )
                await self._respond(
                    user_id,
                    f"我找到幾個相近提醒：{choices}。請告訴我要取消哪一個。",
                    intent="cancel_reminder",
                    action_status="clarifying",
                    card=self._reminder_list_card(
                        [item for _, item in ranked[:3]], title="要取消哪一個？",
                        tap_to_cancel=True,
                    ),
                )
                return True
        if not matches:
            if reminder_domain_claimed:
                await self._respond(
                    user_id,
                    "目前沒有符合的待處理提醒。",
                    intent="cancel_reminder",
                    action_status="unavailable",
                )
                return True
            return False
        reminder = matches[0]
        self._activate_reminder_target(reminder)
        cancelled = self.database.cancel_reminder(int(reminder["id"]), user_id)
        if not cancelled:
            current = self.database.get_reminder(int(reminder["id"]), user_id)
            reply = (
                "這項提醒正在傳送，現在來不及取消。"
                if current and current.get("status") == "queued"
                else "這項提醒已經發送或取消。"
            )
            await self._respond(
                user_id,
                reply,
                intent="cancel_reminder",
                action_status="unavailable",
            )
            return True
        self._clear_last_reminder(user_id)
        await self._respond(
            user_id,
            # r135: as 「…」 says it, link apart, with its card.
            self._cancelled_text(reminder),
            intent="cancel_reminder",
            action_status="completed",
            card=self._cancelled_card(reminder),
        )
        return True

    def _select_pending_reminder(
        self,
        user_id: str,
        command: ReminderCommand,
    ) -> dict[str, Any] | None:
        reminders = self.database.list_pending_reminders(user_id)
        if not reminders:
            return None
        for reminder in reminders:
            if int(reminder["id"]) == self._quoted_reminder_id:
                return reminder
        query = re.sub(r"\s+", "", command.query).strip()
        if not query:
            return reminders[0]
        best: dict[str, Any] | None = None
        best_score = 0.0
        for reminder in reminders:
            content = re.sub(r"\s+", "", str(reminder["content"]))
            if query in content or content in query:
                score = 1.0
            else:
                score = SequenceMatcher(None, query, content).ratio()
            if score > best_score:
                best = reminder
                best_score = score
        return best if best_score >= 0.35 else None

    def _store_temporal_note(self, user_id: str, note_id: int, text: str) -> None:
        if not hasattr(self.database, "create_temporal_item"):
            return
        resolution = resolve_temporal_item(text)
        if resolution is None:
            return
        self.database.create_temporal_item(
            user_id=user_id,
            note_id=note_id,
            item_type="task",
            title=resolution.title,
            start_at=resolution.start_at,
            due_at=resolution.due_at,
            all_day=resolution.all_day,
            timezone=resolution.timezone,
            original_expression=resolution.original_expression,
            confidence=0.85,
        )

    def _schedule_query(
        self,
        user_id: str,
        text: str,
        *,
        target_kind: str = "unknown",
    ) -> tuple[str, list[dict[str, Any]]] | None:
        if not hasattr(self.database, "reminders_between"):
            return None
        text = _LINK_IN_TEXT_RE.sub(" ", text)  # r135
        if not any(marker in text for marker in SCHEDULE_TOPIC_TERMS):
            return None
        day = schedule_day(text, datetime.now(TAIPEI))  # r156: 「…」「…」 too
        if day is None:
            return None
        when, label = day
        return label, self._schedule_items(user_id, when, when, target_kind=target_kind)

    def _schedule_items(
        self, user_id: str, first: date, last: date, *, target_kind: str = "unknown"
    ) -> list[dict[str, Any]]:
        """The reminders and plans from the first day to the last."""

        start = datetime(first.year, first.month, first.day, tzinfo=TAIPEI)
        end = datetime(last.year, last.month, last.day, tzinfo=TAIPEI) + timedelta(days=1)
        schedule_items: list[dict[str, Any]] = []
        if target_kind != "task":
            reminders = self.database.reminders_between(user_id, start, end)
            schedule_items.extend(
                {**item, "schedule_kind": "reminder"} for item in reminders
            )
        if target_kind != "reminder" and hasattr(
            self.database,
            "temporal_items_between",
        ):
            schedule_items.extend(
                {
                    **item,
                    "content": item.get("title") or item.get("content") or "未命名事項",
                    "schedule_kind": item.get("item_type") or "task",
                }
                for item in self.database.temporal_items_between(user_id, start, end)
            )
        schedule_items.sort(
            key=lambda item: str(
                item.get("due_at") or item.get("start_at") or start.isoformat()
            )
        )
        return schedule_items

    async def _plans_as_read(self, user_id: str, text: str, period: str) -> bool:
        """r179: a question about plans, for the days the model read. Its
        period was dropped and the words read again, and 「…」 got 「…
」."""

        days = period_dates(period)
        if days is None or not hasattr(self.database, "reminders_between"):
            return False
        first, last = days
        if first == last:
            first = last = day_as_said(text, first)
        if (last - first).days > MAX_PLAN_DAYS:
            return False

        def said(day: date) -> str:
            return f"{day.month}/{day.day}（{'一二三四五六日'[day.weekday()]}）"

        label = said(first) if first == last else f"{said(first)}到 {said(last)}"
        await self._answer_schedule(
            schedule=(label, self._schedule_items(user_id, first, last)), user_id=user_id)
        return True

    @staticmethod
    def _format_schedule_item(item: dict[str, Any]) -> str:
        content = str(item.get("content") or item.get("title") or "未命名事項")
        if bool(item.get("all_day")):
            return content
        due_at = item.get("due_at") or item.get("start_at")
        if due_at:
            return f"{format_due_at(str(due_at))}：{content}"
        return content

    async def _cancel_reminder_by_id(self, user_id: str, reminder_id: int) -> None:
        """r106 「…」 from a reminder card: the same outcomes as
        cancelling that reminder in words, found in this chat only."""

        reminder = self.database.get_reminder(reminder_id, user_id)
        if reminder is None:
            await self._respond(
                user_id, "找不到這個提醒。", intent="cancel_reminder", action_status="unavailable"
            )
            return
        if self.database.cancel_reminder(reminder_id, user_id):
            self._clear_last_reminder(user_id)
            await self._respond(
                user_id,
                self._cancelled_text(reminder),
                intent="cancel_reminder",
                action_status="completed",
                card=self._cancelled_card(reminder),
            )
            return
        current = self.database.get_reminder(reminder_id, user_id)
        reply = (
            "這項提醒正在傳送，現在來不及取消。"
            if current and current.get("status") == "queued"
            else "這項提醒已經發送或取消。"
        )
        await self._respond(user_id, reply, intent="cancel_reminder", action_status="unavailable")

    async def _reschedule_from_picker(self, user_id: str, reminder_id: int, chosen: str) -> None:
        try:
            due = datetime.strptime(chosen, "%Y-%m-%dT%H:%M").replace(tzinfo=TAIPEI)
        except ValueError:
            await self._respond(
                user_id,
                "沒有收到新的時間，請再按一次「改時間」。",
                intent="update_reminder",
                action_status="clarifying",
            )
            return
        if due <= datetime.now(TAIPEI):
            await self._respond(
                user_id,
                "這個時間已經過了，請選之後的時間。",
                intent="update_reminder",
                action_status="clarifying",
            )
            return
        if self.database.get_reminder(reminder_id, user_id) is None:
            await self._respond(
                user_id, "找不到這個提醒。", intent="update_reminder", action_status="unavailable"
            )
            return
        updated = self.database.reschedule_reminder(reminder_id, user_id, due)
        if updated is None:
            current = self.database.get_reminder(reminder_id, user_id)
            reply = (
                "這項提醒正在傳送，現在來不及改期。"
                if current and current.get("status") == "queued"
                else "這項提醒已經發送或取消。"
            )
            await self._respond(
                user_id, reply, intent="update_reminder", action_status="unavailable"
            )
            return
        await self._respond(
            user_id,
            reminder_update_confirmation(
                format_due_at(updated["due_at"]),
                updated["content"],
                self._reminder_row_target_label(updated),
                repeat=self._repeat_label(updated),
            ),
            intent="update_reminder",
            action_status="completed",
            reminder_id=int(updated["id"]),
            card=self._reminder_card(updated, updated=True),
        )

    async def _snooze(self, user_id: str, minutes: int, words: str) -> None:
        """r107: 「…」's 10 分鐘後 / 1 小時後 -- a new reminder with the
        same words, confirmed with its own card."""

        words = words.strip()[:200]
        if not words:
            return
        due = datetime.now(TAIPEI) + timedelta(minutes=minutes)
        reminder = self.database.create_reminder(
            user_id=user_id, source_line_message_id=None, content=words, due_at=due
        )
        await self._respond(
            user_id,
            reminder_confirmation(format_due_at(reminder["due_at"]), reminder["content"]),
            intent="create_reminder",
            action_status="completed",
            reminder_id=int(reminder["id"]),
            card=self._reminder_card(reminder),
        )

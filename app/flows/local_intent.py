"""What a short message means, decided on the Pi without a model: a yes or
no, a time or a day answering a question, a cancel, a lookup."""

from __future__ import annotations

import re
from typing import Any

from app.intent_evidence import (
    has_explicit_delivery_intent,
    has_explicit_search_intent,
)
from app.policy import DialoguePolicy, explicit_delivery_requested
from app.reminder_repeat import days_answer
from app.reminders import (
    _parse_number,
)

# The delete question is 「…」嗎？」, so a bare 「…」 answers it as
# "call it off" (see _local_confirmation_decision), not as a yes.
CONFIRM_WORDS = {
    "確認",
    "確定",
    "確認取消",
    "確定取消",
    "刪除",
    "好",
    "好的",
    "可以",
    "對",
    "是",
    "沒錯",
    # r134: how people say yes.
    "是的",
    "對啊",
    "對阿",
    "對的",
    "好啊",
    "好阿",
    "嗯",
    "恩",
    "嗯嗯",
    "ok",
    "okay",
    "沒問題",
}
REJECT_CONFIRMATION_PHRASES = (
    "不要",
    "不是",
    "不對",
    "不要取消",
    "不取消",
    "不要刪",
    "別刪",
    "先不要",
    "不要了",
    "算了",
    "不用了",
    "保留",
    "留著",
)
DESTRUCTIVE_TERMS = (
    "取消",
    "刪除",
    # r133: 「…」「…」 and other plain ways of deleting.
    "刪",
    "清掉",
    "丟掉",
    "砍掉",
    "停掉",
    "關掉",
    "移除",
    "刪掉",
    "拿掉",
    "停止",
    "不要了",
    "不用了",
    "不用提醒",
    "不用再提醒",
    "不要提醒",
    "不要再提醒",
    "別提醒",
)


class LocalIntent:
    async def _confirmation_decision(self, text: str) -> str:
        local = self._local_confirmation_decision(text)
        if local is not None:
            return local
        understanding = await self.gemini.understand_confirmation(text)
        return understanding.decision

    @staticmethod
    def _has_destructive_intent(text: str) -> bool:
        normalized = re.sub(r"\s+", "", text)
        if normalized.startswith(("不要忘記", "別忘記", "別忘了")):
            return False
        return any(term in normalized for term in DESTRUCTIVE_TERMS) or bool(
            re.search(r"不要(?!忘)[^。！？?，,]{1,12}了[。！!]*$", normalized)
        )

    @staticmethod
    def _is_days_reply(text: str, active_task: dict[str, Any] | None) -> bool:
        """r140: 「…」「…」「…」 while a series waits for its days."""

        return (
            active_task is not None
            and active_task.get("task_type") == "create_reminder"
            and "days" in list(active_task.get("missing_slots") or [])
            and days_answer(text) is not None
        )

    @classmethod
    def _is_task_answer(cls, text: str, active_task: dict[str, Any] | None) -> bool:
        """r140: an answer to Nota's own question about the reminder being
        set -- the days, or what to remind -- taken without asking a model."""

        if active_task is None or active_task.get("task_type") != "create_reminder":
            return False
        if cls._is_days_reply(text, active_task):
            return True
        missing = list(active_task.get("missing_slots") or [])
        restated = getattr(cls, "_restated_content", None)
        if "due_at" in missing and callable(restated) and restated(
            dict(active_task.get("slots") or {}), text
        ):
            # r156: the reminder being asked about, said again corrected
            # (one word corrected): its new words, then the time is asked again.
            return True
        return missing == ["content"] and cls._is_context_content_reply(text)

    @staticmethod
    def _is_context_content_reply(text: str) -> bool:
        """r133: what a reminder is about, said on its own after 「…」
        -- not a question, not 取消／算了, not another request."""

        compact = re.sub(r"\s+", "", text)
        if not compact or len(compact) > 80 or LocalIntent._is_active_task_cancel(compact):
            return False
        if compact.endswith(("嗎", "?", "？")):
            return False
        if re.search(r"什麼|怎麼|為什麼|哪[裡個些]", compact):
            return False
        if DialoguePolicy.is_reaction(compact):
            return False
        return not (
            has_explicit_search_intent(compact)
            or has_explicit_delivery_intent(compact)
            or re.search(r"(?:刪除|刪掉|取消|保存|存起來|記下來|訂閱行事曆)", compact)
        )

    @staticmethod
    def _is_active_task_cancel(text: str) -> bool:
        normalized = re.sub(r"[\s，,。.!！?？]", "", text)
        return normalized in {
            "取消",
            "算了",
            "不要了",
            "不用了",
            "先不要",
            "先取消",
            "不設了",
        }

    @staticmethod
    def _is_context_time_reply(text: str) -> bool:
        normalized = LocalIntent._time_reply_core(text)  # r134: 「…」
        temporal = re.search(
            r"(?:今天|明天|後天|今晚|凌晨|早上|上午|中午|下午|傍晚|晚上|"
            r"[0-9０-９一二兩三四五六七八九十百〇零]+(?:[:：.．點時]"
            r"[0-9０-９一二兩三四五六七八九十百〇零]*|點半))",
            normalized,
        )
        if not temporal:
            return False
        if any(
            phrase in normalized
            for phrase in ("我是說", "不是", "應該是", "改成", "改到", "改為", "時間是")
        ):
            return True
        return bool(
            re.fullmatch(
                r"(?:今天|明天|後天|今晚)?"
                r"(?:凌晨|早上|上午|中午|下午|傍晚|晚上)?"
                r"(?:[0-9０-９一二兩三四五六七八九十百〇零]+"
                # r134: 「…」 too.
                r"(?:[:：.．點時][0-9０-９一二兩三四五六七八九十百〇零]*分?|點半)?)?",
                normalized,
            )
        )

    @staticmethod
    def _day_and_period(date_text: str, period_text: str) -> str:
        """「…」+「…」 is 「…」; 「…」 is both, said once."""

        if date_text and period_text and (period_text in date_text or date_text in period_text):
            return max(date_text, period_text, key=len)
        return f"{date_text}{period_text}"

    @staticmethod
    def _is_bare_hour_reply(text: str, active_task: dict[str, Any] | None) -> bool:
        """r134: 「…」「…」「…」 answering 「…」 -- only while a
        reminder is waiting for its time; a number elsewhere is not a time."""

        if (
            active_task is None
            or active_task.get("task_type") != "create_reminder"
            or "due_at" not in list(active_task.get("missing_slots") or [])
        ):
            return False
        compact = LocalIntent._time_reply_core(text)
        match = re.fullmatch(r"([0-9０-９]{1,2}|[一二兩三四五六七八九十]{1,3})[.．。]?", compact)
        if match is None:
            return False
        return 0 <= _parse_number(match.group(1)) <= 24

    @staticmethod
    def _time_reply_core(text: str) -> str:
        """「…」「…」「…」 -- the time, without how it was said."""

        compact = re.sub(r"\s+", "", text)
        compact = re.sub(r"^(?:那就|那|就|嗯|恩|喔)+", "", compact)
        return re.sub(
            r"(?:好了|就好|好嗎|可以嗎|可以|吧|喔|哦|啦|囉|唷|呀|啊|耶|～|~|！|!)+$", "", compact
        ) or compact

    @staticmethod
    def _local_confirmation_decision(text: str) -> str | None:
        normalized = re.sub(r"[\s，,。.!！?？：:；;]", "", text).lower()
        if any(
            re.sub(r"[\s，,。.!！?？：:；;]", "", phrase).lower() in normalized
            for phrase in REJECT_CONFIRMATION_PHRASES
        ):
            return "reject"
        if normalized == "取消":
            return "reject"
        if normalized in CONFIRM_WORDS:
            return "confirm"
        if any(word in normalized for word in ("取消掉", "刪掉", "刪除掉")):
            return "confirm"
        if normalized.startswith(("好", "對", "是", "沒錯", "可以", "麻煩", "幫我")) and any(
            word in normalized for word in ("取消", "刪除", "刪掉")
        ):
            return "confirm"
        return None

    @staticmethod
    def _wants_media(text: str) -> bool:
        return explicit_delivery_requested(text)

    @staticmethod
    def _implicit_original_request(text: str) -> bool:
        """Detect a historical artifact lookup without requiring a keyword.

        Users often say「…」instead of spelling out
       「…」.  Treat that sentence as a request to retrieve the previous
        artifact only when it is a historical search, not a question about its
        contents or a new save/delete/reminder command.  The matched result's
        actual kind is checked by ``_answer_query`` before anything is sent.
        """

        compact = re.sub(r"\s+", "", text or "")
        if not compact or not has_explicit_search_intent(compact):
            return False
        if DialoguePolicy.is_information_question(compact):
            return False
        if DialoguePolicy.has_explicit_save_intent(compact):
            return False
        if LocalIntent._has_destructive_intent(compact):
            return False
        historical = any(
            marker in compact
            for marker in ("之前", "以前", "上次", "曾經", "剛才", "剛剛")
        )
        transfer = any(
            marker in compact
            for marker in ("傳", "發", "寄", "送", "交", "上傳")
        )
        return historical and transfer

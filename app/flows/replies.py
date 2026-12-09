"""Sending replies on LINE: the free reply token first, then pushes; and
keeping internal details out of what the user sees."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

from app import call_timing, cards, sent_messages
from app.dialogue import validate_user_response
from app.flows.shared import _UNSET_RETRY_KEY
from app.services.line import extract_sent_message_id

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

_INTERNAL_RESPONSE_TERMS = (
    "Telegram 儲存",
    "專用儲存聊天室",
    "SQLite 資料庫",
    "樹莓派的 SQLite",
    "候選資料",
    "候選內容",
    "證據審查",
    "matching_note_ids",
    "note_id",
    "檔案路徑",
    "後台",
    "提示詞",
    "system prompt",
    "/opt/ai-notebook",
)
_INTERNAL_RESPONSE_PATTERNS = (
    re.compile(
        r"(?:telegram|sqlite|資料庫).{0,25}(?:儲存|保存|位置|路徑|聊天室|database)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:資料庫|後台).{0,20}(?:欄位|索引|路徑|位置|保存)", re.IGNORECASE),
)
# A model response meant for a Traditional Chinese-speaking user should be
# predominantly Han characters. A model that leaks raw internal reasoning
# (an English sentence, not a translation failure) instead of the requested
# short Chinese explanation fails this by a wide margin -- a real
# 2026-08-18 production case sent "User indicates they do not want the
# previously selected item but does not specify what they want instead."
# to the user verbatim. This is a structural check (how much of the text is
# Chinese), not a list of specific bad phrases, so it catches any such leak
# regardless of wording or which provider produced it.
_CJK_CHARACTER_RE = re.compile(r"[一-鿿㐀-䶿]")
_MIN_CHINESE_CHARACTER_RATIO = 0.3
# How long an inbound LINE reply token stays usable. Replies are free and
# unmetered; pushes consume the account's monthly quota. Everything that
# spends this token is therefore competing for the one free send this
# message gets, so the window is named here rather than left as a literal:
# Settings.slow_response_notice_seconds is validated against it (a notice
# fired before the token expires spends that free send on a placeholder and
# forces the real answer onto the metered push channel).
REPLY_TOKEN_MAX_AGE_SECONDS = 55.0


class Replies:
    async def _respond(
        self,
        user_id: str,
        text: str,
        *,
        intent: str | None = None,
        action_status: str | None = None,
        note_id: int | None = None,
        reminder_id: int | None = None,
        card: dict[str, Any] | None = None,
        clocks: bool = True,
    ) -> None:
        call_timing.set_outcome(intent, action_status)
        # r177: clocks=False for what the reading model or the program wrote.
        response = validate_user_response(text, clocks=clocks)
        if card is None and intent == "search" and action_status == "unavailable":
            # r107: the fixed 「…」 reply as the 查不到 card.
            card = self._not_found_card(response)
        if self._source_message_id and hasattr(
            self.database,
            "save_response_receipt",
        ):
            receipt = self.database.save_response_receipt(
                user_id=user_id,
                source_message_id=self._source_message_id,
                response_text=response,
                intent=intent,
                action_status=action_status,
            )
            response = str(receipt["response_text"])
        self._record_assistant_response(
            user_id,
            response,
            intent=intent,
            action_status=action_status,
        )
        await self._push_response_text(
            user_id,
            response,
            intent=intent,
            note_id=note_id,
            reminder_id=reminder_id,
            card=card,
        )

    def _record_outbound_note_message(
        self,
        scope_id: str,
        sent: dict[str, Any] | None,
        note_id: int | None,
    ) -> None:
        if note_id is None:
            return
        message_id = extract_sent_message_id(sent)
        if not message_id or not hasattr(self.database, "record_outbound_note_message"):
            return
        try:
            self.database.record_outbound_note_message(scope_id, message_id, note_id)
        except Exception:
            LOGGER.warning(
                "Could not record outbound note-confirmation message id",
                exc_info=True,
            )

    def _remember_sent(
        self, scope_id: str, sent: dict[str, Any] | None, texts: list[str]
    ) -> None:
        """r173: what was sent, by LINE id, for a reply that quotes it."""

        sent_messages.remember(self.database, scope_id, sent, texts)

    def _record_outbound_reminder_message(
        self,
        scope_id: str,
        sent: dict[str, Any] | None,
        reminder_id: int | None,
    ) -> None:
        """Remember which reminder a sent confirmation was about, so a LINE
        quote-reply to it can act on exactly that reminder (r96)."""

        if reminder_id is None:
            return
        message_id = extract_sent_message_id(sent)
        if not message_id or not hasattr(self.database, "record_outbound_reminder_message"):
            return
        try:
            self.database.record_outbound_reminder_message(scope_id, message_id, reminder_id)
        except Exception:
            LOGGER.warning(
                "Could not record outbound reminder-confirmation message id",
                exc_info=True,
            )

    async def _send_card(
        self,
        target: str,
        reply_token: str | None,
        response: str,
        card: dict[str, Any],
    ) -> dict[str, Any] | None:
        """r102: send the reply as a Flex card; None means "send the text".

        The text stays the source of truth (receipt, history, altText). A
        card that is too large, a client without card support, or LINE
        rejecting it all fall back to the text -- through the same reply
        token when LINE did not accept the card, since a rejected request
        does not use the token up."""

        if not cards.card_fits(card):
            LOGGER.warning("Card over the size limit; sending the text instead")
            return None
        message = cards.flex_message(response, card)
        try:
            if reply_token and hasattr(self.line, "reply_flex"):
                return await self.line.reply_flex(reply_token, message)
            if not reply_token and hasattr(self.line, "push_flex"):
                return await self.line.push_flex(
                    target, message, retry_key=self._response_retry_key
                )
        except Exception:
            LOGGER.warning("LINE did not take the card; sending the text", exc_info=True)
        return None

    async def _push_response_text(
        self,
        user_id: str,
        response: str,
        *,
        intent: str | None = None,
        note_id: int | None = None,
        reminder_id: int | None = None,
        card: dict[str, Any] | None = None,
    ) -> None:
        del intent
        self._final_response_started = True
        async with self._response_lock, call_timing.timed("line_send", "line"):
            target = self._line_target(user_id)
            mentions = list(self._mention_targets)
            if not mentions and self._plain_person_target:
                if self._plain_person_target.get("user_id"):
                    mentions = [self._plain_person_target]
            reply_token = self._take_reply_token()
            if card is not None and not mentions:
                sent = await self._send_card(target, reply_token, response, card)
                if sent is not None:
                    self._record_outbound_note_message(target, sent, note_id)
                    self._record_outbound_reminder_message(target, sent, reminder_id)
                    self._remember_sent(target, sent, [response])
                    return
            if reply_token:
                try:
                    if target.startswith(("C", "R")) and mentions and hasattr(
                        self.line,
                        "reply_text_with_mentions",
                    ):
                        sent = await self.line.reply_text_with_mentions(
                            reply_token,
                            response,
                            mentions,
                        )
                    elif hasattr(self.line, "reply_text"):
                        sent = await self.line.reply_text(reply_token, response)
                    else:
                        raise AttributeError("LINE client does not support reply messages")
                    self._record_outbound_note_message(target, sent, note_id)
                    self._record_outbound_reminder_message(target, sent, reminder_id)
                    self._remember_sent(target, sent, [response])
                    return
                except Exception:
                    LOGGER.warning(
                        "LINE reply failed; falling back to push",
                        exc_info=True,
                    )
            try:
                if target.startswith(("C", "R")) and mentions and hasattr(
                    self.line,
                    "push_text_with_mentions",
                ):
                    sent = await self.line.push_text_with_mentions(
                        target,
                        response,
                        mentions,
                        retry_key=self._response_retry_key,
                    )
                else:
                    sent = await self.line.push_text(
                        target,
                        response,
                        retry_key=self._response_retry_key,
                    )
            except TypeError as error:
                if "retry_key" not in str(error):
                    raise
                sent = await self.line.push_text(target, response)
            self._record_outbound_note_message(target, sent, note_id)
            self._record_outbound_reminder_message(target, sent, reminder_id)
            self._remember_sent(target, sent, [response])

    @staticmethod
    def _eligible_reply_token(event: dict[str, Any]) -> str | None:
        token = str(event.get("replyToken") or "").strip()
        if not token or event.get("_reply_token_consumed"):
            return None
        timestamp = event.get("timestamp")
        if timestamp in (None, ""):
            return token
        try:
            age_ms = datetime.now().timestamp() * 1000 - float(timestamp)
        except (TypeError, ValueError):
            return token
        return (
            token
            if -10_000 <= age_ms <= REPLY_TOKEN_MAX_AGE_SECONDS * 1000
            else None
        )

    def _take_reply_token(self) -> str | None:
        token = self._reply_token
        self._reply_token = None
        if token and self._current_event is not None:
            self._current_event["_reply_token_consumed"] = True
        return token

    def _line_target(self, user_id: str) -> str:
        return self._response_target or user_id

    async def _push_card_or_texts(
        self, user_id: str, texts: list[str], card: dict[str, Any] | None, note_id: int | None
    ) -> None:
        """r121: a found link or file as its card; when it cannot be one (no
        card support, a group mention, LINE refusing it), the texts as
        before -- the words, then the address on its own."""

        if card is not None:
            async with self._response_lock, call_timing.timed("line_send", "line"):
                target = self._line_target(user_id)
                person = self._plain_person_target or {}
                if not self._mention_targets and not person.get("user_id"):
                    self._final_response_started = True
                    reply_token = self._take_reply_token()
                    sent = await self._send_card(target, reply_token, "\n".join(texts), card)
                    if sent is not None:
                        self._record_outbound_note_message(target, sent, note_id)
                        self._remember_sent(target, sent, ["\n".join(texts)])
                        return
                    # A refused card leaves the reply token unused.
                    self._reply_token = reply_token
        await self._push_text_sequence(user_id, texts)

    async def _push_text_sequence(
        self,
        user_id: str,
        texts: list[str],
        *,
        retry_key: str | None = _UNSET_RETRY_KEY,
    ) -> None:
        self._final_response_started = True
        effective_retry_key = (
            self._response_retry_key if retry_key is _UNSET_RETRY_KEY else retry_key
        )
        async with self._response_lock, call_timing.timed("line_send", "line"):
            target = self._line_target(user_id)
            mentions = list(self._mention_targets)
            if not mentions and self._plain_person_target:
                if self._plain_person_target.get("user_id"):
                    mentions = [self._plain_person_target]
            reply_token = self._take_reply_token()
            if reply_token and hasattr(self.line, "reply_texts"):
                try:
                    sent = await self.line.reply_texts(
                        reply_token,
                        texts,
                        mentions=mentions if target.startswith(("C", "R")) else None,
                    )
                    self._remember_sent(target, sent, texts)
                    return
                except Exception:
                    LOGGER.warning(
                        "LINE multi-message reply failed; falling back to push",
                        exc_info=True,
                    )
            if hasattr(self.line, "push_texts"):
                try:
                    sent = await self.line.push_texts(
                        target,
                        texts,
                        retry_key=effective_retry_key,
                    )
                except TypeError as error:
                    if "retry_key" not in str(error):
                        raise
                    sent = await self.line.push_texts(target, texts)
                self._remember_sent(target, sent, texts)
                return
            for text in texts:
                sent = await self.line.push_text(target, text)
                self._remember_sent(target, sent, [text])

    @staticmethod
    def _sanitize_internal_response(text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return ""
        lowered = cleaned.casefold()
        if any(term.casefold() in lowered for term in _INTERNAL_RESPONSE_TERMS) or any(
            pattern.search(cleaned) for pattern in _INTERNAL_RESPONSE_PATTERNS
        ):
            return "目前沒有足夠的已保存資料可以回答；請再提供檔名、主題、時間或內容片段。"
        return cleaned

    @staticmethod
    def _looks_like_chinese_explanation(text: str) -> bool:
        stripped = re.sub(r"\s+", "", text)
        if not stripped:
            return True
        chinese_chars = len(_CJK_CHARACTER_RE.findall(stripped))
        return chinese_chars / len(stripped) >= _MIN_CHINESE_CHARACTER_RATIO

    @staticmethod
    def _clean_user_answer(text: str) -> str:
        cleaned = re.sub(r"[［\[]?記事\s*#?\d+[］\]]?", "", text)
        cleaned = re.sub(r"(?m)^\s*來源[:：].*$", "", cleaned)
        # r145: 「…」 too -- \w and \b count Chinese as word characters.
        cleaned = re.sub(r"(?<![A-Za-z0-9])#\d+(?!\d)", "", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        sanitized = Replies._sanitize_internal_response(cleaned)
        if sanitized and Replies._looks_like_english_prose(sanitized):
            return "找不到符合的內容。"
        return sanitized or "找不到符合的內容。"

    @staticmethod
    def _looks_like_english_prose(text: str) -> bool:
        """r133: an answer written in English, not one that is mostly a value
        -- a password, a code, a model name, a link (「…」
        was replaced by 「…」 for having few Chinese characters)."""

        words_only = re.sub(r"https?://\S+|\S+@\S+|\S*\d\S*", " ", text)
        words = re.findall(r"[A-Za-z]{2,}", words_only)
        chinese = len(_CJK_CHARACTER_RE.findall(text))
        return len(words) >= 5 and chinese < len(words) * 2

    @staticmethod
    def _cap_answer_length(text: str, limit: int = 220) -> str:
        """Bound a model-generated grounded answer as a deterministic backstop.

        grounded_answer_prompt already asks for a short, natural answer that
        omits internal fields, but nothing enforces that if the model
        doesn't fully comply — every other user-facing summary in this
        codebase has a hard cap (_short_user_summary); this is the
        equivalent for a full, possibly multi-sentence answer, where cutting
        to just the first sentence (as _short_user_summary does) would lose
        real content instead of only trimming genuine excess.
        """

        normalized = re.sub(r"\s+", " ", text).strip()
        if len(normalized) <= limit:
            return normalized
        truncated = normalized[:limit]
        boundary = max(
            (truncated.rfind(mark) for mark in "。！？!?，,"),
            default=-1,
        )
        if boundary >= limit * 0.5:
            return truncated[: boundary + 1]
        return truncated.rstrip("，,；;：: ") + "…"

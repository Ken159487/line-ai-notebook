"""「…」: what was said before stops being used (r164).

Item 7 of the open-source comparison (docs/ai/OSS_COMPARISON_2026-11-28.md):
the other projects have /reset or /new; Nota kept using the last twelve
turns and the summary of earlier ones (r158) until they aged out, so a new
topic right after another could still be read in its light.

「…」「…」「…」「…」 mark the moment
(conversation_contexts ``context_reset``): turns from before it no longer go
to the reader, the search rewrite, the summary or the ledger's 「…
」. The summary of earlier turns goes, and so do the things Nota was in
the middle of with this sender: a question it asked, a search being refined,
a reminder waiting for its time, a list of entries it offered. What is
kept is untouched: notes, reminders, entries, remembered facts (「…」
removes those), and 「…」 still finds older messages.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any

from app import cards
from app.flows.earlier import _moment

LOGGER = logging.getLogger(__name__)

RESET_KEY = "context_reset"
RESET_DAYS = 30
_FRESH_RE = re.compile(
    r"^(?:/reset|/new|/重新開始|/清除對話)$"
    r"|^(?:我們|好|那|來)?(?:重新開始|從頭開始聊|換個?話題|清除(?:對話|上下文|前面的對話|聊天內容)|"
    r"忘記剛剛(?:聊的|說的|的對話|講的)|剛剛(?:聊|說|講)的不算|前面(?:聊|說)的不算)"
    r"(?:吧|了|喔|好了|一下)?[。！!～~]*$"
)
# What Nota was in the middle of, per sender (_sender_scoped_key) and per chat.
_SENDER_KEYS = ("dialogue_state", "active_search", "last_search", "last_artifact",
                "last_reminder", "ledger_last", "ledger_pending", "ledger_batch",
                "pending_correction", "lookups")
_CHAT_KEYS = ("earlier_summary",)


def is_fresh_start(text: str) -> bool:
    return bool(_FRESH_RE.fullmatch(re.sub(r"\s+", "", text or "").lower()))


class FreshStart:
    """Mixed into Processor."""

    def _reset_at(self, user_id: str) -> datetime | None:
        if not hasattr(self.database, "get_conversation_context"):
            return None
        state = self.database.get_conversation_context(
            user_id, RESET_KEY, max_age_minutes=RESET_DAYS * 24 * 60
        )
        return _moment((state or {}).get("at")) if state else None

    def _since_reset(self, user_id: str, turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The turns said after the last 「…」 (all of them when none)."""

        reset = self._reset_at(user_id)
        if reset is None:
            return turns
        return [turn for turn in turns
                if (_moment(turn.get("created_at")) or reset) > reset]

    async def _start_fresh(self, user_id: str) -> None:
        now = datetime.now(UTC)
        database = self.database
        task = database.get_active_assistant_task(user_id) if hasattr(
            database, "get_active_assistant_task") else None
        if task is not None:
            database.finish_assistant_task(int(task["id"]), user_id, "superseded")
        for key in _SENDER_KEYS:
            database.clear_conversation_context(user_id, self._sender_scoped_key(key))
        for key in _CHAT_KEYS:
            database.clear_conversation_context(user_id, key)
        # The reply below is said after the mark, so it is the one turn kept.
        database.set_conversation_context(user_id, RESET_KEY, {"at": now.isoformat()})
        self._earlier = ""
        self._found_before = ""
        text = ("好，重新開始。前面聊的內容不會再拿來參考；"
                "存過的記事、提醒、帳和記得你的事都還在。")
        await self._respond(
            user_id, text, intent="fresh_start", action_status="completed",
            card=cards.fresh_start(icon_base=self.settings.public_base_url),
        )

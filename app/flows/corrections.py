"""What the user says Nota got wrong, kept so it can be fixed (r143).

Two ways in: words right after Nota answered (「…」「…」「…
」), and the 「…」 link under a card. Each is stored as a conversation
event (event_type "correction") with what the user had said and what Nota did;
after the link, the user's next message is stored too ("correction_detail"),
since it usually says what was meant. How Nota answers the message itself does
not change: scripts/find_misreads.py reads these for the next fix."""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from app.ledger_flow import INTENT as LEDGER_INTENT
from app.reminders import ReminderCommand

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

# Said at the start of a message, right after Nota answered. 「…」「…」
# only on their own or before a pause (「…」「…」 are not).
_PAUSE = r"(?:$|[，,。.、！!～~？?…\s]|啦|喔|哦|吧|耶|欸|唷)"
CORRECTION_RE = re.compile(
    rf"^(?:不是|不對|錯了|你錯了|搞錯了?|弄錯了?|聽錯了?|不是這個|不是那個|不是這樣|不是那樣"
    rf"|不是這筆|不是那筆|重來){_PAUSE}"
    r"|^(?:我是說|我說的是|我要的是|我是要|我不是要|我不是說|我是指|我指的是)"
)
# How long after Nota's answer such words count as about it.
CORRECTION_WINDOW = timedelta(minutes=10)
# After 「…」, how long the next message counts as saying what was meant.
WRONG_KEY = "pending_correction"
WRONG_WINDOW = timedelta(minutes=10)
WRONG_REPLIES = {
    "reminder": "收到，已記下這次的錯誤。這則提醒哪裡不對？可以直接說，"
    "例如「改成晚上九點」「內容是繳水費」；不需要了就說「取消」。",
    "note": "收到，已記下這次的錯誤。哪裡不對？可以直接說，"
    "例如「這不是記事，是要提醒我」；不需要這筆就說「刪除這筆」。",
    "search": "收到，已記下這次的錯誤。你要找的是什麼？換個說法描述就好，"
    "例如裡面有什麼、大概什麼時候存的。",
    "list": "收到，已記下這次的錯誤。哪裡不對？可以直接說，例如「少了明天開會的提醒」。",
    "ledger": "收到，已記下這次的錯誤。哪裡不對？可以直接說，"
    "例如「改成150」「那筆是交通」「刪掉」。",
}
REPLY_INTENTS = {
    "reminder": "update_reminder",
    "note": "clarify",
    "search": "search",
    "list": "list_reminders",
    "ledger": LEDGER_INTENT,  # so 「…」 goes to the entry, as after 記帳
}


def _moment(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        moment = value
    else:
        try:
            moment = datetime.fromisoformat(str(value))
        except ValueError:
            return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


class Corrections:
    def _last_exchange(self, user_id: str) -> dict[str, str] | None:
        """What the user said and what Nota answered just before the message
        being handled (which is already the newest turn), within the window."""

        turns = self.database.recent_conversation(
            user_id, limit=6, max_age_seconds=int(CORRECTION_WINDOW.total_seconds())
        )
        earlier = turns[:-1]
        replies = [i for i, turn in enumerate(earlier) if turn.get("role") == "assistant"]
        if not replies:
            return None
        reply_at = replies[-1]
        said = [turn for turn in earlier[:reply_at] if turn.get("role") == "user"]
        reply = str(earlier[reply_at].get("content") or "")
        return {
            "said_before": str(said[-1].get("content") or "") if said else "",
            "reply": reply[:600],
            "after_question": "yes" if reply.rstrip().endswith(("？", "?", "嗎")) else "",
        }

    def _record_correction(
        self,
        user_id: str,
        text: str,
        event_type: str,
        entities: dict[str, Any],
        source_message_id: str | None,
    ) -> None:
        self.database.add_conversation_event(
            user_id,
            "correction",
            text,
            event_type=event_type,
            entities=entities,
            source_message_id=f"{event_type}-{source_message_id}" if source_message_id else None,
        )

    def _note_correction(self, user_id: str, text: str, source_message_id: str | None) -> None:
        """Keep a message that says Nota got it wrong, or that follows a
        「…」. Never stops the message from being handled as usual."""

        try:
            key = self._sender_scoped_key(WRONG_KEY)
            pending = self.database.get_conversation_context(user_id, key)
            if pending is not None:
                self.database.clear_conversation_context(user_id, key)
                pressed = _moment(pending.get("at"))
                if pressed is not None and datetime.now(UTC) - pressed <= WRONG_WINDOW:
                    # r150: after 「…」 the words are searched
                    # for, never saved as a new note (_route_command).
                    self._says_what_to_find = pending.get("kind") == "search"
                    self._record_correction(
                        user_id,
                        text,
                        "correction_detail",
                        {"kind": pending.get("kind"), "item_id": pending.get("item_id")},
                        source_message_id,
                    )
                    return
            if not CORRECTION_RE.match(text.strip()):
                return
            exchange = self._last_exchange(user_id)
            if exchange is None:
                return
            self._record_correction(
                user_id, text, "correction", {"source": "said", **exchange}, source_message_id
            )
        except Exception:
            LOGGER.debug("Correction not kept", exc_info=True)

    def _wrong_item(self, user_id: str, kind: str, item_id: int) -> dict[str, Any]:
        """What the card was about, and it made the thing a next 「…」
        「…」 goes to."""

        if kind == "reminder" and item_id:
            reminder = self.database.get_reminder(item_id, user_id)
            if reminder is not None:
                if reminder.get("status") == "scheduled":
                    self._remember_reminder(user_id, reminder, ReminderCommand("set"), "")
                return {"content": str(reminder.get("content") or "")[:200],
                        "due_at": str(reminder.get("due_at") or ""),
                        "status": str(reminder.get("status") or "")}
        if kind == "note" and item_id:
            note = self.database.get_note_for_user(item_id, user_id)
            if note is not None:
                self._remember_artifact(user_id, item_id, str(note.get("kind") or "text"))
                return {"note_kind": str(note.get("kind") or ""),
                        "text": str(note.get("original_text") or note.get("summary") or "")[:200]}
        if kind == "ledger" and item_id and self.ledger.available():
            self.ledger._remember(user_id, item_id, how="recorded")
        return {}

    async def _wrong_pressed(
        self, user_id: str, kind: str, item_id: int, event_id: str | None
    ) -> None:
        """「…」 under a card: keep what the card showed and what came
        before it, ask what was meant, and take the next message as the answer."""

        try:
            exchange = self._last_exchange_before_now(user_id)
            item = self._wrong_item(user_id, kind, item_id)
            self._record_correction(
                user_id,
                "不對",
                "correction",
                {"source": "button", "kind": kind, "item_id": item_id, "item": item, **exchange},
                event_id,  # LINE may deliver the same tap twice
            )
            self.database.set_conversation_context(
                user_id,
                self._sender_scoped_key(WRONG_KEY),
                {"kind": kind, "item_id": item_id, "at": datetime.now(UTC).isoformat()},
            )
        except Exception:
            LOGGER.warning("Correction from the card was not kept", exc_info=True)
        await self._respond(
            user_id,
            WRONG_REPLIES.get(kind, WRONG_REPLIES["note"]),
            intent=REPLY_INTENTS.get(kind, "clarify"),
            action_status="clarifying",
        )

    def _last_exchange_before_now(self, user_id: str) -> dict[str, str]:
        """For a postback (not a turn of its own): the last thing said and
        Nota's answer to it."""

        turns = self.database.recent_conversation(user_id, limit=6)
        replies = [i for i, turn in enumerate(turns) if turn.get("role") == "assistant"]
        if not replies:
            return {}
        said = [turn for turn in turns[: replies[-1]] if turn.get("role") == "user"]
        return {
            "said_before": str(said[-1].get("content") or "") if said else "",
            "reply": str(turns[replies[-1]].get("content") or "")[:600],
        }

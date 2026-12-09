"""What Nota sent, by LINE message id, so a LINE reply to one of its messages
can say which (r173).

The user (2026-11-29): 「…」. LINE gives the id of
the message a reply quotes (quotedMessageId); Nota kept the ids of its note
cards and reminder confirmations only (outbound_note_messages, r62;
outbound_reminder_messages, r96), so a reply to any other answer -- a search
result, a ledger card, a plain answer, a reminder going off -- pointed at
nothing the reader could see.

Kept per chat in conversation_contexts (no new table): the last SENT_KEEP
messages, each cut to SENT_CHARS, for SENT_DAYS after the chat's last one.
Deleted with the chat's other data (r167 purges conversation_contexts)."""

from __future__ import annotations

import logging
from typing import Any

LOGGER = logging.getLogger(__name__)
SENT_KEY = "sent_messages"
SENT_KEEP = 30
SENT_CHARS = 500
SENT_DAYS = 14


def sent_message_ids(response: dict[str, Any] | None) -> list[str]:
    """Every id in LINE's {"sentMessages": [{"id": ...}, ...]}, in order."""

    sent = (response or {}).get("sentMessages")
    if not isinstance(sent, list):
        return []
    return [str(item["id"]) for item in sent if isinstance(item, dict) and item.get("id")]


def remember(database: Any, scope_id: str, response: dict[str, Any] | None,
             texts: list[str]) -> None:
    """Keep what was sent under the ids LINE gave it: the n-th id is the
    n-th text that was not empty (LINE is sent those only). Never fails a
    send: a reply that cannot be kept is only one a later quote cannot find."""

    ids = sent_message_ids(response)
    said = [text for text in texts if str(text or "").strip()]
    if not ids or not said or not scope_id or not hasattr(database, "set_conversation_context"):
        return
    try:
        state = database.get_conversation_context(
            scope_id, SENT_KEY, max_age_minutes=SENT_DAYS * 24 * 60) or {}
        items = [item for item in state.get("items") or [] if isinstance(item, dict)]
        for message_id, text in zip(ids, said, strict=False):
            items.append({"id": message_id, "text": str(text).strip()[:SENT_CHARS]})
        database.set_conversation_context(scope_id, SENT_KEY, {"items": items[-SENT_KEEP:]})
    except Exception:
        LOGGER.warning("Could not keep what was sent", exc_info=True)


def sent_text(database: Any, scope_id: str, message_id: str) -> str | None:
    """What Nota said in the message with this LINE id; None when it is not
    one of the last SENT_KEEP (or was sent before r173)."""

    if not message_id or not hasattr(database, "get_conversation_context"):
        return None
    try:
        state = database.get_conversation_context(
            scope_id, SENT_KEY, max_age_minutes=SENT_DAYS * 24 * 60) or {}
    except Exception:
        return None
    for item in reversed(state.get("items") or []):
        if isinstance(item, dict) and str(item.get("id") or "") == message_id:
            return str(item.get("text") or "") or None
    return None

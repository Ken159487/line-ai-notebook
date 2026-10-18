from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REFERENCE_WORDS = (
    "這個",
    "這張",
    "這份",
    "這段",
    "這篇",
    "這則",
    "那個",
    "那張",
    "那份",
    "那篇",
    "那則",
    "剛才",
    "剛剛",
    "前面",
    "上一個",
    "上一張",
)

SAVE_WORDS = (
    "保存",
    "存下",
    "存起來",
    "存這",
    "記下",
    "記住",
    "收著",
    "收藏",
    # r60 audit: real production data has an unmentioned group message
    # ("…") using this word for a save/log instruction
    # that this list did not cover -- it only succeeded because that
    # particular message also happened to @ mention the assistant, which
    # bypasses this gate entirely. Added so the same phrasing works without
    # requiring the mention too. No other gap was found: a broader search of
    # both groups' full history for 留著/備份/歸檔/存進去/存查 turned up
    # nothing, so those were deliberately left out rather than padding this
    # list with untested guesses.
    "記錄",
)

WAITING_WORDS = (
    "我要傳",
    "等一下傳",
    "接下來傳",
    "要存一",
    "幫我存一",
    "我要存一",
)

CONTINUATION_ACKS = frozenset(
    {
        "好",
        "好喔",
        "好的",
        "可以",
        "可以啊",
        "對",
        "對啊",
        "不對",
        "不是",
        "要",
        "不要",
        "收到",
        "了解",
        "知道了",
    }
)

CONTINUATION_QUESTION_MARKERS = (
    "嗎",
    "呢",
    "吧",
    "對嗎",
    "對不對",
    "是不是",
    "是否",
    "有沒有",
    "可以嗎",
    "好嗎",
    "多少",
    "哪個",
    "哪張",
    "哪份",
)

# The numbered format the assistant itself prints in a disambiguation menu
# ("1. …  2. …"), and therefore the shape of a valid answer to one. Defined
# here rather than in processor.py because both the group gate that decides
# whether such an answer may skip an @ mention and the parser that reads the
# number back out must agree exactly; processor.py aliases this so there is
# a single definition to keep correct.
MENU_CHOICE_RE = re.compile(r"^第?\s*([1-9][0-9]?)\s*[.．、]?\s*[個項份張]?$")


def normalize_member_name(value: str) -> str:
    return re.sub(r"[\s@＠._\-]+", "", value).casefold()


def decode_cached_payload(row: dict[str, Any]) -> dict[str, Any]:
    payload = row.get("payload")
    if isinstance(payload, dict):
        return payload
    try:
        value = json.loads(str(row.get("payload_json") or "{}"))
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def compact_group_event(event: dict[str, Any]) -> dict[str, Any]:
    """Keep only non-secret message metadata needed for later context lookup."""

    source = event.get("source") or {}
    message = event.get("message") or {}
    compact_source = {
        key: source.get(key)
        for key in ("type", "groupId", "roomId", "userId")
        if source.get(key) is not None
    }
    compact_message = {
        key: message.get(key)
        for key in (
            "id",
            "type",
            "text",
            "fileName",
            "fileSize",
            "quotedMessageId",
            "contentProvider",
            "packageId",
            "stickerId",
            "stickerResourceType",
        )
        if message.get(key) is not None
    }
    return {
        "event": {
            "type": event.get("type"),
            "timestamp": event.get("timestamp"),
            "webhookEventId": event.get("webhookEventId"),
            "source": compact_source,
            "message": compact_message,
        }
    }


def referenced_message_event(
    row: dict[str, Any],
    *,
    command_event: dict[str, Any],
) -> dict[str, Any]:
    payload = decode_cached_payload(row)
    original = dict(payload.get("event") or {})
    if not original:
        original = {
            "type": "message",
            "source": dict(command_event.get("source") or {}),
            "message": {
                "id": row.get("line_message_id"),
                "type": row.get("message_type"),
                "text": row.get("text_content") or "",
                "fileName": row.get("file_name"),
                "fileSize": row.get("file_size"),
            },
        }
    original["webhookEventId"] = command_event.get("webhookEventId")
    original["replyToken"] = command_event.get("replyToken")
    original["_cached_path"] = row.get("cached_path")
    original["_command_message_id"] = str(
        (command_event.get("message") or {}).get("id") or ""
    )
    original["_mention_targets"] = list(command_event.get("_mention_targets") or [])
    original["_plain_person_target"] = command_event.get("_plain_person_target")
    return original


def is_reference_request(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    return any(word in compact for word in REFERENCE_WORDS)


def is_save_request(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    return not compact or any(word in compact for word in SAVE_WORDS)


def is_waiting_request(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return True
    return any(word in compact for word in WAITING_WORDS)


def group_continuation_key(sender_user_id: str) -> str:
    """Return a tenant-local key for one group's active dialogue sender."""

    return f"group_continuation:{sender_user_id.strip()}"


def scoped_dialogue_key(base_key: str, *, source_type: str, sender_user_id: str) -> str:
    """Scope a per-turn dialogue-state key to the sender within a group.

    Group and room messages all share one tenant scope -- the group's own
    id -- so a plain key such as ``"last_artifact"`` is otherwise pooled
    across every member. ``group_continuation_key`` already avoids this for
    its own pending-question tracking by folding the sender into the key;
    every other per-turn "what did I just show/search for" key had no such
    scoping until the 2026-08-30 audit, which found it let one member's
    search result get delivered in answer to a different, unrelated
    member's later ambiguous message. One-to-one chats already use the
    sender's own id as the whole scope, so ``base_key`` is returned
    untouched there -- only group/room messages need the extra suffix.
    """

    if source_type in {"group", "room"} and sender_user_id.strip():
        return f"{base_key}:{sender_user_id.strip()}"
    return base_key


def is_group_continuation_request(
    text: str,
    *,
    active_dialogue: bool = False,
) -> bool:
    """Decide whether an unmentioned group message is aimed at the assistant.

    This is only a cheap gate. The dialogue router that runs afterwards has
    no group-context awareness: once a message passes here the AI answers it
    *as if* it were addressed to the assistant, with no way to notice it was
    actually small talk between humans. So this gate, not the AI, is what
    keeps the assistant out of other people's conversations.

    Three production rounds established what does NOT work, each removing one
    signal that looked specific but is ordinary in human chat:

    - 2026-08-18 (r40): an unconditional ``"?" in text`` check answered
      "…" (telling the group lunch was ready). Removed.
    - 2026-08-18 (r52): a ``quoted`` bypass answered "…" because the
      sender quote-replied to their own photo to caption it. Removed --
      a quote shows what a message refers to, not who it is addressed to.
    - 2026-08-27/28 (r56): the *remaining* signals kept answering ordinary
      conversation. Six unsolicited replies in seven days, every one of
      them a normal human exchange: "…" and "…"
      (matched 嗎), "…" and "…" (matched the ack list), "…"
      (matched 這個 via is_reference_request).

    r40 justified leaving those last signals unconditional on the grounds
    that they "carry enough signal on their own". The 2026-08-27 evidence
    disproves that: 嗎/呢/吧 are among the most common particles in the
    language, 對/可以 are how people agree with each other, and 這個/那個
    point at whatever the humans were already discussing. None of them
    indicate an *addressee*. Worse, each wrong reply was itself recorded as
    a completed exchange, which re-armed the follow-up window and made the
    next unrelated message eligible too -- the replies came in chains.

    What actually distinguishes "talking to the assistant" is one of only
    two things, so those are all this gate now accepts:

    1. An explicit instruction naming the action (SAVE_WORDS). "…"
       tells the assistant to do something; it is not how people talk to
       each other about a photo. Allowed with or without a pending question,
       which keeps the r52-protected "…" flow.
    2. An answer to a question the assistant just asked this person
       (``active_dialogue``). Referring phrases, question particles, short
       acknowledgements and menu picks are all plausible *answers*, so they
       are accepted -- but only while a question is genuinely pending.
       ``_group_continuation_state()`` narrows that to the assistant's own
       "clarifying" turns, so a finished reply no longer holds the window
       open and the reply chains above cannot start.

    Anything else needs an @ mention, which never reaches this gate.
    """

    compact = re.sub(r"\s+", "", text)
    if not compact:
        return False
    # An explicit save instruction names the action itself, so it is aimed at
    # the assistant regardless of whether a question is pending.
    if any(word in compact for word in SAVE_WORDS):
        return True
    # Everything below is only evidence of an *answer*, which is meaningless
    # unless the assistant is actually waiting for one from this sender.
    if not active_dialogue:
        return False
    if is_reference_request(compact):
        return True
    if any(marker in compact for marker in CONTINUATION_QUESTION_MARKERS):
        return True
    if compact in CONTINUATION_ACKS:
        return True
    # A numbered pick answering a disambiguation menu the assistant itself
    # printed ("1. …  2. …"). Bounded to a bare number so it cannot swallow
    # ordinary messages that merely contain digits.
    return bool(MENU_CHOICE_RE.fullmatch(compact))


def cache_file_name(chat_id: str, message_id: str, file_name: str) -> str:
    safe_chat = re.sub(r"[^A-Za-z0-9_-]", "_", chat_id)[:80]
    safe_message = re.sub(r"[^A-Za-z0-9_-]", "_", message_id)[:80]
    suffix = Path(file_name).suffix[:16]
    return str(Path(safe_chat) / f"{safe_message}{suffix}")


def remove_person_from_text(text: str, display_name: str) -> str:
    if not display_name.strip():
        return text
    escaped = re.escape(display_name.strip())
    cleaned = re.sub(rf"@?{escaped}", " ", text, count=1, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def short_reference_context(row: dict[str, Any]) -> str:
    message_type = str(row.get("message_type") or "text")
    text = str(row.get("text_content") or "").strip()
    file_name = str(row.get("file_name") or "").strip()
    parts = [f"類型：{message_type}"]
    if text:
        parts.append(f"內容：{text}")
    if file_name:
        parts.append(f"檔案：{file_name}")
    return "\n".join(parts)

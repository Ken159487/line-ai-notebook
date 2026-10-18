from __future__ import annotations

from copy import deepcopy
from typing import Any


def is_group_chat(event: dict[str, Any]) -> bool:
    return str((event.get("source") or {}).get("type") or "") in {"group", "room"}


def response_target(event: dict[str, Any]) -> str | None:
    source = event.get("source") or {}
    source_type = str(source.get("type") or "")
    if source_type == "group":
        return str(source.get("groupId") or "") or None
    if source_type == "room":
        return str(source.get("roomId") or "") or None
    return str(source.get("userId") or "") or None


def is_bot_mentioned(message: dict[str, Any]) -> bool:
    mention = message.get("mention") or {}
    mentionees = mention.get("mentionees") or []
    return any(
        isinstance(mentionee, dict)
        and mentionee.get("type") == "user"
        and mentionee.get("isSelf") is True
        for mentionee in mentionees
    )


def user_mentions(message: dict[str, Any]) -> list[dict[str, Any]]:
    text = str(message.get("text") or "")
    encoded = text.encode("utf-16-le")
    results: list[dict[str, Any]] = []
    for mentionee in (message.get("mention") or {}).get("mentionees") or []:
        if (
            not isinstance(mentionee, dict)
            or mentionee.get("type") != "user"
            or mentionee.get("isSelf") is True
        ):
            continue
        user_id = str(mentionee.get("userId") or "")
        if not user_id:
            continue
        display_name = ""
        try:
            start = int(mentionee["index"]) * 2
            end = start + int(mentionee["length"]) * 2
            if 0 <= start <= end <= len(encoded):
                display_name = encoded[start:end].decode("utf-16-le").lstrip("@＠")
        except (KeyError, TypeError, ValueError, UnicodeDecodeError):
            pass
        results.append(
            {
                "user_id": user_id,
                "display_name": display_name.strip(),
                "source": "mention",
            }
        )
    return results


def quoted_message_id(message: dict[str, Any]) -> str | None:
    value = str(message.get("quotedMessageId") or "")
    return value or None


def strip_bot_mentions(message: dict[str, Any]) -> str:
    text = str(message.get("text") or "")
    mentionees = (message.get("mention") or {}).get("mentionees") or []
    ranges: list[tuple[int, int]] = []
    for mentionee in mentionees:
        if not isinstance(mentionee, dict) or mentionee.get("isSelf") is not True:
            continue
        try:
            start = int(mentionee["index"])
            length = int(mentionee["length"])
        except (KeyError, TypeError, ValueError):
            continue
        if start >= 0 and length > 0:
            ranges.append((start, start + length))
    if not ranges:
        return text.strip()

    # LINE's mention offsets are UTF-16 code-unit offsets. Work on the encoded
    # bytes so text containing emoji before a mention is sliced correctly too.
    encoded = text.encode("utf-16-le")
    for start, end in sorted(ranges, reverse=True):
        byte_start = start * 2
        byte_end = end * 2
        if 0 <= byte_start <= byte_end <= len(encoded):
            encoded = encoded[:byte_start] + encoded[byte_end:]
    return encoded.decode("utf-16-le").strip()


def strip_all_user_mentions(message: dict[str, Any]) -> str:
    text = str(message.get("text") or "")
    ranges: list[tuple[int, int]] = []
    for mentionee in (message.get("mention") or {}).get("mentionees") or []:
        if not isinstance(mentionee, dict) or mentionee.get("type") != "user":
            continue
        try:
            start = int(mentionee["index"])
            length = int(mentionee["length"])
        except (KeyError, TypeError, ValueError):
            continue
        if start >= 0 and length > 0:
            ranges.append((start, start + length))
    encoded = text.encode("utf-16-le")
    for start, end in sorted(ranges, reverse=True):
        byte_start = start * 2
        byte_end = end * 2
        if 0 <= byte_start <= byte_end <= len(encoded):
            encoded = encoded[:byte_start] + encoded[byte_end:]
    return encoded.decode("utf-16-le").strip()


def group_message_for_processing(event: dict[str, Any]) -> dict[str, Any] | None:
    if not is_group_chat(event) or event.get("type") != "message":
        return None
    message = event.get("message") or {}
    if message.get("type") != "text" or not is_bot_mentioned(message):
        return None
    prepared = deepcopy(event)
    prepared["message"]["text"] = strip_bot_mentions(message)
    prepared["_mention_targets"] = user_mentions(message)
    return prepared

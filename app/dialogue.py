from __future__ import annotations

import re
from collections.abc import Iterable

_INTERNAL_RESPONSE_TERMS = (
    "提醒使用者",
    "使用者想要",
    "matching_note_ids",
    "searchable_text",
    "內部記事",
)
# Live 2026-09-28: 「…」was
# confirmed as 「…」and
# delivered as 「…」. A link spliced into the sentence
# reads badly, so a reminder that carries links states its wording first and
# lists each link on its own line. Users often type Chinese straight after a
# URL, so a link also ends at CJK text, not only at whitespace.
_REMINDER_LINK_RE = re.compile(
    r"https?://[^\s<>\"'\u3000-\u303f\u3400-\u9fff\uff00-\uffef]+",
    re.IGNORECASE,
)
_LINK_TRAILING_PUNCTUATION = ".,;:!?)]}"
_LINK_MARKER = "\x00"
_SPACE_BESIDE_CJK_RE = re.compile(r"(?<=[\u3400-\u9fff])\s+|\s+(?=[\u3400-\u9fff])")


def _reminder_wording_and_links(content: str) -> tuple[str, list[str]]:
    """Split a reminder into its wording and the links it carries.

    A link at the start or end is only where it was pasted and is dropped
    from the wording; one in the middle is part of the sentence and reads
    as 「…」."""

    normalized = normalize_reminder_content(content)
    links: list[str] = []
    for match in _REMINDER_LINK_RE.finditer(normalized):
        link = match.group(0).rstrip(_LINK_TRAILING_PUNCTUATION)
        if link and link not in links:
            links.append(link)
    if not links:
        return normalized, []
    wording = _REMINDER_LINK_RE.sub(_LINK_MARKER, normalized)
    wording = wording.strip(f" {_LINK_MARKER}，,。；;：:")
    wording = re.sub(r"\s+", " ", wording.replace(_LINK_MARKER, " 這個連結 "))
    return _SPACE_BESIDE_CJK_RE.sub("", wording).strip(), links


def reminder_wording(content: str) -> str:
    """r135: what a reminder is about as its confirmation says it -- 「…
」, not the whole link first."""

    wording, links = _reminder_wording_and_links(content)
    what = (wording or "看這個連結") if links else normalize_reminder_content(content)
    return what.rstrip("。") or "這件事"


def _with_links(sentence: str, links: list[str]) -> str:
    return f"{sentence}：\n" + "\n".join(links)


def _reminder_details(due_label: str, content: str, target_name: str) -> list[str]:
    """r99: one bullet per detail -- time, who, what, then each link on its
    own line (r94) -- instead of one long sentence (user request
    2026-09-29: 「…」)."""

    wording, links = _reminder_wording_and_links(content)
    what = (wording or "看這個連結") if links else normalize_reminder_content(content)
    lines = [f"・時間：{due_label}"]
    if target_name.strip():
        lines.append(f"・對象：{target_name.strip()}")
    lines.append(f"・內容：{what.rstrip('。') or '這件事'}")
    lines.extend(f"・連結：{link}" for link in links)
    return lines


def _series_details(due_label: str, content: str, target_name: str, repeat: str) -> list[str]:
    """r115: a repeating reminder says how it repeats, then when it is next."""

    lines = _reminder_details(due_label, content, target_name)
    if repeat:
        lines[0] = f"・下次：{due_label}"
        lines.insert(0, f"・重複：{repeat}")
    return lines


def reminder_confirmation(
    due_label: str,
    content: str,
    target_name: str = "",
    *,
    repeat: str = "",
) -> str:
    title = "好，已設定重複提醒" if repeat else "好，已設定提醒"
    return "\n".join([title, *_series_details(due_label, content, target_name, repeat)])


def reminder_update_confirmation(
    due_label: str,
    content: str,
    target_name: str = "",
    *,
    repeat: str = "",
) -> str:
    title = "好，重複提醒的時間已更改" if repeat else "好，提醒時間已更改"
    return "\n".join([title, *_series_details(due_label, content, target_name, repeat)])


def reminder_delivery_text(content: str) -> str:
    wording, links = _reminder_wording_and_links(content)
    if links:
        wording = wording or "看這個連結"
        if wording.startswith(("記得", "別忘了", "不要忘記")):
            return _with_links(wording.rstrip("。！!"), links)
        return _with_links(f"記得{wording}", links)
    normalized = normalize_reminder_content(content) or "處理這件事"
    if normalized.startswith(("記得", "別忘了", "不要忘記")):
        return normalized.rstrip("。！!") + "。"
    return f"記得{normalized}。"


def normalize_reminder_content(content: str) -> str:
    normalized = re.sub(r"\s+", " ", content).strip(" ，,。；;：:！？!?")
    normalized = re.sub(
        # r142: 「…」 stays -- 「…」 is 「…」, not 「…」.
        r"^(?:請|麻煩|幫我|請幫我)?\s*(?:提醒|通知|叫)我(?:要|記得)?\s*",
        "",
        normalized,
    )
    normalized = re.sub(r"^我\s*(?=[\u3400-\u9fff])", "", normalized)
    return normalized.strip()


_RESPONSE_URL_RE = re.compile(r"https?://\S+")
# r165: only a clock is written with a dot (「…」「…」): an hour, then two
# digits of minutes, with no digit, money sign or unit around it. Every 「…
# 」 had become a time -- 「…」「…」「…」「…」.
_CLOCK_DOT_RE = re.compile(
    r"(?<![\d$.,:])([01]?\d|2[0-3])[.．]([0-5]\d)"
    r"(?![\d.%:]|\s*(?:萬|元|塊|倍|折|公|吋|美|%|kg|km|cm|mm|ml|g\b|m\b))"
)


def validate_user_response(text: str, *, clocks: bool = True) -> str:
    """The reply as it is sent. ``clocks=False`` (r177) for words the reading
    model or the program wrote: their 「…」「…」 are
    decimals, checked against what was found, and the model writes a time as
    10:30 -- the dot rule below became 「…」 on 11/30."""

    normalized = re.sub(r"[ \t]+", " ", text).strip()
    for term in _INTERNAL_RESPONSE_TERMS:
        normalized = normalized.replace(term, "")
    if not clocks:
        return normalized.strip() or "目前無法產生合適的回答。"
    # 「…」 means 1:36 in a reply, but never inside a link (r100: links
    # are shown verbatim in save and reminder confirmations).
    pieces: list[str] = []
    last = 0
    for match in _RESPONSE_URL_RE.finditer(normalized):
        pieces.append(_CLOCK_DOT_RE.sub(r"\1:\2", normalized[last : match.start()]))
        pieces.append(match.group(0))
        last = match.end()
    pieces.append(_CLOCK_DOT_RE.sub(r"\1:\2", normalized[last:]))
    normalized = "".join(pieces)
    return normalized.strip() or "目前無法產生合適的回答。"


def split_text_chunks(
    text: str,
    *,
    size: int = 1800,
    overlap: int = 180,
    limit: int = 24,
) -> list[str]:
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", normalized) if part.strip()]
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        candidates: Iterable[str]
        if len(paragraph) <= size:
            candidates = (paragraph,)
        else:
            candidates = (
                paragraph[index : index + size]
                for index in range(0, len(paragraph), max(1, size - overlap))
            )
        for candidate in candidates:
            if buffer and len(buffer) + len(candidate) + 2 <= size:
                buffer = f"{buffer}\n\n{candidate}"
                continue
            if buffer:
                chunks.append(buffer)
                if len(chunks) >= limit:
                    return chunks
            buffer = candidate
    if buffer and len(chunks) < limit:
        chunks.append(buffer)
    return chunks

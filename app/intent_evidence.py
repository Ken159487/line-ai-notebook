from __future__ import annotations

import re
from collections.abc import Iterable

_MEDIA_RE = re.compile(
    r"(?:圖片|照片|相片|張圖|圖檔|影像|貼圖|截圖|螢幕擷取|畫面|screenshot|"
    r"檔案|文件|文檔|原檔|附件|資料|"
    r"表格|表單|申請表|連結|網址|網站|網頁|PDF|程式|程式碼|原始碼|"
    r"語音|影片|錄音|音檔|"
    r"code|arduino|python|javascript|c\+\+)",
    re.IGNORECASE,
)
_SEARCH_ACTION_RE = re.compile(
    r"(?:^|[，。！？!?\s])(?:請|麻煩|可以)?(?:幫我)?(?:找|搜尋|查|調出|找出|翻出)"
)
_SEARCH_PREFIX_RE = re.compile(
    r"^(?:/找|找|搜尋|查一下|幫我找|請幫我找|麻煩幫我找|我之前|之前有|以前有)"
)
_DELIVERY_ACTION_RE = re.compile(
    r"(?:^傳|傳給|傳送給|轉傳給|送給|丟給|傳來|給我看|拿給我|傳一下|丟給我|"
    r"找一下|幫我找|找我|找出|調出|下載|打開|開啟)"
)
_TRANSFER_VERB_RE = re.compile(
    r"(?:傳|發|送|轉|寄|交|丟|拿|給|提供|下載|打開|開啟|顯示)"
)
_TRANSFER_TARGET_RE = re.compile(
    r"(?:給我|傳我|發我|送我|拿我|丟我|轉我|寄我|交我|傳來|發來|送來|拿來|"
    r"丟來|過來|過來一下|給我看|看看|看一下)"
)
_TIME_RE = re.compile(
    r"(?:今天|明天|後天|今晚|凌晨|早上|上午|中午|下午|傍晚|晚上|"
    r"[0-9０-９一二兩三四五六七八九十百〇零]+\s*"
    r"(?:[:：.．點時]|秒鐘?|分鐘?|分|小時|鐘頭|天後))"
)
_REMINDER_COMMAND_START_RE = re.compile(
    r"^(?:請|麻煩|可以)?(?:幫我)?(?:提醒|通知|叫醒|設(?:一個)?鬧鐘)"
)
_REMINDER_DIRECT_RE = re.compile(
    r"(?:提醒我|通知我|叫醒我|叫我|敲我|喊我|到時.{0,8}(?:提醒|通知|告訴|跟我說))"
)
_REMINDER_AFTER_TIME_RE = re.compile(
    r"(?:今天|明天|後天|今晚|凌晨|早上|上午|中午|下午|傍晚|晚上|"
    r"[0-9０-９一二兩三四五六七八九十百〇零]+\s*"
    r"(?:[:：.．點時]|秒鐘?|分鐘?|分|小時|鐘頭|天後)).{0,16}(?:提醒|通知|叫醒)"
)
_REMINDER_QUESTION_RE = re.compile(
    r"(?:為什麼|怎麼用|誰設|誰設定|提醒功能|能不能提醒|可以提醒我嗎|提醒了嗎)"
)


def normalize_intent_text(text: str) -> str:
    return re.sub(r"\s+", "", text).strip()


def verified_current_turn_evidence(text: str, spans: Iterable[str]) -> tuple[str, ...]:
    """Keep only model evidence that is materially present in the current turn.

    This is content-agnostic provenance validation: it never names a person,
    artifact, brand, or command phrase. It prevents a structured proposal
    from taking action based only on stale context or an invented quotation.
    """

    current = normalize_intent_text(text)
    if not current:
        return ()
    verified: list[str] = []
    seen: set[str] = set()
    for span in spans:
        candidate = normalize_intent_text(str(span))
        if len(candidate) < 2 or candidate in seen or candidate not in current:
            continue
        seen.add(candidate)
        verified.append(str(span).strip())
    return tuple(verified)


def has_verified_current_turn_evidence(text: str, spans: Iterable[str]) -> bool:
    return bool(verified_current_turn_evidence(text, spans))


def has_explicit_search_intent(text: str) -> bool:
    """Return true only when the current turn itself asks to retrieve data."""
    normalized = text.strip()
    compact = normalize_intent_text(text)
    if not compact:
        return False
    if _SEARCH_PREFIX_RE.search(normalized):
        return True
    if _SEARCH_ACTION_RE.search(normalized):
        return True
    if has_explicit_delivery_intent(text):
        return True
    return bool(
        _MEDIA_RE.search(compact)
        and any(word in compact for word in ("之前", "以前", "上次", "曾經"))
        and any(word in compact for word in ("傳給我", "給我看", "找出來", "找一下"))
    )


def has_transfer_phrasing(text: str) -> bool:
    """Return true when the current text itself uses transfer-verb + target
    phrasing (傳/給我 style), independent of whether a generic media-type
    noun (圖片/檔案/連結…) also follows.

    ``has_explicit_delivery_intent`` intentionally also requires a typed
    artifact noun so a bare pronoun like「…」cannot establish delivery
    intent by itself. That guard is too strict for a request that instead
    names the specific object by its own title (e.g.「…」) —
    the object's own name is not, and cannot be, an exhaustive closed list.
    This narrower helper only asserts the purely syntactic transfer-phrase
    signal, for callers that already have another way to confirm an object
    was actually named.
    """

    compact = normalize_intent_text(text)
    return bool(_TRANSFER_VERB_RE.search(compact) and _TRANSFER_TARGET_RE.search(compact))


def has_explicit_delivery_intent(text: str, *, referenced_kind: str = "") -> bool:
    compact = normalize_intent_text(text)
    if not compact:
        return False
    has_transfer_request = bool(
        _TRANSFER_VERB_RE.search(compact)
        and _TRANSFER_TARGET_RE.search(compact)
    )
    has_legacy_delivery = bool(_DELIVERY_ACTION_RE.search(compact))
    # Pronouns such as「…」do not establish an artifact type by
    # themselves.  They are safe only when a verified typed referent is
    # already present in the scoped conversation context.
    has_typed_artifact = bool(
        _MEDIA_RE.search(compact)
        or referenced_kind in {"image", "file", "audio", "video", "sticker", "link"}
    )
    if not has_typed_artifact:
        return False
    if has_transfer_request:
        return True
    return has_legacy_delivery and bool(_MEDIA_RE.search(compact) or referenced_kind)


def has_explicit_reminder_intent(
    text: str,
    *,
    target_names: Iterable[str] = (),
) -> bool:
    """…"""
    from app.reminders import colloquial_reminder  # r119: 「…」「…」 too

    compact = normalize_intent_text(colloquial_reminder(text))
    if not compact or _REMINDER_QUESTION_RE.search(compact):
        return False
    if compact.endswith(("嗎", "?", "？")):
        return False
    if _REMINDER_DIRECT_RE.search(compact) or _REMINDER_AFTER_TIME_RE.search(compact):
        return True
    if _REMINDER_COMMAND_START_RE.search(compact):
        return True
    for raw_name in target_names:
        name = normalize_intent_text(str(raw_name)).lstrip("@＠")
        if name and re.search(rf"(?:提醒|通知|叫醒){re.escape(name)}", compact):
            return True
    return False


# r145: asking to have something handed over (「…」「…
# 」), or naming only the kind of thing kept (「…」「…」「…
# 」) with nothing new in it -- no link, no number or code, no 「…」 to keep.
_HAND_OVER_RE = re.compile(r"(?:傳|寄|發|丟|拿|轉|送)(?:一下)?(?:個|給)我(?:看)?|給我看")
_KEPT_KIND_RE = re.compile(
    r"(?:連結|網址|網站|網頁|照片|相片|圖片|截圖|圖檔|檔案|文件|附件|資料|編號|號碼|密碼|地址|帳號"
    r"|電話)[?？]?$"
)
# r179: 「…」 says itself it is kept already.
_SAID_KEPT_RE = re.compile(r"我(?:之前|以前|上次|剛剛|剛才|有)*(?:記|存)(?:過|下來)?的")
_NEW_VALUE_RE = re.compile(r"https?://|[0-9０-９]{3,}|[A-Za-z0-9]{6,}|是|為")


def asks_to_hand_over(text: str) -> bool:
    return bool(_HAND_OVER_RE.search(re.sub(r"\s+", "", text)))


def asks_for_kept_thing(text: str) -> bool:
    """「…」「…」「…」: a request for something saved,
    not something new to save."""

    compact = re.sub(r"\s+", "", text)
    if asks_to_hand_over(compact):
        return True
    named = _KEPT_KIND_RE.search(compact) or _SAID_KEPT_RE.search(compact)
    return (len(compact) <= 20 and bool(named)
            and not _NEW_VALUE_RE.search(compact))

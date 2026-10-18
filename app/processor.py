from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import logging
import math
import mimetypes
import re
import secrets
import shutil
import time
import unicodedata
from collections.abc import Callable, Coroutine
from datetime import datetime, timedelta
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

import httpx

from app import call_timing, cards, intent_shadow, metrics_log, understanding
from app.calendar_event import (
    FEED_SEEN_DAYS,
    FEED_SEEN_KEY,
    feed_url,
    is_personal_chat,
    reminder_title,
)
from app.config import Settings
from app.database import Database
from app.dialogue import (
    normalize_reminder_content,
    reminder_confirmation,
    reminder_update_confirmation,
    reminder_wording,
    split_text_chunks,
    validate_user_response,
)
from app.download_cache import DownloadCache
from app.group_context import (
    MENU_CHOICE_RE,
    cache_file_name,
    decode_cached_payload,
    group_continuation_key,
    remove_person_from_text,
    scoped_dialogue_key,
    short_reference_context,
)
from app.intent_evidence import (
    has_explicit_delivery_intent,
    has_explicit_reminder_intent,
    has_explicit_search_intent,
    has_transfer_phrasing,
    has_verified_current_turn_evidence,
)
from app.ledger import is_help_request as is_ledger_help_request
from app.ledger_flow import LedgerFlow
from app.line_events import response_target
from app.models import (
    AssistantCommand,
    DownloadedContent,
    NoteAnalysis,
    SearchHit,
    SearchRequest,
)
from app.photo_periods import PhotoPeriod, parse_photo_period
from app.policy import DialoguePolicy, explicit_delivery_requested
from app.prompts import PROMPT_VERSION
from app.reminder_repeat import (
    RepeatRequest,
    RepeatRule,
    clock_of,
    parse_repeat_reminder,
    period_of,
    reminder_repeat,
)
from app.reminders import (
    LIST_REQUEST_RE,
    RESCHEDULE_CHANGE_RE,
    TAIPEI,
    ReminderCommand,
    _parse_number,
    advance_phrase,
    colloquial_reminder,
    extract_temporal_fragments,
    format_due_at,
    merge_temporal_slots,
    parse_due_expression,
    parse_reminder_command,
    parse_reminder_followup,
    reschedule_on_its_day,
    resolve_temporal_item,
)
from app.retrieval import (
    ContextAssembler,
    RetrievalIntent,
    RetrievalPlan,
    RetrievalSource,
    RetrievalSourceSelector,
    classify_retrieval_intent,
)
from app.search import SearchService, extract_required_phrases, fuzzy_score
from app.security import DownloadSigner
from app.services.ai import AIService
from app.services.extractors import detect_mime_type, extract_text
from app.services.line import FileTooLarge, LineClient, extract_sent_message_id
from app.services.telegram import TelegramClient
from app.services.web import FirecrawlService, WebPageContent
from app.text_index import SEARCH_INDEX_VERSION, canonical_file_metadata
from app.thumbnails import (
    make_thumbnail,
    read_thumbnail,
    remove_thumbnail,
    thumbnail_dir,
    thumbnail_size,
    thumbnail_url,
    write_thumbnail,
)

LOGGER = logging.getLogger(__name__)

_CONVERSATION_SIGNAL_RE = re.compile(
    r"[\u3400-\u9fff]{2,}|[A-Za-z][A-Za-z0-9+._:/-]{1,}"
)
_CONVERSATION_QUERY_FILLERS = frozenset(
    {
        "之前",
        "以前",
        "上次",
        "曾經",
        "剛才",
        "剛剛",
        "我",
        "有",
        "傳",
        "傳過",
        "傳給我",
        "發",
        "發給我",
        "找",
        "找一個",
        "找一張",
        "找一段",
        "幫我",
        "請",
        "把",
        "給我",
        "一個",
        "一張",
        "一段",
        "那個",
        "這個",
        "那張",
        "這張",
        "那份",
        "這份",
        "它",
        "內容",
        "原始",
        "原始碼",
        "連結",
        "網址",
        "網站",
        "圖片",
        "照片",
        "相片",
        "程式",
        "程式碼",
        "code",
    }
)
_CONVERSATION_CODE_MARKERS = (
    "#include",
    "void setup",
    "void loop",
    "serial.",
    "arduino",
    "python",
    "javascript",
    "typescript",
    "def ",
    "class ",
    "import ",
    "const ",
    "function ",
    "{",
    "};",
)

PUBLIC_CAPABILITY_FACTS = (
    "可對使用者公開的能力資訊：\n"
    "- 可以保存、搜尋及理解文字、圖片、檔案與連結。\n"
    "- 私人聊天與群組資料會分開處理，不能互相查詢。\n"
    "- 查詢結果只根據目前對話與已保存內容；沒有可靠證據時要說明原因。\n"
    "- 使用者不需要管理系統的儲存位置或技術細節。"
)

# Shown both as the greeting when a new friend adds the bot and as the
# deterministic answer to a "what can you do" style question -- a canned,
# consistent description instead of letting the model improvise one each
# time (a repeated user complaint: an AI-improvised capability answer is
# inconsistent and tends to omit things, e.g. reminders).
FEATURE_INTRODUCTION = (
    "我是 Nota，你的私人記事助理，我可以：\n"
    "1. 保存文字、照片、語音、影片、檔案與連結，直接傳給我就會記住\n"
    "2. 用一般的話描述就能找到之前保存的內容，不用打關鍵字；找到圖片、檔案或連結"
    "時會直接把原始檔傳給你，不是只有文字說明\n"
    "3. 用一般的話建立、修改、取消或查詢提醒事項，例如「提醒我晚上八點吃藥」；"
    "說「訂閱行事曆」就能把自己的提醒放進手機行事曆\n"
    # r138: 記帳 (r136) was missing here.
    "4. 一句話記帳，例如「午餐 120」；也可以問「這個月花多少」\n"
    "5. 私人聊天與群組資料會分開保存；群組要標註我才會回覆，私訊則不用\n\n"
    "直接傳訊息給我就可以開始使用了。"
)

# r128: asking for the calendar subscription -- 「…」「…」
# 「…」「…」 -- the whole message, nothing else.
CALENDAR_FEED_RE = re.compile(
    r"(?:請|麻煩)?(?:幫我|給我|我要|我想要?|怎麼|要怎麼|如何)?"
    r"(?:訂閱|同步(?:到)?|加入|加到|連到)?(?:我的)?"
    r"(?:Apple|apple|APPLE|iPhone|iphone|IPHONE|蘋果|手機|Google|google)?(?:的)?行事曆"
    r"(?:的)?(?:要?怎麼|如何)?(?:訂閱|同步)?(?:的)?(?:連結|網址)?"
    r"[?？。!！~～]*"
)
_CALENDAR_FEED_VERBS = (
    "訂閱", "同步", "加入", "加到", "連到", "連結", "網址",
    "放進", "放到", "加進", "匯入", "連動",  # r133: 「…」
)


def is_calendar_feed_request(text: str) -> bool:
    """「…」 and the like; a bare 「…」 is not one. r133: also
    worded more freely -- 「…」 -- but not a
    reminder about it (「…」)."""

    compact = re.sub(r"\s+", "", text)
    if not any(verb in compact for verb in _CALENDAR_FEED_VERBS):
        return False
    if CALENDAR_FEED_RE.fullmatch(compact):
        return True
    return (
        "行事曆" in compact
        and len(compact) <= 30
        and re.search(r"提醒我|叫我|通知我|[0-9一二三四五六七八九十]點", compact) is None
    )

# Fixed phrasings that do not fit either general pattern below (a "…"
# self-description request, or a usage-instruction request) -- kept as a
# short literal list since these are genuinely distinct sentence shapes,
# not variants of "…" or "…".
# Longest stored content still shown to the user verbatim instead of via
# its generated summary -- matches the reply cap used for search answers.
_SHORT_NOTE_ANSWER_LIMIT = 90

# A note whose entire content is one bare token of digits/letters (an
# application number, serial, reference code) carries nothing that can be
# described in a later search -- see _bare_value_note_awaiting_a_label().
_BARE_VALUE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_/#.]{2,63}")

_CAPABILITY_QUESTION_TERMS = (
    # r133: 「…」「…」.
    "你會什麼",
    "你會幹嘛",
    "你能幹嘛",
    "你可以幹嘛",
    "你有什麼功能",
    "功能介紹",
    "自我介紹",
    "介紹一下你自己",
    "介紹一下妳自己",
    "你是做什麼的",
    "你是什麼機器人",
    "你是什麼助理",
    "使用說明",
    "怎麼使用你",
    "如何使用你",
    "怎麼用你",
)

# General pattern for "what can you [do/complete/handle/provide]" --
# order-anchored around the modal verb, not a fixed phrase. Written this
# way (rather than enumerating "…"/"…"/... as literal
# strings) after a real production case showed the literal-list approach
# missing a very natural phrasing entirely (see the sibling pattern below
# and its own history note).
_CAPABILITY_ACTION_RE = re.compile(
    r"(?:你|妳)[^，,。.\n？?]{0,2}(?:能|可以|會)[^，,。.\n？?]{0,4}"
    r"(?:做|完成|處理|提供)[^，,。.\n？?]{0,4}(?:什麼|甚麼)"
)

# General pattern for "…" (feature/capability) combined with a question
# word, in EITHER order -- a real 2026-09-06 production message, "你的功能
# 是什麼", was missed by the literal "…" entry above (that string only
# matches 什麼 immediately before 功能; the real message has 功能 before 是
# 什麼, the opposite order), and fell through to an AI-improvised answer
# instead of this feature's whole point (a consistent, complete canned
# introduction). Matching on the combination regardless of order, instead
# of adding another literal ordering to the list one at a time, is the
# general fix -- excludes 功能表 (a real Chinese word for "menu", which
# would otherwise false-positive whenever a saved restaurant menu note is
# also asked about with a "…" question).
_CAPABILITY_FEATURE_WORD_RE = re.compile(r"功能(?!表)")
_CAPABILITY_QUESTION_WORD_RE = re.compile(r"什麼|甚麼|哪些|哪一些")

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
_INTERNAL_STORAGE_QUESTION_TERMS = (
    "存在哪裡",
    "儲存在哪裡",
    "資料在哪裡",
    "檔案在哪裡",
    "放在哪裡",
    "telegram",
    "sqlite",
    "資料庫",
    "後台",
    "開發者",
    "路徑",
    "伺服器",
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
_CALCULATION_RE = re.compile(r"^[0-9\s+\-*/().,%×÷xX−]+$")

SEARCH_PREFIXES = (
    "/找",
    "找 ",
    "找一下",
    "搜尋",
    "查一下",
    "我之前",
    "之前有",
    "哪一個",
    "哪個",
    "哪一天",
    "哪天",
    "什麼時候",
    "記得我",
    "有沒有記",
)

MEDIA_MIME_PREFIXES = ("image/", "audio/", "video/")
SUPPORTED_MEDIA_MIMES = {
    "application/pdf",
}
MULTIMODAL_EMBED_MIMES = {
    "image/jpeg",
    "image/png",
    "application/pdf",
    "audio/mpeg",
    "audio/wav",
    "video/mp4",
    "video/quicktime",
}
MEDIA_REQUEST_TERMS = (
    "圖片",
    "照片",
    "相片",
    "圖檔",
    "影像",
    "張圖",
    "檔案",
    "文件",
    "文檔",
    "pdf",
    "原檔",
    "下載",
    "連結",
    "網址",
    "網站",
    "網頁",
    "傳給我",
    "給我看",
    "看一下",
)
NO_MATCH_PHRASES = (
    "找不到",
    "沒有找到",
    "沒找到",
    "查不到",
    "沒有符合",
    "無符合",
    "未找到",
)
# A top-ranked candidate this far ahead of the runner-up, with a meaningful
# absolute score and no freshness/conflict/supersession penalty, is treated
# as a local fast-path winner instead of relying on a single remote
# assessment call that may itself be wrong (rerank/assessment failures are
# not user-visible, so a lone negative verdict must not be the only gate).
DOMINANT_WINNER_SCORE_FLOOR = 0.5
DOMINANT_WINNER_RUNNER_UP_RATIO = 2.0
# final_score blends relevance with freshness/importance bonuses that have
# nothing to do with topic match, and the relevance component itself is
# normalized against the other candidates in the same batch, not on an
# absolute scale. When nothing in the pool actually matches the query, the
# "least bad" candidate's rerank score still gets rescaled to ~1.0 relative
# to its weaker neighbours, so its final_score can look identical to a
# genuinely strong match — confirmed 2026-08-16 in production: searching for
# a saved-but-never-successfully-processed dessert photo returned a macaroni
# note with the same final_score (1.115) as a real match, but an absolute
# rerank_score of only 0.098 versus 0.799 for the real one. Dominance among
# equally weak neighbours is not evidence of a correct match, so the winner's
# own absolute signal must also clear a floor before skipping remote review.
DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR = 0.5
DOMINANT_WINNER_ABSOLUTE_LEXICAL_FLOOR = 0.35
DOMINANT_WINNER_ABSOLUTE_SEMANTIC_FLOOR = 0.55
# When no candidate clears the rerank floor, the reranker can still single
# one out: live 2026-09-24「…」scored the right photo
# 0.364 and every other candidate at most 0.090, yet the menu listed all
# five. A top score at least this high and this many times every other
# candidate is the reranker's own pick; anything flatter (「…」:
# four genuine 學校 files at 0.219/0.094/0.026/0.017) stays a full menu.
RERANKER_STANDOUT_MIN_SCORE = 0.2
RERANKER_STANDOUT_RATIO = 3.0
# SearchService already caps a search response to at most FINAL_CONTEXT_LIMIT
# (5) hits before it ever reaches the processor, so notes and documents are
# really just two labels partitioning one small, already-bounded candidate
# list. Giving each label its own small independent slice (previously 3 and
# 2) meant a query whose results happened to be entirely one kind lost
# candidates it had every right to keep — the 2026-08-16 信用卡 regression had
# 5 link candidates and a document budget of only 2, silently discarding
# ranks 3-5 while the unused notes budget sat empty. Sizing both slices to
# the same upstream ceiling lets whichever kind actually appears use the
# full candidate list instead of an arbitrary split.
RETRIEVAL_CONTEXT_HIT_BUDGET = 5
# Number of candidates shown (and offered) in a disambiguation question.
# Matches the same small-list convention already used for the final
# retrieval context elsewhere (RETRIEVAL_CONTEXT_HIT_BUDGET,
# SearchService.FINAL_CONTEXT_LIMIT).
DISAMBIGUATION_CANDIDATE_LIMIT = 5
# This app's own auto-generated placeholder file names (see Processor._file_name:
# f"line-{message_id}{extension}") are not something the user or sender chose,
# so they make a poor disambiguation label; a candidate's own AI-generated
# summary is more recognizable in that case.
_AUTO_GENERATED_FILE_NAME_RE = re.compile(r"^line-\d+\.\w+$", re.IGNORECASE)
# r99: the stock opening of an AI caption (「…」「…」
# 「…」) says nothing that tells candidates apart.
_CAPTION_OPENING_RE = re.compile(
    r"^(?:這是|這(?:張|組|份|個)(?:圖片|照片|相片|影像|截圖)?|(?:圖片|照片|畫面|影像)(?:中|裡)?|記錄了)"
    r"(?:展示了|呈現了?|顯示了?|拍攝了?|是|有)?(?:一張|一組|一份|一個)?"
)
# How long an inbound LINE reply token stays usable. Replies are free and
# unmetered; pushes consume the account's monthly quota. Everything that
# spends this token is therefore competing for the one free send this
# message gets, so the window is named here rather than left as a literal:
# Settings.slow_response_notice_seconds is validated against it (a notice
# fired before the token expires spends that free send on a placeholder and
# forces the real answer onto the metered push channel).
REPLY_TOKEN_MAX_AGE_SECONDS = 55.0

# A reply to a numbered disambiguation question ("1", "…", "…"...).
# Deliberately anchored to the WHOLE message (fullmatch) so an ordinary
# sentence that happens to contain a digit ("…") is never
# misread as picking option 3 — only a bare, standalone number counts.
# Defined in app.group_context so the group gate that lets an unmentioned
# menu answer through and this parser cannot drift apart (r56).
_CANDIDATE_CHOICE_RE = MENU_CHOICE_RE
# Sentinel distinguishing "caller didn't pass retry_key" (use the per-turn
# default, self._response_retry_key) from an explicit retry_key=None (no
# dedup key at all). LINE's retry_key is meant to make a single logical
# send idempotent against network-level retries of that same send; reusing
# self._response_retry_key (one fixed value per inbound message) across
# multiple, distinct outbound pushes for the same inbound message would
# make LINE's own server-side deduplication silently drop every push after
# the first, since they all look like retries of one send. Any call site
# that ever sends more than once per inbound message must derive its own
# unique key instead of relying on the default.
# Pronoun/vague-reference markers that make a search request depend on the
# conversation, so it needs the remote rewrite model (_search_rewrite_needed).
# r98: a delivery request naming exactly one kind of media is routed
# locally. Anything that makes the model's reading matter -- a sticker, a
# mention or another recipient, a scheduled send, a question -- is left to
# the model.
_LOCAL_DELIVERY_KINDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("image", ("照片", "相片", "圖片", "張圖", "截圖", "圖檔", "影像")),
    ("file", ("檔案", "文件", "文檔", "附件", "原檔", "pdf")),
    ("link", ("連結", "網址", "網站", "網頁")),
)
_LOCAL_DELIVERY_EXCLUDE_RE = re.compile(
    r"貼圖|@|(?:傳|寄|發|丟|轉|送)給(?!我)|[0-9０-９]+\s*[:：]\s*[0-9０-９]+|"
    r"(?:秒|分鐘|小時|天)後|等一下|待會|明天|後天|提醒|嗎|？|\?"
)
# r98: 「…」/「…」 wording around a search subject.
_TRANSFER_LEAD_RE = re.compile(
    r"^(?:請|麻煩)?(?:幫我)?(?:(?:傳|寄|發|丟|拿|轉|送)(?:一下)?)?給我(?:看)?(?:一下)?"
)
_TRANSFER_TAIL_RE = re.compile(
    r"(?:(?:傳|寄|發|丟|拿|轉|送)(?:一下)?)?(?:過來)?給我(?:看)?(?:一下)?"
    r"(?:好嗎|好不好|吧)?$"
)
_TRANSFER_OBJECT_LEAD_RE = re.compile(r"^(?:請|麻煩)?(?:幫我)?(?:把|將)")
_DEMONSTRATIVE_RE = re.compile(r"[這那](?:張|個|份|篇|則|支|些)|它|剛才|剛剛|前面|上面")
# r98: a standing preference, not a one-off reminder -- the intent model
# also extracts it as learning, so such wording stays with the model.
_REMINDER_PREFERENCE_RE = re.compile(
    r"以後|之後都|每天|每週|每周|每個|每次|每隔|都在|都要|總是|習慣|預設|固定"
)
_NOT_FOUND_TIPS = {
    "照片": ("拍到的內容或地點", "大約什麼時候傳的"),
    "檔案": ("檔名裡的字", "大約什麼時候傳的"),
    "連結": ("網站名稱或內容關鍵字", "大約什麼時候傳的"),
    "記事": ("內容裡的關鍵字", "大約什麼時候存的"),
}
_NOT_FOUND_NOUN_TAIL_RE = re.compile(
    r"(?:的)?(?:相關)?(?:照片|相片|圖片|截圖|圖檔|影像|檔案|文件|文檔|附件|pdf|連結|網址|網站|網頁)$",
    re.IGNORECASE,
)
_SEARCH_REWRITE_MARKERS = (
    "那個",
    "這個",
    "它",
    "之前",
    "以前",
    "上次",
    "剛才",
    "剛剛",
    "哪個",
    "哪一個",
    "多少",
    "怎麼",
)
# A bare noun-phrase lookup is short; anything longer is far more likely
# content being saved, so it keeps going through the intent model.
EXACT_LOOKUP_MAX_CHARS = 30
# A lookup names something: a bare number (「…」) is a value to save or
# compute, and a first-person clause (「…」, not the possessive「…」)
# is a statement being recorded -- both stay with the intent model.
_EXACT_LOOKUP_NAME_CHAR_RE = re.compile(r"[A-Za-z\u3400-\u9fff]")
_FIRST_PERSON_STATEMENT_RE = re.compile(r"我(?!的)")
# Words that say what kind of thing is wanted, or how, rather than which
# thing: two searches share a subject only through what is left.
_SEARCH_SUBJECT_FILLER_RE = re.compile(
    r"傳給我|傳給|給我看|給我|幫我|請|之前|以前|上次|那張|這張|一張|那個|這個|一個|"
    r"照片|圖片|相片|截圖|畫面|影片|檔案|文件|資料|連結|網址|的|了|我|你|在|是|有|和|跟"
)
_SEARCH_SUBJECT_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")
_UNSET_RETRY_KEY = object()
CONFIRM_CANCEL_PATTERN = re.compile(r"^確認取消\s*#?\s*(\d+)\s*$")
# The delete question is 「…」嗎？」, so a bare 「…」 answers it as
# "call it off" (see _local_confirmation_decision), not as a yes.
UNSURE_REPLY = "我還不確定你想要我做什麼，可以再說明一次嗎？"
# r138: small talk answered on the Pi at once (the user: 「…
# 」) -- not worth a wait for any model.
SMALL_TALK_REPLIES = {
    "早安": "早安！",
    "早": "早安！",
    "午安": "午安！",
    "晚安": "晚安，早點休息！",
    "掰掰": "掰掰！",
    "拜拜": "掰掰！",
    "bye": "掰掰！",
    "在嗎": "在喔，需要什麼直接說。",
    "在不在": "在喔，需要什麼直接說。",
    "辛苦了": "不會，有需要再找我！",
}
# r135: said to acknowledge, not to ask for anything.
ACKNOWLEDGEMENT_RE = re.compile(
    r"(?:好|好的|好喔|好哦|好啊|好唷|好滴|收到|了解|瞭解|知道了|謝謝|謝啦|謝謝你|感謝|"
    r"多謝|3Q|3q|thx|thanks|Thanks|ok|OK|Ok|okay|讚|讚讚|👍|🙏|👌|嗯嗯|沒問題)"
    r"[!！~～。.]*"
)
# r138: 「…」「…」 -- a few of them together.
SEVERAL_ACKNOWLEDGEMENTS_RE = re.compile(f"(?:{ACKNOWLEDGEMENT_RE.pattern})+", re.IGNORECASE)

# r134: 「…」「…」 --
# a reminder put back to the user as a yes/no question.
ECHOED_REMINDER_RE = re.compile(
    r"(?:好[，,]?\s*)?(?:所以)?(?:你是)?(?:要|需要|想要)?(?:我)?"
    r"(?P<request>[^？?。！!]*提醒你[^？?。！!]+?)\s*[，,]?\s*(?:是嗎|對嗎|好嗎|嗎)\s*[？?]?"
)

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
# A deletion proposed from an inferred target waits this long for 「…」;
# a later 「…」 answering something else must not delete anything.
DELETE_CONFIRMATION_MINUTES = 10
# r104: how long 「…」 says a link is still being read before it says
# the page could not be read. The page fetch and summary run after the
# save reply (r100) and took 8-40 s live.
LINK_SUMMARY_WAIT_MINUTES = 5
# How a card names the kind of note it is about.
CARD_KIND_LABELS = {
    "text": "文字記事",
    "link": "連結",
    "image": "照片",
    "file": "檔案",
    "audio": "錄音",
    "video": "影片",
}
CANCEL_PREFIXES = ("取消", "刪除", "移除", "不要")
# r133: a question about something saved, said without ？嗎呢什麼 --
# 「…」「…」「…」.
_LOOKUP_CUE_RE = re.compile(
    r"多少|幾號|幾點|在哪|放哪|哪裡|哪一|是哪|^(?:幫我)?(?:找|搜尋|查)|傳.{0,20}給我|給我看|"
    r"之前存的|上次存的|以前存的|之前記的"
)

_RECENT_RE = re.compile(
    r"(?:我)?最近(?:存了?|保存了?|記了?|加了?)(?:些)?(?:什麼|哪些|的東西|的|甚麼|啥)"
    r"(?:東西|內容|記事)?[?？。!！]*"
)

_LINK_IN_TEXT_RE = re.compile(r"https?://\S+")

# r135: cancelling the reminder just set, without naming it.
_THIS_ONE = r"(?:它|這個|那個|這則|那則|這筆|那筆|剛剛(?:那個|那則|的)?|剛才(?:那個|那則|的)?)"
GENERIC_CANCEL_RE = re.compile(
    rf"(?:算了[，,]?)?(?:幫我|請|麻煩)?(?:把|將)?{_THIS_ONE}?(?:的)?(?:提醒)?"
    r"(?:取消|刪除|移除|刪掉|拿掉|刪)(?:掉|了|一下)?"
    rf"{_THIS_ONE}?(?:的)?(?:提醒)?(?:吧|好了|喔|啦)?"
    r"|(?:算了[，,]?)?(?:不要了|不用了|不需要了|(?:不用|不必|不要|別)(?:再)?提醒(?:我)?了)(?:吧|喔|啦)?"
)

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
STORAGE_TARGET_TERMS = ("記事", "內容", "資料", "照片", "圖片", "檔案", "文件", "連結", "網址")
REMINDER_TARGET_TERMS = ("提醒", "鬧鐘", "通知")
QUESTION_MARKERS = (
    "嗎",
    "呢",
    "？",
    "?",
    "什麼",
    "幹嘛",
    "哪個",
    "哪一",
    "有沒有",
    "是否",
    "之前那",
)
SEARCH_COMMAND_PREFIXES = ("找", "搜尋", "查")
URL_PATTERN = re.compile(
    r"https?://[^\s<>\"'，。；：！？（）【】《》「」『』]+",
    re.IGNORECASE,
)
URL_TRAILING_PUNCTUATION = ".,;:!?)]}，。；：！？）】》」』"


def is_search_request(text: str) -> bool:
    return has_explicit_search_intent(text)


def clean_search_query(text: str) -> str:
    normalized = text.strip()
    for prefix in (
        "請幫我找出",
        "麻煩幫我找出",
        "幫我找出",
        "請幫我找",
        "麻煩幫我找",
        "幫我找",
        "/找",
        "找一下",
        "搜尋",
        "查一下",
        "找",
    ):
        if normalized.startswith(prefix):
            candidate = normalized[len(prefix) :].strip(" ：:")
            return candidate or normalized
    return normalized


# r110: how long a link save's reply waits for the page, so its card can
# name the link by its subject. Threads posts measured 1.5-2.7s from the Pi.
LINK_SUBJECT_WAIT_SECONDS = 3.5
# r112: how long a photo card waits to learn the shapes of photos saved
# before r107 (their small copy is made from Telegram the first time).
PHOTO_SIZE_WAIT_SECONDS = 2.5
# r114: how many photos a 「…」 list shows (the photo card's limit).
PHOTO_PERIOD_LIMIT = 10

class Processor:
    def __init__(
        self,
        settings: Settings,
        database: Database,
        line: LineClient,
        telegram: TelegramClient,
        gemini: AIService,
        search: SearchService,
        signer: DownloadSigner,
        web: FirecrawlService | None = None,
        *,
        download_cache: DownloadCache | None = None,
        shadow_search: SearchService | None = None,
    ):
        self.settings = settings
        self.database = database
        self.line = line
        self.telegram = telegram
        self.gemini = gemini
        self.search = search
        self.signer = signer
        self.web = web
        self.download_cache = download_cache
        self.shadow_search = shadow_search
        self._understanding_budget: understanding.Budget | None = None
        self._understanding_tasks: set[asyncio.Task[Any]] = set()
        self._early_reading: asyncio.Task[Any] | None = None
        self._shadow_search_semaphore = asyncio.Semaphore(1)
        self._retrieval_source_selector = RetrievalSourceSelector()
        self._context_assembler = ContextAssembler()
        self._response_retry_key: str | None = None
        self._notice_retry_key: str | None = None
        self._reply_token: str | None = None
        self._source_message_id: str | None = None
        self._response_target: str | None = None
        self._mention_targets: list[dict[str, str]] = []
        self._plain_person_target: dict[str, str] | None = None
        self._current_event: dict[str, Any] | None = None
        # The scheduled reminder this text message quote-replies to, set per
        # message by _handle_quoted_reminder().
        self._quoted_reminder_id: int | None = None
        self._final_response_started = False
        self._slow_notice_sent = False
        self._response_lock = asyncio.Lock()
        self._background_tasks: set[asyncio.Task[Any]] = set()
        # r136: 記帳, read locally (app/ledger_flow.py).
        self.ledger = LedgerFlow(self)

    @staticmethod
    def _public_system_answer(text: str) -> str | None:
        """Answer storage/implementation questions without exposing internals."""

        normalized = re.sub(r"\s+", "", text).lower()
        if not any(term in normalized for term in _INTERNAL_STORAGE_QUESTION_TERMS):
            return None
        if any(term in normalized for term in ("開發者", "誰能看", "看得到", "誰看")):
            return "你的私人內容只會在授權的聊天範圍內使用，開發者不會在對話中看到你的私人記事。"
        return (
            "你的內容會由系統安全保存並用來搜尋，你不需要管理儲存位置；"
            "想找內容時直接描述特徵即可。"
        )

    @staticmethod
    def _capability_question_answer(text: str) -> str | None:
        """Answer a "what can you do" style question with the same canned
        introduction shown on follow -- deterministic and complete instead
        of an AI-improvised answer that varies each time and tends to omit
        capabilities (e.g. reminders)."""

        normalized = re.sub(r"\s+", "", text)
        if any(term in normalized for term in _CAPABILITY_QUESTION_TERMS):
            return FEATURE_INTRODUCTION
        # r133: 「…」 on its own (「…」 is about something
        # else and is left to search).
        if re.fullmatch(
            r"(?:請問|教我|告訴我)?(?:要|該)?(?:怎麼|如何)(?:用|使用)(?:你|Nota|nota)?[?？。!！]*"
            r"|(?:使用)?(?:方法|說明|教學)[?？]*|/?(?:help|Help|HELP)[?？]*|幫助"
            # 「…」「…」「…」 said without 你.
            r"|(?:你|妳)?(?:可以|能|會)(?:做|幹)?(?:什麼|甚麼|啥|嘛|哪些事)(?:呢)?[?？。!！]*",
            normalized,
        ):
            return FEATURE_INTRODUCTION
        if _CAPABILITY_ACTION_RE.search(normalized):
            return FEATURE_INTRODUCTION
        if _CAPABILITY_FEATURE_WORD_RE.search(
            normalized
        ) and _CAPABILITY_QUESTION_WORD_RE.search(normalized):
            return FEATURE_INTRODUCTION
        return None

    @staticmethod
    def _calculate_expression(text: str) -> str | None:
        """Evaluate a small arithmetic expression without executing Python code."""

        candidate = text.strip()
        if not candidate or len(candidate) > 80 or not _CALCULATION_RE.fullmatch(candidate):
            return None
        if not any(char.isdigit() for char in candidate):
            return None
        normalized = (
            candidate.replace(",", "")
            .replace("×", "*")
            .replace("÷", "/")
            .replace("−", "-")
            .replace("x", "*")
            .replace("X", "*")
        )
        try:
            tree = ast.parse(normalized, mode="eval")
        except SyntaxError:
            return None
        if sum(1 for _ in ast.walk(tree)) > 32:
            return None
        if not any(isinstance(node, ast.BinOp) for node in ast.walk(tree)):
            # A bare number (or a signed/parenthesized one, e.g. "2", "-5",
            # "(3)") parses as a valid expression but was never actually a
            # calculation request — nobody sends "2" expecting "2 = 2"
            # back. Only text that performs an actual operation (contains
            # at least one +-*/% between two operands) counts. Anything
            # else must fall through to genuine intent understanding
            # instead of this shortcut echoing it back unchanged.
            return None
        operators: dict[type[ast.operator], Any] = {
            ast.Add: lambda left, right: left + right,
            ast.Sub: lambda left, right: left - right,
            ast.Mult: lambda left, right: left * right,
            ast.Div: lambda left, right: left / right,
            ast.Mod: lambda left, right: left % right,
        }

        def evaluate(node: ast.AST) -> int | float:
            if isinstance(node, ast.Expression):
                return evaluate(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                if isinstance(node.value, bool):
                    raise TypeError("boolean")
                return node.value
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = evaluate(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value
            if isinstance(node, ast.BinOp) and type(node.op) in operators:
                left = evaluate(node.left)
                right = evaluate(node.right)
                if isinstance(node.op, ast.Div) and right == 0:
                    raise ZeroDivisionError
                value = operators[type(node.op)](left, right)
                if abs(value) > 10**24 or not math.isfinite(float(value)):
                    raise ValueError("out_of_range")
                return value
            raise ValueError("unsupported_expression")

        try:
            result = evaluate(tree)
        except (ArithmeticError, ValueError, TypeError, OverflowError):
            return None
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        if isinstance(result, int):
            rendered = f"{result:,}"
        else:
            rendered = f"{result:,.10g}"
        display = re.sub(r"\s+", " ", candidate)
        return f"{display} = {rendered}"

    async def _answer_relay(self, user_id: str, relay: tuple[bool, str]) -> None:
        _, relay_text = relay
        if relay_text:
            await self._respond(
                user_id,
                relay_text,
                intent="send_message",
                action_status="completed",
            )
            return
        target_name = "對方"
        if self._mention_targets:
            target_name = str(self._mention_targets[0].get("display_name") or target_name)
        elif self._plain_person_target:
            target_name = str(self._plain_person_target.get("display_name") or target_name)
        await self._respond(
            user_id,
            f"你要我跟 {target_name} 說什麼？",
            intent="send_message",
            action_status="clarifying",
        )

    def _relay_request(self, text: str) -> tuple[bool, str] | None:
        """Recognize a request to say a short message to a mentioned member."""

        if not self._response_target or not self._response_target.startswith("C"):
            return None
        if not self._mention_targets and not self._plain_person_target:
            return None
        match = re.search(
            r"(?:^|\s)(?:請|幫我)?\s*(?:跟|向|對)?\s*"
            r"(?P<before>@[^\s]+\s*)?"
            r"(?:說|告訴|轉告|傳話|叫)\s*[:：]?\s*"
            r"(?P<after>@[^\s]+\s*)?(?P<message>.*)$",
            text.strip(),
        )
        if match is None:
            return None
        relay_text = match.group("message").strip()
        if self._plain_person_target:
            relay_text = remove_person_from_text(
                relay_text,
                str(self._plain_person_target.get("display_name") or ""),
            )
        return True, relay_text.strip()

    async def run_job(self, payload: dict[str, Any]) -> None:
        event = payload["event"]
        message = event.get("message") or {}
        idempotency_source = str(
            event.get("_command_message_id")
            or message.get("id")
            or event.get("webhookEventId")
            or ""
        )
        self._response_retry_key = (
            str(uuid5(NAMESPACE_URL, f"line-ai-notebook:{idempotency_source}:final"))
            if idempotency_source
            else None
        )
        # A distinct key from self._response_retry_key: the slow-response
        # "still processing" notice and the eventual real answer are two
        # genuinely separate pushes for the same inbound message. Sharing one
        # retry key between them made LINE's own dedup treat the real answer
        # as a duplicate of the notice and silently drop it once the notice
        # had already gone out — the same failure shape r19/r20 fixed for
        # multi-candidate delivery, recurring here on this push path (r29).
        self._notice_retry_key = (
            str(uuid5(NAMESPACE_URL, f"line-ai-notebook:{idempotency_source}:notice"))
            if idempotency_source
            else None
        )
        self._reply_token = self._eligible_reply_token(event)
        self._source_message_id = str(
            event.get("_command_message_id") or message.get("id") or ""
        ) or None
        self._response_target = response_target(event)
        self._mention_targets = [
            dict(item) for item in event.get("_mention_targets") or [] if isinstance(item, dict)
        ]
        plain_target = event.get("_plain_person_target")
        self._plain_person_target = (
            dict(plain_target) if isinstance(plain_target, dict) else None
        )
        self._current_event = event
        self._final_response_started = False
        self._slow_notice_sent = False
        timing = call_timing.start()
        slow_notice_task: asyncio.Task[None] | None = None
        if not payload.get("cache_only") and event.get("type") == "message":
            slow_notice_task = asyncio.create_task(
                self._slow_response_notice(),
                name=f"slow-response-{idempotency_source[-8:] or 'message'}",
            )
        try:
            if payload.get("cache_only"):
                await self._cache_group_media(event)
                return
            event_type = event.get("type")
            if event_type == "unsend":
                await self._handle_unsend(event)
                return
            if event_type == "postback":
                await self._handle_postback(event)
                return
            if event_type != "message":
                return
            scope_id = response_target(event)
            if not scope_id:
                return
            message_type = message.get("type")
            quoted_note_id = event.get("_quoted_note_id")
            if quoted_note_id is not None:
                self._refresh_quoted_note_referent(scope_id, int(quoted_note_id))
            referenced = event.get("_referenced_message")
            if isinstance(referenced, dict):
                await self._handle_referenced_message(
                    event,
                    scope_id,
                    message,
                    referenced,
                )
                return
            if message_type == "text":
                if event.get("_force_save"):
                    await self._save_text(
                        event,
                        scope_id,
                        message,
                        str(message.get("text") or "").strip(),
                    )
                else:
                    await self._handle_text(event, scope_id, message)
            elif message_type in {"image", "file", "audio", "video"}:
                await self._handle_binary(event, scope_id, message)
            else:
                await self._respond(
                    scope_id,
                    f"目前尚未支援 {message_type or '此'} 類型。",
                    intent="unsupported",
                    action_status="unavailable",
                )
        finally:
            if slow_notice_task is not None:
                slow_notice_task.cancel()
                try:
                    await slow_notice_task
                except asyncio.CancelledError:
                    pass
            self._log_message_timing(payload, event, call_timing.finish(timing))
            self._response_retry_key = None
            self._notice_retry_key = None
            self._reply_token = None
            self._source_message_id = None
            self._response_target = None
            self._mention_targets = []
            self._plain_person_target = None
            self._current_event = None
            self._quoted_reminder_id = None
            self._early_reading = None
            self._final_response_started = False
            self._slow_notice_sent = False

    def _log_message_timing(
        self,
        payload: dict[str, Any],
        event: dict[str, Any],
        timeline: call_timing.Timeline | None,
    ) -> None:
        """One line per processed message saying where its time went (r97).
        r111: the same record is also kept in data/metrics/, which survives
        the Pi's reboots; its journal does not.

        Only ids, kinds, durations and sizes -- never the message text."""

        if timeline is None or payload.get("cache_only") or event.get("type") != "message":
            return
        try:
            message = event.get("message") or {}
            message_id = str(message.get("id") or "")[-6:] or "-"
            kind = str(message.get("type") or "-")
            LOGGER.info(
                "message_timing message=%s kind=%s %s",
                message_id,
                kind,
                call_timing.summary(timeline),
            )
            self._record_metric(
                "message_timing",
                {"message": message_id, "kind": kind, **call_timing.as_record(timeline)},
            )
        except Exception:
            LOGGER.debug("Could not log message timing", exc_info=True)

    def _record_metric(self, kind: str, record: dict[str, Any]) -> None:
        settings = getattr(self, "settings", None)
        if settings is not None:
            metrics_log.append(metrics_log.metrics_dir(settings), kind, record)

    async def _slow_response_notice(self) -> None:
        """Use an inbound reply token before it expires when work is slow."""

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.settings.slow_response_notice_seconds
        await asyncio.sleep(max(0.0, self.settings.slow_response_notice_seconds - 3.0))
        if self._final_response_started:
            return
        remaining = deadline - loop.time()
        if remaining > 0:
            await asyncio.sleep(remaining)
        if self._final_response_started:
            return
        notice = "正在處理中，請稍候。"
        async with self._response_lock:
            if self._final_response_started:
                return
            reply_token = self._take_reply_token()
            try:
                if reply_token:
                    await self.line.reply_text(reply_token, notice)
                else:
                    await self.line.push_text(
                        self._line_target(self._response_target or ""),
                        notice,
                        retry_key=self._notice_retry_key,
                    )
            except TypeError as error:
                if "retry_key" not in str(error):
                    raise
                await self.line.push_text(self._line_target(self._response_target or ""), notice)
            except Exception:
                LOGGER.exception("Failed to send slow response notice")
                return
            self._slow_notice_sent = True
            if self._current_event is not None:
                self._current_event["_slow_notice_sent"] = True

    async def _cache_group_media(self, event: dict[str, Any]) -> None:
        message = event.get("message") or {}
        message_id = str(message.get("id") or "")
        scope_id = response_target(event)
        if not message_id or not scope_id:
            return
        kind = str(message.get("type") or "file")
        if kind not in {"image", "file", "audio", "video"}:
            return
        file_name = self._file_name(message, kind, message_id)
        relative = cache_file_name(scope_id, message_id, file_name)
        target = self.settings.group_context_dir / relative
        try:
            downloaded = await self.line.download_content(message_id, target)
        except Exception as error:
            self.database.update_cached_chat_file(
                scope_id,
                message_id,
                error_message=str(error),
            )
            LOGGER.info("Could not cache unrequested group media: %s", error)
            return
        self.database.update_cached_chat_file(
            scope_id,
            message_id,
            cached_path=str(target),
            mime_type=downloaded.mime_type,
            file_size=downloaded.size,
            error_message=None,
        )

    async def _handle_referenced_message(
        self,
        event: dict[str, Any],
        scope_id: str,
        command_message: dict[str, Any],
        referenced: dict[str, Any],
    ) -> None:
        command = str(command_message.get("text") or "").strip()
        command_id = str(command_message.get("id") or "") or None
        self.database.add_conversation_turn(
            scope_id,
            "user",
            command or "回覆這則內容",
            source_message_id=command_id,
        )
        self.database.add_conversation_event(
            scope_id,
            "user",
            command or "回覆這則內容",
            event_type="quoted_message",
            source_message_id=command_id,
        )
        message_type = str(referenced.get("message_type") or "text")
        context = short_reference_context(referenced)
        if message_type == "sticker":
            await self._handle_referenced_sticker(
                scope_id,
                command,
                command_id,
                referenced,
            )
            return
        if message_type == "text":
            text_content = str(referenced.get("text_content") or "").strip()
            urls = self._extract_urls(text_content)
            if urls and self.web is not None:
                try:
                    async with call_timing.timed("web_scrape", "firecrawl"):
                        pages = await asyncio.gather(
                            *(self.web.scrape(url) for url in urls[:3])
                        )
                except Exception:
                    LOGGER.exception("Could not read quoted URL content")
                else:
                    context = self._searchable_content(
                        context,
                        self._format_web_pages(pages),
                    )
        elif message_type in {"image", "file", "audio", "video"}:
            message_id = str(referenced.get("line_message_id") or "")
            cached_path = Path(str(referenced.get("cached_path") or ""))
            if not cached_path.is_file():
                if not message_id:
                    await self._respond(
                        scope_id,
                        "找不到被回覆的原始內容，請重新傳送一次。",
                        intent="quoted_content",
                        action_status="unavailable",
                    )
                    return
                file_name = str(referenced.get("file_name") or f"{message_id}.bin")
                cached_path = self.settings.group_context_dir / cache_file_name(
                    scope_id,
                    message_id,
                    file_name,
                )
                try:
                    downloaded = await self.line.download_content(message_id, cached_path)
                except Exception:
                    await self._respond(
                        scope_id,
                        "LINE 已無法取得被回覆的原檔，請重新傳送一次。",
                        intent="quoted_content",
                        action_status="unavailable",
                    )
                    return
                self.database.update_cached_chat_file(
                    scope_id,
                    message_id,
                    cached_path=str(cached_path),
                    mime_type=downloaded.mime_type,
                    file_size=downloaded.size,
                )
            mime_type = detect_mime_type(
                cached_path,
                str(referenced.get("mime_type") or "application/octet-stream"),
            )
            extracted = await asyncio.to_thread(extract_text, cached_path, mime_type)
            if self._can_send_to_gemini(mime_type):
                analysis = await self.gemini.analyze_media(
                    cached_path,
                    mime_type,
                    extracted,
                )
            else:
                analysis = await self.gemini.analyze_text(
                    extracted or context,
                    str(referenced.get("file_name") or "被回覆的檔案"),
                )
            context = self._searchable_content(
                context,
                extracted,
                analysis.summary,
                analysis.searchable_text,
            )
        else:
            await self._respond(
                scope_id,
                "目前無法讀取這種被回覆的訊息類型。",
                intent="quoted_content",
                action_status="unavailable",
            )
            return

        question = command or "請簡短說明這則內容。"
        answer = await self.gemini.answer_conversation(question, context)
        await self._respond(
            scope_id,
            answer.answer,
            intent="quoted_content",
            action_status="completed",
        )

    async def _handle_referenced_sticker(
        self,
        scope_id: str,
        command: str,
        command_id: str | None,
        referenced: dict[str, Any],
    ) -> None:
        if not has_explicit_delivery_intent(command, referenced_kind="sticker"):
            await self._respond(
                scope_id,
                "請告訴我要把這張貼圖傳給誰，以及是否要指定時間。",
                intent="deliver_sticker",
                action_status="clarifying",
            )
            return
        payload = decode_cached_payload(referenced)
        original_message = dict((payload.get("event") or {}).get("message") or {})
        package_id = str(original_message.get("packageId") or "")
        sticker_id = str(original_message.get("stickerId") or "")
        if not package_id or not sticker_id:
            await self._respond(
                scope_id,
                "這張貼圖缺少 LINE 的貼圖識別資料，請重新傳送一次。",
                intent="deliver_sticker",
                action_status="unavailable",
            )
            return

        person = self._current_person_target() or {}
        name = str(person.get("display_name") or "").strip()
        mentions = [dict(person)] if person.get("user_id") else []
        target_label = f"@{name}" if name and mentions else name
        caption = f"{target_label}，這張貼圖給你。" if target_label else "這張貼圖給你。"
        due_at, due_error, _, _, _ = parse_due_expression(command)
        delivery_key = str(
            uuid5(
                NAMESPACE_URL,
                "line-ai-notebook:sticker-delivery:"
                f"{command_id or self._source_message_id or command}",
            )
        )
        if due_at is not None and not due_error:
            self.database.schedule_delivery(
                user_id=scope_id,
                kind="sticker",
                payload={
                    "package_id": package_id,
                    "sticker_id": sticker_id,
                    "text": caption,
                    "mentions": mentions,
                },
                available_at=due_at,
                idempotency_key=delivery_key,
            )
            relative = re.search(
                r"[0-9０-９一二兩三四五六七八九十百〇零]+\s*(?:秒鐘?|分鐘?|分|小時|鐘頭|天)\s*(?:後|以後)",
                command,
            )
            when = relative.group(0) if relative else format_due_at(due_at)
            recipient = f"給 {target_label}" if target_label else ""
            await self._respond(
                scope_id,
                f"好，我會在{when}{recipient}傳這張貼圖。",
                intent="deliver_sticker",
                action_status="scheduled",
            )
            return
        if due_error:
            await self._respond(
                scope_id,
                due_error,
                intent="deliver_sticker",
                action_status="clarifying",
            )
            return
        self._final_response_started = True
        try:
            reply_token = self._take_reply_token()
            if reply_token and hasattr(self.line, "reply_sticker"):
                try:
                    await self.line.reply_sticker(
                        reply_token,
                        package_id,
                        sticker_id,
                        caption=caption,
                        mentions=mentions,
                    )
                except Exception:
                    LOGGER.warning(
                        "LINE sticker reply failed; falling back to push",
                        exc_info=True,
                    )
                    await self.line.push_sticker(
                        scope_id,
                        package_id,
                        sticker_id,
                        caption=caption,
                        mentions=mentions,
                        retry_key=delivery_key,
                    )
            else:
                await self.line.push_sticker(
                    scope_id,
                    package_id,
                    sticker_id,
                    caption=caption,
                    mentions=mentions,
                    retry_key=delivery_key,
                )
        except Exception:
            LOGGER.exception("Immediate sticker delivery failed")
            await self._respond(
                scope_id,
                "貼圖傳送失敗，請稍後再試。",
                intent="deliver_sticker",
                action_status="failed",
            )
            return
        self._record_assistant_response(
            scope_id,
            caption,
            intent="deliver_sticker",
            action_status="completed",
        )

    async def _handle_text(
        self,
        event: dict[str, Any],
        user_id: str,
        message: dict[str, Any],
    ) -> None:
        text = str(message.get("text") or "").strip()
        if not text:
            return
        self._quoted_reminder_id = None
        self._early_reading = None
        source_message_id = str(message.get("id") or "") or None
        self._source_message_id = source_message_id
        if source_message_id and hasattr(self.database, "get_response_receipt"):
            receipt = self.database.get_response_receipt(user_id, source_message_id)
            if receipt is not None:
                await self._push_response_text(user_id, str(receipt["response_text"]))
                return
        # The current turn must not appear twice in the model prompt. Read prior
        # context first, then persist the incoming message exactly once.
        prior_context = self._conversation_context_text(user_id)
        group_context = str(event.get("_group_continuation_context") or "").strip()
        if group_context:
            prior_context = "\n".join(
                part for part in (prior_context, group_context) if part
            )
        self.database.add_conversation_turn(
            user_id,
            "user",
            text,
            source_message_id=source_message_id,
        )
        self.database.add_conversation_event(
            user_id,
            "user",
            text,
            source_message_id=source_message_id,
        )

        # Explicit slash commands are deterministic administration shortcuts and
        # do not need an LLM proposal.
        if text == "/最近" or _RECENT_RE.fullmatch(re.sub(r"\s+", "", text)):
            await self._recent(user_id)
            return
        if text.startswith("/原文"):
            await self._show_original(user_id, text)
            return
        if text.startswith("/刪除"):
            await self._delete_one(user_id, text)
            return
        if text.startswith("/清空"):
            await self._clear(user_id, text)
            return
        # r104: what the card buttons send (「…」…). They name
        # the note, so they need no model and no guessing.
        card_command = cards.card_command(text)
        if card_command is not None:
            await self._handle_card_command(user_id, *card_command)
            return
        # r136: a ledger card's button (「…」「…」),
        # before any open question could take it as its answer.
        if await self.ledger.command(user_id, text):
            return
        # r138: the local rules or Gemini, decided now; Gemini is asked at
        # once while the checks below run.
        if self._routes_to_cloud(event, user_id, text):
            self._start_early_reading(text, prior_context)
        # r128: 「…」 -- the person's own calendar subscription.
        if is_calendar_feed_request(text):
            await self._calendar_feed(event, user_id)
            return
        # r114: 「…」「…」 -- nothing but a period and photos,
        # so the answer is a list by date: no model, no search ranking.
        period = parse_photo_period(text)
        if period is not None:
            await self._photo_period(user_id, period, text)
            return
        # r115: 「…」 -- a repeating reminder, read locally.
        # Before this the 每天 wording went to the model as a preference and
        # came back as a one-off.
        repeat = parse_repeat_reminder(text)
        if repeat is not None:
            await self._repeat_reminder(user_id, message, text, repeat)
            return

        confirmed_note_id = self._confirmed_cancel_note_id(text)
        if confirmed_note_id is not None:
            self.database.clear_pending_cancel(user_id)
            await self._delete_confirmed(user_id, confirmed_note_id)
            return

        if await self._handle_quoted_reminder(event, user_id, text):
            return
        pending = self.database.get_pending_cancel(
            user_id, max_age_minutes=DELETE_CONFIRMATION_MINUTES
        )
        if pending is not None:
            decision = await self._confirmation_decision(text)
            if decision == "confirm":
                await self._delete_confirmed(user_id, int(pending["note_id"]))
                return
            if decision == "reject":
                self.database.clear_pending_cancel(user_id)
                await self._respond(
                    user_id,
                    "好，這項內容會保留。",
                    intent="cancel_item",
                    action_status="cancelled",
                )
                return
            self.database.clear_pending_cancel(user_id)
        active_task = self.database.get_active_assistant_task(user_id)
        # r136: 記帳 -- 「…」「…」「…」, and right after an
        # entry 「…」「…」「…」. Read locally, so it works
        # when the model gives nothing; a reminder or a note is never taken.
        if await self.ledger.handle(user_id, text, active_task=active_task):
            return
        active_search = self._active_search(user_id)
        if (
            active_search is not None
            and active_search.get("status") == "ambiguous"
            and active_search.get("wants_delivery")
        ):
            candidate_ids = [
                int(note_id) for note_id in active_search.get("candidate_note_ids") or []
            ]
            if candidate_ids:
                disambiguation_query = str(active_search.get("query") or "")
                choice = self._parse_candidate_choice(text, len(candidate_ids))
                if choice is not None:
                    # A single numbered pick out of several leaves the same
                    # list open, so a later reply — including a LINE
                    # quote-reply back to the original question, which
                    # carries no id we can resolve (see r13) — can still
                    # pick another one from it, instead of falling through
                    # to unrelated routing (or the arithmetic shortcut)
                    # once this state is gone. Only clears once picking
                    # leaves nothing left to pick from.
                    if await self._deliver_one_candidate(
                        user_id,
                        candidate_ids[choice - 1],
                        disambiguation_query,
                        clear_active_search=len(candidate_ids) == 1,
                    ):
                        return
        referent = self._current_referent(user_id)
        reminder_referent = self._last_reminder_referent(user_id)
        if reminder_referent is None:
            reminder_referent = self._reminder_target_reference(user_id, text)

        # Real 2026-09-02 production case: quote-replying to the bot's own
        # note confirmation with a short follow-up ("…") kept failing
        # across many real attempts, and each attempt's LLM classification
        # was DIFFERENT (save, clarify with a reason, clarify without one) --
        # five prior fixes (r61, r63, r64, r65, r66) each patched exactly one
        # of those specific classification outcomes, and the next real
        # attempt just hit a different one. The model has no reliable
        # classification for "a short label with no verb, quote-replying a
        # note confirmation" — chasing it via DialoguePolicy branches is
        # structurally a moving target. quoted_note_id (set by main.py,
        # resolving LINE's own quotedMessageId against the bot's past
        # outbound_note_messages -- see r62) is a deterministic, structural
        # signal computed before any AI call, so bypass classification
        # entirely for this narrow, well-defined shape: same precedent as
        # _calculate_expression()'s and DialoguePolicy.is_reaction()'s own
        # deterministic shortcuts below. Falls through to normal AI routing
        # (unchanged) for anything that looks like a question, an explicit
        # save/reminder request, or a different command -- see r66's
        # _append_to_referenced_note() for what this merges into.
        quoted_note_id = event.get("_quoted_note_id")
        if (
            quoted_note_id is not None
            and active_task is None
            and reminder_referent is None
            and not DialoguePolicy.is_reaction(text)
            and not DialoguePolicy.is_information_question(text)
            and not DialoguePolicy.has_explicit_save_intent(text)
            and not DialoguePolicy.looks_like_a_different_command(text)
            and not has_explicit_reminder_intent(text)
        ):
            if await self._append_to_referenced_note(user_id, int(quoted_note_id), text):
                return

        relay = self._relay_request(text)
        if relay is not None:
            await self._answer_relay(user_id, relay)
            return

        # A standalone arithmetic expression is a direct answer request, not a
        # note/search command.  Keep it local and bounded so the model cannot
        # turn a simple calculation into a clarification loop.
        if active_task is None and reminder_referent is None:
            calculation = self._calculate_expression(text)
            if calculation is not None:
                await self._respond(
                    user_id,
                    calculation,
                    intent="answer_question",
                    action_status="completed",
                )
                return

        echoed = self._confirmed_echoed_reminder(user_id, text)
        if echoed and await self._handle_reminder_text(user_id, message, echoed):
            return
        routing_text = self._person_aware_reminder_text(text)
        understood = False  # r138: the proposal is Gemini's reading
        quoted_message_text = str(event.get("_quoted_message_text") or "").strip()
        quoted_search_refinement = bool(event.get("_quoted_direct_message")) and (
            (
                active_search is not None
                or (
                    quoted_message_text
                    and DialoguePolicy._looks_like_an_implicit_query(routing_text)
                )
            )
            and active_task is None
            and reminder_referent is None
            and not DialoguePolicy.is_reaction(text)
            and not DialoguePolicy.is_information_question(text)
            and not DialoguePolicy.has_explicit_save_intent(text)
            and not DialoguePolicy.looks_like_a_different_command(text)
            and not has_explicit_reminder_intent(text)
        )
        if quoted_search_refinement:
            # A direct-chat quote of a previous query or disambiguation reply
            # is a deterministic continuation signal, even when the quoted
            # message was never a saved note and therefore cannot resolve to
            # _quoted_note_id.  This prevents a short label such as
            # "…" from being classified as a brand-new save.  When the
            # quoted message was a prior unsaved query, use that text as the
            # query seed and avoid concatenating a stale active-search query.
            quoted_query = " ".join(
                part for part in (quoted_message_text, routing_text) if part
            )
            search_context = active_search or {}
            proposal = AssistantCommand(
                intent="search",
                relation=("new_command" if quoted_message_text else "continuation"),
                query=quoted_query or routing_text,
                target_kind=str(search_context.get("target_kind") or "unknown"),
                wants_delivery=bool(search_context.get("wants_delivery")),
                output_mode=(
                    "send_original"
                    if bool(search_context.get("wants_delivery"))
                    else "text_only"
                ),
                evidence_spans=[routing_text],
                confidence=0.95,
            )
        else:
            fast_proposal = self._exact_lookup_proposal(
                event,
                user_id,
                routing_text,
                active_task=active_task,
                reminder_referent=reminder_referent,
                active_search=active_search,
            )
            if fast_proposal is None:
                fast_proposal = self._local_delivery_proposal(
                    event,
                    user_id,
                    routing_text,
                    active_task=active_task,
                    reminder_referent=reminder_referent,
                    active_search=active_search,
                )
            if fast_proposal is not None:
                # The fast path only gets past an open search by closing it.
                active_search = None
            # r138: what no rule settles goes to Gemini, not the small model.
            if fast_proposal is None and not self._locally_decided(
                routing_text, active_task, reminder_referent
            ):
                canned = (
                    self._canned_answer(
                        text,
                        small_talk=active_task is None
                        and self._pending_clarification(user_id) is None,
                    )
                    if self._understanding_on()
                    else None
                )
                if canned:
                    await self._respond(
                        user_id, canned, intent="answer_question", action_status="completed"
                    )
                    return
                reading = await self._take_reading(routing_text, prior_context)
                if reading is not None:
                    if await self._act_on_reading(event, user_id, text, reading, active_task):
                        return
                    if reading.action in understanding.COMMAND_INTENTS:
                        fast_proposal = self._command_from_reading(
                            routing_text, reading, active_task, reminder_referent
                        )
                        understood = True
            proposal = (
                fast_proposal
                if fast_proposal is not None
                else await self._propose_dialogue(
                    routing_text,
                    prior_context,
                    active_task=active_task,
                    reminder_referent=reminder_referent,
                    active_search=active_search,
                )
            )
        proposal = self._normalize_dialogue_proposal(
            routing_text,
            proposal,
            active_task,
            reminder_referent,
            referent,
            active_search,
        )
        ambiguous_person = self._resolve_person_target(user_id, proposal, text)
        resolved_routing_text = self._person_aware_reminder_text(text)
        if resolved_routing_text != routing_text:
            routing_text = resolved_routing_text
            proposal = self._normalize_dialogue_proposal(
                routing_text,
                proposal,
                active_task,
                reminder_referent,
                referent,
                active_search,
            )
        if ambiguous_person:
            await self._respond(
                user_id,
                f"群組裡有多位叫 {ambiguous_person} 的成員，請直接標註要提醒的人。",
                intent=(
                    proposal.intent
                    if proposal.intent in {
                        "create_reminder",
                        "update_reminder",
                        "cancel_reminder",
                    }
                    else "create_reminder"
                ),
                action_status="clarifying",
            )
            return
        self._apply_learning_candidates(user_id, text, proposal, referent)

        if active_search is not None:
            proposal = self._merge_active_search_proposal(text, proposal, active_search)
            if proposal.intent != "search" and (
                proposal.relation == "new_command"
                or DialoguePolicy.has_explicit_save_intent(text)
                or DialoguePolicy.is_information_question(text)
            ):
                self._clear_active_search(user_id)
        decision = DialoguePolicy.validate(
            routing_text,
            proposal,
            has_active_task=active_task is not None,
            has_referent=referent is not None,
            has_reminder_referent=reminder_referent is not None,
            has_pending_question=self._pending_clarification(user_id) is not None,
            referent_kind=self._referent_kind(referent),
            understood=understood,
        )
        proposal_id = self._record_tool_proposal(
            user_id,
            source_message_id,
            proposal,
            decision.action,
            decision.reason,
        )

        if decision.action != "execute":
            await self._handle_non_tool_dialogue(
                user_id,
                text,
                prior_context,
                decision.action,
                decision.reason,
                proposal,
            )
            self._record_tool_execution(
                user_id,
                proposal_id,
                str(proposal.intent),
                "rejected",
                decision.reason,
            )
            return

        proposal = decision.proposal
        if active_task is not None:
            if self._is_active_task_cancel(text):
                if await self._handle_active_task(user_id, message, text):
                    self._record_tool_execution(
                        user_id,
                        proposal_id,
                        str(proposal.intent),
                        "completed",
                        "active_task_cancelled",
                    )
                    return
            if proposal.relation in {"slot_answer", "correction", "continuation"}:
                if await self._handle_active_task(user_id, message, text):
                    self._record_tool_execution(
                        user_id,
                        proposal_id,
                        str(proposal.intent),
                        "completed",
                        "active_task_updated",
                    )
                    return
            else:
                # Exclusion, not enumeration (r19/r25 lesson, processor.py
                # ~1611): anything that isn't a recognized continuation
                # relation supersedes the active task instead of leaving it
                # to linger untouched until its 120-minute TTL. The prior
                # `elif relation == "new_command"` left "unknown"/
                # "refer_back"/"reaction" etc. in a silent third state —
                # neither advanced nor closed — where a later bare time
                # reply like "…" could still be misread as answering this
                # now-stale task (r30).
                self.database.finish_assistant_task(
                    int(active_task["id"]),
                    user_id,
                    "superseded",
                )

        is_reminder_followup = proposal.relation in {"correction", "refer_back"}
        if is_reminder_followup and await self._handle_reminder_followup(user_id, text):
            self._record_tool_execution(
                user_id,
                proposal_id,
                str(proposal.intent),
                "completed",
                "reminder_corrected",
            )
            return

        handled = await self._route_command(
            event,
            user_id,
            message,
            (
                routing_text
                if proposal.intent in {
                    "create_reminder",
                    "update_reminder",
                    "cancel_reminder",
                    "list_reminders",
                }
                else text
            ),
            proposal,
            allow_delivery=decision.allow_delivery,
        )
        self._record_tool_execution(
            user_id,
            proposal_id,
            str(proposal.intent),
            "completed" if handled else "rejected",
            "validated_route" if handled else "no_domain_handler",
        )
        if not handled:
            await self._handle_non_tool_dialogue(
                user_id,
                text,
                prior_context,
                "clarify",
                "no_domain_handler",
                proposal,
            )

    async def _route_command(
        self,
        event: dict[str, Any],
        user_id: str,
        message: dict[str, Any],
        text: str,
        command: AssistantCommand,
        *,
        allow_delivery: bool = False,
    ) -> bool:
        if command.intent == "search":
            referent_note_id: int | None = None
            if command.relation == "refer_back":
                referent = self._current_referent(user_id) or {}
                if referent.get("note_id") is not None:
                    referent_note_id = int(referent["note_id"])
                else:
                    note_ids = list(referent.get("note_ids") or [])
                    if len(note_ids) == 1:
                        referent_note_id = int(note_ids[0])
            async def save_unmatched_text() -> None:
                await self._save_text(event, user_id, message, text)

            await self._answer_query(
                user_id,
                command.query or text,
                text,
                target_kind=command.target_kind,
                wants_delivery=allow_delivery,
                referent_note_id=referent_note_id,
                retrieval_plan=self._retrieval_plan_for_command(command),
                save_fallback=save_unmatched_text,
            )
            return True
        if command.intent == "cancel_item":
            await self._propose_cancel(user_id, command.query or command.content or text)
            return True
        if command.intent == "save":
            if command.relation == "continuation":
                referent = self._current_referent(user_id)
                referent_note_id = referent.get("note_id") if referent else None
                if referent_note_id is not None and await self._append_to_referenced_note(
                    user_id, int(referent_note_id), text
                ):
                    return True
            await self._save_text(event, user_id, message, text, command=command)
            return True
        if command.intent == "list_reminders":
            return await self._handle_reminder_text(
                user_id,
                message,
                text,
            )
        if command.intent == "cancel_reminder":
            if await self._handle_natural_reminder_cancel(user_id, text):
                return True
            target = normalize_reminder_content(command.content or command.query)
            return await self._handle_reminder_text(
                user_id,
                message,
                f"取消{target}提醒",
            )
        if command.intent == "update_reminder":
            target = normalize_reminder_content(command.content or command.query)
            time_text = command.time_text or " ".join(
                part
                for part in (
                    command.date_text,
                    command.period_text,
                    command.clock_text,
                )
                if part
            )
            synthetic = f"把{target}提醒改到{time_text}"
            return await self._handle_reminder_text(user_id, message, synthetic)
        if command.intent == "create_reminder":
            content = normalize_reminder_content(command.content)
            time_text = command.time_text or " ".join(
                part
                for part in (
                    command.date_text,
                    command.period_text,
                    command.clock_text,
                )
                if part
            )
            # r132: 「…」 -- how early goes with the rebuilt
            # request too, or the reminder would come at the time itself. It
            # leads, so 「…」 and 「…」 never read as 「…」.
            advance = advance_phrase(str(message.get("text") or ""))
            synthetic = (
                f"{advance}提醒我{time_text} {content}".strip()
                if advance
                else f"{time_text}提醒我{content}".strip()
            )
            return await self._handle_reminder_text(user_id, message, synthetic)
        return False

    def _retrieval_plan_for_command(self, command: AssistantCommand) -> RetrievalPlan:
        """Select retrieval sources after command validation, before DB access."""

        intent = classify_retrieval_intent(
            command_intent=str(command.intent),
            target_kind=str(command.target_kind),
            query=str(command.query or command.content),
            relation=str(command.relation),
        )
        return self._retrieval_source_selector.select(intent)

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

    @classmethod
    def _exact_lookup_text_eligible(cls, text: str) -> bool:
        """A bare noun-phrase lookup: the shape DialoguePolicy's r69
        implicit-query rule already turns into a search whatever the intent
        model says, minus anything that makes the model's answer matter --
        questions, save/reminder/delete/correction wording, search or
        delivery verbs, URLs, schedule questions, and references the rewrite
        model would have to resolve against the conversation."""

        normalized = re.sub(r"\s+", " ", text).strip()
        compact = re.sub(r"\s+", "", normalized)
        # Only the day/relative-day slots: the clock slot also reads a
        # title like「…」as a time, which is exactly a lookup.
        temporal = extract_temporal_fragments(normalized)
        return bool(
            compact
            and len(compact) <= EXACT_LOOKUP_MAX_CHARS
            and _EXACT_LOOKUP_NAME_CHAR_RE.search(compact)
            and not _FIRST_PERSON_STATEMENT_RE.search(compact)
            and not (temporal.date_text or temporal.relative_text)
            and not DialoguePolicy.is_reaction(normalized)
            and not DialoguePolicy.is_information_question(normalized)
            and not DialoguePolicy.looks_like_a_different_command(normalized)
            and DialoguePolicy._looks_like_an_implicit_query(normalized)
            and not has_transfer_phrasing(normalized)
            and not has_explicit_delivery_intent(normalized)
            and not cls._extract_urls(normalized)
            and not cls._is_schedule_question(normalized)
            and not cls._search_rewrite_needed(normalized)
        )

    def _exact_lookup_proposal(
        self,
        event: dict[str, Any],
        user_id: str,
        text: str,
        *,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
        active_search: dict[str, Any] | None,
    ) -> AssistantCommand | None:
        """Skip the remote intent model for a bare lookup naming one note.

        Live 2026-09-23: interpret_command (Cloudflare) takes 5-10s per
        message and, for bare noun phrases such as「…」,
        mostly answers clarify -- which DialoguePolicy's r69 rule then
        overrides to a search anyway. When the text has that shape and a
        local exact match already pins down a single note, return the same
        search proposal r69 would have produced, without the wait.
        Everything downstream (policy validation, delivery rules,
        _answer_query) is unchanged; anything outside this narrow shape
        still asks the model."""

        probe = getattr(self.search, "exact_match_note_kinds", None)
        source = event.get("source") or {}
        if (
            not callable(probe)
            or source.get("type") != "user"
            or event.get("_group_continuation")
            or event.get("_quoted_note_id") is not None
            or event.get("_quoted_direct_message")
            or active_task is not None
            or reminder_referent is not None
            or not self._exact_lookup_text_eligible(text)
            or self._pending_clarification(user_id) is not None
        ):
            return None
        normalized = re.sub(r"\s+", " ", text).strip()
        matches = probe(user_id, normalized, extract_required_phrases(normalized))
        if len(matches) != 1:
            return None
        ((note_id, kind),) = matches.items()
        if active_search is not None:
            if not self._lookup_moves_on_from(active_search, normalized, note_id):
                return None
            # Live 2026-09-24: once a search left a menu open (kept for 30
            # minutes so another item can still be picked), every later bare
            # lookup lost this fast path and took 8-9s again, and on success
            # the normal path recorded the unrelated lookup as a refinement
            # of the menu's query (「…」-> the 證件編號 note). A lookup
            # that names a note the menu never offered, with no subject in
            # common, has moved on: close the old search and answer exactly
            # as when none was open.
            self._clear_active_search(user_id)
        LOGGER.info(
            "exact lookup fast path user=%s note_id=%s kind=%s",
            hashlib.sha256(user_id.encode()).hexdigest()[:12],
            note_id,
            kind,
        )
        # The matched note's own kind, not a guess from the wording: an
        # unknown target_kind scopes _answer_query to plain notes, which
        # would filter out the very file/image/link the probe just matched
        # by its bare title (e.g.「…」naming a PDF).
        return AssistantCommand(
            intent="search",
            relation="new_command",
            query=normalized,
            target_kind=kind,
            wants_delivery=False,
            output_mode="text_only",
            evidence_spans=[normalized],
            confidence=0.95,
        )

    def _local_delivery_proposal(
        self,
        event: dict[str, Any],
        user_id: str,
        text: str,
        *,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
        active_search: dict[str, Any] | None,
    ) -> AssistantCommand | None:
        """「…」: find-and-send one kind of media, decided locally.

        r98, live history: such requests waited 5-8s for the intent model,
        which once even read 「…」 as
        a reminder. When the message itself asks for delivery of exactly one
        kind of media, in a direct chat with nothing else open, the proposal
        is the one the model gives at best. Everything else, and every
        wording in _LOCAL_DELIVERY_EXCLUDE_RE, still asks the model;
        downstream search, review and delivery are unchanged."""

        source = event.get("source") or {}
        if (
            source.get("type") != "user"
            or event.get("_group_continuation")
            or event.get("_quoted_note_id") is not None
            or event.get("_quoted_direct_message")
            or event.get("_quoted_reminder_id") is not None
            or active_task is not None
            or reminder_referent is not None
            or active_search is not None
            or self._pending_clarification(user_id) is not None
        ):
            return None
        normalized = re.sub(r"\s+", " ", text).strip()
        lowered = normalized.lower()
        kinds = [
            kind
            for kind, terms in _LOCAL_DELIVERY_KINDS
            if any(term in lowered for term in terms)
        ]
        if (
            len(kinds) != 1
            or not has_explicit_delivery_intent(normalized)
            or _LOCAL_DELIVERY_EXCLUDE_RE.search(normalized)
            or self._extract_urls(normalized)
            or DialoguePolicy.has_explicit_save_intent(normalized)
            or has_explicit_reminder_intent(normalized)
            or self._local_cancel_query(normalized) is not None
        ):
            return None
        LOGGER.info(
            "local delivery fast path user=%s kind=%s",
            hashlib.sha256(user_id.encode()).hexdigest()[:12],
            kinds[0],
        )
        return AssistantCommand(
            intent="search",
            relation="new_command",
            query=normalized,
            target_kind=kinds[0],
            wants_delivery=True,
            output_mode="send_original",
            evidence_spans=[normalized],
            confidence=0.95,
        )

    def _locally_decided(
        self,
        text: str,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
    ) -> bool:
        """What the local rules settle without asking any model."""

        return bool(
            DialoguePolicy.is_reaction(text)
            or self._is_schedule_question(text)
            or self._extract_urls(text)
            or self._local_cancel_query(text) is not None
            or self._locally_complete_reminder(text)
            or (
                (active_task is not None or reminder_referent is not None)
                and self._is_context_time_reply(text)
            )
            or self._is_bare_hour_reply(text, active_task)
        )

    def _routes_to_cloud(self, event: dict[str, Any], user_id: str, text: str) -> bool:
        """r138: local rules or Gemini, decided as the message arrives. The
        user: 「…
」. True when no local rule below would take it,
        so Gemini is asked at once while the checks run. A wrong guess costs
        no reply: an unneeded reading is dropped, and a message a rule
        claimed but then let go still asks Gemini where the small model was."""

        if not self._understanding_on():
            return False
        try:
            if (
                self._canned_answer(text)
                or event.get("_quoted_note_id") is not None
                or event.get("_quoted_direct_message")
                or is_calendar_feed_request(text)
                or parse_photo_period(text) is not None
                or parse_repeat_reminder(text) is not None
                or self._confirmed_cancel_note_id(text) is not None
                or self.database.get_pending_cancel(
                    user_id, max_age_minutes=DELETE_CONFIRMATION_MINUTES
                )
                is not None
            ):
                return False
            active_task = self.database.get_active_assistant_task(user_id)
            if (
                (
                    active_task is None
                    and self._pending_clarification(user_id) is None
                    and self._canned_answer(text, small_talk=True)
                )
                or self.ledger.recognizes(user_id, text, active_task=active_task)
                or self._relay_request(text) is not None
                or self._calculate_expression(text) is not None
                or self._confirmed_echoed_reminder(user_id, text)
            ):
                return False
            reminder_referent = self._last_reminder_referent(
                user_id
            ) or self._reminder_target_reference(user_id, text)
            routing_text = self._person_aware_reminder_text(text)
            active_search = self._active_search(user_id)
            if self._locally_decided(routing_text, active_task, reminder_referent):
                return False
            for fast in (self._exact_lookup_proposal, self._local_delivery_proposal):
                if (
                    fast(
                        event,
                        user_id,
                        routing_text,
                        active_task=active_task,
                        reminder_referent=reminder_referent,
                        active_search=active_search,
                    )
                    is not None
                ):
                    return False
        except Exception:
            LOGGER.debug("Upfront routing check failed; left to the local path", exc_info=True)
            return False
        return True

    def _understanding_on(self) -> bool:
        return getattr(
            getattr(self, "settings", None), "understanding_mode", "off"
        ) == "decide" and callable(getattr(self.gemini, "understand_message", None))

    def _canned_answer(self, text: str, *, small_talk: bool = False) -> str | None:
        """The fixed answers to 「…」 and 「…」 (r133); with
        ``small_talk`` (nothing open that 「…」 could be answering), to
        「…」「…」 too (r138)."""

        answer = self._capability_question_answer(text) or self._public_system_answer(text)
        if answer or not small_talk:
            return answer
        words = "".join(ch for ch in text if unicodedata.category(ch)[0] in "LN").lower()
        if ACKNOWLEDGEMENT_RE.fullmatch(text.strip()) or (
            words and SEVERAL_ACKNOWLEDGEMENTS_RE.fullmatch(words)  # 「…」「…」
        ):
            return "好的！"
        return SMALL_TALK_REPLIES.get(words)

    def _start_early_reading(self, text: str, context: str) -> None:
        try:
            task = asyncio.create_task(self._read_message(text, context), name="understanding")
        except Exception:
            return
        self._early_reading = task
        # Kept until done: an unneeded reading still finishes, so its tokens
        # are counted against the budget.
        if not hasattr(self, "_understanding_tasks"):
            self._understanding_tasks = set()
        self._understanding_tasks.add(task)
        task.add_done_callback(self._understanding_tasks.discard)

    async def _take_reading(
        self, text: str, context: str
    ) -> understanding.Understanding | None:
        """The reading asked for as the message arrived, or -- when a rule
        claimed it and then let it go -- one asked for now."""

        task = getattr(self, "_early_reading", None)
        self._early_reading = None
        if task is not None:
            try:
                return await task
            except Exception:
                return None
        return await self._read_message(text, context)

    async def _read_message(
        self, text: str, context: str
    ) -> understanding.Understanding | None:
        """r138: Gemini's reading of a message the rules are not sure of
        (app/understanding.py), within the spending budget. None -- off,
        refused, failed, or not sure enough -- sends it the old way."""

        understand = getattr(self.gemini, "understand_message", None)
        settings = getattr(self, "settings", None)
        if (
            not callable(understand)
            or settings is None
            or getattr(settings, "understanding_mode", "off") != "decide"
        ):
            return None
        try:
            provider = str(getattr(self.gemini, "understanding_provider_name", "gemini"))
            budget = getattr(self, "_understanding_budget", None)
            if budget is None or budget.provider != provider:
                # Groq's free tier costs nothing: only its daily cap counts.
                paid = provider == "gemini"
                self._understanding_budget = understanding.Budget(
                    Path(settings.data_dir) / "ai-usage",
                    daily_calls=settings.gemini_daily_call_cap,
                    monthly_usd=settings.gemini_monthly_budget_usd,
                    input_usd_per_mtok=settings.gemini_input_usd_per_mtok if paid else 0.0,
                    output_usd_per_mtok=settings.gemini_output_usd_per_mtok if paid else 0.0,
                    provider=provider,
                )
            now = datetime.now(TAIPEI)
            reading = await understanding.read_within_budget(
                lambda: understand(text, context, now),
                lambda entry: self._record_metric("understanding", entry),
                str(getattr(self, "_source_message_id", "") or "")[-6:] or "-",
                self._understanding_budget,
                now,
            )
        except Exception:
            LOGGER.warning("Understanding failed; the message goes the old way", exc_info=True)
            return None
        if reading is None:
            return None
        if reading.action != "clarify" and reading.confidence < understanding.MIN_CONFIDENCE:
            return None
        return reading

    def _reading_reply(self, reply: str) -> str:
        candidate = self._sanitize_internal_response(validate_user_response(reply or ""))
        return candidate if candidate and self._looks_like_chinese_explanation(candidate) else ""

    async def _act_on_reading(
        self,
        event: dict[str, Any],
        user_id: str,
        text: str,
        reading: understanding.Understanding,
        active_task: dict[str, Any] | None,
    ) -> bool:
        """r138: carry out a reading that is not one of the commands the
        policy checks (those go on as a proposal). False leaves the message
        to the usual path."""

        action = reading.action
        if action == "answer":
            reply = self._canned_answer(text) or self._reading_reply(reading.reply)
            if not reply:
                return False
            await self._respond(
                user_id, reply, intent="answer_question", action_status="completed"
            )
            return True
        if action == "help":
            if is_ledger_help_request(text) and await self.ledger.handle(
                user_id, text, active_task=active_task
            ):
                return True
            await self._respond(
                user_id,
                FEATURE_INTRODUCTION,
                intent="answer_question",
                action_status="completed",
            )
            return True
        if action == "clarify":
            reply = self._reading_reply(reading.reply)
            if not reply:
                return False
            await self._respond(user_id, reply, intent="clarify", action_status="clarifying")
            return True
        if action in understanding.MONEY_ACTIONS:
            return await self.ledger.handle_reading(user_id, text, reading, active_task=active_task)
        if action == "browse_photos":
            dates = understanding.period_dates(reading.period)
            if dates is None:
                return False
            first, last = dates
            start = datetime(first.year, first.month, first.day, tzinfo=TAIPEI)
            end = datetime(last.year, last.month, last.day, tzinfo=TAIPEI) + timedelta(days=1)
            label = (
                f"{first.month}/{first.day}"
                if first == last
                else f"{first.month}/{first.day}–{last.month}/{last.day}"
            )
            await self._photo_period(user_id, PhotoPeriod(label, start, end), text)
            return True
        if action == "subscribe_calendar":
            await self._calendar_feed(event, user_id)
            return True
        if action == "tell_someone":
            relay = self._relay_request(text)
            if relay is None:
                return False
            await self._answer_relay(user_id, relay)
            return True
        return False

    def _command_from_reading(
        self,
        text: str,
        reading: understanding.Understanding,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
    ) -> AssistantCommand:
        """r138: a reading as the proposal the policy and handlers take. The
        time goes as words Nota's own reminder reader is sure of
        (「…」), so the checked path still sets the reminder."""

        intent = understanding.COMMAND_INTENTS[reading.action]
        relation = "new_command"
        if (
            active_task is not None
            and intent == "create_reminder"
            and str(active_task.get("task_type") or "") == "create_reminder"
        ):
            relation = "slot_answer"
        elif (
            reminder_referent is not None
            and intent in {"update_reminder", "cancel_reminder"}
            and not reading.target
        ):
            relation = "refer_back"
        target = reading.target.strip()
        when = reading.when
        if intent in {"create_reminder", "update_reminder"}:
            # A time Nota's own reader finds in the words wins: Groq's 120b
            # read 「…」 at 15:20 as tomorrow 9:30, where
            # the rule is the nearest one ahead (21:30).
            local = parse_reminder_command(text)
            if local.due_at is not None:
                when = f"{local.due_at.astimezone(TAIPEI):%Y-%m-%dT%H:%M}"
        return AssistantCommand(
            intent=intent,  # type: ignore[arg-type]
            content=(reading.content or (text if intent == "save" else "")).strip(),
            query=target or (text if intent in {"search", "cancel_item"} else ""),
            time_text=understanding.time_phrase(when, datetime.now(TAIPEI)),
            wants_delivery=reading.wants_original,
            output_mode="send_original" if reading.wants_original else "text_only",
            relation=relation,  # type: ignore[arg-type]
            evidence_spans=[text],
            confidence=reading.confidence,
        )

    def _start_intent_shadow(self, text: str) -> asyncio.Task[Any] | None:
        """r101: guess the intent locally, alongside the remote call, only to
        log it next to the remote answer. Local embeddings only -- never a
        remote embedding call for this."""

        embed = getattr(self.gemini, "embed_query", None)
        if getattr(self.gemini, "embedding_provider", "") != "local" or not callable(embed):
            return None
        try:
            return asyncio.create_task(
                intent_shadow.classify(embed, text), name="intent-shadow"
            )
        except Exception:
            return None

    async def _log_intent_shadow(
        self,
        shadow: asyncio.Task[Any] | None,
        proposal: AssistantCommand | None,
    ) -> None:
        if shadow is None:
            return
        try:
            # The remote call takes seconds; the local guess ~0.2s. Never
            # hold the reply for it.
            result = await asyncio.wait_for(shadow, timeout=0.5)
        except Exception:
            shadow.cancel()
            return
        if result is None:
            return
        label, share, similarity = result
        remote = intent_shadow.REMOTE_TO_COARSE.get(proposal.intent if proposal else "", "none")
        message_id = (getattr(self, "_source_message_id", None) or "")[-6:] or "-"
        LOGGER.info(
            "intent_shadow message=%s local=%s share=%.2f sim=%.2f remote=%s agree=%s",
            message_id,
            label,
            share,
            similarity,
            remote,
            "yes" if label == remote else "no",
        )
        self._record_metric(
            "intent_shadow",
            {
                "message": message_id,
                "local": label,
                "share": round(share, 2),
                "sim": round(similarity, 2),
                "remote": remote,
                "agree": label == remote,
            },
        )

    async def _propose_dialogue(
        self,
        text: str,
        prior_context: str,
        *,
        active_task: dict[str, Any] | None = None,
        reminder_referent: dict[str, Any] | None = None,
        active_search: dict[str, Any] | None = None,
    ) -> AssistantCommand:
        if self._locally_decided(text, active_task, reminder_referent):
            seed = AssistantCommand(
                intent="chat" if DialoguePolicy.is_reaction(text) else "unknown",
                relation=(
                    "reaction" if DialoguePolicy.is_reaction(text) else "new_command"
                ),
                evidence_spans=[text],
                confidence=0.95,
            )
            if (
                active_search is not None
                and not DialoguePolicy.is_reaction(text)
                and not DialoguePolicy.has_explicit_save_intent(text)
                and not DialoguePolicy.is_information_question(text)
            ):
                seed = seed.model_copy(update={"relation": "continuation"})
            return self._normalize_dialogue_proposal(
                text,
                seed,
                active_task,
                reminder_referent,
                active_search=active_search,
            )

        proposal: AssistantCommand | None = None
        shadow = self._start_intent_shadow(text)
        if hasattr(self.gemini, "interpret_command"):
            try:
                proposal = await self.gemini.interpret_command(text, prior_context)
            except Exception:
                LOGGER.exception("Dialogue proposal failed")
        await self._log_intent_shadow(shadow, proposal)

        # Compatibility path for test doubles and a bounded safe fallback. The
        # production AIService always implements interpret_command.
        if (
            proposal is None
            and not isinstance(self.gemini, AIService)
            and hasattr(self.gemini, "understand_text")
        ):
            try:
                legacy = await self.gemini.understand_text(text, prior_context)
            except Exception:
                LOGGER.exception("Legacy dialogue proposal failed")
            else:
                intent = {
                    "save": "save",
                    "search": "search",
                    "cancel": "cancel_item",
                }.get(legacy.intent, "unknown")
                proposal = AssistantCommand(
                    intent=intent,
                    content=text if intent == "save" else "",
                    query=legacy.query,
                    target_kind=legacy.target_kind,
                    wants_delivery=legacy.wants_delivery,
                    output_mode=(
                        "send_original"
                        if legacy.wants_delivery and explicit_delivery_requested(text)
                        else "text_only"
                    ),
                    evidence_spans=[text],
                    relation="new_command",
                    confidence=0.80,
                )

        if proposal is None:
            if DialoguePolicy.is_reaction(text):
                proposal = AssistantCommand(
                    intent="chat",
                    relation="reaction",
                    evidence_spans=[text],
                    confidence=1.0,
                )
            elif ACKNOWLEDGEMENT_RE.fullmatch(text.strip()):
                # r135: 「…」「…」 were saved as notes when the model gave nothing.
                proposal = AssistantCommand(
                    intent="chat",
                    evidence_spans=[text],
                    relation="new_command",
                    confidence=1.0,
                )
            elif self._capability_question_answer(text) is not None:
                # r133: 「…」「…」 are answered, not searched or saved.
                proposal = AssistantCommand(
                    intent="chat",
                    evidence_spans=[text],
                    relation="new_command",
                    confidence=1.0,
                )
            elif DialoguePolicy.has_explicit_save_intent(text):
                proposal = AssistantCommand(
                    intent="save",
                    content=DialoguePolicy.saved_words(text),
                    evidence_spans=[text],
                    relation="new_command",
                    confidence=0.70,
                )
            elif any(
                marker in text
                for marker in ("?", "？", "嗎", "呢", "什麼", "為什麼")
            ) or _LOOKUP_CUE_RE.search(text):
                # r133: the policy tries one search for these before asking.
                proposal = AssistantCommand(
                    intent="clarify",
                    evidence_spans=[text],
                    ambiguity_reason="無法可靠判斷這個問題是否在詢問已保存資料",
                    relation="new_command",
                    confidence=0.30,
                )
            else:
                proposal = AssistantCommand(
                    intent="save",
                    content=text,
                    evidence_spans=[text],
                    confidence=0.70,
                )
        return self._normalize_dialogue_proposal(
            text,
            proposal,
            active_task,
            reminder_referent,
            active_search=active_search,
        )

    @classmethod
    def _normalize_dialogue_proposal(
        cls,
        text: str,
        proposal: AssistantCommand,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
        artifact_referent: dict[str, Any] | None = None,
        active_search: dict[str, Any] | None = None,
    ) -> AssistantCommand:
        """Apply deterministic invariants to one model proposal.

        This is not a second free-form router: it only corrects domains that can
        be proven from explicit syntax or an active structured task.
        """
        normalized = text.strip()
        evidence = [normalized] if normalized else []
        # r133: a 「…」 question the model was unsure of (or
        # took for a note) is answered with the introduction -- not searched
        # for, not saved.
        if (
            active_task is None
            and proposal.intent in {"clarify", "unknown", "save"}
            and not DialoguePolicy.has_explicit_save_intent(normalized)
            and cls._capability_question_answer(normalized) is not None
        ):
            return proposal.model_copy(
                update={
                    "intent": "chat",
                    "relation": "new_command",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )
        actionable_intents = {
            "search",
            "cancel_item",
            "create_reminder",
            "update_reminder",
            "cancel_reminder",
        }
        # A message with its own transfer-verb + target + named object
        # (「…」) is a complete, self-contained command. It must
        # not be treated as needing an already-established referent just
        # because the model classified it as some referent-dependent
        # relation instead of new_command — that misclassification alone is
        # enough to make DialoguePolicy.validate() reject an otherwise
        # perfectly clear request for lacking a referent, independent of
        # whether evidence_spans happened to verbatim-quote the text (so
        # this must run before, not inside, the evidence-gate fallback
        # below). Deliberately checks every relation except "new_command"
        # itself (not an enumerated allowlist of ones seen so far) — this
        # was originally scoped to just {refer_back, correction,
        # slot_answer} after r19's diagnosis, but a later, real
        # 2026-08-17 production case had the model call the exact same
        # kind of message "continuation" instead, which that allowlist
        # didn't cover and so wasn't corrected. The message's own
        # self-contained transfer phrasing is what actually proves this is
        # a new command; which specific wrong label the model happened to
        # attach isn't load-bearing, so nothing here should enumerate
        # labels one at a time as each new one turns up. "reaction" is
        # excluded because it is a distinct, legitimate category (a bare
        # acknowledgement like "…") that has_transfer_phrasing should
        # never actually match anyway. Only applies with no active search
        # to merge against — that merge already normalizes relation (and
        # floors confidence) on its own.
        if (
            proposal.intent == "search"
            and active_search is None
            and proposal.relation != "reaction"
            and has_transfer_phrasing(normalized)
        ):
            # AssistantCommand.confidence has no prompt description telling
            # the model what to put there (unlike every other field on this
            # model), so it is unprompted and routinely comes back as its
            # Pydantic default of 0.0 even for a proposal that is otherwise
            # entirely correct. DialoguePolicy.validate() separately rejects
            # anything under 0.45 as "proposal_confidence_too_low" — a real
            # 2026-08-17 production case had every field right (intent,
            # relation now corrected above, evidence_spans, target_reference
            # naming the exact file) yet confidence=0.0 sank it anyway.
            # Every other deterministic correction in this function already
            # floors confidence when it overrides the model's own guess with
            # a trusted structural signal; this one must too, or fixing
            # `relation` here just relocates the same rejection one gate
            # downstream instead of actually fixing it.
            #
            # The floor applies even when the model already returned
            # relation="new_command" on its own (nothing to correct there):
            # a same-night 2026-08-17 production case sent the identical
            # message text twice and got confidence=0.95 once and 0.0 the
            # other time with relation="new_command" both times — the
            # model's self-reported confidence is unreliable on its own
            # merits, independent of whether relation needed fixing, so the
            # structural evidence (has_transfer_phrasing) must floor it
            # either way rather than only when riding along with a relation
            # correction.
            updates: dict[str, Any] = {"confidence": max(proposal.confidence, 0.95)}
            if proposal.relation != "new_command":
                updates["relation"] = "new_command"
            proposal = proposal.model_copy(update=updates)
        if (
            proposal.intent in actionable_intents
            and not has_verified_current_turn_evidence(text, proposal.evidence_spans)
            # r134: 「…」 is one character, too short to count as evidence,
            # yet all there is to say to 「…」.
            and not cls._is_bare_hour_reply(normalized, active_task)
        ):
            # The model's own quoted evidence did not literally match the
            # current message. That usually means it resolved a short
            # reference (「…」naming a document by its own
            # title, or「…」bare-naming one of several candidates
            # just offered) against conversation context instead of quoting
            # the raw text — not that it fabricated the request. Two narrow,
            # purely structural signals are trusted as a fallback rather
            # than discarding an otherwise-correct proposal outright:
            #   - the current message itself uses unambiguous transfer-verb
            #     + target phrasing, regardless of whether a generic
            #     media-type noun also follows it;
            #   - the assistant just asked a clarifying/disambiguation
            #     question (an active search is awaiting an answer), so any
            #     substantive reply is presumptively an attempt to answer
            #     it, scoped the same way group_context.CONTINUATION_ACKS
            #     is scoped to an active dialogue window.
            trusts_current_text = bool(normalized) and proposal.intent == "search" and (
                has_transfer_phrasing(normalized)
                or (
                    active_search is not None
                    and active_search.get("status") in {"ambiguous", "awaiting_refinement"}
                )
            )
            if trusts_current_text:
                # DialoguePolicy.validate() separately requires a non-empty
                # query for a search proposal; the model may have left it
                # blank for the same reason its evidence_spans didn't quote
                # verbatim (uncertain about resolving the reference). The
                # raw message is a safe fallback query — SearchService's own
                # boilerplate-stripping already handles a full sentence.
                proposal = proposal.model_copy(
                    update={
                        "evidence_spans": [normalized],
                        "query": proposal.query.strip() or normalized,
                    }
                )
            else:
                return proposal.model_copy(
                    update={
                        "intent": "clarify",
                        "relation": "new_command",
                        "wants_delivery": False,
                        "output_mode": "text_only",
                        "target_reference": "",
                        "evidence_spans": [],
                        "ambiguity_reason": "目前訊息沒有可核對的動作依據。",
                    }
                )


        reminder = parse_reminder_command(normalized)
        # r119: the time as the parser read it (「…」 is 「…」),
        # and a deadline keeps its 「…」 for the reminder made from this.
        fragments = extract_temporal_fragments(colloquial_reminder(normalized))
        time_text = " ".join(
            part
            for part in (
                fragments.date_text,
                fragments.period_text,
                fragments.clock_text,
                fragments.relative_text,
            )
            if part
        )
        if reminder.deadline and time_text:
            time_text = f"{time_text}前"

        if cls._is_schedule_question(normalized):
            target_kind = "unknown"
            if any(term in normalized for term in REMINDER_TARGET_TERMS):
                target_kind = "reminder"
            elif any(term in normalized for term in ("待辦", "事項", "任務")):
                # r133: 安排／行程／預定 are reminders and to-dos both.
                target_kind = "task"
            day = next(
                (word for word in ("大後天", "今天", "明天", "後天") if word in normalized),
                normalized,
            )
            return proposal.model_copy(
                update={
                    "intent": "search",
                    "query": day,
                    "target_kind": target_kind,
                    "relation": "new_command",
                    "output_mode": "text_only",
                    "wants_delivery": False,
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        # A complete command in the current turn always outranks an unfinished
        # task from an older turn.  This prevents a search containing words such
        # as 「…」or a time description from being consumed as a reminder slot.
        if active_task is not None and cls._is_active_task_cancel(normalized):
            slots = dict(active_task.get("slots") or {})
            return proposal.model_copy(
                update={
                    "intent": "cancel_reminder",
                    "content": str(slots.get("content") or ""),
                    "query": str(slots.get("content") or ""),
                    "target_kind": "reminder",
                    "relation": "continuation",
                    "target_reference": "active_task",
                    "evidence_spans": evidence,
                    "confidence": 1.0,
                }
            )

        if (
            active_task is not None
            and (
                cls._is_context_time_reply(normalized)
                or cls._is_bare_hour_reply(normalized, active_task)
            )
            and not has_explicit_reminder_intent(normalized)
        ):
            relation = (
                "correction"
                if any(
                    phrase in normalized
                    for phrase in ("我是說", "不是", "應該是", "改成", "改到", "改為")
                )
                else "slot_answer"
            )
            task_type = str(active_task.get("task_type") or "create_reminder")
            intent = (
                task_type
                if task_type in {"create_reminder", "update_reminder"}
                else "create_reminder"
            )
            return proposal.model_copy(
                update={
                    "intent": intent,
                    "relation": relation,
                    "time_text": time_text or normalized,
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        # r133: Nota asked 「…」 (the time is known) and this is
        # the answer -- taken as it is, not left to the model, which may not
        # place it (「…」).
        if (
            active_task is not None
            and active_task.get("task_type") == "create_reminder"
            and list(active_task.get("missing_slots") or []) == ["content"]
            and cls._is_context_content_reply(normalized)
        ):
            return proposal.model_copy(
                update={
                    "intent": "create_reminder",
                    "relation": "slot_answer",
                    "content": normalized,
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        if (
            reminder_referent is not None
            and cls._is_context_time_reply(normalized)
            and not has_explicit_reminder_intent(normalized)
        ):
            return proposal.model_copy(
                update={
                    "intent": "update_reminder",
                    "relation": "correction",
                    "time_text": time_text or normalized,
                    "target_reference": "last_reminder",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        reminder_intents = {
            "set": "create_reminder",
            "reschedule": "update_reminder",
            "cancel": "cancel_reminder",
            "list": "list_reminders",
        }
        if (
            reminder.action in reminder_intents
            and cls._reminder_parser_is_authoritative(normalized, reminder)
        ):
            parsed_target = reminder.content or reminder.query
            model_target = (proposal.content or proposal.query).strip()
            target = (
                model_target
                if proposal.intent in {
                    "create_reminder",
                    "update_reminder",
                    "cancel_reminder",
                    "list_reminders",
                }
                and model_target
                and DialoguePolicy._value_is_grounded(model_target, normalized)
                else parsed_target
            )
            return proposal.model_copy(
                update={
                    "intent": reminder_intents[reminder.action],
                    "content": target,
                    "query": reminder.query,
                    "time_text": time_text,
                    "date_text": fragments.date_text,
                    "period_text": fragments.period_text,
                    "clock_text": fragments.clock_text,
                    "target_kind": "reminder",
                    "relation": "new_command",
                    "evidence_spans": evidence,
                    "missing_slots": (
                        ["due_at"]
                        if reminder.action == "set" and reminder.due_at is None
                        else []
                    ),
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        cancel_query = cls._local_cancel_query(normalized)
        if cancel_query is not None:
            reminder_payload = dict((reminder_referent or {}).get("payload") or {})
            reminder_content = str(
                reminder_payload.get("content")
                or (reminder_referent or {}).get("content")
                or ""
            ).strip()
            reminder_targeted = bool(
                proposal.intent == "cancel_reminder"
                or proposal.target_kind == "reminder"
                or any(term in normalized for term in REMINDER_TARGET_TERMS)
                or (
                    cancel_query == "剛才的內容"
                    and reminder_referent is not None
                )
                or (
                    reminder_content
                    and (
                        reminder_content in normalized
                        or normalized in reminder_content
                    )
                )
            )
            contextual_reminder = bool(reminder_targeted and reminder_referent)
            return proposal.model_copy(
                update={
                    "intent": (
                        "cancel_reminder" if reminder_targeted else "cancel_item"
                    ),
                    "query": cancel_query,
                    "content": "",
                    "target_kind": (
                        "reminder" if reminder_targeted else proposal.target_kind
                    ),
                    "relation": (
                        "refer_back"
                        if cancel_query == "剛才的內容" or contextual_reminder
                        else "new_command"
                    ),
                    "target_reference": (
                        "last_reminder"
                        if contextual_reminder
                        else proposal.target_reference
                    ),
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        urls = cls._extract_urls(normalized)
        if (
            urls
            and not is_search_request(normalized)
            and proposal.intent not in {"chat", "answer_question"}
            and not DialoguePolicy.is_information_question(normalized)
        ):
            return proposal.model_copy(
                update={
                    "intent": "save",
                    "content": normalized,
                    "query": "",
                    "target_kind": "link",
                    "relation": "new_command",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )

        proximal_reference = any(
            term in normalized
            for term in (
                "剛才",
                "剛剛",
                "前面",
                "那個",
                "這個",
                "這張",
                "這份",
                "它",
                "其中",
            )
        )
        historical_search = any(
            term in normalized for term in ("以前", "之前", "上次", "曾經")
        )
        # A model may call any historical request a reference.  Only explicit
        # proximal words (剛才、這張、它...) may bypass retrieval and point to
        # the typed last-artifact reference.  「…」always means a new
        # historical search across the user's own data.
        refers_back = bool(proximal_reference and not historical_search)

        referent_kind = cls._referent_kind(artifact_referent)
        # A remembered last artifact must not swallow every later delivery
        # request that merely shares the same generic 「…」+ media-noun
        # grammar. 「…」and 「…
        # 」both satisfy that grammar yet each describes its own new
        # subject; without the same proximal/historical gate the later
        # branches already apply, this shortcut kept re-delivering whatever
        # was last sent instead of running a new search. A bare「…」has
        # no subject of its own to search for, so it still needs to fall
        # back to the referent — that case is detected generically (not by
        # naming any content) as "nothing but filler words remains" via the
        # same signal extraction used for conversation-history matching.
        has_own_search_content = bool(cls._conversation_signals(normalized))
        if (
            artifact_referent is not None
            and (refers_back or not has_own_search_content)
            and explicit_delivery_requested(
                normalized,
                referenced_kind=referent_kind,
            )
        ):
            referent_payload = dict(artifact_referent.get("payload") or {})
            return proposal.model_copy(
                update={
                    "intent": "search",
                    "query": (
                        proposal.query
                        or str(referent_payload.get("query") or "")
                        or normalized
                    ),
                    "target_kind": (
                        referent_kind
                        if referent_kind in {"image", "file", "link", "note"}
                        else proposal.target_kind
                    ),
                    "relation": "refer_back",
                    "target_reference": "last_artifact",
                    "output_mode": "send_original",
                    "wants_delivery": True,
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.98),
                }
            )
        if explicit_delivery_requested(normalized):
            requested_kinds = cls._requested_result_kinds(normalized)
            target_kind = (
                next(iter(requested_kinds))
                if len(requested_kinds) == 1
                else proposal.target_kind
            )
            return proposal.model_copy(
                update={
                    "intent": "search",
                    "query": proposal.query or clean_search_query(normalized),
                    "target_kind": target_kind,
                    "relation": "refer_back" if refers_back else "new_command",
                    "target_reference": (
                        "last_artifact" if refers_back else ""
                    ),
                    "output_mode": "send_original",
                    "wants_delivery": True,
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.95),
                }
            )
        if is_search_request(normalized) and proposal.intent not in {
            "chat",
            "answer_question",
        }:
            return proposal.model_copy(
                update={
                    "intent": "search",
                    "query": proposal.query or clean_search_query(normalized),
                    "relation": (
                        "refer_back"
                        if refers_back
                        else "new_command"
                    ),
                    "target_reference": (
                        "last_artifact"
                        if refers_back
                        else proposal.target_reference
                    ),
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.90),
                }
            )

        if proposal.intent == "search" and refers_back:
            return proposal.model_copy(
                update={
                    "relation": "refer_back",
                    "target_reference": "last_artifact",
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.90),
                }
            )

        if proposal.intent == "save" and proposal.target_kind == "unknown":
            if resolve_temporal_item(normalized) is not None:
                return proposal.model_copy(
                    update={
                        "target_kind": "task",
                        "confidence": max(proposal.confidence, 0.90),
                    }
                )

        if (
            active_search is not None
            and proposal.intent in {"save", "search", "clarify"}
            and (
                proposal.relation
                in {"slot_answer", "correction", "continuation", "refer_back"}
                or (proposal.intent == "save" and proposal.relation == "unknown")
            )
            and not DialoguePolicy.has_explicit_save_intent(normalized)
            and not DialoguePolicy.is_information_question(normalized)
            and not DialoguePolicy.is_reaction(normalized)
        ):
            return proposal.model_copy(
                update={
                    "intent": "search",
                    "content": "",
                    "query": normalized,
                    "target_kind": str(active_search.get("target_kind") or "unknown"),
                    "relation": "continuation",
                    "output_mode": (
                        "send_original"
                        if bool(active_search.get("wants_delivery"))
                        else "text_only"
                    ),
                    "wants_delivery": bool(active_search.get("wants_delivery")),
                    "evidence_spans": evidence,
                    "confidence": max(proposal.confidence, 0.85),
                }
            )

        return proposal

    @staticmethod
    def _is_schedule_question(text: str) -> bool:
        # r135: a link's 「…」 is no question mark, and 「…」
        # sets a reminder -- it does not ask about tomorrow (2026-10-06 link).
        text = _LINK_IN_TEXT_RE.sub(" ", text)
        if not any(day in text for day in ("今天", "明天", "後天")):
            return False
        if re.search(r"(?:提醒|通知|叫)我", text) and not re.search(r"[?？嗎]|什麼|哪些", text):
            command = parse_reminder_command(text)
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
            return Processor._has_destructive_intent(compact)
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
        await self._respond(
            user_id, prompt, intent="create_reminder", action_status="collecting"
        )
        return True

    async def _handle_non_tool_dialogue(
        self,
        user_id: str,
        text: str,
        prior_context: str,
        action: str,
        reason: str,
        proposal: AssistantCommand,
    ) -> None:
        if action in {"abstain", "clarify"} and await self._reminder_safety_net(user_id, text):
            return
        if action in {"abstain", "clarify"} and await self._ask_active_reminder_again(user_id):
            return
        if DialoguePolicy.is_reaction(text):
            reply = "怎麼了？你可以直接告訴我要記下、查找、刪除或提醒什麼。"
        elif action == "unsupported":
            reply = "這個要求目前無法直接完成；你可以告訴我要保存、查找或提醒的內容。"
        elif action == "abstain" and proposal.intent in {"cancel_item", "cancel_reminder"}:
            # r135: said as people say it, with how to name one.
            reply = "要取消哪一個？可以說「取消提醒 #編號」或它的內容，例如「取消吃藥提醒」。"
        elif (
            action == "clarify"
            and proposal.ambiguity_reason
            and self._looks_like_chinese_explanation(proposal.ambiguity_reason)
            # r134: an internal check, not something to tell the user.
            and "動作依據" not in proposal.ambiguity_reason
        ):
            reply = f"我還不確定你的意思：{proposal.ambiguity_reason.rstrip('。.')}。"
        else:
            reply = UNSURE_REPLY
        capability_answer = self._capability_question_answer(text)  # r133: any action
        public_system_answer = self._public_system_answer(text)
        if capability_answer is not None:
            reply = capability_answer
        elif public_system_answer is not None:
            reply = public_system_answer
        elif hasattr(self.gemini, "answer_conversation") and action == "chat":
            answer_context = prior_context
            if proposal.intent == "answer_question":
                answer_context = f"{PUBLIC_CAPABILITY_FACTS}\n\n{prior_context}".strip()
            try:
                answer = await self.gemini.answer_conversation(text, answer_context)
            except Exception:
                LOGGER.exception("Conversation answer failed")
                if proposal.intent == "answer_question":
                    reply = "目前無法回答，因為 AI 回答服務暫時不可用。"
            else:
                candidate = self._sanitize_internal_response(
                    validate_user_response(answer.answer)
                )
                if candidate and self._looks_like_chinese_explanation(candidate):
                    reply = candidate
                allowed_note_ids: set[int] = set()
                current = self._current_referent(user_id) or {}
                if current.get("note_id") is not None:
                    allowed_note_ids.add(int(current["note_id"]))
                allowed_note_ids.update(
                    int(note_id) for note_id in list(current.get("note_ids") or [])
                )
                if hasattr(self.database, "get_conversation_context"):
                    last_search = (
                        self.database.get_conversation_context(
                            user_id, self._sender_scoped_key("last_search")
                        )
                        or {}
                    )
                    allowed_note_ids.update(
                        int(note_id)
                        for note_id in list(last_search.get("note_ids") or [])
                    )
                grounded_ids = {
                    int(note_id)
                    for note_id in answer.matching_note_ids
                    if int(note_id) in allowed_note_ids
                }
                if len(grounded_ids) == 1:
                    note_id = next(iter(grounded_ids))
                    note = self.database.get_note_for_user(note_id, user_id)
                    if note is not None:
                        self._remember_artifact(
                            user_id,
                            note_id,
                            self._result_kind(note) or "note",
                            query=text,
                        )
        if reply == UNSURE_REPLY and await self._ask_active_reminder_again(user_id):
            return  # r134: nothing better to say -- the open question again
        if reply == UNSURE_REPLY and ACKNOWLEDGEMENT_RE.fullmatch(text.strip()):
            reply = "好的！"  # r135: 「…」「…」「…」 need no explaining
        await self._respond(
            user_id,
            reply,
            intent=str(proposal.intent),
            action_status=action,
        )

    def _sender_scoped_key(self, base_key: str) -> str:
        """Scope a per-turn dialogue key to the current message's sender.

        See ``scoped_dialogue_key`` for why: within one group, "last artifact
        I showed you" and "search you were just refining" must not pool
        across members the way the group's own tenant scope otherwise would.
        """

        event = self._current_event or {}
        source = event.get("source") or {}
        return scoped_dialogue_key(
            base_key,
            source_type=str(source.get("type") or ""),
            sender_user_id=str(source.get("userId") or ""),
        )

    def _current_referent(self, user_id: str) -> dict[str, Any] | None:
        artifact_key = self._sender_scoped_key("last_artifact")
        search_key = self._sender_scoped_key("last_search")
        if hasattr(self.database, "get_dialogue_reference"):
            referent = self.database.get_dialogue_reference(user_id, artifact_key)
            if referent:
                return self._enrich_artifact_referent(user_id, referent)
        if hasattr(self.database, "get_conversation_context"):
            referent = (
                self.database.get_conversation_context(user_id, artifact_key)
                or self.database.get_conversation_context(user_id, search_key)
            )
            if referent:
                return self._enrich_artifact_referent(user_id, referent)
        return None

    def _enrich_artifact_referent(
        self,
        user_id: str,
        referent: dict[str, Any],
    ) -> dict[str, Any]:
        """Recover the artifact kind before routing a terse delivery follow-up.

        Older dialogue references can contain only a note id (or only a list of
        note ids).  Delivery phrases such as ``對，傳給我`` are intentionally
        accepted only when the referenced artifact is known, so infer the kind
        from the user-scoped note instead of relying on a phrase-specific list.
        """

        payload = dict(referent.get("payload") or {})
        kind = str(payload.get("kind") or referent.get("kind") or "").strip()
        note_id = referent.get("note_id")
        if note_id is None:
            note_ids = list(referent.get("note_ids") or [])
            if len(note_ids) == 1:
                note_id = note_ids[0]
        if not kind and note_id is not None and hasattr(self.database, "get_note_for_user"):
            note = self.database.get_note_for_user(int(note_id), user_id)
            if note is not None:
                kind = self._result_kind(note) or "note"
                payload["kind"] = kind
        if kind and payload.get("kind") != kind:
            payload["kind"] = kind
        if payload != (referent.get("payload") or {}):
            enriched = dict(referent)
            enriched["payload"] = payload
            return enriched
        return referent

    @staticmethod
    def _referent_kind(referent: dict[str, Any] | None) -> str:
        if not referent:
            return ""
        payload = dict(referent.get("payload") or {})
        return str(payload.get("kind") or referent.get("kind") or "")

    def _apply_learning_candidates(
        self,
        user_id: str,
        text: str,
        proposal: AssistantCommand,
        referent: dict[str, Any] | None,
    ) -> None:
        if not hasattr(self.database, "upsert_learned_memory"):
            return
        current_text = text.strip()
        if not current_text:
            return
        referent_payload = dict((referent or {}).get("payload") or {})
        referent_note_id = (referent or {}).get("note_id")
        if referent_note_id is None:
            note_ids = list((referent or {}).get("note_ids") or [])
            if len(note_ids) == 1:
                referent_note_id = note_ids[0]
        last_search = (
            self.database.get_conversation_context(
                user_id, self._sender_scoped_key("last_search")
            )
            if hasattr(self.database, "get_conversation_context")
            else None
        ) or {}

        for candidate in proposal.learning_candidates:
            evidence = candidate.evidence_span.strip()
            if not evidence or evidence not in current_text:
                continue
            # LearningCandidate.confidence has no prompt-visible description=
            # (like AssistantCommand.confidence before r24), so the model
            # routinely leaves it near its 0.0 default regardless of how
            # genuine the candidate is. Unlike AssistantCommand.confidence,
            # this field had no compensating floor anywhere, so a real
            # remember/forget/reinforce/reject candidate — one whose
            # evidence_span is a non-empty, verbatim quote from the current
            # message, the actual trust signal here — was silently dropped
            # by a confidence check the model was never told how to satisfy
            # (r29). Floor it the same way every AssistantCommand.confidence
            # override already does once a trusted structural signal exists,
            # and use that floored value everywhere confidence is stored so
            # it doesn't misrepresent this candidate as low-confidence later.
            confidence = max(candidate.confidence, 0.90)
            if confidence < 0.78:
                continue
            target_note_id: int | None = None
            if candidate.target_reference == "last_artifact":
                if referent_note_id is None:
                    continue
                target_note_id = int(referent_note_id)
            key = candidate.key.strip()
            value = candidate.value.strip()
            if candidate.kind == "alias":
                if target_note_id is None or not DialoguePolicy._value_is_grounded(
                    key,
                    current_text,
                ):
                    continue
                value = value if value and DialoguePolicy._value_is_grounded(
                    value,
                    current_text,
                ) else evidence
            elif candidate.kind in {"preference", "fact"}:
                value = value if value and DialoguePolicy._value_is_grounded(
                    value,
                    current_text,
                ) else evidence
                key = key or evidence
            elif candidate.kind == "artifact_feedback":
                if target_note_id is None:
                    continue
                key = str(
                    last_search.get("query")
                    or referent_payload.get("query")
                    or key
                    or evidence
                )
                value = "rejected" if candidate.operation == "reject" else "confirmed"

            try:
                if candidate.operation == "forget":
                    if hasattr(self.database, "retract_learned_memories"):
                        self.database.retract_learned_memories(
                            user_id,
                            key or value or evidence,
                            target_note_id=target_note_id,
                        )
                    continue
                if candidate.operation in {"reinforce", "reject"}:
                    if target_note_id is None:
                        continue
                    self.database.upsert_learned_memory(
                        user_id,
                        kind="artifact_feedback",
                        key=key,
                        value=value,
                        evidence_text=evidence,
                        target_note_id=target_note_id,
                        confidence=confidence,
                        source_message_id=self._source_message_id,
                        rejected=candidate.operation == "reject",
                    )
                    if candidate.operation == "reject" and hasattr(
                        self.database,
                        "clear_dialogue_reference",
                    ):
                        self.database.clear_dialogue_reference(
                            user_id,
                            self._sender_scoped_key("last_artifact"),
                        )
                    continue
                self.database.upsert_learned_memory(
                    user_id,
                    kind=candidate.kind,
                    key=key or evidence,
                    value=value,
                    evidence_text=evidence,
                    target_note_id=target_note_id,
                    confidence=confidence,
                    source_message_id=self._source_message_id,
                )
            except (ValueError, TypeError):
                LOGGER.warning("Rejected invalid learning candidate", exc_info=True)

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

    def _record_tool_proposal(
        self,
        user_id: str,
        source_message_id: str | None,
        proposal: AssistantCommand,
        validation_status: str,
        validation_reason: str,
    ) -> int | None:
        if not hasattr(self.database, "record_tool_proposal"):
            return None
        try:
            record = self.database.record_tool_proposal(
                user_id=user_id,
                intent=str(proposal.intent),
                source_message_id=source_message_id,
                proposal=proposal.model_dump(mode="json"),
                evidence=[{"text": span} for span in proposal.evidence_spans],
                confidence=float(proposal.confidence),
                prompt_version=PROMPT_VERSION,
                status=validation_status,
                rejection_reason=(
                    None if validation_status == "execute" else validation_reason
                ),
            )
        except Exception:
            LOGGER.exception("Could not record dialogue proposal")
            return None
        return int(record["id"])

    def _record_tool_execution(
        self,
        user_id: str,
        proposal_id: int | None,
        action: str,
        status: str,
        result: str,
    ) -> None:
        if proposal_id is None or not hasattr(self.database, "record_tool_execution"):
            return
        try:
            self.database.record_tool_execution(
                user_id=user_id,
                action=action,
                idempotency_key=f"dialogue:{proposal_id}",
                proposal_id=proposal_id,
                status=status,
                result={"reason": result},
            )
        except Exception:
            LOGGER.exception("Could not record dialogue execution")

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
                    await self._respond(
                        user_id,
                        self._missing_reminder_time_prompt(
                            content,
                            # r134: the day and part of day already said.
                            period_text=self._day_and_period(
                                fragments.date_text, fragments.period_text
                            ),
                        ),
                        intent="create_reminder",
                        action_status="collecting",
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
            await self._respond(
                user_id,
                reminder_confirmation(
                    format_due_at(reminder["due_at"]),
                    reminder["content"],
                    self._reminder_row_target_label(reminder),
                ),
                intent="create_reminder",
                action_status="completed",
                reminder_id=int(reminder["id"]),
                card=self._reminder_card(reminder),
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
        command = parse_reminder_command(text)
        due_error = ""
        if command.action == "set":
            if command.content:
                slots["content"] = normalize_reminder_content(
                    remove_person_from_text(command.content, task_person_name)
                )
                missing.discard("content")
        if "due_at" in missing:
            due_at, due_error, hour, minute, ambiguous = merge_temporal_slots(
                slots,
                text,
            )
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
            await self._respond(
                user_id,
                prompt,
                intent="create_reminder",
                action_status="collecting",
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
    ) -> None:
        call_timing.set_outcome(intent, action_status)
        response = validate_user_response(text)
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

    def _record_assistant_response(
        self,
        user_id: str,
        response: str,
        *,
        intent: str | None = None,
        action_status: str | None = None,
    ) -> None:
        if not str(response or "").strip():
            return
        if hasattr(self.database, "add_conversation_turn"):
            self.database.add_conversation_turn(user_id, "assistant", response)
        if hasattr(self.database, "add_conversation_event"):
            self.database.add_conversation_event(
                user_id,
                "assistant",
                response,
                intent=intent,
                action_status=action_status,
            )
        if intent and hasattr(self.database, "set_conversation_context"):
            self.database.set_conversation_context(
                user_id,
                self._sender_scoped_key("dialogue_state"),
                {
                    "last_intent": intent,
                    "last_action_status": action_status or "",
                    "last_response": response[:500],
                },
            )
        event = self._current_event or {}
        source = event.get("source") or {}
        source_type = str(source.get("type") or "")
        sender_user_id = str(source.get("userId") or "").strip()
        if (
            source_type in {"group", "room"}
            and sender_user_id
            and hasattr(self.database, "set_conversation_context")
        ):
            continuation_key = group_continuation_key(sender_user_id)
            try:
                if action_status in {"completed", "clarifying"}:
                    self.database.set_conversation_context(
                        user_id,
                        continuation_key,
                        {
                            "sender_user_id": sender_user_id,
                            "last_response": response[:1000],
                            "last_intent": intent or "",
                            "last_action_status": action_status or "",
                            "source_message_id": self._source_message_id or "",
                        },
                    )
                elif action_status in {"failed", "unavailable"} and hasattr(
                    self.database, "clear_conversation_context"
                ):
                    self.database.clear_conversation_context(user_id, continuation_key)
            except Exception:
                LOGGER.warning(
                    "Could not persist group continuation state for %s",
                    user_id,
                    exc_info=True,
                )

    async def _understand_text(self, user_id: str, text: str):
        return await self.gemini.understand_text(
            text,
            self._conversation_context_text(user_id),
        )

    def _retrieval_conversation_context(self, user_id: str) -> str:
        """Keep only recent dialogue for a retrieval answer, not all state."""

        if not hasattr(self.database, "recent_conversation"):
            return ""
        lines: list[str] = []
        for turn in self.database.recent_conversation(
            user_id, limit=6, max_age_seconds=self.settings.conversation_context_ttl_seconds
        ):
            role = str(turn.get("role") or "conversation")
            content = str(turn.get("content") or "").strip()
            if role == "assistant":
                content = self._sanitize_internal_response(content)
            if content:
                lines.append(f"{role}: {content[:1_000]}")
        return "\n".join(lines)

    def _retrieval_memory_context(self, user_id: str, query: str) -> list[str]:
        if not hasattr(self.database, "find_learned_memories"):
            return []
        lines: list[str] = []
        for memory in self.database.find_learned_memories(user_id, query, limit=5):
            if str(memory.get("status") or "active") != "active":
                continue
            key = str(memory.get("memory_key") or "").strip()
            value = str(memory.get("memory_value") or "").strip()
            evidence = str(memory.get("evidence_text") or "").strip()
            rendered = value or evidence
            if rendered:
                lines.append(f"{key}: {rendered}" if key and key != rendered else rendered)
        return lines

    def _retrieval_reminder_context(self, user_id: str, query: str) -> list[str]:
        if not hasattr(self.database, "list_pending_reminders"):
            return []
        return [
            f"{format_due_at(str(reminder['due_at']))}: {reminder['content']}"
            for reminder in self.database.list_pending_reminders(user_id, limit=20)
            if self._reminder_matches_query(reminder, query)
        ]

    def _assemble_retrieval_context(
        self,
        user_id: str,
        hits: list[SearchHit],
        plan: RetrievalPlan,
        query: str,
    ) -> str:
        """Build the final answer context only from pre-approved sources."""

        note_hits = [
            hit
            for hit in hits
            if self._result_kind(hit.note) not in {"file", "link", "image"}
        ][:RETRIEVAL_CONTEXT_HIT_BUDGET]
        document_hits = [
            hit
            for hit in hits
            if self._result_kind(hit.note) in {"file", "link", "image"}
        ][:RETRIEVAL_CONTEXT_HIT_BUDGET]
        # Media is stored as a note but has OCR/vision/file evidence, so it
        # uses the document budget. A query that only found a different allowed
        # kind may still receive up to the global final candidate cap.
        if not note_hits and not document_hits:
            note_hits = hits[:RETRIEVAL_CONTEXT_HIT_BUDGET]
        return self._context_assembler.assemble(
            sources=plan.sources,
            conversation=self._retrieval_conversation_context(user_id),
            notes_context=(
                self.search.build_context(note_hits)
                if RetrievalSource.NOTES in plan.sources
                else ""
            ),
            documents_context=(
                self.search.build_context(document_hits)
                if RetrievalSource.DOCUMENTS in plan.sources
                else ""
            ),
            memories=(
                self._retrieval_memory_context(user_id, query)
                if RetrievalSource.LONG_TERM_MEMORY in plan.sources
                else ()
            ),
            reminders=(
                self._retrieval_reminder_context(user_id, query)
                if RetrievalSource.REMINDERS in plan.sources
                else ()
            ),
        )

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

    def _conversation_context_text(self, user_id: str) -> str:
        if not hasattr(self.database, "recent_conversation"):
            return ""
        turns = self.database.recent_conversation(
            user_id, 12, max_age_seconds=self.settings.conversation_context_ttl_seconds
        )
        labels = {"user": "使用者", "assistant": "助理", "memory": "已保存內容"}
        context_lines: list[str] = []
        for turn in turns:
            role = str(turn["role"])
            content = str(turn["content"])
            if role == "assistant":
                content = self._sanitize_internal_response(content)
            context_lines.append(f"{labels.get(role, role)}：{content}")
        context = "\n".join(context_lines)
        if hasattr(self.database, "get_active_assistant_task"):
            task = self.database.get_active_assistant_task(user_id)
            if task is not None:
                context += (
                    "\n目前進行中的工具："
                    f"{task['task_type']}；已收集欄位："
                    f"{json.dumps(task['slots'], ensure_ascii=False)}；"
                    f"尚缺欄位：{json.dumps(task['missing_slots'], ensure_ascii=False)}"
                )
        active_search = self._active_search(user_id)
        if active_search is not None:
            context += (
                "\n目前進行中的搜尋："
                f"目標={active_search.get('query') or active_search.get('request') or ''}；"
                f"類型={active_search.get('target_kind') or 'unknown'}；"
                f"需要傳回原始內容={bool(active_search.get('wants_delivery'))}；"
                f"狀態={active_search.get('status') or 'awaiting_refinement'}。"
                "目前訊息若是在補充這個目標的內容、名稱、人物、時間或外觀，"
                "relation 應為 continuation 或 correction。"
            )
        pending_clarification = self._pending_clarification(user_id)
        if pending_clarification is not None:
            # Wrapped in <pending_question> so ROUTING_EVIDENCE_RULES can
            # reference this exact tag by name as an explicit exception to
            # its own "treat every message as a new command" default --
            # a real 2026-09-02 production case showed a plain, untagged
            # paragraph here was not enough to reliably override that
            # default even though this block was confirmed to be correctly
            # injected (see app/prompts.py's ROUTING_EVIDENCE_RULES comment).
            context += (
                "\n<pending_question>\n"
                "你剛才問了這個問題，還在等待對方回答："
                f"「{pending_clarification.get('last_response', '')}」\n"
                "如果目前訊息是在回答這個問題（例如是/不是/對/不對/好/不要，"
                "或直接補充你問的資訊），不要再次判斷為 clarify 或 unknown，"
                "視為延續剛才的話題；intent 依實際內容判斷，relation 為 continuation。"
                "\n</pending_question>"
            )
        if hasattr(self.database, "list_learned_memories"):
            memories = self.database.list_learned_memories(user_id, limit=12)
            durable = [
                memory
                for memory in memories
                if str(memory.get("kind") or "")
                in {"preference", "alias", "fact"}
            ]
            if durable:
                memory_lines = []
                for memory in durable:
                    key = str(memory.get("memory_key") or "").strip()
                    value = str(memory.get("memory_value") or "").strip()
                    evidence = str(memory.get("evidence_text") or "").strip()
                    description = value or evidence
                    if key and description and key != description:
                        memory_lines.append(f"- {key}：{description}")
                    elif description:
                        memory_lines.append(f"- {description}")
                if memory_lines:
                    context += "\n已確認的長期記憶：\n" + "\n".join(memory_lines)
        return context

    def _active_search(self, user_id: str) -> dict[str, Any] | None:
        if not hasattr(self.database, "get_conversation_context"):
            return None
        context = self.database.get_conversation_context(
            user_id,
            self._sender_scoped_key("active_search"),
            max_age_minutes=30,
        )
        if not context or context.get("status") not in {
            "awaiting_refinement",
            "ambiguous",
            "temporarily_unavailable",
        }:
            return None
        return context

    _TERMINAL_ACTION_STATUSES = frozenset(
        {"completed", "scheduled", "cancelled", "duplicate", "failed"}
    )

    def _pending_clarification(self, user_id: str) -> dict[str, Any] | None:
        """A clarifying question this assistant asked and has not yet resolved.

        Real 2026-09-01 production case: a direct-chat user answered the
        assistant's own open-ended clarifying question with a bare "…"
        (yes) and got the same generic clarify reply back again -- nothing
        told the model it had just asked this. active_task/active_search
        already get this treatment for their own structured follow-ups
        (see the blocks above); free-form "chat" clarifications never did.

        Originally gated on ``last_action_status == "clarifying"`` -- but a
        real 2026-09-02 reproduction (quote-reply to a note confirmation,
        followed by a bare "…" to the assistant's own follow-up question)
        showed that gate is too narrow in two ways: _handle_non_tool_dialogue
        passes the raw DialoguePolicy action string straight through as
        action_status (PolicyAction's literal is "clarify", not
        "clarifying" -- an exact-match check that only one of the two
        spellings could ever satisfy), and a "chat"-routed answer_question
        reply that can't ground a real answer and asks a follow-up question
        instead (e.g. "…")
        never gets any status resembling "clarify" at all. Enumerating every
        action_status that can produce a genuine follow-up question is the
        same whack-a-mole this project has repeatedly rejected elsewhere
        (e.g. r25); the actual general signal is simpler and matches what a
        human reader would use -- the assistant's last reply reads as an
        open question. So the gate is inverted: exclude only the labels that
        mean the action fully finished (nothing left to answer), and require
        the reply text itself to end in a question mark. This also means a
        currently-unknown future action_status that happens to end a reply
        in "？"/"?" is covered automatically, without touching this check.

        Reads dialogue_state, which _record_assistant_response() already
        writes unconditionally on every reply (r56) -- this is the first
        caller to use it for anything beyond the narrower reminder-referent
        gate in _last_reminder_referent(). A short TTL on purpose: this is
        meant to catch the very next reply, not license an unrelated later
        message to be read as still answering an old, abandoned question.
        """

        if not hasattr(self.database, "get_conversation_context"):
            return None
        state = self.database.get_conversation_context(
            user_id,
            self._sender_scoped_key("dialogue_state"),
            max_age_minutes=10,
        )
        if not state:
            return None
        if str(state.get("last_action_status") or "") in self._TERMINAL_ACTION_STATUSES:
            return None
        if not str(state.get("last_response") or "").rstrip().endswith(("？", "?")):
            return None
        return state

    def _set_active_search(
        self,
        user_id: str,
        *,
        request: str,
        query: str,
        target_kind: str,
        wants_delivery: bool,
        status: str,
        candidate_note_ids: list[int] | None = None,
        reason: str = "",
    ) -> None:
        if not hasattr(self.database, "set_conversation_context"):
            return
        self.database.set_conversation_context(
            user_id,
            self._sender_scoped_key("active_search"),
            {
                "request": request.strip()[:2000],
                "query": query.strip()[:1000],
                "target_kind": target_kind,
                "wants_delivery": bool(wants_delivery),
                "status": status,
                "candidate_note_ids": list(dict.fromkeys(candidate_note_ids or []))[:12],
                "reason": reason.strip()[:500],
            },
        )

    def _clear_active_search(self, user_id: str) -> None:
        if hasattr(self.database, "clear_conversation_context"):
            self.database.clear_conversation_context(
                user_id, self._sender_scoped_key("active_search")
            )

    @staticmethod
    def _merge_active_search_proposal(
        text: str,
        proposal: AssistantCommand,
        active_search: dict[str, Any],
    ) -> AssistantCommand:
        if proposal.intent != "search":
            return proposal
        if proposal.relation == "new_command":
            # A self-contained new command needs nothing merged in from the
            # stale active_search context (that is the whole point of
            # new_command), but its confidence still needs the same
            # structural-evidence floor _normalize_dialogue_proposal applies
            # for the exact same has_transfer_phrasing signal — that floor
            # is deliberately skipped there whenever active_search is not
            # None, on the assumption this merge function floors confidence
            # on its own for every case it touches. That assumption held for
            # the four relations below but never covered "new_command" at
            # all, so a real 2026-08-17 case (relation="new_command",
            # confidence=0.0, an active_search left over from an earlier,
            # unrelated failed query on the same topic) sailed through both
            # functions untouched and still hit DialoguePolicy.validate()'s
            # confidence gate.
            if has_transfer_phrasing(text.strip()):
                return proposal.model_copy(
                    update={"confidence": max(proposal.confidence, 0.95)}
                )
            return proposal
        if proposal.relation not in {
            "slot_answer",
            "correction",
            "continuation",
            "refer_back",
        }:
            return proposal
        previous = str(
            active_search.get("query") or active_search.get("request") or ""
        ).strip()
        addition = (proposal.query or text).strip()
        merged = " ".join(part for part in (previous, addition) if part)
        target_kind = str(active_search.get("target_kind") or proposal.target_kind)
        wants_delivery = bool(
            active_search.get("wants_delivery") or proposal.wants_delivery
        )
        return proposal.model_copy(
            update={
                "query": merged[:2000],
                "target_kind": target_kind,
                "wants_delivery": wants_delivery,
                "output_mode": "send_original" if wants_delivery else "text_only",
                "relation": "continuation",
                # Every other override in this file that rewrites relation
                # to a continuation-like value also floors confidence, so the
                # rewrite itself doesn't get silently rejected by the
                # downstream confidence gate — this merge (which runs after
                # _normalize_dialogue_proposal, right before
                # DialoguePolicy.validate()) had been missing that floor (r29).
                "confidence": max(proposal.confidence, 0.85),
            }
        )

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

    @staticmethod
    async def _store_telegram_with_ambiguity_logging(
        note_id: int, upload: Coroutine[Any, Any, Any]
    ) -> Any:
        """Telegram's Bot API gives callers no client-side idempotency key
        (unlike LINE's X-Line-Retry-Key), so this upload cannot be made safe
        to blindly retry. A read timeout waiting for Telegram's JSON reply
        after a large multipart upload finishes transferring is genuinely
        ambiguous: the file may already be stored server-side even though
        this call raised. Because create_note() is idempotent, a retried job
        still sees telegram_message_id unset and uploads again — silently
        duplicating the file if the first attempt actually succeeded.
        Preventing that outright would need a real idempotency mechanism
        against Telegram, which is out of scope here; at minimum, this
        ambiguous outcome must be distinguishable in logs from a definite
        failure, instead of looking identical to one (r29).
        """

        try:
            async with call_timing.timed("telegram_store", "telegram"):
                return await upload
        except httpx.TimeoutException:
            LOGGER.warning(
                "telegram_upload_outcome_ambiguous note_id=%s: timed out waiting "
                "for Telegram's response after the upload itself may have "
                "already completed server-side; a retry may create a "
                "duplicate file since Telegram gives no idempotency key",
                note_id,
            )
            raise

    async def _save_text(
        self,
        event: dict[str, Any],
        user_id: str,
        message: dict[str, Any],
        text: str,
        analysis: NoteAnalysis | None = None,
        command: AssistantCommand | None = None,
    ) -> None:
        urls = self._extract_urls(text)
        note = self.database.create_note(
            user_id=user_id,
            kind="link" if urls else "text",
            webhook_event_id=event.get("webhookEventId"),
            line_message_id=message.get("id"),
            original_text=text,
        )
        if note["status"] == "ready":
            self._remember_artifact(
                user_id,
                int(note["id"]),
                "link" if urls else "note",
            )
            if command is not None and command.target_kind == "task":
                self._store_temporal_note(user_id, int(note["id"]), text)
            # r100: the same words as the first confirmation, which was
            # built from the message itself.
            await self._respond(
                user_id,
                self._save_first_reply(text, urls),
                intent="save",
                action_status="completed",
                note_id=int(note["id"]),
                card=self._save_card(note, text, urls, self._stored_link_subjects(note, urls)),
            )
            return
        # r100: answer first. The note is made complete and searchable in the
        # user's own words and the reply goes out; only then do the page fetch,
        # the AI summary and the Telegram copy run. The old order kept the user
        # waiting on all three (live: links 8.5-39.9s, a line of text 13.3s,
        # where the intent step was only part of it). If anything after the
        # reply fails, the note keeps its own words -- still saved, still
        # searchable -- and index maintenance backfills a missing embedding
        # (r30). Nothing after the reply may raise: a failed job would tell
        # the user the save failed after it was confirmed.
        # r110: the page is fetched alongside the steps below, and the reply
        # waits up to LINK_SUBJECT_WAIT_SECONDS for it so the card can name
        # the link by its subject. A slower page is answered on time with its
        # address; the same fetch carries on and feeds the summary.
        pages_task = (
            asyncio.create_task(self._fetch_pages(urls))
            if urls and self.web is not None
            else None
        )
        provisional = self._provisional_analysis(text, urls)
        searchable = self._searchable_content(text, provisional.summary)
        summary = provisional.summary
        self.database.update_note(
            note["id"],
            user_id,
            summary=provisional.summary,
            tags_json="[]",
            extracted_text="",
            embedding_json=None,
            status="ready",
            error_message=None,
        )
        await self._index_content_chunks(
            int(note["id"]), user_id, searchable, provisional.summary, None
        )
        if command is not None and command.target_kind == "task":
            self._store_temporal_note(user_id, int(note["id"]), text)
        self._remember_artifact(user_id, int(note["id"]), "link" if urls else "note")
        await self._respond(
            user_id,
            self._save_first_reply(text, urls),
            intent="save",
            action_status="completed",
            note_id=int(note["id"]),
            card=self._save_card(
                note, text, urls, await self._early_link_subjects(urls, pages_task)
            ),
        )
        try:
            web_content = ""
            if urls:
                if pages_task is None:
                    raise RuntimeError("網址內容擷取服務尚未設定")
                pages = await pages_task
                web_content = self._format_web_pages(pages)
                title = "、".join(page.title for page in pages if page.title)
                analysis = await self.gemini.analyze_text(
                    self._searchable_content(text, web_content),
                    title or "連結內容",
                )
            elif analysis is None:
                analysis = await self.gemini.analyze_text(text)
            enriched = self._searchable_content(
                text,
                web_content,
                analysis.summary,
                analysis.searchable_text,
            )
            stored = None
            if not note.get("telegram_message_id"):
                stored = await self._store_telegram_with_ambiguity_logging(
                    note["id"],
                    self.telegram.store_text(note["id"], text, analysis.summary),
                )
            self.database.update_note(
                note["id"],
                user_id,
                summary=analysis.summary,
                tags_json=json.dumps(analysis.tags, ensure_ascii=False),
                extracted_text=self._searchable_content(
                    web_content,
                    analysis.searchable_text,
                ),
                telegram_chat_id=self.settings.telegram_storage_chat_id,
                telegram_message_id=(
                    stored.message_id if stored else note.get("telegram_message_id")
                ),
            )
            await self._index_content_chunks(
                int(note["id"]), user_id, enriched, analysis.summary, None
            )
            searchable, summary = enriched, analysis.summary
        except Exception:
            LOGGER.warning(
                "Saved note %s keeps its own words; its summary or Telegram copy failed",
                note["id"],
                exc_info=True,
            )
        self.database.add_conversation_turn(
            user_id,
            "memory",
            f"已保存{'連結' if urls else '文字'}：{summary}",
        )
        try:
            embedding = await self.gemini.embed_document(searchable, summary)
        except Exception as error:
            LOGGER.warning(
                "Text embedding failed for note %s; keeping lexical index: %s",
                note["id"],
                error,
            )
            embedding = None
        if embedding:
            self.database.update_note(
                note["id"], user_id, embedding_json=json.dumps(embedding)
            )
            await self._index_content_chunks(
                int(note["id"]),
                user_id,
                searchable,
                summary,
                embedding,
            )

    @staticmethod
    def _provisional_analysis(text: str, urls: list[str]) -> NoteAnalysis:
        """r100: the note's own words, standing in until the AI summary is in."""

        words = text
        for url in urls:
            words = words.replace(url, " ")
        words = re.sub(r"\s+", " ", words).strip()
        summary = (words or (urls[0] if urls else text.strip()) or "文字記事")[:240]
        return NoteAnalysis(summary=summary, tags=[], searchable_text=text.strip()[:60_000])

    @classmethod
    def _save_first_reply(cls, text: str, urls: list[str]) -> str:
        """r100: the save confirmation, from what the user sent -- the AI
        summary is not in yet when it goes out."""

        if urls:
            rest = text
            for url in urls:
                rest = rest.replace(url, " ")
            rest = re.sub(r"\s+", " ", rest).strip(" ，,。")
            lines = ["連結已保存", *(f"・連結：{url}" for url in urls[:3])]
            if rest:
                label = cls._short_user_summary(rest, 90).rstrip("。") or rest[:90]
                lines.append(f"・內容：{label}")
            return "\n".join(lines)
        label = cls._short_user_summary(text, 90).rstrip("。")
        return f"已記下\n・內容：{label}" if label else "已記下。"

    async def _append_to_referenced_note(
        self,
        user_id: str,
        note_id: int,
        addition_text: str,
    ) -> bool:
        """Merge new plain text into the note the sender is continuing,
        instead of creating a second, disconnected note.

        Real 2026-09-02 production case: quote-replying to a save
        confirmation and adding a short label (e.g. "…") correctly
        resolved the quote (r62) and correctly classified relation as
        "continuation" (r64), but _save_text() always calls create_note() --
        there was no existing mechanism to fold that addition into the note
        being referenced, so it became its own unrelated note and a later
        "…" style lookup found nothing, since the two
        pieces of information had never lived in the same note. Reuses
        _save_text()'s own full-processing steps (analyze, index, reply,
        defer embedding) against the existing note's combined text rather
        than reimplementing them.

        Does not update the note's Telegram backup copy (the DB's
        original_text/search index is the primary user-facing and
        searchable content; Telegram storage here is a private backup
        blob) -- a known, documented simplification, not an oversight.

        Returns False (caller falls back to a normal new save) only when
        note_id does not resolve to a real note owned by this sender.
        """

        note = self.database.get_note_for_user(note_id, user_id)
        if note is None:
            return False
        combined_text = "\n".join(
            part.strip()
            for part in (str(note.get("original_text") or ""), addition_text)
            if part.strip()
        )
        analysis = await self.gemini.analyze_text(combined_text)
        searchable = self._searchable_content(
            combined_text, analysis.summary, analysis.searchable_text
        )
        self.database.update_note(
            note_id,
            user_id,
            original_text=combined_text,
            summary=analysis.summary,
            tags_json=json.dumps(analysis.tags, ensure_ascii=False),
            extracted_text=searchable,
            embedding_json=None,
            status="ready",
            error_message=None,
        )
        await self._index_content_chunks(note_id, user_id, searchable, analysis.summary, None)
        self._remember_artifact(user_id, note_id, self._result_kind(note) or "note")
        self.database.add_conversation_turn(user_id, "memory", f"已更新內容：{analysis.summary}")
        short_summary = self._short_user_summary(analysis.summary, 90)
        reply = "已更新內容。" if not short_summary else f"已更新：{short_summary}"
        card = None
        try:
            card = cards.note_saved(
                text=combined_text, note_id=note_id, saved_at=self._saved_at(note),
                icon_base=self.settings.public_base_url, title="已更新記事",
            )
        except Exception:
            LOGGER.warning("Could not build the updated-note card; sending the text",
                           exc_info=True)
        await self._respond(
            user_id, reply, intent="save", action_status="completed", note_id=note_id,
            card=card,
        )
        try:
            embedding = await self.gemini.embed_document(searchable, analysis.summary)
        except Exception as error:
            LOGGER.warning(
                "Text embedding failed for note %s; keeping lexical index: %s",
                note_id,
                error,
            )
            embedding = None
        if embedding:
            self.database.update_note(note_id, user_id, embedding_json=json.dumps(embedding))
            await self._index_content_chunks(
                note_id, user_id, searchable, analysis.summary, embedding
            )
        return True

    async def _handle_binary(
        self,
        event: dict[str, Any],
        user_id: str,
        message: dict[str, Any],
    ) -> None:
        message_id = str(message.get("id") or "")
        receipt_message_id = str(event.get("_command_message_id") or message_id)
        self._source_message_id = receipt_message_id or None
        if receipt_message_id and hasattr(self.database, "get_response_receipt"):
            receipt = self.database.get_response_receipt(user_id, receipt_message_id)
            if receipt is not None:
                await self._push_response_text(user_id, str(receipt["response_text"]))
                return
        kind = str(message.get("type") or "file")
        if hasattr(self.database, "add_conversation_event"):
            self.database.add_conversation_event(
                user_id,
                "user",
                f"使用者傳送了一個{kind}附件",
                event_type="attachment",
                source_message_id=message_id or None,
            )
        file_name = self._file_name(message, kind, message_id)
        declared_size = int(message.get("fileSize") or 0)
        note = self.database.create_note(
            user_id=user_id,
            kind=kind,
            webhook_event_id=event.get("webhookEventId"),
            line_message_id=message_id,
            file_name=file_name,
            file_size=declared_size or None,
        )
        if note["status"] == "ready":
            mime_type = str(note.get("mime_type") or "")
            referent_kind = "image" if mime_type.startswith("image/") else "file"
            self._remember_artifact(user_id, int(note["id"]), referent_kind)
            label = "圖片" if referent_kind == "image" else "檔案"
            reply = self._saved_reply(f"{label}已保存", note)
            await self._respond(
                user_id,
                reply,
                intent="save",
                action_status="completed",
                note_id=int(note["id"]),
                card=await self._media_card(
                    note,
                    mime_type=mime_type,
                    file_name=str(note.get("file_name") or ""),
                    summary=str(note.get("summary") or ""),
                    failed=False,
                ),
            )
            return
        if declared_size > self.settings.max_file_bytes:
            self.database.set_note_error(
                note["id"], user_id, "檔案超過 20MB 限制"
            )
            await self._respond(
                user_id,
                "檔案超過 20MB，目前無法保存。",
                intent="save",
                action_status="failed",
            )
            return

        target = self.settings.temp_dir / f"{note['id']}-{self._safe_name(file_name)}"
        try:
            cached_source = Path(str(event.get("_cached_path") or ""))
            if cached_source.is_file():
                await asyncio.to_thread(shutil.copy2, cached_source, target)
                downloaded = DownloadedContent(
                    path=target,
                    mime_type=str(
                        mimetypes.guess_type(file_name)[0]
                        or "application/octet-stream"
                    ),
                    size=target.stat().st_size,
                )
            else:
                downloaded = await self.line.download_content(message_id, target)
            mime_type = detect_mime_type(target, downloaded.mime_type)
            digest = await asyncio.to_thread(self._sha256, target)
            self.database.update_note(
                note["id"],
                user_id,
                mime_type=mime_type,
                file_size=downloaded.size,
                sha256=digest,
            )
            duplicate = self.database.find_duplicate(user_id, digest, note["id"])
            if duplicate:
                new_note_id = note["id"]
                if not duplicate.get("error_message"):
                    # Genuine duplicate of a fully successful save -- nothing
                    # to retry, tell the user as before.
                    self.database.soft_delete(new_note_id, user_id)
                    await self._respond(
                        user_id,
                        "這個檔案已經保存過了。",
                        intent="save",
                        action_status="duplicate",
                    )
                    return
                # The existing note's content analysis failed last time
                # (r18's error-tolerant design still marks it status="ready"
                # so the original file stays reachable, but summary/
                # searchable_text never got filled in). A 2026-08-18
                # production report found that resending the exact same
                # photo to retry just silently hit this duplicate check and
                # did nothing -- "…". Retry the analysis
                # now using the copy just downloaded for this resend,
                # attributed to the original note, instead of discarding
                # this second attempt. The original already has a Telegram
                # copy (telegram_message_id set below routes around
                # re-uploading it), so only the analysis step re-runs.
                self.database.soft_delete(new_note_id, user_id)
                note = duplicate

            async def _extract_and_analyze() -> tuple[
                str, NoteAnalysis, Exception | None
            ]:
                extracted = await asyncio.to_thread(extract_text, target, mime_type)
                try:
                    if self._can_send_to_gemini(mime_type):
                        analysis = await self.gemini.analyze_media(
                            target,
                            mime_type,
                            extracted,
                        )
                    else:
                        analysis = await self.gemini.analyze_text(
                            extracted or f"檔名：{file_name}\n檔案類型：{mime_type}",
                            file_name,
                        )
                except Exception as error:
                    # The original file has already been durably copied to the
                    # private Telegram store. Keep the note searchable by factual
                    # metadata/OCR instead of turning a provider outage into a
                    # failed note that can never be found again. Do not invent
                    # visual content; the startup index maintenance worker
                    # (reindex_stale_notes -> reanalyze_note_content, r34) will
                    # re-download this file and retry the actual content
                    # analysis too, not just re-embed this placeholder.
                    LOGGER.exception(
                        "Content analysis failed for note %s; keeping metadata index",
                        note["id"],
                    )
                    fallback_label = "圖片" if mime_type.startswith("image/") else "檔案"
                    analysis = NoteAnalysis(
                        summary=f"{fallback_label}：{file_name}",
                        tags=[fallback_label],
                        searchable_text="",
                    )
                    return extracted, analysis, error
                return extracted, analysis, None

            if not note.get("telegram_message_id"):
                stored, (extracted, analysis, analysis_error) = await asyncio.gather(
                    self._store_telegram_with_ambiguity_logging(
                        note["id"],
                        self.telegram.store_document(
                            note["id"],
                            target,
                            f"檔名：{file_name}",
                        ),
                    ),
                    _extract_and_analyze(),
                )
                self.database.update_note(
                    note["id"],
                    user_id,
                    telegram_chat_id=self.settings.telegram_storage_chat_id,
                    telegram_message_id=stored.message_id,
                    telegram_file_id=stored.file_id,
                )
            else:
                extracted, analysis, analysis_error = await _extract_and_analyze()
            searchable = self._searchable_content(
                canonical_file_metadata(file_name),
                extracted,
                analysis.summary,
                analysis.searchable_text,
            )
            # The embedding call is by far the slowest remaining step (a
            # second remote round trip after analysis, on top of an image
            # upload for the multimodal case) and is not needed to make the
            # note lexically searchable or to answer the user. Reply as soon
            # as the note is durably stored, lexically indexed, and marked
            # ready — then compute and attach the embedding afterward,
            # before this handler returns, so it no longer adds to the
            # user's wait. This mirrors the "eventually consistent, retried
            # by index maintenance on failure" treatment this step already
            # gets when it errors out.
            error_message = (
                str(analysis_error)[:2000] if analysis_error is not None else None
            )
            self.database.update_note(
                note["id"],
                user_id,
                extracted_text=(
                    extracted + ("\n" if extracted else "") + analysis.searchable_text
                ).strip(),
                summary=analysis.summary,
                tags_json=json.dumps(analysis.tags, ensure_ascii=False),
                embedding_json=None,
                status="ready",
                error_message=error_message,
            )
            await self._index_content_chunks(
                int(note["id"]),
                user_id,
                searchable,
                analysis.summary or file_name,
                None,
            )
            referent_kind = "image" if mime_type.startswith("image/") else "file"
            self._remember_artifact(user_id, int(note["id"]), referent_kind)
            self.database.add_conversation_turn(
                user_id,
                "memory",
                f"已保存{kind}：{analysis.summary}",
            )
            media_label = "圖片" if mime_type.startswith("image/") else "檔案"
            if analysis_error is not None:
                reply = (
                    f"{media_label}已保存，但這次內容辨識失敗；"
                    "原檔已保留，可稍後再用檔名或其他線索查找。"
                )
            else:
                # Same rule as the disambiguation list: prefer the file's
                # own name over the AI-generated visual/content description
                # so the reply reads like a save confirmation, not a
                # backend analysis dump; only fall back to a brief outline
                # when the name is one of this app's own auto-generated
                # placeholders.
                reply = self._saved_reply(
                    f"{media_label}已保存",
                    {"file_name": file_name, "summary": analysis.summary},
                )
            await self._respond(
                user_id,
                reply,
                intent="save",
                action_status="completed",
                note_id=int(note["id"]),
                card=await self._media_card(
                    note,
                    mime_type=mime_type,
                    file_name=file_name,
                    summary="" if analysis_error is not None else analysis.summary,
                    failed=analysis_error is not None,
                    local_path=target,
                ),
            )
            if analysis_error is not None:
                # Avoid another remote call on the same degraded path. The
                # lexical chunk is immediately usable and startup maintenance
                # will retry a provider embedding for ready notes later.
                embedding = None
            elif mime_type in MULTIMODAL_EMBED_MIMES:
                try:
                    embedding = await self.gemini.embed_media(
                        target,
                        mime_type,
                        searchable,
                    )
                except Exception:
                    LOGGER.exception(
                        "Multimodal embedding failed for note %s; using text fallback",
                        note["id"],
                    )
                    try:
                        embedding = await self.gemini.embed_document(
                            searchable,
                            file_name,
                        )
                    except Exception as error:
                        LOGGER.warning(
                            "Text embedding fallback failed for note %s; "
                            "keeping lexical index: %s",
                            note["id"],
                            error,
                        )
                        embedding = None
            else:
                try:
                    embedding = await self.gemini.embed_document(searchable, file_name)
                except Exception as error:
                    LOGGER.warning(
                        "File embedding failed for note %s; keeping lexical index: %s",
                        note["id"],
                        error,
                    )
                    embedding = None
            if embedding:
                self.database.update_note(
                    note["id"],
                    user_id,
                    embedding_json=json.dumps(embedding),
                )
                await self._index_content_chunks(
                    int(note["id"]),
                    user_id,
                    searchable,
                    analysis.summary or file_name,
                    embedding,
                )
        except FileTooLarge as error:
            self.database.set_note_error(note["id"], user_id, str(error))
            await self._respond(
                user_id,
                "檔案超過 20MB，目前無法保存。",
                intent="save",
                action_status="failed",
            )
        except Exception as error:
            current = self.database.get_note(
                int(note["id"]), user_id, include_deleted=True
            )
            if current is not None and current.get("status") != "ready":
                self.database.set_note_error(note["id"], user_id, str(error))
            raise
        finally:
            target.unlink(missing_ok=True)

    async def _index_content_chunks(
        self,
        note_id: int,
        user_id: str,
        content: str,
        title: str,
        whole_embedding: list[float] | None,
    ) -> None:
        embedding_identity = getattr(self.gemini, "embedding_identity", None)

        def replace(indexed_chunks: list[tuple[str, list[float] | None]]) -> None:
            kwargs: dict[str, Any] = {}
            if embedding_identity is not None:
                provider, model, dimensions = embedding_identity
                kwargs = {
                    "embedding_provider": provider,
                    "embedding_model": model,
                    "embedding_dimensions": dimensions,
                    "index_version": SEARCH_INDEX_VERSION,
                }
            else:
                kwargs = {"index_version": SEARCH_INDEX_VERSION}
            try:
                self.database.replace_content_chunks(
                    note_id,
                    user_id,
                    indexed_chunks,
                    **kwargs,
                )
            except TypeError:
                self.database.replace_content_chunks(note_id, user_id, indexed_chunks)

        chunks = split_text_chunks(content)
        if not chunks:
            replace([])
            return
        if whole_embedding is None:
            replace([(chunk, None) for chunk in chunks])
            return
        if len(chunks) == 1:
            replace([(chunks[0], whole_embedding)])
            return
        semaphore = asyncio.Semaphore(4)

        async def embed(chunk: str) -> list[float] | None:
            async with semaphore:
                try:
                    return await self.gemini.embed_document(chunk, title)
                except Exception as error:
                    LOGGER.warning(
                        "Chunk embedding failed for note %s; keeping lexical chunk: %s",
                        note_id,
                        error,
                    )
                    return None

        embeddings = await asyncio.gather(*(embed(chunk) for chunk in chunks))
        replace(list(zip(chunks, embeddings, strict=True)))

    def _remember_artifact(
        self,
        user_id: str,
        note_id: int,
        kind: str,
        *,
        query: str = "",
    ) -> None:
        if hasattr(self.database, "get_note_for_user"):
            note = self.database.get_note_for_user(note_id, user_id)
            if note is None:
                return
        if hasattr(self.database, "set_dialogue_reference"):
            self.database.set_dialogue_reference(
                user_id=user_id,
                reference_key=self._sender_scoped_key("last_artifact"),
                note_id=note_id,
                payload={"kind": kind, "query": query.strip()[:500]},
                ttl_minutes=24 * 60,
            )
        elif hasattr(self.database, "set_conversation_context"):
            self.database.set_conversation_context(
                user_id,
                self._sender_scoped_key("last_artifact"),
                {"note_id": note_id, "kind": kind, "query": query.strip()[:500]},
            )

    def _refresh_quoted_note_referent(self, user_id: str, note_id: int) -> None:
        """Re-anchor last_artifact to a note the sender just quote-replied to.

        main.py resolves quotedMessageId against outbound_note_messages (the
        bot's own note-confirmation sends) before the job reaches run_job,
        for both direct and group chats through this same code path.
        Refreshing last_artifact lets every existing "this/that" follow-up
        consumer (_current_referent, delivery phrases, editing) resolve the
        quoted note without a parallel resolution mechanism.
        """
        if not hasattr(self.database, "get_note_for_user"):
            return
        note = self.database.get_note_for_user(note_id, user_id)
        if note is None:
            return
        self._remember_artifact(user_id, note_id, self._result_kind(note) or "note")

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

    async def _answer_query(
        self,
        user_id: str,
        query: str,
        request_text: str | None = None,
        *,
        target_kind: str = "unknown",
        wants_delivery: bool | None = None,
        referent_note_id: int | None = None,
        retrieval_plan: RetrievalPlan | None = None,
        save_fallback: Callable[[], Coroutine[Any, Any, None]] | None = None,
    ) -> None:
        request = request_text or query
        plan = retrieval_plan or self._retrieval_source_selector.select(
            classify_retrieval_intent(
                command_intent="search",
                target_kind=target_kind,
                query=request,
            )
        )
        schedule = self._schedule_query(user_id, request, target_kind=target_kind)
        if schedule is not None:
            label, reminders = schedule
            if reminders:
                lines = [f"{label}的安排："]
                lines.extend(
                    self._format_schedule_item(item)
                    for item in reminders
                )
                response = "\n".join(lines)
            else:
                response = f"{label}目前沒有已保存的安排或提醒。"
            await self._respond(
                user_id,
                response,
                intent="list_schedule",
                action_status="completed",
                card=self._reminder_list_card(
                    reminders, title=f"{label}的安排", empty=f"{label}目前沒有已保存的安排或提醒"
                ),
            )
            return
        if plan.intent is RetrievalIntent.SEARCH_REMINDER:
            await self._answer_reminder_search(user_id, request)
            return
        learned_hits, rejected_note_ids = (
            self._learned_search_hits(user_id, request)
            if RetrievalSource.LONG_TERM_MEMORY in plan.sources
            else ([], set())
        )
        delivery_requested = (
            wants_delivery
            if wants_delivery is not None
            else self._wants_media(request)
        )
        implicit_original_request = self._implicit_original_request(request)
        # A typed last-artifact reference already identifies the exact note. The
        # rewrite model cannot improve that lookup and only adds another network
        # round trip before the original media can be sent.
        if referent_note_id is None:
            query = await self._rewrite_search_query(user_id, query, request)
        requested_kinds = self._requested_result_kinds(request)
        if target_kind in {"image", "file", "link", "note"}:
            requested_kinds.add(target_kind)
        # Source selection is a data-access boundary, not just a prompt
        # assembly preference.  A normal note lookup must not silently become
        # a document lookup merely because both are indexed in the same search
        # service.  Cross-source requests deliberately remain unconstrained.
        if plan.intent is RetrievalIntent.SEARCH_NOTE and not requested_kinds:
            requested_kinds.add("note")
        elif plan.intent is RetrievalIntent.DOCUMENT_QUERY:
            # File/image/link artifacts are themselves stored as notes
            # (kind can be "text" too) -- RetrievalSourceSelector already
            # searches NOTES for a document query for exactly this reason
            # (see its own comment in app/retrieval.py), but this kind
            # filter did not apply the same reasoning: whenever
            # classify_retrieval_intent() maps target_kind to
            # DOCUMENT_QUERY, requested_kinds only ever contained that one
            # literal kind (added above from target_kind), silently
            # excluding "note" from the results. Confirmed live
            # 2026-09-03: the model set target_kind="file" for a plain
            # text lookup (an AI classification guess, not a real signal
            # the user wants a file specifically), narrowing
            # requested_kinds to {"file"} alone and filtering out the
            # correct text note before it ever had a chance to rank --
            # the note was excluded outright, not merely outranked.
            if not requested_kinds:
                requested_kinds.update({"file", "image", "link"})
            requested_kinds.add("note")
        if implicit_original_request and requested_kinds & {"image", "file", "link"}:
            delivery_requested = True
        search_request = SearchRequest(
            query=query,
            target_kinds=sorted(requested_kinds),
            wants_delivery=delivery_requested,
            required_phrases=extract_required_phrases(request),
        )
        # Real 2026-09-02 production case: "…" asked to hand
        # back a specific value from a plain text note. search_request.
        # wants_delivery requires typed media vocabulary or a media-kind
        # referent (has_explicit_delivery_intent / model_delivery in
        # DialoguePolicy.validate() -- neither ever matches a plain text
        # note), so it stayed False here even though retrieval_assessment_
        # prompt's own lenient branch is explicitly documented to also cover
        # notes ("…"). The strict bar then demanded
        # person/time/event grounding for a plain "what's the number"
        # lookup and rejected an exact, already-merged match as no_match.
        # Deliberately decoupled from search_request.wants_delivery: this
        # only relaxes which assessment bar runs below, not whether
        # _send_search_result() (further down) attempts to send an actual
        # file -- that stays gated to real media kinds, since a plain note
        # has nothing to attach.
        assessment_wants_delivery = search_request.wants_delivery or has_transfer_phrasing(
            request
        )
        active_target_kind = (
            search_request.target_kinds[0]
            if len(search_request.target_kinds) == 1
            else target_kind
        )
        direct_referent = False
        if referent_note_id is not None:
            note = self.database.get_note_for_user(referent_note_id, user_id)
            if note is not None and (
                not requested_kinds or (self._result_kind(note) or "note") in requested_kinds
            ):
                hits = [
                    SearchHit(
                        note=note,
                        score=1.0,
                        semantic_score=1.0,
                        lexical_score=1.0,
                        excerpt=str(
                            note.get("original_text") or note.get("extracted_text")
                            or note.get("summary") or ""
                        ),
                        retrieval_sources=("referent",),
                    )
                ]
                direct_referent = True
            else:
                hits = []
        else:
            hits = await self._search_candidates(
                user_id,
                search_request.query,
                target_kinds=set(search_request.target_kinds) or None,
                required_phrases=search_request.required_phrases,
            )
            # A request such as「…」or「…」
            # expresses the desired output type, but imported legacy rows may
            # have an incomplete kind/URL classification.  Retry once without
            # the type predicate, while the database adapter still enforces
            # the same user/tenant scope.  This is a recall fallback, not a
            # cross-user fallback.
            if not hits and set(search_request.target_kinds) & {"file", "image", "link"}:
                LOGGER.info(
                    "search type fallback user=%s query=%r target_kinds=%s",
                    hashlib.sha256(user_id.encode()).hexdigest()[:12],
                    search_request.query,
                    search_request.target_kinds,
                )
                hits = await self._search_candidates(
                    user_id,
                    search_request.query,
                    target_kinds=None,
                    required_phrases=search_request.required_phrases,
                )
            if learned_hits:
                learned_by_id = {
                    int(hit.note["id"]): hit for hit in learned_hits
                }
                hits = list(learned_by_id.values()) + [
                    hit
                    for hit in hits
                    if int(hit.note["id"]) not in learned_by_id
                ]
            if rejected_note_ids:
                hits = [
                    hit
                    for hit in hits
                    if int(hit.note["id"]) not in rejected_note_ids
                ]
        selected_hits = self._select_relevant_search_hits(
            hits,
            type_constrained=bool(requested_kinds),
        )
        LOGGER.info(
            "search user=%s query=%r candidates=%s selected=%s",
            hashlib.sha256(user_id.encode()).hexdigest()[:12],
            query,
            [
                (
                    int(hit.note["id"]),
                    round(float(hit.score), 4),
                    None if hit.rerank_score is None else round(float(hit.rerank_score), 4),
                )
                for hit in hits[:8]
            ],
            [int(hit.note["id"]) for hit in selected_hits[:5]],
        )
        if not selected_hits:
            conversation_hits = self._conversation_history_hits(
                user_id,
                request,
                requested_kinds=requested_kinds,
            )
            if conversation_hits and await self._answer_conversation_history(
                user_id,
                request,
                conversation_hits,
                wants_delivery=search_request.wants_delivery,
                requested_kinds=requested_kinds,
            ):
                return
            self._set_active_search(
                user_id,
                request=request,
                query=search_request.query,
                target_kind=active_target_kind,
                wants_delivery=search_request.wants_delivery,
                status="awaiting_refinement",
                candidate_note_ids=[int(hit.note["id"]) for hit in hits[:12]],
                reason="沒有候選通過最低檢索門檻",
            )
            self._record_retrieval(
                user_id,
                request,
                query,
                "no_match",
                "沒有候選通過最低檢索門檻",
                hits,
                [],
                sources=plan.sources,
            )
            if await self._save_instead_of_reporting_nothing(
                user_id, request_text or query, save_fallback
            ):
                return
            # query (not request_text) is what was actually searched -- it
            # already reflects any continuation merge from a prior turn
            # (e.g. the model combining "1234A5678" from one message with
            # "…" from a reply to its own follow-up
            # question into one query). A real 2026-09-12 production case
            # showed this passing request_text instead: the explanation was
            # built from the bare current message alone, so nothing in the
            # reply reflected that the two messages had been understood
            # together, and the user could not tell the reply had been
            # merged at all. Same reasoning applies at every other
            # _unavailable_reply() call site in this function.
            await self._respond(
                user_id,
                await self._unavailable_reply(
                    user_id,
                    query or request_text,
                    "沒有任何已保存資料通過相關性門檻",
                    kind=target_kind,
                ),
                intent="search",
                action_status="unavailable",
            )
            return

        candidate_context = self._assemble_retrieval_context(
            user_id,
            selected_hits,
            plan,
            request,
        )
        accepted_hits = selected_hits
        assessment_status = "supported"
        assessment_reason = "legacy deterministic gate"
        exact_hits = [
            hit for hit in selected_hits if float(getattr(hit, "exact_score", 0.0)) >= 1.0
        ]
        local_fast_path = (
            len(selected_hits) == 1
            and self._is_strong_local_hit(selected_hits[0])
        ) or self._is_dominant_local_winner(selected_hits)
        if search_request.wants_delivery and len(exact_hits) > 1:
            disambiguation_hits = self._filter_disambiguation_candidates(exact_hits)[
                :DISAMBIGUATION_CANDIDATE_LIMIT
            ]
            if len(disambiguation_hits) > 1:
                self._set_active_search(
                    user_id,
                    request=request,
                    query=search_request.query,
                    target_kind=active_target_kind,
                    wants_delivery=True,
                    status="ambiguous",
                    candidate_note_ids=[
                        int(hit.note["id"]) for hit in disambiguation_hits
                    ],
                    reason="多項資料符合目前條件",
                )
                await self._respond(
                    user_id,
                    self._disambiguation_reply(disambiguation_hits),
                    intent="search",
                    action_status="clarifying",
                    card=await self._choices_card(disambiguation_hits, user_id),
                )
                return
            # The rerank-score filter above narrowed multiple candidates
            # down to a single plausible one -- the "len(exact_hits) > 1"
            # guard only checked the count *before* filtering, so a real
            # 2026-08-18 production case ("…") still asked the
            # user to pick from a list containing exactly one item. Once
            # filtering leaves a single winner it is no longer ambiguous;
            # treat it the same as if exact_hits had only ever had one hit.
            exact_hits = disambiguation_hits
        if direct_referent:
            assessment_reason = "validated dialogue reference"
        elif exact_hits:
            accepted_hits = exact_hits
            assessment_reason = "all explicit user features matched stored text"
        elif local_fast_path:
            accepted_hits = [selected_hits[0]]
            assessment_reason = (
                "local exact/fuzzy fast path"
                if len(selected_hits) == 1
                and self._is_strong_local_hit(selected_hits[0])
                else "dominant_local_winner_override"
            )
        elif hasattr(self.gemini, "assess_retrieval"):
            try:
                assessment = await self.gemini.assess_retrieval(
                    request_text or query,
                    candidate_context,
                    wants_delivery=assessment_wants_delivery,
                )
            except Exception as error:
                LOGGER.exception("Retrieval assessment failed")
                accepted_hits = self._deterministic_retrieval_fallback(selected_hits)
                assessment_status = "supported" if accepted_hits else "review_unavailable"
                assessment_reason = (
                    "evidence_review_error:"
                    f"{type(error).__name__}:{' '.join(str(error).split())[:800]};"
                    f"local_gate={'accepted' if accepted_hits else 'insufficient'}"
                )
            else:
                assessment_status = assessment.status
                assessment_reason = assessment.reason
                allowed_ids = {
                    int(note_id) for note_id in assessment.matching_note_ids
                }
                accepted_hits = [
                    hit
                    for hit in selected_hits
                    if int(hit.note["id"]) in allowed_ids
                ]
                if assessment.status != "supported":
                    accepted_hits = []

        if (
            not accepted_hits
            and search_request.wants_delivery
            and assessment_status in {"no_match", "insufficient"}
        ):
            override_hits = self._strong_local_media_hits(request, selected_hits)
            # Several strong candidates only become a menu the user picks
            # from; a single one keeps the remote verdict, because sending
            # it would act on the one thing the review exists to catch -- a
            # confident rerank on a near miss (a black-and-white cat for
            # 「…」, see test_answerability).
            if len(override_hits) >= 2:
                LOGGER.info(
                    "local rerank overrides remote %s user=%s note_ids=%s",
                    assessment_status,
                    hashlib.sha256(user_id.encode()).hexdigest()[:12],
                    [int(hit.note["id"]) for hit in override_hits],
                )
                assessment_reason = (
                    f"local_rerank_override({assessment_status}):{assessment_reason}"
                )
                selected_hits = override_hits
                assessment_status = "ambiguous"
        if not accepted_hits:
            # Retrieval already found more than one candidate that cleared the
            # relevance floor, but neither the local gate nor the remote
            # evidence review could confidently pick a single winner. That is
            # a genuinely ambiguous request, not a missing-data one; asking
            # which candidate the user meant (or whether they want both) is
            # more useful than reporting nothing was found — but only when
            # the remote review actually left the door open to that reading.
            # A same-night 2026-08-17 production case queried "…"
            # (a hackathon) and _select_relevant_search_hits's loose,
            # per-field floor (lexical/semantic score on an unrelated but
            # partially-overlapping generic word) let four completely
            # unrelated school forms through with a near-zero rerank_score
            # each; assess_retrieval correctly returned status="no_match"
            # (its explicit "none of these answer the question" verdict),
            # but this branch used to fire unconditionally on candidate
            # count alone and presented those four irrelevant notes as a
            # disambiguation menu anyway. "no_match"/"insufficient" mean the
            # assessor rejected every candidate outright — that is a
            # missing-data situation and belongs in the "not found" reply
            # below, not a request to pick among documents already
            # confirmed irrelevant. "ambiguous"/"conflicted" (multiple
            # plausible matches) and the local "review_unavailable" fallback
            # (remote review down, no live evidence either way) keep the
            # existing disambiguation behaviour.
            if (
                search_request.wants_delivery
                and len(selected_hits) >= 2
                and assessment_status not in {"no_match", "insufficient"}
            ):
                standout = self._reranker_standout(selected_hits)
                disambiguation_hits = (
                    [standout]
                    if standout is not None
                    else self._filter_disambiguation_candidates(selected_hits)[
                        :DISAMBIGUATION_CANDIDATE_LIMIT
                    ]
                )
                if len(disambiguation_hits) > 1:
                    self._set_active_search(
                        user_id,
                        request=request,
                        query=search_request.query,
                        target_kind=active_target_kind,
                        wants_delivery=True,
                        status="ambiguous",
                        candidate_note_ids=[
                            int(hit.note["id"]) for hit in disambiguation_hits
                        ],
                        reason="多項資料符合但無法確定唯一結果",
                    )
                    self._record_retrieval(
                        user_id,
                        request,
                        query,
                        assessment_status,
                        "多項資料符合但無法確定唯一結果",
                        hits,
                        [],
                        sources=plan.sources,
                    )
                    await self._respond(
                        user_id,
                        self._disambiguation_reply(disambiguation_hits),
                        intent="search",
                        action_status="clarifying",
                        card=await self._choices_card(disambiguation_hits, user_id),
                    )
                    return
                # Same fix as the exact_hits branch above: the rerank-score
                # filter narrowed this down to a single plausible candidate,
                # so it is no longer ambiguous -- accept it and fall through
                # to the normal single-result delivery below instead of
                # asking the user to pick from a list of one.
                accepted_hits = disambiguation_hits
                if standout is not None:
                    LOGGER.info(
                        "reranker standout user=%s note_id=%s status=%s",
                        hashlib.sha256(user_id.encode()).hexdigest()[:12],
                        int(standout.note["id"]),
                        assessment_status,
                    )
                    assessment_reason = (
                        f"reranker_standout({assessment_status}):{assessment_reason}"
                    )
                    # The reranker, not the remote review, picked it: send it
                    # the way the local fast path does rather than asking the
                    # answer model to cite it again, which it may not do.
                    local_fast_path = True
        if not accepted_hits:
            self._set_active_search(
                user_id,
                request=request,
                query=search_request.query,
                target_kind=active_target_kind,
                wants_delivery=search_request.wants_delivery,
                status=(
                    "temporarily_unavailable"
                    if assessment_status == "review_unavailable"
                    else "awaiting_refinement"
                ),
                candidate_note_ids=[int(hit.note["id"]) for hit in selected_hits[:12]],
                reason=assessment_reason or "候選資料不足以回答",
            )
            self._record_retrieval(
                user_id,
                request,
                query,
                assessment_status,
                assessment_reason or "候選資料不足以回答",
                hits,
                [],
                sources=plan.sources,
            )
            if assessment_status != "review_unavailable" and (
                await self._save_instead_of_reporting_nothing(
                    user_id, request_text or query, save_fallback
                )
            ):
                return
            unavailable = (
                "暫時無法確認找到的內容是否正確，為了避免傳錯，這次先不傳。\n"
                "請稍後再試一次。"
                if assessment_status == "review_unavailable"
                else await self._unavailable_reply(
                    user_id,
                    query or request_text,
                    assessment_reason or "候選資料不足以回答",
                    kind=target_kind,
                )
            )
            await self._respond(
                user_id,
                unavailable,
                intent="search",
                action_status="unavailable",
            )
            return

        # A natural historical-reference request such as「…」
        # does not always contain the literal words「…」.  Once retrieval
        # and evidence review identify exactly one binary/link artifact, return
        # that original artifact instead of making the user repeat the request.
        deliver_original = search_request.wants_delivery
        # r113: 「…」 asks for the thing itself, whatever the intent model
        # decided about delivery: once exactly one photo, file or link is
        # accepted, send it (the evaluation found 「…」 answered
        # with a description of the photo). It is still sent only when the
        # answer step also cites it -- the two-model check stays.
        if (
            not deliver_original
            and (implicit_original_request or has_transfer_phrasing(request))
            and len(accepted_hits) == 1
            and self._result_kind(accepted_hits[0].note) in {"image", "file", "link"}
        ):
            deliver_original = True

        if (
            deliver_original
            and (direct_referent or local_fast_path)
            and any(self._result_kind(hit.note) is not None for hit in accepted_hits)
        ):
            # A typed dialogue reference already identifies one exact
            # artifact. Gated on an actually-attachable hit existing:
            # this generic placeholder assumes the real reply is the file
            # delivery that follows, so when nothing here is attachable
            # (e.g. a plain text note with model_delivery wrongly
            # requesting delivery), skip straight to the deterministic
            # summary below instead of leaving cleaned_answer as this
            # unhelpfully vague placeholder for the delivery-failure
            # fallback further down to inherit.
            grounded_hits = accepted_hits
            generated = "已找到原始內容。"
        elif local_fast_path:
            grounded_hits = accepted_hits
            generated = self._grounded_search_excerpt(accepted_hits[0])
        else:
            context = self._assemble_retrieval_context(
                user_id,
                accepted_hits,
                plan,
                request,
            )
            try:
                decision = await self.gemini.answer_search(request_text or query, context)
            except Exception as error:
                LOGGER.exception("Search answer generation failed")
                assessment_reason = (
                    f"{assessment_reason};answer_generation_error:"
                    f"{type(error).__name__}:{' '.join(str(error).split())[:500]}"
                )
                grounded_hits = accepted_hits[:1]
                generated = self._grounded_search_excerpt(grounded_hits[0])
            else:
                approved_ids = {int(hit.note["id"]) for hit in accepted_hits}
                generated_ids = {
                    int(note_id)
                    for note_id in decision.matching_note_ids
                    if int(note_id) in approved_ids
                }
                grounded_hits = [
                    hit for hit in accepted_hits if int(hit.note["id"]) in generated_ids
                ]
                generated = self._cap_answer_length(self._clean_user_answer(decision.answer))
        exact_accepted = [
            hit
            for hit in accepted_hits
            if float(getattr(hit, "exact_score", 0.0)) >= 1.0
        ]
        if exact_accepted and (
            not grounded_hits
            or not generated
            or self._answer_reports_no_match(generated)
        ):
            grounded_hits = exact_accepted
            summaries = [
                self._grounded_search_excerpt(hit)
                for hit in exact_accepted[:3]
            ]
            generated = "\n".join(summary for summary in summaries if summary)
            if not generated:
                generated = "找到符合你描述的內容。"
        if grounded_hits and not self._answer_values_supported(generated, grounded_hits):
            assessment_reason += ";answer_values_not_in_cited_evidence"
            generated = self._grounded_search_excerpt(grounded_hits[0], raw_only=True)
            if not self._answer_values_supported(generated, grounded_hits):
                generated = ""
        if not grounded_hits or not generated or self._answer_reports_no_match(generated):
            self._set_active_search(
                user_id,
                request=request,
                query=search_request.query,
                target_kind=active_target_kind,
                wants_delivery=search_request.wants_delivery,
                status="awaiting_refinement",
                candidate_note_ids=[int(hit.note["id"]) for hit in accepted_hits[:12]],
                reason="回答模型沒有引用任何已核准證據",
            )
            self._record_retrieval(
                user_id,
                request,
                query,
                "insufficient",
                "回答模型沒有引用任何已核准證據",
                hits,
                [],
                sources=plan.sources,
            )
            if await self._save_instead_of_reporting_nothing(
                user_id, request_text or query, save_fallback
            ):
                return
            # r118: the review approved these, the answer step did not
            # confirm them. Nothing is answered or sent on one model's word
            # (the two-model check stands), but the user is shown what the
            # review found and picks it -- instead of 「…」 for a note
            # that is there (evaluation questions 40 and 48, the 證件編號 case).
            unconfirmed = accepted_hits[:DISAMBIGUATION_CANDIDATE_LIMIT]
            self._set_active_search(
                user_id,
                request=request,
                query=search_request.query,
                target_kind=active_target_kind,
                wants_delivery=search_request.wants_delivery,
                status="ambiguous",
                candidate_note_ids=[int(hit.note["id"]) for hit in unconfirmed],
                reason="回答模型沒有引用已核准證據，請使用者確認",
            )
            await self._respond(
                user_id,
                self._unconfirmed_reply(unconfirmed),
                intent="search",
                action_status="clarifying",
                card=await self._choices_card(
                    unconfirmed,
                    user_id,
                    title=(
                        "不太確定，是這筆嗎？"
                        if len(unconfirmed) == 1
                        else "不太確定，可能是這幾筆"
                    ),
                ),
            )
            return

        cleaned_answer = validate_user_response(generated)
        previous_active_search = self._active_search(user_id)
        if previous_active_search is not None and len(grounded_hits) == 1:
            self._learn_successful_search_refinement(
                user_id,
                previous_active_search,
                request,
                int(grounded_hits[0].note["id"]),
            )
        self._clear_active_search(user_id)
        self._record_retrieval(
            user_id,
            request,
            query,
            "supported",
            assessment_reason,
            hits,
            grounded_hits,
            sources=plan.sources,
        )
        if grounded_hits and hasattr(self.database, "set_conversation_context"):
            self.database.set_conversation_context(
                user_id,
                self._sender_scoped_key("last_search"),
                {
                    "note_ids": [int(hit.note["id"]) for hit in grounded_hits[:5]],
                    "query": query,
                },
            )
        if len(grounded_hits) == 1:
            self._remember_artifact(
                user_id,
                int(grounded_hits[0].note["id"]),
                self._result_kind(grounded_hits[0].note) or "note",
                query=query,
            )
        if deliver_original:
            delivery_status, delivery_reply = await self._send_search_result(
                user_id,
                grounded_hits,
                cleaned_answer,
                request_text or query,
                direct_delivery=False,
            )
            if delivery_status == "sent":
                self._record_assistant_response(
                    user_id,
                    delivery_reply,
                    intent="search",
                    action_status="completed",
                )
                return
            # Two different failures land here and must not be conflated.
            # (1) None of grounded_hits is even a file/image/link-kind note
            # to begin with (_result_kind() is None for a plain text note)
            # -- there was never anything to attach, so the text answer
            # already sitting in cleaned_answer IS the correct response.
            # Confirmed live 2026-09-03: the model's own target_kind guess
            # ("image") for a plain text value drove model_delivery to
            # request delivery on its own, bypassing every text-vs-media
            # signal already checked upstream, and the user got a dead-end
            # "found it but can't send it" instead of the answer already
            # computed right here. (2) A hit genuinely IS file/image/link
            # kind but delivery still failed (missing telegram_file_id, a
            # storage error) -- here the user explicitly asked for that
            # exact original artifact, so silently substituting a text
            # description would misrepresent the request as satisfied;
            # test_explicit_delivery_reports_missing_original_instead_of_
            # text_success locks in that this case must keep reporting the
            # original as unavailable, not paper over it with prose.
            if not any(
                self._result_kind(hit.note) is not None for hit in grounded_hits
            ):
                await self._respond(
                    user_id,
                    cleaned_answer,
                    intent="search",
                    action_status="completed",
                    card=self._found_card(grounded_hits, cleaned_answer),
                )
                return
            await self._respond(
                user_id,
                delivery_reply,
                intent="search",
                action_status="failed",
            )
            return
        await self._respond(
            user_id,
            cleaned_answer,
            intent="search",
            action_status="completed",
            card=self._found_card(grounded_hits, cleaned_answer),
        )

    def _learned_search_hits(
        self,
        user_id: str,
        request: str,
    ) -> tuple[list[SearchHit], set[int]]:
        if not hasattr(self.database, "find_learned_memories"):
            return [], set()
        memories = self.database.find_learned_memories(user_id, request, limit=12)
        hits: list[SearchHit] = []
        rejected_note_ids: set[int] = set()
        for memory in memories:
            note_id = memory.get("target_note_id")
            if note_id is None:
                continue
            note_id = int(note_id)
            kind = str(memory.get("kind") or "")
            rejected = int(memory.get("rejection_count") or 0)
            reinforced = int(memory.get("reinforcement_count") or 0)
            if kind == "artifact_feedback" and rejected >= reinforced:
                rejected_note_ids.add(note_id)
                continue
            if kind not in {"alias", "artifact_feedback"}:
                continue
            note = self.database.get_note_for_user(note_id, user_id)
            if note is None:
                continue
            hits.append(
                SearchHit(
                    note=note,
                    score=1.0,
                    semantic_score=1.0,
                    lexical_score=1.0,
                    excerpt=str(note.get("summary") or ""),
                    retrieval_sources=("learned_memory",),
                    exact_score=1.0,
                    matched_phrases=(str(memory.get("memory_key") or ""),),
                )
            )
            if hasattr(self.database, "mark_learned_memory_used"):
                self.database.mark_learned_memory_used(
                    user_id,
                    int(memory["id"]),
                )
        return hits, rejected_note_ids

    def _learn_successful_search_refinement(
        self,
        user_id: str,
        active_search: dict[str, Any],
        refinement: str,
        note_id: int,
    ) -> None:
        """Learn only from a failed/ambiguous search that later resolves uniquely."""

        if not hasattr(self.database, "upsert_learned_memory"):
            return
        original_query = str(
            active_search.get("query") or active_search.get("request") or ""
        ).strip()
        evidence = " ".join(part for part in (original_query, refinement.strip()) if part)
        if not original_query or not evidence:
            return
        try:
            self.database.upsert_learned_memory(
                user_id,
                kind="alias",
                key=original_query,
                value=evidence,
                evidence_text=evidence,
                target_note_id=note_id,
                confidence=0.9,
                source_message_id=self._source_message_id,
            )
        except Exception:
            LOGGER.exception("Could not learn successful search refinement")

    async def _search_candidates(
        self,
        user_id: str,
        query: str,
        *,
        target_kinds: set[str] | None,
        required_phrases: list[str],
    ) -> list[Any]:
        """Run a scoped search while keeping compatibility with test adapters.

        The production SearchService always receives the user id and therefore
        keeps tenant isolation.  The TypeError fallbacks only support older
        in-process adapters that predate the optional search arguments.
        """

        try:
            hits = await self.search.search(
                user_id,
                query,
                target_kinds=target_kinds,
                required_phrases=required_phrases,
            )
        except TypeError as error:
            if not any(
                name in str(error) for name in ("target_kinds", "required_phrases")
            ):
                raise
            try:
                hits = await self.search.search(
                    user_id,
                    query,
                    target_kinds=target_kinds,
                )
            except TypeError as fallback_error:
                if "target_kinds" not in str(fallback_error):
                    raise
                hits = await self.search.search(user_id, query)
        self._schedule_shadow_search(
            user_id,
            query,
            target_kinds=target_kinds,
            required_phrases=required_phrases,
            primary_hits=hits,
        )
        return hits

    def _schedule_shadow_search(
        self,
        user_id: str,
        query: str,
        *,
        target_kinds: set[str] | None,
        required_phrases: list[str],
        primary_hits: list[Any],
    ) -> None:
        if self.shadow_search is None:
            return
        sample_percent = int(getattr(self.settings, "embedding_shadow_percent", 0))
        if sample_percent <= 0 or secrets.randbelow(100) >= sample_percent:
            return
        task = asyncio.create_task(
            self._run_shadow_search(
                user_id,
                query,
                target_kinds=target_kinds,
                required_phrases=required_phrases,
                primary_hits=primary_hits,
                sample_percent=sample_percent,
            ),
            name="embedding-shadow-search",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _run_shadow_search(
        self,
        user_id: str,
        query: str,
        *,
        target_kinds: set[str] | None,
        required_phrases: list[str],
        primary_hits: list[Any],
        sample_percent: int,
    ) -> None:
        if self.shadow_search is None:
            return
        query_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        started = time.perf_counter()
        try:
            async with self._shadow_search_semaphore:
                shadow_hits = await self.shadow_search.search(
                    user_id,
                    query,
                    target_kinds=target_kinds,
                    required_phrases=required_phrases,
                )
            latency_ms = (time.perf_counter() - started) * 1000
            LOGGER.info(
                "Embedding shadow search sample=%s%% query_hash=%s latency_ms=%.1f "
                "primary_ids=%s shadow_ids=%s",
                sample_percent,
                query_hash,
                latency_ms,
                [int(hit.note["id"]) for hit in primary_hits[:5]],
                [int(hit.note["id"]) for hit in shadow_hits[:5]],
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.warning(
                "Embedding shadow search failed sample=%s%% query_hash=%s",
                sample_percent,
                query_hash,
                exc_info=True,
            )

    def _conversation_history_hits(
        self,
        user_id: str,
        request: str,
        *,
        requested_kinds: set[str],
    ) -> list[dict[str, Any]]:
        """Find scoped text/code/URL evidence that was never saved as a note.

        The export showed that useful Arduino snippets and URLs can exist only
        in conversation turns.  This is deliberately a local, conservative
        fallback: it never searches another scope and it never treats deleted
        attachment rows as live artifacts.
        """

        if not hasattr(self.database, "recent_conversation"):
            return []
        signals = self._conversation_signals(request)
        if not signals:
            return []
        try:
            turns = self.database.recent_conversation(user_id, limit=100)
        except TypeError:
            turns = self.database.recent_conversation(user_id, 100)
        except Exception:
            LOGGER.exception("Could not read scoped conversation history")
            return []
        normalized_request = re.sub(r"\s+", "", request).casefold()
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        for offset, turn in enumerate(reversed(turns)):
            role = str(turn.get("role") or "").casefold()
            content = str(turn.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue
            compact_content = re.sub(r"\s+", "", content).casefold()
            if compact_content == normalized_request:
                # _handle_text persists the current message before routing it.
                continue
            key = compact_content[:12_000]
            if key in seen:
                continue
            seen.add(key)
            urls = self._extract_urls(content)
            is_code = self._looks_like_code(content)
            kind = "link" if urls else ("code" if is_code else "note")
            if requested_kinds and not self._conversation_kind_allowed(
                kind,
                requested_kinds,
            ):
                continue
            # Assistant turns are useful for a previously surfaced URL or code
            # block, but generic assistant prose is not treated as user data.
            if role == "assistant" and not (urls or is_code):
                continue
            score = self._conversation_history_score(
                signals,
                content,
                request,
                has_url=bool(urls),
                is_code=is_code,
            )
            if score < 0.45:
                continue
            candidates.append(
                {
                    "content": content,
                    "created_at": str(turn.get("created_at") or ""),
                    "kind": kind,
                    "role": role,
                    "score": score + max(0.0, 0.01 - offset * 0.0001),
                    "urls": urls,
                }
            )
        candidates.sort(
            key=lambda item: (float(item["score"]), str(item.get("created_at") or "")),
            reverse=True,
        )
        return candidates[:3]

    @staticmethod
    def _conversation_signals(request: str) -> list[str]:
        cleaned = request.casefold()
        for filler in sorted(_CONVERSATION_QUERY_FILLERS, key=len, reverse=True):
            cleaned = cleaned.replace(filler.casefold(), " ")
        signals: list[str] = []
        for match in _CONVERSATION_SIGNAL_RE.finditer(cleaned):
            value = match.group(0).strip()
            if not value or value in _CONVERSATION_QUERY_FILLERS:
                continue
            if re.fullmatch(r"[\u3400-\u9fff]+", value):
                if len(value) >= 2:
                    signals.append(value)
                    signals.extend(
                        value[index : index + 2]
                        for index in range(len(value) - 1)
                    )
            elif len(value) >= 2:
                signals.append(value)
        return list(dict.fromkeys(signals))[:24]

    @classmethod
    def _conversation_history_score(
        cls,
        signals: list[str],
        content: str,
        request: str,
        *,
        has_url: bool,
        is_code: bool,
    ) -> float:
        note = {
            "original_text": content,
            "extracted_text": content,
            "summary": content[:500],
        }
        compact = re.sub(r"[^0-9A-Za-z\u3400-\u9fff]+", "", content).casefold()
        matched = sum(1 for signal in signals if signal.casefold() in compact)
        direct_ratio = matched / max(1, len(signals))
        fuzzy = max((fuzzy_score(signal, note) for signal in signals), default=0.0)
        score = 0.72 * direct_ratio + 0.16 * fuzzy
        compact_request = re.sub(r"\s+", "", request).casefold()
        if has_url and any(term in compact_request for term in ("連結", "網址", "網站", "url")):
            score += 0.18
        if is_code and any(
            term in compact_request
            for term in ("程式", "程式碼", "原始碼", "code", "arduino", "python")
        ):
            score += 0.18
        return min(1.0, score)

    @staticmethod
    def _looks_like_code(content: str) -> bool:
        lowered = content.casefold()
        marker_count = sum(marker in lowered for marker in _CONVERSATION_CODE_MARKERS)
        return marker_count >= 2 or bool(
            re.search(
                r"(?:#include\s*<|void\s+setup\s*\(|def\s+\w+\s*\(|```(?:arduino|python|cpp)?)",
                lowered,
            )
        )

    @staticmethod
    def _conversation_kind_allowed(kind: str, requested_kinds: set[str]) -> bool:
        if kind == "link":
            return "link" in requested_kinds or not requested_kinds
        if kind == "code":
            return "note" in requested_kinds or not requested_kinds
        return "note" in requested_kinds or not requested_kinds

    async def _answer_conversation_history(
        self,
        user_id: str,
        request: str,
        hits: list[dict[str, Any]],
        *,
        wants_delivery: bool,
        requested_kinds: set[str],
    ) -> bool:
        if not hits:
            return False
        top = hits[0]
        if len(hits) > 1:
            second = hits[1]
            if (
                float(top["score"]) - float(second["score"]) < 0.08
                and top.get("kind") == second.get("kind")
            ):
                choices = "、".join(
                    self._conversation_history_summary(item)
                    for item in hits[:3]
                )
                await self._respond(
                    user_id,
                    f"我找到幾段可能相關的歷史內容：{choices}。請補充一個關鍵字或檔名。",
                    intent="search",
                    action_status="clarifying",
                )
                return True
        kind = str(top.get("kind") or "note")
        content = str(top.get("content") or "").strip()
        urls = list(top.get("urls") or self._extract_urls(content))
        if kind == "link" and urls and (wants_delivery or "link" in requested_kinds):
            await self._push_card_or_texts(
                user_id, ["找到之前對話中的連結。", *urls[:3]], self._history_links_card(urls), None
            )
            self._record_assistant_response(
                user_id,
                "\n".join(["找到之前對話中的連結。", *urls[:3]]),
                intent="search",
                action_status="completed",
            )
            return True
        if kind == "code":
            chunks = split_text_chunks(content, size=1800, overlap=0, limit=8)
            if chunks:
                texts = ["找到之前對話中的程式內容：", *chunks]
                await self._push_text_sequence(user_id, texts)
                self._record_assistant_response(
                    user_id,
                    "\n\n".join(texts)[:7_800],
                    intent="search",
                    action_status="completed",
                )
                return True
        if urls and wants_delivery:
            await self._push_card_or_texts(user_id, urls[:3], self._history_links_card(urls), None)
            self._record_assistant_response(
                user_id,
                "\n".join(urls[:3]),
                intent="search",
                action_status="completed",
            )
            return True
        excerpt = self._short_user_summary(content, 900) or content[:900]
        card = None
        try:
            card = cards.note_found(
                text=excerpt, saved_on="", note_id=None,
                icon_base=self.settings.public_base_url, title="之前對話中的內容",
            )
        except Exception:
            LOGGER.warning("Could not build the past-conversation card", exc_info=True)
        await self._respond(
            user_id,
            f"找到之前對話中的相關內容：\n{excerpt}",
            intent="search",
            action_status="completed",
            card=card,
        )
        return True

    def _history_links_card(self, urls: list[str]) -> dict[str, Any] | None:
        """r123: links found in past conversation (not a saved note) as the
        link card: no #id and no 看摘要, up to three boxes."""

        try:
            return cards.link_found(
                url=urls[0], subject="", source="", saved_on="", note_id=None,
                icon_base=self.settings.public_base_url, title="之前對話中的連結",
                more_urls=urls[1:3],
            )
        except Exception:
            LOGGER.warning("Could not build the past-conversation link card", exc_info=True)
            return None

    @classmethod
    def _conversation_history_summary(cls, hit: dict[str, Any]) -> str:
        kind = str(hit.get("kind") or "note")
        if kind == "code":
            return "一段程式碼"
        if kind == "link":
            return cls._short_user_summary(str(hit.get("content") or "連結"), 48) or "一個連結"
        return cls._short_user_summary(str(hit.get("content") or "相關內容"), 48) or "一段文字"

    @staticmethod
    def _search_rewrite_needed(request: str) -> bool:
        """Whether a search request needs the remote rewrite model at all.

        Concrete searches such as「…」already contain the useful
        terms; rewriting them adds a remote round trip and can remove the
        exact brand/filename token. Only conversational references, transfer
        phrasing (r73) or too little searchable content need a rewrite."""

        compact = re.sub(r"\s+", "", request)
        concrete_query = clean_search_query(request).strip()
        return not (
            compact
            and not any(marker in compact for marker in _SEARCH_REWRITE_MARKERS)
            and not has_transfer_phrasing(compact)
            and len(re.sub(r"[^0-9A-Za-z\u3400-\u9fff]", "", concrete_query)) >= 3
        )

    async def _rewrite_search_query(
        self,
        user_id: str,
        query: str,
        request: str,
    ) -> str:
        if not hasattr(self.gemini, "rewrite_search_query"):
            return query
        if not self._search_rewrite_needed(request):
            return query
        compact = re.sub(r"\s+", "", request)
        has_reference_marker = any(
            marker in compact for marker in _SEARCH_REWRITE_MARKERS
        )
        if not has_reference_marker and has_transfer_phrasing(compact):
            # r98: with no reference to resolve, the rewrite only has to
            # drop the transfer wording (see below) -- done here, 2.5s
            # faster; anything the local strip is unsure of still goes out.
            stripped = self._strip_transfer_phrasing(request)
            if stripped:
                return stripped
        # r13 already established that generic operational words mixed into
        # a sentence dilute the real keyword's retrieval weight, e.g. a
        # trailing transfer verb alongside the real topic.
        # clean_search_query() only strips a leading search-command prefix,
        # not a trailing transfer verb, so a request naming a topic and
        # then asking to send it reaches here unchanged and, having no
        # pronoun/vague marker below, used to skip the rewrite entirely --
        # confirmed live 2026-09-03: the underlying search then ran on that
        # verb-diluted text and never retrieved the correct note as a
        # candidate at all (candidates were unrelated notes instead), while
        # the identical bare topic alone has repeatedly matched it
        # correctly. Transfer phrasing warrants the same rewrite treatment
        # as the existing markers, not just pronouns/vague references. (The
        # decision itself lives in _search_rewrite_needed() above.)
        # rewrite_search_prompt() explicitly tells the model to combine the
        # current message with recent conversation -- exactly what a
        # genuine pronoun ("\u90a3\u500b\u50b3\u7d66\u6211") needs to resolve what "that" is.
        # A transfer-phrasing-only trigger has no such gap to fill: the
        # message already names its own complete subject and only needs
        # the operational verb stripped. Confirmed live 2026-09-03, right
        # after the fix above started reliably triggering this rewrite:
        # during a single fast-moving test session with many unrelated
        # topics in recent history, the model followed its own "combine
        # with recent conversation" instruction too literally and merged
        # an unrelated earlier question into the rewritten query (a lunch
        # box photo question bled into a visa-number query), diluting it
        # worse than the original verb ever did. Withhold conversation
        # context when there is nothing in the current message that
        # actually needs it.
        context = self._conversation_context_text(user_id) if has_reference_marker else ""
        try:
            rewritten = await self.gemini.rewrite_search_query(request, context)
        except Exception:
            LOGGER.exception("Search query rewrite failed")
            return query
        return rewritten.query.strip() or query

    @staticmethod
    def _strip_transfer_phrasing(request: str) -> str:
        """The search subject once 「…」-style wording is removed (r98).

        「…」→「…」,「…」→「…」.
        Returns "" -- keep asking the rewrite model -- when no such wording
        frames the request, a demonstrative still needs the conversation,
        or too little is left."""

        text = re.sub(r"\s+", " ", request).strip()
        lead = _TRANSFER_LEAD_RE.match(text)
        if lead is not None:
            text = text[lead.end() :]
        else:
            tail = _TRANSFER_TAIL_RE.search(text)
            if tail is None:
                return ""
            text = _TRANSFER_OBJECT_LEAD_RE.sub("", text[: tail.start()], count=1)
        text = clean_search_query(text).strip(" ，,。.!！?？:：的")
        if (
            _DEMONSTRATIVE_RE.search(text)
            or has_transfer_phrasing(text)
            or len(re.sub(r"[^0-9A-Za-z\u3400-\u9fff]", "", text)) < 2
        ):
            return ""
        return text

    @staticmethod
    def _is_strong_local_hit(hit: Any) -> bool:
        if any(
            float(getattr(hit, field, 0.0)) > 0.0
            for field in ("stale_penalty", "conflict_penalty", "superseded_penalty")
        ):
            return False
        exact = float(getattr(hit, "exact_score", 0.0))
        return exact >= 1.0

    @staticmethod
    def _is_dominant_local_winner(hits: list[Any]) -> bool:
        """A ranked top hit so far ahead of the field that a single remote
        opinion should not be the only thing standing between it and the
        user. This is deliberately conservative: it requires no
        freshness/conflict/supersession penalty, a meaningful absolute
        `final_score` (not just relative dominance over weak candidates),
        the winner's own absolute relevance signal — rerank score, or
        lexical/semantic score when reranking did not run — clearing its own
        floor (final_score's relevance component is normalized against the
        other candidates in the same batch, so "highest of a weak field"
        alone is not evidence the winner actually matches the query), and,
        when a runner-up exists, a wide score gap over it.
        """
        if not hits:
            return False
        top = hits[0]
        if any(
            float(getattr(top, field, 0.0)) > 0.0
            for field in ("stale_penalty", "conflict_penalty", "superseded_penalty")
        ):
            return False
        top_score = getattr(top, "final_score", None)
        if top_score is None or top_score < DOMINANT_WINNER_SCORE_FLOOR:
            return False
        rerank_score = getattr(top, "rerank_score", None)
        if rerank_score is not None:
            if rerank_score < DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR:
                return False
        elif (
            float(getattr(top, "lexical_score", 0.0)) < DOMINANT_WINNER_ABSOLUTE_LEXICAL_FLOOR
            and float(getattr(top, "semantic_score", 0.0))
            < DOMINANT_WINNER_ABSOLUTE_SEMANTIC_FLOOR
        ):
            return False
        if len(hits) == 1:
            return True
        runner_up = hits[1]
        runner_up_rerank_score = getattr(runner_up, "rerank_score", None)
        if rerank_score is not None and runner_up_rerank_score is not None:
            # search.py's _apply_post_rerank_ranking only min-max normalizes
            # final_score's relevance component across the batch when a hit
            # actually has a rerank_score; when it doesn't, that component
            # falls back to a clamped hit.score instead, which isn't
            # batch-relative in the same way. So only this branch (both
            # winner and runner-up were actually reranked) needs the raw
            # rerank score for the margin check: with a small retained batch
            # (common here), a near coin-flip on the raw score — e.g. 0.51
            # vs 0.50 — used to get mapped to final_score≈1.0 vs ≈0.0 by
            # that normalization, making an effectively tied margin look
            # wide and skipping remote evidence review on weak evidence.
            # This is the same batch-relative-normalization bug r10 fixed
            # for the absolute floor check above, recurring here on the
            # margin check via a small-batch runner-up (r29).
            return float(rerank_score) >= DOMINANT_WINNER_RUNNER_UP_RATIO * max(
                float(runner_up_rerank_score), 0.01
            )
        runner_up_score = getattr(runner_up, "final_score", None) or 0.0
        return top_score >= DOMINANT_WINNER_RUNNER_UP_RATIO * max(runner_up_score, 0.01)

    @staticmethod
    def _filter_disambiguation_candidates(hits: list[Any]) -> list[Any]:
        """Narrow a disambiguation candidate list down to hits that are
        plausibly what the user meant, not just whatever individually
        cleared _select_relevant_search_hits's loose per-field floor.

        A real 2026-08-18 case: "…" surfaced five
        candidates in the disambiguation menu — two genuine flight-ticket
        screenshots (rerank_score 0.99/0.99) alongside an airplane-window
        scenery photo (0.51), a cat photo (0.13), and a boat photo (0.05).
        The reranker had already scored the two real matches far ahead of
        the rest; the menu just never consulted that signal and dumped
        every candidate that individually cleared the loose floor.
        Reuses DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR — the same absolute
        bar _is_dominant_local_winner already uses to decide whether a
        single winner's own rerank score counts as genuine evidence —
        applied per-candidate here instead of only to a lone top hit.
        Hits without a rerank_score (reranking did not run for this
        batch) are always kept: this only drops candidates the reranker
        itself already flagged as weak, never ones it never scored.

        Identical saved text can legitimately exist more than once (for
        example, a user may have sent the same application number repeatedly),
        but showing five indistinguishable copies does not help the user choose
        a result.  Collapse only candidates with the same normalized source
        text and the same media identity; this changes the menu, not the
        stored notes or the underlying search results.
        """
        filtered = [
            hit
            for hit in hits
            if getattr(hit, "rerank_score", None) is None
            or float(hit.rerank_score) >= DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR
        ]
        candidates = filtered if filtered else hits
        unique: list[Any] = []
        seen: set[tuple[str, str, str, str]] = set()
        for hit in candidates:
            note = hit.note
            source_text = next(
                (
                    str(note.get(field) or "").strip()
                    for field in ("original_text", "extracted_text", "summary")
                    if str(note.get(field) or "").strip()
                ),
                "",
            )
            normalized_source = re.sub(
                r"\s+",
                " ",
                unicodedata.normalize("NFKC", source_text),
            ).strip().casefold()
            media_id = str(note.get("telegram_file_id") or note.get("file_name") or "")
            kind = str(note.get("kind") or "").casefold()
            # Empty source text is not an identity: keep such candidates
            # visible rather than collapsing unrelated media placeholders.
            key = (kind, normalized_source, media_id, str(note.get("mime_type") or ""))
            if normalized_source and key in seen:
                continue
            if normalized_source:
                seen.add(key)
            unique.append(hit)
        return unique or candidates

    @classmethod
    def _grounded_search_excerpt(cls, hit: Any, *, raw_only: bool = False) -> str:
        """Return readable source text when generation cannot safely answer.

        Keep media captions unchanged. Text answers use original content or a
        retrieved passage, never a summary substituted for an available value.
        """
        note = hit.note
        original = str(note.get("original_text") or note.get("extracted_text") or "").strip()
        if original and (raw_only or cls._result_kind(note) is None):
            original = cls._without_repeated_lines(original)
            excerpt = str(getattr(hit, "excerpt", "") or "").strip()
            if len(original) > 220 and excerpt and excerpt != note.get("summary"):
                original = excerpt
            bounded = cls._cap_answer_length(original)
            if bounded.endswith("…") and not cls._answer_values_supported(bounded, [hit]):
                # Never turn a truncated identifier into a different usable value.
                bounded = re.sub(r"[+-]?[A-Za-z0-9]+(?:[-_./:][A-Za-z0-9]+)*…$", "…", bounded)
            return bounded
        return cls._deterministic_search_summary(hit)

    @staticmethod
    def _without_repeated_lines(text: str) -> str:
        """r99: a note extended by quote-replies (r66) can hold the same line
        several times; live 2026-09 a lookup answered 「…
」 three times over. Keep each line once, and drop a line
        of 8+ characters that another kept line already contains -- short
        lines such as list numbers are left alone."""

        lines = list(dict.fromkeys(line.strip() for line in text.splitlines() if line.strip()))
        kept = [
            line
            for line in lines
            if len(line) < 8 or not any(line != other and line in other for other in lines)
        ]
        return "\n".join(kept) if kept else text

    @staticmethod
    def _answer_value_tokens(text: str) -> set[str]:
        """Compare exact identifiers and numeric literals, not semantic truth.

        Normalize width, decimal formatting and date components, keeping signs
        and alphanumeric identifiers intact. This is deliberately not an
        entailment checker or an authorization to invent calculated values.
        """
        normalized = unicodedata.normalize("NFKC", text)
        normalized = re.sub(
            r"(?<![0-9,])\d{1,3}(?:,\d{3})+(?![0-9,])",
            lambda match: match.group().replace(",", ""), normalized,
        )
        values: set[str] = set()
        for token in re.findall(r"[+-]?(?:[A-Za-z0-9]+|\.\d+)(?:[-_./:][A-Za-z0-9]+)*", normalized):
            if not any(character.isdigit() for character in token):
                continue
            if re.search(r"[A-Za-z]", token):
                values.add(token)
                continue
            numbers = (
                [token] if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", token)
                else re.findall(r"\d+(?:\.\d+)?", token)
            )
            for number in numbers:
                if number.isdigit() and len(number) > 2 and number.startswith("0"):
                    values.add("code:" + number)
                    continue
                value = format(Decimal(number), "f")
                if "." in value:
                    value = value.rstrip("0").rstrip(".")
                values.add("0" if Decimal(number) == 0 else value)
        return values

    @classmethod
    def _answer_values_supported(cls, answer: str, hits: list[Any]) -> bool:
        supported: set[str] = set()
        for hit in hits:
            note = hit.note
            raw = "\n".join(
                str(note.get(field) or "") for field in ("original_text", "extracted_text")
            ).strip()
            # Generated summaries cannot corroborate a value missing in raw data.
            evidence = raw or str(getattr(hit, "excerpt", "") or note.get("summary") or "")
            supported.update(cls._answer_value_tokens(evidence))
            supported.update(cls._answer_value_tokens(str(note.get("file_name") or "")))
            # build_context explicitly presents the trusted creation timestamp.
            created_at = str(note.get("created_at") or "")
            try:
                created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except ValueError:
                pass
            else:
                supported.update(cls._answer_value_tokens(created_at))
                supported.update(str(part) for part in (
                    created.year, created.month, created.day,
                    created.hour, created.minute, created.second,
                ))
        return cls._answer_value_tokens(answer) <= supported

    @classmethod
    def _deterministic_search_summary(cls, hit: Any) -> str:
        note = hit.note
        summary = str(
            cls._note_answer_text(note)
            or note.get("file_name")
            or note.get("extracted_text")
            or "找到符合你描述的內容。"
        )
        return cls._short_user_summary(summary, 90) or "找到符合你描述的內容。"

    @staticmethod
    def _note_answer_text(note: dict[str, Any]) -> str:
        """The stored content itself when it is short enough to just show,
        falling back to its generated summary otherwise.

        A summary exists to compress a long document. For short content the
        user typed themselves it replaces the answer with a description of
        the answer: a real 2026-09-12 production case stored the application
        number "1234A5678", and asking for it returned that note's summary,
        "…" -- a sentence describing the code instead of
        the code. Anything that fits inside the reply cap is its own best
        answer, so prefer it; longer notes still answer from the summary.
        """

        original = str(note.get("original_text") or "").strip()
        if original and len(original) <= _SHORT_NOTE_ANSWER_LIMIT:
            return original
        return str(note.get("summary") or "").strip()

    @staticmethod
    def _select_relevant_search_hits(
        hits: list[Any],
        *,
        type_constrained: bool,
    ) -> list[Any]:
        if not hits:
            return []
        del type_constrained  # Type filters narrow the domain; they never lower evidence gates.
        selected: list[Any] = []
        for hit in hits:
            lexical = float(hit.lexical_score)
            semantic = float(hit.semantic_score)
            sources = set(getattr(hit, "retrieval_sources", ()) or ())
            referent_supported = "referent" in sources
            exact_supported = float(getattr(hit, "exact_score", 0.0)) > 0
            sparse_supported = "fts" in sources and lexical >= 0.10
            lexical_supported = lexical >= 0.25
            # Reranker scores are ordering signals and are not calibrated as an
            # absolute relevance probability.  SearchService has already
            # applied its dense candidate floor; the independent answerability
            # assessor is the authority that may reject a candidate.
            dense_supported = "dense" in sources and semantic >= 0.28
            legacy_dense_supported = not sources and semantic >= 0.36
            very_strong_dense = semantic >= 0.50
            if (
                referent_supported
                or exact_supported
                or sparse_supported
                or lexical_supported
                or dense_supported
                or legacy_dense_supported
                or very_strong_dense
            ):
                selected.append(hit)
        return selected[:8]

    @staticmethod
    def _deterministic_retrieval_fallback(hits: list[Any]) -> list[Any]:
        """Accept only one locally well-supported candidate when AI review is down."""
        if not hits:
            return []
        top = hits[0]
        lexical = float(getattr(top, "lexical_score", 0.0))
        semantic = float(getattr(top, "semantic_score", 0.0))
        exact = float(getattr(top, "exact_score", 0.0))
        sources = set(getattr(top, "retrieval_sources", ()) or ())
        strong = bool(
            exact >= 0.50
            or lexical >= 0.55
            or (
                lexical >= 0.35
                and ("fts" in sources or semantic >= 0.28)
            )
        )
        if not strong:
            return []
        if len(hits) > 1:
            second = hits[1]
            second_lexical = float(getattr(second, "lexical_score", 0.0))
            second_exact = float(getattr(second, "exact_score", 0.0))
            if (
                second_exact >= max(0.50, exact * 0.90)
                or (
                    second_lexical >= 0.35
                    and second_lexical >= lexical * 0.90
                )
            ):
                return []
        return [top]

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
        day = next(
            (
                (word, offset)
                for word, offset in (("大後天", 3), ("今天", 0), ("明天", 1), ("後天", 2))
                if word in text
            ),
            None,
        )
        if day is None:
            return None
        label, offset = day
        start = datetime.now(TAIPEI).replace(
            hour=0,
            minute=0,
            second=0,
            microsecond=0,
        ) + timedelta(days=offset)
        schedule_items: list[dict[str, Any]] = []
        if target_kind != "task":
            reminders = self.database.reminders_between(
                user_id,
                start,
                start + timedelta(days=1),
            )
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
                for item in self.database.temporal_items_between(
                    user_id,
                    start,
                    start + timedelta(days=1),
                )
            )
        schedule_items.sort(
            key=lambda item: str(
                item.get("due_at") or item.get("start_at") or start.isoformat()
            )
        )
        return label, schedule_items

    @staticmethod
    def _format_schedule_item(item: dict[str, Any]) -> str:
        content = str(item.get("content") or item.get("title") or "未命名事項")
        if bool(item.get("all_day")):
            return content
        due_at = item.get("due_at") or item.get("start_at")
        if due_at:
            return f"{format_due_at(str(due_at))}：{content}"
        return content

    def _record_retrieval(
        self,
        user_id: str,
        request: str,
        query: str,
        status: str,
        reason: str,
        candidates: list[Any],
        accepted: list[Any],
        *,
        sources: tuple[RetrievalSource, ...] = (),
    ) -> None:
        if not hasattr(self.database, "record_retrieval_run"):
            return
        accepted_ids = {int(hit.note["id"]) for hit in accepted}
        identity = getattr(self.gemini, "embedding_identity", None)
        provider: str | None = None
        model: str | None = None
        dimensions: int | None = None
        if isinstance(identity, tuple) and len(identity) == 3:
            provider, model, dimensions = identity
        # hit.note was already fetched, scoped to user_id, moments earlier
        # by the search pipeline itself — re-querying it here per candidate
        # purely to audit-log which ones still exist was a redundant N+1
        # round trip for an audit sink, not a user-facing decision (r30).
        candidate_rows: list[dict[str, Any]] = []
        for hit in candidates[:30]:
            note_id = int(hit.note["id"])
            candidate_rows.append(
                {
                    "note_id": note_id,
                    "lexical_score": float(hit.lexical_score),
                    "semantic_score": float(hit.semantic_score),
                    "rrf_score": float(hit.retrieval_score),
                    "rerank_score": (
                        None
                        if hit.rerank_score is None
                        else float(hit.rerank_score)
                    ),
                    "freshness_bonus": float(hit.freshness_bonus),
                    "importance_bonus": float(hit.importance_bonus),
                    "temporal_match_bonus": float(hit.temporal_match_bonus),
                    "stale_penalty": float(hit.stale_penalty),
                    "conflict_penalty": float(hit.conflict_penalty),
                    "superseded_penalty": float(hit.superseded_penalty),
                    "final_score": (
                        None if hit.final_score is None else float(hit.final_score)
                    ),
                    "source_kind": self._result_kind(hit.note) or "note",
                    "decision": (
                        "accepted" if note_id in accepted_ids else "rejected"
                    ),
                }
            )
        try:
            self.database.record_retrieval_run(
                user_id=user_id,
                query=query or request,
                original_query=request,
                rewritten_query=query if query != request else None,
                source_kinds=[source.value for source in sources],
                embedding_provider=provider,
                embedding_model=model,
                embedding_dimensions=dimensions,
                index_version=SEARCH_INDEX_VERSION,
                outcome=status,
                reason=reason,
                candidates=candidate_rows,
            )
        except Exception:
            LOGGER.exception("Could not record retrieval audit")

    @staticmethod
    def _unmatched_text_is_content_to_save(text: str) -> bool:
        """Decide whether a search that found nothing should instead store
        the message as a new note.

        This notebook's documented default for a plain statement is to save
        it, but a message with no verb at all (a bare code, a topic label)
        is routed to search first by DialoguePolicy's implicit-query rule
        (r69), which only makes sense when the thing is already stored. A
        real 2026-09-12 production case showed the other half of that rule
        was missing: a user recording an application number sent
        "1234A5678", then its label, then repeated both several times --
        every message was classified as a search, found nothing, and got
        the same dead-end "not enough saved data" reply. Seven messages,
        zero notes created. Searching first still disambiguates the two
        readings (an already-stored topic answers; a genuinely new value
        does not), so the fix is to stop dead-ending when the search comes
        back empty and the message never asked for anything.

        Anything carrying request vocabulary -- a question form, explicit
        search/delivery/destructive wording, or transfer phrasing -- is a
        real request whose "not found" answer is the correct one, and is
        excluded here.
        """

        if not re.sub(r"\s+", "", text):
            return False
        return not (
            DialoguePolicy.is_information_question(text)
            or DialoguePolicy.looks_like_a_different_command(text)
            or has_explicit_search_intent(text)
            or has_transfer_phrasing(text)
        )

    async def _save_instead_of_reporting_nothing(
        self,
        user_id: str,
        text: str,
        save_fallback: Callable[[], Coroutine[Any, Any, None]] | None,
    ) -> bool:
        """Store an unmatched plain message instead of replying that
        nothing was found. Returns True when it handled the reply."""

        if save_fallback is None or not self._unmatched_text_is_content_to_save(text):
            return False
        # The search is over and produced nothing, so leaving it active
        # would make the next message look like a refinement of a search
        # that no longer exists.
        self._clear_active_search(user_id)
        labelled_note_id = self._bare_value_note_awaiting_a_label(user_id)
        if labelled_note_id is not None and await self._append_to_referenced_note(
            user_id, labelled_note_id, text
        ):
            return True
        await save_fallback()
        return True

    def _bare_value_note_awaiting_a_label(self, user_id: str) -> int | None:
        """Return the just-saved note that this message is most likely
        labelling, rather than a second unrelated record.

        A note whose whole content is a bare value -- an application
        number, a serial, a code, with no words around it -- cannot be
        found by describing it later, because it contains nothing to
        describe. Real 2026-09-12 production case: "1234A5678" was saved
        on its own, then "…" (what that number IS)
        arrived as the very next message and became a second, disconnected
        note; asking for the label afterwards returned only the label
        back, never the number, because the two halves had never lived in
        the same note. The model gave no continuation signal for any of
        it (every proposal was clarify/new_command), so this keys off the
        stored note itself instead.

        Deliberately narrow: it triggers only when the referenced note is
        a bare value like that. Two ordinary statements saved back to back
        ("…", then "…") are each findable on their own and must
        stay separate notes.
        """

        referent = self._current_referent(user_id) or {}
        note_id = referent.get("note_id")
        if note_id is None:
            return None
        note = self.database.get_note_for_user(int(note_id), user_id)
        if note is None or str(note.get("kind") or "") != "text":
            return None
        if not _BARE_VALUE_RE.fullmatch(str(note.get("original_text") or "").strip()):
            return None
        return int(note_id)

    async def _unavailable_reply(
        self,
        user_id: str,
        request: str,
        reason: str = "",
        *,
        kind: str = "",
    ) -> str:
        """r98: a fixed reply instead of a remote explanation. Live history:
        the remote wording was near-constant (「…
」), sometimes leaked internal terms (「…」「…」),
        and cost up to 1.6s on the slowest path (27-34s not-found searches)."""

        del user_id, reason
        return self._not_found_reply(request, kind)

    @classmethod
    def _not_found_reply(cls, request: str, kind: str = "") -> str:
        subject = re.sub(r"\s+", " ", request).strip()
        deleting = subject.startswith(("取消", "刪除"))
        if deleting:
            subject = subject[2:].strip()
        subject = cls._strip_transfer_phrasing(subject) or subject
        kinds = cls._requested_result_kinds(subject)
        named = next(iter(kinds)) if len(kinds) == 1 else kind
        noun = {"image": "照片", "file": "檔案", "link": "連結"}.get(named, "記事")
        subject = _NOT_FOUND_NOUN_TAIL_RE.sub("", subject).strip(" ，,。的")
        if len(subject) > 20:
            subject = subject[:19] + "…"
        if deleting:
            return f"找不到要刪除的「{subject}」。" if subject else "找不到要刪除的內容。"
        head = f"找不到符合「{subject}」的{noun}。" if subject else f"找不到符合的{noun}。"
        tips = "\n".join(f"・{tip}" for tip in _NOT_FOUND_TIPS[noun])
        return f"{head}\n可以換個說法再找，例如：\n{tips}"

    async def _send_search_result(
        self,
        user_id: str,
        hits: list[Any],
        answer: str,
        request: str,
        *,
        direct_delivery: bool = True,
    ) -> tuple[Literal["sent", "unavailable"], str]:
        requested_kinds = self._requested_result_kinds(request)
        for hit in hits:
            note = hit.note
            kind = self._result_kind(note)
            if kind is None or (requested_kinds and kind not in requested_kinds):
                continue
            delivered = await self._deliver_one_search_result(
                user_id,
                note,
                kind,
                answer,
                request,
                direct_delivery=direct_delivery,
            )
            if delivered is None:
                continue
            return "sent", delivered
        return "unavailable", "找到符合的內容，但原檔目前無法傳送。"

    async def _deliver_one_search_result(
        self,
        user_id: str,
        note: dict[str, Any],
        kind: str,
        answer: str,
        request: str,
        *,
        direct_delivery: bool,
    ) -> str | None:
        """Deliver a single search-result candidate.

        Returns the introduction text actually shown to the user (empty
        only when direct_delivery is used for an image, since the image
        itself is a visible response on its own), or None if this
        candidate has nothing deliverable and should be skipped without
        counting as sent.
        """

        introduction = ""
        if not direct_delivery:
            source_summary = str(note.get("summary") or answer)
            summary = self._short_user_summary(source_summary, 52)
            if not summary:
                summary = "找到符合描述的內容。"
            marker = {
                "image": "這是找到的圖片。",
                "file": "這是找到的檔案。",
                "link": "這是找到的連結。",
            }[kind]
            introduction = f"{summary}\n{marker}"
        elif kind != "image":
            # direct_delivery is only used right after the user already
            # read this candidate's own description in a disambiguation
            # list (see _deliver_one_candidate), so repeating it here
            # would be redundant -- but a real production case showed a
            # bare URL with no words at all is easy to miss as an actual
            # answer: a user picked a file candidate by number and, on
            # seeing only a raw download link with no surrounding text,
            # picked again (twice more) as if nothing had happened. An
            # image is unambiguous on its own (a real photo appears in
            # the chat); a file/link is just text, so it needs its own
            # short acknowledgment.
            introduction = "已找到原始內容。"
        if kind == "link":
            urls = self._extract_urls(
                "\n".join(
                    str(note.get(field) or "")
                    for field in ("original_text", "extracted_text", "summary")
                )
            )
            if not urls:
                return None
            self._remember_artifact(
                user_id,
                int(note["id"]),
                kind,
                query=request,
            )
            texts = [introduction, urls[0]] if introduction else [urls[0]]
            await self._push_card_or_texts(
                user_id, texts, self._original_card(note, "link", url=urls[0]), int(note["id"])
            )
            return introduction
        if not self.settings.public_base_url or not note.get("telegram_file_id"):
            return None
        self._remember_artifact(
            user_id,
            int(note["id"]),
            kind,
            query=request,
        )
        token = self.signer.create(note["id"], user_id)
        self._prefetch_download(int(note["id"]), str(note["telegram_file_id"]))
        original_url = f"{self.settings.public_base_url}/download/{token}"
        if kind == "image":
            preview_url = f"{self.settings.public_base_url}/preview/{token}"
            await self._send_image_response(
                user_id,
                original_url,
                preview_url,
                introduction,
            )
        else:
            texts = [introduction, original_url] if introduction else [original_url]
            await self._push_card_or_texts(
                user_id, texts, self._original_card(note, "file", url=original_url), int(note["id"])
            )
        return introduction

    def _prefetch_download(self, note_id: int, file_id: str) -> None:
        """Start downloading a just-delivered file onto local disk in the
        background, without waiting for it.

        The user is very likely to open the link within the next few
        minutes, so warming the local download cache right when the link is
        sent lets /download serve it instantly instead of re-fetching from
        Telegram on click. This is fire-and-forget: it must never delay or
        fail the reply that is already being sent.
        """

        if self.download_cache is None:
            return
        task = asyncio.create_task(
            self._prefetch_download_async(note_id, file_id),
            name=f"download-prefetch-{note_id}",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _prefetch_download_async(self, note_id: int, file_id: str) -> None:
        if self.download_cache is None:
            return
        try:
            content, _name = await self.telegram.get_file_bytes(file_id)
            await asyncio.to_thread(self.download_cache.write, note_id, content)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.info(
                "Download prefetch failed for note %s; /download will fetch on demand",
                note_id,
                exc_info=True,
            )

    @staticmethod
    def _parse_candidate_choice(text: str, candidate_count: int) -> int | None:
        """Parse a reply to a numbered disambiguation question.

        Returns a 1-based index into the candidate list, or ``None`` when
        the text is not a bare numeric pick (including a genuine arithmetic
        expression like "5+3", which is left for ``_calculate_expression``
        to handle as before).
        """

        match = _CANDIDATE_CHOICE_RE.fullmatch(re.sub(r"\s+", "", text))
        if match is None:
            return None
        index = int(match.group(1))
        if 1 <= index <= candidate_count:
            return index
        return None

    async def _deliver_one_candidate(
        self,
        user_id: str,
        note_id: int,
        request: str,
        *,
        clear_active_search: bool = True,
    ) -> bool:
        """Send the picked candidate from a disambiguation question.

        Only called from the narrow "ambiguous" active-search follow-up path,
        where the candidate list was already vetted by the normal retrieval
        relevance gates before it was ever shown to the user. Pass
        ``clear_active_search=False`` when more than one candidate is still
        on offer, so the question stays open for a later reply to pick
        another one from the same list.
        """

        note = self.database.get_note_for_user(note_id, user_id)
        if note is None:
            return False
        status, delivered_text = await self._send_search_result(
            user_id, [SimpleNamespace(note=note)], "", request, direct_delivery=True
        )
        if status == "sent":
            if clear_active_search:
                self._clear_active_search(user_id)
            if delivered_text:
                self._record_assistant_response(
                    user_id,
                    delivered_text,
                    intent="search",
                    action_status="completed",
                )
            return True
        return False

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
                    await self.line.reply_texts(
                        reply_token,
                        texts,
                        mentions=mentions if target.startswith(("C", "R")) else None,
                    )
                    return
                except Exception:
                    LOGGER.warning(
                        "LINE multi-message reply failed; falling back to push",
                        exc_info=True,
                    )
            if hasattr(self.line, "push_texts"):
                try:
                    await self.line.push_texts(
                        target,
                        texts,
                        retry_key=effective_retry_key,
                    )
                except TypeError as error:
                    if "retry_key" not in str(error):
                        raise
                    await self.line.push_texts(target, texts)
                return
            for text in texts:
                await self.line.push_text(target, text)

    async def _send_image_response(
        self,
        user_id: str,
        original_url: str,
        preview_url: str,
        caption: str,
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
            if reply_token and hasattr(self.line, "reply_image"):
                try:
                    await self.line.reply_image(
                        reply_token,
                        original_url,
                        preview_url,
                        caption,
                        mentions if target.startswith(("C", "R")) else None,
                    )
                    return
                except Exception:
                    LOGGER.warning(
                        "LINE image reply failed; falling back to push",
                        exc_info=True,
                    )
            try:
                await self.line.push_image(
                    target,
                    original_url,
                    preview_url,
                    caption,
                    retry_key=effective_retry_key,
                )
            except TypeError as error:
                if "retry_key" not in str(error):
                    raise
                await self.line.push_image(target, original_url, preview_url, caption)

    @staticmethod
    def _reranker_standout(hits: list[Any]) -> Any | None:
        """The one candidate the reranker singled out although none cleared
        DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR (see RERANKER_STANDOUT_*). Every
        candidate must be scored: a missing score is no evidence."""

        scores = [getattr(hit, "rerank_score", None) for hit in hits]
        if len(hits) < 2 or any(score is None for score in scores):
            return None
        ranked = sorted(
            range(len(hits)), key=lambda index: float(scores[index]), reverse=True
        )
        top = float(scores[ranked[0]])
        runner_up = float(scores[ranked[1]])
        if (
            top >= DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR
            or top < RERANKER_STANDOUT_MIN_SCORE
            or top < RERANKER_STANDOUT_RATIO * runner_up
        ):
            return None
        return hits[ranked[0]]

    @staticmethod
    def _search_subject_terms(text: str) -> tuple[set[str], str]:
        cleaned = _SEARCH_SUBJECT_FILLER_RE.sub(" ", text.lower())
        terms: set[str] = set()
        for token in _SEARCH_SUBJECT_TOKEN_RE.findall(cleaned):
            if token.isascii():
                if len(token) >= 2:
                    terms.add(token)
            elif len(token) == 1:
                terms.add(token)
            else:
                terms.update(token[index : index + 2] for index in range(len(token) - 1))
        return terms, cleaned

    @classmethod
    def _lookup_moves_on_from(
        cls, active_search: dict[str, Any], text: str, note_id: int
    ) -> bool:
        """Whether an exact lookup plainly starts a new subject instead of
        answering the open search: it names a note the search never offered
        and shares no subject term with it (「…」after a
        「…」menu). Anything else may be a refinement and keeps
        the normal path, which merges it into the open search."""

        offered = {int(item) for item in active_search.get("candidate_note_ids") or []}
        if int(note_id) in offered:
            return False
        previous = str(active_search.get("query") or active_search.get("request") or "")
        previous_terms, previous_text = cls._search_subject_terms(previous)
        terms, cleaned = cls._search_subject_terms(text)
        return not (
            any(term in cleaned for term in previous_terms)
            or any(term in previous_text for term in terms)
        )

    @classmethod
    def _strong_local_media_hits(cls, request: str, hits: list[Any]) -> list[Any]:
        """Candidates the local reranker itself scored as clear matches for a
        request that names a media type (照片／連結／檔案…).

        Live 2026-09-23 (and the same query on 09-08):「…」found
        four sea photos at rerank 0.98/0.95/0.95/0.57, yet assess_retrieval
        answered no_match, and the r81 save fallback then stored the query
        itself as a new note after a 46s detour. A request that names a
        media type is asking for that artifact, and a rerank score at or
        above DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR on an artifact of that
        type is direct evidence -- enough to list the candidates instead of
        trusting a flaky rejection. Text lookups, unscored or weak
        candidates and candidates of another kind are left to the review;
        the caller also leaves a lone strong candidate to it."""

        named_kinds = cls._requested_result_kinds(request)
        if not named_kinds:
            return []
        return [
            hit
            for hit in hits
            if getattr(hit, "rerank_score", None) is not None
            and float(hit.rerank_score) >= DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR
            and cls._result_kind(hit.note) in named_kinds
        ]

    @classmethod
    def _result_kind(cls, note: dict[str, Any]) -> Literal["image", "file", "link"] | None:
        if str(note.get("mime_type") or "").startswith("image/"):
            return "image"
        if note.get("telegram_file_id"):
            return "file"
        if str(note.get("kind") or "").casefold() == "link":
            return "link"
        if cls._extract_urls(
            "\n".join(
                str(note.get(field) or "")
                for field in ("original_text", "extracted_text", "summary")
            )
        ):
            return "link"
        return None

    @staticmethod
    def _requested_result_kinds(
        text: str,
    ) -> set[Literal["image", "file", "link"]]:
        normalized = text.lower()
        kinds: set[Literal["image", "file", "link"]] = set()
        if any(
            term in normalized
            # r113: 「…」「…」 name a photo too (evaluation: 「…
            # 」 was answered with a description instead of the photo).
            for term in (
                "圖片", "照片", "相片", "圖檔", "影像", "張圖", "截圖", "螢幕擷取", "畫面",
                "screenshot",
            )
        ):
            kinds.add("image")
        if any(
            term in normalized
            for term in (
                "檔案",
                "文件",
                "文檔",
                "pdf",
                "原檔",
                "附件",
                "資料",
                "表格",
                "表單",
                "申請表",
                "下載",
            )
        ):
            kinds.add("file")
        if any(term in normalized for term in ("連結", "網址", "網站", "網頁", "url")):
            kinds.add("link")
        return kinds

    async def _propose_cancel(self, user_id: str, query: str) -> None:
        if any(
            term in query
            for term in (
                "剛才",
                "剛剛",
                "前面",
                "那個",
                "這個",
                "那張",
                "這張",
                "那份",
                "這份",
                "它",
            )
        ):
            context = self._current_referent(user_id) or {}
            note_ids = list(context.get("note_ids") or [])
            if context.get("note_id") is not None:
                note_ids = [int(context["note_id"])]
            if len(note_ids) == 1:
                await self._ask_to_delete(user_id, int(note_ids[0]))
                return
        query = await self._rewrite_search_query(user_id, query, f"刪除{query}")
        hits = await self.search.search(user_id, query)
        hits = [hit for hit in hits if self._is_relevant_cancel_hit(query, hit)]
        if not hits:
            await self._respond(
                user_id,
                await self._unavailable_reply(user_id, f"取消{query}"),
                intent="cancel_item",
                action_status="unavailable",
            )
            return
        if len(hits) > 1 and hits[0].score - hits[1].score < 0.08:
            first = self._short_user_summary(
                str(hits[0].note.get("summary") or hits[0].note.get("original_text") or "第一項"),
                28,
            )
            second = self._short_user_summary(
                str(hits[1].note.get("summary") or hits[1].note.get("original_text") or "第二項"),
                28,
            )
            await self._respond(
                user_id,
                f"我找到兩項相近內容：{first}、{second}。請多說一個特徵。",
                intent="cancel_item",
                action_status="clarifying",
            )
            return
        note = hits[0].note
        await self._ask_to_delete(user_id, int(note["id"]))

    @staticmethod
    def _is_relevant_cancel_hit(query: str, hit: Any) -> bool:
        """Use a stricter gate for destructive actions than read-only search."""
        normalized_query = re.sub(r"\s+", "", query).lower()
        note = hit.note
        searchable = "\n".join(
            str(note.get(field) or "")
            for field in (
                "original_text",
                "extracted_text",
                "summary",
                "tags_json",
                "file_name",
            )
        )
        normalized_searchable = re.sub(r"\s+", "", searchable).lower()
        direct_match = bool(
            normalized_query
            and normalized_query not in {"剛才的內容", "這個", "那個"}
            and normalized_query in normalized_searchable
        )
        return (
            direct_match
            or float(hit.lexical_score) >= 0.5
            or (
                float(hit.lexical_score) >= 0.25
                and float(hit.semantic_score) >= 0.35
            )
            or float(hit.semantic_score) >= 0.62
        )

    async def _ask_to_delete(self, user_id: str, note_id: int) -> None:
        """Name the note an inferred deletion would remove and wait for 「…」.

        Live 2026-09-29: a quote-reply 「…」 meant for a reminder
        confirmation found no reminder in context, fell back to 「…」
        and deleted the note the user had just looked up (#142), with no
        question. Deleting from a guessed target -- the last artifact or the
        top search hit -- now asks first. Explicit commands (/刪除 N,
        確認取消 #N) still delete directly."""

        note = self.database.get_note_for_user(note_id, user_id)
        if note is None:
            await self._respond(
                user_id,
                "找不到要取消的內容。",
                intent="cancel_item",
                action_status="unavailable",
            )
            return
        self.database.set_pending_cancel(user_id, note_id)
        label = self._candidate_label(note)
        if label == "符合條件的內容":
            label = (
                self._short_user_summary(str(note.get("original_text") or ""), 34)
                or "這項內容"
            )
        await self._respond(
            user_id,
            f"要刪除「{label}」嗎？回覆「確定」才會刪除，回覆「不要」會保留。",
            intent="cancel_item",
            action_status="clarifying",
            card=self._delete_card(note, label),
        )

    async def _delete_confirmed(self, user_id: str, note_id: int) -> None:
        note = self.database.get_note_for_user(note_id, user_id)
        if not note:
            self.database.clear_pending_cancel(user_id)
            await self._respond(
                user_id,
                "找不到要取消的內容。",
                intent="cancel_item",
                action_status="unavailable",
            )
            return
        if not self._soft_delete_note(note_id, user_id):
            await self._respond(
                user_id,
                "這項內容已經刪除或不存在。",
                intent="cancel_item",
                action_status="unavailable",
            )
            return
        self.database.clear_pending_cancel(user_id)
        await self._respond(
            user_id,
            "已取消並刪除這項內容。",
            intent="cancel_item",
            action_status="completed",
            card=self._action_card(
                "deleted",
                label=self._candidate_label(note),
                kind=CARD_KIND_LABELS.get(str(note.get("kind") or ""), "記事"),
                saved_on=self._saved_on(note).strip("（）"),
                note_id=note_id,
            ),
        )
        await self._delete_telegram_original(
            note.get("telegram_message_id"),
            note_id,
        )

    async def _handle_card_command(self, user_id: str, verb: str, note_id: int) -> None:
        """r104: the commands the card buttons send. Each names its note by
        number, and every path below looks the note up in this chat only,
        so a number from someone else's card finds nothing."""

        if verb == "刪除這筆":
            await self._ask_to_delete(user_id, note_id)
        elif verb == "確定刪除":
            self.database.clear_pending_cancel(user_id)
            await self._delete_confirmed(user_id, note_id)
        elif verb == "保留":
            await self._keep_note(user_id, note_id)
        elif verb == "取消提醒":
            await self._cancel_reminder_by_id(user_id, note_id)
        elif verb == "傳原檔":
            await self._show_original(user_id, f"/原文 {note_id}")
        else:
            await self._link_summary(user_id, note_id)

    async def _keep_note(self, user_id: str, note_id: int) -> None:
        # Only the question about this note ends: an older card's 保留 must
        # not cancel a newer, different delete question.
        pending = self.database.get_pending_cancel(
            user_id, max_age_minutes=DELETE_CONFIRMATION_MINUTES
        )
        if pending is not None and int(pending["note_id"]) == note_id:
            self.database.clear_pending_cancel(user_id)
        note = self.database.get_note_for_user(note_id, user_id)
        await self._respond(
            user_id,
            "好，這項內容會保留。",
            intent="cancel_item",
            action_status="cancelled",
            card=(
                self._action_card("kept", label=self._candidate_label(note), note_id=note_id)
                if note
                else None
            ),
        )

    async def _link_summary(self, user_id: str, note_id: int) -> None:
        """r104 「…」: the page summary that r100 fills in after the
        save reply. LINE cannot edit the card already sent, so the summary
        comes as its own card when asked for."""

        note = self.database.get_note_for_user(note_id, user_id)
        urls = self._extract_urls(str((note or {}).get("original_text") or ""))
        if note is None or not urls:
            await self._respond(
                user_id,
                "找不到這個連結，可能已經刪除了。",
                intent="search",
                action_status="unavailable",
            )
            return
        if not str(note.get("extracted_text") or "").strip():
            if self._saved_minutes_ago(note) < LINK_SUMMARY_WAIT_MINUTES:
                reply = "還在整理這個連結，大約半分鐘後再按一次「看摘要」。"
            else:
                reply = "這個連結的內容讀不到，只保存了網址和你的備註。"
            await self._respond(
                user_id, reply, intent="search", action_status="unavailable"
            )
            return
        summary = str(note.get("summary") or "").strip() or "這個連結沒有可以整理的內容。"
        card = None
        try:
            card = cards.link_summary(
                summary=summary,
                url=urls[0],
                saved_on=self._saved_on(note).strip("（）"),
                note_id=note_id,
                icon_base=self.settings.public_base_url,
            )
        except Exception:
            LOGGER.warning("Could not build the summary card; sending the text", exc_info=True)
        await self._respond(
            user_id,
            f"連結摘要 #{note_id}\n{summary}\n{urls[0]}",
            intent="search",
            action_status="completed",
            note_id=note_id,
            card=card,
        )

    async def _fetch_pages(self, urls: list[str]) -> list[WebPageContent]:
        async with call_timing.timed("web_scrape", "firecrawl"):
            return list(await asyncio.gather(*(self.web.scrape(url) for url in urls[:3])))

    async def _early_link_subjects(
        self, urls: list[str], pages_task: asyncio.Task[list[WebPageContent]] | None
    ) -> dict[str, tuple[str, str]]:
        """r110: the links' subjects if their pages arrive within
        LINK_SUBJECT_WAIT_SECONDS; nothing (the card shows addresses) when
        they are slower or failed. The fetch itself is never cancelled."""

        if pages_task is None:
            return {}
        done, _ = await asyncio.wait({pages_task}, timeout=LINK_SUBJECT_WAIT_SECONDS)
        if not done or pages_task.cancelled() or pages_task.exception() is not None:
            return {}
        return self._page_subjects(urls, pages_task.result())

    @staticmethod
    def _page_subjects(
        urls: list[str], pages: list[WebPageContent]
    ) -> dict[str, tuple[str, str]]:
        subjects = {}
        for url, page in zip(urls[:3], pages, strict=False):
            subject = cards.link_subject(url, page.title, page.description)
            if subject[0]:
                subjects[url] = subject
        return subjects

    @staticmethod
    def _stored_link_subjects(note: dict[str, Any], urls: list[str]) -> dict[str, tuple[str, str]]:
        """r110: the subjects of a link note saved earlier, from the page
        sections _format_web_pages() stored (網址／標題／頁面描述), in order."""

        stored = str(note.get("extracted_text") or "")
        sections = re.split(r"(?m)^網址：", stored)[1:]
        subjects = {}
        for url, section in zip(urls[:3], sections, strict=False):
            head = section.split("\n主要內容：", 1)[0]
            title = re.search(r"(?m)^標題：(.*)$", head)
            description = re.search(r"(?m)^頁面描述：(.*)$", head)
            subject = cards.link_subject(
                url, title.group(1) if title else "", description.group(1) if description else ""
            )
            if subject[0]:
                subjects[url] = subject
        return subjects

    def _save_card(
        self,
        note: dict[str, Any],
        text: str,
        urls: list[str],
        subjects: dict[str, tuple[str, str]] | None = None,
    ) -> dict[str, Any] | None:
        """r104: the card for a text or link save; None sends the text alone."""

        try:
            common: dict[str, Any] = {
                "note_id": int(note["id"]),
                "saved_at": self._saved_at(note),
                "icon_base": self.settings.public_base_url,
            }
            if urls:
                return cards.link_saved(
                    urls=urls, remark=self._text_without_urls(text), subjects=subjects,
                    **common,
                )
            return cards.note_saved(text=text, **common)
        except Exception:
            LOGGER.warning("Could not build the save card; sending the text", exc_info=True)
            return None

    def _delete_card(self, note: dict[str, Any], label: str) -> dict[str, Any] | None:
        try:
            return cards.delete_confirm(
                label=label,
                kind=CARD_KIND_LABELS.get(str(note.get("kind") or ""), "記事"),
                saved_on=self._saved_on(note).strip("（）"),
                note_id=int(note["id"]),
                icon_base=self.settings.public_base_url,
            )
        except Exception:
            LOGGER.warning("Could not build the delete card; sending the text", exc_info=True)
            return None

    @staticmethod
    def _saved_at(note: dict[str, Any]) -> str:
        """「…」 -- when a note was saved, Taipei time (r104 cards)."""

        try:
            saved = datetime.fromisoformat(str(note.get("created_at") or ""))
        except ValueError:
            return ""
        if saved.tzinfo is None:
            return ""
        local = saved.astimezone(TAIPEI)
        return f"{local.month}/{local.day} {local:%H:%M}"

    @staticmethod
    def _saved_minutes_ago(note: dict[str, Any]) -> float:
        try:
            saved = datetime.fromisoformat(str(note.get("created_at") or ""))
        except ValueError:
            return math.inf
        if saved.tzinfo is None:
            return math.inf
        return (datetime.now(TAIPEI) - saved).total_seconds() / 60

    @staticmethod
    def _repeat_label(reminder: dict[str, Any] | None) -> str:
        """「…」 for a repeating reminder, "" for a one-off (r115)."""

        rule = reminder_repeat(reminder)
        return rule.label() if rule else ""

    @classmethod
    def _series_note(cls, reminder: dict[str, Any]) -> str:
        """「…」 after a listed reminder that repeats."""

        label = cls._repeat_label(reminder)
        return f"（{label}）" if label else ""

    def _cancelled_card(self, reminder: dict[str, Any]) -> dict[str, Any] | None:
        return self._action_card(
            "reminder_cancelled",
            content=reminder_wording(str(reminder.get("content") or "")),
            repeat=self._repeat_label(reminder),
            reminder_id=int(reminder["id"]),
            due=self._cancelled_due_label(reminder),
        )

    @classmethod
    def _cancelled_due_label(cls, reminder: dict[str, Any]) -> str:
        """r135: when the cancelled reminder was for -- which one it was."""

        if cls._repeat_label(reminder) or not reminder.get("due_at"):
            return ""
        try:
            return format_due_at(reminder["due_at"])
        except (TypeError, ValueError):
            return ""

    def _action_card(self, builder: str, /, **fields: Any) -> dict[str, Any] | None:
        """r122: what an action did, as its card (cards.deleted / kept /
        reminder_cancelled); None sends the text."""

        try:
            return getattr(cards, builder)(icon_base=self.settings.public_base_url, **fields)
        except Exception:
            LOGGER.warning("Could not build the %s card; sending the text", builder,
                           exc_info=True)
            return None

    @classmethod
    def _cancelled_text(cls, reminder: dict[str, Any]) -> str:
        what = reminder_wording(str(reminder.get("content") or ""))
        if cls._repeat_label(reminder):
            return f"已停止重複提醒：{what}{cls._series_note(reminder)}。"
        due = cls._cancelled_due_label(reminder)
        return f"好，已取消{due}的{what}提醒。" if due else f"已取消提醒：{what}。"

    def _reminder_list_card(
        self, reminders: list[dict[str, Any]], **titles: Any
    ) -> dict[str, Any] | None:
        """r121: 「…」 as a card. r122: also 「…」 (whose items
        may be tasks: a title, possibly all day) and the empty list."""

        try:
            items = []
            for item in reminders:
                when = item.get("due_at") or item.get("start_at")
                items.append(
                    {
                        "when": "全天" if item.get("all_day") or not when else format_due_at(when),
                        "content": str(item.get("content") or item.get("title") or ""),
                        "repeat": self._repeat_label(item),
                        "id": int(item["id"]) if item.get("id") is not None else "",
                    }
                )
            return cards.reminder_list(
                items=items, icon_base=self.settings.public_base_url, **titles
            )
        except Exception:
            LOGGER.warning("Could not build the reminder list card; sending the text",
                           exc_info=True)
            return None

    async def _repeat_reminder(
        self, user_id: str, message: dict[str, Any], text: str, request: RepeatRequest
    ) -> None:
        """r115: set a repeating reminder; one row is the whole series (see
        app/reminder_repeat.py). r116: a request missing only its time or
        what to remind is kept as a task, so the next message (「…」,
        「…」) completes it, as for a one-off."""

        if request.missing == "unsupported":
            reply = (
                "重複提醒目前可以設定每天、平日、週末、每週幾和每月幾號，例如：\n"
                "・每天早上8點提醒我吃藥\n・每週一三五晚上8點提醒我去健身房"
            )
            await self._respond(
                user_id, reply, intent="create_reminder", action_status="unavailable"
            )
            return
        days = request.rule or request.draft
        if request.missing == "day" or days is None:
            which = "每月幾號" if "月" in request.days_label else "每週幾"
            reply = (
                f"要{which}提醒你呢？例如：\n"
                "・每週一晚上9點提醒我倒垃圾\n・每月5號早上9點提醒我繳房租"
            )
            await self._respond(
                user_id, reply, intent="create_reminder", action_status="clarifying"
            )
            return
        person = self._current_person_target()
        person_name = str((person or {}).get("display_name") or "").strip()
        slots = {
            "content": normalize_reminder_content(
                remove_person_from_text(request.content, person_name)
            ),
            "original_text": text,
            "repeat": days.as_dict(),
            "repeat_after": (request.after or datetime.now(TAIPEI)).isoformat(),
            "period_text": request.period,
            "target_user_id": str((person or {}).get("user_id") or ""),
            "target_display_name": person_name,
            "target_name": person_name,
        }
        missing = [] if request.rule else ["due_at"]
        if not slots["content"]:
            missing.append("content")
        source_message_id = str(message.get("id") or "") or None
        if missing:
            self.database.start_assistant_task(
                user_id, "create_reminder", slots, missing, source_message_id
            )
            await self._respond(
                user_id,
                self._series_prompt(slots, missing),
                intent="create_reminder",
                action_status="collecting",
            )
            return
        task = self.database.get_active_assistant_task(user_id)
        if task is not None:
            # A whole new request replaces a half-finished one (r30).
            self.database.finish_assistant_task(int(task["id"]), user_id, "superseded")
        await self._set_series(user_id, source_message_id, slots)

    def _series_prompt(self, slots: dict[str, Any], missing: list[str] | set[str]) -> str:
        """「…」 / 「…」"""

        rule = RepeatRule.from_dict(slots["repeat"])
        recipient = self._reminder_target_label()
        content = str(slots.get("content") or "")
        if "due_at" in missing:
            days = rule.days_label() if rule else ""
            when = f"{days}{slots.get('period_text') or ''}幾點"
            if recipient:
                return f"好，{when}提醒 {recipient} {content}".rstrip() + "？"
            return f"好，{when}提醒你{content}？"
        label = rule.label() if rule else ""
        if recipient:
            return f"好，{label}要提醒 {recipient} 做什麼？"
        return f"好，{label}要提醒你做什麼？"

    async def _continue_series_task(
        self,
        user_id: str,
        message: dict[str, Any],
        text: str,
        task: dict[str, Any],
        slots: dict[str, Any],
        missing: set[str],
        person_name: str,
    ) -> bool:
        """r116: the answer to 「…」 -- a time (a period
        said earlier still counts: 「…」 then 「…」), then
        what to remind if that is missing too."""

        if "due_at" in missing:
            clock = clock_of(text, str(slots.get("period_text") or ""))
            if clock is not None:
                slots["repeat"] = {**slots["repeat"], "hour": clock[0], "minute": clock[1]}
                missing.discard("due_at")
            elif period_of(text):
                slots["period_text"] = period_of(text)
        elif "content" in missing:
            content = normalize_reminder_content(remove_person_from_text(text, person_name))
            if content:
                slots["content"] = content
                missing.discard("content")
        if missing:
            self.database.update_assistant_task(task["id"], user_id, slots, sorted(missing))
            await self._respond(
                user_id,
                self._series_prompt(slots, missing),
                intent="create_reminder",
                action_status="collecting",
            )
            return True
        self.database.finish_assistant_task(task["id"], user_id)
        source_message_id = task.get("source_line_message_id") or str(message.get("id") or "")
        return await self._set_series(user_id, source_message_id or None, slots)

    async def _set_series(
        self, user_id: str, source_message_id: str | None, slots: dict[str, Any]
    ) -> bool:
        rule = RepeatRule.from_dict(slots["repeat"])
        if rule is None:
            return False
        after = datetime.fromisoformat(str(slots["repeat_after"]))
        first_due = rule.next_after(max(after, datetime.now(TAIPEI)))
        content = str(slots["content"])
        reminder = self.database.create_reminder(
            user_id=user_id,
            source_line_message_id=source_message_id,
            content=content,
            due_at=first_due,
            original_time_text=str(slots.get("original_text") or ""),
            resolution={"repeat": rule.as_dict()},
            target_user_id=str(slots.get("target_user_id") or "") or None,
            target_display_name=str(slots.get("target_display_name") or "") or None,
            target_name=str(slots.get("target_name") or "") or None,
        )
        self._remember_reminder(
            user_id,
            reminder,
            ReminderCommand(
                "set",
                content=content,
                due_at=first_due,
                clock_hour=rule.hour,
                clock_minute=rule.minute,
            ),
            str(slots.get("original_text") or ""),
        )
        await self._respond(
            user_id,
            reminder_confirmation(
                format_due_at(reminder["due_at"]),
                reminder["content"],
                self._reminder_row_target_label(reminder),
                repeat=self._repeat_label(reminder),
            ),
            intent="create_reminder",
            action_status="completed",
            reminder_id=int(reminder["id"]),
            card=self._reminder_card(reminder),
        )
        return True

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

    async def _handle_postback(self, event: dict[str, Any]) -> None:
        """…"""

        scope_id = response_target(event)
        postback = event.get("postback") or {}
        parsed = cards.parse_postback(str(postback.get("data") or ""))
        if not scope_id or parsed is None:
            return
        action, number, words = parsed
        if action == "ack":
            # 知道了: LINE already shows the user's 「…」; nothing to add.
            return
        if action == "snooze":
            await self._snooze(scope_id, number, words)
            return
        if action == "calendar":
            await self._calendar_from_card(event, scope_id, number)
            return
        chosen = str((postback.get("params") or {}).get("datetime") or "")
        await self._reschedule_from_picker(scope_id, number, chosen)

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

    async def _calendar_feed(self, event: dict[str, Any], user_id: str) -> None:
        """r128: 「…」 -- this person's own subscription; a group gets
        none (its reminders are the group's, not one person's)."""

        source_type = str((event.get("source") or {}).get("type") or "user")
        if source_type in {"group", "room"} or not is_personal_chat(user_id):
            await self._respond(
                user_id,
                "群組不支援訂閱行事曆。想把自己的提醒放進手機行事曆，"
                "請在和 Nota 的一對一聊天裡說「訂閱行事曆」。",
                intent="calendar_feed",
                action_status="unavailable",
            )
            return
        url = feed_url(self.settings, user_id)
        if not url:
            await self._respond(
                user_id,
                "目前無法產生行事曆訂閱網址，請稍後再試。",
                intent="calendar_feed",
                action_status="unavailable",
            )
            return
        await self._respond(
            user_id,
            "這是你自己的行事曆訂閱：點「訂閱」，iPhone 會打開行事曆，按「尋找」再按「加入」。"
            f"之後你設定的提醒會自動出現在行事曆。\n{url}",
            intent="calendar_feed",
            action_status="completed",
            card=cards.calendar_feed(
                feed_url=url,
                icon_base=self.settings.public_base_url,
                subscribed=self._calendar_subscribed(user_id),
            ),
        )

    def _calendar_subscribed(self, user_id: str) -> bool:
        """r129: a calendar has fetched this person's feed lately."""

        try:
            seen = self.database.get_conversation_context(
                user_id, FEED_SEEN_KEY, max_age_minutes=FEED_SEEN_DAYS * 24 * 60
            )
        except Exception:
            LOGGER.warning("Could not read the calendar subscription", exc_info=True)
            return False
        return seen is not None

    def _calendar_offer(self, reminder: dict[str, Any]) -> bool:
        """r129: 加入行事曆 on a reminder card -- only in a person's own chat;
        a group's reminders never go to anyone's calendar. r130: the button is
        always there; tapping it asks Nota whether it is subscribed."""

        return is_personal_chat(str(reminder.get("user_id") or ""))

    async def _calendar_from_card(
        self, event: dict[str, Any], user_id: str, reminder_id: int
    ) -> None:
        """r130: 加入行事曆 on a reminder card. Subscribed: the reminder is in
        the calendar already, said here in LINE. Not yet: the subscription
        card (one subscription brings every reminder)."""

        if not is_personal_chat(user_id) or not self._calendar_subscribed(user_id):
            await self._calendar_feed(event, user_id)
            return
        reminder = self.database.get_reminder(reminder_id, user_id)
        if reminder is None or reminder.get("status") == "cancelled":
            await self._respond(
                user_id,
                "這個提醒已經取消了，所以不會出現在行事曆。",
                intent="calendar_feed",
                action_status="unavailable",
            )
            return
        if reminder.get("status") not in {"scheduled", "queued", "sending"}:
            # r131: the calendar holds only what is still to come.
            await self._respond(
                user_id,
                "這個提醒已經提醒過了，行事曆只會放還沒到的提醒。",
                intent="calendar_feed",
                action_status="unavailable",
            )
            return
        when = format_due_at(reminder["due_at"])
        what = reminder_title(str(reminder.get("content") or ""))
        await self._respond(
            user_id,
            f"這則提醒已經在你的行事曆了：{when} {what}",
            intent="calendar_feed",
            action_status="completed",
            card=cards.in_calendar(
                when=when,
                what=what,
                reminder_id=int(reminder["id"]),
                icon_base=self.settings.public_base_url,
            ),
        )

    def _reminder_card(
        self, reminder: dict[str, Any], *, updated: bool = False
    ) -> dict[str, Any] | None:
        """r106: the card for a set or moved reminder; None sends the text."""

        try:
            due = datetime.fromisoformat(str(reminder["due_at"]))
            if due.tzinfo is None:
                return None
            local = due.astimezone(TAIPEI)
            now = datetime.now(TAIPEI)
            relative = {0: "今天", 1: "明天", 2: "後天"}.get((local.date() - now.date()).days, "")
            weekday = "一二三四五六日"[local.weekday()]
            minutes = int((local - now).total_seconds() // 60)
            if minutes < 1:
                countdown = "馬上就到"
            elif minutes < 60:
                countdown = f"還有 {minutes} 分鐘"
            elif minutes < 24 * 60:
                hours, rest = divmod(minutes, 60)
                countdown = f"還有 {hours} 小時 {rest} 分" if rest else f"還有 {hours} 小時"
            else:
                days, rest = divmod(minutes, 24 * 60)
                countdown = f"還有 {days} 天 {rest // 60} 小時" if rest // 60 else f"還有 {days} 天"
            content = str(reminder.get("content") or "")
            links = self._extract_urls(content)
            wording = self._text_without_urls(content) if links else content
            what = normalize_reminder_content(wording).rstrip("。") or (
                "看這個連結" if links else "這件事"
            )
            minimum = now.strftime("%Y-%m-%dT%H:%M")
            repeat = self._repeat_label(reminder)
            if repeat:
                title = "重複提醒的時間已更改" if updated else "重複提醒已設定"
            else:
                title = "提醒時間已更改" if updated else "提醒已設定"
            offer_calendar = self._calendar_offer(reminder)
            return cards.reminder_set(
                title=title,
                repeat=repeat,
                day_label=f"{relative} {local.month}/{local.day}（{weekday}）".strip(),
                time_label=re.sub(
                    r"^(?:今天|明天|後天|\d+月\d+日)", "", format_due_at(due, now=now)
                ),
                countdown=countdown,
                what=what,
                links=links,
                target=self._reminder_row_target_label(reminder),
                reminder_id=int(reminder["id"]),
                picker_initial=max(local.strftime("%Y-%m-%dT%H:%M"), minimum),
                picker_minimum=minimum,
                icon_base=self.settings.public_base_url,
                calendar=offer_calendar,
            )
        except Exception:
            LOGGER.warning("Could not build the reminder card; sending the text", exc_info=True)
            return None

    def _found_card(self, hits: list[Any], answer: str) -> dict[str, Any] | None:
        """r106: 「…」 when the reply is one stored text value itself
        (「…」 -> that note), so its code can be copied with a tap. A
        composed answer to a question, and files, photos and links, keep
        their own replies."""

        if len(hits) != 1:
            return None
        note = hits[0].note
        if self._result_kind(note) is not None:
            return None
        stored = self._note_answer_text(note)
        if not stored or answer.strip() != stored.strip():
            return None
        try:
            return cards.found_answer(
                text=stored,
                saved_on=self._saved_on(note).strip("（）"),
                note_id=int(note["id"]),
                icon_base=self.settings.public_base_url,
            )
        except Exception:
            LOGGER.warning("Could not build the found card; sending the text", exc_info=True)
            return None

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

    async def _media_card(
        self,
        note: dict[str, Any],
        *,
        mime_type: str,
        file_name: str,
        summary: str,
        failed: bool,
        local_path: Path | None = None,
    ) -> dict[str, Any] | None:
        """r107: the card for a saved photo or file; None sends the text.

        A photo's thumbnail is made from the file still on disk, so the card
        can show the photo in its own proportions and LINE's first fetch of
        it is served from the Pi, not Telegram."""

        try:
            note_id = int(note["id"])
            owner = str(note.get("user_id") or self._response_target or "")
            base = self.settings.public_base_url
            saved_at = self._saved_at(note)
            failure = "這次內容辨識失敗；原檔已保留，可稍後再用檔名或其他線索查找。"
            if mime_type.startswith("image/"):
                folder = thumbnail_dir(self.settings)
                width = height = 0
                if local_path is not None and local_path.is_file():
                    data, width, height = await asyncio.to_thread(
                        make_thumbnail, local_path.read_bytes()
                    )
                    await asyncio.to_thread(write_thumbnail, folder, note_id, data)
                else:
                    [size] = await self._photo_sizes([note])
                    if size is not None:
                        width, height = size
                return cards.photo_saved(
                    thumb_url=thumbnail_url(self.settings, note_id, owner),
                    ratio=cards.aspect_ratio(width, height),
                    description=failure if failed else summary,
                    saved_at=saved_at,
                    note_id=note_id,
                    icon_base=base,
                )
            size = (
                local_path.stat().st_size
                if local_path is not None and local_path.is_file()
                else int(note.get("file_size") or 0)
            )
            return cards.file_saved(
                file_name=file_name,
                extension=Path(file_name).suffix.lstrip(".").upper(),
                size_label=self._size_label(size),
                summary=failure if failed else summary,
                saved_at=saved_at,
                note_id=note_id,
                icon_base=base,
            )
        except Exception:
            LOGGER.warning("Could not build the media card; sending the text", exc_info=True)
            return None

    @staticmethod
    def _size_label(size: int) -> str:
        if size <= 0:
            return ""
        if size < 1024 * 1024:
            return f"{max(1, round(size / 1024))} KB"
        return f"{size / (1024 * 1024):.1f} MB"

    async def _photo_size(self, note: dict[str, Any]) -> tuple[int, int] | None:
        """r112: a photo's shape from its small copy on the Pi, making that
        copy from Telegram first if this photo has none yet."""

        try:
            folder = thumbnail_dir(self.settings)
            note_id = int(note["id"])
            cached = await asyncio.to_thread(read_thumbnail, folder, note_id)
            if cached is not None:
                return thumbnail_size(cached)
            file_id = note.get("telegram_file_id")
            if not file_id:
                return None
            content, _ = await self.telegram.get_file_bytes(file_id)
            data, width, height = await asyncio.to_thread(make_thumbnail, content)
            await asyncio.to_thread(write_thumbnail, folder, note_id, data)
            return width, height
        except Exception:
            LOGGER.info("Could not learn the shape of photo %s", note.get("id"), exc_info=True)
            return None

    async def _photo_sizes(self, notes: list[dict[str, Any]]) -> list[tuple[int, int] | None]:
        """The shapes known within PHOTO_SIZE_WAIT_SECONDS; None for the
        rest, whose copies are still finished in the background for LINE."""

        if not notes:
            return []
        tasks = [asyncio.create_task(self._photo_size(note)) for note in notes]
        done, _ = await asyncio.wait(tasks, timeout=PHOTO_SIZE_WAIT_SECONDS)
        return [task.result() if task in done else None for task in tasks]

    async def _choices_card(
        self, hits: list[Any], owner: str, title: str = ""
    ) -> dict[str, Any] | None:
        """r121: a menu as a card -- photos as thumbnails (r107), anything
        else one row each (links, files, notes)."""

        card = await self._photo_choices_card(hits, owner, title=title)
        if card is not None or not hits:
            return card
        try:
            items = [
                {
                    "kind": self._result_kind(hit.note) or "note",
                    "label": self._candidate_label(hit.note),
                    "meta": self._choice_meta(hit.note),
                    "note_id": int(hit.note["id"]),
                }
                for hit in hits
            ]
            return cards.result_choices(
                items=items, icon_base=self.settings.public_base_url, title=title
            )
        except Exception:
            LOGGER.warning("Could not build the choices card; sending the text", exc_info=True)
            return None

    def _choice_meta(self, note: dict[str, Any]) -> str:
        """「…」: when it was saved, and a link's site."""

        parts = [self._saved_on(note).strip("（）")]
        if self._result_kind(note) == "link":
            urls = self._extract_urls(str(note.get("original_text") or ""))
            if urls:
                parts.append(urlsplit(urls[0]).netloc.removeprefix("www."))
        return " · ".join(part for part in parts if part)

    def _original_card(
        self, note: dict[str, Any], kind: str, *, url: str = "", title: str = ""
    ) -> dict[str, Any] | None:
        """r121: what was found or asked for, as its card: a link (named by
        its subject), a file with a download button, or a note's own words.
        None sends the text instead."""

        try:
            base = self.settings.public_base_url
            saved_on = self._saved_on(note).strip("（）")
            note_id = int(note["id"])
            titled = {"title": title} if title else {}
            if kind == "link":
                subject, source = self._stored_link_subjects(note, [url]).get(url, ("", ""))
                return cards.link_found(
                    url=url, subject=subject, source=source, saved_on=saved_on,
                    note_id=note_id, icon_base=base, **titled,
                )
            if kind == "file":
                file_name = str(note.get("file_name") or "檔案")
                return cards.file_found(
                    file_name=file_name,
                    extension=Path(file_name).suffix.lstrip(".").upper(),
                    size_label=self._size_label(int(note.get("file_size") or 0)),
                    saved_on=saved_on,
                    note_id=note_id,
                    download_url=url,
                    valid_minutes=self.settings.download_link_ttl_seconds // 60,
                    icon_base=base,
                    **titled,
                )
            text = str(
                note.get("original_text") or note.get("extracted_text") or note.get("summary") or ""
            )
            return cards.note_found(
                text=text, saved_on=saved_on, note_id=note_id, icon_base=base, **titled
            )
        except Exception:
            LOGGER.warning("Could not build the found card; sending the text", exc_info=True)
            return None

    async def _photo_choices_card(
        self, hits: list[Any], owner: str, title: str = ""
    ) -> dict[str, Any] | None:
        """r107: a menu of photos as thumbnails; anything else keeps the
        numbered text menu. r112: each photo in its own proportions."""

        notes = [hit.note for hit in hits]
        if len(notes) < 2 or not self.settings.public_base_url:
            return None
        if not all(
            str(note.get("mime_type") or "").startswith("image/") and note.get("telegram_file_id")
            for note in notes
        ):
            return None
        try:
            sizes = await self._photo_sizes(notes)
            photos = [
                {
                    "url": thumbnail_url(
                        self.settings, int(note["id"]), str(note.get("user_id") or owner)
                    ),
                    "caption": self._candidate_label(note),
                    "date": self._saved_on(note).strip("（）"),
                    "note_id": int(note["id"]),
                    "ratio": cards.aspect_ratio(*size) if size else "",
                }
                for note, size in zip(notes, sizes, strict=True)
            ]
            return cards.photo_choices(
                photos=photos, icon_base=self.settings.public_base_url, title=title
            )
        except Exception:
            LOGGER.warning("Could not build the photo card; sending the text", exc_info=True)
            return None

    @staticmethod
    def _saved_moment(note: dict[str, Any]) -> datetime | None:
        try:
            saved = datetime.fromisoformat(str(note.get("created_at") or ""))
        except ValueError:
            return None
        return saved if saved.tzinfo is not None else None

    async def _photo_period(self, user_id: str, period: PhotoPeriod, request: str) -> None:
        """r114: this chat's photos saved in a period, newest first. One is
        sent as it is; several come as the photo card, and the text lists
        them by number -- a reply with a number sends that one (the
        ambiguous-search follow-up, as for any photo menu)."""

        photos = []
        for note in self.database.list_active_notes(user_id):
            saved = self._saved_moment(note)
            if (
                saved is not None
                and period.start <= saved < period.end
                and str(note.get("mime_type") or "").startswith("image/")
                and note.get("telegram_file_id")
            ):
                photos.append((saved, note))
        photos.sort(key=lambda pair: pair[0], reverse=True)
        notes = [note for _, note in photos]
        if not notes:
            card = None
            try:
                card = cards.not_found(
                    title=f"{period.label}沒有存照片",
                    tips=["換個時間，例如「上個月的照片」", "或直接描述照片裡有什麼"],
                    icon_base=self.settings.public_base_url,
                )
            except Exception:
                LOGGER.warning("Could not build the no-photos card", exc_info=True)
            await self._respond(
                user_id, f"{period.label}沒有存照片。", intent="search",
                action_status="unavailable", card=card,
            )
            return
        if len(notes) == 1:
            status, _ = await self._send_search_result(
                user_id, [SimpleNamespace(note=notes[0])], "", request, direct_delivery=True
            )
            if status == "sent":
                return
        shown = notes[:PHOTO_PERIOD_LIMIT]
        self._set_active_search(
            user_id,
            request=request,
            query=f"{period.label}的照片",
            target_kind="image",
            wants_delivery=True,
            status="ambiguous",
            candidate_note_ids=[int(note["id"]) for note in shown],
            reason="照片依時間列出",
        )
        lines = [
            f"{index}. {self._candidate_label(note)}{self._saved_on(note)}"
            for index, note in enumerate(shown, start=1)
        ]
        more = (
            f"\n還有 {len(notes) - len(shown)} 張，可以把時間縮短一點。"
            if len(notes) > len(shown)
            else ""
        )
        reply = (
            f"{period.label}的照片共 {len(notes)} 張（新的在前），回覆編號就傳原圖：\n"
            + "\n".join(lines)
            + more
        )
        await self._respond(
            user_id,
            reply,
            intent="search",
            action_status="clarifying",
            card=await self._photo_choices_card(
                [SimpleNamespace(note=note) for note in shown],
                user_id,
                title=f"{period.label}的照片 {len(notes)} 張",
            ),
        )

    def _not_found_card(self, text: str) -> dict[str, Any] | None:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines or not lines[0].startswith("找不到符合"):
            return None
        title = lines[0].rstrip("。")
        if "「" in title:
            title = title.replace("找不到符合", "找不到", 1)
        tips = [line.removeprefix("・").strip() for line in lines[1:] if line.startswith("・")]
        try:
            return cards.not_found(title=title, tips=tips, icon_base=self.settings.public_base_url)
        except Exception:
            LOGGER.warning("Could not build the not-found card; sending the text", exc_info=True)
            return None

    async def _confirmation_decision(self, text: str) -> str:
        local = self._local_confirmation_decision(text)
        if local is not None:
            return local
        understanding = await self.gemini.understand_confirmation(text)
        return understanding.decision

    async def notify_failure(self, payload: dict[str, Any], error: str) -> None:
        event = payload.get("event") or {}
        scope_id = response_target(event)
        if not scope_id:
            return
        message = event.get("message") or {}
        message_id = str(message.get("id") or "")
        note = (
            self.database.get_note_by_line_message(message_id, scope_id)
            if message_id
            else None
        )
        if (
            note
            and not note.get("deleted_at")
            and note.get("status") != "ready"
        ):
            self.database.set_note_error(note["id"], scope_id, error)
        original_retained = bool(note and note.get("telegram_message_id"))
        message_text = self._failure_message(
            error,
            original_retained=original_retained,
        )
        reply_token = self._eligible_reply_token(event)
        if reply_token:
            try:
                await self.line.reply_text(reply_token, message_text)
                event["_reply_token_consumed"] = True
                return
            except Exception:
                LOGGER.warning(
                    "LINE failure reply failed; falling back to push",
                    exc_info=True,
                )
        await self.line.push_text(scope_id, message_text)

    @staticmethod
    def _failure_message(error: str, *, original_retained: bool = False) -> str:
        lowered = error.lower()
        retained_prefix = "原檔已保留，但" if original_retained else ""
        if any(term in lowered for term in ("quota", "429", "allocation")):
            return f"{retained_prefix}AI 辨識額度暫時用完，已重試一次仍無法完成。"
        if "threads" in lowered and "不存在" in error:
            return (
                "這則 Threads 貼文已經不存在或被移除，暫時無法保存內容摘要；"
                "可以確認一下原始貼文是否還看得到。"
            )
        if "threads" in lowered and "登入" in error:
            return (
                "Threads 貼文需要登入才能查看內容，這則連結本身無法自動讀取標題"
                "或摘要；連結你已經有了，可以直接點開查看。"
            )
        if any(term in lowered for term in ("403", "robots", "scrape", "網址", "url")):
            return "該網址未開放讀取，已重試一次仍無法取得內容。"
        if "20mb" in lowered or "too large" in lowered:
            return "檔案超過 20MB，目前無法保存。"
        if any(
            term in lowered
            for term in ("row-level security", "database", "postgres", "sql")
        ):
            return f"{retained_prefix}系統資料暫時無法處理，已重試一次；未執行 AI 辨識。"
        return f"{retained_prefix}目前無法辨識這份內容，已自動重試 1 次。"

    async def _recent(self, user_id: str) -> None:
        notes = self.database.recent_notes(user_id, 10)
        if not notes:
            await self._push_response_text(user_id, "目前沒有已保存的記事。")
            return
        lines = ["最近保存的內容："]
        for note in notes:
            title = (
                note.get("summary")
                or note.get("file_name")
                or note.get("original_text")
                or "未命名"
            )
            lines.append(f"{note['created_at'][:10]}｜{title[:70]}")
        # r122: the list as a card -- photos as thumbnails, anything else
        # one row each; tapping one sends it.
        card = await self._choices_card(
            [SimpleNamespace(note=note) for note in notes], user_id,
            title=f"最近存的 {len(notes)} 筆",
        )
        await self._push_response_text(user_id, "\n".join(lines), card=card)

    async def _show_original(self, user_id: str, command: str) -> None:
        note_id = self._command_note_id(command)
        if note_id is None:
            await self._push_response_text(
                user_id,
                "用法：/原文 記事編號，例如 /原文 123",
            )
            return
        note = self.database.get_note_for_user(note_id, user_id)
        if not note:
            await self._push_response_text(user_id, f"找不到記事 #{note_id}。")
            return
        if note.get("telegram_file_id"):
            if not self.settings.public_base_url:
                await self._push_response_text(
                    user_id,
                    "尚未設定公開 HTTPS 網址，暫時無法產生下載連結。",
                )
                return
            token = self.signer.create(note_id, user_id)
            original_url = f"{self.settings.public_base_url}/download/{token}"
            if str(note.get("mime_type") or "").startswith("image/"):
                preview_url = f"{self.settings.public_base_url}/preview/{token}"
                await self._send_image_response(
                    user_id,
                    original_url,
                    preview_url,
                    "圖片",
                )
            else:
                await self._push_response_text(
                    user_id,
                    f"記事 #{note_id}｜{note.get('file_name') or '檔案'}\n"
                    f"下載連結（{self.settings.download_link_ttl_seconds // 60} 分鐘內有效）：\n"
                    f"{original_url}",
                    card=self._original_card(note, "file", url=original_url, title="原始檔案"),
                    note_id=note_id,
                )
            return
        original = note.get("original_text") or note.get("extracted_text") or note.get("summary")
        urls = (
            self._extract_urls(str(note.get("original_text") or ""))
            if self._result_kind(note) == "link"
            else []
        )
        card = (
            self._original_card(note, "link", url=urls[0], title="原始連結")
            if urls
            else self._original_card(note, "note")
        )
        await self._push_response_text(
            user_id,
            f"記事 #{note_id} 原文：\n{original or '沒有文字內容'}",
            card=card,
            note_id=note_id,
        )

    async def _delete_one(self, user_id: str, command: str) -> None:
        note_id = self._command_note_id(command)
        if note_id is None:
            await self._push_response_text(
                user_id,
                "用法：/刪除 記事編號，例如 /刪除 123",
            )
            return
        note = self.database.get_note_for_user(note_id, user_id)
        if not note:
            await self._push_response_text(user_id, f"找不到記事 #{note_id}。")
            return
        if not self._soft_delete_note(note_id, user_id):
            await self._respond(
                user_id,
                f"記事 #{note_id} 已經刪除。",
                intent="cancel_item",
                action_status="unavailable",
            )
            return
        await self._respond(
            user_id,
            f"已刪除記事 #{note_id}。",
            intent="cancel_item",
            action_status="completed",
        )
        await self._delete_telegram_original(note.get("telegram_message_id"), note_id)

    async def _clear(self, user_id: str, command: str) -> None:
        if command.strip() != "/清空 確認":
            await self._push_response_text(
                user_id,
                "這會永久刪除你的所有記事與 Telegram 原檔。\n若確定，請輸入：/清空 確認",
            )
            return
        notes = self.database.list_active_notes(user_id)
        deleted = 0
        for note in notes:
            if self._soft_delete_note(int(note["id"]), user_id):
                deleted += 1
        await self._respond(
            user_id,
            f"已刪除 {deleted} 則記事。",
            intent="clear_items",
            action_status="completed",
        )

    async def _handle_unsend(self, event: dict[str, Any]) -> None:
        message_id = str((event.get("unsend") or {}).get("messageId") or "")
        scope_id = response_target(event)
        if not message_id or not scope_id:
            return
        note = self.database.get_note_by_line_message(message_id, scope_id)
        if not note or note.get("deleted_at"):
            return
        self._soft_delete_note(int(note["id"]), str(note["user_id"]))

    def _soft_delete_note(self, note_id: int, user_id: str) -> bool:
        """r108: delete a note, and with it the card thumbnail kept on the Pi.
        The thumbnail link already stops working once the note is deleted;
        this removes the small copy itself. A copy that cannot be removed
        does not undo or block the deletion."""

        deleted = bool(self.database.soft_delete(note_id, user_id))
        if deleted:
            try:
                remove_thumbnail(thumbnail_dir(self.settings), note_id)
            except Exception:
                LOGGER.warning(
                    "Could not remove the card thumbnail of note %s", note_id, exc_info=True
                )
        return deleted

    async def _delete_telegram_original(
        self,
        message_id: int | None,
        note_id: int,
    ) -> bool:
        if not message_id:
            return True
        for attempt in range(2):
            try:
                await self.telegram.delete_message(message_id)
                if hasattr(self.database, "complete_storage_deletion_for_note"):
                    self.database.complete_storage_deletion_for_note(note_id)
                return True
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.exception(
                    "Telegram original deletion failed for note %s (attempt %s)",
                    note_id,
                    attempt + 1,
                )
        return False

    @staticmethod
    def _command_note_id(command: str) -> int | None:
        match = re.search(r"\b(\d+)\b", command)
        return int(match.group(1)) if match else None

    @staticmethod
    def _confirmed_cancel_note_id(text: str) -> int | None:
        match = CONFIRM_CANCEL_PATTERN.fullmatch(text.strip())
        return int(match.group(1)) if match else None

    @staticmethod
    def _local_cancel_query(text: str) -> str | None:
        normalized = re.sub(r"\s+", "", text)
        if normalized.startswith(("不要忘記", "別忘記", "別忘了")):
            return None
        if not Processor._has_destructive_intent(normalized):
            return None
        if GENERIC_CANCEL_RE.fullmatch(normalized.rstrip("。.!！~～")):
            return "剛才的內容"  # r135: 「…」「…」
        query = re.sub(
            r"^(?:請|麻煩|幫我|請幫我|把|將)?"
            r"(?:取消|刪除|移除|刪掉|拿掉|停止|停掉|關掉|刪)(?:掉|了)?",
            "",
            normalized,
        )
        # r133: 「…」「…」.
        query = re.sub(r"^(?:請|麻煩|請幫我|幫我)?(?:把|將)", "", query)
        query = re.sub(r"^不要(?!忘)(.+?)了[。！!]*$", r"\1", query)
        query = re.sub(
            r"(?:不用再?提醒(?:我)?|不用提醒(?:我)?|別再?提醒(?:我)?|"
            r"不要再?提醒(?:我)?|取消|刪除|移除|刪掉|拿掉|停止|不要了|不用了)$",
            "",
            query,
        )
        query = re.sub(
            r"(?:這個|這項|那個|那項|這張|那張|這份|那份|這筆|那筆|這篇|那篇|這則|那則|"
            r"它|剛才|剛剛|前面)(?:的)?",
            "",
            query,
        )
        query = query.strip(" ：:，,。.!！?？的了")
        return query or "剛才的內容"

    @staticmethod
    def _has_destructive_intent(text: str) -> bool:
        normalized = re.sub(r"\s+", "", text)
        if normalized.startswith(("不要忘記", "別忘記", "別忘了")):
            return False
        return any(term in normalized for term in DESTRUCTIVE_TERMS) or bool(
            re.search(r"不要(?!忘)[^。！？?，,]{1,12}了[。！!]*$", normalized)
        )

    @staticmethod
    def _is_context_content_reply(text: str) -> bool:
        """r133: what a reminder is about, said on its own after 「…」
        -- not a question, not 取消／算了, not another request."""

        compact = re.sub(r"\s+", "", text)
        if not compact or len(compact) > 80 or Processor._is_active_task_cancel(compact):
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

    @classmethod
    def _local_control_intent(
        cls,
        text: str,
    ) -> Literal[
        "cancel",
        "search",
        "create_reminder",
        "update_reminder",
        "list_reminders",
        "context_reply",
        "unknown",
    ]:
        normalized = text.strip()
        urls = cls._extract_urls(normalized)
        if urls and not cls._text_without_urls(normalized):
            return "unknown"
        if cls._has_destructive_intent(normalized):
            return "cancel"
        reminder = parse_reminder_command(normalized)
        reminder_routes = {
            "set": "create_reminder",
            "reschedule": "update_reminder",
            "list": "list_reminders",
            "cancel": "cancel",
        }
        if reminder.action in reminder_routes:
            return reminder_routes[reminder.action]  # type: ignore[return-value]
        if is_search_request(normalized) or cls._local_search_query(normalized):
            return "search"
        if cls._is_context_time_reply(normalized):
            return "context_reply"
        return "unknown"

    @staticmethod
    def _is_context_time_reply(text: str) -> bool:
        normalized = Processor._time_reply_core(text)  # r134: 「…」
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
        compact = Processor._time_reply_core(text)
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
    def _local_search_query(text: str) -> str | None:
        normalized = text.strip()
        if not (
            normalized.startswith(SEARCH_COMMAND_PREFIXES)
            or any(marker in normalized for marker in QUESTION_MARKERS)
        ):
            return None
        tomorrow_match = re.search(
            r"(今天|明天|後天).*(?:有要幹嘛|要做什麼|有什麼事|有什麼行程|有什麼待辦|"
            r"有事|哪些事|忙什麼)",
            normalized,
        )
        if tomorrow_match:
            return tomorrow_match.group(1)
        return normalized.strip(" ：:，,。.!！?？")

    @staticmethod
    def _quick_search_answer(hits: list[Any]) -> str:
        lines = ["找到以下相關內容："]
        for hit in hits[:3]:
            note = hit.note
            description = (
                note.get("summary")
                or note.get("original_text")
                or note.get("file_name")
                or "未命名記事"
            )
            lines.append(description[:180])
        return "\n".join(lines)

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
        if Processor._has_destructive_intent(compact):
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

    @staticmethod
    def _answer_reports_no_match(text: str) -> bool:
        normalized = text.replace(" ", "")
        return any(phrase in normalized for phrase in NO_MATCH_PHRASES)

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
        cleaned = re.sub(r"(?<!\w)#\d+\b", "", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        sanitized = Processor._sanitize_internal_response(cleaned)
        if sanitized and Processor._looks_like_english_prose(sanitized):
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

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file_handle:
            for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _safe_name(name: str) -> str:
        sanitized = re.sub(r"[^A-Za-z0-9._\-\u3400-\u9fff]", "_", name)
        return sanitized[:160] or "file.bin"

    @staticmethod
    def _file_name(message: dict[str, Any], kind: str, message_id: str) -> str:
        if message.get("fileName"):
            return str(message["fileName"])
        extension = {
            "image": ".jpg",
            "audio": ".m4a",
            "video": ".mp4",
        }.get(kind, mimetypes.guess_extension("application/octet-stream") or ".bin")
        return f"line-{message_id}{extension}"

    @staticmethod
    def _extract_urls(text: str) -> list[str]:
        urls: list[str] = []
        for match in URL_PATTERN.finditer(text):
            url = match.group(0).rstrip(URL_TRAILING_PUNCTUATION)
            if url and url not in urls:
                urls.append(url)
        return urls

    @staticmethod
    def _text_without_urls(text: str) -> str:
        without_urls = URL_PATTERN.sub(" ", text)
        return without_urls.strip(" \t\r\n，,。.!！?？：:；;（）()")

    @staticmethod
    def _format_web_pages(pages: list[WebPageContent]) -> str:
        sections: list[str] = []
        for page in pages:
            sections.append(
                "\n".join(
                    part
                    for part in (
                        f"網址：{page.url}",
                        f"標題：{page.title}" if page.title else "",
                        f"頁面描述：{page.description}" if page.description else "",
                        f"主要內容：\n{page.content}" if page.content else "",
                    )
                    if part
                )
            )
        return "\n\n".join(sections)[:80_000]

    @staticmethod
    def _short_user_summary(summary: str, limit: int = 42) -> str:
        normalized = re.sub(r"\s+", " ", summary).strip()
        if not normalized or (
            "已保存" in normalized and len(normalized) <= limit
        ):
            return ""
        first_sentence = re.split(r"(?<=[。！？!?])\s*", normalized, maxsplit=1)[0]
        if len(first_sentence) <= limit:
            return first_sentence
        return first_sentence[: limit - 1].rstrip("，,；;：: ") + "…"

    @classmethod
    def _candidate_label(cls, note: dict[str, Any]) -> str:
        """A short, human-recognizable label for one disambiguation candidate.

        Prefers the file's own name — what the user is most likely to
        remember naming it, or recognize from the LINE share sheet — but
        falls back to the AI-generated summary when the name is one of this
        app's own auto-generated placeholders rather than something the
        user or sender actually chose.
        """

        file_name = str(note.get("file_name") or "").strip()
        if file_name and not _AUTO_GENERATED_FILE_NAME_RE.match(file_name):
            return file_name
        summary = str(note.get("summary") or "").strip()
        if summary:
            opening = _CAPTION_OPENING_RE.match(summary)
            trimmed = (
                summary[opening.end() :]
                if opening and opening.end() < len(summary)
                else summary
            )
            label = cls._short_user_summary(trimmed, 34).rstrip("。")
            if label:
                return label
        # r99: a note with neither summary nor real name is still told apart
        # by its own opening words, not a shared placeholder.
        original = str(note.get("original_text") or "").strip()
        if original and not file_name:
            label = cls._short_user_summary(original, 34).rstrip("。")
            if label:
                return label
        return file_name or "符合條件的內容"

    @classmethod
    def _saved_reply(cls, title: str, note: dict[str, Any]) -> str:
        """r99: 「…」 then one bullet naming what was kept."""

        label = cls._candidate_label(note)
        file_name = str(note.get("file_name") or "").strip()
        field = "檔名" if file_name and label == file_name else "內容"
        return f"{title}\n・{field}：{label}"

    @staticmethod
    def _saved_on(note: dict[str, Any]) -> str:
        """「…」 -- when a candidate was saved, to tell look-alikes apart."""

        try:
            saved = datetime.fromisoformat(str(note.get("created_at") or ""))
        except ValueError:
            return ""
        if saved.tzinfo is None:
            return ""
        local = saved.astimezone(TAIPEI)
        return f"（{local.month}/{local.day}）"

    @classmethod
    def _disambiguation_reply(cls, hits: list[Any]) -> str:
        lines = [
            f"{index}. {cls._candidate_label(hit.note)}{cls._saved_on(hit.note)}"
            for index, hit in enumerate(hits, start=1)
        ]
        return f"找到 {len(hits)} 筆可能符合，請回覆編號：\n" + "\n".join(lines)

    @classmethod
    def _unconfirmed_reply(cls, hits: list[Any]) -> str:
        """r118: what the review found when the answer step did not confirm
        it -- offered, never sent on its own."""

        lines = [
            f"{index}. {cls._candidate_label(hit.note)}{cls._saved_on(hit.note)}"
            for index, hit in enumerate(hits, start=1)
        ]
        if len(lines) == 1:
            return f"不確定是不是你要的，最接近的是：\n{lines[0]}\n是的話回覆 1。"
        return "不確定是不是你要的，最接近的有這幾筆，請回覆編號：\n" + "\n".join(lines)

    @staticmethod
    def _can_send_to_gemini(mime_type: str) -> bool:
        return mime_type.startswith(MEDIA_MIME_PREFIXES) or mime_type in SUPPORTED_MEDIA_MIMES

    @staticmethod
    def _searchable_content(*parts: str) -> str:
        return "\n".join(part.strip() for part in parts if part and part.strip())[:80_000]

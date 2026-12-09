from __future__ import annotations

import ast
import asyncio
import logging
import math
import re
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from app import call_timing, cards, metrics_log, understanding
from app.config import Settings
from app.database import Database
from app.dialogue import normalize_reminder_content
from app.download_cache import DownloadCache
from app.flows.calendar_sync import CalendarSync, calendar_request_kind, is_calendar_feed_request
from app.flows.context import ConversationContext
from app.flows.corrections import Corrections
from app.flows.deleting import DeleteFlow
from app.flows.earlier import EarlierConversation
from app.flows.forget_all import (
    ForgetAll,
    is_delete_all_cancel,
    is_delete_all_confirmation,
    is_delete_all_request,
)
from app.flows.fresh import FreshStart, is_fresh_start
from app.flows.habits import Habits
from app.flows.history import ConversationHistory
from app.flows.local_intent import LocalIntent
from app.flows.lookups import LookupFlow
from app.flows.media import MediaFlow
from app.flows.my_data import MyData, is_export_request
from app.flows.reading import ACKNOWLEDGEMENT_RE, FEATURE_INTRODUCTION, UNSURE_REPLY, ReadingFlow
from app.flows.reminder_cards import ReminderCards
from app.flows.reminders import ReminderFlow
from app.flows.replies import REPLY_TOKEN_MAX_AGE_SECONDS, Replies
from app.flows.results import SearchResults
from app.flows.saving import SaveFlow
from app.flows.search import (
    DOMINANT_WINNER_RUNNER_UP_RATIO,
    DOMINANT_WINNER_SCORE_FLOOR,
    SearchFlow,
    clean_search_query,
    is_search_request,
)
from app.flows.shared import DELETE_CONFIRMATION_MINUTES, GENERIC_CANCEL_RE
from app.group_context import (
    cache_file_name,
    decode_cached_payload,
    remove_person_from_text,
    short_reference_context,
)
from app.habits import habit_request
from app.intent_evidence import (
    has_explicit_delivery_intent,
    has_explicit_reminder_intent,
)
from app.ledger_flow import LedgerFlow
from app.line_events import response_target
from app.models import AssistantCommand
from app.photo_periods import parse_photo_period
from app.policy import DialoguePolicy
from app.reminder_repeat import parse_repeat_reminder
from app.reminders import (
    advance_phrase,
    format_due_at,
    parse_due_expression,
)
from app.retrieval import (
    ContextAssembler,
    RetrievalSourceSelector,
)
from app.search import SearchService
from app.security import DownloadSigner
from app.services.ai import AIService, PartialAnalysis
from app.services.extractors import detect_mime_type, extract_text
from app.services.line import LineClient
from app.services.telegram import TelegramClient
from app.services.web import FirecrawlService

__all__ = [
    "ACKNOWLEDGEMENT_RE",
    "DOMINANT_WINNER_RUNNER_UP_RATIO",
    "DOMINANT_WINNER_SCORE_FLOOR",
    "FEATURE_INTRODUCTION",
    "GENERIC_CANCEL_RE",
    "Processor",
    "REPLY_TOKEN_MAX_AGE_SECONDS",
    "UNSURE_REPLY",
    "_RECENT_RE",
    "calendar_request_kind",
    "clean_search_query",
    "is_calendar_feed_request",
    "is_search_request",
]

LOGGER = logging.getLogger(__name__)
# Fixed phrasings that do not fit either general pattern below (a "…"
# self-description request, or a usage-instruction request) -- kept as a
# short literal list since these are genuinely distinct sentence shapes,
# not variants of "…" or "…".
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
_CALCULATION_RE = re.compile(r"^[0-9\s+\-*/().,%×÷xX−]+$")
_RECENT_RE = re.compile(
    r"(?:我)?最近(?:存了?|保存了?|記了?|加了?)(?:些)?(?:什麼|哪些|的東西|的|甚麼|啥)"
    r"(?:東西|內容|記事)?[?？。!！]*"
)


class Processor(
    ReadingFlow,
    LocalIntent,
    ConversationContext,
    ReminderFlow,
    ReminderCards,
    CalendarSync,
    SearchFlow,
    ConversationHistory,
    SearchResults,
    SaveFlow,
    MediaFlow,
    DeleteFlow,
    Replies,
    Corrections,
    Habits,
    EarlierConversation,
    FreshStart,
    MyData,
    ForgetAll,
    LookupFlow,
):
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
        # r147: the cloud's reading of this message, even one too unsure to act on.
        self._message_reading: understanding.Understanding | None = None
        self._reading_taken = False  # r148: read once a message
        self._reading_context = ""  # r156: the conversation the model saw
        self._earlier = ""  # r158: the summary of what was said before
        self._found_before = ""  # r173: what was looked up in the last half hour
        self._lookups_tried = False  # r173: once a message
        self._usage_who = ""  # r161: the chat the reader's call is counted for
        # r149: two times the words could mean, offered when the time is asked.
        self._time_choices: list[str] = []
        # r150: this message answers Nota's 「…」 (after 「…」).
        self._says_what_to_find = False
        self._settled_time = ""  # r151: see _settled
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
            self._message_reading = None
            self._reading_taken = False
            self._lookups_tried = False
            self._reading_context = ""
            self._earlier = ""
            self._found_before = ""
            self._time_choices = []
            self._says_what_to_find = False
            self._settled_time = ""  # r151: see _settled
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
                try:
                    analysis = await self.gemini.analyze_media(
                        cached_path,
                        mime_type,
                        extracted,
                    )
                except PartialAnalysis as partial:  # r155: the pages read so far
                    analysis = partial.analysis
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
        self._message_reading = None
        self._reading_taken = False
        self._lookups_tried = False
        self._reading_context = ""
        self._earlier = ""
        self._found_before = ""
        self._time_choices = []
        self._says_what_to_find = False
        self._settled_time = ""  # r151: see _settled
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
        # r173: a LINE reply says which message it answers -- last, nearest
        # the message, so it is what stays when the context is long.
        quoted = self._quoted_words(user_id, message, event)
        if quoted:
            prior_context = f"{prior_context}\n\n{quoted}".strip()
        # r158: what was said before those turns, for the reader only.
        self._earlier = self._earlier_summary(user_id)
        # r173: and what was looked up lately (「…」「…」).
        self._found_before = self._found_lately(user_id)
        self._usage_who = understanding.usage_key(user_id)  # r161: counted for 「…」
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
        self._schedule_earlier_summary(user_id)
        self.database.add_conversation_event(
            user_id,
            "user",
            text,
            source_message_id=source_message_id,
        )
        # r143: 「…」 after an answer, or the words after 「…」.
        self._note_correction(user_id, text, source_message_id)
        # r144: 「…」「…」「…」.
        habit = habit_request(text)
        if habit is not None and await self._handle_habit_request(user_id, text, habit):
            return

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
        # r161: 「…」「…」 -- read from the usage file, no model.
        if understanding.is_usage_request(text):
            await self._show_usage(user_id)
            return
        # r164: 「…」 -- what was said before stops being used.
        if is_fresh_start(text):
            await self._start_fresh(user_id)
            return
        # r166: 「…」 -- everything Nota keeps, as a ZIP to download.
        if is_export_request(text):
            await self._export_data(user_id)
            return
        # r167: 「…」 -- asked, confirmed, a week, then all of it.
        if is_delete_all_request(text):
            await self._ask_delete_all(user_id)
            return
        if is_delete_all_confirmation(text) and await self._confirm_delete_all(user_id):
            return
        if is_delete_all_cancel(text) and await self._cancel_delete_all(user_id):
            return
        # r148: the model reads first but for what the rules are sure of; what
        # it cannot read goes on to the rules below.
        if self._cloud_first() and not self._settled_locally(event, user_id, text):
            if await self._reading_first(
                event, user_id, message, text, prior_context, source_message_id
            ):
                return
        # r138: the local rules or Gemini, decided now; Gemini is asked at
        # once while the checks below run.
        elif self._routes_to_cloud(event, user_id, text):
            self._start_early_reading(text, prior_context)
        # r128: 「…」 -- the person's own calendar subscription. r139:
        # or one reminder into it (「…」) or out of it.
        calendar_kind = calendar_request_kind(text)
        if calendar_kind:
            await self._calendar_by_words(event, user_id, text, remove=calendar_kind == "remove")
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
        await self._carry_out_proposal(
            event=event,
            user_id=user_id,
            message=message,
            text=text,
            routing_text=routing_text,
            prior_context=prior_context,
            source_message_id=source_message_id,
            proposal=proposal,
            active_task=active_task,
            reminder_referent=reminder_referent,
            referent=referent,
            active_search=active_search,
            understood=understood,
        )

    async def _carry_out_proposal(
        self,
        *,
        event: Any,
        user_id: Any,
        message: Any,
        text: Any,
        routing_text: Any,
        prior_context: Any,
        source_message_id: Any,
        proposal: Any,
        active_task: Any,
        reminder_referent: Any,
        referent: Any,
        active_search: Any,
        understood: Any,
    ) -> None:
        """r148: a proposal from the rules, the small model or the cloud's
        reading -- normalized, checked by the policy and carried out. The
        end of _handle_text, moved here so a reading taken first can use it."""

        if understood:
            proposal = self._as_read(proposal, referent)
        else:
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
            if not understood:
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

    def _is_a_lookup(self) -> bool:
        """r150: this message asks for something kept -- it answers Nota's own
        「…」, or the model read it as find_notes. A search that
        finds nothing then says so; it used to save
        the words as a new note whenever they did not look like a question
        (_save_instead_of_reporting_nothing), over the model's reading."""

        if getattr(self, "_says_what_to_find", False):
            return True
        reading = getattr(self, "_message_reading", None)
        return reading is not None and reading.action == "find_notes"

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
        # r150: the words after 「…」 say what to look for. Read
        # as something to keep (「…」, live 2026-11-09), they were
        # saved as a note the user then had to delete.
        if (
            command.intent == "save"
            and getattr(self, "_says_what_to_find", False)
            and not DialoguePolicy.has_explicit_save_intent(text)
        ):
            command = command.model_copy(
                update={"intent": "search", "query": text, "content": ""}
            )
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
                # r150: asked for, so nothing found is the answer.
                save_fallback=None if self._is_a_lookup() else save_unmatched_text,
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
        if action in {"calendar", "uncalendar"}:
            await self._set_calendar(event, scope_id, number, added=action == "calendar")
            return
        if action == "wrong":
            await self._wrong_pressed(
                scope_id, words, number, str(event.get("webhookEventId") or "") or None
            )
            return
        chosen = str((postback.get("params") or {}).get("datetime") or "")
        await self._reschedule_from_picker(scope_id, number, chosen)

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

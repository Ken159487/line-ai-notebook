from __future__ import annotations

import asyncio
import hmac
import io
import json
import logging
import re
import subprocess
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from PIL import Image

from app import cards, sent_messages
from app.calendar_event import (
    FEED_HISTORY_DAYS,
    FEED_SEEN_KEY,
    MAX_FEED_EVENTS,
    calendar_page,
    calendar_signer,
    feed_ics,
    feed_owner,
    is_calendar_client,
    reminder_ics,
)
from app.cards import is_card_command, is_nota_postback
from app.config import Settings
from app.data_export import export_path, export_signer, remove_old_exports
from app.database import Database
from app.download_cache import DownloadCache
from app.group_context import (
    compact_group_event,
    group_continuation_key,
    is_group_continuation_request,
    is_reference_request,
    is_save_request,
    is_waiting_request,
    referenced_message_event,
)
from app.index_maintenance import (
    notes_waiting_for_analysis,
    recover_kept_words,
    reindex_stale_notes,
)
from app.ledger_art import art_dir, cached, read_token
from app.line_events import (
    group_message_for_processing,
    is_bot_mentioned,
    is_group_chat,
    quoted_message_id,
    response_target,
    user_mentions,
)
from app.observability import RuntimeMetrics, configure_application_logging, log_context
from app.postgres import run_notify_listener
from app.postgres_database import PostgresDatabase
from app.processor import FEATURE_INTRODUCTION, Processor
from app.reminder_repeat import RepeatRule
from app.reminders import TAIPEI, format_due_at
from app.search import SearchService
from app.security import DownloadSigner, DownloadTokenError
from app.services.ai import AIService
from app.services.cloudflare import CloudflareService
from app.services.gemini import GeminiService
from app.services.groq import GroqService
from app.services.line import LineApiError, LineClient
from app.services.local_embedding import LocalEmbeddingService
from app.services.telegram import TelegramClient
from app.services.web import FirecrawlService
from app.thumbnails import (
    make_thumbnail,
    read_thumbnail,
    thumbnail_dir,
    thumbnail_signer,
    write_thumbnail,
)

LOGGER = logging.getLogger(__name__)
# r104: the images the LINE cards show. LINE fetches them from
# PUBLIC_BASE_URL/icons/<name>, so only these generated files are served.
ICON_DIR = Path(__file__).resolve().parent / "static" / "icons"
# r125: and -alert, the soft-red trash of the delete cards.
ICON_NAME_RE = re.compile(r"[a-z]+(?:-light|-muted|-alert|-ink)?(?:-anim)?\.png")


def _queue_delay_milliseconds(available_at: object) -> float:
    """Return bounded delay for work that has already been claimed."""

    if isinstance(available_at, datetime):
        scheduled = available_at
    else:
        try:
            scheduled = datetime.fromisoformat(str(available_at).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return 0.0
    if scheduled.tzinfo is None:
        scheduled = scheduled.replace(tzinfo=UTC)
    return max(0.0, (datetime.now(UTC) - scheduled.astimezone(UTC)).total_seconds() * 1000)


class WebhookRateLimiter:
    """Small process-local abuse guard; it is not a billing or quota system."""

    def __init__(self, limit_per_minute: int) -> None:
        self.limit_per_minute = limit_per_minute
        self._windows: dict[str, deque[float]] = {}
        self._lock = asyncio.Lock()

    async def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - 60
        async with self._lock:
            window = self._windows.setdefault(key, deque())
            while window and window[0] <= cutoff:
                window.popleft()
            if len(window) >= self.limit_per_minute:
                return False
            window.append(now)
            # Bound memory under a distributed scan without introducing an
            # external dependency. PostgreSQL-backed rate limits come later.
            if len(self._windows) > 10_000:
                self._windows = {
                    item_key: item_window
                    for item_key, item_window in self._windows.items()
                    if item_window and item_window[-1] > cutoff
                }
            return True


async def _read_limited_body(request: Request, maximum_bytes: int) -> bytes:
    declared_size = request.headers.get("content-length")
    if declared_size:
        try:
            if int(declared_size) > maximum_bytes:
                raise HTTPException(status_code=413, detail="Webhook body too large")
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length") from None
    parts: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > maximum_bytes:
            raise HTTPException(status_code=413, detail="Webhook body too large")
        parts.append(chunk)
    return b"".join(parts)


def _webhook_client_key(request: Request) -> str:
    # Do not trust forwarded headers unless a dedicated trusted-proxy setting
    # is introduced. LINE's source IP is still useful as a local coarse guard.
    return str(request.client.host if request.client else "unknown")


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or Settings()
    webhook_rate_limiter = WebhookRateLimiter(
        resolved_settings.webhook_rate_limit_per_minute
    )
    download_rate_limiter = WebhookRateLimiter(
        resolved_settings.download_rate_limit_per_minute
    )
    configure_application_logging(
        resolved_settings.log_level,
        json_logs=resolved_settings.json_logs,
        # r152: also kept on the SSD -- the journal holds about four days.
        folder=Path(resolved_settings.data_dir) / "logs",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    resolved_settings.ensure_directories()
    metrics = RuntimeMetrics()

    database = (
        PostgresDatabase(resolved_settings)
        if resolved_settings.uses_postgres
        else Database(resolved_settings.database_path)
    )
    database.initialize()
    command_cleanup = database.cleanup_bot_command_artifacts()
    if command_cleanup["cached_commands"] or command_cleanup["deleted_notes"]:
        LOGGER.warning(
            "Removed cached bot commands=%s accidental_notes=%s",
            command_cleanup["cached_commands"],
            command_cleanup["deleted_notes"],
        )
    line = LineClient(
        resolved_settings.line_channel_secret,
        resolved_settings.line_channel_access_token,
        resolved_settings.max_file_bytes,
    )
    telegram = TelegramClient(
        resolved_settings.telegram_bot_token,
        resolved_settings.telegram_storage_chat_id,
        resolved_settings.max_file_bytes,
    )
    gemini = GeminiService(
        resolved_settings.gemini_api_key,
        resolved_settings.gemini_model,
        resolved_settings.gemini_embedding_model,
        1024,
    )
    cloudflare = CloudflareService(
        resolved_settings.cloudflare_account_id,
        resolved_settings.resolved_cloudflare_api_token,
        resolved_settings.cloudflare_model,
        resolved_settings.cloudflare_embedding_model,
        vision_model=resolved_settings.cloudflare_vision_model,
    )
    local_embedding = LocalEmbeddingService(
        resolved_settings.local_embedding_base_url,
        resolved_settings.local_embedding_model,
        resolved_settings.local_embedding_dimensions,
    )
    groq = (
        GroqService(
            resolved_settings.groq_api_key,
            resolved_settings.groq_vision_model,
            text_model=resolved_settings.groq_text_model,
            understanding_model=resolved_settings.groq_understanding_model,
            understanding_fallback_model=(
                resolved_settings.groq_understanding_fallback_model
            ),
        )
        if resolved_settings.groq_api_key
        else None
    )
    ai = AIService(
        cloudflare,
        gemini,
        groq,
        embedding_provider=resolved_settings.embedding_provider,
        local_embedding=local_embedding,
        understanding_provider=resolved_settings.understanding_provider,
        lookups=resolved_settings.lookups,
    )
    shadow_ai: AIService | None = None
    shadow_search: SearchService | None = None
    if resolved_settings.embedding_shadow_percent > 0:
        shadow_cloudflare = CloudflareService(
            resolved_settings.cloudflare_account_id,
            resolved_settings.resolved_cloudflare_api_token,
            resolved_settings.cloudflare_model,
            resolved_settings.cloudflare_embedding_model,
            vision_model=resolved_settings.cloudflare_vision_model,
        )
        shadow_local_embedding = LocalEmbeddingService(
            resolved_settings.local_embedding_base_url,
            resolved_settings.local_embedding_model,
            resolved_settings.local_embedding_dimensions,
        )
        shadow_ai = AIService(
            shadow_cloudflare,
            gemini,
            embedding_provider="local",
            local_embedding=shadow_local_embedding,
        )
        shadow_search = SearchService(database, shadow_ai)
    web = FirecrawlService(
        resolved_settings.firecrawl_api_key,
        resolved_settings.firecrawl_api_url,
    )
    signer = DownloadSigner(
        resolved_settings.download_signing_key,
        resolved_settings.download_link_ttl_seconds,
    )
    thumb_signer = thumbnail_signer(resolved_settings)
    # Entries expire on the same schedule as the signed link itself, since a
    # cached file is useless once its link can no longer be opened.
    download_cache = DownloadCache(
        resolved_settings.download_cache_dir,
        resolved_settings.download_link_ttl_seconds,
    )
    search = SearchService(database, ai)
    def build_processor() -> Processor:
        return Processor(
            resolved_settings,
            database,
            line,
            telegram,
            ai,
            search,
            signer,
            web,
            download_cache=download_cache,
            shadow_search=shadow_search,
        )

    processors = [
        build_processor() for _ in range(resolved_settings.worker_concurrency)
    ]
    processor = processors[0]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # SQLite has no LISTEN/NOTIFY; both loops keep their original
        # fixed-interval poll unchanged (wake_event=None) in that mode,
        # including in tests. Each loop gets its own event/channel/listener
        # task so one loop's notifications never wake the other.
        is_postgres = isinstance(database, PostgresDatabase)
        job_wake_event = asyncio.Event() if is_postgres else None
        storage_cleanup_wake_event = asyncio.Event() if is_postgres else None
        reminder_wake_event = asyncio.Event() if is_postgres else None
        job_notify_listener_task = (
            asyncio.create_task(
                _notify_listener_loop(
                    resolved_settings,
                    resolved_settings.database_url,
                    resolved_settings.job_notify_channel,
                    job_wake_event,
                ),
                name="job-notify-listener",
            )
            if job_wake_event is not None
            else None
        )
        storage_cleanup_notify_listener_task = (
            asyncio.create_task(
                _notify_listener_loop(
                    resolved_settings,
                    resolved_settings.database_url,
                    resolved_settings.storage_cleanup_notify_channel,
                    storage_cleanup_wake_event,
                ),
                name="storage-cleanup-notify-listener",
            )
            if storage_cleanup_wake_event is not None
            else None
        )
        reminder_notify_listener_task = (
            asyncio.create_task(
                _notify_listener_loop(
                    resolved_settings,
                    resolved_settings.database_url,
                    resolved_settings.reminder_notify_channel,
                    reminder_wake_event,
                ),
                name="reminder-notify-listener",
            )
            if reminder_wake_event is not None
            else None
        )
        worker_tasks = [
            asyncio.create_task(
                _worker_loop(
                    resolved_settings,
                    database,
                    worker,
                    metrics=metrics,
                    wake_event=job_wake_event,
                ),
                name=f"notebook-worker-{index + 1}",
            )
            for index, worker in enumerate(processors)
        ]
        reminder_task = asyncio.create_task(
            _reminder_loop(
                resolved_settings,
                database,
                line,
                metrics=metrics,
                wake_event=reminder_wake_event,
            ),
            name="reminder-worker",
        )
        storage_cleanup_task = asyncio.create_task(
            _storage_cleanup_loop(
                resolved_settings,
                database,
                telegram,
                wake_event=storage_cleanup_wake_event,
            ),
            name="storage-cleanup-worker",
        )
        index_maintenance_task = asyncio.create_task(
            _run_index_maintenance(database, ai, telegram, resolved_settings),
            name="embedding-index-maintenance",
        )
        reread_task = asyncio.create_task(
            _reread_loop(database, ai, telegram), name="content-reread"
        )
        deletion_task = asyncio.create_task(
            _data_deletion_loop(resolved_settings, database, telegram, line),
            name="data-deletion",
        )
        group_context_cleanup_task = asyncio.create_task(
            _group_context_cleanup_loop(resolved_settings, database),
            name="group-context-cleanup",
        )
        download_cache_cleanup_task = asyncio.create_task(
            _download_cache_cleanup_loop(download_cache),
            name="download-cache-cleanup",
        )
        notify_listener_tasks = [
            task
            for task in (
                job_notify_listener_task,
                storage_cleanup_notify_listener_task,
                reminder_notify_listener_task,
            )
            if task is not None
        ]
        app.state.worker_task = worker_tasks[0]
        app.state.worker_tasks = worker_tasks
        app.state.reminder_task = reminder_task
        app.state.storage_cleanup_task = storage_cleanup_task
        app.state.index_maintenance_task = index_maintenance_task
        app.state.group_context_cleanup_task = group_context_cleanup_task
        app.state.download_cache_cleanup_task = download_cache_cleanup_task
        app.state.notify_listener_tasks = notify_listener_tasks
        app.state.background_tasks = [
            *worker_tasks,
            reminder_task,
            storage_cleanup_task,
            index_maintenance_task,
            reread_task,
            deletion_task,
            group_context_cleanup_task,
            download_cache_cleanup_task,
            *notify_listener_tasks,
        ]
        try:
            yield
        finally:
            for worker_task in worker_tasks:
                worker_task.cancel()
            reminder_task.cancel()
            storage_cleanup_task.cancel()
            index_maintenance_task.cancel()
            reread_task.cancel()
            deletion_task.cancel()
            group_context_cleanup_task.cancel()
            download_cache_cleanup_task.cancel()
            for notify_listener_task in notify_listener_tasks:
                notify_listener_task.cancel()
            await asyncio.gather(
                *worker_tasks,
                reminder_task,
                storage_cleanup_task,
                index_maintenance_task,
                reread_task,
                deletion_task,
                group_context_cleanup_task,
                download_cache_cleanup_task,
                *notify_listener_tasks,
                return_exceptions=True,
            )
            if hasattr(database, "close"):
                database.close()
            await asyncio.gather(ai.close(), web.close(), line.close(), telegram.close())
            if shadow_ai is not None:
                await shadow_ai.close()

    app = FastAPI(
        title="LINE AI Notebook",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = resolved_settings
    app.state.database = database
    app.state.line = line
    app.state.telegram = telegram
    app.state.gemini = gemini
    app.state.cloudflare = cloudflare
    app.state.local_embedding = local_embedding
    app.state.ai = ai
    app.state.shadow_ai = shadow_ai
    app.state.shadow_search = shadow_search
    app.state.web = web
    app.state.signer = signer
    app.state.download_cache = download_cache
    app.state.processor = processor
    app.state.processors = processors
    app.state.webhook_rate_limiter = webhook_rate_limiter
    app.state.download_rate_limiter = download_rate_limiter
    app.state.metrics = metrics

    @app.get("/live")
    async def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        background_tasks = getattr(app.state, "background_tasks", [])
        # Some startup maintenance is deliberately one-shot (for example
        # embedding index repair).  A completed task is healthy when it
        # returned normally; readiness must fail only for an uncancelled task
        # that actually terminated with an exception.
        unhealthy = [
            task.get_name()
            for task in background_tasks
            if task.done() and not task.cancelled() and task.exception() is not None
        ]
        if unhealthy:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "unhealthy_tasks": unhealthy},
            )
        return JSONResponse(content={"status": "ready"})

    @app.get("/metrics")
    async def prometheus_metrics(request: Request) -> PlainTextResponse:
        if not resolved_settings.metrics_enabled:
            raise HTTPException(status_code=404, detail="Not found")
        provided = request.headers.get("x-metrics-token", "")
        if not hmac.compare_digest(provided, resolved_settings.metrics_auth_token):
            raise HTTPException(status_code=401, detail="Unauthorized")
        return PlainTextResponse(
            metrics.prometheus(), media_type="text/plain; version=0.0.4"
        )

    @app.post("/line/webhook")
    async def line_webhook(request: Request) -> JSONResponse:
        request_id = str(request.headers.get("x-request-id") or uuid4())[:128]
        with log_context(request_id=request_id):
            metrics.increment("webhook_requests_total")
            if not await webhook_rate_limiter.allow(_webhook_client_key(request)):
                metrics.increment("webhook_rate_limited_total")
                raise HTTPException(status_code=429, detail="Too many webhook requests")
            body = await _read_limited_body(
                request, resolved_settings.max_webhook_body_bytes
            )
            signature = request.headers.get("x-line-signature")
            if not line.verify_signature(body, signature):
                metrics.increment("webhook_invalid_signature_total")
                raise HTTPException(status_code=400, detail="Invalid LINE signature")
            try:
                payload = json.loads(body)
            except json.JSONDecodeError as error:
                metrics.increment("webhook_invalid_json_total")
                raise HTTPException(status_code=400, detail="Invalid JSON") from error
            for event in payload.get("events", []):
                if not isinstance(event, dict):
                    continue
                scope_id = response_target(event)
                if not scope_id:
                    metrics.increment("webhook_unscoped_event_total")
                    continue
                event_id = str(event.get("webhookEventId") or "")
                if not event_id:
                    event_id = (
                        f"{event.get('type', 'event')}:{event.get('timestamp', 0)}:{scope_id}"
                    )
                inserted = database.enqueue_event(
                    event_id,
                    {
                        "raw_webhook": True,
                        "event": event,
                        "request_id": request_id,
                    },
                )
                metric = (
                    "webhook_events_enqueued_total"
                    if inserted
                    else "webhook_events_duplicate_total"
                )
                metrics.increment(metric)
            # The LINE platform only needs this durable acknowledgement. All LINE,
            # AI, cache, and group-member network calls are dispatched by workers.
            return JSONResponse({"ok": True})

    @app.get("/download/{token}")
    async def download(token: str) -> Response:
        if not await download_rate_limiter.allow(token):
            metrics.increment("download_rate_limited_total")
            raise HTTPException(status_code=429, detail="Too many requests for this link")
        note = _authorized_note(database, signer, token)
        file_id = note.get("telegram_file_id")
        if not file_id:
            raise HTTPException(status_code=404, detail="This note has no file")
        mime_type = note.get("mime_type") or "application/octet-stream"
        file_name = _safe_download_name(note.get("file_name") or f"note-{note['id']}")

        # A file that was just delivered as a link is often prefetched onto
        # local disk in the background (see Processor._prefetch_download)
        # right after the link was sent, so a click shortly after can be
        # served instantly from here instead of round-tripping to Telegram.
        cached_path = await asyncio.to_thread(download_cache.get, int(note["id"]))
        if cached_path is not None:
            return FileResponse(
                cached_path,
                media_type=mime_type,
                filename=file_name,
                headers={"Cache-Control": "private, no-store"},
            )

        # Resolve and size-check the file before the response starts, so a
        # bad file id or an oversized file still fails with a clean error
        # instead of a stream that begins and then breaks.
        file_path = await telegram.resolve_file(file_id)

        async def body() -> AsyncIterator[bytes]:
            # Stream Telegram's response straight through instead of
            # buffering the whole file on the Pi first, so the client starts
            # receiving bytes immediately rather than waiting for the whole
            # file to finish downloading here.
            async with telegram.open_file_stream(file_path) as chunks:
                async for chunk in chunks:
                    yield chunk

        return StreamingResponse(
            body(),
            media_type=mime_type,
            headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(file_name)}",
                "Cache-Control": "private, no-store",
            },
        )

    @app.get("/export/{token}")
    async def data_export_file(token: str) -> Response:
        """r166: the ZIP of 「…」, for the link's day."""

        if not await download_rate_limiter.allow(token):
            raise HTTPException(status_code=429, detail="Too many requests for this link")
        try:
            claims = export_signer(resolved_settings).verify(token)
        except DownloadTokenError as error:
            raise HTTPException(status_code=403, detail="This link is not valid") from error
        path = export_path(resolved_settings, str(claims["user_id"]), int(claims["note_id"]))
        if not path.exists():
            raise HTTPException(status_code=404, detail="This export is gone")
        stamp = datetime.fromtimestamp(int(claims["note_id"]), TAIPEI)
        return FileResponse(
            path,
            media_type="application/zip",
            filename=f"nota-{stamp:%Y%m%d-%H%M}.zip",
            headers={"Cache-Control": "private, no-store"},
        )

    @app.get("/preview/{token}")
    async def preview(token: str) -> Response:
        if not await download_rate_limiter.allow(token):
            metrics.increment("download_rate_limited_total")
            raise HTTPException(status_code=429, detail="Too many requests for this link")
        note = _authorized_note(database, signer, token)
        if not str(note.get("mime_type") or "").startswith("image/"):
            raise HTTPException(status_code=415, detail="Preview is only available for images")
        file_id = note.get("telegram_file_id")
        if not file_id:
            raise HTTPException(status_code=404, detail="This note has no image")
        content, _ = await telegram.get_file_bytes(file_id)
        image = Image.open(io.BytesIO(content))
        image.thumbnail((1024, 1024))
        if image.mode not in {"RGB", "L"}:
            background = Image.new("RGB", image.size, "white")
            if "A" in image.getbands():
                background.paste(image, mask=image.getchannel("A"))
            else:
                background.paste(image)
            image = background
        elif image.mode == "L":
            image = image.convert("RGB")
        output = io.BytesIO()
        quality = 86
        while True:
            output.seek(0)
            output.truncate(0)
            image.save(output, format="JPEG", quality=quality, optimize=True)
            if output.tell() <= 950_000 or quality <= 45:
                break
            quality -= 10
        return Response(
            content=output.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, no-store"},
        )

    @app.get("/icons/{name}")
    async def card_icon(name: str) -> Response:
        path = ICON_DIR / name
        if not ICON_NAME_RE.fullmatch(name) or not path.is_file():
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(
            path,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=604800"},
        )

    async def waiting_reminder(token: str) -> dict | None:
        """The reminder a 「…」 link names while it still waits to be
        sent; None when it does not (cancelled, sent, another chat)."""

        if not await download_rate_limiter.allow(token):
            metrics.increment("download_rate_limited_total")
            raise HTTPException(status_code=429, detail="Too many requests for this link")
        try:
            payload = calendar_signer(resolved_settings).verify(token)
        except DownloadTokenError as error:
            raise HTTPException(status_code=403, detail="這個行事曆連結無效或已過期") from error
        reminder = await asyncio.to_thread(
            database.get_reminder, int(payload["note_id"]), str(payload["user_id"])
        )
        if not reminder or reminder.get("status") not in {"scheduled", "queued"}:
            return None
        return reminder

    def calendar_event(reminder: dict) -> Response:
        target = Processor._reminder_row_target_label(reminder)
        body = reminder_ics(reminder, now=datetime.now(UTC), target=target)
        name = f"nota-reminder-{int(reminder['id'])}.ics"
        return Response(
            content=body,
            media_type="text/calendar; charset=utf-8",
            headers={
                "Content-Disposition": f'inline; filename="{name}"',
                "Cache-Control": "private, no-store",
            },
        )

    calendar_gone = "這個提醒已經取消或已經提醒過了。"

    @app.get("/calendar/feed/{token}.ics")
    async def calendar_feed(token: str, request: Request) -> Response:
        # r128: one person's own calendar subscription -- the reminders of
        # their own chat with Nota, never a group's. r139: only the ones they
        # added (加入行事曆); dated to-dos no longer go in.
        if not await download_rate_limiter.allow(token):
            metrics.increment("download_rate_limited_total")
            raise HTTPException(status_code=429, detail="Too many requests for this link")
        owner = feed_owner(resolved_settings, token)
        if owner is None:
            raise HTTPException(status_code=403, detail="這個行事曆訂閱網址無效")
        now = datetime.now(UTC)
        since = now - timedelta(days=FEED_HISTORY_DAYS)
        reminders = await asyncio.to_thread(
            database.calendar_reminders, owner, since, MAX_FEED_EVENTS
        )
        body = feed_ics(reminders, now=now, target_of=Processor._reminder_row_target_label)
        agent = request.headers.get("user-agent", "")
        if is_calendar_client(agent):
            # r129: subscribed -- the reminder cards say so from now on.
            try:
                await asyncio.to_thread(
                    database.set_conversation_context,
                    owner,
                    FEED_SEEN_KEY,
                    {"agent": agent[:80], "at": now.isoformat()},
                )
            except Exception:
                LOGGER.warning("Could not note the calendar subscription", exc_info=True)
        return Response(
            content=body,
            media_type="text/calendar; charset=utf-8",
            headers={
                "Content-Disposition": 'inline; filename="nota.ics"',
                "Cache-Control": "private, no-store",
            },
        )

    # r126: cards link the .ics itself; those already sent keep working.
    @app.get("/calendar/{token}.ics")
    async def reminder_calendar_file(token: str) -> Response:
        reminder = await waiting_reminder(token)
        if not reminder:
            return PlainTextResponse(calendar_gone, status_code=410)
        return calendar_event(reminder)

    @app.get("/calendar/{token}/event")
    async def reminder_calendar_event(token: str) -> Response:
        # r127: the event the page hands to the browser (no .ics in the path).
        reminder = await waiting_reminder(token)
        if not reminder:
            return PlainTextResponse(calendar_gone, status_code=410)
        return calendar_event(reminder)

    @app.get("/calendar/{token}")
    async def reminder_calendar_page(token: str) -> Response:
        # r127: 「…」 opens this page in the phone's own browser.
        reminder = await waiting_reminder(token)
        if not reminder:
            return PlainTextResponse(calendar_gone, status_code=410)
        page = calendar_page(
            reminder,
            event_path=f"/calendar/{token}/event",
            when=format_due_at(reminder["due_at"]),
        )
        return HTMLResponse(page, headers={"Cache-Control": "private, no-store"})

    @app.get("/thumb/{token}")
    async def card_thumbnail(token: str) -> Response:
        # r107: the photo on a card. Only the small copy, only for a photo
        # still saved, only with a thumbnail link (not a download link).
        if not await download_rate_limiter.allow(token):
            metrics.increment("download_rate_limited_total")
            raise HTTPException(status_code=429, detail="Too many requests for this link")
        note = _authorized_note(database, thumb_signer, token)
        if not str(note.get("mime_type") or "").startswith("image/"):
            raise HTTPException(status_code=415, detail="Only photos have thumbnails")
        folder = thumbnail_dir(resolved_settings)
        data = await asyncio.to_thread(read_thumbnail, folder, int(note["id"]))
        if data is None:
            file_id = note.get("telegram_file_id")
            if not file_id:
                raise HTTPException(status_code=404, detail="This note has no image")
            content, _ = await telegram.get_file_bytes(file_id)
            data, _, _ = await asyncio.to_thread(make_thumbnail, content)
            await asyncio.to_thread(write_thumbnail, folder, int(note["id"]), data)
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=604800"},
        )

    @app.get("/art/{token}")
    async def card_art(token: str) -> Response:
        # r136: a ledger card's rolling amount or growing bar. The token is
        # Nota's own signed description of it (numbers only, no note), so
        # nothing else can be drawn here; a drawn image is kept on the Pi.
        if not await download_rate_limiter.allow(token):
            metrics.increment("download_rate_limited_total")
            raise HTTPException(status_code=429, detail="Too many requests for this link")
        spec = read_token(resolved_settings.download_signing_key, token)
        if spec is None:
            raise HTTPException(status_code=404, detail="Not found")
        try:
            data = await asyncio.to_thread(cached, art_dir(resolved_settings), token, spec)
        except (KeyError, IndexError, TypeError, ValueError):
            raise HTTPException(status_code=404, detail="Not found") from None
        return Response(
            content=data,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    return app


def _cache_group_event(
    event: dict,
    database: Database,
    ttl_seconds: int,
) -> dict | None:
    message = event.get("message") or {}
    source = event.get("source") or {}
    scope_id = response_target(event)
    message_id = str(message.get("id") or "")
    sender_user_id = str(source.get("userId") or "")
    message_type = str(message.get("type") or "")
    if (
        not scope_id
        or not message_id
        or not sender_user_id
        or message_type not in {"text", "image", "file", "audio", "video", "sticker"}
    ):
        return None
    return database.cache_chat_message(
        scope_id=scope_id,
        sender_user_id=sender_user_id,
        line_message_id=message_id,
        webhook_event_id=str(event.get("webhookEventId") or "") or None,
        message_type=message_type,
        text_content=str(message.get("text") or ""),
        file_name=str(message.get("fileName") or "") or None,
        file_size=int(message.get("fileSize") or 0) or None,
        payload=compact_group_event(event),
        ttl_seconds=ttl_seconds,
    )


def _group_continuation_state(
    database: Database,
    scope_id: str,
    sender_user_id: str,
    ttl_seconds: int,
) -> dict | None:
    """Return the assistant's pending question for this sender, if any.

    "Active dialogue" must mean the assistant asked this specific person
    something and is still waiting for their answer -- only then is an
    unmentioned reply from them plausibly directed at the assistant rather
    than at the other humans in the group.

    _record_assistant_response() stores this row for both "clarifying"
    (the assistant asked something) and "completed" (the assistant finished
    and said so) outcomes. Both are kept on write so that a later
    "completed" reply overwrites -- and therefore closes -- an earlier
    pending question. Only "clarifying" is treated as still-open here: a
    finished answer is the end of an exchange, not an invitation for the
    sender's next unrelated group message to be read as a follow-up.
    """

    if not sender_user_id or not hasattr(database, "get_conversation_context"):
        return None
    try:
        state = database.get_conversation_context(
            scope_id,
            group_continuation_key(sender_user_id),
            max_age_minutes=max(1, (ttl_seconds + 59) // 60),
        )
    except Exception:
        LOGGER.info("Could not load group continuation state", exc_info=True)
        return None
    if not isinstance(state, dict):
        return None
    if str(state.get("last_action_status") or "") != "clarifying":
        return None
    return state


async def _remember_event_members(
    event: dict,
    database: Database,
    line: LineClient,
    *,
    sync_all: bool = True,
    include_sender: bool = True,
) -> None:
    source = event.get("source") or {}
    source_type = str(source.get("type") or "")
    scope_id = response_target(event)
    if source_type not in {"group", "room"} or not scope_id:
        return
    known = {
        str(item["member_user_id"]): item for item in database.list_chat_members(scope_id)
    }
    if not known and sync_all:
        await _sync_chat_members(event, database, line)
        known = {
            str(item["member_user_id"]): item
            for item in database.list_chat_members(scope_id)
        }
    candidates: dict[str, str] = {}
    sender_user_id = str(source.get("userId") or "")
    if include_sender and sender_user_id:
        candidates[sender_user_id] = str(
            (known.get(sender_user_id) or {}).get("display_name") or ""
        )
    message = event.get("message") or {}
    for mention in user_mentions(message):
        candidates[str(mention["user_id"])] = str(mention.get("display_name") or "")
    for member in (event.get("joined") or {}).get("members") or []:
        if isinstance(member, dict) and member.get("type") == "user":
            member_id = str(member.get("userId") or "")
            if member_id:
                candidates[member_id] = ""

    # Each profile fetch is independent (no shared state read between
    # iterations besides the final known/database writes below, which don't
    # depend on fetch order), so fetching them concurrently instead of one
    # at a time only changes how long a group message with several
    # unresolved names takes to enrich, not what gets enriched or how a
    # failure is handled (r30).
    missing_name_ids = [
        member_id for member_id, display_name in candidates.items() if not display_name
    ]

    async def _fetch_profile(member_id: str) -> tuple[str, dict | None]:
        try:
            return member_id, await line.get_chat_member_profile(
                source_type, scope_id, member_id
            )
        except Exception:
            return member_id, None

    fetched_profiles = dict(
        await asyncio.gather(*(_fetch_profile(member_id) for member_id in missing_name_ids))
    )

    for member_id, display_name in candidates.items():
        if not display_name:
            profile = fetched_profiles.get(member_id)
            if profile is None:
                LOGGER.info("Could not load LINE member profile for current event")
                continue
            display_name = str(profile.get("displayName") or "")
        if member_id in known:
            continue
        try:
            database.upsert_chat_member(scope_id, member_id, display_name)
        except Exception:
            # Member enrichment is optional. A stale/hidden identity row must
            # not turn an otherwise valid group command into a failed job.
            LOGGER.warning(
                "Could not persist LINE member profile for scope %s",
                scope_id,
                exc_info=True,
            )
        else:
            known[member_id] = {
                "member_user_id": member_id,
                "display_name": display_name,
            }


async def _sync_chat_members(
    event: dict,
    database: Database,
    line: LineClient,
) -> None:
    source = event.get("source") or {}
    source_type = str(source.get("type") or "")
    scope_id = response_target(event)
    if source_type not in {"group", "room"} or not scope_id:
        return
    try:
        member_ids = await line.list_chat_member_ids(source_type, scope_id)
    except Exception:
        LOGGER.info("LINE account cannot enumerate all members; using observed members")
        return

    # Same reasoning as _remember_event_members: each profile fetch is
    # independent, so concurrent fetch only changes how long this full-sync
    # takes, not what gets synced or how a failure is handled (r30).
    async def _fetch_profile(member_id: str) -> tuple[str, dict | None]:
        try:
            return member_id, await line.get_chat_member_profile(
                source_type, scope_id, member_id
            )
        except Exception:
            return member_id, None

    fetched_profiles = await asyncio.gather(
        *(_fetch_profile(member_id) for member_id in member_ids)
    )
    for member_id, profile in fetched_profiles:
        if profile is None:
            LOGGER.info("Could not load one LINE member profile")
            continue
        try:
            database.upsert_chat_member(
                scope_id,
                member_id,
                str(profile.get("displayName") or ""),
            )
        except Exception:
            # One inaccessible/stale identity must not abort the rest of the
            # group-member refresh or the current user command.
            LOGGER.warning(
                "Could not persist one LINE group member for scope %s",
                scope_id,
                exc_info=True,
            )


async def _group_context_cleanup_loop(
    settings: Settings,
    database: Database,
) -> None:
    while True:
        try:
            remove_old_exports(settings)  # r166: a data export lives a day
            for cached_path in database.cleanup_expired_chat_context():
                Path(cached_path).unlink(missing_ok=True)
            files = [
                path
                for path in settings.group_context_dir.rglob("*")
                if path.is_file()
            ]
            total = sum(path.stat().st_size for path in files)
            if total > settings.group_context_max_bytes:
                for path in sorted(files, key=lambda item: item.stat().st_mtime):
                    size = path.stat().st_size
                    path.unlink(missing_ok=True)
                    database.clear_cached_chat_path(str(path))
                    total -= size
                    if total <= settings.group_context_max_bytes:
                        break
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Group context cleanup failed")
        await asyncio.sleep(600)


REREAD_EVERY_SECONDS = 600
REREAD_TRIES = 3


DELETION_EVERY_SECONDS = 600


async def _data_deletion_loop(
    settings: Settings,
    database: Database,
    telegram: TelegramClient,
    line: LineClient,
    *,
    every: float = DELETION_EVERY_SECONDS,
    rounds: int | None = None,
) -> None:
    """r167: carry out the 「…」 requests whose week is up,
    every ten minutes. `rounds` ends the loop (tests)."""

    from app.data_deletion import run_due_deletions

    done = 0
    while rounds is None or done < rounds:
        try:
            await run_due_deletions(database, telegram, line, settings)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("The data deletion check failed")
        done += 1
        if rounds is not None and done >= rounds:
            return
        await asyncio.sleep(every)


async def _reread_loop(
    database: Database,
    ai: AIService,
    telegram: TelegramClient,
    *,
    every: float = REREAD_EVERY_SECONDS,
    rounds: int | None = None,
) -> None:
    """r155: photos and files whose content was not (fully) read are read
    again every ten minutes, waiting out a busy Groq; they used to wait for
    the next restart (the Pi had gone nine days without one). A note is
    tried at most REREAD_TRIES times a run, so one no model reads does not
    call them forever. `rounds` ends the loop (tests)."""

    tries: dict[int, int] = {}
    done = 0
    while rounds is None or done < rounds:
        done += 1
        await asyncio.sleep(every)
        try:
            waiting = await asyncio.to_thread(notes_waiting_for_analysis, database)
            due = [note for note in waiting if tries.get(int(note["id"]), 0) < REREAD_TRIES]
            if not due:
                continue
            for note in due:
                tries[int(note["id"])] = tries.get(int(note["id"]), 0) + 1
            summary = await reindex_stale_notes(database, ai, telegram=telegram)
            LOGGER.info(
                "Content re-read waiting=%s reanalyzed=%s", len(due), summary.reanalyzed
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Content re-read failed")


async def _download_cache_cleanup_loop(download_cache: DownloadCache) -> None:
    while True:
        try:
            await asyncio.to_thread(download_cache.purge_expired)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Download cache cleanup failed")
        await asyncio.sleep(600)


async def _prepare_raw_webhook_payload(
    payload: dict,
    *,
    settings: Settings,
    database: Database,
    line: LineClient,
) -> dict | None:
    """Run legacy event preparation after the webhook has been acknowledged."""

    event = payload.get("event") or {}
    if not isinstance(event, dict):
        return None
    event_type = str(event.get("type") or "")
    reply_token = str(event.get("replyToken") or "")
    if event_type == "join" and is_group_chat(event):
        await _sync_chat_members(event, database, line)
        if reply_token:
            await line.reply_text(reply_token, "已加入群組，標註我才會回覆。")
        return None
    if event_type == "follow":
        if reply_token:
            await line.reply_text(reply_token, FEATURE_INTRODUCTION)
        return None

    source = event.get("source") or {}
    cache_only = False
    if is_group_chat(event):
        chat_id = response_target(event)
        if not chat_id:
            return None
        if event_type == "memberJoined":
            await _remember_event_members(event, database, line)
            return None
        if event_type == "unsend":
            unsent_id = str((event.get("unsend") or {}).get("messageId") or "")
            if unsent_id:
                cached_path = database.delete_cached_chat_message(chat_id, unsent_id)
                if cached_path:
                    Path(cached_path).unlink(missing_ok=True)
        elif event_type == "message":
            message = event.get("message") or {}
            message_type = str(message.get("type") or "")
            bot_command = message_type == "text" and is_bot_mentioned(message)
            sender_user_id = str(source.get("userId") or "")
            previous_reference = None
            continuation_state = None
            quote_id = quoted_message_id(message)
            if not bot_command:
                if message_type == "text":
                    try:
                        if quote_id:
                            previous_reference = database.get_cached_chat_message(
                                chat_id, quote_id
                            )
                            if (
                                previous_reference is not None
                                and str(previous_reference.get("sender_user_id") or "")
                                != sender_user_id
                            ):
                                # A LINE reply-quote is evidence of who the
                                # sender is replying to, not evidence that the
                                # message is directed at the assistant. Only
                                # a quote of the sender's own earlier message
                                # (e.g. continuing something they referenced)
                                # counts as an implicit continuation signal;
                                # quoting someone else's message is a reply to
                                # that person.
                                previous_reference = None
                        else:
                            previous_reference = database.latest_cached_chat_message(
                                chat_id,
                                sender_user_id,
                                exclude_message_id=str(message.get("id") or ""),
                                within_seconds=settings.group_handoff_ttl_seconds,
                            )
                    except Exception:
                        LOGGER.info(
                            "Could not load a recent group context candidate",
                            exc_info=True,
                        )
                    continuation_state = _group_continuation_state(
                        database,
                        chat_id,
                        sender_user_id,
                        settings.group_handoff_ttl_seconds,
                    )
                try:
                    # Keep only short-lived message metadata.  Attachments are
                    # downloaded later, after a continuation gate accepts them.
                    _cache_group_event(
                        event,
                        database,
                        settings.group_handoff_ttl_seconds,
                    )
                except Exception:
                    # An unsolicited group message must never turn a context
                    # bookkeeping failure into a user-facing error reply.
                    LOGGER.warning(
                        "Could not record an unsolicited group context message",
                        exc_info=True,
                    )
            if bot_command:
                prepared_event = group_message_for_processing(event)
                if prepared_event is None:
                    return None
                explicit_member_mentions = bool(prepared_event.get("_mention_targets"))
                await _remember_event_members(
                    event,
                    database,
                    line,
                    sync_all=not explicit_member_mentions,
                    include_sender=not explicit_member_mentions,
                )
                prepared_text = str(
                    (prepared_event.get("message") or {}).get("text") or ""
                ).strip()
                if not prepared_event.get("_mention_targets"):
                    named_members = database.members_named_in_text(chat_id, prepared_text)
                    if len(named_members) == 1:
                        member = named_members[0]
                        prepared_event["_plain_person_target"] = {
                            "user_id": str(member["member_user_id"]),
                            "display_name": str(member["display_name"]),
                            "source": "name",
                        }

                reference = None
                quoted_note_id = None
                quoted_reminder_id = None
                if quote_id:
                    reference = database.get_cached_chat_message(chat_id, quote_id)
                    if reference is None and hasattr(
                        database, "get_outbound_note_message"
                    ):
                        quoted_note_id = database.get_outbound_note_message(
                            chat_id, quote_id
                        )
                    if reference is None and quoted_note_id is None:
                        quoted_reminder_id = _quoted_reminder_id(
                            database, chat_id, quote_id
                        )
                elif not prepared_text or is_reference_request(prepared_text):
                    reference = database.latest_cached_chat_message(
                        chat_id,
                        sender_user_id,
                        exclude_message_id=str(message.get("id") or ""),
                        within_seconds=settings.group_handoff_ttl_seconds,
                    )
                if reference is not None and is_save_request(prepared_text):
                    event = referenced_message_event(reference, command_event=prepared_event)
                    event["_force_save"] = True
                    database.mark_cached_chat_message_consumed(
                        chat_id,
                        str(reference["line_message_id"]),
                    )
                elif reference is not None:
                    prepared_event["_referenced_message"] = reference
                    event = prepared_event
                elif quoted_note_id is not None:
                    prepared_event["_quoted_note_id"] = quoted_note_id
                    event = prepared_event
                elif quoted_reminder_id is not None:
                    prepared_event["_quoted_reminder_id"] = quoted_reminder_id
                    event = prepared_event
                elif quote_id or is_reference_request(prepared_text):
                    if reply_token:
                        await line.reply_text(reply_token, "找不到可引用的聊天訊息。")
                    return None
                elif is_waiting_request(prepared_text):
                    database.set_pending_chat_action(
                        chat_id,
                        sender_user_id,
                        "save",
                        settings.group_handoff_ttl_seconds,
                    )
                    if reply_token:
                        await line.reply_text(reply_token, "收到，請傳送要儲存的內容。")
                    return None
                else:
                    event = prepared_event
            else:
                pending_action = database.pop_pending_chat_action(chat_id, sender_user_id)
                if pending_action is not None:
                    event = dict(event)
                    event["_force_save"] = True
                    database.mark_cached_chat_message_consumed(
                        chat_id,
                        str(message.get("id") or ""),
                    )
                elif message_type == "sticker":
                    return None
                elif message_type in {"image", "file", "audio", "video"}:
                    # Do not download or analyze unsolicited group media.  The
                    # metadata row above is enough for a later text follow-up
                    # to fetch the original on demand.
                    return None
                elif message_type == "text" and is_card_command(
                    str(message.get("text") or "")
                ):
                    # r104: a card button sends its command as the member
                    # who tapped it, without an @ mention. 「…」
                    # is Nota's own fixed shape, not how people talk to each
                    # other, so it goes through like a mentioned message.
                    pass
                elif message_type == "text":
                    prepared_text = str(message.get("text") or "").strip()
                    if (
                        previous_reference is None
                        and continuation_state is None
                    ) or not is_group_continuation_request(
                        prepared_text,
                        active_dialogue=continuation_state is not None,
                    ):
                        return None
                    prepared_event = dict(event)
                    prepared_event["_group_continuation"] = True
                    if previous_reference is not None:
                        prepared_event["_referenced_message"] = previous_reference
                    elif continuation_state is not None:
                        last_response = str(
                            continuation_state.get("last_response") or ""
                        ).strip()
                        if last_response:
                            prepared_event["_group_continuation_context"] = (
                                f"助理上一則回覆：{last_response[:1000]}"
                            )
                    event = prepared_event
                else:
                    return None
        elif event_type != "unsend" and not is_nota_postback(event):
            return None
    elif event_type not in {"message", "unsend"} and not is_nota_postback(event):
        # r106: a card's 改時間 picker answers with a postback; only
        # Nota's own (nota:…) get through.
        return None
    elif event_type == "message" and hasattr(database, "get_outbound_note_message"):
        message = event.get("message") or {}
        if str(message.get("type") or "") == "text":
            quote_id = quoted_message_id(message)
            if quote_id:
                direct_user_id = str(source.get("userId") or "")
                if direct_user_id:
                    quoted_note_id = database.get_outbound_note_message(
                        direct_user_id, quote_id
                    )
                    quoted_reminder_id = (
                        _quoted_reminder_id(database, direct_user_id, quote_id)
                        if quoted_note_id is None
                        else None
                    )
                    quoted_note: dict | None = None
                    quoted_message_text = ""
                    if quoted_note_id is None and hasattr(
                        database, "get_note_by_line_message"
                    ):
                        # In a direct chat LINE can quote the sender's own
                        # earlier text note.  That inbound message is not in
                        # outbound_note_messages, so without this fallback a
                        # short label such as "…" becomes a new,
                        # disconnected note instead of continuing the quoted
                        # application-number note.  Restrict this structural
                        # shortcut to text notes; quoted media still follows
                        # the ordinary search/save routing.
                        quoted_note = database.get_note_by_line_message(
                            quote_id, direct_user_id
                        )
                    if quoted_note_id is None and hasattr(
                        database, "get_conversation_turn_by_source_message_id"
                    ):
                        try:
                            quoted_turn = database.get_conversation_turn_by_source_message_id(
                                direct_user_id, quote_id
                            )
                        except Exception:
                            LOGGER.info(
                                "Could not resolve quoted direct-chat turn",
                                exc_info=True,
                            )
                        else:
                            if isinstance(quoted_turn, dict):
                                quoted_message_text = str(
                                    quoted_turn.get("content") or ""
                                ).strip()
                    if quoted_note is not None and str(
                        quoted_note.get("kind") or ""
                    ).casefold() == "text":
                        quoted_note_id = int(quoted_note["id"])
                    if quoted_note_id is not None:
                        event = dict(event)
                        event["_quoted_note_id"] = quoted_note_id
                    elif quoted_reminder_id is not None:
                        # A quote of Nota's own reminder confirmation: the
                        # reply is about that reminder (r96), not a search.
                        event = dict(event)
                        event["_quoted_reminder_id"] = quoted_reminder_id
                    else:
                        # A direct-chat quote can also point at an earlier
                        # user query (or a bot disambiguation reply) that was
                        # never a note.  Preserve that structural signal so
                        # Processor can treat a short follow-up as a search
                        # refinement when an active search is still open.
                        event = dict(event)
                        event["_quoted_direct_message"] = True
                        if quoted_message_text:
                            event["_quoted_message_text"] = quoted_message_text[:4000]
    return {"event": event, "cache_only": cache_only}


def _quoted_reminder_id(
    database: Database | PostgresDatabase, scope_id: str, quote_id: str
) -> int | None:
    """The reminder whose Nota confirmation a LINE quote-reply points at (r96)."""

    lookup = getattr(database, "get_outbound_reminder_message", None)
    if lookup is None:
        return None
    try:
        return lookup(scope_id, quote_id)
    except Exception:
        LOGGER.info("Could not resolve quoted reminder confirmation", exc_info=True)
        return None


async def _worker_loop(
    settings: Settings,
    database: Database,
    processor: Processor,
    *,
    metrics: RuntimeMetrics | None = None,
    wake_event: asyncio.Event | None = None,
) -> None:
    while True:
        job = database.claim_next_job(settings.max_job_attempts)
        if not job:
            if wake_event is not None:
                # PostgreSQL: claim_next_job() already ran, so there is
                # nothing to claim right now regardless of the event's state;
                # only wait on it to avoid the old fixed-interval poll. A stray
                # already-set event just returns immediately and we try again
                # next loop -- harmless, not a correctness dependency (see
                # run_notify_listener()'s docstring in app/postgres.py).
                try:
                    await asyncio.wait_for(
                        wake_event.wait(), timeout=settings.notify_wake_fallback_poll_seconds
                    )
                except TimeoutError:
                    pass
                else:
                    wake_event.clear()
                continue
            await asyncio.sleep(settings.worker_poll_seconds)
            continue
        if metrics is not None:
            metrics.increment("jobs_claimed_total")
            metrics.adjust_gauge("jobs_inflight", 1)
            metrics.observe_milliseconds(
                "job_queue_delay", _queue_delay_milliseconds(job.get("available_at"))
            )
        started = time.perf_counter()
        outcome = "completed"
        loading_task: asyncio.Task[None] | None = None
        lease_task: asyncio.Task[None] | None = None
        job_payload = job["payload"]
        with database.activate_job_context(job):
            try:
                if job_payload.get("raw_webhook"):
                    prepared = await _prepare_raw_webhook_payload(
                        job_payload,
                        settings=settings,
                        database=database,
                        line=processor.line,
                    )
                    if prepared is None:
                        database.complete_job(job["id"], lease_until=job.get("lease_until"))
                        continue
                    job_payload = prepared
                loading_sent = asyncio.Event()
                loading_task = _start_loading_renewal(
                    processor.line, job_payload, processor, first_call_done=loading_sent
                )
                lease_task = _start_job_lease_renewal(database, job)
                if loading_task is not None:
                    # The job's database work (and, since r90, the exact-lookup
                    # probe and search) is synchronous, so nothing else on this
                    # event loop -- including the loading request -- runs until
                    # the job's first network await. Let the first loading
                    # request finish before processing, bounded so a slow LINE
                    # API cannot hold up the reply.
                    try:
                        await asyncio.wait_for(
                            loading_sent.wait(), timeout=_LOADING_HEAD_START_SECONDS
                        )
                    except TimeoutError:
                        pass
                await processor.run_job(job_payload)
            except asyncio.CancelledError:
                database.fail_job(
                    job["id"],
                    job["attempts"],
                    "Worker cancelled",
                    settings.max_job_attempts,
                    lease_until=job.get("lease_until"),
                )
                raise
            except Exception as error:
                outcome = "failed"
                if metrics is not None:
                    metrics.increment("jobs_failed_total")
                LOGGER.exception("Job %s failed", job["id"])
                terminal = job["attempts"] >= settings.max_job_attempts
                database.fail_job(
                    job["id"],
                    job["attempts"],
                    str(error),
                    settings.max_job_attempts,
                    lease_until=job.get("lease_until"),
                )
                if terminal:
                    try:
                        await processor.notify_failure(job_payload, str(error))
                    except Exception:
                        LOGGER.exception("Failed to notify user about job %s", job["id"])
            else:
                database.complete_job(job["id"], lease_until=job.get("lease_until"))
                if metrics is not None:
                    metrics.increment("jobs_completed_total")
            finally:
                if lease_task:
                    lease_task.cancel()
                    try:
                        await lease_task
                    except asyncio.CancelledError:
                        pass
                if loading_task:
                    loading_task.cancel()
                    try:
                        await loading_task
                    except asyncio.CancelledError:
                        pass
                LOGGER.info(
                    "job_finished id=%s worker=%s outcome=%s elapsed_ms=%.1f",
                    job["id"],
                    asyncio.current_task().get_name() if asyncio.current_task() else "",
                    outcome,
                    (time.perf_counter() - started) * 1000,
                )
                if metrics is not None:
                    metrics.adjust_gauge("jobs_inflight", -1)
                    metrics.observe_milliseconds(
                        "job_duration", (time.perf_counter() - started) * 1000
                    )


async def _notify_listener_loop(
    settings: Settings,
    database_url: str,
    channel: str,
    wake_event: asyncio.Event,
) -> None:
    """Wake one idle worker loop on LISTEN/NOTIFY instead of a fixed poll.

    LISTEN is a blocking call with no asyncio equivalent in psycopg3, so the
    actual listening happens in a background thread; this coroutine only
    bridges each notification back onto the event loop. Workers still poll on
    a much longer fallback interval regardless of this task's health, so a
    stuck or disconnected listener degrades to the old polling behaviour
    rather than stalling pickup. Each NOTIFY-driven loop (job claiming,
    storage cleanup, ...) gets its own channel and its own instance of this
    task so one loop's traffic never wakes an unrelated one.
    """

    loop = asyncio.get_running_loop()
    stop_event = threading.Event()

    def on_notify() -> None:
        loop.call_soon_threadsafe(wake_event.set)

    try:
        await asyncio.to_thread(
            run_notify_listener,
            database_url,
            channel,
            on_notify,
            stop_event,
            connect_timeout_seconds=settings.database_connect_timeout_seconds,
        )
    finally:
        stop_event.set()


def _now_time_label() -> str:
    """「…」 -- the clock part of format_due_at, for 「…」."""

    return re.sub(r"^(?:今天|明天|後天|\d+月\d+日)", "", format_due_at(datetime.now(TAIPEI)))


# r162: a reminder sent this much after its time says so.
LATE_AFTER = timedelta(minutes=5)


def _late_note(available_at: object) -> str:
    """r162: '' or 「…」 for a delivery going out
    late -- the Pi was off or restarting, or the network down, when it was
    due (item 5 of the open-source comparison: AstrBot drops a missed one;
    Nota sends it, and now says how late). The cause is not guessed."""

    if available_at is None:
        return ""
    late_ms = _queue_delay_milliseconds(available_at)
    if late_ms < LATE_AFTER.total_seconds() * 1000:
        return ""
    if isinstance(available_at, datetime):
        scheduled = available_at
    else:
        scheduled = datetime.fromisoformat(str(available_at).replace("Z", "+00:00"))
    if scheduled.tzinfo is None:
        scheduled = scheduled.replace(tzinfo=UTC)
    minutes = int(late_ms // 60_000)
    if minutes < 60:
        late = f"{minutes} 分鐘"
    elif minutes < 24 * 60:
        late = f"{minutes // 60} 小時" + (f" {minutes % 60} 分" if minutes % 60 else "")
    else:
        hours = minutes // 60
        late = f"{hours // 24} 天" + (f" {hours % 24} 小時" if hours % 24 else "")
    return f"原本是{format_due_at(scheduled.astimezone(TAIPEI))}，晚了 {late}"


async def _push_reminder(
    line: LineClient, delivery: dict, settings: Settings
) -> tuple[dict | None, str]:
    """r107: a due reminder goes out as the 「…」 card. Its text stays
    the altText, and is what is sent when LINE refuses the card (400); any
    other failure is left to the delivery retry, same key, as before.
    r162: one going out late says when it was due. r173: what LINE answered,
    and the words, so a reply to the reminder can be read with it."""

    words = str(delivery["payload"]["text"])
    late = _late_note(delivery.get("available_at"))
    text = f"{words}\n（{late}）" if late else words
    retry_key = delivery["idempotency_key"]
    # r115: a repeating reminder's delivery names its series.
    rule = RepeatRule.from_dict(delivery["payload"].get("repeat"))
    series_id = delivery["payload"].get("reminder_id")
    card = None
    try:
        card = cards.reminder_due(
            text=words,
            time_label=_now_time_label(),
            snooze=cards.snooze_content(words),
            late=late,
            icon_base=settings.public_base_url,
            repeat=rule.label() if rule else "",
            reminder_id=int(series_id) if rule and series_id is not None else None,
        )
    except Exception:
        LOGGER.warning("Could not build the reminder card; sending the text", exc_info=True)
    if card is not None and cards.card_fits(card) and hasattr(line, "push_flex"):
        try:
            sent = await line.push_flex(
                delivery["user_id"], cards.flex_message(text, card), retry_key=retry_key
            )
            return sent, text
        except LineApiError as error:
            if error.status_code != 400:
                raise
            LOGGER.warning("LINE refused the reminder card; sending the text")
    return await line.push_text(delivery["user_id"], text, retry_key=retry_key), text


async def _reminder_loop(
    settings: Settings,
    database: Database,
    line: LineClient,
    *,
    metrics: RuntimeMetrics | None = None,
    wake_event: asyncio.Event | None = None,
) -> None:
    while True:
        try:
            delivery = database.claim_next_delivery(settings.max_reminder_attempts)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Failed to claim due reminder")
            await asyncio.sleep(settings.reminder_poll_seconds)
            continue
        if not delivery:
            if wake_event is not None:
                # PostgreSQL: a new/rescheduled delivery NOTIFYs this event,
                # but a due_at simply arriving is not a write anyone can
                # notify about, so this fallback timeout (shared with the
                # other NOTIFY loops) is still what actually catches that --
                # see reminder_notify_channel's config comment (r60).
                try:
                    await asyncio.wait_for(
                        wake_event.wait(), timeout=settings.notify_wake_fallback_poll_seconds
                    )
                except TimeoutError:
                    pass
                else:
                    wake_event.clear()
                continue
            await asyncio.sleep(settings.reminder_poll_seconds)
            continue
        if metrics is not None:
            metrics.increment("reminder_deliveries_claimed_total")
            metrics.adjust_gauge("reminder_deliveries_inflight", 1)
            metrics.observe_milliseconds(
                "reminder_delivery_delay",
                _queue_delay_milliseconds(delivery.get("available_at")),
            )
        with database.activate_delivery_context(delivery):
            try:
                if not database.begin_delivery(delivery["id"]):
                    continue
                if delivery["kind"] == "sticker":
                    payload = delivery["payload"]
                    await line.push_sticker(
                        delivery["user_id"],
                        str(payload["package_id"]),
                        str(payload["sticker_id"]),
                        caption=str(payload.get("text") or ""),
                        mentions=[
                            dict(item)
                            for item in payload.get("mentions", [])
                            if isinstance(item, dict)
                        ],
                        retry_key=delivery["idempotency_key"],
                    )
                else:
                    mentions = [
                        dict(item)
                        for item in delivery["payload"].get("mentions", [])
                        if isinstance(item, dict)
                    ]
                    if mentions and str(delivery["user_id"]).startswith(("C", "R")):
                        late = _late_note(delivery.get("available_at"))
                        said = str(delivery["payload"]["text"]) + (
                            f"\n（{late}）" if late else "")
                        sent = await line.push_text_with_mentions(
                            delivery["user_id"],
                            said,
                            mentions,
                            retry_key=delivery["idempotency_key"],
                        )
                    else:
                        sent, said = await _push_reminder(line, delivery, settings)
                    # r173: a reply quoting the reminder is read with it.
                    sent_messages.remember(database, str(delivery["user_id"]), sent, [said])
            except asyncio.CancelledError:
                database.fail_delivery(
                    delivery["id"],
                    "Reminder worker cancelled",
                    settings.max_reminder_attempts,
                )
                raise
            except Exception as error:
                LOGGER.exception("Delivery %s failed", delivery["id"])
                if metrics is not None:
                    metrics.increment("reminder_deliveries_failed_total")
                database.fail_delivery(
                    delivery["id"],
                    str(error),
                    settings.max_reminder_attempts,
                )
            else:
                database.mark_delivery_accepted(delivery["id"])
                database.complete_delivery(delivery["id"])
                if metrics is not None:
                    metrics.increment("reminder_deliveries_sent_total")
            finally:
                if metrics is not None:
                    metrics.adjust_gauge("reminder_deliveries_inflight", -1)


async def _storage_cleanup_loop(
    settings: Settings,
    database: Database,
    telegram: TelegramClient,
    *,
    wake_event: asyncio.Event | None = None,
) -> None:
    # r167: originals Telegram refused to delete (over 48 hours old) had
    # failed for good; delete_message overwrites those now.
    try:
        requeued = database.requeue_refused_storage_deletions()
        if requeued:
            LOGGER.warning("Queued again %s originals Telegram had refused to delete", requeued)
    except Exception:
        LOGGER.exception("Could not queue the refused originals again")
    while True:
        try:
            deletion = database.claim_next_storage_deletion(
                settings.max_job_attempts,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Failed to claim Telegram original cleanup")
            await asyncio.sleep(settings.worker_poll_seconds)
            continue
        if not deletion:
            if wake_event is not None:
                # See _worker_loop()'s matching branch: the event is only a
                # wake-up hint, never a correctness dependency.
                try:
                    await asyncio.wait_for(
                        wake_event.wait(), timeout=settings.notify_wake_fallback_poll_seconds
                    )
                except TimeoutError:
                    pass
                else:
                    wake_event.clear()
                continue
            await asyncio.sleep(settings.worker_poll_seconds)
            continue
        with database.activate_storage_deletion_context(deletion):
            try:
                await telegram.delete_message(int(deletion["storage_message_id"]))
            except asyncio.CancelledError:
                database.fail_storage_deletion(
                    int(deletion["id"]),
                    "Storage cleanup worker cancelled",
                    settings.max_job_attempts,
                )
                raise
            except Exception as error:
                LOGGER.exception("Storage deletion %s failed", deletion["id"])
                database.fail_storage_deletion(
                    int(deletion["id"]),
                    str(error),
                    settings.max_job_attempts,
                )
            else:
                database.complete_storage_deletion(int(deletion["id"]))


async def _run_index_maintenance(
    database: Database,
    ai: AIService,
    telegram: TelegramClient,
    settings: Settings | None = None,
) -> None:
    batch_size = int(getattr(settings, "embedding_reindex_batch_size", 16))
    pause_seconds = float(getattr(settings, "embedding_reindex_pause_seconds", 1.0))
    max_temperature = float(
        getattr(settings, "embedding_reindex_max_temperature_celsius", 75.0)
    )
    indexed_total = 0
    failed_note_ids: set[int] = set()
    reanalyzed_total = 0
    scanned = 0
    summary = None
    # r169: failed notes that kept the user's words become searchable first,
    # so this same pass indexes them.
    try:
        recovered = await asyncio.to_thread(recover_kept_words, database)
        if recovered:
            LOGGER.warning("Made %s failed notes searchable by their own words", recovered)
    except Exception:
        LOGGER.exception("Could not recover the failed notes that kept their words")
    try:
        while True:
            while getattr(ai, "embedding_request_in_flight", False) or await asyncio.to_thread(
                _host_should_pause_embedding, max_temperature
            ):
                await asyncio.sleep(max(pause_seconds, 0.1))
            summary = await reindex_stale_notes(
                database,
                ai,
                telegram=telegram,
                max_notes=batch_size,
            )
            scanned = max(scanned, summary.scanned)
            indexed_total += summary.indexed
            failed_note_ids.update(summary.failed_note_ids)
            reanalyzed_total += summary.reanalyzed
            if summary.indexed == 0:
                break
            if pause_seconds:
                await asyncio.sleep(pause_seconds)
    except asyncio.CancelledError:
        raise
    except Exception:
        LOGGER.exception("Embedding index maintenance failed")
        # Let the task terminate exceptionally so /ready can surface a real
        # maintenance failure instead of treating a logged error as healthy.
        raise
    if summary is None:
        return
    if failed_note_ids or not summary.index_healthy:
        LOGGER.warning(
            "Index maintenance scanned=%s indexed=%s reanalyzed=%s failed=%s "
            "structural=%s healthy=%s",
            scanned,
            indexed_total,
            reanalyzed_total,
            sorted(failed_note_ids),
            list(summary.structural_error_note_ids),
            summary.index_healthy,
        )
    else:
        LOGGER.info(
            "Embedding index maintenance complete scanned=%s indexed=%s reanalyzed=%s",
            scanned,
            indexed_total,
            reanalyzed_total,
        )


def _host_should_pause_embedding(max_temperature_celsius: float) -> bool:
    """Pause maintenance on a hot or throttled Raspberry Pi host."""

    try:
        temperature_raw = Path(
            "/sys/class/thermal/thermal_zone0/temp"
        ).read_text(encoding="ascii").strip()
        if float(temperature_raw) / 1000 >= max_temperature_celsius:
            return True
    except (OSError, ValueError):
        pass
    try:
        result = subprocess.run(
            ["vcgencmd", "get_throttled"],
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return False
    value = result.stdout.strip().split("=", 1)[-1]
    try:
        return int(value, 16) != 0
    except ValueError:
        return False


_JOB_LEASE_RENEWAL_INTERVAL_SECONDS = 40


def _start_job_lease_renewal(
    database: Database,
    job: dict,
    *,
    interval_seconds: float = _JOB_LEASE_RENEWAL_INTERVAL_SECONDS,
) -> asyncio.Task[None] | None:
    if job.get("lease_until") is None:
        return None
    return asyncio.create_task(
        _renew_job_lease_loop(database, job, interval_seconds=interval_seconds),
        name=f"job-lease-{job['id']}",
    )


async def _renew_job_lease_loop(
    database: Database,
    job: dict,
    *,
    interval_seconds: float = _JOB_LEASE_RENEWAL_INTERVAL_SECONDS,
) -> None:
    # The PostgreSQL job lease defaults to 120s; renew comfortably before that
    # so a slow-but-genuinely-still-running job never looks expired to another
    # worker's claim_next_job() reap-and-reclaim step (see r29 changelog).
    while True:
        await asyncio.sleep(interval_seconds)
        current_lease_until = job.get("lease_until")
        if current_lease_until is None:
            return
        try:
            renewed = database.renew_job_lease(job["id"], current_lease_until)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Failed to renew job lease for job %s", job["id"])
            return
        if renewed is None:
            LOGGER.error(
                "job_lease_lost id=%s; its lease was reclaimed by another worker "
                "mid-processing, this worker's eventual complete_job/fail_job "
                "call will now be a fenced no-op",
                job["id"],
            )
            return
        job["lease_until"] = renewed


# Upper bound on how long a claimed job waits for its first LINE loading
# request before processing starts (see _worker_loop).
_LOADING_HEAD_START_SECONDS = 0.5


def _start_loading_renewal(
    line: LineClient,
    payload: dict,
    processor: Processor,
    *,
    first_call_done: asyncio.Event | None = None,
) -> asyncio.Task[None] | None:
    event = payload.get("event") or {}
    if event.get("type") != "message":
        return None
    source = event.get("source") or {}
    if source.get("type") != "user":
        return None
    user_id = source.get("userId")
    if not user_id:
        return None
    return asyncio.create_task(
        _renew_loading_animation(line, user_id, processor, first_call_done=first_call_done),
        name=f"line-loading-{user_id[-6:]}",
    )


async def _renew_loading_animation(
    line: LineClient,
    user_id: str,
    processor: Processor,
    *,
    renewal_interval_seconds: float = 45,
    first_call_done: asyncio.Event | None = None,
) -> None:
    # Start the official LINE loading indicator as soon as the worker claims
    # the message.  The old implementation waited 50 seconds before its
    # first call, so most requests never showed the indicator at all.
    try:
        if not hasattr(line, "start_loading"):
            return
        await line.start_loading(user_id, 60)
    except asyncio.CancelledError:
        raise
    except Exception:
        LOGGER.exception("Failed to start LINE loading animation")
        return
    finally:
        if first_call_done is not None:
            first_call_done.set()
    while True:
        # LINE accepts at most 60 seconds per call. Renew slightly before the
        # expiry so a slow background job does not leave a visible gap.
        await asyncio.sleep(renewal_interval_seconds)
        # LINE's own loading indicator already auto-clears the instant the
        # bot sends any message to the user (documented behaviour, not
        # something we control) -- including the "…" slow-response
        # notice this same job may have already sent via a separate task.
        # Renewing again here would blindly restart the dots animation
        # right after the user just saw that text update, which is what a
        # 2026-08-18 production report described as the animation
        # "lingering". Once either signal fires for this job, stop
        # renewing and let LINE's own auto-clear (or our final reply)
        # stand.
        if processor._slow_notice_sent or processor._final_response_started:
            return
        try:
            await line.start_loading(user_id, 60)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("Failed to renew LINE loading animation")
            return


def _authorized_note(
    database: Database,
    signer: DownloadSigner,
    token: str,
) -> dict:
    try:
        payload = signer.verify(token)
    except DownloadTokenError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    note = database.get_note_for_user(int(payload["note_id"]), str(payload["user_id"]))
    if not note:
        raise HTTPException(status_code=404, detail="Note not found")
    return note


def _safe_download_name(name: str) -> str:
    return Path(name.replace("\r", "").replace("\n", "")).name[:180] or "download.bin"

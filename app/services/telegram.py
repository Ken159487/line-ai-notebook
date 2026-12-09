from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx

from app.models import StoredTelegramMessage

# r167: Telegram lets a bot delete a message only while it is under 48 hours
# old (deleteMessage), even as the store channel's administrator; it may
# edit its own posts at any age. An older original is overwritten instead.
ERASED_TEXT = "（已刪除）"
# Telegram's flood control answers 429 with the seconds to wait.
PATIENT_TRIES = 3
PATIENT_MAX_WAIT_SECONDS = 60


class TelegramApiError(RuntimeError):
    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _retry_after(response: httpx.Response) -> float | None:
    if response.status_code != 429:
        return None
    try:
        value = (response.json().get("parameters") or {}).get("retry_after")
    except (ValueError, AttributeError):
        return None
    return float(value) if isinstance(value, (int, float)) else None


def _already_gone(error: TelegramApiError) -> bool:
    said = str(error).lower()
    return "message is not modified" in said or "message to edit not found" in said


class TelegramClient:
    def __init__(
        self,
        bot_token: str,
        storage_chat_id: str,
        max_file_bytes: int,
        client: httpx.AsyncClient | None = None,
    ):
        self.bot_token = bot_token
        self.storage_chat_id = storage_chat_id
        self.max_file_bytes = max_file_bytes
        self.api_base = f"https://api.telegram.org/bot{bot_token}"
        self.file_base = f"https://api.telegram.org/file/bot{bot_token}"
        # Every call previously opened its own httpx.AsyncClient instead of
        # reusing a warm connection like CloudflareService/FirecrawlService
        # already do (r22 first noted this here, deprioritized only because
        # the ~5s DNS tax dominated regardless of reuse at the time; that
        # root cause is fixed now) (r30).
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(60, read=180),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )
        self._owns_client = client is None

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def _post(
        self,
        method: str,
        *,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        response = await self.client.post(
            f"{self.api_base}/{method}",
            data=data,
            files=files,
        )
        if response.is_error:
            raise TelegramApiError(
                f"Telegram {method} failed: {response.status_code} {response.text}",
                retry_after=_retry_after(response),
            )
        payload = response.json()
        if not payload.get("ok"):
            raise TelegramApiError(f"Telegram {method} failed: {payload}")
        return payload["result"]

    async def store_text(self, note_id: int, text: str, summary: str = "") -> StoredTelegramMessage:
        body = f"📝 LINE 記事 #{note_id}\n"
        if summary:
            body += f"\n摘要：{summary}\n"
        body += f"\n原文：\n{text}"
        if len(body) > 4096:
            body = body[:4070] + "\n（原文完整保存在 SQLite）"
        result = await self._post(
            "sendMessage",
            data={
                "chat_id": self.storage_chat_id,
                "text": body,
                "disable_web_page_preview": "true",
            },
        )
        return StoredTelegramMessage(message_id=int(result["message_id"]))

    async def store_document(
        self,
        note_id: int,
        path: Path,
        caption: str,
    ) -> StoredTelegramMessage:
        caption_text = f"📎 LINE 記事 #{note_id}\n{caption}".strip()
        if len(caption_text) > 1024:
            caption_text = caption_text[:1014] + "…"
        with path.open("rb") as file_handle:
            result = await self._post(
                "sendDocument",
                data={"chat_id": self.storage_chat_id, "caption": caption_text},
                files={"document": (path.name, file_handle, "application/octet-stream")},
            )
        document = result.get("document") or {}
        return StoredTelegramMessage(
            message_id=int(result["message_id"]),
            file_id=document.get("file_id"),
        )

    async def delete_message(self, message_id: int | None) -> str:
        """Remove a stored original from the store channel: 'deleted', or
        'overwritten' when it is too old to delete (r167: its text, or its
        file and caption, replaced by ERASED_TEXT -- Telegram may still keep
        the bytes, but nothing in the channel shows them). 'none' without an
        id. Every other failure raises."""

        if not message_id:
            return "none"
        where = {"chat_id": self.storage_chat_id, "message_id": str(message_id)}
        try:
            await self._patiently("deleteMessage", data=where)
            return "deleted"
        except TelegramApiError as error:
            # A retried delete can legitimately arrive after Telegram has already
            # removed the message. Treat only that documented response as success;
            # authentication, permissions and all other API errors must still fail.
            said = str(error).lower()
            if "message to delete not found" in said:
                return "deleted"
            if "can't be deleted" not in said:
                raise
        await self._overwrite(where)
        return "overwritten"

    async def _overwrite(self, where: dict[str, str]) -> None:
        # A text first; a file answers that it has no text, and gets a
        # placeholder document instead. Overwritten before (a retry): done.
        try:
            await self._patiently("editMessageText", data={**where, "text": ERASED_TEXT})
            return
        except TelegramApiError as error:
            if _already_gone(error):
                return
        media = {"type": "document", "media": "attach://placeholder", "caption": ERASED_TEXT}
        try:
            await self._patiently(
                "editMessageMedia",
                data={**where, "media": json.dumps(media, ensure_ascii=False)},
                files={"placeholder": ("deleted.txt", ERASED_TEXT.encode(), "text/plain")},
            )
        except TelegramApiError as error:
            if not _already_gone(error):
                raise

    async def _patiently(
        self, method: str, *, data: dict[str, Any], files: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """_post, waiting out Telegram's flood control (429 retry_after) a
        few times: removing a chat's originals sends many calls at once."""

        for attempt in range(PATIENT_TRIES):
            try:
                return await self._post(method, data=data, files=files)
            except TelegramApiError as error:
                wait = error.retry_after
                if (wait is None or wait > PATIENT_MAX_WAIT_SECONDS
                        or attempt == PATIENT_TRIES - 1):
                    raise
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    async def resolve_file(self, file_id: str) -> str:
        """Look up a Telegram file id and validate its size.

        Kept separate from the byte transfer so a bad file id or an
        oversized file can fail with a clean error before any HTTP response
        has started, even when the transfer itself is streamed.
        """

        result = await self._post("getFile", data={"file_id": file_id})
        file_size = int(result.get("file_size") or 0)
        if file_size > self.max_file_bytes:
            raise TelegramApiError(
                f"Telegram file is {file_size} bytes; limit is {self.max_file_bytes}"
            )
        file_path = result.get("file_path")
        if not file_path:
            raise TelegramApiError("Telegram did not return file_path")
        return file_path

    async def get_file_bytes(self, file_id: str) -> tuple[bytes, str]:
        file_path = await self.resolve_file(file_id)
        response = await self.client.get(f"{self.file_base}/{file_path}")
        if response.is_error:
            raise TelegramApiError(
                f"Telegram download failed: {response.status_code} {response.text}"
            )
        if len(response.content) > self.max_file_bytes:
            raise TelegramApiError("Telegram download exceeded configured limit")
        return response.content, Path(file_path).name

    @asynccontextmanager
    async def open_file_stream(self, file_path: str) -> AsyncIterator[AsyncIterator[bytes]]:
        """Stream an already-resolved Telegram file without buffering it
        whole in memory first, so the client starts receiving bytes as soon
        as Telegram does instead of waiting for the entire file to land on
        this server."""

        async with self.client.stream("GET", f"{self.file_base}/{file_path}") as response:
            if response.is_error:
                body = await response.aread()
                raise TelegramApiError(
                    f"Telegram download failed: {response.status_code} "
                    f"{body.decode('utf-8', errors='replace')}"
                )
            yield response.aiter_bytes()

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx

from app.models import StoredTelegramMessage


class TelegramApiError(RuntimeError):
    pass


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
                f"Telegram {method} failed: {response.status_code} {response.text}"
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

    async def delete_message(self, message_id: int | None) -> None:
        if not message_id:
            return
        try:
            await self._post(
                "deleteMessage",
                data={"chat_id": self.storage_chat_id, "message_id": str(message_id)},
            )
        except TelegramApiError as error:
            # A retried delete can legitimately arrive after Telegram has already
            # removed the message. Treat only that documented response as success;
            # authentication, permissions and all other API errors must still fail.
            if "message to delete not found" in str(error).lower():
                return
            raise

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

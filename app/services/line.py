from __future__ import annotations

import base64
import hashlib
import hmac
import logging
from pathlib import Path
from typing import Any

import httpx

from app.models import DownloadedContent

LOGGER = logging.getLogger(__name__)


class LineApiError(RuntimeError):
    def __init__(
        self,
        endpoint: str,
        status_code: int | None = None,
        response_body: str = "",
    ):
        self.endpoint = endpoint
        self.status_code = status_code
        self.response_body = response_body
        if status_code is None:
            super().__init__(endpoint)
        else:
            super().__init__(f"LINE {endpoint} failed: {status_code} {response_body}")


class FileTooLarge(LineApiError):
    pass


def extract_sent_message_id(response: dict[str, Any] | None) -> str | None:
    """Return the LINE message id of the first sent message, or None.

    ``LineClient._post()`` short-circuits to ``{}`` on an idempotent-retry
    409 before parsing any body, so a missing id here means "nothing new to
    capture", not necessarily a send failure.
    """
    if not response:
        return None
    sent = response.get("sentMessages")
    if not isinstance(sent, list) or not sent:
        return None
    first = sent[0]
    if not isinstance(first, dict):
        return None
    return str(first.get("id") or "") or None


class LineClient:
    API_BASE = "https://api.line.me/v2/bot"
    DATA_BASE = "https://api-data.line.me/v2/bot"

    def __init__(
        self,
        channel_secret: str,
        access_token: str,
        max_file_bytes: int,
        client: httpx.AsyncClient | None = None,
    ):
        self.channel_secret = channel_secret
        self.access_token = access_token
        self.max_file_bytes = max_file_bytes
        # Every call previously opened its own httpx.AsyncClient (fresh
        # TCP+TLS handshake each time) instead of reusing a warm connection
        # like CloudflareService/FirecrawlService already do — LINE is the
        # most frequently invoked external call in the system (every job
        # does at least one, most do 2+ with loading-indicator renewal).
        # This was previously deprioritized while DNS resolution added ~5s
        # per call regardless of connection reuse; that root cause is fixed
        # now, making the handshake cost proportionally the largest
        # remaining per-call overhead (r30). Per-call timeouts are passed
        # explicitly below to preserve each call site's existing behavior.
        self.client = client or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )
        self._owns_client = client is None

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    def verify_signature(self, body: bytes, signature: str | None) -> bool:
        if not signature:
            return False
        expected = base64.b64encode(
            hmac.new(
                self.channel_secret.encode("utf-8"),
                body,
                hashlib.sha256,
            ).digest()
        ).decode("ascii")
        return hmac.compare_digest(expected, signature)

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.access_token}"}

    async def _post(
        self,
        endpoint: str,
        payload: dict[str, Any],
        *,
        retry_key: str | None = None,
    ) -> dict[str, Any]:
        headers = {**self._headers, "Content-Type": "application/json"}
        if retry_key:
            headers["X-Line-Retry-Key"] = retry_key
        response = await self.client.post(
            f"{self.API_BASE}/{endpoint}",
            headers=headers,
            json=payload,
            timeout=30,
        )
        if retry_key and response.status_code == 409:
            return {}
        if response.is_error:
            raise LineApiError(endpoint, response.status_code, response.text)
        LOGGER.info(
            "LINE %s status=%s request_id=%s",
            endpoint,
            response.status_code,
            response.headers.get("x-line-request-id", ""),
        )
        return response.json() if response.content else {}

    async def _get(
        self,
        endpoint: str,
        *,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        response = await self.client.get(
            f"{self.API_BASE}/{endpoint}",
            headers=self._headers,
            params=params,
            timeout=30,
        )
        if response.is_error:
            raise LineApiError(endpoint, response.status_code, response.text)
        return response.json() if response.content else {}

    async def reply_text(self, reply_token: str, text: str) -> dict[str, Any]:
        return await self._post(
            "message/reply",
            {
                "replyToken": reply_token,
                "messages": [{"type": "text", "text": self._fit_text(text)}],
            },
        )

    async def reply_text_with_mentions(
        self,
        reply_token: str,
        text: str,
        mentions: list[dict[str, str]],
    ) -> dict[str, Any]:
        message = self._mention_text_message(text, mentions)
        return await self._reply_messages(
            reply_token,
            [message or {"type": "text", "text": self._fit_text(text)}],
        )

    async def reply_flex(
        self, reply_token: str, message: dict[str, Any]
    ) -> dict[str, Any]:
        """r102: one Flex card message (see app/cards.py)."""

        return await self._reply_messages(reply_token, [message])

    async def reply_texts(
        self,
        reply_token: str,
        texts: list[str],
        *,
        mentions: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        for index, text in enumerate(text for text in texts if text.strip()):
            mention_message = (
                self._mention_text_message(text, mentions or [])
                if index == 0 and mentions
                else None
            )
            messages.append(
                mention_message
                or {"type": "text", "text": self._fit_text(text)}
            )
        # r173: what LINE answers holds the ids of what was sent (app/sent_messages.py).
        return await self._reply_messages(reply_token, messages[:5])

    async def reply_image(
        self,
        reply_token: str,
        original_url: str,
        preview_url: str,
        caption: str = "",
        mentions: list[dict[str, str]] | None = None,
    ) -> None:
        messages: list[dict[str, Any]] = []
        if caption:
            mention_message = self._mention_text_message(caption, mentions or [])
            messages.append(
                mention_message
                or {"type": "text", "text": self._fit_text(caption)}
            )
        messages.append(
            {
                "type": "image",
                "originalContentUrl": original_url,
                "previewImageUrl": preview_url,
            }
        )
        await self._reply_messages(reply_token, messages)

    async def reply_sticker(
        self,
        reply_token: str,
        package_id: str,
        sticker_id: str,
        *,
        caption: str = "",
        mentions: list[dict[str, str]] | None = None,
    ) -> None:
        messages: list[dict[str, Any]] = []
        if caption:
            mention_message = self._mention_text_message(caption, mentions or [])
            messages.append(
                mention_message
                or {"type": "text", "text": self._fit_text(caption)}
            )
        messages.append(
            {
                "type": "sticker",
                "packageId": str(package_id),
                "stickerId": str(sticker_id),
            }
        )
        await self._reply_messages(reply_token, messages)

    async def _reply_messages(
        self,
        reply_token: str,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not messages:
            return {}
        return await self._post(
            "message/reply",
            {"replyToken": reply_token, "messages": messages[:5]},
        )

    async def push_flex(
        self,
        user_id: str,
        message: dict[str, Any],
        *,
        retry_key: str | None = None,
    ) -> dict[str, Any]:
        return await self._post(
            "message/push",
            {"to": user_id, "messages": [message]},
            retry_key=retry_key,
        )

    async def validate_push_messages(self, messages: list[dict[str, Any]]) -> None:
        """Ask LINE whether messages are well formed, without sending them."""

        await self._post("message/validate/push", {"messages": messages})

    async def push_text(
        self,
        user_id: str,
        text: str,
        *,
        retry_key: str | None = None,
    ) -> dict[str, Any]:
        return await self._post(
            "message/push",
            {"to": user_id, "messages": [{"type": "text", "text": self._fit_text(text)}]},
            retry_key=retry_key,
        )

    async def push_text_with_mentions(
        self,
        chat_id: str,
        text: str,
        mentions: list[dict[str, str]],
        *,
        retry_key: str | None = None,
    ) -> dict[str, Any]:
        rendered = text.strip() or " "
        substitutions: dict[str, dict[str, Any]] = {}
        valid_mentions: list[dict[str, str]] = []
        seen: set[str] = set()
        for mention in mentions[:20]:
            user_id = str(mention.get("user_id") or "")
            if not user_id or user_id in seen:
                continue
            seen.add(user_id)
            valid_mentions.append(mention)
        for index, mention in enumerate(valid_mentions):
            key = f"member{index}"
            placeholder = "{" + key + "}"
            display_name = str(mention.get("display_name") or "成員").strip()
            replaced = False
            for candidate in (f"@{display_name}", display_name):
                if candidate and candidate in rendered:
                    rendered = rendered.replace(candidate, placeholder, 1)
                    replaced = True
                    break
            if not replaced:
                rendered = f"{placeholder} {rendered}"
            substitutions[key] = {
                "type": "mention",
                "mentionee": {
                    "type": "user",
                    "userId": str(mention["user_id"]),
                },
            }
        if not substitutions:
            return await self.push_text(chat_id, text, retry_key=retry_key)
        return await self._post(
            "message/push",
            {
                "to": chat_id,
                "messages": [
                    {
                        "type": "textV2",
                        "text": self._fit_text(rendered),
                        "substitution": substitutions,
                    }
                ],
            },
            retry_key=retry_key,
        )

    def _mention_text_message(
        self,
        text: str,
        mentions: list[dict[str, str]],
    ) -> dict[str, Any] | None:
        rendered = text.strip() or " "
        substitutions: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        for mention in mentions[:20]:
            user_id = str(mention.get("user_id") or "")
            if not user_id or user_id in seen:
                continue
            seen.add(user_id)
            key = f"member{len(substitutions)}"
            placeholder = "{" + key + "}"
            display_name = str(mention.get("display_name") or "成員").strip()
            replaced = False
            for candidate in (f"@{display_name}", display_name):
                if candidate and candidate in rendered:
                    rendered = rendered.replace(candidate, placeholder, 1)
                    replaced = True
                    break
            if not replaced:
                rendered = f"{placeholder} {rendered}"
            substitutions[key] = {
                "type": "mention",
                "mentionee": {"type": "user", "userId": user_id},
            }
        if not substitutions:
            return None
        return {
            "type": "textV2",
            "text": self._fit_text(rendered),
            "substitution": substitutions,
        }

    async def push_sticker(
        self,
        chat_id: str,
        package_id: str,
        sticker_id: str,
        *,
        caption: str = "",
        mentions: list[dict[str, str]] | None = None,
        retry_key: str | None = None,
    ) -> None:
        messages: list[dict[str, Any]] = []
        if caption:
            mention_message = self._mention_text_message(caption, mentions or [])
            messages.append(
                mention_message
                or {"type": "text", "text": self._fit_text(caption)}
            )
        messages.append(
            {
                "type": "sticker",
                "packageId": str(package_id),
                "stickerId": str(sticker_id),
            }
        )
        await self._post(
            "message/push",
            {"to": chat_id, "messages": messages},
            retry_key=retry_key,
        )

    async def get_chat_member_profile(
        self,
        source_type: str,
        chat_id: str,
        user_id: str,
    ) -> dict[str, Any]:
        if source_type not in {"group", "room"}:
            raise ValueError("source_type must be group or room")
        return await self._get(f"{source_type}/{chat_id}/member/{user_id}")

    async def list_chat_member_ids(
        self,
        source_type: str,
        chat_id: str,
    ) -> list[str]:
        if source_type not in {"group", "room"}:
            return []
        member_ids: list[str] = []
        continuation = ""
        while True:
            params = {"start": continuation} if continuation else None
            payload = await self._get(
                f"{source_type}/{chat_id}/members/ids",
                params=params,
            )
            member_ids.extend(
                str(value) for value in payload.get("memberIds", []) if value
            )
            continuation = str(payload.get("next") or "")
            if not continuation:
                break
        return member_ids

    async def push_texts(
        self,
        user_id: str,
        texts: list[str],
        *,
        retry_key: str | None = None,
    ) -> dict[str, Any]:
        messages = [
            {"type": "text", "text": self._fit_text(text)}
            for text in texts
            if text.strip()
        ][:5]
        if not messages:
            return {}
        return await self._post(
            "message/push",
            {"to": user_id, "messages": messages},
            retry_key=retry_key,
        )

    async def start_loading(self, user_id: str, seconds: int = 60) -> None:
        await self._post(
            "chat/loading/start",
            {
                "chatId": user_id,
                "loadingSeconds": max(5, min(60, seconds)),
            },
        )

    async def push_image(
        self,
        user_id: str,
        original_url: str,
        preview_url: str,
        caption: str | None = None,
        *,
        retry_key: str | None = None,
    ) -> None:
        messages: list[dict[str, str]] = []
        if caption:
            messages.append({"type": "text", "text": self._fit_text(caption)})
        messages.append(
            {
                "type": "image",
                "originalContentUrl": original_url,
                "previewImageUrl": preview_url,
            }
        )
        await self._post(
            "message/push",
            {"to": user_id, "messages": messages},
            retry_key=retry_key,
        )

    async def download_content(self, message_id: str, target: Path) -> DownloadedContent:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".part")
        size = 0
        mime_type = "application/octet-stream"
        try:
            async with self.client.stream(
                "GET",
                f"{self.DATA_BASE}/message/{message_id}/content",
                headers=self._headers,
                timeout=httpx.Timeout(60, read=180),
            ) as response:
                if response.is_error:
                    body = await response.aread()
                    raise LineApiError(
                        f"LINE content download failed: {response.status_code} "
                        f"{body.decode('utf-8', errors='replace')}"
                    )
                content_length = int(response.headers.get("content-length", "0") or 0)
                if content_length > self.max_file_bytes:
                    raise FileTooLarge(
                        f"檔案大小 {content_length} bytes 超過限制 {self.max_file_bytes} bytes"
                    )
                mime_type = response.headers.get("content-type", mime_type).split(";", 1)[0]
                with temporary.open("wb") as output:
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > self.max_file_bytes:
                            raise FileTooLarge(
                                f"檔案大小超過限制 {self.max_file_bytes} bytes"
                            )
                        output.write(chunk)
            temporary.replace(target)
            return DownloadedContent(path=target, mime_type=mime_type, size=size)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    @staticmethod
    def _fit_text(text: str) -> str:
        text = text.strip() or " "
        return text if len(text) <= 5000 else text[:4990] + "\n（內容已截短）"

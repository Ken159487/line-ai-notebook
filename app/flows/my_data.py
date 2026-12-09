"""「…」 in the conversation (r166); see app/data_export.py.

Only in a chat with one person (a group's data is the group's): the person
asks, Nota says it is gathering, writes the ZIP and sends a card with a
download link good for a day. Asked again within ten minutes, the same
file is offered again instead of being written twice.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any

from app import cards
from app.data_export import (
    EXPORT_TTL_SECONDS,
    build_export,
    export_path,
    export_signer,
    remove_old_exports,
)

LOGGER = logging.getLogger(__name__)

EXPORT_KEY = "data_export"
REUSE_MINUTES = 10
_EXPORT_RE = re.compile(
    r"^(?:/export|/匯出)$"
    r"|^(?:請|麻煩)?(?:幫我)?(?:匯出|導出|下載|備份|打包)(?:我的|我全部的?|全部的?|所有的?)?"
    r"(?:資料|記事|東西|紀錄|記錄)(?:給我|一下)?(?:吧)?[。！!]*$"
)


def is_export_request(text: str) -> bool:
    return bool(_EXPORT_RE.fullmatch(re.sub(r"\s+", "", text or "").lower()))


class MyData:
    """Mixed into Processor."""

    def _export_link(self, user_id: str, number: int) -> str:
        base = str(self.settings.public_base_url or "").rstrip("/")
        token = export_signer(self.settings).create(number, user_id)
        return f"{base}/export/{token}?openExternalBrowser=1"

    async def _export_data(self, user_id: str) -> None:
        if not str(user_id).startswith("U"):
            await self._respond(
                user_id, "匯出資料只能在和 Nota 的私訊裡做：群組裡的資料屬於整個群組。",
                intent="data_export", action_status="unsupported")
            return
        if not str(self.settings.public_base_url or "").strip():
            await self._respond(
                user_id, "這台 Nota 沒有對外的網址，沒辦法給下載連結。",
                intent="data_export", action_status="unsupported")
            return
        recent = self.database.get_conversation_context(
            user_id, EXPORT_KEY, max_age_minutes=REUSE_MINUTES)
        if recent and export_path(self.settings, user_id, int(recent["number"])).exists():
            await self._send_export(user_id, int(recent["number"]), dict(recent["counts"]),
                                    again=True)
            return
        await self._push_response_text(user_id, "好，正在整理你的資料，好了會傳下載連結給你。")
        remove_old_exports(self.settings)
        now = datetime.now(UTC)
        number = int(now.timestamp())
        path = export_path(self.settings, user_id, number)
        try:
            summary = await build_export(self.database, getattr(self, "telegram", None),
                                         user_id, path, now=now)
        except Exception:
            LOGGER.exception("The data export failed")
            await self._respond(user_id, "整理資料時出了問題，請稍後再試一次。",
                                intent="data_export", action_status="failed")
            return
        counts = {
            "notes": summary.notes, "reminders": summary.reminders, "ledger": summary.ledger,
            "memories": summary.memories, "files": summary.files,
            "files_mb": round(summary.files_bytes / (1024 * 1024)),
            "left_out": len(summary.files_left_out),
        }
        self.database.set_conversation_context(
            user_id, EXPORT_KEY, {"number": number, "counts": counts})
        await self._send_export(user_id, number, counts)

    async def _send_export(self, user_id: str, number: int, counts: dict[str, Any], *,
                           again: bool = False) -> None:
        url = self._export_link(user_id, number)
        hours = EXPORT_TTL_SECONDS // 3600
        lead = "剛剛整理好的資料還在" if again else "你的資料整理好了"
        text = (f"{lead}：記事 {counts['notes']} 筆、提醒 {counts['reminders']} 筆、"
                f"帳 {counts['ledger']} 筆、記得的事 {counts['memories']} 項、"
                f"原檔 {counts['files']} 個。下載連結 {hours} 小時內有效：{url}")
        await self._respond(
            user_id, text, intent="data_export", action_status="completed",
            card=cards.data_export(counts=counts, url=url, hours=hours,
                                   icon_base=self.settings.public_base_url),
        )

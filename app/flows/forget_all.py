"""「…」 in the conversation (r167); see app/data_deletion.py.

Three steps, each said with a card:
- 「…」: what will go, the week's wait, a button to confirm
  (and a word on 「…」 first);
- 「…」 (the button, within ten minutes): scheduled, with
  the day it happens;
- 「…」 until then: nothing will be deleted.
Only in a chat with one person.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from app import cards
from app.data_deletion import (
    ASK_MINUTES,
    BACKUP_DAYS,
    DELETION_KEY,
    GRACE_DAYS,
    deletion_state,
    grace_end,
    scheduled_for,
)
from app.reminders import TAIPEI, format_due_at

_ASK_RE = re.compile(
    r"^(?:/delete_my_data|/刪除我的資料)$"
    r"|^(?:請|幫我)?(?:刪除|刪掉|清除|清空)(?:我的所有|我所有的?|我全部的?|全部的?|所有的?)"
    r"(?:資料|紀錄|記錄|東西)(?:吧)?[。！!]*$"
)
CONFIRM_TEXT = "確定刪除我的所有資料"
CANCEL_TEXT = "取消刪除我的資料"
# 「…」 must be said: a bare 「…」 answers a note's own question.
_CANCEL_RE = re.compile(
    r"^(?:取消|不要|先不要|別)(?:刪除|刪掉|刪)(?:我的)?(?:所有的?|全部的?)?資料(?:了)?[。！!]*$"
    r"|^保留我的資料$"
)


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def is_delete_all_request(text: str) -> bool:
    return bool(_ASK_RE.fullmatch(_compact(text)))


def is_delete_all_confirmation(text: str) -> bool:
    return _compact(text) == CONFIRM_TEXT


def is_delete_all_cancel(text: str) -> bool:
    return bool(_CANCEL_RE.fullmatch(_compact(text)))


class ForgetAll:
    """Mixed into Processor."""

    async def _ask_delete_all(self, user_id: str) -> None:
        if not str(user_id).startswith("U"):
            await self._respond(
                user_id, "刪除所有資料只能在和 Nota 的私訊裡做：群組裡的資料屬於整個群組。",
                intent="data_deletion", action_status="unsupported")
            return
        due = scheduled_for(deletion_state(self.database, user_id))
        if due is not None:
            await self._tell_scheduled(user_id, due, again=True)
            return
        self.database.set_conversation_context(
            user_id, DELETION_KEY, {"state": "asked", "at": datetime.now(UTC).isoformat()})
        text = ("要刪除你在 Nota 的所有資料嗎？"
                "記事與照片、檔案原檔、提醒、帳、記得的事與對話紀錄都會刪掉，"
                f"刪了就找不回來。確定後會等 {GRACE_DAYS} 天才刪，這段時間可以取消。"
                f"想先留一份，可以說「匯出我的資料」。要刪請按「{CONFIRM_TEXT}」。")
        await self._respond(
            user_id, text, intent="data_deletion", action_status="clarifying",
            card=cards.delete_all_confirm(days=GRACE_DAYS, confirm=CONFIRM_TEXT,
                                          cancel=CANCEL_TEXT,
                                          icon_base=self.settings.public_base_url),
        )

    async def _confirm_delete_all(self, user_id: str) -> bool:
        """The button, right after Nota asked; False when nothing was asked."""

        state = self.database.get_conversation_context(
            user_id, DELETION_KEY, max_age_minutes=ASK_MINUTES)
        if not state or state.get("state") != "asked" or not str(user_id).startswith("U"):
            due = scheduled_for(deletion_state(self.database, user_id))
            if due is not None:
                await self._tell_scheduled(user_id, due, again=True)
                return True
            return False
        due = grace_end()
        self.database.set_conversation_context(user_id, DELETION_KEY, {
            "state": "scheduled", "requested_at": datetime.now(UTC).isoformat(),
            "execute_after": due.isoformat(),
        })
        await self._tell_scheduled(user_id, due)
        return True

    async def _tell_scheduled(self, user_id: str, due: datetime, *, again: bool = False) -> None:
        when = format_due_at(due.astimezone(TAIPEI))
        lead = "已經排定" if again else "好，已排定"
        text = (f"{lead}在{when}刪除你在 Nota 的所有資料。在那之前說「{CANCEL_TEXT}」就不會刪。"
                f"刪除後，每天的資料庫備份會在 {BACKUP_DAYS} 天內輪替掉。")
        await self._respond(
            user_id, text, intent="data_deletion", action_status="scheduled",
            card=cards.delete_all_scheduled(when=when, cancel=CANCEL_TEXT,
                                            backup_days=BACKUP_DAYS,
                                            icon_base=self.settings.public_base_url),
        )

    async def _cancel_delete_all(self, user_id: str) -> bool:
        state = deletion_state(self.database, user_id)
        if not state:
            return False
        self.database.clear_conversation_context(user_id, DELETION_KEY)
        await self._respond(user_id, "好，不會刪除你的資料，一切照舊。",
                            intent="data_deletion", action_status="cancelled")
        return True

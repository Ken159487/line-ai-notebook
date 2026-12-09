"""Deleting and keeping notes: the confirmation question, the card buttons,
unsent LINE messages and clearing the conversation."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from app import cards
from app.flows.local_intent import LocalIntent
from app.flows.shared import GENERIC_CANCEL_RE
from app.line_events import response_target
from app.thumbnails import (
    remove_thumbnail,
    thumbnail_dir,
)

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

CONFIRM_CANCEL_PATTERN = re.compile(r"^確認取消\s*#?\s*(\d+)\s*$")
# How a card names the kind of note it is about.
CARD_KIND_LABELS = {
    "text": "文字記事",
    "link": "連結",
    "image": "照片",
    "file": "檔案",
    "audio": "錄音",
    "video": "影片",
}


class DeleteFlow:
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
                "找不到這筆內容，可能已經刪除了。",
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
                "找不到這筆內容，可能已經刪除了。",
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

    def _action_card(self, builder: str, /, **fields: Any) -> dict[str, Any] | None:
        """r122: what an action did, as its card (cards.deleted / kept /
        reminder_cancelled); None sends the text."""

        try:
            return getattr(cards, builder)(icon_base=self.settings.public_base_url, **fields)
        except Exception:
            LOGGER.warning("Could not build the %s card; sending the text", builder,
                           exc_info=True)
            return None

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
        # r145: not \b -- 「…」 has no boundary between 除 and 1.
        match = re.search(r"(?<!\d)(\d+)(?!\d)", command)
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
        if not LocalIntent._has_destructive_intent(normalized):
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

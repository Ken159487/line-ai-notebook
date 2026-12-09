"""Saving text and links, adding to a note, and the saved card."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Coroutine
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import httpx

from app import call_timing, cards
from app.dialogue import split_text_chunks
from app.flows.shared import DELETE_CONFIRMATION_MINUTES
from app.models import (
    AssistantCommand,
    NoteAnalysis,
)
from app.reminders import TAIPEI
from app.services.web import WebPageContent
from app.text_index import SEARCH_INDEX_VERSION

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

# r104: how long 「…」 says a link is still being read before it says
# the page could not be read. The page fetch and summary run after the
# save reply (r100) and took 8-40 s live.
LINK_SUMMARY_WAIT_MINUTES = 5
URL_PATTERN = re.compile(
    r"https?://[^\s<>\"'，。；：！？（）【】《》「」『』]+",
    re.IGNORECASE,
)
URL_TRAILING_PUNCTUATION = ".,;:!?)]}，。；：！？）】》」』"
# r110: how long a link save's reply waits for the page, so its card can
# name the link by its subject. Threads posts measured 1.5-2.7s from the Pi.
LINK_SUBJECT_WAIT_SECONDS = 3.5


class SaveFlow:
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
            # r145: not note["created_at"][:10] -- Postgres gives a datetime.
            lines.append(f"{self._saved_on(note).strip('（）')}｜{title[:70]}")
        # r122: the list as a card -- photos as thumbnails, anything else
        # one row each; tapping one sends it.
        card = await self._choices_card(
            [SimpleNamespace(note=note) for note in notes], user_id,
            title=f"最近存的 {len(notes)} 筆",
        )
        await self._push_response_text(user_id, "\n".join(lines), card=card)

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

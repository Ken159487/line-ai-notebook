"""Photos, files, voice and video: saving them, their cards, the original
file, and photos by date (「…」)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import re
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app import call_timing, cards
from app.flows.shared import _UNSET_RETRY_KEY
from app.models import (
    DownloadedContent,
    NoteAnalysis,
)
from app.photo_periods import PhotoPeriod
from app.services.ai import PartialAnalysis
from app.services.extractors import detect_mime_type, extract_text
from app.services.line import FileTooLarge
from app.text_index import canonical_file_metadata
from app.thumbnails import (
    make_thumbnail,
    read_thumbnail,
    thumbnail_dir,
    thumbnail_size,
    thumbnail_url,
    write_thumbnail,
)

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

MULTIMODAL_EMBED_MIMES = {
    "image/jpeg",
    "image/png",
    "application/pdf",
    "audio/mpeg",
    "audio/wav",
    "video/mp4",
    "video/quicktime",
}
# r112: how long a photo card waits to learn the shapes of photos saved
# before r107 (their small copy is made from Telegram the first time).
PHOTO_SIZE_WAIT_SECONDS = 2.5
# r114: how many photos a 「…」 list shows (the photo card's limit).
PHOTO_PERIOD_LIMIT = 10


class MediaFlow:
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
                except PartialAnalysis as partial:
                    # r155: pages read before Groq's minute ran out; the rest
                    # are read in the background (error_message marks it).
                    return extracted, partial.analysis, partial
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
            # r155: pages read in part are a save that worked, the rest to come.
            failed = analysis_error is not None and not isinstance(
                analysis_error, PartialAnalysis
            )
            if failed:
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
                    summary="" if failed else analysis.summary,
                    failed=failed,
                    local_path=target,
                ),
            )
            if failed:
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

"""Sending what a search found: the file or photo itself, a numbered list to
choose from, or a not-found reply with tips."""

from __future__ import annotations

import asyncio
import logging
import re
from types import SimpleNamespace
from typing import Any, Literal
from urllib.parse import urlsplit

from app import cards
from app.group_context import MENU_CHOICE_RE

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

# This app's own auto-generated placeholder file names (see Processor._file_name:
# f"line-{message_id}{extension}") are not something the user or sender chose,
# so they make a poor disambiguation label; a candidate's own AI-generated
# summary is more recognizable in that case.
RECENT_NOTES = 8  # r173: 「…」
_AUTO_GENERATED_FILE_NAME_RE = re.compile(r"^line-\d+\.\w+$", re.IGNORECASE)
# r99: the stock opening of an AI caption (「…」「…」
# 「…」) says nothing that tells candidates apart.
_CAPTION_OPENING_RE = re.compile(
    r"^(?:這是|這(?:張|組|份|個)(?:圖片|照片|相片|影像|截圖)?|(?:圖片|照片|畫面|影像)(?:中|裡)?|記錄了)"
    r"(?:展示了|呈現了?|顯示了?|拍攝了?|是|有)?(?:一張|一組|一份|一個)?"
)
# A reply to a numbered disambiguation question ("1", "…", "…"...).
# Deliberately anchored to the WHOLE message (fullmatch) so an ordinary
# sentence that happens to contain a digit ("…") is never
# misread as picking option 3 — only a bare, standalone number counts.
# Defined in app.group_context so the group gate that lets an unmentioned
# menu answer through and this parser cannot drift apart (r56).
_CANDIDATE_CHOICE_RE = MENU_CHOICE_RE
_NOT_FOUND_TIPS = {
    "照片": ("拍到的內容或地點", "大約什麼時候傳的"),
    "檔案": ("檔名裡的字", "大約什麼時候傳的"),
    "連結": ("網站名稱或內容關鍵字", "大約什麼時候傳的"),
    "記事": ("內容裡的關鍵字", "大約什麼時候存的"),
}
_NOT_FOUND_NOUN_TAIL_RE = re.compile(
    r"(?:的)?(?:相關)?(?:照片|相片|圖片|截圖|圖檔|影像|檔案|文件|文檔|附件|pdf|連結|網址|網站|網頁)$",
    re.IGNORECASE,
)


class SearchResults:
    async def _unavailable_reply(
        self,
        user_id: str,
        request: str,
        reason: str = "",
        *,
        kind: str = "",
    ) -> str:
        """r98: a fixed reply instead of a remote explanation. Live history:
        the remote wording was near-constant (「…
」), sometimes leaked internal terms (「…」「…」),
        and cost up to 1.6s on the slowest path (27-34s not-found searches)."""

        del user_id, reason
        return self._not_found_reply(request, kind)

    @classmethod
    def _not_found_reply(cls, request: str, kind: str = "") -> str:
        subject = re.sub(r"\s+", " ", request).strip()
        deleting = subject.startswith(("取消", "刪除"))
        if deleting:
            subject = subject[2:].strip()
        subject = cls._strip_transfer_phrasing(subject) or subject
        kinds = cls._requested_result_kinds(subject)
        named = next(iter(kinds)) if len(kinds) == 1 else kind
        noun = {"image": "照片", "file": "檔案", "link": "連結"}.get(named, "記事")
        subject = _NOT_FOUND_NOUN_TAIL_RE.sub("", subject).strip(" ，,。的")
        if len(subject) > 20:
            subject = subject[:19] + "…"
        if deleting:
            return f"找不到要刪除的「{subject}」。" if subject else "找不到要刪除的內容。"
        head = f"找不到符合「{subject}」的{noun}。" if subject else f"找不到符合的{noun}。"
        tips = "\n".join(f"・{tip}" for tip in _NOT_FOUND_TIPS[noun])
        return f"{head}\n可以換個說法再找，例如：\n{tips}"

    async def _send_search_result(
        self,
        user_id: str,
        hits: list[Any],
        answer: str,
        request: str,
        *,
        direct_delivery: bool = True,
    ) -> tuple[Literal["sent", "unavailable"], str]:
        requested_kinds = self._requested_result_kinds(request)
        for hit in hits:
            note = hit.note
            kind = self._result_kind(note)
            if kind is None or (requested_kinds and kind not in requested_kinds):
                continue
            delivered = await self._deliver_one_search_result(
                user_id,
                note,
                kind,
                answer,
                request,
                direct_delivery=direct_delivery,
            )
            if delivered is None:
                continue
            return "sent", delivered
        return "unavailable", "找到符合的內容，但原檔目前無法傳送。"

    async def _deliver_one_search_result(
        self,
        user_id: str,
        note: dict[str, Any],
        kind: str,
        answer: str,
        request: str,
        *,
        direct_delivery: bool,
    ) -> str | None:
        """Deliver a single search-result candidate.

        Returns the introduction text actually shown to the user (empty
        only when direct_delivery is used for an image, since the image
        itself is a visible response on its own), or None if this
        candidate has nothing deliverable and should be skipped without
        counting as sent.
        """

        introduction = ""
        if not direct_delivery:
            source_summary = str(note.get("summary") or answer)
            summary = self._short_user_summary(source_summary, 52)
            if not summary:
                summary = "找到符合描述的內容。"
            marker = {
                "image": "這是找到的圖片。",
                "file": "這是找到的檔案。",
                "link": "這是找到的連結。",
            }[kind]
            introduction = f"{summary}\n{marker}"
        elif kind != "image":
            # direct_delivery is only used right after the user already
            # read this candidate's own description in a disambiguation
            # list (see _deliver_one_candidate), so repeating it here
            # would be redundant -- but a real production case showed a
            # bare URL with no words at all is easy to miss as an actual
            # answer: a user picked a file candidate by number and, on
            # seeing only a raw download link with no surrounding text,
            # picked again (twice more) as if nothing had happened. An
            # image is unambiguous on its own (a real photo appears in
            # the chat); a file/link is just text, so it needs its own
            # short acknowledgment.
            introduction = "已找到原始內容。"
        if kind == "link":
            urls = self._extract_urls(
                "\n".join(
                    str(note.get(field) or "")
                    for field in ("original_text", "extracted_text", "summary")
                )
            )
            if not urls:
                return None
            self._remember_artifact(
                user_id,
                int(note["id"]),
                kind,
                query=request,
            )
            texts = [introduction, urls[0]] if introduction else [urls[0]]
            await self._push_card_or_texts(
                user_id, texts, self._original_card(note, "link", url=urls[0]), int(note["id"])
            )
            return introduction
        if not self.settings.public_base_url or not note.get("telegram_file_id"):
            return None
        self._remember_artifact(
            user_id,
            int(note["id"]),
            kind,
            query=request,
        )
        token = self.signer.create(note["id"], user_id)
        self._prefetch_download(int(note["id"]), str(note["telegram_file_id"]))
        original_url = f"{self.settings.public_base_url}/download/{token}"
        if kind == "image":
            preview_url = f"{self.settings.public_base_url}/preview/{token}"
            await self._send_image_response(
                user_id,
                original_url,
                preview_url,
                introduction,
            )
        else:
            texts = [introduction, original_url] if introduction else [original_url]
            await self._push_card_or_texts(
                user_id, texts, self._original_card(note, "file", url=original_url), int(note["id"])
            )
        return introduction

    def _prefetch_download(self, note_id: int, file_id: str) -> None:
        """Start downloading a just-delivered file onto local disk in the
        background, without waiting for it.

        The user is very likely to open the link within the next few
        minutes, so warming the local download cache right when the link is
        sent lets /download serve it instantly instead of re-fetching from
        Telegram on click. This is fire-and-forget: it must never delay or
        fail the reply that is already being sent.
        """

        if self.download_cache is None:
            return
        task = asyncio.create_task(
            self._prefetch_download_async(note_id, file_id),
            name=f"download-prefetch-{note_id}",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _prefetch_download_async(self, note_id: int, file_id: str) -> None:
        if self.download_cache is None:
            return
        try:
            content, _name = await self.telegram.get_file_bytes(file_id)
            await asyncio.to_thread(self.download_cache.write, note_id, content)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.info(
                "Download prefetch failed for note %s; /download will fetch on demand",
                note_id,
                exc_info=True,
            )

    @staticmethod
    def _parse_candidate_choice(text: str, candidate_count: int) -> int | None:
        """Parse a reply to a numbered disambiguation question.

        Returns a 1-based index into the candidate list, or ``None`` when
        the text is not a bare numeric pick (including a genuine arithmetic
        expression like "5+3", which is left for ``_calculate_expression``
        to handle as before).
        """

        match = _CANDIDATE_CHOICE_RE.fullmatch(re.sub(r"\s+", "", text))
        if match is None:
            return None
        index = int(match.group(1))
        if 1 <= index <= candidate_count:
            return index
        return None

    async def _deliver_one_candidate(
        self,
        user_id: str,
        note_id: int,
        request: str,
        *,
        clear_active_search: bool = True,
    ) -> bool:
        """Send the picked candidate from a disambiguation question.

        Only called from the narrow "ambiguous" active-search follow-up path,
        where the candidate list was already vetted by the normal retrieval
        relevance gates before it was ever shown to the user. Pass
        ``clear_active_search=False`` when more than one candidate is still
        on offer, so the question stays open for a later reply to pick
        another one from the same list.
        """

        note = self.database.get_note_for_user(note_id, user_id)
        if note is None:
            return False
        status, delivered_text = await self._send_search_result(
            user_id, [SimpleNamespace(note=note)], "", request, direct_delivery=True
        )
        if status == "sent":
            if clear_active_search:
                self._clear_active_search(user_id)
            if delivered_text:
                self._record_assistant_response(
                    user_id,
                    delivered_text,
                    intent="search",
                    action_status="completed",
                )
            return True
        return False

    def _found_card(self, hits: list[Any], answer: str) -> dict[str, Any] | None:
        """r106: 「…」 when the reply is one stored text value itself
        (「…」 -> that note), so its code can be copied with a tap. A
        composed answer to a question, and files, photos and links, keep
        their own replies."""

        if len(hits) != 1:
            return None
        note = hits[0].note
        kind = self._result_kind(note)
        if kind == "link" and self._extract_urls(answer) == [answer.strip()]:
            return self._original_card(note, "link", url=answer.strip())  # r180: never bare
        if kind is not None:
            return None
        stored = self._note_answer_text(note)
        if not stored or answer.strip() != stored.strip():
            return None
        try:
            return cards.found_answer(
                text=stored,
                saved_on=self._saved_on(note).strip("（）"),
                note_id=int(note["id"]),
                icon_base=self.settings.public_base_url,
            )
        except Exception:
            LOGGER.warning("Could not build the found card; sending the text", exc_info=True)
            return None

    async def _choices_card(
        self, hits: list[Any], owner: str, title: str = ""
    ) -> dict[str, Any] | None:
        """r121: a menu as a card -- photos as thumbnails (r107), anything
        else one row each (links, files, notes)."""

        card = await self._photo_choices_card(hits, owner, title=title)
        if card is not None or not hits:
            return card
        try:
            items = [
                {
                    "kind": self._result_kind(hit.note) or "note",
                    "label": self._candidate_label(hit.note),
                    "meta": self._choice_meta(hit.note),
                    "note_id": int(hit.note["id"]),
                }
                for hit in hits
            ]
            return cards.result_choices(
                items=items, icon_base=self.settings.public_base_url, title=title
            )
        except Exception:
            LOGGER.warning("Could not build the choices card; sending the text", exc_info=True)
            return None

    def _choice_meta(self, note: dict[str, Any]) -> str:
        """「…」: when it was saved, and a link's site."""

        parts = [self._saved_on(note).strip("（）")]
        if self._result_kind(note) == "link":
            urls = self._extract_urls(str(note.get("original_text") or ""))
            if urls:
                parts.append(urlsplit(urls[0]).netloc.removeprefix("www."))
        return " · ".join(part for part in parts if part)

    def _not_found_card(self, text: str) -> dict[str, Any] | None:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines or not lines[0].startswith("找不到符合"):
            return None
        title = lines[0].rstrip("。")
        if "「" in title:
            title = title.replace("找不到符合", "找不到", 1)
        tips = [line.removeprefix("・").strip() for line in lines[1:] if line.startswith("・")]
        try:
            return cards.not_found(title=title, tips=tips, icon_base=self.settings.public_base_url)
        except Exception:
            LOGGER.warning("Could not build the not-found card; sending the text", exc_info=True)
            return None

    @classmethod
    def _candidate_label(cls, note: dict[str, Any]) -> str:
        """A short, human-recognizable label for one disambiguation candidate.

        Prefers the file's own name — what the user is most likely to
        remember naming it, or recognize from the LINE share sheet — but
        falls back to the AI-generated summary when the name is one of this
        app's own auto-generated placeholders rather than something the
        user or sender actually chose.
        """

        file_name = str(note.get("file_name") or "").strip()
        if file_name and not _AUTO_GENERATED_FILE_NAME_RE.match(file_name):
            return file_name
        summary = str(note.get("summary") or "").strip()
        if summary:
            opening = _CAPTION_OPENING_RE.match(summary)
            trimmed = (
                summary[opening.end() :]
                if opening and opening.end() < len(summary)
                else summary
            )
            label = cls._short_user_summary(trimmed, 34).rstrip("。")
            if label:
                return label
        # r99: a note with neither summary nor real name is still told apart
        # by its own opening words, not a shared placeholder.
        original = str(note.get("original_text") or "").strip()
        if original and not file_name:
            label = cls._short_user_summary(original, 34).rstrip("。")
            if label:
                return label
        return file_name or "符合條件的內容"

    async def _list_recent_notes(self, user_id: str, request: str) -> None:
        """r173: 「…」 (the reader's list_notes) -- the newest
        notes, numbered, as the choices card, so a number sends that one. It
        was searched for as words and found nothing (11/29)."""

        notes = list(self.database.list_active_notes(user_id))[:RECENT_NOTES]
        if not notes:
            await self._respond(
                user_id, "還沒有存任何東西。傳文字、照片、檔案或連結給我，我就會記下來。",
                intent="search", action_status="unavailable")
            return
        hits = [SimpleNamespace(note=note) for note in notes]
        self._set_active_search(
            user_id, request=request, query=request, target_kind="unknown",
            wants_delivery=True, status="ambiguous",
            candidate_note_ids=[int(note["id"]) for note in notes], reason="最近存的")
        lines = [f"{index}. {self._candidate_label(note)}{self._saved_on(note)}"
                 for index, note in enumerate(notes, start=1)]
        await self._respond(
            user_id, f"最近存的 {len(notes)} 則，要看哪一則就回覆編號：\n" + "\n".join(lines),
            intent="search", action_status="clarifying",
            card=await self._choices_card(hits, user_id, title="最近存的"))

    @classmethod
    def _disambiguation_reply(cls, hits: list[Any]) -> str:
        lines = [
            f"{index}. {cls._candidate_label(hit.note)}{cls._saved_on(hit.note)}"
            for index, hit in enumerate(hits, start=1)
        ]
        return f"找到 {len(hits)} 筆可能符合，請回覆編號：\n" + "\n".join(lines)

    @classmethod
    def _unconfirmed_reply(cls, hits: list[Any]) -> str:
        """r118: what the review found when the answer step did not confirm
        it -- offered, never sent on its own."""

        lines = [
            f"{index}. {cls._candidate_label(hit.note)}{cls._saved_on(hit.note)}"
            for index, hit in enumerate(hits, start=1)
        ]
        if len(lines) == 1:
            return f"不確定是不是你要的，最接近的是：\n{lines[0]}\n是的話回覆 1。"
        return "不確定是不是你要的，最接近的有這幾筆，請回覆編號：\n" + "\n".join(lines)

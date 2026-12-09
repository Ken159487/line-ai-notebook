"""Finding something said earlier in the chat (「…」)."""

from __future__ import annotations

import logging
import re
from typing import Any

from app import cards
from app.dialogue import split_text_chunks
from app.search import fuzzy_score

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

_CONVERSATION_SIGNAL_RE = re.compile(
    r"[\u3400-\u9fff]{2,}|[A-Za-z][A-Za-z0-9+._:/-]{1,}"
)
_CONVERSATION_QUERY_FILLERS = frozenset(
    {
        "之前",
        "以前",
        "上次",
        "曾經",
        "剛才",
        "剛剛",
        "我",
        "有",
        "傳",
        "傳過",
        "傳給我",
        "發",
        "發給我",
        "找",
        "找一個",
        "找一張",
        "找一段",
        "幫我",
        "請",
        "把",
        "給我",
        "一個",
        "一張",
        "一段",
        "那個",
        "這個",
        "那張",
        "這張",
        "那份",
        "這份",
        "它",
        "內容",
        "原始",
        "原始碼",
        "連結",
        "網址",
        "網站",
        "圖片",
        "照片",
        "相片",
        "程式",
        "程式碼",
        "code",
    }
)
_CONVERSATION_CODE_MARKERS = (
    "#include",
    "void setup",
    "void loop",
    "serial.",
    "arduino",
    "python",
    "javascript",
    "typescript",
    "def ",
    "class ",
    "import ",
    "const ",
    "function ",
    "{",
    "};",
)


class ConversationHistory:
    def _conversation_history_hits(
        self,
        user_id: str,
        request: str,
        *,
        requested_kinds: set[str],
    ) -> list[dict[str, Any]]:
        """Find scoped text/code/URL evidence that was never saved as a note.

        The export showed that useful Arduino snippets and URLs can exist only
        in conversation turns.  This is deliberately a local, conservative
        fallback: it never searches another scope and it never treats deleted
        attachment rows as live artifacts.
        """

        if not hasattr(self.database, "recent_conversation"):
            return []
        signals = self._conversation_signals(request)
        if not signals:
            return []
        try:
            turns = self.database.recent_conversation(user_id, limit=100)
        except TypeError:
            turns = self.database.recent_conversation(user_id, 100)
        except Exception:
            LOGGER.exception("Could not read scoped conversation history")
            return []
        normalized_request = re.sub(r"\s+", "", request).casefold()
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        for offset, turn in enumerate(reversed(turns)):
            role = str(turn.get("role") or "").casefold()
            content = str(turn.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue
            compact_content = re.sub(r"\s+", "", content).casefold()
            if compact_content == normalized_request:
                # _handle_text persists the current message before routing it.
                continue
            key = compact_content[:12_000]
            if key in seen:
                continue
            seen.add(key)
            urls = self._extract_urls(content)
            is_code = self._looks_like_code(content)
            kind = "link" if urls else ("code" if is_code else "note")
            if requested_kinds and not self._conversation_kind_allowed(
                kind,
                requested_kinds,
            ):
                continue
            # Assistant turns are useful for a previously surfaced URL or code
            # block, but generic assistant prose is not treated as user data.
            if role == "assistant" and not (urls or is_code):
                continue
            score = self._conversation_history_score(
                signals,
                content,
                request,
                has_url=bool(urls),
                is_code=is_code,
            )
            if score < 0.45:
                continue
            candidates.append(
                {
                    "content": content,
                    "created_at": str(turn.get("created_at") or ""),
                    "kind": kind,
                    "role": role,
                    "score": score + max(0.0, 0.01 - offset * 0.0001),
                    "urls": urls,
                }
            )
        candidates.sort(
            key=lambda item: (float(item["score"]), str(item.get("created_at") or "")),
            reverse=True,
        )
        return candidates[:3]

    @staticmethod
    def _conversation_signals(request: str) -> list[str]:
        cleaned = request.casefold()
        for filler in sorted(_CONVERSATION_QUERY_FILLERS, key=len, reverse=True):
            cleaned = cleaned.replace(filler.casefold(), " ")
        signals: list[str] = []
        for match in _CONVERSATION_SIGNAL_RE.finditer(cleaned):
            value = match.group(0).strip()
            if not value or value in _CONVERSATION_QUERY_FILLERS:
                continue
            if re.fullmatch(r"[\u3400-\u9fff]+", value):
                if len(value) >= 2:
                    signals.append(value)
                    signals.extend(
                        value[index : index + 2]
                        for index in range(len(value) - 1)
                    )
            elif len(value) >= 2:
                signals.append(value)
        return list(dict.fromkeys(signals))[:24]

    @classmethod
    def _conversation_history_score(
        cls,
        signals: list[str],
        content: str,
        request: str,
        *,
        has_url: bool,
        is_code: bool,
    ) -> float:
        note = {
            "original_text": content,
            "extracted_text": content,
            "summary": content[:500],
        }
        compact = re.sub(r"[^0-9A-Za-z\u3400-\u9fff]+", "", content).casefold()
        matched = sum(1 for signal in signals if signal.casefold() in compact)
        direct_ratio = matched / max(1, len(signals))
        fuzzy = max((fuzzy_score(signal, note) for signal in signals), default=0.0)
        score = 0.72 * direct_ratio + 0.16 * fuzzy
        compact_request = re.sub(r"\s+", "", request).casefold()
        if has_url and any(term in compact_request for term in ("連結", "網址", "網站", "url")):
            score += 0.18
        if is_code and any(
            term in compact_request
            for term in ("程式", "程式碼", "原始碼", "code", "arduino", "python")
        ):
            score += 0.18
        return min(1.0, score)

    @staticmethod
    def _looks_like_code(content: str) -> bool:
        lowered = content.casefold()
        marker_count = sum(marker in lowered for marker in _CONVERSATION_CODE_MARKERS)
        return marker_count >= 2 or bool(
            re.search(
                r"(?:#include\s*<|void\s+setup\s*\(|def\s+\w+\s*\(|```(?:arduino|python|cpp)?)",
                lowered,
            )
        )

    @staticmethod
    def _conversation_kind_allowed(kind: str, requested_kinds: set[str]) -> bool:
        if kind == "link":
            return "link" in requested_kinds or not requested_kinds
        if kind == "code":
            return "note" in requested_kinds or not requested_kinds
        return "note" in requested_kinds or not requested_kinds

    async def _answer_conversation_history(
        self,
        user_id: str,
        request: str,
        hits: list[dict[str, Any]],
        *,
        wants_delivery: bool,
        requested_kinds: set[str],
    ) -> bool:
        if not hits:
            return False
        top = hits[0]
        if len(hits) > 1:
            second = hits[1]
            if (
                float(top["score"]) - float(second["score"]) < 0.08
                and top.get("kind") == second.get("kind")
            ):
                choices = "、".join(
                    self._conversation_history_summary(item)
                    for item in hits[:3]
                )
                await self._respond(
                    user_id,
                    f"我找到幾段可能相關的歷史內容：{choices}。請補充一個關鍵字或檔名。",
                    intent="search",
                    action_status="clarifying",
                )
                return True
        kind = str(top.get("kind") or "note")
        content = str(top.get("content") or "").strip()
        urls = list(top.get("urls") or self._extract_urls(content))
        if kind == "link" and urls and (wants_delivery or "link" in requested_kinds):
            await self._push_card_or_texts(
                user_id, ["找到之前對話中的連結。", *urls[:3]], self._history_links_card(urls), None
            )
            self._record_assistant_response(
                user_id,
                "\n".join(["找到之前對話中的連結。", *urls[:3]]),
                intent="search",
                action_status="completed",
            )
            return True
        if kind == "code":
            chunks = split_text_chunks(content, size=1800, overlap=0, limit=8)
            if chunks:
                texts = ["找到之前對話中的程式內容：", *chunks]
                await self._push_text_sequence(user_id, texts)
                self._record_assistant_response(
                    user_id,
                    "\n\n".join(texts)[:7_800],
                    intent="search",
                    action_status="completed",
                )
                return True
        if urls and wants_delivery:
            await self._push_card_or_texts(user_id, urls[:3], self._history_links_card(urls), None)
            self._record_assistant_response(
                user_id,
                "\n".join(urls[:3]),
                intent="search",
                action_status="completed",
            )
            return True
        excerpt = self._short_user_summary(content, 900) or content[:900]
        card = None
        try:
            card = cards.note_found(
                text=excerpt, saved_on="", note_id=None,
                icon_base=self.settings.public_base_url, title="之前對話中的內容",
            )
        except Exception:
            LOGGER.warning("Could not build the past-conversation card", exc_info=True)
        await self._respond(
            user_id,
            f"找到之前對話中的相關內容：\n{excerpt}",
            intent="search",
            action_status="completed",
            card=card,
        )
        return True

    def _history_links_card(self, urls: list[str]) -> dict[str, Any] | None:
        """r123: links found in past conversation (not a saved note) as the
        link card: no #id and no 看摘要, up to three boxes."""

        try:
            return cards.link_found(
                url=urls[0], subject="", source="", saved_on="", note_id=None,
                icon_base=self.settings.public_base_url, title="之前對話中的連結",
                more_urls=urls[1:3],
            )
        except Exception:
            LOGGER.warning("Could not build the past-conversation link card", exc_info=True)
            return None

    @classmethod
    def _conversation_history_summary(cls, hit: dict[str, Any]) -> str:
        kind = str(hit.get("kind") or "note")
        if kind == "code":
            return "一段程式碼"
        if kind == "link":
            return cls._short_user_summary(str(hit.get("content") or "連結"), 48) or "一個連結"
        return cls._short_user_summary(str(hit.get("content") or "相關內容"), 48) or "一段文字"

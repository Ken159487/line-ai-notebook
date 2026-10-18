from __future__ import annotations

import asyncio
from pathlib import Path

from google import genai
from google.genai import types

from app.models import (
    AssistantCommand,
    ConfirmationUnderstanding,
    ConversationAnswer,
    NoteAnalysis,
    QueryRewrite,
    RetrievalAssessment,
    SearchAnswer,
    TextUnderstanding,
    UnavailableAnswer,
)
from app.prompts import (
    conversation_answer_prompt,
    dialogue_prompt,
    grounded_answer_prompt,
    retrieval_assessment_prompt,
    rewrite_search_prompt,
    unavailable_prompt,
)
from app.understanding import MAX_OUTPUT_TOKENS, Reading, Understanding


class GeminiService:
    MEDIA_FALLBACK_MODEL = "gemini-3.5-flash-lite"

    def __init__(
        self,
        api_key: str,
        model: str,
        embedding_model: str,
        embedding_dimensions: int,
    ):
        # Every other external client in this codebase has an explicit
        # timeout (line.py/telegram.py 30-180s, cloudflare.py 90s,
        # web.py 120s) — this one didn't, so a hung call could permanently
        # occupy one of the 4 worker_concurrency slots. Gemini is also the
        # fallback exercised precisely when Cloudflare is degraded, which is
        # exactly when network trouble is more likely (r29). 90s matches
        # Cloudflare's timeout since the two stand in for each other.
        self.client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=90_000)
        )
        self.model = model
        self.embedding_model = embedding_model
        self.embedding_dimensions = embedding_dimensions

    async def understand_text(
        self,
        content: str,
        context: str = "",
    ) -> TextUnderstanding:
        content = content[:80_000]
        prompt = (
            "你是私人 AI 記事本的意圖判斷與資料整理器。判斷使用者這句話的用途：\n"
            "- save：提供新資訊、備忘、待辦或任何要保存的內容。不是明確查詢或取消時，"
            "一律選 save。\n"
            "- search：詢問以前保存過的內容、行程、待辦、圖片或檔案，即使只提供模糊的"
            "人物、場景、時間、物品或內容線索。例如「我明天有要幹嘛嗎」或"
            "「找之前那張有紅色招牌的照片」。\n"
            "- cancel：要求取消、刪除或移除以前保存的事項。例如「取消明天去拿包裹」。\n"
            "若訊息包含一個新網址，純網址或詢問該網址內容預設為 save；只有明確"
            "尋找以前保存的網址才是 search，明確刪除以前保存的網址才是 cancel。\n"
            "search 或 cancel 時，query 要改寫成適合搜尋既有記事的精簡繁體中文；"
            "save 時 query 留空。\n"
            "target_kind 判斷 note、image、file、link 或 unknown；要求傳給我、給我看、"
            "找出那張圖等原媒體，或回想先前傳過的圖片、檔案、連結且未詢問內容時，"
            "wants_delivery=true；只詢問內容時為 false。\n"
            "若為 save，同時產生客觀摘要、搜尋標籤與可搜尋資訊，不得補充或猜測；"
            "摘要需保留人名、地點、日期、金額、網址與重要數字。\n"
            "若為 search 或 cancel，summary、tags、searchable_text 可留空。\n\n"
            f"使用者文字：\n{content}"
        )
        if context:
            prompt += (
                "\n\n最近對話（用來理解承接語意與代名詞）：\n"
                f"{context[:12_000]}"
            )
        return await asyncio.to_thread(self._structured_understanding, prompt)

    async def interpret_command(
        self,
        content: str,
        context: str = "",
    ) -> AssistantCommand:
        prompt = dialogue_prompt(content, context)
        return await asyncio.to_thread(self._structured_assistant_command, prompt)

    async def understand_message(self, prompt: str) -> Reading:
        """r138: one structured reading of a message (app/understanding.py),
        with the tokens it used so the budget can count them.

        generate_content, not interactions: measured on the Pi 2026-10-17 on
        the same 830-token prompt, interactions took 6-7s every time, even
        with thinking at 0 tokens; generate_content took 1-3s."""

        return await asyncio.to_thread(self._structured_reading, prompt)

    def _structured_reading(self, prompt: str) -> Reading:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="minimal"),
                max_output_tokens=MAX_OUTPUT_TOKENS,
                response_mime_type="application/json",
                response_json_schema=Understanding.model_json_schema(),
            ),
        )
        usage = response.usage_metadata
        return Reading(
            Understanding.model_validate_json(response.text or ""),
            input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            # Thinking is billed as output too.
            output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0)
            + int(getattr(usage, "thoughts_token_count", 0) or 0),
        )

    async def understand_confirmation(
        self,
        content: str,
    ) -> ConfirmationUnderstanding:
        prompt = (
            "使用者正在回答「是否確定取消並刪除剛找到的記事」。判斷自然語言："
            "同意刪除、確認、確定、取消掉、刪掉、照做是 confirm；不要取消、"
            "算了、保留、先不要是 reject；無關內容才是 other。\n\n"
            f"使用者回答：{content[:2_000]}"
        )
        return await asyncio.to_thread(
            self._structured_confirmation,
            prompt,
        )

    async def analyze_text(self, content: str, title: str = "") -> NoteAnalysis:
        content = content[:80_000]
        prompt = (
            "你是私人記事本的資料整理器。只根據提供內容整理，不得補充或猜測。\n"
            "使用繁體中文。摘要需保留人名、地點、日期、金額、網址與重要數字。\n"
            f"標題或檔名：{title or '無'}\n\n內容：\n{content}"
        )
        return await asyncio.to_thread(self._structured_analysis, prompt)

    def _structured_understanding(self, prompt: str) -> TextUnderstanding:
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": TextUnderstanding.model_json_schema(),
            },
        )
        return TextUnderstanding.model_validate_json(interaction.output_text)

    def _structured_assistant_command(self, prompt: str) -> AssistantCommand:
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": AssistantCommand.model_json_schema(),
            },
        )
        return AssistantCommand.model_validate_json(interaction.output_text)

    def _structured_confirmation(self, prompt: str) -> ConfirmationUnderstanding:
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ConfirmationUnderstanding.model_json_schema(),
            },
        )
        return ConfirmationUnderstanding.model_validate_json(interaction.output_text)

    async def analyze_media(
        self,
        path: Path,
        mime_type: str,
        extracted_text: str = "",
    ) -> NoteAnalysis:
        prompt = (
            "分析這份私人記事資料。進行必要的 OCR 或內容辨識，只能描述檔案中"
            "實際存在的資訊。使用繁體中文；摘要需保留人名、地點、日期、金額、"
            "網址與重要數字。searchable_text 必須詳細列出所有明顯可見的物件、"
            "人物、動物、主色與次要顏色、外觀特徵、場景、動作、文字、構圖及"
            "常見口語別稱，讓使用者即使沒有使用標籤原詞，也能用近似描述找到。"
            "例如黑白相間的貓可同時記錄黑色、白色、黑白貓、賓士貓、長毛貓等"
            "實際符合的視覺描述；不得加入畫面不存在的事物。"
        )
        if extracted_text:
            prompt += f"\n\n本機已擷取文字：\n{extracted_text[:60_000]}"
        try:
            return await asyncio.to_thread(
                self._structured_analysis_with_media,
                prompt,
                path,
                mime_type,
                self.model,
            )
        except Exception as error:
            if not self.is_quota_error(error):
                raise
            return await asyncio.to_thread(
                self._structured_analysis_with_media,
                prompt,
                path,
                mime_type,
                self.MEDIA_FALLBACK_MODEL,
            )

    def _structured_analysis(self, prompt: str) -> NoteAnalysis:
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": NoteAnalysis.model_json_schema(),
            },
        )
        return NoteAnalysis.model_validate_json(interaction.output_text)

    def _structured_analysis_with_media(
        self,
        prompt: str,
        path: Path,
        mime_type: str,
        model: str,
    ) -> NoteAnalysis:
        response = self.client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=NoteAnalysis,
            ),
        )
        if isinstance(response.parsed, NoteAnalysis):
            return response.parsed
        return NoteAnalysis.model_validate_json(response.text)

    @staticmethod
    def is_quota_error(error: Exception) -> bool:
        message = str(error).lower()
        return (
            "resource_exhausted" in message
            or "quota exceeded" in message
            or ("429" in message and "quota" in message)
        )

    async def embed_document(self, content: str, title: str = "") -> list[float]:
        prepared = f"title: {title or 'none'} | text: {content[:80_000]}"
        return await asyncio.to_thread(self._embed, prepared)

    async def embed_query(self, query: str) -> list[float]:
        prepared = f"task: question answering | query: {query[:10_000]}"
        return await asyncio.to_thread(self._embed, prepared)

    async def embed_media(
        self,
        path: Path,
        mime_type: str,
        searchable_text: str,
    ) -> list[float]:
        return await asyncio.to_thread(
            self._embed_media,
            path,
            mime_type,
            searchable_text,
        )

    def _embed(self, content: str) -> list[float]:
        result = self.client.models.embed_content(
            model=self.embedding_model,
            contents=content,
            config=types.EmbedContentConfig(
                output_dimensionality=self.embedding_dimensions,
            ),
        )
        if not result.embeddings:
            raise RuntimeError("Gemini returned no embedding")
        return [float(value) for value in result.embeddings[0].values]

    def _embed_media(
        self,
        path: Path,
        mime_type: str,
        searchable_text: str,
    ) -> list[float]:
        prepared = (
            "task: retrieval document | multimodal private notebook item | "
            f"metadata: {searchable_text[:20_000]}"
        )
        result = self.client.models.embed_content(
            model=self.embedding_model,
            contents=[
                prepared,
                types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type),
            ],
            config=types.EmbedContentConfig(
                output_dimensionality=self.embedding_dimensions,
            ),
        )
        if not result.embeddings:
            raise RuntimeError("Gemini returned no multimodal embedding")
        return [float(value) for value in result.embeddings[0].values]

    async def answer_search(self, question: str, context: str) -> SearchAnswer:
        prompt = grounded_answer_prompt(question, context)
        return await asyncio.to_thread(self._structured_search_answer, prompt)

    async def assess_retrieval(
        self,
        question: str,
        context: str,
        *,
        wants_delivery: bool = False,
    ) -> RetrievalAssessment:
        return await asyncio.to_thread(
            self._structured_retrieval_assessment,
            retrieval_assessment_prompt(question, context, wants_delivery=wants_delivery),
        )

    async def answer_conversation(
        self,
        message: str,
        context: str = "",
    ) -> ConversationAnswer:
        return await asyncio.to_thread(
            self._structured_conversation_answer,
            conversation_answer_prompt(message, context),
        )

    async def explain_unavailable(
        self,
        request: str,
        context: str = "",
        reason: str = "",
    ) -> UnavailableAnswer:
        prompt = unavailable_prompt(request, context, reason)
        return await asyncio.to_thread(self._structured_unavailable, prompt)

    async def rewrite_search_query(
        self,
        request: str,
        context: str,
    ) -> QueryRewrite:
        prompt = rewrite_search_prompt(request, context)
        return await asyncio.to_thread(self._structured_query_rewrite, prompt)

    def _structured_search_answer(self, prompt: str) -> SearchAnswer:
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": SearchAnswer.model_json_schema(),
            },
        )
        return SearchAnswer.model_validate_json(interaction.output_text)

    def _structured_retrieval_assessment(self, prompt: str) -> RetrievalAssessment:
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": RetrievalAssessment.model_json_schema(),
            },
        )
        return RetrievalAssessment.model_validate_json(interaction.output_text)

    def _structured_conversation_answer(self, prompt: str) -> ConversationAnswer:
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ConversationAnswer.model_json_schema(),
            },
        )
        return ConversationAnswer.model_validate_json(interaction.output_text)

    def _structured_unavailable(self, prompt: str) -> UnavailableAnswer:
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": UnavailableAnswer.model_json_schema(),
            },
        )
        return UnavailableAnswer.model_validate_json(interaction.output_text)

    def _structured_query_rewrite(self, prompt: str) -> QueryRewrite:
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": QueryRewrite.model_json_schema(),
            },
        )
        return QueryRewrite.model_validate_json(interaction.output_text)

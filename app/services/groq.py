from __future__ import annotations

import asyncio
import base64
import io
import json
import re
from pathlib import Path
from typing import TypeVar

import httpx
from PIL import Image, ImageOps
from pydantic import BaseModel

from app.models import (
    AssistantCommand,
    ConfirmationUnderstanding,
    ConversationAnswer,
    NoteAnalysis,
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
    unavailable_prompt,
)
from app.understanding import MAX_OUTPUT_TOKENS, Reading, Understanding

ModelT = TypeVar("ModelT", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
# Defense in depth: "reasoning_format": "hidden" in the request already
# asks Groq to omit this, but strip it anyway if a future model/config
# change reintroduces the trace, rather than failing to parse at all.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


class GroqAIError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class GroqService:
    """Client for Groq's OpenAI-compatible chat completions API.

    Vision support added 2026-08-18 as the primary image analyzer
    (Cloudflare stays as its fallback) after Cloudflare's format errors and
    Gemini's slow/exhausted responses made image saves take 16-95s instead
    of the usual ~1-2s. The vision model is documented as not supporting
    json_schema structured outputs, so analyze_media asks for JSON in the
    prompt (matching CloudflareService's existing text-fallback parsing)
    and parses the response text leniently.

    Text summarization (analyze_text) added the same day as an experiment
    after analyze_text's actual primary (Cloudflare) was live-measured at
    ~38s for a short note -- matching the ~35-45s observed for real
    link/text saves. openai/gpt-oss-20b supports strict json_schema output
    and answered comparable content in ~0.6-0.8s in live testing.

    Dialogue/understanding methods (understand_text, interpret_command,
    understand_confirmation, assess_retrieval, answer_search,
    answer_conversation, explain_unavailable) added 2026-08-19 as
    Cloudflare's FALLBACK for these functions -- not primary. An earlier
    attempt (r47, 2026-08-18) made Groq primary here and was rolled back
    within hours: real production traffic reproduced Groq misjudging an
    unrelated new command as a continuation of unrelated prior context, and
    once leaking raw English internal reasoning straight into a user-facing
    reply. Cloudflare stays primary so normal-path behavior is byte-for-byte
    unchanged; Groq only gets exercised when Cloudflare is already down or
    quota-exhausted, i.e. when the alternative is Gemini at 24-57s per call
    or complete failure, not Cloudflare's normal ~1-4s. The English-leak
    failure mode specifically is now caught by
    Processor._looks_like_chinese_explanation() regardless of which
    provider produced it. rewrite_search_query is deliberately NOT included
    here -- r47 found it fabricates specific details on thin-context input,
    a problem orthogonal to primary-vs-fallback ordering, so it stays on
    the original Cloudflare->Gemini chain.
    """

    def __init__(
        self,
        api_key: str,
        vision_model: str = "qwen/qwen3.6-27b",
        client: httpx.AsyncClient | None = None,
        text_model: str = "openai/gpt-oss-20b",
        understanding_model: str = "openai/gpt-oss-120b",
    ):
        self.api_key = api_key
        self.vision_model = vision_model
        self.text_model = text_model
        self.understanding_model = understanding_model
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(45.0, connect=15.0),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )
        self._owns_client = client is None

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    _NOTE_ANALYSIS_JSON_SCHEMA = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "searchable_text": {"type": "string"},
        },
        "required": ["summary", "tags", "searchable_text"],
        "additionalProperties": False,
    }

    async def analyze_text(self, content: str, title: str = "") -> NoteAnalysis:
        prompt = (
            "請整理這份私人記事。只根據內容，不得捏造。摘要使用繁體中文，"
            "搜尋文字要包含人名、地點、日期、物件、顏色、品牌、金額、行動、"
            "同義詞與常見口語說法，讓使用者日後只記得模糊描述也能找到。\n"
            "summary 限制 120 字，tags 最多 8 個，searchable_text 限制 1200 字，"
            "務必回傳完整 JSON，不要重複整份原文。\n"
            f"標題：{title or '無'}\n\n內容：\n{content[:80_000]}"
        )
        payload = {
            "model": self.text_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1400,
            "temperature": 0.1,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "note_analysis",
                    "strict": True,
                    "schema": self._NOTE_ANALYSIS_JSON_SCHEMA,
                },
            },
            # gpt-oss-20b is a reasoning model; without these it spends the
            # whole max_tokens budget on hidden-from-us reasoning tokens and
            # returns empty content with finish_reason=length -- confirmed
            # via a live request. reasoning_effort=low + include_reasoning
            # =false keeps the budget for the actual JSON answer.
            "reasoning_effort": "low",
            "include_reasoning": False,
        }
        data = await self._chat_completion_json(payload)
        return NoteAnalysis.model_validate(data)

    async def _structured(
        self,
        prompt: str,
        result_type: type[ModelT],
        *,
        max_tokens: int,
    ) -> ModelT:
        """Generic structured-output call sharing one JSON-schema request
        shape across the dialogue/understanding methods below -- mirrors
        CloudflareService._structured()'s own pattern (passing
        result_type.model_json_schema() straight through as a non-strict
        json_schema response_format) so the exact same prompts and schemas
        already proven against Cloudflare/Gemini get reused unmodified."""

        payload = {
            "model": self.text_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "只輸出符合指定 JSON schema 的資料，不要加前言、"
                        "Markdown 或程式碼區塊。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": result_type.__name__,
                    "schema": result_type.model_json_schema(),
                },
            },
            "max_tokens": max_tokens,
            "temperature": 0.1,
            "reasoning_effort": "low",
            "include_reasoning": False,
        }
        data = await self._chat_completion_json(payload)
        return result_type.model_validate(data)

    async def understand_text(
        self,
        content: str,
        context: str = "",
    ) -> TextUnderstanding:
        prompt = (
            "你是繁體中文私人 AI 記事本的意圖判斷器。判斷使用者是要：\n"
            "- save：保存一段新資訊、提醒、想法或待辦。\n"
            "- search：詢問、尋找或回想以前保存的資訊。\n"
            "- cancel：取消或刪除以前保存的事項。\n"
            "問句通常是 search，不可當成新記事。像「取消明天拿包裹」是 cancel；"
            "像「不要忘記明天帶雨傘」是 save。\n"
            "如果訊息帶有一個新的網址，純網址或詢問該網址是什麼，預設是 save 並"
            "辨識網址內容；只有明確在找以前保存的連結才是 search，明確要求刪除"
            "以前保存的連結才是 cancel。\n"
            "save 時同時產生客觀摘要、完整搜尋詞與同義詞；search/cancel 時 query "
            "要保留真正想找的主體，summary、tags、searchable_text 可以簡短。"
            "target_kind 判斷要找的是 note、image、file、link 或 unknown；"
            "要求『傳給我』『給我看』『找出那張圖』等原媒體，或回想先前傳過的"
            "圖片、檔案、連結且未詢問內容時 wants_delivery=true；只詢問內容而沒有"
            "要原檔時為 false。\n\n"
            f"使用者訊息：\n{content[:80_000]}"
        )
        if context:
            prompt += (
                "\n\n最近對話（用來理解承接語意與代名詞）：\n"
                f"{context[:12_000]}"
            )
        return await self._structured(prompt, TextUnderstanding, max_tokens=500)

    async def interpret_command(
        self,
        content: str,
        context: str = "",
    ) -> AssistantCommand:
        prompt = dialogue_prompt(content, context)
        return await self._structured(prompt, AssistantCommand, max_tokens=800)

    async def understand_confirmation(
        self,
        content: str,
    ) -> ConfirmationUnderstanding:
        prompt = (
            "使用者正在回答「是否確定取消並刪除剛找到的記事」。理解自然語言："
            "同意刪除、確認、確定、取消掉、刪掉、照做等是 confirm；不要取消、"
            "算了、保留、先不要等是 reject；與此問題無關才是 other。\n\n"
            f"使用者回答：{content[:2_000]}"
        )
        return await self._structured(
            prompt,
            ConfirmationUnderstanding,
            max_tokens=100,
        )

    async def answer_search(self, question: str, context: str) -> SearchAnswer:
        prompt = grounded_answer_prompt(question, context)
        return await self._structured(prompt, SearchAnswer, max_tokens=700)

    async def assess_retrieval(
        self,
        question: str,
        context: str,
        *,
        wants_delivery: bool = False,
    ) -> RetrievalAssessment:
        return await self._structured(
            retrieval_assessment_prompt(question, context, wants_delivery=wants_delivery),
            RetrievalAssessment,
            max_tokens=320,
        )

    async def answer_conversation(
        self,
        message: str,
        context: str = "",
    ) -> ConversationAnswer:
        return await self._structured(
            conversation_answer_prompt(message, context),
            ConversationAnswer,
            max_tokens=240,
        )

    async def explain_unavailable(
        self,
        request: str,
        context: str = "",
        reason: str = "",
    ) -> UnavailableAnswer:
        prompt = unavailable_prompt(request, context, reason)
        return await self._structured(prompt, UnavailableAnswer, max_tokens=160)

    async def understand_message(self, prompt: str) -> Reading:
        """r138: one structured reading of a message (app/understanding.py),
        with the tokens it used. gpt-oss-120b, not the 20b the other calls
        use: until the user tops up Gemini (「…」), the free
        tier's 120b (1,000 requests a day, 8,000 tokens a minute, measured
        2026-10-18) reads what the rules cannot."""

        payload = {
            "model": self.understanding_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "只輸出符合指定 JSON schema 的資料，不要加前言、"
                        "Markdown 或程式碼區塊。回覆使用者的文字一律用台灣繁體中文。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "Understanding",
                    "schema": Understanding.model_json_schema(),
                },
            },
            # Reasoning is counted in max_tokens; low effort leaves the rest
            # for the answer (see analyze_text).
            "max_tokens": MAX_OUTPUT_TOKENS + 600,
            "temperature": 0.1,
            "reasoning_effort": "low",
            "include_reasoning": False,
        }
        body = await self._chat_completion(payload)
        usage = body.get("usage") or {}
        return Reading(
            Understanding.model_validate(self._json_content(body)),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        )

    async def _chat_completion_json(self, payload: dict) -> dict:
        return self._json_content(await self._chat_completion(payload))

    async def _chat_completion(self, payload: dict) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            response = await self.client.post(self.base_url, headers=headers, json=payload)
        except httpx.HTTPError as error:
            raise GroqAIError("Groq API 連線失敗") from error
        if response.is_error:
            raise GroqAIError(
                f"Groq API 呼叫失敗：{response.status_code} {response.text[:500]}",
                response.status_code,
            )
        try:
            body = response.json()
        except json.JSONDecodeError as error:
            raise GroqAIError("Groq API 回傳無效 JSON") from error
        if not isinstance(body, dict):
            raise GroqAIError("Groq API 回傳無效 JSON")
        return body

    @staticmethod
    def _json_content(body: dict) -> dict:
        choices = body.get("choices") or []
        if not choices:
            raise GroqAIError("Groq API 沒有回傳任何結果")
        content = choices[0].get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise GroqAIError("Groq API 回傳空白內容")
        content = _THINK_BLOCK_RE.sub("", content).strip()
        cleaned = _JSON_FENCE_RE.sub("", content).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start == -1 or end == -1 or end < start:
                raise GroqAIError("Groq API 回傳格式不正確") from None
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError as error:
                raise GroqAIError("Groq API 回傳格式不正確") from error

    async def analyze_media(
        self,
        path: Path,
        mime_type: str,
        extracted_text: str = "",
    ) -> NoteAnalysis:
        if not mime_type.startswith("image/"):
            raise GroqAIError(f"Groq vision 不支援此媒體格式：{mime_type}")
        image_data_uri = await asyncio.to_thread(self._image_data_uri, path, mime_type)
        prompt = (
            "你是私人記事本的圖片整理器。仔細觀察這張圖片的每個視覺重點"
            "（人物、物件、顏色、場景、品牌、文字、UI 元素），只根據實際"
            "看到的內容整理，不得捏造。使用繁體中文，只輸出符合以下 JSON"
            "格式的內容，不要加前言、Markdown 或程式碼區塊：\n"
            '{"summary": "最多120字的客觀摘要", '
            '"tags": ["最多8個繁體中文搜尋標籤，不要重複"], '
            '"searchable_text": "整理人名、地點、日期、物件、顏色、品牌、'
            '金額等可搜尋資訊，最多1200字，不得捏造"}'
        )
        if extracted_text.strip():
            prompt += f"\n\n圖片中已擷取的文字：\n{extracted_text[:20_000]}"
        payload = {
            "model": self.vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_uri}},
                    ],
                }
            ],
            "max_tokens": 1400,
            "temperature": 0.1,
            # qwen/qwen3.6-27b is a reasoning model that otherwise wraps its
            # answer in a <think>...</think> trace before the actual JSON,
            # which broke naive fence-stripping (the response doesn't start
            # with ```json, it starts with the think block). "hidden"
            # returns only the final answer -- confirmed via a live request
            # against the real API, not just documentation.
            "reasoning_format": "hidden",
            # "hidden" only hides reasoning from the response text -- it
            # does not stop the model from spending completion tokens on
            # it. A 2026-08-18 production audit found 2 of 11 real image
            # saves that day failing with "…"/"…"; a
            # live reproduction confirmed the cause: reasoning_effort left
            # at its default consumed the entire 1400-token budget on
            # hidden reasoning, hit finish_reason="length", and returned
            # empty content -- this model only accepts "none" or "default"
            # for this field (not gpt-oss-20b's low/medium/high). "none"
            # disables reasoning outright: same request completed in 127
            # tokens with finish_reason="stop" and a correct, complete
            # answer.
            "reasoning_effort": "none",
        }
        data = await self._chat_completion_json(payload)
        return NoteAnalysis.model_validate(data)

    @staticmethod
    def _image_data_uri(path: Path, mime_type: str) -> str:
        data = path.read_bytes()
        if mime_type in {"image/jpeg", "image/png"} and len(data) <= 4 * 1024 * 1024:
            encoded = base64.b64encode(data).decode("ascii")
            return f"data:{mime_type};base64,{encoded}"

        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        image.thumbnail((2048, 2048))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=85)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

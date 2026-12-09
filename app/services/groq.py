from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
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
    ConversationSummary,
    NoteAnalysis,
    RetrievalAssessment,
    SearchAnswer,
    TextUnderstanding,
    UnavailableAnswer,
)
from app.prompts import (
    IMAGE_SEARCH_CHARS,
    NOTE_SUMMARY_CHARS,
    NOTE_TAGS,
    TEXT_SEARCH_CHARS,
    conversation_answer_prompt,
    conversation_summary_prompt,
    dialogue_prompt,
    grounded_answer_prompt,
    note_limits,
    retrieval_assessment_prompt,
    unavailable_prompt,
)
from app.understanding import MAX_OUTPUT_TOKENS, Reading, Understanding

ModelT = TypeVar("ModelT", bound=BaseModel)
LOGGER = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
# Defense in depth: "reasoning_format": "hidden" in the request already
# asks Groq to omit this, but strip it anyway if a future model/config
# change reintroduces the trace, rather than failing to parse at all.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
# r154: what of a note analyze_text reads. The free tier takes 8,000 tokens
# a minute, answer included, so a request of 80,000 characters was refused
# (413, 「…」) and the summary waited 11-15 s on Cloudflare;
# the note's full extracted text is still what search indexes.
SUMMARY_INPUT_CHARS = 5_000
# r155: a summary that ran out of room or came back in the wrong shape (400
# json_validate_failed: two PDFs on 11/27) is asked for once more, with more.
SUMMARY_TOKENS = (1_400, 2_400)
# r168: Groq's minute holds 1,000 output tokens for the vision model and it
# refuses outright a request that asks for more (「…
# 」: 11/24, 11/28, waiting does not help). An
# image's answer took 168-210 tokens when measured on 11/29.
VISION_TOKENS = 900
# r168: 800 ran out before the JSON was whole once (11/27, 「…
# 」); the reasoning is counted in it too.
COMMAND_TOKENS = 1_400
# r176: the user (11/29), shown the 20b reading 「…」 as deleting a note
# when the 120b's minute was spent: wait for the 120b instead, when Groq says
# it is this many seconds or fewer; past it, the 20b reads as before (r160).
WAIT_FOR_READER_SECONDS = 10.0
_TRY_AGAIN_RE = re.compile(r"try again in (\d+(?:\.\d+)?)(ms|s)\b")


def try_again_in(error: BaseException) -> float | None:
    """Seconds Groq says to wait after a 429 (「…」);
    None for any other error, or a 429 that says no time."""

    if not isinstance(error, GroqAIError) or error.status_code != 429:
        return None
    found = _TRY_AGAIN_RE.search(f"{error} {error.body}")
    if found is None:
        return None
    return float(found.group(1)) / (1000 if found.group(2) == "ms" else 1)


def without_titles(schema: object) -> object:
    """r173: a schema without pydantic's "title" of each field and model --
    words the reader is sent on every message that tell it nothing the
    names and descriptions do not. Only a title that is text goes: a field
    called title is a name whose value is its schema, and stays."""

    if isinstance(schema, list):
        return [without_titles(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return {key: without_titles(value) for key, value in schema.items()
            if not (key == "title" and isinstance(value, str))}


# r173: the reader's schema grew with the lookups; sent without the titles.
READING_SCHEMA = without_titles(Understanding.model_json_schema())


class GroqAIError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None, body: str = ""):
        super().__init__(message)
        self.status_code = status_code
        # r168: the whole answer, not the first 500 characters of the message.
        self.body = body


def _refused_for_shape(error: GroqAIError) -> dict | None:
    """r168: the answer Groq refused for its JSON shape, when it is a whole
    object -- or one object wrapped in a list, which gpt-oss-20b sometimes
    writes (11/17, 11/27: 「…」). The program's
    own models check it as they check any answer. None when there is no
    whole answer (cut off: 「…」)."""

    if error.status_code != 400 or "json_validate_failed" not in error.body:
        return None
    try:
        generated = json.loads(error.body)["error"]["failed_generation"]
        answer = json.loads(_JSON_FENCE_RE.sub("", str(generated)).strip())
    except (ValueError, KeyError, TypeError):
        return None
    if isinstance(answer, list) and len(answer) == 1:
        answer = answer[0]
    return answer if isinstance(answer, dict) else None


def _worth_another(error: BaseException) -> bool:
    """r160: a failure another model may not have: busy, down, unreachable,
    or a reading that did not fit the schema. Not 400/401/403 (the request
    or the key -- the same for every model)."""

    if isinstance(error, GroqAIError):
        return error.status_code is None or error.status_code == 429 or error.status_code >= 500
    return True  # ValueError: invalid JSON or a reading the schema refused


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
        understanding_fallback_model: str = "",
    ):
        self.api_key = api_key
        self.vision_model = vision_model
        self.text_model = text_model
        self.understanding_model = understanding_model
        self.understanding_fallback_model = understanding_fallback_model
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
            f"{note_limits(TEXT_SEARCH_CHARS)}\n"
            f"標題：{title or '無'}\n\n內容：\n{content[:SUMMARY_INPUT_CHARS]}"
        )
        for attempt, max_tokens in enumerate(SUMMARY_TOKENS):
            try:
                return await self._summarize(prompt, max_tokens)
            except GroqAIError as error:
                last = attempt == len(SUMMARY_TOKENS) - 1
                if last or "json_validate_failed" not in str(error):
                    raise
        raise AssertionError("unreachable")

    async def _summarize(self, prompt: str, max_tokens: int) -> NoteAnalysis:
        payload = {
            "model": self.text_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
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
        return await self._structured(prompt, AssistantCommand, max_tokens=COMMAND_TOKENS)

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

    async def summarize_conversation(self, previous: str, turns: str) -> ConversationSummary:
        """r158: the earlier conversation as a few points (the 20b text model)."""

        return await self._structured(
            conversation_summary_prompt(previous, turns), ConversationSummary, max_tokens=600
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
        2026-10-18) reads what the rules cannot.

        r160: when it is busy (429), down (5xx, no connection) or gives no
        reading that fits, the fallback model reads it once -- its own
        per-minute limit on the same free tier. The open-source comparison
        (item 3): OpenClaw tries a list of models in order; Nota had one, and
        a busy minute sent every message to the rules alone. What it read is
        checked the same way; the model is on the record."""

        try:
            return await self._understand(prompt, self.understanding_model)
        except (GroqAIError, ValueError) as first:
            error: GroqAIError | ValueError = first
            wait = try_again_in(error)
            if wait is not None and wait <= WAIT_FOR_READER_SECONDS:
                # r176: its minute is nearly back; the better reader is worth it.
                LOGGER.info("understanding waits %.1fs for %s after 429", wait,
                            self.understanding_model)
                await asyncio.sleep(wait + 0.3)
                try:
                    return await self._understand(prompt, self.understanding_model)
                except (GroqAIError, ValueError) as again:
                    error = again
            fallback = self.understanding_fallback_model
            if not fallback or fallback == self.understanding_model or not _worth_another(error):
                raise
            LOGGER.info("understanding falls back to %s after %s", fallback,
                        getattr(error, "status_code", None) or type(error).__name__)
            reading = await self._understand(prompt, fallback)
            return Reading(reading.understanding, reading.input_tokens, reading.output_tokens,
                           model=fallback)

    async def _understand(self, prompt: str, model: str) -> Reading:
        payload = {
            "model": model,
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
                    "schema": READING_SCHEMA,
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
        details = usage.get("prompt_tokens_details") or {}
        return Reading(
            Understanding.model_validate(self._json_content(body)),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=int((details.get("cached_tokens") if isinstance(details, dict)
                               else 0) or 0),
        )

    async def _chat_completion_json(self, payload: dict) -> dict:
        try:
            body = await self._chat_completion(payload)
        except GroqAIError as error:
            answer = _refused_for_shape(error)
            if answer is None:
                raise
            LOGGER.warning("Groq refused an answer for its JSON shape; it is read here")
            return answer
        return self._json_content(body)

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
                body=response.text,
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
            answer = json.loads(cleaned)
            # r168: one object wrapped in a list is that object.
            if isinstance(answer, list) and len(answer) == 1 and isinstance(answer[0], dict):
                return answer[0]
            return answer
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
            f'{{"summary": "最多{NOTE_SUMMARY_CHARS}字的客觀摘要", '
            f'"tags": ["最多{NOTE_TAGS}個繁體中文搜尋標籤，不要重複"], '
            '"searchable_text": "整理人名、地點、日期、物件、顏色、品牌、'
            f'金額等可搜尋資訊，最多{IMAGE_SEARCH_CHARS}字，不得捏造"}}\n'
            f"{note_limits(IMAGE_SEARCH_CHARS)}"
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
            "max_tokens": VISION_TOKENS,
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

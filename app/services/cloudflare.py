from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import re
from pathlib import Path
from typing import Any, TypeVar

import httpx
from PIL import Image, ImageOps
from pydantic import BaseModel

from app import call_timing
from app.models import (
    AssistantCommand,
    ConfirmationUnderstanding,
    ConversationAnswer,
    NoteAnalysis,
    QueryRewrite,
    RerankItem,
    RetrievalAssessment,
    SearchAnswer,
    TextUnderstanding,
    UnavailableAnswer,
)
from app.prompts import (
    TEXT_SEARCH_CHARS,
    conversation_answer_prompt,
    dialogue_prompt,
    grounded_answer_prompt,
    note_limits,
    retrieval_assessment_prompt,
    rewrite_search_prompt,
    unavailable_prompt,
)

# r168: the room for a note's analysis (app/prompts.note_limits says how long
# it may be) and for reading a command -- 800 was once too little (11/27).
NOTE_TOKENS = 1_400
COMMAND_TOKENS = 1_400
# r168: Cloudflare's model sometimes repeats one word until its room is gone
# (11/29, an image: 「…」 to the 1,400th token), and the answer
# is cut off unfinished. A word said four or more times in a row is said once.
_REPEATS_RE = re.compile(r"(\S{1,12})(?:\s+\1){3,}")

LOGGER = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class CloudflareAIError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class CloudflareService:
    def __init__(
        self,
        account_id: str,
        api_token: str,
        model: str,
        embedding_model: str,
        client: httpx.AsyncClient | None = None,
        vision_model: str = "@cf/moondream/moondream3.1-9B-A2B",
    ):
        self.account_id = account_id
        self.api_token = api_token
        self.model = model
        self.embedding_model = embedding_model
        self.embedding_dimensions = 1024
        self.vision_model = vision_model
        self.reranker_model = "@cf/baai/bge-reranker-base"
        self.base_url = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run"
        )
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(90.0, connect=15.0),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )
        self._owns_client = client is None

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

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
            "圖片、檔案、連結且未詢問內容時 wants_delivery=true；"
            "只詢問內容而沒有要原檔時為 false。\n\n"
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

    async def analyze_text(self, content: str, title: str = "") -> NoteAnalysis:
        prompt = (
            "請整理這份私人記事。只根據內容，不得捏造。摘要使用繁體中文，"
            "搜尋文字要包含人名、地點、日期、物件、顏色、品牌、金額、行動、"
            "同義詞與常見口語說法，讓使用者日後只記得模糊描述也能找到。\n"
            f"{note_limits(TEXT_SEARCH_CHARS)}\n"
            f"標題：{title or '無'}\n\n內容：\n{content[:80_000]}"
        )
        return await self._structured(prompt, NoteAnalysis, max_tokens=NOTE_TOKENS)

    async def analyze_media(
        self,
        path: Path,
        mime_type: str,
        extracted_text: str = "",
    ) -> NoteAnalysis:
        if not mime_type.startswith("image/"):
            if extracted_text.strip():
                return await self.analyze_text(extracted_text, path.name)
            raise CloudflareAIError(f"Cloudflare 不支援此媒體格式：{mime_type}")

        vision_question = (
            "Analyze this image for a private searchable notebook. Carefully describe "
            "every visually meaningful element. If it is a chat or UI screenshot, "
            "inspect photos embedded inside it instead of focusing only on interface "
            "text. Include animals, people, objects, colors, poses, quantities, scenes, "
            "brands, UI elements, and readable text or OCR. Be factual and concise."
        )
        image_data = await asyncio.to_thread(self._image_data_uri, path, mime_type)
        vision_result = await self._run(
            self.vision_model,
            {
                "task": "query",
                "image": image_data,
                "question": vision_question,
                "reasoning": False,
                "stream": False,
                "temperature": 0,
                "max_tokens": 800,
            },
        )
        nested_result = vision_result.get("result")
        if isinstance(nested_result, dict):
            vision_result = nested_result
        vision_text = vision_result.get("answer") or vision_result.get("caption")
        if not isinstance(vision_text, str) or not vision_text.strip():
            raise CloudflareAIError("Cloudflare 視覺模型沒有回傳圖片描述")

        summary_prompt = (
            "將以下視覺描述整理成可供私人記事搜尋的結構化資料。summary 使用"
            "繁體中文；tags 加入物件、場景、活動與常見口語同義詞；"
            # r168: no 「…」 here -- the words are added
            # below, and asking for them set the model repeating 「…」.
            "searchable_text 保留視覺細節、OCR 與同義詞。"
            f"{note_limits(TEXT_SEARCH_CHARS)}"
            "只根據原始描述，不得捏造。\n\n"
            f"圖片描述：\n{vision_text[:20_000]}"
        )
        if extracted_text.strip():
            summary_prompt += f"\n\n已擷取文字：\n{extracted_text[:20_000]}"
        analysis = await self._structured(
            summary_prompt,
            NoteAnalysis,
            max_tokens=NOTE_TOKENS,
        )
        analysis.searchable_text = "\n".join(
            part
            for part in (
                "類型：圖片 照片 相片 影像",
                analysis.searchable_text,
                vision_text.strip(),
                extracted_text.strip(),
            )
            if part
        )[:60_000]
        return analysis

    async def embed_document(self, content: str, title: str = "") -> list[float]:
        prepared = (
            f"為私人記事建立搜尋索引。標題：{title or '無'}。內容："
            f"{content[:60_000]}"
        )
        return await self._embed(prepared)

    async def embed_query(self, query: str) -> list[float]:
        return await self._embed(f"搜尋私人記事：{query[:20_000]}")

    async def embed_media(
        self,
        path: Path,
        mime_type: str,
        searchable_text: str,
    ) -> list[float]:
        del path, mime_type
        return await self._embed(
            "搜尋圖片或檔案。以下是其完整視覺與文字描述："
            f"{searchable_text[:60_000]}"
        )

    async def rerank(self, query: str, passages: list[str]) -> list[RerankItem]:
        if not passages:
            return []
        result = await self._run(
            self.reranker_model,
            {
                "query": query[:8_000],
                "contexts": [{"text": passage[:8_000]} for passage in passages[:30]],
            },
        )
        raw_items = result.get("response") or result.get("data") or result.get("results")
        if not isinstance(raw_items, list):
            raise CloudflareAIError("Cloudflare reranker 沒有回傳排名")
        ranked: list[RerankItem] = []
        for position, item in enumerate(raw_items):
            if not isinstance(item, dict):
                continue
            index = item.get("id", item.get("index", position))
            score = item.get("score")
            try:
                ranked.append(RerankItem(index=int(index), score=float(score)))
            except (TypeError, ValueError):
                continue
        if not ranked:
            raise CloudflareAIError("Cloudflare reranker 回傳空排名")
        return ranked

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

    async def rewrite_search_query(
        self,
        request: str,
        context: str,
    ) -> QueryRewrite:
        prompt = rewrite_search_prompt(request, context)
        return await self._structured(prompt, QueryRewrite, max_tokens=240)

    async def _structured(
        self,
        prompt: str,
        result_type: type[ModelT],
        *,
        image: str | None = None,
        max_tokens: int,
    ) -> ModelT:
        schema = result_type.model_json_schema()
        payload: dict[str, Any] = {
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
                "json_schema": schema,
            },
            "max_tokens": max_tokens,
            "temperature": 0.1,
        }
        if image:
            payload["image"] = image
        result = await self._run(self.model, payload)
        response = result.get("response")
        if isinstance(response, dict):
            return result_type.model_validate(response)
        if not isinstance(response, str) or not response.strip():
            raise CloudflareAIError("Cloudflare AI 沒有回傳可解析的內容")
        cleaned = _JSON_FENCE_RE.sub("", response.strip()).strip()
        try:
            return result_type.model_validate_json(cleaned)
        except Exception as error:
            repaired = self._repair_missing_json_brace(cleaned)
            if repaired != cleaned:
                try:
                    return result_type.model_validate_json(repaired)
                except Exception:
                    pass
            # r168: a note's analysis cut off keeps what was written. Only a
            # note's: a command cut off may have lost what it was about.
            closed = self._close_cut_answer(cleaned) if result_type is NoteAnalysis else None
            if closed is not None:
                try:
                    return result_type.model_validate_json(closed)
                except Exception:
                    pass
            if image:
                repair_prompt = (
                    f"{prompt}\n\n圖片模型已產生以下原始描述：\n"
                    f"{cleaned[:30_000]}\n\n"
                    "請把原始描述忠實整理成指定 JSON schema，不得新增原始描述"
                    "沒有的事物。"
                )
                return await self._structured(
                    repair_prompt,
                    result_type,
                    max_tokens=max_tokens,
                )
            raise CloudflareAIError("Cloudflare AI 回傳格式不正確") from error

    @staticmethod
    def _close_cut_answer(content: str) -> str | None:
        """An answer cut off by its room (r168): its repeats said once, the
        open text, list and object closed. None when no ending makes it whole
        JSON (cut inside an escape, or before its first field)."""

        content = _REPEATS_RE.sub(r"\1", content).rstrip().rstrip(",")
        for ending in ('"}', '"]}', "]}", "}"):
            candidate = content + ending
            try:
                if isinstance(json.loads(candidate), dict):
                    return candidate
            except ValueError:
                continue
        return None

    @staticmethod
    def _repair_missing_json_brace(content: str) -> str:
        stripped = content.rstrip()
        if (
            stripped.endswith("]")
            and stripped.count("{") == stripped.count("}") + 1
        ):
            return stripped + "}"
        return content

    async def _embed(self, text: str) -> list[float]:
        result = await self._run(self.embedding_model, {"text": [text]})
        data = result.get("data")
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            raise CloudflareAIError("Cloudflare BGE-M3 沒有回傳向量")
        embedding = [float(value) for value in data[0]]
        if len(embedding) != 1024:
            raise CloudflareAIError(
                f"Cloudflare BGE-M3 向量維度異常：{len(embedding)}"
            )
        return embedding

    async def _run(self, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/{model}"
        headers = {"Authorization": f"Bearer {self.api_token}"}
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                response = await self.client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as error:
                last_error = error
                if attempt == 0:
                    await asyncio.sleep(0.4)
                    continue
                raise CloudflareAIError("Cloudflare AI 連線失敗") from error
            if response.status_code == 429 or response.status_code >= 500:
                last_error = CloudflareAIError(
                    self._error_message(response),
                    response.status_code,
                )
                if attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
                raise last_error
            if response.is_error:
                raise CloudflareAIError(
                    self._error_message(response),
                    response.status_code,
                )
            try:
                body = response.json()
            except json.JSONDecodeError as error:
                raise CloudflareAIError("Cloudflare AI 回傳無效 JSON") from error
            if not body.get("success"):
                raise CloudflareAIError(self._body_error_message(body))
            result = body.get("result")
            if not isinstance(result, dict):
                raise CloudflareAIError("Cloudflare AI 回傳缺少 result")
            usage = result.get("usage")
            if isinstance(usage, dict):
                call_timing.note_output_tokens(usage.get("completion_tokens"))
            return result
        raise CloudflareAIError("Cloudflare AI 呼叫失敗") from last_error

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        try:
            return CloudflareService._body_error_message(response.json())
        except Exception:
            return f"Cloudflare AI HTTP {response.status_code}"

    @staticmethod
    def _body_error_message(body: dict[str, Any]) -> str:
        errors = body.get("errors") or []
        messages: list[str] = []
        for item in errors:
            if isinstance(item, dict):
                messages.append(str(item.get("message") or item))
            elif item:
                messages.append(str(item))
        return "; ".join(messages) or "Cloudflare AI 呼叫失敗"

    @staticmethod
    def _image_data_uri(path: Path, mime_type: str) -> str:
        data = path.read_bytes()
        if mime_type in {"image/jpeg", "image/png"} and len(data) <= 4 * 1024 * 1024:
            encoded = base64.b64encode(data).decode("ascii")
            return f"data:{mime_type};base64,{encoded}"

        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        image.thumbnail((2048, 2048))
        if image.mode != "RGB":
            background = Image.new("RGB", image.size, "white")
            if "A" in image.getbands():
                background.paste(image, mask=image.getchannel("A"))
            else:
                background.paste(image)
            image = background
        output = io.BytesIO()
        quality = 88
        while True:
            output.seek(0)
            output.truncate(0)
            image.save(output, format="JPEG", quality=quality, optimize=True)
            if output.tell() <= 4 * 1024 * 1024 or quality <= 45:
                break
            quality -= 10
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

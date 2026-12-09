from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import re
import tempfile
from collections.abc import Awaitable, Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Literal, TypeVar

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
from app.services.cloudflare import CloudflareService
from app.services.extractors import pdf_page_count, render_pdf_pages
from app.services.gemini import GeminiService
from app.services.groq import GroqService
from app.services.local_embedding import LocalEmbeddingService
from app.understanding import Reading, understanding_prompt

LOGGER = logging.getLogger(__name__)
ResultT = TypeVar("ResultT")


# r103: live 2026-09-29 the same Cloudflare intent request took 1.0-1.3s
# most of the time and 5-11s now and then, regardless of prompt length --
# queueing, not work. A second identical request after this long usually
# answers in about a second; the first answer wins, the other is cancelled.
HEDGE_AFTER_SECONDS = 2.5
# r154: how many pages of a scanned PDF are looked at, one vision call each
# (r155: 10, from 3; a save reads what Groq allows at once, the rest later).
SCANNED_PDF_PAGES = 10
# r155: whether this task may wait out a busy Groq (AIService.patient()).
_PATIENT: contextvars.ContextVar[bool] = contextvars.ContextVar("patient", default=False)
# r155: a PDF with less text than this a page is read from its pages: on 11/27
# a 5.3 MB PDF had 778 characters (a header), and the summary of that missed
# everything else.
SPARSE_PDF_CHARS_PER_PAGE = 300
_TRY_AGAIN_RE = re.compile(r"try again in (\d+(?:\.\d+)?)(ms|s)\b")
BUSY_WAIT_LIMIT = 60.0


def busy_for(error: Exception) -> float | None:
    """r154: seconds to wait when Groq refused a request for its minute's
    tokens (429), from its 「…」 plus a second, or the
    whole minute when it gives no time; None for any other error."""

    message = str(error)
    if "429" not in message:
        return None
    found = _TRY_AGAIN_RE.search(message)
    if found is None:
        return BUSY_WAIT_LIMIT
    seconds = float(found.group(1)) / (1000 if found.group(2) == "ms" else 1)
    return min(seconds + 1.0, BUSY_WAIT_LIMIT)


class PartialAnalysis(Exception):
    """r155: a scanned PDF read only in part while saving (Groq refused a
    page for its minute). The analysis of the pages read goes with it; the
    note is marked to be read again, patiently, in the background."""

    def __init__(self, analysis: NoteAnalysis, read: int, pages: int) -> None:
        super().__init__(f"r155: 已讀 {read}/{pages} 頁，其餘稍後再讀")
        self.analysis = analysis


class AIProviderFallbackError(RuntimeError):
    """Both configured providers failed for the same operation."""

    def __init__(
        self,
        operation: str,
        primary: Exception,
        fallback: Exception,
        *,
        primary_name: str = "cloudflare",
        fallback_name: str = "gemini",
    ):
        def describe(error: Exception) -> str:
            value = " ".join(str(error).split())[:500]
            return f"{type(error).__name__}: {value}"

        self.operation = operation
        self.primary_error = describe(primary)
        self.fallback_error = describe(fallback)
        super().__init__(
            f"{operation} failed; {primary_name}={self.primary_error}; "
            f"{fallback_name}={self.fallback_error}"
        )


class AIService:
    def __init__(
        self,
        cloudflare: CloudflareService,
        gemini: GeminiService,
        groq: GroqService | None = None,
        embedding_provider: Literal["cloudflare", "local"] = "cloudflare",
        local_embedding: LocalEmbeddingService | None = None,
        understanding_provider: Literal["groq", "gemini"] = "gemini",
        lookups: bool = False,
    ):
        if embedding_provider not in {"cloudflare", "local"}:
            raise ValueError(f"Unsupported embedding provider: {embedding_provider}")
        self.cloudflare = cloudflare
        self.gemini = gemini
        self.groq = groq
        self.embedding_provider = embedding_provider
        self.local_embedding = local_embedding
        self.understanding_provider = understanding_provider
        self.lookups = lookups  # r173: whether the reader is offered look_up
        self._active_embedding_requests = 0

    async def close(self) -> None:
        await self.cloudflare.close()
        if self.local_embedding is not None:
            await self.local_embedding.close()
        if self.groq is not None:
            await self.groq.close()

    async def understand_text(
        self,
        content: str,
        context: str = "",
    ) -> TextUnderstanding:
        # Groq (2026-08-19) as FALLBACK when Cloudflare fails/is exhausted --
        # see the Groq-as-primary rollback note on GroqService for why this
        # is fallback, not primary, and why the failure mode that caused it
        # is now guarded against separately. Cloudflare stays primary, so
        # normal-path behavior is unchanged; without GROQ_API_KEY this falls
        # back to the original Cloudflare->Gemini chain.
        if self.groq is not None:
            return await self._fallback(
                "understand_text",
                lambda: self.cloudflare.understand_text(content, context),
                lambda: self.groq.understand_text(content, context),
                fallback_name="groq",
            )
        return await self._fallback(
            "understand_text",
            lambda: self.cloudflare.understand_text(content, context),
            lambda: self.gemini.understand_text(content, context),
        )

    async def understand_message(
        self,
        content: str,
        context: str,
        now: datetime,
        found: str = "",
    ) -> Reading:
        """r138: one provider, no fallback chain -- the fallback is the
        existing routing. Groq's 120b until the user tops up Gemini. r173:
        with ``found``, the reading after a look_up."""

        prompt = understanding_prompt(content, context, now, found, lookups=self.lookups)
        if self.understanding_provider_name == "groq":
            return await self.groq.understand_message(prompt)
        return await self.gemini.understand_message(prompt)

    @property
    def understanding_provider_name(self) -> str:
        """Which provider reads messages: Groq only when it is configured."""

        if self.understanding_provider == "groq" and self.groq is not None:
            return "groq"
        return "gemini"

    async def interpret_command(
        self,
        content: str,
        context: str = "",
    ) -> AssistantCommand:
        def cloudflare() -> Awaitable[AssistantCommand]:
            return self._hedged(
                "interpret_command",
                lambda: self.cloudflare.interpret_command(content, context),
            )

        if self.groq is not None:
            return await self._fallback(
                "interpret_command",
                cloudflare,
                lambda: self.groq.interpret_command(content, context),
                fallback_name="groq",
            )
        return await self._fallback(
            "interpret_command",
            cloudflare,
            lambda: self.gemini.interpret_command(content, context),
        )

    async def analyze_text(self, content: str, title: str = "") -> NoteAnalysis:
        # Groq (2026-08-18, experiment) is the primary text summarizer when
        # configured, with Cloudflare as its fallback -- mirrors the
        # analyze_media pattern. Live-measured on the Pi: Cloudflare's
        # analyze_text took ~38s for a short note (matching the ~35-45s
        # observed for real link/text saves), Groq's openai/gpt-oss-20b took
        # ~0.6-0.8s for comparable content. Falls back to the original
        # Cloudflare->Gemini chain when Groq isn't configured, so this is
        # additive, not a behavior change for anyone without GROQ_API_KEY.
        if self.groq is not None:
            return await self._fallback(
                "analyze_text",
                lambda: self.groq.analyze_text(content, title),
                lambda: self.cloudflare.analyze_text(content, title),
                primary_name="groq",
                fallback_name="cloudflare",
            )
        return await self._fallback(
            "analyze_text",
            lambda: self.cloudflare.analyze_text(content, title),
            lambda: self.gemini.analyze_text(content, title),
        )

    async def understand_confirmation(
        self,
        content: str,
    ) -> ConfirmationUnderstanding:
        if self.groq is not None:
            return await self._fallback(
                "understand_confirmation",
                lambda: self.cloudflare.understand_confirmation(content),
                lambda: self.groq.understand_confirmation(content),
                fallback_name="groq",
            )
        return await self._fallback(
            "understand_confirmation",
            lambda: self.cloudflare.understand_confirmation(content),
            lambda: self.gemini.understand_confirmation(content),
        )

    async def analyze_media(
        self,
        path: Path,
        mime_type: str,
        extracted_text: str = "",
    ) -> NoteAnalysis:
        # Groq (2026-08-18) is the primary image analyzer when configured,
        # with Cloudflare as its only fallback — Gemini is deliberately
        # left out of this specific chain (user's explicit choice) since it
        # was the slow/exhausted leg of the old Cloudflare->Gemini chain
        # that made image saves take 16-95s. Falls back to the original
        # Cloudflare->Gemini chain when Groq isn't configured (e.g. in
        # tests/dev environments without a Groq key), so this is additive,
        # not a behavior change for anyone who hasn't set GROQ_API_KEY.
        if self.groq is not None:
            if mime_type.startswith("image/") and _PATIENT.get():
                return await self._read_image(path, mime_type, extracted_text)
            if not mime_type.startswith("image/"):
                # r154: a PDF is no image for either model. Its text goes to
                # the text summarizer (Groq first, about a second, where it
                # used to wait on Cloudflare's); a scanned PDF has none, and
                # its pages are looked at as images instead.
                if mime_type == "application/pdf" and await self._sparse_pdf(
                    path, extracted_text
                ):
                    return await self._analyze_scanned_pdf(path)
                if extracted_text.strip():
                    return await self.analyze_text(extracted_text, path.name)
            return await self._fallback(
                "analyze_media",
                lambda: self.groq.analyze_media(path, mime_type, extracted_text),
                lambda: self.cloudflare.analyze_media(path, mime_type, extracted_text),
                primary_name="groq",
                fallback_name="cloudflare",
            )
        return await self._fallback(
            "analyze_media",
            lambda: self.cloudflare.analyze_media(path, mime_type, extracted_text),
            lambda: self.gemini.analyze_media(path, mime_type, extracted_text),
        )

    @contextlib.contextmanager
    def patient(self) -> Iterator[None]:
        """r155: within this, a busy Groq is waited out (background work: the
        maintenance worker). Elsewhere -- a save the user waits on -- nothing
        waits: a refused page or photo is marked to be read again."""

        token = _PATIENT.set(True)
        try:
            yield
        finally:
            _PATIENT.reset(token)

    @staticmethod
    async def _sparse_pdf(path: Path, extracted_text: str) -> bool:
        """r155: no text, or too little for its pages to be text documents."""

        text = extracted_text.strip()
        if not text:
            return True
        pages = await asyncio.to_thread(pdf_page_count, path)
        return len(text) < SPARSE_PDF_CHARS_PER_PAGE * max(pages, 1)

    async def _analyze_scanned_pdf(self, path: Path) -> NoteAnalysis:
        """r154: the first pages of a PDF with no text layer, each read as an
        image, as one analysis: the first page's summary, every page's tags
        and searchable text. A page that fails is left out; when none can
        be read the last error is raised, as for any analysis. r155: while
        saving, reading stops at the first page that fails and what was read
        comes back as PartialAnalysis, so the reply does not wait on Groq."""

        readings: list[tuple[int, NoteAnalysis]] = []
        last_error: Exception | None = None
        patient = _PATIENT.get()
        with tempfile.TemporaryDirectory() as folder:
            pages = await asyncio.to_thread(
                render_pdf_pages, path, Path(folder), SCANNED_PDF_PAGES
            )
            for number, page in enumerate(pages, start=1):
                try:
                    if patient:
                        reading = await self._read_image(page, "image/png")
                    else:  # Groq only: Cloudflare took 25-30 s to misread a page
                        async with call_timing.timed("analyze_media", "groq"):
                            reading = await self.groq.analyze_media(page, "image/png")
                    readings.append((number, reading))
                except Exception as error:
                    LOGGER.warning("Page %s of %s could not be read: %s", number, path.name, error)
                    last_error = error
                    if not patient:
                        break
        if not readings:
            raise last_error or ValueError(f"{path.name} has no pages")
        tags: list[str] = []
        for _, reading in readings:
            tags.extend(tag for tag in reading.tags if tag not in tags)
        text = "\n\n".join(
            f"第 {number} 頁：{reading.summary}\n{reading.searchable_text}".strip()
            for number, reading in readings
        )
        analysis = NoteAnalysis(
            summary=readings[0][1].summary,
            tags=tags[:8],
            searchable_text=text[:60_000],
        )
        if len(readings) < len(pages):
            # r156: in the background too -- the loop tries it again later
            # (11/28: page 3 of note 166 was refused even after waiting).
            raise PartialAnalysis(analysis, len(readings), len(pages))
        return analysis

    async def _read_image(
        self, image: Path, mime_type: str, extracted_text: str = ""
    ) -> NoteAnalysis:
        """r154: one image, Groq first, waiting out a busy Groq. Its free
        minute holds 7,000 input tokens and 1,000 output tokens, and a page
        takes about 2,500: on the first restart the third page in a row was
        refused (429), and Cloudflare then misread it. A refusal for the
        minute waits as long as Groq says (at most a minute) and the image
        is read again; the usual Groq -> Cloudflare chain follows. Only in
        patient() work (r155)."""

        try:
            async with call_timing.timed("analyze_media", "groq"):
                return await self.groq.analyze_media(image, mime_type, extracted_text)
        except Exception as error:
            wait = busy_for(error)
            if wait is not None:
                LOGGER.info("Groq is busy for %.0f s; %s waits", wait, image.name)
                await asyncio.sleep(wait)
        return await self._fallback(
            "analyze_media",
            lambda: self.groq.analyze_media(image, mime_type, extracted_text),
            lambda: self.cloudflare.analyze_media(image, mime_type, extracted_text),
            primary_name="groq",
            fallback_name="cloudflare",
        )

    async def embed_document(self, content: str, title: str = "") -> list[float]:
        # Embeddings from different providers are different vector spaces even when
        # dimensions match. Falling back per request silently corrupts retrieval.
        embedder = self._embedding_backend()
        return await self._run_embedding(
            "embed_document", lambda: embedder.embed_document(content, title)
        )

    async def embed_query(self, query: str) -> list[float]:
        embedder = self._embedding_backend()
        return await self._run_embedding("embed_query", lambda: embedder.embed_query(query))

    async def embed_media(
        self,
        path: Path,
        mime_type: str,
        searchable_text: str,
    ) -> list[float]:
        embedder = self._embedding_backend()
        return await self._run_embedding(
            "embed_media", lambda: embedder.embed_media(path, mime_type, searchable_text)
        )

    @property
    def embedding_request_in_flight(self) -> bool:
        return self._active_embedding_requests > 0

    async def _run_embedding(
        self,
        name: str,
        operation: Callable[[], Awaitable[list[float]]],
    ) -> list[float]:
        self._active_embedding_requests += 1
        try:
            async with call_timing.timed(name, self.embedding_provider):
                return await operation()
        finally:
            self._active_embedding_requests -= 1

    @property
    def embedding_identity(self) -> tuple[str, str, int]:
        embedder = self._embedding_backend()
        if self.embedding_provider == "local":
            return (
                "local",
                embedder.embedding_model,
                int(embedder.embedding_dimensions),
            )
        return (
            "cloudflare",
            embedder.embedding_model,
            int(getattr(embedder, "embedding_dimensions", 1024)),
        )

    def _embedding_backend(self):
        if self.embedding_provider == "local":
            if self.local_embedding is None:
                raise RuntimeError("Local embedding provider is not configured")
            return self.local_embedding
        return self.cloudflare

    async def answer_search(self, question: str, context: str) -> SearchAnswer:
        if self.groq is not None:
            return await self._fallback(
                "answer_search",
                lambda: self.cloudflare.answer_search(question, context),
                lambda: self.groq.answer_search(question, context),
                fallback_name="groq",
            )
        return await self._fallback(
            "answer_search",
            lambda: self.cloudflare.answer_search(question, context),
            lambda: self.gemini.answer_search(question, context),
        )

    async def assess_retrieval(
        self,
        question: str,
        context: str,
        *,
        wants_delivery: bool = False,
    ) -> RetrievalAssessment:
        if self.groq is not None:
            return await self._fallback(
                "assess_retrieval",
                lambda: self.cloudflare.assess_retrieval(
                    question, context, wants_delivery=wants_delivery
                ),
                lambda: self.groq.assess_retrieval(
                    question, context, wants_delivery=wants_delivery
                ),
                fallback_name="groq",
            )
        return await self._fallback(
            "assess_retrieval",
            lambda: self.cloudflare.assess_retrieval(
                question, context, wants_delivery=wants_delivery
            ),
            lambda: self.gemini.assess_retrieval(
                question, context, wants_delivery=wants_delivery
            ),
        )

    async def answer_conversation(
        self,
        message: str,
        context: str = "",
    ) -> ConversationAnswer:
        if self.groq is not None:
            return await self._fallback(
                "answer_conversation",
                lambda: self.cloudflare.answer_conversation(message, context),
                lambda: self.groq.answer_conversation(message, context),
                fallback_name="groq",
            )
        return await self._fallback(
            "answer_conversation",
            lambda: self.cloudflare.answer_conversation(message, context),
            lambda: self.gemini.answer_conversation(message, context),
        )

    async def summarize_conversation(self, previous: str, turns: str) -> object:
        """r158: Groq's text model only (free tier); without it there is no
        summary, and the reader sees the recent turns as before."""

        if self.groq is None:
            raise RuntimeError("No model for the conversation summary")
        async with call_timing.timed("summary", "groq"):
            return await self.groq.summarize_conversation(previous, turns)

    async def explain_unavailable(
        self,
        request: str,
        context: str = "",
        reason: str = "",
    ) -> UnavailableAnswer:
        if self.groq is not None:
            return await self._fallback(
                "explain_unavailable",
                lambda: self.cloudflare.explain_unavailable(request, context, reason),
                lambda: self.groq.explain_unavailable(request, context, reason),
                fallback_name="groq",
            )
        return await self._fallback(
            "explain_unavailable",
            lambda: self.cloudflare.explain_unavailable(request, context, reason),
            lambda: self.gemini.explain_unavailable(request, context, reason),
        )

    async def rewrite_search_query(
        self,
        request: str,
        context: str,
    ) -> QueryRewrite:
        return await self._fallback(
            "rewrite_search_query",
            lambda: self.cloudflare.rewrite_search_query(request, context),
            lambda: self.gemini.rewrite_search_query(request, context),
        )

    async def rerank(self, query: str, passages: list[str]) -> list[RerankItem]:
        try:
            async with call_timing.timed("rerank", "cloudflare"):
                return await self.cloudflare.rerank(query, passages)
        except Exception as error:
            # Returning an explicit score=0.0 for every passage used to look
            # identical to a reranker verdict of "nothing is relevant": search.py
            # leaves `SearchHit.rerank_score` at its `None` default only when no
            # item is returned at all, and only that `None` makes the later
            # ranking step fall back to each candidate's own hybrid score. A
            # fabricated 0.0 skipped that fallback and zeroed out the biggest
            # component of every candidate's final_score, silently punishing
            # every query whenever the reranker call failed. Returning nothing
            # both keeps the pre-rerank hybrid order (as intended) and lets the
            # existing None-aware fallback do its job.
            LOGGER.warning(
                "Cloudflare reranker failed for %s passages; keeping hybrid order: %s",
                len(passages),
                error,
            )
            return []

    async def _hedged(
        self,
        operation: str,
        call: Callable[[], Awaitable[ResultT]],
    ) -> ResultT:
        """Send the same request again if the first has not answered after
        HEDGE_AFTER_SECONDS; the first success wins and the other request is
        cancelled. A first request that fails quickly fails as before (the
        caller's fallback takes over); only when both fail does the last
        failure propagate. Same model, same prompt -- only the waiting changes."""

        async def attempt() -> tuple[ResultT, int | None]:
            result = await call()
            return result, call_timing.peek_output_tokens()

        first = asyncio.create_task(attempt())
        try:
            done, _ = await asyncio.wait({first}, timeout=HEDGE_AFTER_SECONDS)
        except BaseException:
            first.cancel()
            raise
        if done:
            result, tokens = first.result()
            call_timing.note_output_tokens(tokens)
            return result
        second = asyncio.create_task(attempt())
        LOGGER.info(
            "%s slower than %.1fs; sent the same request again",
            operation,
            HEDGE_AFTER_SECONDS,
        )
        pending = {first, second}
        failure: BaseException | None = None
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    error = task.exception()
                    if error is None:
                        result, tokens = task.result()
                        call_timing.note_output_tokens(tokens)
                        call_timing.record(
                            f"{operation}_hedge",
                            "second" if task is second else "first",
                            0.0,
                            True,
                        )
                        return result
                    failure = error
        finally:
            for task in pending:
                task.cancel()
        assert failure is not None
        raise failure

    async def _fallback(
        self,
        operation: str,
        primary: Callable[[], Awaitable[ResultT]],
        fallback: Callable[[], Awaitable[ResultT]],
        *,
        primary_name: str = "cloudflare",
        fallback_name: str = "gemini",
    ) -> ResultT:
        try:
            async with call_timing.timed(operation, primary_name):
                return await primary()
        except Exception as primary_error:
            LOGGER.warning(
                "%s AI %s failed; using %s fallback: %s",
                primary_name.capitalize(),
                operation,
                fallback_name.capitalize(),
                primary_error,
            )
            try:
                async with call_timing.timed(operation, fallback_name):
                    return await fallback()
            except Exception as fallback_error:
                raise AIProviderFallbackError(
                    operation,
                    primary_error,
                    fallback_error,
                    primary_name=primary_name,
                    fallback_name=fallback_name,
                ) from fallback_error

    @staticmethod
    def is_quota_error(error: Exception) -> bool:
        message = str(error).lower()
        return (
            GeminiService.is_quota_error(error)
            or "daily free allocation" in message
            or "exceeded" in message
            or ("429" in message and "cloudflare" in message)
        )

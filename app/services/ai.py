from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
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
    ):
        if embedding_provider not in {"cloudflare", "local"}:
            raise ValueError(f"Unsupported embedding provider: {embedding_provider}")
        self.cloudflare = cloudflare
        self.gemini = gemini
        self.groq = groq
        self.embedding_provider = embedding_provider
        self.local_embedding = local_embedding
        self.understanding_provider = understanding_provider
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
    ) -> Reading:
        """r138: one provider, no fallback chain -- the fallback is the
        existing routing. Groq's 120b until the user tops up Gemini."""

        prompt = understanding_prompt(content, context, now)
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

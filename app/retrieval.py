"""Intent-first retrieval routing and post-rerank evidence ranking.

These functions are deliberately independent from an LLM provider and a
database driver. They make the retrieval policy testable while repositories
remain responsible for enforcing the tenant scope through PostgreSQL RLS.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class RetrievalIntent(StrEnum):
    CREATE_REMINDER = "create_reminder"
    SEARCH_REMINDER = "search_reminder"
    SEARCH_NOTE = "search_note"
    DOCUMENT_QUERY = "document_query"
    CROSS_SOURCE_QUERY = "cross_source_query"
    NO_RETRIEVAL = "no_retrieval"


class RetrievalSource(StrEnum):
    NOTES = "notes"
    REMINDERS = "reminders"
    DOCUMENTS = "documents"
    CONVERSATIONS = "conversations"
    LONG_TERM_MEMORY = "long_term_memory"


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    intent: RetrievalIntent
    sources: tuple[RetrievalSource, ...]


class RetrievalSourceSelector:
    """Choose sources before retrieval; do not search every table by default."""

    _PLANS = {
        RetrievalIntent.CREATE_REMINDER: (),
        RetrievalIntent.SEARCH_REMINDER: (RetrievalSource.REMINDERS,),
        RetrievalIntent.SEARCH_NOTE: (RetrievalSource.NOTES, RetrievalSource.LONG_TERM_MEMORY),
        RetrievalIntent.DOCUMENT_QUERY: (
            # File/image/link artifacts are themselves stored as notes
            # (`notes.kind`), so excluding NOTES here would let a genuinely
            # relevant text note get retrieved and then silently discarded
            # by ContextAssembler purely because of the source label.
            RetrievalSource.NOTES,
            RetrievalSource.DOCUMENTS,
            RetrievalSource.LONG_TERM_MEMORY,
        ),
        RetrievalIntent.CROSS_SOURCE_QUERY: (
            RetrievalSource.NOTES,
            RetrievalSource.DOCUMENTS,
            RetrievalSource.REMINDERS,
            RetrievalSource.CONVERSATIONS,
            RetrievalSource.LONG_TERM_MEMORY,
        ),
        RetrievalIntent.NO_RETRIEVAL: (),
    }

    def select(self, intent: RetrievalIntent) -> RetrievalPlan:
        return RetrievalPlan(intent=intent, sources=self._PLANS[intent])


def classify_retrieval_intent(
    *,
    command_intent: str,
    target_kind: str,
    query: str,
    relation: str = "",
) -> RetrievalIntent:
    """Map the already-validated dialogue command to retrieval sources.

    This is intentionally deterministic.  The command interpreter remains the
    intent classifier; this helper only prevents a later retrieval step from
    treating every query as a notes/vector query.
    """

    if command_intent == "create_reminder":
        return RetrievalIntent.CREATE_REMINDER
    if command_intent in {"list_reminders", "cancel_reminder", "update_reminder"}:
        return RetrievalIntent.SEARCH_REMINDER
    if target_kind == "reminder":
        return RetrievalIntent.SEARCH_REMINDER
    if target_kind in {"file", "image", "link"}:
        return RetrievalIntent.DOCUMENT_QUERY
    normalized = query.casefold()
    cross_source_markers = (
        "\u4e4b\u524d",
        "\u4e0a\u6b21",
        "\u6b77\u53f2",
        "\u7d00\u9304",
        "\u90a3\u500b",
        "\u9019\u500b",
        "previously",
        "last time",
        "history",
    )
    if relation in {"refer_back", "continuation"} or any(
        marker in normalized for marker in cross_source_markers
    ):
        return RetrievalIntent.CROSS_SOURCE_QUERY
    return RetrievalIntent.SEARCH_NOTE


class ContextAssembler:
    """Apply the final small context budget after retrieval and reranking."""

    MAX_CONVERSATION_CHARS = 6_000
    MAX_MEMORY_ITEMS = 5
    MAX_REMINDER_ITEMS = 5

    def assemble(
        self,
        *,
        sources: Iterable[RetrievalSource],
        conversation: str,
        notes_context: str,
        documents_context: str,
        memories: Iterable[str] = (),
        reminders: Iterable[str] = (),
    ) -> str:
        """Return only source-approved evidence for the answer model."""

        selected = set(sources)
        sections: list[str] = []
        if conversation.strip():
            sections.append(
                "[Current conversation]\n"
                + conversation.strip()[-self.MAX_CONVERSATION_CHARS :]
            )
        if RetrievalSource.NOTES in selected and notes_context.strip():
            sections.append("[Relevant notes]\n" + notes_context.strip())
        if RetrievalSource.DOCUMENTS in selected and documents_context.strip():
            sections.append("[Relevant documents]\n" + documents_context.strip())
        if RetrievalSource.LONG_TERM_MEMORY in selected:
            memory_items = [item.strip() for item in memories if item.strip()]
            if memory_items:
                sections.append(
                    "[Relevant memory]\n"
                    + "\n".join(memory_items[: self.MAX_MEMORY_ITEMS])
                )
        if RetrievalSource.REMINDERS in selected:
            reminder_items = [item.strip() for item in reminders if item.strip()]
            if reminder_items:
                sections.append(
                    "[Relevant reminders]\n"
                    + "\n".join(reminder_items[: self.MAX_REMINDER_ITEMS])
                )
        return "\n\n".join(sections)


@dataclass(frozen=True, slots=True)
class RankingSignals:
    normalized_rerank_score: float
    retrieval_score: float = 0.0
    freshness_bonus: float = 0.0
    importance_bonus: float = 0.0
    temporal_match_bonus: float = 0.0
    stale_penalty: float = 0.0
    conflict_penalty: float = 0.0
    superseded_penalty: float = 0.0


def clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def final_score(signals: RankingSignals) -> float:
    """Use rerank as the main signal and retrieval only as a tiny tie-breaker.

    Freshness, importance, and temporal relevance are bonuses, so they are
    added. Stale, conflicted, and superseded records are penalties. This fixes
    the sign ambiguity in the earlier draft formula.
    """

    return (
        clamp(signals.normalized_rerank_score)
        + clamp(signals.freshness_bonus)
        + clamp(signals.importance_bonus)
        + clamp(signals.temporal_match_bonus)
        - clamp(signals.stale_penalty)
        - clamp(signals.conflict_penalty)
        - clamp(signals.superseded_penalty)
        + clamp(signals.retrieval_score) * 0.001
    )


# r145: a year, also beside Chinese (「…」「…」): \b is no
# boundary between 年 and 5, both being word characters.
_YEAR = r"(?<!\d)(?:19|20)\d{2}(?!\d)"


def is_historical_query(query: str) -> bool:
    normalized = query.casefold()
    return bool(
        re.search(_YEAR, normalized)
        or any(
            marker in normalized
            for marker in ("去年", "之前", "當時", "歷史", "以前", "last year")
        )
    )


def ranking_signals_for_note(
    note: dict[str, Any],
    *,
    normalized_rerank_score: float,
    retrieval_score: float,
    query: str,
    now: datetime | None = None,
) -> RankingSignals:
    """Derive bounded freshness, temporal, conflict, and supersession signals."""

    now = now or datetime.now(UTC)
    historical_query = is_historical_query(query)
    created_at = _parse_timestamp(note.get("created_at"))
    valid_until = _parse_timestamp(note.get("valid_until"))
    valid_from = _parse_timestamp(note.get("valid_from"))

    freshness = 0.0
    if created_at is not None and not historical_query:
        age_days = max(0.0, (now - created_at).total_seconds() / 86_400)
        freshness = 0.12 * math.exp(-age_days / 180)

    importance = 0.10 * clamp(_as_float(note.get("importance_score")))
    temporal = 0.0
    query_years = {int(value) for value in re.findall(_YEAR, query)}
    if query_years and created_at is not None and created_at.year in query_years:
        temporal = 0.15
    elif historical_query and valid_from is not None and valid_from <= now:
        temporal = 0.04

    stale = 0.45 if valid_until is not None and valid_until < now else 0.0
    conflict = 0.35 if bool(note.get("has_conflict") or note.get("conflict_count")) else 0.0
    superseded = 1.0 if note.get("superseded_by") else 0.0
    return RankingSignals(
        normalized_rerank_score=normalized_rerank_score,
        retrieval_score=retrieval_score,
        freshness_bonus=freshness,
        importance_bonus=importance,
        temporal_match_bonus=temporal,
        stale_penalty=stale,
        conflict_penalty=conflict,
        superseded_penalty=superseded,
    )


def _as_float(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _parse_timestamp(value: object) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)

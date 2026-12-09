from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.database import Database
from app.dialogue import split_text_chunks
from app.services.ai import PartialAnalysis
from app.services.extractors import extract_text
from app.text_index import SEARCH_INDEX_VERSION, canonical_file_metadata

LOGGER = logging.getLogger(__name__)

# Duplicated from app.processor's MEDIA_MIME_PREFIXES/SUPPORTED_MEDIA_MIMES
# rather than imported, to keep this module free of a dependency on the
# much larger processor module for two short mime-type sets.
_MEDIA_MIME_PREFIXES = ("image/", "audio/", "video/")
_SUPPORTED_MEDIA_MIMES = {"application/pdf"}


@dataclass(frozen=True)
class ReindexSummary:
    scanned: int
    indexed: int
    failed_note_ids: tuple[int, ...]
    index_healthy: bool = True
    structural_error_note_ids: tuple[int, ...] = ()
    reanalyzed: int = 0


def notes_waiting_for_analysis(database: Database) -> list[dict[str, Any]]:
    """r155: saved photos and files whose content was not (fully) read --
    every model failed, or Groq's minute ran out (error_message set) -- for
    the background re-read."""

    return [
        note
        for user_id in database.list_user_ids()
        for note in database.list_active_notes(user_id)
        if note.get("status") == "ready"
        and note.get("error_message")
        and note.get("kind") in {"image", "file"}
    ]


def searchable_note_content(note: dict[str, Any]) -> str:
    mime_type = str(note.get("mime_type") or "")
    if mime_type.startswith("image/"):
        prefix = "類型：圖片 照片 相片 影像"
    elif note.get("telegram_file_id"):
        prefix = "類型：檔案 文件 原檔 下載"
    elif note.get("kind") == "link":
        prefix = "類型：連結 網址 網頁 網站"
    else:
        prefix = "類型：文字 記事 待辦"
    try:
        tags = " ".join(json.loads(note.get("tags_json") or "[]"))
    except (TypeError, json.JSONDecodeError):
        tags = str(note.get("tags_json") or "")
    return "\n".join(
        part.strip()
        for part in (
            prefix,
            canonical_file_metadata(str(note.get("file_name") or "")),
            str(note.get("original_text") or ""),
            str(note.get("extracted_text") or ""),
            str(note.get("summary") or ""),
            tags,
        )
        if part.strip()
    )


def embedding_identity(embedder: Any) -> tuple[str, str, int]:
    identity = getattr(embedder, "embedding_identity", None)
    if identity is not None:
        provider, model, dimensions = identity
        return str(provider), str(model), int(dimensions)
    return (
        "cloudflare",
        str(embedder.embedding_model),
        int(embedder.embedding_dimensions),
    )


async def reindex_note(
    database: Database,
    embedder: Any,
    note: dict[str, Any],
) -> None:
    provider, model, expected_dimensions = embedding_identity(embedder)
    content = searchable_note_content(note)
    chunks = split_text_chunks(content)
    title = str(note.get("summary") or note.get("file_name") or "記事內容")
    embeddings = [
        await embedder.embed_document(chunk, title)
        for chunk in chunks
    ]
    for embedding in embeddings:
        if len(embedding) != expected_dimensions:
            raise RuntimeError(
                "embedding dimension mismatch: "
                f"expected {expected_dimensions}, got {len(embedding)}"
            )
    database.update_note(
        int(note["id"]),
        str(note["user_id"]),
        embedding_json=json.dumps(embeddings[0]) if embeddings else None,
    )
    database.replace_content_chunks(
        int(note["id"]),
        str(note["user_id"]),
        list(zip(chunks, embeddings, strict=True)),
        embedding_provider=provider,
        embedding_model=model,
        embedding_dimensions=expected_dimensions,
        index_version=SEARCH_INDEX_VERSION,
    )


async def reanalyze_note_content(
    database: Database,
    telegram: Any,
    ai: Any,
    note: dict[str, Any],
) -> bool:
    """Retry a note's content analysis after the original save attempt
    failed on every configured AI provider.

    A real 2026-08-18 case: two booking screenshots saved fine
    (status="ready", original file kept in Telegram) but Cloudflare
    returned a malformed response and Gemini timed out for both, in the
    same minute -- _handle_binary's existing exception handler correctly
    fell back to a generic "…" summary/tags=["…"] so the
    note stayed searchable by filename, but nothing ever retried the
    actual analysis afterward. reindex_stale_notes already retries a
    missing/outdated *embedding*, but re-embedding that generic
    placeholder text provides no improvement -- the underlying content
    was never analyzed at all. Re-downloads the original from Telegram
    and re-runs extraction + analysis; on success, updates the note's
    extracted_text/summary/tags and clears error_message. Returns
    whether analysis succeeded this time (the caller is responsible for
    then re-embedding the refreshed content).
    """
    if note.get("kind") not in {"image", "file"}:
        return False
    file_id = note.get("telegram_file_id")
    if not file_id:
        return False
    mime_type = str(note.get("mime_type") or "")
    if not mime_type:
        return False
    try:
        data, name = await telegram.get_file_bytes(file_id)
    except Exception as error:
        LOGGER.warning("Re-download failed for note %s: %s", note["id"], error)
        return False
    with tempfile.TemporaryDirectory() as tmp_dir:
        target = Path(tmp_dir) / (name or f"note-{note['id']}")
        target.write_bytes(data)
        partial: PartialAnalysis | None = None
        try:
            extracted = await asyncio.to_thread(extract_text, target, mime_type)
            if mime_type.startswith(_MEDIA_MIME_PREFIXES) or mime_type in _SUPPORTED_MEDIA_MIMES:
                try:
                    analysis = await ai.analyze_media(target, mime_type, extracted)
                except PartialAnalysis as error:  # r155: some pages read
                    analysis, partial = error.analysis, error
            else:
                file_name = str(note.get("file_name") or "")
                analysis = await ai.analyze_text(
                    extracted or f"檔名：{file_name}\n檔案類型：{mime_type}",
                    file_name,
                )
        except Exception as error:
            LOGGER.warning("Re-analysis failed for note %s: %s", note["id"], error)
            return False
    database.update_note(
        int(note["id"]),
        str(note["user_id"]),
        extracted_text=(
            extracted + ("\n" if extracted else "") + analysis.searchable_text
        ).strip(),
        summary=analysis.summary,
        tags_json=json.dumps(analysis.tags, ensure_ascii=False),
        error_message=str(partial) if partial is not None else None,
    )
    return True


def reindex_note_lexically(database: Database, note: dict[str, Any]) -> None:
    """Keep a note fully searchable even while an embedding provider is down."""

    content = searchable_note_content(note)
    chunks = split_text_chunks(content)
    database.replace_content_chunks(
        int(note["id"]),
        str(note["user_id"]),
        [(chunk, None) for chunk in chunks],
        index_version=SEARCH_INDEX_VERSION,
    )


async def reindex_stale_notes(
    database: Database,
    embedder: Any,
    *,
    attempts: int = 2,
    telegram: Any = None,
    max_notes: int | None = None,
) -> ReindexSummary:
    if max_notes is not None and max_notes < 1:
        raise ValueError("max_notes must be positive")
    database.rebuild_lexical_indexes()
    provider, model, dimensions = embedding_identity(embedder)
    notes: list[dict[str, Any]] = []
    chunks_by_note: dict[int, list[dict[str, Any]]] = {}
    reanalyzed_note_ids: set[int] = set()
    for user_id in database.list_user_ids():
        user_notes = [
            note
            for note in database.list_active_notes(user_id)
            if note.get("status") == "ready"
        ]
        # A note with a leftover error_message from a prior save (both AI
        # providers failed) never gets its content actually re-analyzed by
        # anything else in this function -- only its embedding, computed
        # from whatever generic placeholder content the original failure
        # left behind. embedder doubles as the AIService here (it already
        # needs analyze_media/analyze_text for the real save path), so this
        # only runs when a caller explicitly opts in by passing `telegram`.
        if telegram is not None:
            reanalyzed_this_user = False
            # r155: background work, so a busy Groq is waited out.
            patient = getattr(embedder, "patient", None)
            for note in user_notes:
                if note.get("error_message") and note.get("kind") in {"image", "file"}:
                    try:
                        with patient() if callable(patient) else contextlib.nullcontext():
                            succeeded = await reanalyze_note_content(
                                database, telegram, embedder, note
                            )
                    except Exception:
                        LOGGER.exception(
                            "Content re-analysis crashed for note %s", note["id"]
                        )
                        succeeded = False
                    if succeeded:
                        reanalyzed_note_ids.add(int(note["id"]))
                        reanalyzed_this_user = True
            if reanalyzed_this_user:
                user_notes = [
                    note
                    for note in database.list_active_notes(user_id)
                    if note.get("status") == "ready"
                ]
        notes.extend(user_notes)
        for chunk in database.search_chunk_pool(user_id):
            chunks_by_note.setdefault(int(chunk["note_id"]), []).append(chunk)

    def is_current(chunk: dict[str, Any]) -> bool:
        return bool(chunk.get("chunk_embedding_json")) and (
            chunk.get("chunk_embedding_provider") == provider
            and chunk.get("chunk_embedding_model") == model
            and int(chunk.get("chunk_embedding_dimensions") or 0) == dimensions
            and int(chunk.get("chunk_index_version") or 0) == SEARCH_INDEX_VERSION
        )

    stale_notes = [
        note
        for note in notes
        if int(note["id"]) in reanalyzed_note_ids
        or not chunks_by_note.get(int(note["id"]))
        or not all(is_current(chunk) for chunk in chunks_by_note[int(note["id"])])
    ]
    if max_notes is not None:
        stale_notes = stale_notes[:max_notes]
    indexed = 0
    failures: list[int] = []
    for note in stale_notes:
        note_id = int(note["id"])
        for attempt in range(1, max(1, attempts) + 1):
            try:
                await reindex_note(database, embedder, note)
            except Exception as error:
                if attempt >= max(1, attempts):
                    failures.append(note_id)
                    reindex_note_lexically(database, note)
                    LOGGER.warning(
                        "Embedding reindex failed for note %s after %s attempts: %s",
                        note_id,
                        attempt,
                        error,
                    )
            else:
                indexed += 1
                break
    database.rebuild_lexical_indexes()
    health = database.search_index_health()
    structural_note_ids = tuple(
        sorted(
            set(health["missing_chunk_note_ids"])
            | set(health["missing_note_fts_note_ids"])
            | set(health["deleted_indexed_note_ids"])
        )
    )
    return ReindexSummary(
        scanned=len(notes),
        indexed=indexed,
        failed_note_ids=tuple(failures),
        index_healthy=bool(health["healthy"]),
        structural_error_note_ids=structural_note_ids,
        reanalyzed=len(reanalyzed_note_ids),
    )


def recover_kept_words(database: Database) -> int:
    """r169: a text or link note left 'failed' that kept the user's own words
    is made searchable by them, as every text and link has been saved since
    r100: ready, its summary its own words (no model is asked), so index
    maintenance indexes it. In August 6 links and a text were left so --
    found by nothing, missed by 「…」 and 「…」 (the user
    11/29: 「…」). How many were recovered."""

    from app.flows.saving import SaveFlow

    recovered = 0
    for user_id in database.list_user_ids():
        for note in database.list_active_notes(user_id):
            words = str(note.get("original_text") or "").strip()
            if note.get("status") != "failed" or note.get("kind") not in {"text", "link"}:
                continue
            if not words:
                continue
            analysis = SaveFlow._provisional_analysis(words, SaveFlow._extract_urls(words))
            database.update_note(int(note["id"]), str(user_id), status="ready",
                                 summary=analysis.summary, error_message=None)
            recovered += 1
    return recovered

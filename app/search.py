from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Iterable
from typing import Literal

from app.colloquial import with_platform_names
from app.database import Database
from app.models import SearchHit
from app.retrieval import final_score, ranking_signals_for_note
from app.services.ai import AIService
from app.text_index import prepare_fts_query

_CJK_RE = re.compile(r"[\u3400-\u9fff]+")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]*")
# Stable identifiers are more useful than generic words when a query asks for
# a value stored in a short text note (for example ``AB12CD34EF``).  Keep this
# deliberately conservative: require either letters+digits together or a
# long numeric token so ordinary words such as ``Application``/``ID`` do not
# become identity matches.
_IDENTIFIER_TOKEN_RE = re.compile(
    r"(?:(?=[A-Za-z0-9._-]*[A-Za-z])(?=[A-Za-z0-9._-]*\d)"
    r"[A-Za-z0-9][A-Za-z0-9._-]{3,}|\d{4,})"
)
# original_text/extracted_text/summary/chunk_content can hold an entire note
# (chunk_content up to split_text_chunks' 1800-char chunk size). Both exact-
# match helpers below (phrase and identifier) only trust a match found in one
# of these fields when the field itself is short enough to plausibly BE the
# saved answer -- otherwise two unrelated topics sharing one long note/chunk
# (e.g. an "ESP32" project note and a "GPIO2" repair note in the same journal
# entry) would read as a deterministic exact match for the whole query: a
# score of 1.0 here skips semantic search and reranking for every candidate,
# not just this one note.
_SHORT_TEXT_EXACT_MATCH_CHAR_LIMIT = 200


def _short_text_exact_match_fields(note: dict, *always_include: str) -> list[str]:
    """Field names to search for an exact match: ``always_include`` verbatim,
    plus any of the free-text note fields short enough to plausibly *be* the
    saved answer rather than just happening to mention it in passing."""

    fields = list(always_include)
    for field in ("original_text", "extracted_text", "summary", "chunk_content"):
        value = str(note.get(field) or "")
        if len(value) <= _SHORT_TEXT_EXACT_MATCH_CHAR_LIMIT:
            fields.append(field)
    return fields


LOGGER = logging.getLogger(__name__)

_SEARCH_BOILERPLATE = (
    "請幫我",
    "麻煩幫我",
    "幫我",
    "我之前有傳",
    "我之前傳過",
    "之前有傳",
    "之前傳過",
    "之前發的",
    "之前發",
    "以前傳過",
    "以前傳的",
    "傳給我",
    "找給我",
    "找出來",
    "給我看",
    "一個",
    "一張",
    "一份",
    "那個",
    "那張",
    "那份",
    "這個",
    "這張",
    "這份",
    "圖片",
    "照片",
    "相片",
    "檔案",
    "文件",
    "連結",
    "網址",
)
_FEATURE_SPLIT_RE = re.compile(
    r"(?:裡面有|裡頭有|裡有|裡面|裡頭|以及|而且|並且|還有|和|與|、|，|,|。|；|;)"
)
_METADATA_NOISE_RE = re.compile(
    r"(?:請|麻煩|幫我|我|有|曾經|之前|以前|上次|傳過|傳|發過|發|找|搜尋|查|"
    r"給我|給|看|下載|打開|開啟|一個|一份|一張|那個|那份|這個|這份|"
    r"圖片|照片|相片|圖檔|影像|檔案|文件|文檔|原檔|連結|網址|網頁|網站|"
    r"內容|關於|相關|的)"
)
_FUZZY_NOISE_TERMS = tuple(
    dict.fromkeys(
        (
            *_SEARCH_BOILERPLATE,
            "請",
            "麻煩",
            "幫我",
            "幫",
            "找",
            "搜尋",
            "查",
            "調出",
            "找出",
            "我",
            "要",
            "在",
            "的",
            "了",
            "有",
            "是",
            "之前",
            "以前",
            "上次",
            "曾經",
            "傳",
            "發",
            "給",
            "看",
            "一下",
            "內容",
            "關於",
            "相關",
        )
    )
)


def normalize_exact_text(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z\u3400-\u9fff]+", "", value).casefold()


def content_words(text: str) -> str:
    """What a request is about, without its routing words (傳、給我、照片、的):
    「…」 is 「…」, 「…」 is 「…」."""

    cleaned = str(text or "").casefold()
    for term in sorted(_FUZZY_NOISE_TERMS, key=len, reverse=True):
        cleaned = cleaned.replace(term.casefold(), " ")
    return normalize_exact_text(cleaned)


# r173: a learned phrase stands for the whole request, not a piece of it --
# 「…」 (learned wrongly on 9/30) put 某單位's application number
# first for 「…」 (11/29).
LEARNED_COVER = 0.75


def learned_phrase_covers(key: str, request: str) -> bool:
    phrase, asked = content_words(key), content_words(request)
    if not phrase or not asked or phrase not in asked:
        return False
    return len(phrase) / len(asked) >= LEARNED_COVER


def extract_required_phrases(request: str) -> list[str]:
    cleaned = request
    for phrase in sorted(_SEARCH_BOILERPLATE, key=len, reverse=True):
        cleaned = cleaned.replace(phrase, " ")
    phrases: list[str] = []
    for part in _FEATURE_SPLIT_RE.split(cleaned):
        part = re.sub(r"^[ @＠：:！？!?的地得\s]+|[ @＠：:！？!?的地得\s]+$", "", part)
        normalized = normalize_exact_text(part)
        if 2 <= len(normalized) <= 40:
            phrases.append(part)
    return list(dict.fromkeys(phrases))[:12]


def exact_phrase_matches(
    required_phrases: list[str],
    note: dict,
) -> tuple[float, tuple[str, ...]]:
    if not required_phrases:
        return 0.0, ()
    haystack = normalize_exact_text(
        "\n".join(
            str(note.get(field) or "")
            for field in _short_text_exact_match_fields(note, "file_name", "tags_json")
        )
    )
    matched = tuple(
        phrase
        for phrase in required_phrases
        if normalize_exact_text(phrase) in haystack
    )
    return len(matched) / len(required_phrases), matched


def metadata_identity_match(query: str, note: dict) -> tuple[float, tuple[str, ...]]:
    """Match stable artifact identity without depending on semantic interpretation.

    The rule is schema/content based: it uses the stored filename/stem and
    stable identifier tokens present in the saved text for every note, never
    vocabulary tied to one user's example.  This matters for short text notes
    whose answer is itself an identifier rather than a filename.
    """

    file_name = str(note.get("file_name") or "").strip()
    cleaned_query = _METADATA_NOISE_RE.sub(" ", query)
    normalized_query = normalize_exact_text(cleaned_query)
    matches: list[str] = []

    if file_name:
        stem = re.sub(r"\.[A-Za-z0-9]{1,12}$", "", file_name)
        normalized_stem = normalize_exact_text(stem)
    else:
        normalized_stem = ""

    if normalized_stem and len(normalized_query) >= 2 and (
        normalized_query in normalized_stem or normalized_stem in normalized_query
    ):
        matches.append(normalized_query)

    identifiers = list(dict.fromkeys(_IDENTIFIER_TOKEN_RE.findall(cleaned_query)))
    identity_haystack = normalize_exact_text(
        "\n".join(
            str(note.get(field) or "")
            for field in _short_text_exact_match_fields(note, "file_name", "tags_json")
        )
    )
    identifier_matches = [
        identifier
        for identifier in identifiers
        if normalize_exact_text(identifier) in identity_haystack
    ]
    if identifiers and len(identifier_matches) == len(identifiers):
        matches.extend(identifier_matches)

    cjk_features = [
        normalize_exact_text(value)
        for value in _CJK_RE.findall(cleaned_query)
        if len(normalize_exact_text(value)) >= 2
    ]
    cjk_matches = [value for value in cjk_features if value in normalized_stem]
    matches.extend(cjk_matches)

    unique = tuple(dict.fromkeys(value for value in matches if value))
    if normalized_stem and normalized_query and normalized_query in normalized_stem:
        return 1.0, unique
    if identifiers and len(identifier_matches) == len(identifiers):
        return 1.0, unique
    if normalized_stem and cjk_features and len(cjk_matches) == len(cjk_features):
        return 1.0, unique
    return 0.0, unique


def chunk_exact_match(
    query: str,
    required_phrases: list[str],
    searchable: dict,
) -> tuple[float, tuple[str, ...]]:
    """The single deterministic exact-match score for one chunk, shared by
    SearchService.search() and SearchService.exact_match_note_ids() so the
    two can never disagree about what counts as an exact match."""

    exact, matched = exact_phrase_matches(required_phrases, searchable)
    metadata_exact, metadata_matched = metadata_identity_match(query, searchable)
    if metadata_exact > exact:
        return metadata_exact, metadata_matched
    if metadata_exact == exact and metadata_matched:
        return exact, tuple(dict.fromkeys((*matched, *metadata_matched)))
    return exact, matched


def search_terms(query: str) -> set[str]:
    """Tokens used for lexical overlap scoring.

    Routing language (幫我/傳給我/一張/的/圖片…) is stripped first, the same
    noise list ``fuzzy_score`` already uses, so a single distinguishing
    keyword inside an ordinary request sentence is not diluted by
    boilerplate words that will never appear in the note's own content.
    """

    cleaned = query.casefold()
    for term in sorted(_FUZZY_NOISE_TERMS, key=len, reverse=True):
        cleaned = cleaned.replace(term.casefold(), " ")
    terms = {match.group(0).lower() for match in _WORD_RE.finditer(cleaned)}
    for match in _CJK_RE.finditer(cleaned):
        value = match.group(0)
        if len(value) == 1:
            terms.add(value)
        else:
            terms.update(value[index : index + 2] for index in range(len(value) - 1))
    return {term for term in terms if term}


def lexical_score(query: str, note: dict) -> float:
    terms = search_terms(query)
    if not terms:
        return 0.0
    haystack = "\n".join(
        str(note.get(field) or "")
        for field in ("original_text", "extracted_text", "summary", "tags_json", "file_name")
    ).lower()
    matched = sum(1 for term in terms if term in haystack)
    exact_bonus = 0.25 if query.strip().lower() in haystack else 0.0
    return min(1.0, matched / len(terms) + exact_bonus)


def fuzzy_score(query: str, note: dict) -> float:
    """Return conservative character-level similarity for incomplete terms.

    Search verbs, pronouns, particles, and media nouns are routing language,
    not note identity.  They are removed before scoring so a generic word such
    as「…」cannot turn an unrelated note into a strong fuzzy hit.  Each
    remaining phrase is scored as a whole and the phrase scores are averaged;
    one matching fragment is therefore not enough to bypass evidence review.
    """

    fields = (
        "original_text", "extracted_text", "summary", "tags_json", "file_name", "chunk_content",
    )
    haystacks = [normalize_exact_text(str(note.get(field) or "")) for field in fields]
    cleaned_query = query.casefold()
    for term in sorted(_FUZZY_NOISE_TERMS, key=len, reverse=True):
        cleaned_query = cleaned_query.replace(term.casefold(), " ")
    phrases = [
        normalize_exact_text(match.group(0))
        for match in _WORD_RE.finditer(cleaned_query)
        if len(normalize_exact_text(match.group(0))) >= 3
    ]
    phrases.extend(
        normalize_exact_text(match.group(0))
        for match in _CJK_RE.finditer(cleaned_query)
        if len(normalize_exact_text(match.group(0))) >= 2
    )
    phrases = list(dict.fromkeys(phrase for phrase in phrases if phrase))
    if not phrases:
        return 0.0

    def phrase_score(phrase: str, haystack: str) -> float:
        if phrase in haystack:
            return 1.0
        position = 0
        for character in haystack:
            if position < len(phrase) and character == phrase[position]:
                position += 1
        if position != len(phrase):
            return 0.0
        if len(phrase) < 2:
            return 0.0
        phrase_bigrams = {phrase[index : index + 2] for index in range(len(phrase) - 1)}
        haystack_bigrams = {
            haystack[index : index + 2] for index in range(len(haystack) - 1)
        }
        bigram_overlap = len(phrase_bigrams & haystack_bigrams) / len(phrase_bigrams)
        return 0.70 + 0.30 * bigram_overlap

    phrase_scores = [
        max(phrase_score(phrase, haystack) for haystack in haystacks)
        for phrase in phrases
    ]
    return sum(phrase_scores) / len(phrase_scores)


def cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    left_values = list(left)
    right_values = list(right)
    if len(left_values) != len(right_values) or not left_values:
        return 0.0
    dot = sum(a * b for a, b in zip(left_values, right_values, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left_values))
    right_norm = math.sqrt(sum(value * value for value in right_values))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def fts_query(query: str) -> str:
    return prepare_fts_query(query)


def result_kind(note: dict) -> Literal["image", "file", "link", "note"]:
    if str(note.get("mime_type") or "").startswith("image/"):
        return "image"
    if note.get("telegram_file_id"):
        return "file"
    if str(note.get("kind") or "").casefold() == "link":
        return "link"
    if re.search(
        r"https?://",
        "\n".join(
            str(note.get(field) or "")
            for field in ("original_text", "extracted_text", "summary", "chunk_content")
        ),
    ):
        return "link"
    return "note"


class SearchService:
    DENSE_CANDIDATE_FLOOR = 0.28
    LEXICAL_CANDIDATE_FLOOR = 0.10
    FUZZY_CANDIDATE_FLOOR = 0.78
    STRONG_FUZZY_FLOOR = 0.80
    RRF_CANDIDATE_LIMIT = 30
    RERANK_RETENTION_LIMIT = 12
    FINAL_CONTEXT_LIMIT = 5

    def __init__(self, database: Database, gemini: AIService):
        self.database = database
        self.gemini = gemini

    def exact_match_note_kinds(
        self,
        user_id: str,
        query: str,
        required_phrases: list[str],
    ) -> dict[int, str]:
        """{note_id: result_kind} for every note whose saved content is a
        deterministic exact match for ``query`` -- the same per-chunk score
        search() uses for its has_strong_exact_match short circuit, without
        the FTS, embedding and rerank work search() adds on top, so it is
        cheap enough to run before deciding whether a message needs the
        remote intent model at all. The kind lets a caller scope the later
        real search so its type filter cannot exclude the matched note."""

        matched: dict[int, str] = {}
        for chunk in self.database.search_chunk_pool(user_id):
            note_id = int(chunk["note_id"])
            if note_id in matched:
                continue
            searchable = dict(chunk)
            searchable["extracted_text"] = chunk["chunk_content"]
            score, _ = chunk_exact_match(query, required_phrases, searchable)
            if score >= 1.0:
                matched[note_id] = result_kind(chunk)
        return matched

    async def search(
        self,
        user_id: str,
        query: str,
        limit: int = 12,
        target_kinds: set[str] | None = None,
        required_phrases: list[str] | None = None,
    ) -> list[SearchHit]:
        # r120: 「…」 searches as 「…」 -- the
        # name the saved link's own summary and address carry.
        query = with_platform_names(query)
        try:
            chunks = self.database.search_chunk_pool(
                user_id,
                target_kinds=target_kinds,
            )
        except TypeError:
            chunks = self.database.search_chunk_pool(user_id)
            if target_kinds:
                chunks = [chunk for chunk in chunks if result_kind(chunk) in target_kinds]
        if not chunks:
            return []
        sparse_rows: list[dict] = []
        sparse_query = fts_query(query)
        if sparse_query and hasattr(self.database, "search_chunks_fts"):
            try:
                sparse_rows = self.database.search_chunks_fts(
                    user_id,
                    sparse_query,
                    target_kinds=target_kinds,
                )
            except TypeError:
                sparse_rows = self.database.search_chunks_fts(user_id, sparse_query)
            except Exception:
                sparse_rows = []
        sparse_rank: dict[int, int] = {}
        for rank, row in enumerate(sparse_rows, start=1):
            if target_kinds and result_kind(row) not in target_kinds:
                continue
            note_id = int(row["note_id"])
            sparse_rank[note_id] = min(rank, sparse_rank.get(note_id, rank))

        note_rows: dict[int, dict] = {}
        lexical_best: dict[int, tuple[float, str]] = {}
        fuzzy_best: dict[int, tuple[float, str]] = {}
        exact_best: dict[int, tuple[float, tuple[str, ...]]] = {}
        for chunk in chunks:
            searchable = dict(chunk)
            searchable["extracted_text"] = chunk["chunk_content"]
            lexical = lexical_score(query, searchable)
            note_id = int(chunk["note_id"])
            note_rows.setdefault(note_id, chunk)
            current = lexical_best.get(note_id)
            if lexical > 0 and (current is None or lexical > current[0]):
                lexical_best[note_id] = (lexical, str(chunk["chunk_content"]))
            fuzzy = fuzzy_score(query, searchable)
            current_fuzzy = fuzzy_best.get(note_id)
            if fuzzy >= self.FUZZY_CANDIDATE_FLOOR and (
                current_fuzzy is None or fuzzy > current_fuzzy[0]
            ):
                fuzzy_best[note_id] = (fuzzy, str(chunk["chunk_content"]))
            exact, matched = chunk_exact_match(query, required_phrases or [], searchable)
            current_exact = exact_best.get(note_id)
            if current_exact is None or exact > current_exact[0]:
                exact_best[note_id] = (exact, matched)
        lexical_order = sorted(
            lexical_best,
            key=lambda note_id: (
                lexical_best[note_id][0],
                note_rows[note_id]["created_at"],
            ),
            reverse=True,
        )

        expected_identity = getattr(self.gemini, "embedding_identity", None)

        def compatible_embedding(chunk: dict) -> bool:
            if not chunk.get("chunk_embedding_json"):
                return False
            if expected_identity is None:
                return True
            provider, model, dimensions = expected_identity
            return (
                chunk.get("chunk_embedding_provider") == provider
                and chunk.get("chunk_embedding_model") == model
                and int(chunk.get("chunk_embedding_dimensions") or 0) == dimensions
            )

        # An exact filename/phrase match is already deterministic. Avoid a
        # remote embedding request and reranker call in that case; those calls
        # cannot improve an exact match and only delay the response.
        has_strong_exact_match = any(
            score >= 1.0 for score, _ in exact_best.values()
        )
        has_strong_fuzzy_match = any(
            score >= self.STRONG_FUZZY_FLOOR for score, _ in fuzzy_best.values()
        )
        vector_search = getattr(self.database, "search_chunks_vector", None)
        semantic_chunks = (
            []
            if has_strong_exact_match or has_strong_fuzzy_match
            else [chunk for chunk in chunks if compatible_embedding(chunk)]
        )
        query_embedding: list[float] = []
        if semantic_chunks:
            try:
                query_embedding = await self.gemini.embed_query(query)
            except Exception as error:
                LOGGER.warning(
                    "Dense query embedding failed; continuing with FTS/lexical: %s",
                    error,
                )
                semantic_chunks = []
        semantic_best: dict[int, tuple[float, str]] = {}
        vector_rows: list[dict] = []
        if query_embedding and callable(vector_search):
            provider = model = None
            dimensions = None
            if expected_identity is not None:
                provider, model, dimensions = expected_identity
            try:
                vector_rows = vector_search(
                    user_id,
                    query_embedding,
                    target_kinds=target_kinds,
                    embedding_provider=provider,
                    embedding_model=model,
                    embedding_dimensions=dimensions,
                )
            except TypeError:
                vector_rows = vector_search(user_id, query_embedding)
            except Exception as error:
                LOGGER.warning(
                    "PostgreSQL vector search failed; using compatibility search: %s",
                    error,
                )
        if vector_rows:
            for chunk in vector_rows:
                note_id = int(chunk["note_id"])
                semantic = float(chunk.get("vector_similarity") or 0.0)
                note_rows.setdefault(note_id, chunk)
                current = semantic_best.get(note_id)
                if current is None or semantic > current[0]:
                    semantic_best[note_id] = (semantic, str(chunk["chunk_content"]))
        else:
            for chunk in semantic_chunks:
                semantic = 0.0
                embedding_json = chunk.get("chunk_embedding_json")
                if embedding_json:
                    try:
                        semantic = cosine_similarity(
                            query_embedding,
                            json.loads(embedding_json),
                        )
                    except (TypeError, ValueError, json.JSONDecodeError):
                        semantic = 0.0
                note_id = int(chunk["note_id"])
                current = semantic_best.get(note_id)
                if current is None or semantic > current[0]:
                    semantic_best[note_id] = (semantic, str(chunk["chunk_content"]))

        semantic_order = sorted(
            (
                note_id
                for note_id, (score, _) in semantic_best.items()
                if score >= self.DENSE_CANDIDATE_FLOOR
            ),
            key=lambda note_id: semantic_best[note_id][0],
            reverse=True,
        )
        lexical_rank = {
            note_id: rank for rank, note_id in enumerate(lexical_order, start=1)
        }
        semantic_rank = {
            note_id: rank for rank, note_id in enumerate(semantic_order, start=1)
        }
        hits: list[SearchHit] = []
        exact_note_ids = {
            note_id for note_id, (score, _) in exact_best.items() if score > 0
        }
        candidate_note_ids = (
            set(lexical_rank) | set(fuzzy_best) | set(semantic_rank) | set(sparse_rank)
            | exact_note_ids
        )
        for note_id in candidate_note_ids:
            note = note_rows.get(note_id)
            if note is None:
                continue
            lexical, lexical_excerpt = lexical_best.get(note_id, (0.0, ""))
            fuzzy, fuzzy_excerpt = fuzzy_best.get(note_id, (0.0, ""))
            semantic, semantic_excerpt = semantic_best.get(note_id, (0.0, ""))
            exact, matched_phrases = exact_best.get(note_id, (0.0, ()))
            reciprocal_ranks: list[float] = []
            sources: list[str] = []
            if note_id in lexical_rank:
                reciprocal_ranks.append(1 / (60 + lexical_rank[note_id]))
                sources.append("lexical")
            if fuzzy >= self.FUZZY_CANDIDATE_FLOOR:
                sources.append("fuzzy")
            if note_id in semantic_rank:
                reciprocal_ranks.append(1 / (60 + semantic_rank[note_id]))
                sources.append("dense")
            if note_id in sparse_rank:
                reciprocal_ranks.append(1 / (60 + sparse_rank[note_id]))
                sources.append("fts")
            if exact > 0:
                sources.append("exact")
            rrf = sum(reciprocal_ranks)
            rrf_normalized = min(1.0, rrf / (max(1, len(reciprocal_ranks)) / 61))
            semantic_normalized = max(0.0, min(1.0, semantic))
            score = min(
                1.0,
                0.25 * lexical
                + 0.25 * semantic_normalized
                + 0.35 * fuzzy
                + 0.10 * rrf_normalized
                + 0.65 * exact,
            )
            hits.append(
                SearchHit(
                    note=note,
                    score=score,
                    semantic_score=semantic,
                    lexical_score=lexical,
                    excerpt=(
                        lexical_excerpt
                        if lexical >= self.LEXICAL_CANDIDATE_FLOOR
                        else fuzzy_excerpt or semantic_excerpt
                    ),
                    retrieval_sources=tuple(sources),
                    exact_score=exact,
                    fuzzy_score=fuzzy,
                    matched_phrases=matched_phrases,
                    retrieval_score=rrf_normalized,
                )
            )
        hits.sort(
            key=lambda hit: (hit.exact_score, hit.score, hit.note["created_at"]),
            reverse=True,
        )
        candidates = [
            hit
            for hit in hits
            if hit.semantic_score >= self.DENSE_CANDIDATE_FLOOR
            or hit.lexical_score >= self.LEXICAL_CANDIDATE_FLOOR
            or fuzzy_best.get(int(hit.note["note_id"]), (0.0, ""))[0] >= self.FUZZY_CANDIDATE_FLOOR
            or int(hit.note["note_id"]) in sparse_rank
            or hit.exact_score > 0
        ][: self.RRF_CANDIDATE_LIMIT]
        if not candidates:
            return []
        # A real 2026-08-19 production case: "…" (send me
        # Taipei Tech's stuff) surfaced an unrelated TOEIC vocabulary list
        # alongside genuine Taipei Tech documents. lexical_score() counts
        # matched query terms without weighing how distinctive each one is,
        # so a document that only happens to contain a generic term like
        # "…" (data) scores non-zero even with zero real relevance. That
        # noise is exactly what reranking exists to filter back out (see
        # _filter_disambiguation_candidates()) -- but has_strong_exact_match
        # being true for ONE candidate (a different, genuinely exact match)
        # skipped reranking for the ENTIRE batch, leaving nothing to catch
        # the noise. The skip is only actually safe when that one exact
        # match is essentially the only candidate in play; when several
        # candidates will reach the user together, still rerank so the
        # existing disambiguation-menu filter has a real signal to use.
        skip_rerank_for_dominant_exact_match = (
            has_strong_exact_match or has_strong_fuzzy_match
        ) and len(candidates) <= 1
        if not skip_rerank_for_dominant_exact_match and hasattr(self.gemini, "rerank"):
            passages = [self._rerank_passage(hit) for hit in candidates]
            ranked = await self.gemini.rerank(query, passages)
            for item in ranked:
                if 0 <= item.index < len(candidates):
                    candidates[item.index].rerank_score = item.score
            if any(hit.rerank_score not in (None, 0.0) for hit in candidates):
                candidates.sort(
                    key=lambda hit: (
                        hit.exact_score,
                        hit.rerank_score if hit.rerank_score is not None else float("-inf"),
                        hit.score,
                    ),
                    reverse=True,
                )
        # Reranking narrows the merged 15–30 candidate pool but does not make
        # the final context decision. Freshness, importance, temporal fit,
        # conflicts, and supersession are evaluated before the final 3–5 are
        # handed to the answer/evidence stages.
        candidates = candidates[: self.RERANK_RETENTION_LIMIT]
        self._apply_post_rerank_ranking(candidates, query)
        candidates.sort(
            key=lambda hit: (
                hit.final_score if hit.final_score is not None else float("-inf"),
                hit.retrieval_score,
            ),
            reverse=True,
        )
        return candidates[: min(limit, self.FINAL_CONTEXT_LIMIT)]

    @staticmethod
    def _apply_post_rerank_ranking(candidates: list[SearchHit], query: str) -> None:
        available = [hit.rerank_score for hit in candidates if hit.rerank_score is not None]
        low = min(available) if available else 0.0
        high = max(available) if available else 1.0
        for hit in candidates:
            raw_rerank = hit.rerank_score if hit.rerank_score is not None else hit.score
            if high > low and hit.rerank_score is not None:
                normalized_rerank = (raw_rerank - low) / (high - low)
            else:
                normalized_rerank = max(0.0, min(1.0, raw_rerank))
            signals = ranking_signals_for_note(
                hit.note,
                normalized_rerank_score=normalized_rerank,
                retrieval_score=hit.retrieval_score,
                query=query,
            )
            hit.freshness_bonus = signals.freshness_bonus
            hit.importance_bonus = signals.importance_bonus
            hit.temporal_match_bonus = signals.temporal_match_bonus
            hit.stale_penalty = signals.stale_penalty
            hit.conflict_penalty = signals.conflict_penalty
            hit.superseded_penalty = signals.superseded_penalty
            hit.final_score = final_score(signals)

    @staticmethod
    def _rerank_passage(hit: SearchHit) -> str:
        note = hit.note
        return "\n".join(
            part
            for part in (
                f"類型：{result_kind(note)}",
                f"檔名：{note.get('file_name') or ''}",
                str(note.get("summary") or ""),
                str(note.get("tags_json") or ""),
                hit.excerpt,
            )
            if part
        )[:16_000]

    @staticmethod
    def build_context(hits: list[SearchHit]) -> str:
        sections: list[str] = []
        for hit in hits:
            note = hit.note
            tags = ", ".join(json.loads(note.get("tags_json") or "[]"))
            raw_parts = dict.fromkeys(
                str(note.get(field) or "").strip()
                for field in ("original_text", "extracted_text")
                if str(note.get(field) or "").strip()
            )
            raw = "\n".join(raw_parts)
            content = hit.excerpt or raw or note.get("summary") or note.get("file_name") or ""
            if raw and len(raw) <= 12_000:
                # A matching chunk can contain the label while its value lives
                # elsewhere in this same note. Include bounded canonical text.
                content = raw
            elif raw and hit.excerpt and hit.excerpt in raw and len(hit.excerpt) < 12_000:
                # Preserve the retrieved passage and expand around it, never
                # replacing a late-page match with the document's introduction.
                margin = (12_000 - len(hit.excerpt)) // 2
                start = max(0, raw.index(hit.excerpt) - margin)
                content = raw[start : start + 12_000]
            sections.append(
                "\n".join(
                    [
                        f"[記事 #{note['id']}]",
                        f"日期：{note['created_at']}",
                        f"類型：{note['kind']}",
                        f"檔名：{note.get('file_name') or '無'}",
                        f"摘要：{note.get('summary') or '無'}",
                        f"標籤：{tags or '無'}",
                        f"內容：{content[:12_000]}",
                    ]
                )
            )
        return "\n\n".join(sections)

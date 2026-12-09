"""Answering a question about saved content: finding the candidates, deciding
whether one clearly wins, and writing the answer from what is stored."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import secrets
import time
import unicodedata
from collections.abc import Callable, Coroutine
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from app.dialogue import validate_user_response
from app.intent_evidence import (
    asks_for_kept_thing,
    has_explicit_delivery_intent,
    has_explicit_reminder_intent,
    has_explicit_search_intent,
    has_transfer_phrasing,
)
from app.models import (
    AssistantCommand,
    SearchHit,
    SearchRequest,
)
from app.policy import DialoguePolicy
from app.reminders import extract_temporal_fragments
from app.retrieval import (
    RetrievalIntent,
    RetrievalPlan,
    RetrievalSource,
    classify_retrieval_intent,
)
from app.saved_period import saved_first, saved_period, without_period
from app.search import (
    SearchService,
    content_words,
    extract_required_phrases,
    learned_phrase_covers,
    lexical_score,
)
from app.text_index import SEARCH_INDEX_VERSION

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

# Longest stored content still shown to the user verbatim instead of via
# its generated summary -- matches the reply cap used for search answers.
_SHORT_NOTE_ANSWER_LIMIT = 90
# A note whose entire content is one bare token of digits/letters (an
# application number, serial, reference code) carries nothing that can be
# described in a later search -- see _bare_value_note_awaiting_a_label().
_BARE_VALUE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_/#.]{2,63}")
MEDIA_MIME_PREFIXES = ("image/", "audio/", "video/")
SUPPORTED_MEDIA_MIMES = {
    "application/pdf",
}
NO_MATCH_PHRASES = (
    "找不到",
    "沒有找到",
    "沒找到",
    "查不到",
    "沒有符合",
    "無符合",
    "未找到",
)
# A top-ranked candidate this far ahead of the runner-up, with a meaningful
# absolute score and no freshness/conflict/supersession penalty, is treated
# as a local fast-path winner instead of relying on a single remote
# assessment call that may itself be wrong (rerank/assessment failures are
# not user-visible, so a lone negative verdict must not be the only gate).
DOMINANT_WINNER_SCORE_FLOOR = 0.5
DOMINANT_WINNER_RUNNER_UP_RATIO = 2.0
# final_score blends relevance with freshness/importance bonuses that have
# nothing to do with topic match, and the relevance component itself is
# normalized against the other candidates in the same batch, not on an
# absolute scale. When nothing in the pool actually matches the query, the
# "least bad" candidate's rerank score still gets rescaled to ~1.0 relative
# to its weaker neighbours, so its final_score can look identical to a
# genuinely strong match — confirmed 2026-08-16 in production: searching for
# a saved-but-never-successfully-processed dessert photo returned a macaroni
# note with the same final_score (1.115) as a real match, but an absolute
# rerank_score of only 0.098 versus 0.799 for the real one. Dominance among
# equally weak neighbours is not evidence of a correct match, so the winner's
# own absolute signal must also clear a floor before skipping remote review.
DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR = 0.5
DOMINANT_WINNER_ABSOLUTE_LEXICAL_FLOOR = 0.35
DOMINANT_WINNER_ABSOLUTE_SEMANTIC_FLOOR = 0.55
# When no candidate clears the rerank floor, the reranker can still single
# one out: live 2026-09-24「…」scored the right photo
# 0.364 and every other candidate at most 0.090, yet the menu listed all
# five. A top score at least this high and this many times every other
# candidate is the reranker's own pick; anything flatter (「…」:
# four genuine 學校 files at 0.219/0.094/0.026/0.017) stays a full menu.
RERANKER_STANDOUT_MIN_SCORE = 0.2
RERANKER_STANDOUT_RATIO = 3.0
# r184: a learned shortcut (learned_memories alias) goes to the reranker too.
# It is dropped when the reranker clearly prefers the other candidates: below
# DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR and RERANKER_STANDOUT_RATIO times under
# the best of them. On 12/8「…」put an unrelated photo and another
# screenshot (learned wrongly in August) before three better matches reranked 0.99; a
# right shortcut can score low when every candidate does (0.364 above).
# Turns a search rewrite sees (r184): the last exchange or two.
REWRITE_CONTEXT_TURNS = 4
# Number of candidates shown (and offered) in a disambiguation question.
# Matches the same small-list convention already used for the final
# retrieval context elsewhere (RETRIEVAL_CONTEXT_HIT_BUDGET,
# SearchService.FINAL_CONTEXT_LIMIT).
DISAMBIGUATION_CANDIDATE_LIMIT = 5
# r98: a delivery request naming exactly one kind of media is routed
# locally. Anything that makes the model's reading matter -- a sticker, a
# mention or another recipient, a scheduled send, a question -- is left to
# the model.
_LOCAL_DELIVERY_KINDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("image", ("照片", "相片", "圖片", "張圖", "截圖", "圖檔", "影像")),
    ("file", ("檔案", "文件", "文檔", "附件", "原檔", "pdf")),
    ("link", ("連結", "網址", "網站", "網頁")),
)
_LOCAL_DELIVERY_EXCLUDE_RE = re.compile(
    r"貼圖|@|(?:傳|寄|發|丟|轉|送)給(?!我)|[0-9０-９]+\s*[:：]\s*[0-9０-９]+|"
    r"(?:秒|分鐘|小時|天)後|等一下|待會|明天|後天|提醒|嗎|？|\?"
)
# r98: 「…」/「…」 wording around a search subject.
_TRANSFER_LEAD_RE = re.compile(
    r"^(?:請|麻煩)?(?:幫我)?(?:(?:傳|寄|發|丟|拿|轉|送)(?:一下)?)?給我(?:看)?(?:一下)?"
)
_TRANSFER_TAIL_RE = re.compile(
    r"(?:(?:傳|寄|發|丟|拿|轉|送)(?:一下)?)?(?:過來)?給我(?:看)?(?:一下)?"
    r"(?:好嗎|好不好|吧)?$"
)
_TRANSFER_OBJECT_LEAD_RE = re.compile(r"^(?:請|麻煩)?(?:幫我)?(?:把|將)")
_DEMONSTRATIVE_RE = re.compile(r"[這那](?:張|個|份|篇|則|支|些)|它|剛才|剛剛|前面|上面")
# Pronoun/vague-reference markers that make a search request depend on the
# conversation, so it needs the remote rewrite model (_search_rewrite_needed).
# r156: words pointing back to the conversation -- only these bring it into
# the rewrite. 「…」 brought the bookkeeping just before it into
# the query (「…」), and 「…」 did not
# bring the basketball clip it followed.
_REFERENCE_MARKERS = (
    "那個",
    "這個",
    "它",
    "之前",
    "以前",
    "上次",
    "剛才",
    "剛剛",
    "還有",
    "其他",
    "別的",
    "另外",
    "同一個",
    "一樣的",
)
_SEARCH_REWRITE_MARKERS = (*_REFERENCE_MARKERS, "哪個", "哪一個", "多少", "怎麼")
# r157: asking for more than was just found (「…」): what the
# last search showed (last_search, half an hour) is left out. It came back
# as the same clip, or as nothing.
_MORE_RE = re.compile(
    r"還有(?:嗎|呢|沒有別|別的|其他|其它)|其他|其它|別的|另外(?:的|一)|另一(?:個|張|筆|支|部|段)|再找"
)
SHOWN_MINUTES = 30
# A bare noun-phrase lookup is short; anything longer is far more likely
# content being saved, so it keeps going through the intent model.
EXACT_LOOKUP_MAX_CHARS = 30
# A lookup names something: a bare number (「…」) is a value to save or
# compute, and a first-person clause (「…」, not the possessive「…」)
# is a statement being recorded -- both stay with the intent model.
_EXACT_LOOKUP_NAME_CHAR_RE = re.compile(r"[A-Za-z\u3400-\u9fff]")
_FIRST_PERSON_STATEMENT_RE = re.compile(r"我(?!的)")
# Words that say what kind of thing is wanted, or how, rather than which
# thing: two searches share a subject only through what is left.
_SEARCH_SUBJECT_FILLER_RE = re.compile(
    r"傳給我|傳給|給我看|給我|幫我|請|之前|以前|上次|那張|這張|一張|那個|這個|一個|"
    r"照片|圖片|相片|截圖|畫面|影片|檔案|文件|資料|連結|網址|的|了|我|你|在|是|有|和|跟"
)
_SEARCH_SUBJECT_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")
def is_search_request(text: str) -> bool:
    return has_explicit_search_intent(text)
def clean_search_query(text: str) -> str:
    normalized = text.strip()
    for prefix in (
        "請幫我找出",
        "麻煩幫我找出",
        "幫我找出",
        "請幫我找",
        "麻煩幫我找",
        "幫我找",
        "/找",
        "找一下",
        "搜尋",
        "查一下",
        "找",
    ):
        if normalized.startswith(prefix):
            candidate = normalized[len(prefix) :].strip(" ：:")
            return candidate or normalized
    return normalized


class SearchFlow:
    def _retrieval_plan_for_command(self, command: AssistantCommand) -> RetrievalPlan:
        """Select retrieval sources after command validation, before DB access."""

        intent = classify_retrieval_intent(
            command_intent=str(command.intent),
            target_kind=str(command.target_kind),
            query=str(command.query or command.content),
            relation=str(command.relation),
        )
        return self._retrieval_source_selector.select(intent)

    @classmethod
    def _exact_lookup_text_eligible(cls, text: str) -> bool:
        """A bare noun-phrase lookup: the shape DialoguePolicy's r69
        implicit-query rule already turns into a search whatever the intent
        model says, minus anything that makes the model's answer matter --
        questions, save/reminder/delete/correction wording, search or
        delivery verbs, URLs, schedule questions, and references the rewrite
        model would have to resolve against the conversation."""

        normalized = re.sub(r"\s+", " ", text).strip()
        compact = re.sub(r"\s+", "", normalized)
        # Only the day/relative-day slots: the clock slot also reads a
        # title like「…」as a time, which is exactly a lookup.
        temporal = extract_temporal_fragments(normalized)
        return bool(
            compact
            and len(compact) <= EXACT_LOOKUP_MAX_CHARS
            and _EXACT_LOOKUP_NAME_CHAR_RE.search(compact)
            and not _FIRST_PERSON_STATEMENT_RE.search(compact)
            and not (temporal.date_text or temporal.relative_text)
            and not DialoguePolicy.is_reaction(normalized)
            and not DialoguePolicy.is_information_question(normalized)
            and not DialoguePolicy.looks_like_a_different_command(normalized)
            and DialoguePolicy._looks_like_an_implicit_query(normalized)
            and not has_transfer_phrasing(normalized)
            and not has_explicit_delivery_intent(normalized)
            and not cls._extract_urls(normalized)
            and not cls._is_schedule_question(normalized)
            and not cls._search_rewrite_needed(normalized)
        )

    def _exact_lookup_proposal(
        self,
        event: dict[str, Any],
        user_id: str,
        text: str,
        *,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
        active_search: dict[str, Any] | None,
    ) -> AssistantCommand | None:
        """Skip the remote intent model for a bare lookup naming one note.

        Live 2026-09-23: interpret_command (Cloudflare) takes 5-10s per
        message and, for bare noun phrases such as「…」,
        mostly answers clarify -- which DialoguePolicy's r69 rule then
        overrides to a search anyway. When the text has that shape and a
        local exact match already pins down a single note, return the same
        search proposal r69 would have produced, without the wait.
        Everything downstream (policy validation, delivery rules,
        _answer_query) is unchanged; anything outside this narrow shape
        still asks the model."""

        probe = getattr(self.search, "exact_match_note_kinds", None)
        source = event.get("source") or {}
        if (
            not callable(probe)
            or source.get("type") != "user"
            or event.get("_group_continuation")
            or event.get("_quoted_note_id") is not None
            or event.get("_quoted_direct_message")
            or active_task is not None
            or reminder_referent is not None
            or not self._exact_lookup_text_eligible(text)
            or self._pending_clarification(user_id) is not None
        ):
            return None
        normalized = re.sub(r"\s+", " ", text).strip()
        matches = probe(user_id, normalized, extract_required_phrases(normalized))
        if len(matches) != 1:
            return None
        ((note_id, kind),) = matches.items()
        if active_search is not None:
            if not self._lookup_moves_on_from(active_search, normalized, note_id):
                return None
            # Live 2026-09-24: once a search left a menu open (kept for 30
            # minutes so another item can still be picked), every later bare
            # lookup lost this fast path and took 8-9s again, and on success
            # the normal path recorded the unrelated lookup as a refinement
            # of the menu's query (「…」-> the 證件編號 note). A lookup
            # that names a note the menu never offered, with no subject in
            # common, has moved on: close the old search and answer exactly
            # as when none was open.
            self._clear_active_search(user_id)
        LOGGER.info(
            "exact lookup fast path user=%s note_id=%s kind=%s",
            hashlib.sha256(user_id.encode()).hexdigest()[:12],
            note_id,
            kind,
        )
        # The matched note's own kind, not a guess from the wording: an
        # unknown target_kind scopes _answer_query to plain notes, which
        # would filter out the very file/image/link the probe just matched
        # by its bare title (e.g.「…」naming a PDF).
        return AssistantCommand(
            intent="search",
            relation="new_command",
            query=normalized,
            target_kind=kind,
            wants_delivery=False,
            output_mode="text_only",
            evidence_spans=[normalized],
            confidence=0.95,
        )

    def _local_delivery_proposal(
        self,
        event: dict[str, Any],
        user_id: str,
        text: str,
        *,
        active_task: dict[str, Any] | None,
        reminder_referent: dict[str, Any] | None,
        active_search: dict[str, Any] | None,
    ) -> AssistantCommand | None:
        """「…」: find-and-send one kind of media, decided locally.

        r98, live history: such requests waited 5-8s for the intent model,
        which once even read 「…」 as
        a reminder. When the message itself asks for delivery of exactly one
        kind of media, in a direct chat with nothing else open, the proposal
        is the one the model gives at best. Everything else, and every
        wording in _LOCAL_DELIVERY_EXCLUDE_RE, still asks the model;
        downstream search, review and delivery are unchanged."""

        source = event.get("source") or {}
        if (
            source.get("type") != "user"
            or event.get("_group_continuation")
            or event.get("_quoted_note_id") is not None
            or event.get("_quoted_direct_message")
            or event.get("_quoted_reminder_id") is not None
            or active_task is not None
            or reminder_referent is not None
            or active_search is not None
            or self._pending_clarification(user_id) is not None
        ):
            return None
        normalized = re.sub(r"\s+", " ", text).strip()
        lowered = normalized.lower()
        kinds = [
            kind
            for kind, terms in _LOCAL_DELIVERY_KINDS
            if any(term in lowered for term in terms)
        ]
        if (
            len(kinds) != 1
            or not has_explicit_delivery_intent(normalized)
            or _LOCAL_DELIVERY_EXCLUDE_RE.search(normalized)
            or self._extract_urls(normalized)
            or DialoguePolicy.has_explicit_save_intent(normalized)
            or has_explicit_reminder_intent(normalized)
            or self._local_cancel_query(normalized) is not None
        ):
            return None
        LOGGER.info(
            "local delivery fast path user=%s kind=%s",
            hashlib.sha256(user_id.encode()).hexdigest()[:12],
            kinds[0],
        )
        return AssistantCommand(
            intent="search",
            relation="new_command",
            query=normalized,
            target_kind=kinds[0],
            wants_delivery=True,
            output_mode="send_original",
            evidence_spans=[normalized],
            confidence=0.95,
        )

    async def _answer_query(
        self,
        user_id: str,
        query: str,
        request_text: str | None = None,
        *,
        target_kind: str = "unknown",
        wants_delivery: bool | None = None,
        referent_note_id: int | None = None,
        retrieval_plan: RetrievalPlan | None = None,
        save_fallback: Callable[[], Coroutine[Any, Any, None]] | None = None,
    ) -> None:
        request = request_text or query
        plan = retrieval_plan or self._retrieval_source_selector.select(
            classify_retrieval_intent(
                command_intent="search",
                target_kind=target_kind,
                query=request,
            )
        )
        schedule = self._schedule_query(user_id, request, target_kind=target_kind)
        if schedule is not None:
            return await self._answer_schedule(schedule=schedule, user_id=user_id)
        if plan.intent is RetrievalIntent.SEARCH_REMINDER:
            await self._answer_reminder_search(user_id, request)
            return
        learned_hits, rejected_note_ids = (
            self._learned_search_hits(user_id, request)
            if RetrievalSource.LONG_TERM_MEMORY in plan.sources
            else ([], set())
        )
        delivery_requested = (
            wants_delivery
            if wants_delivery is not None
            else self._wants_media(request)
        )
        implicit_original_request = self._implicit_original_request(request)
        # A typed last-artifact reference already identifies the exact note. The
        # rewrite model cannot improve that lookup and only adds another network
        # round trip before the original media can be sent.
        if referent_note_id is None:
            query = await self._rewrite_search_query(user_id, query, request)
        requested_kinds = self._requested_result_kinds(request)
        if target_kind in {"image", "file", "link", "note"}:
            requested_kinds.add(target_kind)
        # Source selection is a data-access boundary, not just a prompt
        # assembly preference.  A normal note lookup must not silently become
        # a document lookup merely because both are indexed in the same search
        # service.  Cross-source requests deliberately remain unconstrained.
        if plan.intent is RetrievalIntent.SEARCH_NOTE and not requested_kinds:
            requested_kinds.add("note")
        elif plan.intent is RetrievalIntent.DOCUMENT_QUERY:
            # File/image/link artifacts are themselves stored as notes
            # (kind can be "text" too) -- RetrievalSourceSelector already
            # searches NOTES for a document query for exactly this reason
            # (see its own comment in app/retrieval.py), but this kind
            # filter did not apply the same reasoning: whenever
            # classify_retrieval_intent() maps target_kind to
            # DOCUMENT_QUERY, requested_kinds only ever contained that one
            # literal kind (added above from target_kind), silently
            # excluding "note" from the results. Confirmed live
            # 2026-09-03: the model set target_kind="file" for a plain
            # text lookup (an AI classification guess, not a real signal
            # the user wants a file specifically), narrowing
            # requested_kinds to {"file"} alone and filtering out the
            # correct text note before it ever had a chance to rank --
            # the note was excluded outright, not merely outranked.
            if not requested_kinds:
                requested_kinds.update({"file", "image", "link"})
            requested_kinds.add("note")
        if implicit_original_request and requested_kinds & {"image", "file", "link"}:
            delivery_requested = True
        # r163: 「…」 says when it was saved, not what to look for.
        saved = saved_period(request)
        if saved is not None:
            said_in_query = saved_period(query)
            if said_in_query is not None:
                query = without_period(query, said_in_query)
        search_request = SearchRequest(
            query=query,
            target_kinds=sorted(requested_kinds),
            wants_delivery=delivery_requested,
            required_phrases=extract_required_phrases(request),
        )
        # Real 2026-09-02 production case: "…" asked to hand
        # back a specific value from a plain text note. search_request.
        # wants_delivery requires typed media vocabulary or a media-kind
        # referent (has_explicit_delivery_intent / model_delivery in
        # DialoguePolicy.validate() -- neither ever matches a plain text
        # note), so it stayed False here even though retrieval_assessment_
        # prompt's own lenient branch is explicitly documented to also cover
        # notes ("…"). The strict bar then demanded
        # person/time/event grounding for a plain "what's the number"
        # lookup and rejected an exact, already-merged match as no_match.
        # Deliberately decoupled from search_request.wants_delivery: this
        # only relaxes which assessment bar runs below, not whether
        # _send_search_result() (further down) attempts to send an actual
        # file -- that stays gated to real media kinds, since a plain note
        # has nothing to attach.
        assessment_wants_delivery = search_request.wants_delivery or has_transfer_phrasing(
            request
        )
        active_target_kind = (
            search_request.target_kinds[0]
            if len(search_request.target_kinds) == 1
            else target_kind
        )
        direct_referent = False
        if referent_note_id is not None:
            note = self.database.get_note_for_user(referent_note_id, user_id)
            if note is not None and (
                not requested_kinds or (self._result_kind(note) or "note") in requested_kinds
            ):
                hits = [
                    SearchHit(
                        note=note,
                        score=1.0,
                        semantic_score=1.0,
                        lexical_score=1.0,
                        excerpt=str(
                            note.get("original_text") or note.get("extracted_text")
                            or note.get("summary") or ""
                        ),
                        retrieval_sources=("referent",),
                    )
                ]
                direct_referent = True
            else:
                hits = []
        else:
            hits = await self._search_candidates(
                user_id,
                search_request.query,
                target_kinds=set(search_request.target_kinds) or None,
                required_phrases=search_request.required_phrases,
            )
            # A request such as「…」or「…」
            # expresses the desired output type, but imported legacy rows may
            # have an incomplete kind/URL classification.  Retry once without
            # the type predicate, while the database adapter still enforces
            # the same user/tenant scope.  This is a recall fallback, not a
            # cross-user fallback.
            if not hits and set(search_request.target_kinds) & {"file", "image", "link"}:
                LOGGER.info(
                    "search type fallback user=%s query=%r target_kinds=%s",
                    hashlib.sha256(user_id.encode()).hexdigest()[:12],
                    search_request.query,
                    search_request.target_kinds,
                )
                hits = await self._search_candidates(
                    user_id,
                    search_request.query,
                    target_kinds=None,
                    required_phrases=search_request.required_phrases,
                )
            if learned_hits:
                learned_hits = await self._reranked_learned_hits(
                    learned_hits, hits, search_request.query
                )
            if learned_hits:
                learned_by_id = {
                    int(hit.note["id"]): hit for hit in learned_hits
                }
                hits = list(learned_by_id.values()) + [
                    hit
                    for hit in hits
                    if int(hit.note["id"]) not in learned_by_id
                ]
            if rejected_note_ids:
                hits = [
                    hit
                    for hit in hits
                    if int(hit.note["id"]) not in rejected_note_ids
                ]
        shown = self._shown_before(user_id, request)
        if shown:
            hits = [hit for hit in hits if int(hit.note["id"]) not in shown]
        selected_hits = self._select_relevant_search_hits(
            hits,
            type_constrained=bool(requested_kinds),
        )
        if saved is not None and selected_hits:
            # r163: what was saved then goes first; the rest stays after it.
            selected_hits = saved_first(selected_hits, saved)
        LOGGER.info(
            "search user=%s query=%r candidates=%s selected=%s",
            hashlib.sha256(user_id.encode()).hexdigest()[:12],
            query,
            [
                (
                    int(hit.note["id"]),
                    round(float(hit.score), 4),
                    None if hit.rerank_score is None else round(float(hit.rerank_score), 4),
                )
                for hit in hits[:8]
            ],
            [int(hit.note["id"]) for hit in selected_hits[:5]],
        )
        if not selected_hits and shown:
            await self._respond(
                user_id,
                f"除了剛剛找到的，沒有其他符合「{query}」的了。",
                intent="search",
                action_status="unavailable",
            )
            return None
        if not selected_hits:
            return await self._answer_nothing_selected(
                active_target_kind=active_target_kind, hits=hits, plan=plan, query=query,
                request=request, request_text=request_text, requested_kinds=requested_kinds,
                save_fallback=save_fallback, search_request=search_request, target_kind=target_kind,
                user_id=user_id
            )

        candidate_context = self._assemble_retrieval_context(
            user_id,
            selected_hits,
            plan,
            request,
        )
        accepted_hits = selected_hits
        assessment_status = "supported"
        assessment_reason = "legacy deterministic gate"
        exact_hits = [
            hit for hit in selected_hits if float(getattr(hit, "exact_score", 0.0)) >= 1.0
        ]
        local_fast_path = (
            len(selected_hits) == 1
            and self._is_strong_local_hit(selected_hits[0])
        ) or self._is_dominant_local_winner(selected_hits)
        if search_request.wants_delivery and len(exact_hits) > 1:
            disambiguation_hits = self._filter_disambiguation_candidates(exact_hits)[
                :DISAMBIGUATION_CANDIDATE_LIMIT
            ]
            if len(disambiguation_hits) > 1:
                self._set_active_search(
                    user_id,
                    request=request,
                    query=search_request.query,
                    target_kind=active_target_kind,
                    wants_delivery=True,
                    status="ambiguous",
                    candidate_note_ids=[
                        int(hit.note["id"]) for hit in disambiguation_hits
                    ],
                    reason="多項資料符合目前條件",
                )
                await self._respond(
                    user_id,
                    self._disambiguation_reply(disambiguation_hits),
                    intent="search",
                    action_status="clarifying",
                    card=await self._choices_card(disambiguation_hits, user_id),
                )
                return
            # The rerank-score filter above narrowed multiple candidates
            # down to a single plausible one -- the "len(exact_hits) > 1"
            # guard only checked the count *before* filtering, so a real
            # 2026-08-18 production case ("…") still asked the
            # user to pick from a list containing exactly one item. Once
            # filtering leaves a single winner it is no longer ambiguous;
            # treat it the same as if exact_hits had only ever had one hit.
            exact_hits = disambiguation_hits
        if direct_referent:
            assessment_reason = "validated dialogue reference"
        elif exact_hits:
            accepted_hits = exact_hits
            assessment_reason = "all explicit user features matched stored text"
        elif local_fast_path:
            accepted_hits = [selected_hits[0]]
            assessment_reason = (
                "local exact/fuzzy fast path"
                if len(selected_hits) == 1
                and self._is_strong_local_hit(selected_hits[0])
                else "dominant_local_winner_override"
            )
        elif hasattr(self.gemini, "assess_retrieval"):
            try:
                assessment = await self.gemini.assess_retrieval(
                    request_text or query,
                    candidate_context,
                    wants_delivery=assessment_wants_delivery,
                )
            except Exception as error:
                LOGGER.exception("Retrieval assessment failed")
                accepted_hits = self._deterministic_retrieval_fallback(selected_hits)
                assessment_status = "supported" if accepted_hits else "review_unavailable"
                assessment_reason = (
                    "evidence_review_error:"
                    f"{type(error).__name__}:{' '.join(str(error).split())[:800]};"
                    f"local_gate={'accepted' if accepted_hits else 'insufficient'}"
                )
            else:
                assessment_status = assessment.status
                assessment_reason = assessment.reason
                allowed_ids = {
                    int(note_id) for note_id in assessment.matching_note_ids
                }
                accepted_hits = [
                    hit
                    for hit in selected_hits
                    if int(hit.note["id"]) in allowed_ids
                ]
                if assessment.status != "supported":
                    accepted_hits = []

        if (
            not accepted_hits
            and search_request.wants_delivery
            and assessment_status in {"no_match", "insufficient"}
        ):
            override_hits = self._strong_local_media_hits(request, selected_hits)
            # Several strong candidates only become a menu the user picks
            # from; a single one keeps the remote verdict, because sending
            # it would act on the one thing the review exists to catch -- a
            # confident rerank on a near miss (a black-and-white cat for
            # 「…」, see test_answerability).
            if len(override_hits) >= 2:
                LOGGER.info(
                    "local rerank overrides remote %s user=%s note_ids=%s",
                    assessment_status,
                    hashlib.sha256(user_id.encode()).hexdigest()[:12],
                    [int(hit.note["id"]) for hit in override_hits],
                )
                assessment_reason = (
                    f"local_rerank_override({assessment_status}):{assessment_reason}"
                )
                selected_hits = override_hits
                assessment_status = "ambiguous"
        if not accepted_hits:
            # Retrieval already found more than one candidate that cleared the
            # relevance floor, but neither the local gate nor the remote
            # evidence review could confidently pick a single winner. That is
            # a genuinely ambiguous request, not a missing-data one; asking
            # which candidate the user meant (or whether they want both) is
            # more useful than reporting nothing was found — but only when
            # the remote review actually left the door open to that reading.
            # A same-night 2026-08-17 production case queried "…"
            # (a hackathon) and _select_relevant_search_hits's loose,
            # per-field floor (lexical/semantic score on an unrelated but
            # partially-overlapping generic word) let four completely
            # unrelated school forms through with a near-zero rerank_score
            # each; assess_retrieval correctly returned status="no_match"
            # (its explicit "none of these answer the question" verdict),
            # but this branch used to fire unconditionally on candidate
            # count alone and presented those four irrelevant notes as a
            # disambiguation menu anyway. "no_match"/"insufficient" mean the
            # assessor rejected every candidate outright — that is a
            # missing-data situation and belongs in the "not found" reply
            # below, not a request to pick among documents already
            # confirmed irrelevant. "ambiguous"/"conflicted" (multiple
            # plausible matches) and the local "review_unavailable" fallback
            # (remote review down, no live evidence either way) keep the
            # existing disambiguation behaviour.
            if (
                search_request.wants_delivery
                and len(selected_hits) >= 2
                and assessment_status not in {"no_match", "insufficient"}
            ):
                standout = self._reranker_standout(selected_hits)
                disambiguation_hits = (
                    [standout]
                    if standout is not None
                    else self._filter_disambiguation_candidates(selected_hits)[
                        :DISAMBIGUATION_CANDIDATE_LIMIT
                    ]
                )
                if len(disambiguation_hits) > 1:
                    self._set_active_search(
                        user_id,
                        request=request,
                        query=search_request.query,
                        target_kind=active_target_kind,
                        wants_delivery=True,
                        status="ambiguous",
                        candidate_note_ids=[
                            int(hit.note["id"]) for hit in disambiguation_hits
                        ],
                        reason="多項資料符合但無法確定唯一結果",
                    )
                    self._record_retrieval(
                        user_id,
                        request,
                        query,
                        assessment_status,
                        "多項資料符合但無法確定唯一結果",
                        hits,
                        [],
                        sources=plan.sources,
                    )
                    await self._respond(
                        user_id,
                        self._disambiguation_reply(disambiguation_hits),
                        intent="search",
                        action_status="clarifying",
                        card=await self._choices_card(disambiguation_hits, user_id),
                    )
                    return
                # Same fix as the exact_hits branch above: the rerank-score
                # filter narrowed this down to a single plausible candidate,
                # so it is no longer ambiguous -- accept it and fall through
                # to the normal single-result delivery below instead of
                # asking the user to pick from a list of one.
                accepted_hits = disambiguation_hits
                if standout is not None:
                    LOGGER.info(
                        "reranker standout user=%s note_id=%s status=%s",
                        hashlib.sha256(user_id.encode()).hexdigest()[:12],
                        int(standout.note["id"]),
                        assessment_status,
                    )
                    assessment_reason = (
                        f"reranker_standout({assessment_status}):{assessment_reason}"
                    )
                    # The reranker, not the remote review, picked it: send it
                    # the way the local fast path does rather than asking the
                    # answer model to cite it again, which it may not do.
                    local_fast_path = True
        if not accepted_hits:
            return await self._answer_nothing_accepted(
                active_target_kind=active_target_kind, assessment_reason=assessment_reason,
                assessment_status=assessment_status, hits=hits, plan=plan, query=query,
                request=request, request_text=request_text, save_fallback=save_fallback,
                search_request=search_request, selected_hits=selected_hits, target_kind=target_kind,
                user_id=user_id
            )

        # A natural historical-reference request such as「…」
        # does not always contain the literal words「…」.  Once retrieval
        # and evidence review identify exactly one binary/link artifact, return
        # that original artifact instead of making the user repeat the request.
        deliver_original = search_request.wants_delivery
        # r113: 「…」 asks for the thing itself, whatever the intent model
        # decided about delivery: once exactly one photo, file or link is
        # accepted, send it (the evaluation found 「…」 answered
        # with a description of the photo). It is still sent only when the
        # answer step also cites it -- the two-model check stays.
        if (
            not deliver_original
            and len(accepted_hits) == 1
            and self._result_kind(accepted_hits[0].note) in {"image", "file", "link"}
            and (
                implicit_original_request
                or has_transfer_phrasing(request)
                # r180: 「…」 asks for the link itself; it was
                # answered with the bare address, not its card.
                or (
                    asks_for_kept_thing(request)
                    and self._result_kind(accepted_hits[0].note)
                    in self._requested_result_kinds(request)
                )
            )
        ):
            deliver_original = True

        if (
            deliver_original
            and (direct_referent or local_fast_path)
            and any(self._result_kind(hit.note) is not None for hit in accepted_hits)
        ):
            # A typed dialogue reference already identifies one exact
            # artifact. Gated on an actually-attachable hit existing:
            # this generic placeholder assumes the real reply is the file
            # delivery that follows, so when nothing here is attachable
            # (e.g. a plain text note with model_delivery wrongly
            # requesting delivery), skip straight to the deterministic
            # summary below instead of leaving cleaned_answer as this
            # unhelpfully vague placeholder for the delivery-failure
            # fallback further down to inherit.
            grounded_hits = accepted_hits
            generated = "已找到原始內容。"
        elif local_fast_path:
            grounded_hits = accepted_hits
            generated = self._grounded_search_excerpt(accepted_hits[0])
        else:
            context = self._assemble_retrieval_context(
                user_id,
                accepted_hits,
                plan,
                request,
            )
            try:
                decision = await self.gemini.answer_search(request_text or query, context)
            except Exception as error:
                LOGGER.exception("Search answer generation failed")
                assessment_reason = (
                    f"{assessment_reason};answer_generation_error:"
                    f"{type(error).__name__}:{' '.join(str(error).split())[:500]}"
                )
                grounded_hits = accepted_hits[:1]
                generated = self._grounded_search_excerpt(grounded_hits[0])
            else:
                approved_ids = {int(hit.note["id"]) for hit in accepted_hits}
                generated_ids = {
                    int(note_id)
                    for note_id in decision.matching_note_ids
                    if int(note_id) in approved_ids
                }
                grounded_hits = [
                    hit for hit in accepted_hits if int(hit.note["id"]) in generated_ids
                ]
                generated = self._cap_answer_length(self._clean_user_answer(decision.answer))
        exact_accepted = [
            hit
            for hit in accepted_hits
            if float(getattr(hit, "exact_score", 0.0)) >= 1.0
        ]
        if exact_accepted and (
            not grounded_hits
            or not generated
            or self._answer_reports_no_match(generated)
        ):
            grounded_hits = exact_accepted
            summaries = [
                self._grounded_search_excerpt(hit)
                for hit in exact_accepted[:3]
            ]
            generated = "\n".join(summary for summary in summaries if summary)
            if not generated:
                generated = "找到符合你描述的內容。"
        if grounded_hits and not self._answer_values_supported(generated, grounded_hits):
            assessment_reason += ";answer_values_not_in_cited_evidence"
            generated = self._grounded_search_excerpt(grounded_hits[0], raw_only=True)
            if not self._answer_values_supported(generated, grounded_hits):
                generated = ""
        if not grounded_hits or not generated or self._answer_reports_no_match(generated):
            return await self._answer_ungrounded(
                accepted_hits=accepted_hits, active_target_kind=active_target_kind, hits=hits,
                plan=plan, query=query, request=request, request_text=request_text,
                save_fallback=save_fallback, search_request=search_request, user_id=user_id
            )

        # r177: the notes' own figures (checked above) are not turned into times.
        cleaned_answer = validate_user_response(generated, clocks=False)
        previous_active_search = self._active_search(user_id)
        if previous_active_search is not None and len(grounded_hits) == 1:
            self._learn_successful_search_refinement(
                user_id,
                previous_active_search,
                request,
                int(grounded_hits[0].note["id"]),
            )
        self._clear_active_search(user_id)
        self._record_retrieval(
            user_id,
            request,
            query,
            "supported",
            assessment_reason,
            hits,
            grounded_hits,
            sources=plan.sources,
        )
        if grounded_hits and hasattr(self.database, "set_conversation_context"):
            self.database.set_conversation_context(
                user_id,
                self._sender_scoped_key("last_search"),
                {
                    "note_ids": [int(hit.note["id"]) for hit in grounded_hits[:5]],
                    "query": query,
                },
            )
        if len(grounded_hits) == 1:
            self._remember_artifact(
                user_id,
                int(grounded_hits[0].note["id"]),
                self._result_kind(grounded_hits[0].note) or "note",
                query=query,
            )
        if deliver_original:
            return await self._deliver_found_originals(
                cleaned_answer=cleaned_answer, grounded_hits=grounded_hits, query=query,
                request_text=request_text, user_id=user_id
            )
        await self._respond(
            user_id,
            cleaned_answer,
            intent="search",
            action_status="completed",
            card=self._found_card(grounded_hits, cleaned_answer),
            clocks=False,
        )

    async def _answer_schedule(self, *, schedule, user_id) -> None:
        """「…」: the day's plans, or that there are none."""

        label, reminders = schedule
        if reminders:
            lines = [f"{label}的安排："]
            lines.extend(
                self._format_schedule_item(item)
                for item in reminders
            )
            response = "\n".join(lines)
        else:
            response = f"{label}目前沒有已保存的安排或提醒。"
        await self._respond(
            user_id,
            response,
            intent="list_schedule",
            action_status="completed",
            card=self._reminder_list_card(
                reminders, title=f"{label}的安排", empty=f"{label}目前沒有已保存的安排或提醒"
            ),
        )
        return

    async def _answer_nothing_selected(
        self, *, active_target_kind, hits, plan, query, request, request_text, requested_kinds,
        save_fallback, search_request, target_kind, user_id
    ) -> None:
        """The search selected nothing: something said earlier in the chat, a saved
        note instead of 「…」 for a plain statement, or the not-found reply."""

        conversation_hits = self._conversation_history_hits(
            user_id,
            request,
            requested_kinds=requested_kinds,
        )
        if conversation_hits and await self._answer_conversation_history(
            user_id,
            request,
            conversation_hits,
            wants_delivery=search_request.wants_delivery,
            requested_kinds=requested_kinds,
        ):
            return
        self._set_active_search(
            user_id,
            request=request,
            query=search_request.query,
            target_kind=active_target_kind,
            wants_delivery=search_request.wants_delivery,
            status="awaiting_refinement",
            candidate_note_ids=[int(hit.note["id"]) for hit in hits[:12]],
            reason="沒有候選通過最低檢索門檻",
        )
        self._record_retrieval(
            user_id,
            request,
            query,
            "no_match",
            "沒有候選通過最低檢索門檻",
            hits,
            [],
            sources=plan.sources,
        )
        if await self._save_instead_of_reporting_nothing(
            user_id, request_text or query, save_fallback
        ):
            return
        # query (not request_text) is what was actually searched -- it
        # already reflects any continuation merge from a prior turn
        # (e.g. the model combining "1234A5678" from one message with
        # "…" from a reply to its own follow-up
        # question into one query). A real 2026-09-12 production case
        # showed this passing request_text instead: the explanation was
        # built from the bare current message alone, so nothing in the
        # reply reflected that the two messages had been understood
        # together, and the user could not tell the reply had been
        # merged at all. Same reasoning applies at every other
        # _unavailable_reply() call site in this function.
        await self._respond(
            user_id,
            await self._unavailable_reply(
                user_id,
                query or request_text,
                "沒有任何已保存資料通過相關性門檻",
                kind=target_kind,
            ),
            intent="search",
            action_status="unavailable",
        )
        return

    async def _answer_nothing_accepted(
        self, *, active_target_kind, assessment_reason, assessment_status, hits, plan, query,
        request, request_text, save_fallback, search_request, selected_hits, target_kind, user_id
    ) -> None:
        """Candidates were found but the evidence review accepted none of them."""

        self._set_active_search(
            user_id,
            request=request,
            query=search_request.query,
            target_kind=active_target_kind,
            wants_delivery=search_request.wants_delivery,
            status=(
                "temporarily_unavailable"
                if assessment_status == "review_unavailable"
                else "awaiting_refinement"
            ),
            candidate_note_ids=[int(hit.note["id"]) for hit in selected_hits[:12]],
            reason=assessment_reason or "候選資料不足以回答",
        )
        self._record_retrieval(
            user_id,
            request,
            query,
            assessment_status,
            assessment_reason or "候選資料不足以回答",
            hits,
            [],
            sources=plan.sources,
        )
        if assessment_status != "review_unavailable" and (
            await self._save_instead_of_reporting_nothing(
                user_id, request_text or query, save_fallback
            )
        ):
            return
        unavailable = (
            "暫時無法確認找到的內容是否正確，為了避免傳錯，這次先不傳。\n"
            "請稍後再試一次。"
            if assessment_status == "review_unavailable"
            else await self._unavailable_reply(
                user_id,
                query or request_text,
                assessment_reason or "候選資料不足以回答",
                kind=target_kind,
            )
        )
        await self._respond(
            user_id,
            unavailable,
            intent="search",
            action_status="unavailable",
        )
        return

    async def _answer_ungrounded(
        self, *, accepted_hits, active_target_kind, hits, plan, query, request, request_text,
        save_fallback, search_request, user_id
    ) -> None:
        """The answer model cited none of the accepted evidence, or said nothing matched."""

        self._set_active_search(
            user_id,
            request=request,
            query=search_request.query,
            target_kind=active_target_kind,
            wants_delivery=search_request.wants_delivery,
            status="awaiting_refinement",
            candidate_note_ids=[int(hit.note["id"]) for hit in accepted_hits[:12]],
            reason="回答模型沒有引用任何已核准證據",
        )
        self._record_retrieval(
            user_id,
            request,
            query,
            "insufficient",
            "回答模型沒有引用任何已核准證據",
            hits,
            [],
            sources=plan.sources,
        )
        if await self._save_instead_of_reporting_nothing(
            user_id, request_text or query, save_fallback
        ):
            return
        # r118: the review approved these, the answer step did not
        # confirm them. Nothing is answered or sent on one model's word
        # (the two-model check stands), but the user is shown what the
        # review found and picks it -- instead of 「…」 for a note
        # that is there (evaluation questions 40 and 48, the 證件編號 case).
        unconfirmed = accepted_hits[:DISAMBIGUATION_CANDIDATE_LIMIT]
        self._set_active_search(
            user_id,
            request=request,
            query=search_request.query,
            target_kind=active_target_kind,
            wants_delivery=search_request.wants_delivery,
            status="ambiguous",
            candidate_note_ids=[int(hit.note["id"]) for hit in unconfirmed],
            reason="回答模型沒有引用已核准證據，請使用者確認",
        )
        await self._respond(
            user_id,
            self._unconfirmed_reply(unconfirmed),
            intent="search",
            action_status="clarifying",
            card=await self._choices_card(
                unconfirmed,
                user_id,
                title=(
                    "不太確定，是這筆嗎？"
                    if len(unconfirmed) == 1
                    else "不太確定，可能是這幾筆"
                ),
            ),
        )
        return

    async def _deliver_found_originals(
        self, *, cleaned_answer, grounded_hits, query, request_text, user_id
    ) -> None:
        """The user asked for the original: the photo, file or link itself."""

        delivery_status, delivery_reply = await self._send_search_result(
            user_id,
            grounded_hits,
            cleaned_answer,
            request_text or query,
            direct_delivery=False,
        )
        if delivery_status == "sent":
            self._record_assistant_response(
                user_id,
                delivery_reply,
                intent="search",
                action_status="completed",
            )
            return
        # Two different failures land here and must not be conflated.
        # (1) None of grounded_hits is even a file/image/link-kind note
        # to begin with (_result_kind() is None for a plain text note)
        # -- there was never anything to attach, so the text answer
        # already sitting in cleaned_answer IS the correct response.
        # Confirmed live 2026-09-03: the model's own target_kind guess
        # ("image") for a plain text value drove model_delivery to
        # request delivery on its own, bypassing every text-vs-media
        # signal already checked upstream, and the user got a dead-end
        # "found it but can't send it" instead of the answer already
        # computed right here. (2) A hit genuinely IS file/image/link
        # kind but delivery still failed (missing telegram_file_id, a
        # storage error) -- here the user explicitly asked for that
        # exact original artifact, so silently substituting a text
        # description would misrepresent the request as satisfied;
        # test_explicit_delivery_reports_missing_original_instead_of_
        # text_success locks in that this case must keep reporting the
        # original as unavailable, not paper over it with prose.
        if not any(
            self._result_kind(hit.note) is not None for hit in grounded_hits
        ):
            await self._respond(
                user_id,
                cleaned_answer,
                intent="search",
                action_status="completed",
                card=self._found_card(grounded_hits, cleaned_answer),
            )
            return
        await self._respond(
            user_id,
            delivery_reply,
            intent="search",
            action_status="failed",
        )
        return

    def _learned_search_hits(
        self,
        user_id: str,
        request: str,
    ) -> tuple[list[SearchHit], set[int]]:
        if not hasattr(self.database, "find_learned_memories"):
            return [], set()
        memories = self.database.find_learned_memories(user_id, request, limit=12)
        hits: list[SearchHit] = []
        rejected_note_ids: set[int] = set()
        for memory in memories:
            note_id = memory.get("target_note_id")
            if note_id is None:
                continue
            note_id = int(note_id)
            kind = str(memory.get("kind") or "")
            rejected = int(memory.get("rejection_count") or 0)
            reinforced = int(memory.get("reinforcement_count") or 0)
            if kind == "artifact_feedback" and rejected >= reinforced:
                rejected_note_ids.add(note_id)
                continue
            if kind not in {"alias", "artifact_feedback"}:
                continue
            # r173: only a phrase that is what the user asked for, not a piece of it.
            if not learned_phrase_covers(str(memory.get("memory_key") or ""), request):
                continue
            note = self.database.get_note_for_user(note_id, user_id)
            if note is None:
                continue
            hits.append(
                SearchHit(
                    note=note,
                    score=1.0,
                    semantic_score=1.0,
                    lexical_score=1.0,
                    excerpt=str(note.get("summary") or ""),
                    retrieval_sources=("learned_memory",),
                    exact_score=1.0,
                    matched_phrases=(str(memory.get("memory_key") or ""),),
                )
            )
            if hasattr(self.database, "mark_learned_memory_used"):
                self.database.mark_learned_memory_used(
                    user_id,
                    int(memory["id"]),
                )
        return hits, rejected_note_ids

    async def _reranked_learned_hits(
        self,
        learned_hits: list[SearchHit],
        ranked_hits: list[Any],
        query: str,
    ) -> list[SearchHit]:
        """r184: the learned shortcuts the reranker does not clearly reject.

        A shortcut note already among the reranked candidates keeps that
        score; the others are reranked here, against the same query. With no
        reranker, or when it fails, every shortcut stays (as before r184)."""

        scores = {
            int(hit.note["id"]): float(hit.rerank_score)
            for hit in ranked_hits
            if getattr(hit, "rerank_score", None) is not None
        }
        missing = [hit for hit in learned_hits if int(hit.note["id"]) not in scores]
        if missing and hasattr(self.gemini, "rerank"):
            try:
                ranked = await self.gemini.rerank(
                    query, [SearchService._rerank_passage(hit) for hit in missing]
                )
            except Exception:
                LOGGER.warning("Learned shortcut rerank failed", exc_info=True)
                ranked = []
            for item in ranked or []:
                if 0 <= item.index < len(missing):
                    scores[int(missing[item.index].note["id"])] = float(item.score)
        learned_ids = {int(hit.note["id"]) for hit in learned_hits}
        best_other = max(
            (score for note_id, score in scores.items() if note_id not in learned_ids),
            default=0.0,
        )
        kept: list[SearchHit] = []
        for hit in learned_hits:
            note_id = int(hit.note["id"])
            score = scores.get(note_id)
            if score is None:
                kept.append(hit)
                continue
            hit.rerank_score = score
            if (
                score >= DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR
                or score * RERANKER_STANDOUT_RATIO >= best_other
            ):
                kept.append(hit)
            else:
                LOGGER.info(
                    "learned shortcut dropped note=%s rerank=%.4f best_other=%.4f",
                    note_id,
                    score,
                    best_other,
                )
        return kept

    def _learn_successful_search_refinement(
        self,
        user_id: str,
        active_search: dict[str, Any],
        refinement: str,
        note_id: int,
    ) -> None:
        """Learn only from a failed/ambiguous search that later resolves uniquely."""

        if not hasattr(self.database, "upsert_learned_memory"):
            return
        original_query = str(
            active_search.get("query") or active_search.get("request") or ""
        ).strip()
        evidence = " ".join(part for part in (original_query, refinement.strip()) if part)
        if not original_query or not evidence:
            return
        # r173: only when the found note is what the first request was after --
        # the message after a failed search may be a new one: 「…」,
        # then 「…」 found one note, and the first was learned as it.
        note = self.database.get_note_for_user(note_id, user_id)
        asked = content_words(original_query)
        if note is None or not asked or not (
            asked in content_words(refinement) or lexical_score(original_query, note) >= 0.5
        ):
            return
        try:
            self.database.upsert_learned_memory(
                user_id,
                kind="alias",
                key=original_query,
                value=evidence,
                evidence_text=evidence,
                target_note_id=note_id,
                confidence=0.9,
                source_message_id=self._source_message_id,
            )
        except Exception:
            LOGGER.exception("Could not learn successful search refinement")

    async def _search_candidates(
        self,
        user_id: str,
        query: str,
        *,
        target_kinds: set[str] | None,
        required_phrases: list[str],
    ) -> list[Any]:
        """Run a scoped search while keeping compatibility with test adapters.

        The production SearchService always receives the user id and therefore
        keeps tenant isolation.  The TypeError fallbacks only support older
        in-process adapters that predate the optional search arguments.
        """

        query = self._with_personal_words(user_id, query)  # r144: 「…」
        try:
            hits = await self.search.search(
                user_id,
                query,
                target_kinds=target_kinds,
                required_phrases=required_phrases,
            )
        except TypeError as error:
            if not any(
                name in str(error) for name in ("target_kinds", "required_phrases")
            ):
                raise
            try:
                hits = await self.search.search(
                    user_id,
                    query,
                    target_kinds=target_kinds,
                )
            except TypeError as fallback_error:
                if "target_kinds" not in str(fallback_error):
                    raise
                hits = await self.search.search(user_id, query)
        self._schedule_shadow_search(
            user_id,
            query,
            target_kinds=target_kinds,
            required_phrases=required_phrases,
            primary_hits=hits,
        )
        return hits

    def _schedule_shadow_search(
        self,
        user_id: str,
        query: str,
        *,
        target_kinds: set[str] | None,
        required_phrases: list[str],
        primary_hits: list[Any],
    ) -> None:
        if self.shadow_search is None:
            return
        sample_percent = int(getattr(self.settings, "embedding_shadow_percent", 0))
        if sample_percent <= 0 or secrets.randbelow(100) >= sample_percent:
            return
        task = asyncio.create_task(
            self._run_shadow_search(
                user_id,
                query,
                target_kinds=target_kinds,
                required_phrases=required_phrases,
                primary_hits=primary_hits,
                sample_percent=sample_percent,
            ),
            name="embedding-shadow-search",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _run_shadow_search(
        self,
        user_id: str,
        query: str,
        *,
        target_kinds: set[str] | None,
        required_phrases: list[str],
        primary_hits: list[Any],
        sample_percent: int,
    ) -> None:
        if self.shadow_search is None:
            return
        query_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        started = time.perf_counter()
        try:
            async with self._shadow_search_semaphore:
                shadow_hits = await self.shadow_search.search(
                    user_id,
                    query,
                    target_kinds=target_kinds,
                    required_phrases=required_phrases,
                )
            latency_ms = (time.perf_counter() - started) * 1000
            LOGGER.info(
                "Embedding shadow search sample=%s%% query_hash=%s latency_ms=%.1f "
                "primary_ids=%s shadow_ids=%s",
                sample_percent,
                query_hash,
                latency_ms,
                [int(hit.note["id"]) for hit in primary_hits[:5]],
                [int(hit.note["id"]) for hit in shadow_hits[:5]],
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.warning(
                "Embedding shadow search failed sample=%s%% query_hash=%s",
                sample_percent,
                query_hash,
                exc_info=True,
            )

    @staticmethod
    def _search_rewrite_needed(request: str) -> bool:
        """Whether a search request needs the remote rewrite model at all.

        Concrete searches such as「…」already contain the useful
        terms; rewriting them adds a remote round trip and can remove the
        exact brand/filename token. Only conversational references, transfer
        phrasing (r73) or too little searchable content need a rewrite."""

        compact = re.sub(r"\s+", "", request)
        concrete_query = clean_search_query(request).strip()
        return not (
            compact
            and not any(marker in compact for marker in _SEARCH_REWRITE_MARKERS)
            and not has_transfer_phrasing(compact)
            and len(re.sub(r"[^0-9A-Za-z\u3400-\u9fff]", "", concrete_query)) >= 3
        )

    def _shown_before(self, user_id: str, request: str) -> set[int]:
        """r157: the notes the last search showed, when this one asks for
        others (_MORE_RE)."""

        if not _MORE_RE.search(re.sub(r"\s+", "", request or "")):
            return set()
        if not hasattr(self.database, "get_conversation_context"):
            return set()
        state = self.database.get_conversation_context(
            user_id, self._sender_scoped_key("last_search"), max_age_minutes=SHOWN_MINUTES
        )
        return {int(item) for item in (state or {}).get("note_ids") or []}

    async def _rewrite_search_query(
        self,
        user_id: str,
        query: str,
        request: str,
    ) -> str:
        if not hasattr(self.gemini, "rewrite_search_query"):
            return query
        if not self._search_rewrite_needed(request):
            return query
        compact = re.sub(r"\s+", "", request)
        has_reference_marker = any(
            marker in compact for marker in _SEARCH_REWRITE_MARKERS
        )
        if not has_reference_marker and has_transfer_phrasing(compact):
            # r98: with no reference to resolve, the rewrite only has to
            # drop the transfer wording (see below) -- done here, 2.5s
            # faster; anything the local strip is unsure of still goes out.
            stripped = self._strip_transfer_phrasing(request)
            if stripped:
                return stripped
        # r13 already established that generic operational words mixed into
        # a sentence dilute the real keyword's retrieval weight, e.g. a
        # trailing transfer verb alongside the real topic.
        # clean_search_query() only strips a leading search-command prefix,
        # not a trailing transfer verb, so a request naming a topic and
        # then asking to send it reaches here unchanged and, having no
        # pronoun/vague marker below, used to skip the rewrite entirely --
        # confirmed live 2026-09-03: the underlying search then ran on that
        # verb-diluted text and never retrieved the correct note as a
        # candidate at all (candidates were unrelated notes instead), while
        # the identical bare topic alone has repeatedly matched it
        # correctly. Transfer phrasing warrants the same rewrite treatment
        # as the existing markers, not just pronouns/vague references. (The
        # decision itself lives in _search_rewrite_needed() above.)
        # rewrite_search_prompt() explicitly tells the model to combine the
        # current message with recent conversation -- exactly what a
        # genuine pronoun ("\u90a3\u500b\u50b3\u7d66\u6211") needs to resolve what "that" is.
        # A transfer-phrasing-only trigger has no such gap to fill: the
        # message already names its own complete subject and only needs
        # the operational verb stripped. Confirmed live 2026-09-03, right
        # after the fix above started reliably triggering this rewrite:
        # during a single fast-moving test session with many unrelated
        # topics in recent history, the model followed its own "combine
        # with recent conversation" instruction too literally and merged
        # an unrelated earlier question into the rewritten query (a lunch
        # photo question bled into a reference-number query), diluting it
        # worse than the original verb ever did. Withhold conversation
        # context when there is nothing in the current message that
        # actually needs it.
        refers_back = any(marker in compact for marker in _REFERENCE_MARKERS)
        # r184: what "that" points to is in the last few turns; the long-term
        # memories (learned shortcuts, reminder habits) are not, and the model
        # merged them into the query.
        context = (
            self._conversation_context_text(
                user_id,
                include_memories=False,
                max_turns=REWRITE_CONTEXT_TURNS,
            )
            if refers_back
            else ""
        )
        try:
            rewritten = await self.gemini.rewrite_search_query(request, context)
        except Exception:
            LOGGER.exception("Search query rewrite failed")
            return query
        return rewritten.query.strip() or query

    @staticmethod
    def _strip_transfer_phrasing(request: str) -> str:
        """The search subject once 「…」-style wording is removed (r98).

        「…」→「…」,「…」→「…」.
        Returns "" -- keep asking the rewrite model -- when no such wording
        frames the request, a demonstrative still needs the conversation,
        or too little is left."""

        text = re.sub(r"\s+", " ", request).strip()
        lead = _TRANSFER_LEAD_RE.match(text)
        if lead is not None:
            text = text[lead.end() :]
        else:
            tail = _TRANSFER_TAIL_RE.search(text)
            if tail is None:
                return ""
            text = _TRANSFER_OBJECT_LEAD_RE.sub("", text[: tail.start()], count=1)
        text = clean_search_query(text).strip(" ，,。.!！?？:：的")
        if (
            _DEMONSTRATIVE_RE.search(text)
            or has_transfer_phrasing(text)
            or len(re.sub(r"[^0-9A-Za-z\u3400-\u9fff]", "", text)) < 2
        ):
            return ""
        return text

    @staticmethod
    def _is_strong_local_hit(hit: Any) -> bool:
        if any(
            float(getattr(hit, field, 0.0)) > 0.0
            for field in ("stale_penalty", "conflict_penalty", "superseded_penalty")
        ):
            return False
        exact = float(getattr(hit, "exact_score", 0.0))
        return exact >= 1.0

    @staticmethod
    def _is_dominant_local_winner(hits: list[Any]) -> bool:
        """A ranked top hit so far ahead of the field that a single remote
        opinion should not be the only thing standing between it and the
        user. This is deliberately conservative: it requires no
        freshness/conflict/supersession penalty, a meaningful absolute
        `final_score` (not just relative dominance over weak candidates),
        the winner's own absolute relevance signal — rerank score, or
        lexical/semantic score when reranking did not run — clearing its own
        floor (final_score's relevance component is normalized against the
        other candidates in the same batch, so "highest of a weak field"
        alone is not evidence the winner actually matches the query), and,
        when a runner-up exists, a wide score gap over it.
        """
        if not hits:
            return False
        top = hits[0]
        if any(
            float(getattr(top, field, 0.0)) > 0.0
            for field in ("stale_penalty", "conflict_penalty", "superseded_penalty")
        ):
            return False
        top_score = getattr(top, "final_score", None)
        if top_score is None or top_score < DOMINANT_WINNER_SCORE_FLOOR:
            return False
        rerank_score = getattr(top, "rerank_score", None)
        if rerank_score is not None:
            if rerank_score < DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR:
                return False
        elif (
            float(getattr(top, "lexical_score", 0.0)) < DOMINANT_WINNER_ABSOLUTE_LEXICAL_FLOOR
            and float(getattr(top, "semantic_score", 0.0))
            < DOMINANT_WINNER_ABSOLUTE_SEMANTIC_FLOOR
        ):
            return False
        if len(hits) == 1:
            return True
        runner_up = hits[1]
        runner_up_rerank_score = getattr(runner_up, "rerank_score", None)
        if rerank_score is not None and runner_up_rerank_score is not None:
            # search.py's _apply_post_rerank_ranking only min-max normalizes
            # final_score's relevance component across the batch when a hit
            # actually has a rerank_score; when it doesn't, that component
            # falls back to a clamped hit.score instead, which isn't
            # batch-relative in the same way. So only this branch (both
            # winner and runner-up were actually reranked) needs the raw
            # rerank score for the margin check: with a small retained batch
            # (common here), a near coin-flip on the raw score — e.g. 0.51
            # vs 0.50 — used to get mapped to final_score≈1.0 vs ≈0.0 by
            # that normalization, making an effectively tied margin look
            # wide and skipping remote evidence review on weak evidence.
            # This is the same batch-relative-normalization bug r10 fixed
            # for the absolute floor check above, recurring here on the
            # margin check via a small-batch runner-up (r29).
            return float(rerank_score) >= DOMINANT_WINNER_RUNNER_UP_RATIO * max(
                float(runner_up_rerank_score), 0.01
            )
        runner_up_score = getattr(runner_up, "final_score", None) or 0.0
        return top_score >= DOMINANT_WINNER_RUNNER_UP_RATIO * max(runner_up_score, 0.01)

    @staticmethod
    def _filter_disambiguation_candidates(hits: list[Any]) -> list[Any]:
        """Narrow a disambiguation candidate list down to hits that are
        plausibly what the user meant, not just whatever individually
        cleared _select_relevant_search_hits's loose per-field floor.

        A real 2026-08-18 case: "…" surfaced five
        candidates in the disambiguation menu — two genuine booking
        screenshots (rerank_score 0.99/0.99) alongside an airplane-window
        scenery photo (0.51), a cat photo (0.13), and a boat photo (0.05).
        The reranker had already scored the two real matches far ahead of
        the rest; the menu just never consulted that signal and dumped
        every candidate that individually cleared the loose floor.
        Reuses DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR — the same absolute
        bar _is_dominant_local_winner already uses to decide whether a
        single winner's own rerank score counts as genuine evidence —
        applied per-candidate here instead of only to a lone top hit.
        Hits without a rerank_score (reranking did not run for this
        batch) are always kept: this only drops candidates the reranker
        itself already flagged as weak, never ones it never scored.

        Identical saved text can legitimately exist more than once (for
        example, a user may have sent the same application number repeatedly),
        but showing five indistinguishable copies does not help the user choose
        a result.  Collapse only candidates with the same normalized source
        text and the same media identity; this changes the menu, not the
        stored notes or the underlying search results.
        """
        filtered = [
            hit
            for hit in hits
            if getattr(hit, "rerank_score", None) is None
            or float(hit.rerank_score) >= DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR
        ]
        candidates = filtered if filtered else hits
        unique: list[Any] = []
        seen: set[tuple[str, str, str, str]] = set()
        for hit in candidates:
            note = hit.note
            source_text = next(
                (
                    str(note.get(field) or "").strip()
                    for field in ("original_text", "extracted_text", "summary")
                    if str(note.get(field) or "").strip()
                ),
                "",
            )
            normalized_source = re.sub(
                r"\s+",
                " ",
                unicodedata.normalize("NFKC", source_text),
            ).strip().casefold()
            media_id = str(note.get("telegram_file_id") or note.get("file_name") or "")
            kind = str(note.get("kind") or "").casefold()
            # Empty source text is not an identity: keep such candidates
            # visible rather than collapsing unrelated media placeholders.
            key = (kind, normalized_source, media_id, str(note.get("mime_type") or ""))
            if normalized_source and key in seen:
                continue
            if normalized_source:
                seen.add(key)
            unique.append(hit)
        return unique or candidates

    @classmethod
    def _grounded_search_excerpt(cls, hit: Any, *, raw_only: bool = False) -> str:
        """Return readable source text when generation cannot safely answer.

        Keep media captions unchanged. Text answers use original content or a
        retrieved passage, never a summary substituted for an available value.
        """
        note = hit.note
        original = str(note.get("original_text") or note.get("extracted_text") or "").strip()
        if original and (raw_only or cls._result_kind(note) is None):
            original = cls._without_repeated_lines(original)
            excerpt = str(getattr(hit, "excerpt", "") or "").strip()
            if len(original) > 220 and excerpt and excerpt != note.get("summary"):
                original = excerpt
            bounded = cls._cap_answer_length(original)
            if bounded.endswith("…") and not cls._answer_values_supported(bounded, [hit]):
                # Never turn a truncated identifier into a different usable value.
                bounded = re.sub(r"[+-]?[A-Za-z0-9]+(?:[-_./:][A-Za-z0-9]+)*…$", "…", bounded)
            return bounded
        return cls._deterministic_search_summary(hit)

    @staticmethod
    def _without_repeated_lines(text: str) -> str:
        """r99: a note extended by quote-replies (r66) can hold the same line
        several times; live 2026-09 a lookup answered 「…
」 three times over. Keep each line once, and drop a line
        of 8+ characters that another kept line already contains -- short
        lines such as list numbers are left alone."""

        lines = list(dict.fromkeys(line.strip() for line in text.splitlines() if line.strip()))
        kept = [
            line
            for line in lines
            if len(line) < 8 or not any(line != other and line in other for other in lines)
        ]
        return "\n".join(kept) if kept else text

    @staticmethod
    def _answer_value_tokens(text: str) -> set[str]:
        """Compare exact identifiers and numeric literals, not semantic truth.

        Normalize width, decimal formatting and date components, keeping signs
        and alphanumeric identifiers intact. This is deliberately not an
        entailment checker or an authorization to invent calculated values.
        """
        normalized = unicodedata.normalize("NFKC", text)
        normalized = re.sub(
            r"(?<![0-9,])\d{1,3}(?:,\d{3})+(?![0-9,])",
            lambda match: match.group().replace(",", ""), normalized,
        )
        values: set[str] = set()
        for token in re.findall(r"[+-]?(?:[A-Za-z0-9]+|\.\d+)(?:[-_./:][A-Za-z0-9]+)*", normalized):
            if not any(character.isdigit() for character in token):
                continue
            if re.search(r"[A-Za-z]", token):
                values.add(token)
                continue
            numbers = (
                [token] if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", token)
                else re.findall(r"\d+(?:\.\d+)?", token)
            )
            for number in numbers:
                if number.isdigit() and len(number) > 2 and number.startswith("0"):
                    values.add("code:" + number)
                    continue
                value = format(Decimal(number), "f")
                if "." in value:
                    value = value.rstrip("0").rstrip(".")
                values.add("0" if Decimal(number) == 0 else value)
        return values

    @classmethod
    def _answer_values_supported(cls, answer: str, hits: list[Any]) -> bool:
        supported: set[str] = set()
        for hit in hits:
            note = hit.note
            raw = "\n".join(
                str(note.get(field) or "") for field in ("original_text", "extracted_text")
            ).strip()
            # Generated summaries cannot corroborate a value missing in raw data.
            evidence = raw or str(getattr(hit, "excerpt", "") or note.get("summary") or "")
            supported.update(cls._answer_value_tokens(evidence))
            supported.update(cls._answer_value_tokens(str(note.get("file_name") or "")))
            # build_context explicitly presents the trusted creation timestamp.
            created_at = str(note.get("created_at") or "")
            try:
                created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except ValueError:
                pass
            else:
                supported.update(cls._answer_value_tokens(created_at))
                supported.update(str(part) for part in (
                    created.year, created.month, created.day,
                    created.hour, created.minute, created.second,
                ))
        return cls._answer_value_tokens(answer) <= supported

    @classmethod
    def _deterministic_search_summary(cls, hit: Any) -> str:
        note = hit.note
        summary = str(
            cls._note_answer_text(note)
            or note.get("file_name")
            or note.get("extracted_text")
            or "找到符合你描述的內容。"
        )
        return cls._short_user_summary(summary, 90) or "找到符合你描述的內容。"

    @staticmethod
    def _note_answer_text(note: dict[str, Any]) -> str:
        """The stored content itself when it is short enough to just show,
        falling back to its generated summary otherwise.

        A summary exists to compress a long document. For short content the
        user typed themselves it replaces the answer with a description of
        the answer: a real 2026-09-12 production case stored the application
        number "1234A5678", and asking for it returned that note's summary,
        "…" -- a sentence describing the code instead of
        the code. Anything that fits inside the reply cap is its own best
        answer, so prefer it; longer notes still answer from the summary.
        """

        original = str(note.get("original_text") or "").strip()
        if original and len(original) <= _SHORT_NOTE_ANSWER_LIMIT:
            return original
        return str(note.get("summary") or "").strip()

    @staticmethod
    def _select_relevant_search_hits(
        hits: list[Any],
        *,
        type_constrained: bool,
    ) -> list[Any]:
        if not hits:
            return []
        del type_constrained  # Type filters narrow the domain; they never lower evidence gates.
        selected: list[Any] = []
        for hit in hits:
            lexical = float(hit.lexical_score)
            semantic = float(hit.semantic_score)
            sources = set(getattr(hit, "retrieval_sources", ()) or ())
            referent_supported = "referent" in sources
            exact_supported = float(getattr(hit, "exact_score", 0.0)) > 0
            sparse_supported = "fts" in sources and lexical >= 0.10
            lexical_supported = lexical >= 0.25
            # Reranker scores are ordering signals and are not calibrated as an
            # absolute relevance probability.  SearchService has already
            # applied its dense candidate floor; the independent answerability
            # assessor is the authority that may reject a candidate.
            dense_supported = "dense" in sources and semantic >= 0.28
            legacy_dense_supported = not sources and semantic >= 0.36
            very_strong_dense = semantic >= 0.50
            if (
                referent_supported
                or exact_supported
                or sparse_supported
                or lexical_supported
                or dense_supported
                or legacy_dense_supported
                or very_strong_dense
            ):
                selected.append(hit)
        return selected[:8]

    @staticmethod
    def _deterministic_retrieval_fallback(hits: list[Any]) -> list[Any]:
        """Accept only one locally well-supported candidate when AI review is down."""
        if not hits:
            return []
        top = hits[0]
        lexical = float(getattr(top, "lexical_score", 0.0))
        semantic = float(getattr(top, "semantic_score", 0.0))
        exact = float(getattr(top, "exact_score", 0.0))
        sources = set(getattr(top, "retrieval_sources", ()) or ())
        strong = bool(
            exact >= 0.50
            or lexical >= 0.55
            or (
                lexical >= 0.35
                and ("fts" in sources or semantic >= 0.28)
            )
        )
        if not strong:
            return []
        if len(hits) > 1:
            second = hits[1]
            second_lexical = float(getattr(second, "lexical_score", 0.0))
            second_exact = float(getattr(second, "exact_score", 0.0))
            if (
                second_exact >= max(0.50, exact * 0.90)
                or (
                    second_lexical >= 0.35
                    and second_lexical >= lexical * 0.90
                )
            ):
                return []
        return [top]

    def _record_retrieval(
        self,
        user_id: str,
        request: str,
        query: str,
        status: str,
        reason: str,
        candidates: list[Any],
        accepted: list[Any],
        *,
        sources: tuple[RetrievalSource, ...] = (),
    ) -> None:
        if not hasattr(self.database, "record_retrieval_run"):
            return
        accepted_ids = {int(hit.note["id"]) for hit in accepted}
        identity = getattr(self.gemini, "embedding_identity", None)
        provider: str | None = None
        model: str | None = None
        dimensions: int | None = None
        if isinstance(identity, tuple) and len(identity) == 3:
            provider, model, dimensions = identity
        # hit.note was already fetched, scoped to user_id, moments earlier
        # by the search pipeline itself — re-querying it here per candidate
        # purely to audit-log which ones still exist was a redundant N+1
        # round trip for an audit sink, not a user-facing decision (r30).
        candidate_rows: list[dict[str, Any]] = []
        for hit in candidates[:30]:
            note_id = int(hit.note["id"])
            candidate_rows.append(
                {
                    "note_id": note_id,
                    "lexical_score": float(hit.lexical_score),
                    "semantic_score": float(hit.semantic_score),
                    "rrf_score": float(hit.retrieval_score),
                    "rerank_score": (
                        None
                        if hit.rerank_score is None
                        else float(hit.rerank_score)
                    ),
                    "freshness_bonus": float(hit.freshness_bonus),
                    "importance_bonus": float(hit.importance_bonus),
                    "temporal_match_bonus": float(hit.temporal_match_bonus),
                    "stale_penalty": float(hit.stale_penalty),
                    "conflict_penalty": float(hit.conflict_penalty),
                    "superseded_penalty": float(hit.superseded_penalty),
                    "final_score": (
                        None if hit.final_score is None else float(hit.final_score)
                    ),
                    "source_kind": self._result_kind(hit.note) or "note",
                    "decision": (
                        "accepted" if note_id in accepted_ids else "rejected"
                    ),
                }
            )
        try:
            self.database.record_retrieval_run(
                user_id=user_id,
                query=query or request,
                original_query=request,
                rewritten_query=query if query != request else None,
                source_kinds=[source.value for source in sources],
                embedding_provider=provider,
                embedding_model=model,
                embedding_dimensions=dimensions,
                index_version=SEARCH_INDEX_VERSION,
                outcome=status,
                reason=reason,
                candidates=candidate_rows,
            )
        except Exception:
            LOGGER.exception("Could not record retrieval audit")

    @staticmethod
    def _unmatched_text_is_content_to_save(text: str) -> bool:
        """Decide whether a search that found nothing should instead store
        the message as a new note.

        This notebook's documented default for a plain statement is to save
        it, but a message with no verb at all (a bare code, a topic label)
        is routed to search first by DialoguePolicy's implicit-query rule
        (r69), which only makes sense when the thing is already stored. A
        real 2026-09-12 production case showed the other half of that rule
        was missing: a user recording an application number sent
        "1234A5678", then its label, then repeated both several times --
        every message was classified as a search, found nothing, and got
        the same dead-end "not enough saved data" reply. Seven messages,
        zero notes created. Searching first still disambiguates the two
        readings (an already-stored topic answers; a genuinely new value
        does not), so the fix is to stop dead-ending when the search comes
        back empty and the message never asked for anything.

        Anything carrying request vocabulary -- a question form, explicit
        search/delivery/destructive wording, or transfer phrasing -- is a
        real request whose "not found" answer is the correct one, and is
        excluded here.
        """

        if not re.sub(r"\s+", "", text):
            return False
        return not (
            DialoguePolicy.is_information_question(text)
            or DialoguePolicy.looks_like_a_different_command(text)
            or has_explicit_search_intent(text)
            or has_transfer_phrasing(text)
        )

    async def _save_instead_of_reporting_nothing(
        self,
        user_id: str,
        text: str,
        save_fallback: Callable[[], Coroutine[Any, Any, None]] | None,
    ) -> bool:
        """Store an unmatched plain message instead of replying that
        nothing was found. Returns True when it handled the reply."""

        if save_fallback is None or not self._unmatched_text_is_content_to_save(text):
            return False
        # The search is over and produced nothing, so leaving it active
        # would make the next message look like a refinement of a search
        # that no longer exists.
        self._clear_active_search(user_id)
        labelled_note_id = self._bare_value_note_awaiting_a_label(user_id)
        if labelled_note_id is not None and await self._append_to_referenced_note(
            user_id, labelled_note_id, text
        ):
            return True
        if asks_for_kept_thing(text):
            # r145: 「…」「…」 asked for something saved;
            # nothing found is the answer, not a new note named 「…」.
            return False
        await save_fallback()
        return True

    def _bare_value_note_awaiting_a_label(self, user_id: str) -> int | None:
        """Return the just-saved note that this message is most likely
        labelling, rather than a second unrelated record.

        A note whose whole content is a bare value -- an application
        number, a serial, a code, with no words around it -- cannot be
        found by describing it later, because it contains nothing to
        describe. Real 2026-09-12 production case: "1234A5678" was saved
        on its own, then "…" (what that number IS)
        arrived as the very next message and became a second, disconnected
        note; asking for the label afterwards returned only the label
        back, never the number, because the two halves had never lived in
        the same note. The model gave no continuation signal for any of
        it (every proposal was clarify/new_command), so this keys off the
        stored note itself instead.

        Deliberately narrow: it triggers only when the referenced note is
        a bare value like that. Two ordinary statements saved back to back
        ("…", then "…") are each findable on their own and must
        stay separate notes.
        """

        referent = self._current_referent(user_id) or {}
        note_id = referent.get("note_id")
        if note_id is None:
            return None
        note = self.database.get_note_for_user(int(note_id), user_id)
        if note is None or str(note.get("kind") or "") != "text":
            return None
        if not _BARE_VALUE_RE.fullmatch(str(note.get("original_text") or "").strip()):
            return None
        return int(note_id)

    @staticmethod
    def _reranker_standout(hits: list[Any]) -> Any | None:
        """The one candidate the reranker singled out although none cleared
        DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR (see RERANKER_STANDOUT_*). Every
        candidate must be scored: a missing score is no evidence."""

        scores = [getattr(hit, "rerank_score", None) for hit in hits]
        if len(hits) < 2 or any(score is None for score in scores):
            return None
        ranked = sorted(
            range(len(hits)), key=lambda index: float(scores[index]), reverse=True
        )
        top = float(scores[ranked[0]])
        runner_up = float(scores[ranked[1]])
        if (
            top >= DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR
            or top < RERANKER_STANDOUT_MIN_SCORE
            or top < RERANKER_STANDOUT_RATIO * runner_up
        ):
            return None
        return hits[ranked[0]]

    @staticmethod
    def _search_subject_terms(text: str) -> tuple[set[str], str]:
        cleaned = _SEARCH_SUBJECT_FILLER_RE.sub(" ", text.lower())
        terms: set[str] = set()
        for token in _SEARCH_SUBJECT_TOKEN_RE.findall(cleaned):
            if token.isascii():
                if len(token) >= 2:
                    terms.add(token)
            elif len(token) == 1:
                terms.add(token)
            else:
                terms.update(token[index : index + 2] for index in range(len(token) - 1))
        return terms, cleaned

    @classmethod
    def _lookup_moves_on_from(
        cls, active_search: dict[str, Any], text: str, note_id: int
    ) -> bool:
        """Whether an exact lookup plainly starts a new subject instead of
        answering the open search: it names a note the search never offered
        and shares no subject term with it (「…」after a
        「…」menu). Anything else may be a refinement and keeps
        the normal path, which merges it into the open search."""

        offered = {int(item) for item in active_search.get("candidate_note_ids") or []}
        if int(note_id) in offered:
            return False
        previous = str(active_search.get("query") or active_search.get("request") or "")
        previous_terms, previous_text = cls._search_subject_terms(previous)
        terms, cleaned = cls._search_subject_terms(text)
        return not (
            any(term in cleaned for term in previous_terms)
            or any(term in previous_text for term in terms)
        )

    @classmethod
    def _strong_local_media_hits(cls, request: str, hits: list[Any]) -> list[Any]:
        """Candidates the local reranker itself scored as clear matches for a
        request that names a media type (照片／連結／檔案…).

        Live 2026-09-23 (and the same query on 09-08):「…」found
        four sea photos at rerank 0.98/0.95/0.95/0.57, yet assess_retrieval
        answered no_match, and the r81 save fallback then stored the query
        itself as a new note after a 46s detour. A request that names a
        media type is asking for that artifact, and a rerank score at or
        above DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR on an artifact of that
        type is direct evidence -- enough to list the candidates instead of
        trusting a flaky rejection. Text lookups, unscored or weak
        candidates and candidates of another kind are left to the review;
        the caller also leaves a lone strong candidate to it."""

        named_kinds = cls._requested_result_kinds(request)
        if not named_kinds:
            return []
        return [
            hit
            for hit in hits
            if getattr(hit, "rerank_score", None) is not None
            and float(hit.rerank_score) >= DOMINANT_WINNER_ABSOLUTE_RERANK_FLOOR
            and cls._result_kind(hit.note) in named_kinds
        ]

    @classmethod
    def _result_kind(cls, note: dict[str, Any]) -> Literal["image", "file", "link"] | None:
        if str(note.get("mime_type") or "").startswith("image/"):
            return "image"
        if note.get("telegram_file_id"):
            return "file"
        if str(note.get("kind") or "").casefold() == "link":
            return "link"
        if cls._extract_urls(
            "\n".join(
                str(note.get(field) or "")
                for field in ("original_text", "extracted_text", "summary")
            )
        ):
            return "link"
        return None

    @staticmethod
    def _requested_result_kinds(
        text: str,
    ) -> set[Literal["image", "file", "link"]]:
        normalized = text.lower()
        kinds: set[Literal["image", "file", "link"]] = set()
        if any(
            term in normalized
            # r113: 「…」「…」 name a photo too (evaluation: 「…
            # 」 was answered with a description instead of the photo).
            for term in (
                "圖片", "照片", "相片", "圖檔", "影像", "張圖", "截圖", "螢幕擷取", "畫面",
                "screenshot",
            )
        ):
            kinds.add("image")
        if any(
            term in normalized
            for term in (
                "檔案",
                "文件",
                "文檔",
                "pdf",
                "原檔",
                "附件",
                "資料",
                "表格",
                "表單",
                "申請表",
                "下載",
            )
        ):
            kinds.add("file")
        if any(term in normalized for term in ("連結", "網址", "網站", "網頁", "url")):
            kinds.add("link")
        return kinds

    @staticmethod
    def _answer_reports_no_match(text: str) -> bool:
        normalized = text.replace(" ", "")
        return any(phrase in normalized for phrase in NO_MATCH_PHRASES)

    @staticmethod
    def _can_send_to_gemini(mime_type: str) -> bool:
        return mime_type.startswith(MEDIA_MIME_PREFIXES) or mime_type in SUPPORTED_MEDIA_MIMES

    @staticmethod
    def _searchable_content(*parts: str) -> str:
        return "\n".join(part.strip() for part in parts if part and part.strip())[:80_000]

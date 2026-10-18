from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from app.intent_evidence import has_explicit_delivery_intent, has_explicit_reminder_intent
from app.models import AssistantCommand
from app.reminders import colloquial_reminder, extract_temporal_fragments

PolicyAction = Literal["execute", "chat", "clarify", "unsupported", "abstain"]

_DESTRUCTIVE_RE = re.compile(
    r"(?:取消|刪除|移除|刪掉|拿掉|停止|不要了|不用了|不用再?提醒|"
    r"不要再?提醒|不必再?提醒|別再?提醒|"
    # r133: 「…」「…」「…」「…」「…」「…」.
    r"刪|清掉|丟掉|砍掉|去掉|不需要了|作廢|"
    # 「…」「…」 (not 「…」).
    r"停掉|關掉|不要(?!忘)[^。！？?，,]{1,12}了[。！!]*$)"
)
# r133: managing a reminder said without 「…」 -- 「…」「…
# 」「…」 -- is evidence for it too.
_REMINDER_MANAGEMENT_RE = re.compile(
    r"(?:取消|刪|移除|拿掉|停止|停掉|關掉|不要|不用|別再|改到|改成|改為|延到|延後|挪到|換到|"
    r"列出|看一下|看看|查看|查一下)[^。！？?]{0,12}(?:提醒|鬧鐘)"
    r"|(?:提醒|鬧鐘)[^。！？?]{0,12}(?:取消|刪|不要了|不用了|停掉|關掉|拿掉|移除|改|延|挪|換|"
    r"清單|列表|有哪些|有幾個|呢)"
)
_SEARCH_RE = re.compile(
    r"(?:找|搜尋|查|之前|以前|上次|曾經|記得|有沒有|哪一|哪個|什麼|"
    r"幹嘛|要做|行程|安排|誰|哪裡|多少|嗎|呢|[?？])"
)
_DELIVERY_RE = re.compile(
    r"(?:^傳|請傳|幫我傳|傳給我|傳來|給我看|拿給我|幫我找|找一下|找我|找出|調出|下載|"
    r"打開|開啟|傳一下|丟給我)"
)
_MEDIA_RE = re.compile(
    r"(?:圖片|照片|相片|張圖|圖檔|影像|檔案|文件|原檔|連結|網址|網頁|PDF)",
    re.I,
)
_PUNCTUATION_RE = re.compile(r"^[\s?？!！。.，,⋯…~～]+$")
_FLOW_CANCEL_RE = re.compile(r"^(?:取消|算了|不要了|不用了|先不要|先取消|不設了)$")
_QUESTION_FORM_RE = re.compile(
    r"(?:[?？]\s*$|為什麼|怎麼|如何|是否|是不是|能不能|可不可以|"
    r"哪(?:裡|邊|個|一|些|時)|什麼|多少|幾(?:個|點|次|張|份)?|誰|嗎|呢|"
    # r133: 「…」「…」「…」.
    r"哪\s*[?？]*\s*$|[勒咧]\s*[?？]*\s*$|啥)"
)
_EXPLICIT_SAVE_RE = re.compile(
    r"(?:幫我|請|麻煩)?(?:記下|記住|記錄|保存|存下|收著|加入記事|列入待辦"
    # r133: 「…」「…」「…」「…」「…」「…」.
    r"|記一下|存起來|存一下|幫我存|^筆記|^備忘"
    # 「…」「…」「…」「…」「…」「…」「…」「…」.
    r"|幫(?:我|忙)記(?!得)|^記著|存著|^收藏|^存檔|留著|寫下來|記一筆)"
)
# r133: the words that only say 「…」, around what is to be saved.
_SAVE_WORDS_RE = re.compile(
    r"^(?:這個|這些|以下)?(?:記得)?(?:請|麻煩)?(?:幫(?:我|忙))?(?:先)?(?:記一下|記下來?|記住|"
    r"記錄(?:一下)?|存起來|存一下|存下來?|保存(?:一下)?|筆記|備忘(?:錄)?|記著|存著|收藏|存檔|"
    r"留著|寫下來|記一筆|記)[：:，,、。\s]*"
    r"|[，,、。\s]*(?:幫我)?(?:記一下|記下來|存起來|記住)[。！!]*$"
)
# A bare delegation verb with no named object ("…") carries no
# retrievable topic -- converting it into a literal-text search would just
# search for the verb phrase itself. Kept separate from _CORRECTION_RE (below)
# because it is a full-message shape (must consume the entire normalized
# text), not a substring match.
_VAGUE_DELEGATION_RE = re.compile(
    r"^(?:幫我|請幫我|麻煩幫我|請|麻煩|可以)?"
    r"(?:處理|弄|搞定|辦|看看|看一下|想想|想一下|決定|安排|試試|試一下)"
    r"(?:一下|一下下)?$"
)
# A short reply rejecting or correcting whatever the assistant just offered
# ("…", "…", "…") is not a new search topic -- it is
# about the previous turn's result, and searching for its literal text would
# silently discard the correction instead of asking what the user actually
# wants (the real 2026-08-18 "…" production case this guards).
_CORRECTION_RE = re.compile(
    r"不是.{0,4}(?:這個|那個|這樣)|不對|都不是|不是我要的|"
    r"算了|先這樣|再說|沒事|不用了|不需要|"
    r"^(?:不是|不要|不用)$"
)
# A referring pronoun is the only case where a message names nothing of its
# own and must borrow the current referent's kind to establish a typed
# artifact (see its use in validate() below).
_REFERENT_PRONOUN_RE = re.compile(
    r"(?:那個|這個|它|它們|這張|那張|這份|那份|這段|那段|這則|那則|這篇|那篇)"
)


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    action: PolicyAction
    proposal: AssistantCommand
    reason: str
    allow_delivery: bool = False


class DialoguePolicy:
    """Validate model proposals before any state-changing or delivery action."""

    @classmethod
    def validate(
        cls,
        text: str,
        proposal: AssistantCommand,
        *,
        has_active_task: bool = False,
        has_referent: bool = False,
        has_reminder_referent: bool = False,
        has_pending_question: bool = False,
        referent_kind: str = "",
        understood: bool = False,
    ) -> PolicyDecision:
        normalized = re.sub(r"\s+", " ", text).strip()
        valid_evidence = tuple(
            span.strip()
            for span in proposal.evidence_spans
            if span.strip() and span.strip() in normalized
        )
        if tuple(proposal.evidence_spans) != valid_evidence:
            proposal = proposal.model_copy(update={"evidence_spans": list(valid_evidence)})

        if cls.is_reaction(normalized):
            proposal = proposal.model_copy(
                update={
                    "intent": "chat",
                    "relation": "reaction",
                    "output_mode": "text_only",
                    "wants_delivery": False,
                }
            )
            return PolicyDecision("chat", proposal, "reaction_only")

        if proposal.intent in {"answer_question", "chat", "unsupported"}:
            action: PolicyAction = (
                "chat" if proposal.intent in {"answer_question", "chat"} else "unsupported"
            )
            return PolicyDecision(action, proposal, f"model_{proposal.intent}")

        if proposal.intent in {"clarify", "unknown"}:
            # The model's own "clarify: no verifiable action basis" outcome is,
            # for a private-notes retrieval assistant, still worth one search
            # attempt before asking the user to explain themselves again --
            # confirmed live 2026-09-02: 15 of the last 31 clarify outcomes
            # share this exact reason, for bare noun-phrase messages like
            # "…" or "…" that name a topic but use no verb, so the
            # deterministic search/delivery evidence checked later in this
            # function never runs (this branch used to return before reaching
            # them). Scoped tightly per an adversarial 3-reviewer design pass
            # that independently found the same two regressions in a broader
            # first draft: (1) restricted to relation=="new_command" only --
            # slot_answer/correction/continuation/refer_back/reaction proposals
            # are follow-ups to something else already handled elsewhere
            # (active task, active search, pending question) and must not be
            # silently reinterpreted as a fresh search; (2) skipped whenever
            # has_pending_question is true, leaving that case exactly as
            # before, since a short reply to the assistant's own question is
            # far more likely an answer than a new query.
            # r133: a plain 「…」 is saved even when the model said
            # nothing; and a model that left relation unset (「…」, not
            # a claimed follow-up) is read as a new command too.
            if (
                not has_pending_question
                and proposal.relation in {"new_command", "unknown"}
                and cls.has_explicit_save_intent(normalized)
                and not _DESTRUCTIVE_RE.search(normalized)
                and not has_explicit_reminder_intent(normalized)
            ):
                proposal = proposal.model_copy(
                    update={
                        "intent": "save",
                        "content": proposal.content.strip() or cls.saved_words(normalized),
                        "relation": "new_command",
                        "evidence_spans": [normalized],
                    }
                )
                valid_evidence = (normalized,)
            elif (
                not has_pending_question
                and proposal.relation in {"new_command", "unknown"}
                and cls._looks_like_an_implicit_query(normalized)
            ):
                proposal = proposal.model_copy(
                    update={
                        "intent": "search",
                        "query": proposal.query.strip() or normalized,
                        "evidence_spans": [normalized],
                    }
                )
                valid_evidence = (normalized,)
            else:
                return PolicyDecision("clarify", proposal, f"model_{proposal.intent}")

        # There used to be a blanket `if proposal.confidence < 0.45: clarify`
        # gate here. Removed 2026-08-18 after a night of repeated real
        # production incidents (r19/r24/r25/r31/r32) and live A/B testing
        # against both configured providers: AssistantCommand.confidence has
        # no reliable signal behind it. Gemini gave the identical message
        # 0.95 confidence once and 0.0 another time; Cloudflare (the primary
        # provider) omitted the field from its JSON output entirely in every
        # single test call, with or without a prompt description added to
        # the field's schema — the model doesn't reliably attempt to fill it
        # at all, so no amount of prompt tuning fixes this. A field that is
        # this unreliable was rejecting well-evidenced requests far more
        # often than it ever caught a genuinely bad one. Every intent branch
        # below already has its own structural evidence checks (missing
        # query, no search-verb match, no destructive vocabulary for a
        # cancel, no reminder-intent evidence, ungrounded slots) that do not
        # depend on the model self-reporting anything — those are the real
        # safety net and are unaffected by this removal.

        if proposal.relation in {"slot_answer", "correction", "continuation"}:
            if (
                not has_active_task
                and not has_reminder_referent
                and proposal.intent in {
                "create_reminder",
                "update_reminder",
                }
            ):
                return PolicyDecision("clarify", proposal, "no_active_flow_for_followup")

        if proposal.intent in {"cancel_item", "cancel_reminder"}:
            has_target_referent = bool(
                has_referent
                or (
                    proposal.intent == "cancel_reminder"
                    and has_reminder_referent
                )
            )
            flow_cancel = bool(
                has_active_task
                and _FLOW_CANCEL_RE.fullmatch(
                    re.sub(r"[\s，,。.!！?？]", "", normalized)
                )
            )
            if not _DESTRUCTIVE_RE.search(normalized) and not flow_cancel:
                return PolicyDecision("abstain", proposal, "no_destructive_evidence")
            if not (
                proposal.query
                or proposal.content
                or has_target_referent
                or flow_cancel
            ):
                return PolicyDecision("clarify", proposal, "missing_delete_target")
            target = proposal.query or proposal.content
            if (
                target
                and not has_target_referent
                and not flow_cancel
                and not cls._value_is_grounded(target, normalized)
            ):
                return PolicyDecision("abstain", proposal, "delete_target_not_grounded")

        if proposal.intent in {
            "create_reminder",
            "update_reminder",
            "cancel_reminder",
            "list_reminders",
        }:
            is_contextual = (
                has_active_task or has_reminder_referent
            ) and proposal.relation in {
                "slot_answer",
                "correction",
                "continuation",
                "refer_back",
            }
            typed_reminder_target = bool(
                has_reminder_referent
                and proposal.target_reference == "last_reminder"
                and proposal.relation in {"correction", "continuation", "refer_back"}
            )
            # r119: the message as the reminder parser reads it counts as
            # its own words too (「…」 = 「…」, 「…」 = 「…
            # 」) -- a fixed local reading, nothing a model made up.
            reminder_words = f"{normalized} {colloquial_reminder(normalized)}"
            # r134: and so is the time it reads there (「…」 is 「…」).
            reading = extract_temporal_fragments(colloquial_reminder(normalized))
            reminder_words += " " + " ".join(
                part
                for part in (
                    reading.date_text,
                    reading.period_text,
                    reading.clock_text,
                    reading.relative_text,
                )
                if part
            )
            content_grounded = bool(
                typed_reminder_target
                or cls._value_is_grounded(
                    proposal.content or proposal.query,
                    reminder_words,
                )
            )
            time_values = (
                proposal.time_text,
                proposal.date_text,
                proposal.period_text,
                proposal.clock_text,
            )
            time_grounded = all(
                not value or cls._value_is_grounded(value, reminder_words)
                for value in time_values
            )
            structured_supported = bool(
                valid_evidence
                and content_grounded
                and time_grounded
                and (
                    proposal.intent == "list_reminders"
                    or any(time_values)
                    or proposal.missing_slots
                )
            )
            # r138: Gemini's reading (``understood``) of a reminder said in
            # other words (「…」) -- its time is already worked
            # out and checked, its content in its own words; the evidence
            # and grounding below guard against the small model guessing.
            # Cancelling keeps every check.
            trusted = understood and proposal.intent != "cancel_reminder"
            if (
                proposal.intent == "create_reminder"
                and not trusted
                and not is_contextual
                and not has_explicit_reminder_intent(normalized)
            ):
                return PolicyDecision("clarify", proposal, "no_reminder_evidence")
            if (
                proposal.intent != "create_reminder"
                and not trusted
                and not is_contextual
                and not has_explicit_reminder_intent(normalized)
                and not structured_supported
                and not _REMINDER_MANAGEMENT_RE.search(normalized)
            ):
                return PolicyDecision("clarify", proposal, "no_reminder_evidence")
            if not trusted and (not content_grounded or not time_grounded):
                return PolicyDecision("abstain", proposal, "reminder_slots_not_grounded")

        if proposal.intent == "search":
            if not proposal.query.strip():
                return PolicyDecision("clarify", proposal, "missing_search_query")
            if proposal.relation == "refer_back" and not has_referent:
                if not cls.names_its_own_subject(proposal.query):
                    return PolicyDecision("clarify", proposal, "missing_search_referent")
                # r133: 「…」 -- 那個 is how people talk; with
                # nothing earlier to point at, the named thing is searched.
                proposal = proposal.model_copy(
                    update={"relation": "new_command", "target_reference": ""}
                )
            if not valid_evidence and not _SEARCH_RE.search(normalized):
                return PolicyDecision("clarify", proposal, "no_search_evidence")

        if proposal.intent == "save":
            if cls.is_information_question(normalized) and not cls.has_explicit_save_intent(
                normalized
            ):
                corrected = proposal.model_copy(
                    update={
                        "intent": "answer_question",
                        "content": "",
                        "query": "",
                        "relation": (
                            proposal.relation
                            if proposal.relation != "unknown"
                            else "new_command"
                        ),
                    }
                )
                return PolicyDecision(
                    "chat",
                    corrected,
                    "question_cannot_be_saved_without_explicit_request",
                )
            # A short reply while a question the assistant just asked is
            # still awaiting an answer (是/不是/對/不對/好/不要...) is not
            # save content -- it is very likely the answer itself. Without
            # this check, the model classifying such a reply as intent=save
            # (a real, reproducible misclassification, not hypothetical --
            # confirmed live 2026-09-02) sent it straight into the
            # length-based content_too_short rejection below regardless of
            # what relation the model assigned, since that check never
            # looks at relation at all. Same correction shape as the
            # question-cannot-be-saved branch above: fix the intent instead
            # of failing, so _handle_non_tool_dialogue's chat path (which
            # already has the pending-question context) can answer properly.
            if has_pending_question and not cls.has_explicit_save_intent(normalized):
                corrected = proposal.model_copy(
                    update={
                        "intent": "answer_question",
                        "content": "",
                        "query": "",
                        "relation": "continuation",
                    }
                )
                return PolicyDecision(
                    "chat",
                    corrected,
                    "pending_question_answer_cannot_be_saved",
                )
            if len(normalized) < 2:
                return PolicyDecision("clarify", proposal, "content_too_short")
            if _DESTRUCTIVE_RE.search(normalized):
                return PolicyDecision("clarify", proposal, "destructive_text_cannot_be_saved")
            if proposal.target_kind == "reminder":
                return PolicyDecision("clarify", proposal, "reminder_cannot_be_saved_as_note")
            if not valid_evidence:
                proposal = proposal.model_copy(update={"evidence_spans": [normalized]})

        # referenced_kind exists so a bare pronoun ("…") can borrow
        # its typed-artifact requirement from a known prior referent, since
        # the pronoun itself names nothing. Real 2026-09-03 production case:
        # a photo save left last_artifact pointing at an image; the next,
        # unrelated text query ("…") failed to find a match (so the
        # referent was never refreshed -- see the accepted_hits fallback
        # below), and the query after that, "…", named its own
        # specific subject with no pronoun at all yet still inherited the
        # stale image referent_kind, wrongly triggering delivery for a
        # plain text note ("…"). Only
        # extend referenced_kind's reach to a message that actually uses a
        # referring pronoun for what it wants delivered -- a message naming
        # its own subject must be judged on that subject, not on whatever
        # unrelated artifact was last touched.
        requested_delivery = has_explicit_delivery_intent(
            normalized,
            referenced_kind=(
                referent_kind
                if has_referent and _REFERENT_PRONOUN_RE.search(normalized)
                else ""
            ),
        )
        # Keep delivery semantic rather than phrase-whitelisted.  The dialogue
        # model may understand a natural-language request whose wording is not
        # covered by the deterministic vocabulary; accept it only when the
        # model explicitly selected the original-output mode, is confident, and
        # identified a media/artifact target or a known previous artifact.
        model_delivery = bool(
            proposal.intent == "search"
            and proposal.wants_delivery
            and proposal.output_mode == "send_original"
            and proposal.confidence >= 0.70
            and not cls.is_information_question(normalized)
            and (
                referent_kind in {"image", "file", "link", "audio", "video", "sticker"}
                or proposal.target_kind in {"image", "file", "link"}
            )
        )
        # TASK_RULES already documents this default ("若使用者是在回想先前
        # 傳過的圖片、檔案或連結，且沒有詢問其內容，也視為要找回原始內容"),
        # but the model does not reliably follow it -- confirmed live
        # 2026-09-03: a bare "…"/"…", or an elaborated "…",
        # all reached a real, correct search match and still only received a
        # text description instead of the actual file, because
        # has_explicit_delivery_intent() requires a transfer verb ("…")
        # in addition to the media noun -- naming the thing IS the request
        # when nothing else is being asked. Also feeds assessment_wants_
        # delivery in _answer_query() (app/processor.py), which is why the
        # more specific "…" failed the strict fact-checking bar
        # while the vaguer "…" passed it: neither had a transfer
        # verb, so neither should have been on the strict bar to begin with.
        names_media_without_content_question = bool(
            _MEDIA_RE.search(normalized) and not cls.is_information_question(normalized)
        )
        requested_delivery = (
            requested_delivery or model_delivery or names_media_without_content_question
        )
        allow_delivery = bool(
            requested_delivery
            and proposal.intent == "search"
        )
        if allow_delivery:
            proposal = proposal.model_copy(
                update={"output_mode": "send_original", "wants_delivery": True}
            )
        elif proposal.output_mode == "send_original" or proposal.wants_delivery:
            proposal = proposal.model_copy(
                update={"output_mode": "text_only", "wants_delivery": False}
            )

        return PolicyDecision("execute", proposal, "validated", allow_delivery)

    @staticmethod
    def is_reaction(text: str) -> bool:
        normalized = text.strip()
        if not normalized:
            return True
        if _PUNCTUATION_RE.fullmatch(normalized):
            return True
        # Deliberately excludes agreement/confirmation words ("…", "…",
        # "…", "…") even though they are common bare replies -- a real
        # 2026-09-03 regression test proved they collide with the pending-
        # question handling elsewhere in this function (the "save" branch's
        # r65 correction, ~line 262 below): is_reaction() is checked
        # unconditionally before any intent branch, so claiming an
        # agreement word here would short-circuit before that
        # has_pending_question-aware logic ever runs, turning "…" as a
        # real answer to "…" into a generic reaction reply
        # instead of the actual answer. Only words that are never a
        # plausible answer to a yes/no question belong here.
        return len(normalized) <= 4 and normalized.lower() in {
            "蛤",
            "嗯",
            "喔",
            "哦",
            "好喔",
            "哈",
            "哈哈",
            "what",
            "why",
            "你好",
            "嗨",
            "欸",
            "欸欸",
            "真爽",
            "閉嘴",
            "不揪",
        }

    @staticmethod
    def is_information_question(text: str) -> bool:
        """Recognize question grammar, independent of any application topic."""

        normalized = re.sub(r"\s+", " ", text).strip()
        return bool(normalized and _QUESTION_FORM_RE.search(normalized))

    @staticmethod
    def has_explicit_save_intent(text: str) -> bool:
        return bool(_EXPLICIT_SAVE_RE.search(text))

    @staticmethod
    def names_its_own_subject(query: str) -> bool:
        """r133: what is left of a query without 那個／這個／剛剛 and filler
        still names something (「…」, not 「…」)."""

        rest = re.sub(
            r"那個|這個|那張|這張|那篇|這篇|那筆|這筆|那份|這份|那則|這則|剛剛|剛才|前面|它|"
            r"給我|傳|幫我|一下|的|[?？。!！\s]",
            "",
            query,
        )
        rest = re.sub(r"^(?:照片|圖片|檔案|文件|連結|網址|記事|筆記)$", "", rest)
        return bool(re.search(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]{2,}", rest))

    @staticmethod
    def saved_words(text: str) -> str:
        """r133: 「…」→「…」."""

        return _SAVE_WORDS_RE.sub("", text).strip() or text

    @staticmethod
    def _looks_like_an_implicit_query(text: str) -> bool:
        """Most short Chinese content nouns are 1-2 characters (照片, 連結,
        證件, 數字...) -- a length floor here (the original r69 shape) is
        the wrong tool for excluding reactions/confirmations/negations and
        throws out exactly the short, real queries this exists to catch
        (confirmed live 2026-09-03: "…"/"…" share the identical
        intent=clarify/relation=new_command shape as the "…" case
        r69 fixed, differing only in being 2 characters instead of 4).
        Reactions, greetings and bare agreement words belong to a genuinely
        closed, enumerable class of Chinese function words -- that is what
        is_reaction() (called unconditionally before this method is ever
        reached) already exists to enumerate, so this only needs to opt out
        via the destructive/reminder/save/vague-delegation/correction
        vocabulary already used elsewhere in this module.
        """
        return not (
            _DESTRUCTIVE_RE.search(text)
            or _VAGUE_DELEGATION_RE.search(text)
            or _CORRECTION_RE.search(text)
            or has_explicit_reminder_intent(text)
            or DialoguePolicy.has_explicit_save_intent(text)
        )

    @staticmethod
    def looks_like_a_different_command(text: str) -> bool:
        """Search, delivery, or destructive vocabulary -- signals the
        message is its own command, not plain content to fold into
        something else. Used by the quote-reply merge shortcut in
        Processor._handle_text() to avoid swallowing a genuinely different
        request (e.g. "…") into whatever note was just
        quoted."""

        return bool(
            _SEARCH_RE.search(text)
            or _DELIVERY_RE.search(text)
            or _DESTRUCTIVE_RE.search(text)
        )

    @staticmethod
    def _value_is_grounded(value: str, text: str) -> bool:
        value_compact = re.sub(r"[\s，,。.!！?？：:；;|]", "", value).lower()
        text_compact = re.sub(r"[\s，,。.!！?？：:；;|]", "", text).lower()
        if not value_compact or value_compact in text_compact:
            return True
        cjk = re.findall(r"[\u3400-\u9fff]", value_compact)
        if len(cjk) >= 2:
            bigrams = {
                "".join(cjk[index : index + 2])
                for index in range(len(cjk) - 1)
            }
            if bigrams:
                matched = sum(term in text_compact for term in bigrams)
                return matched / len(bigrams) >= 0.6
        words = re.findall(r"[a-z0-9]+", value_compact)
        return bool(words) and all(word in text_compact for word in words)


def explicit_delivery_requested(text: str, *, referenced_kind: str = "") -> bool:
    normalized = re.sub(r"\s+", " ", text).strip()
    return has_explicit_delivery_intent(
        normalized,
        referenced_kind=referenced_kind,
    )

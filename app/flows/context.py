"""What the conversation is about: the note or reminder just mentioned, the
search in progress, the question waiting for an answer, and the context
handed to a model."""

from __future__ import annotations

import json
import logging
from typing import Any

from app import sent_messages
from app.group_context import (
    group_continuation_key,
    scoped_dialogue_key,
)
from app.intent_evidence import has_transfer_phrasing
from app.line_events import quoted_message_id
from app.models import (
    AssistantCommand,
    SearchHit,
)
from app.reminders import format_due_at
from app.retrieval import (
    RetrievalPlan,
    RetrievalSource,
)

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")
# r173: one turn at most this long in a model's context, and the long-term
# memories at most this much -- so the last five exchanges always fit (the
# user: 「…」).
TURN_CHARS = 400
MEMORY_CHARS = 600
QUOTE_CHARS = 500  # r173: what a LINE reply quotes
_NOTE_KINDS = {"image": "照片", "file": "檔案", "link": "連結"}

# SearchService already caps a search response to at most FINAL_CONTEXT_LIMIT
# (5) hits before it ever reaches the processor, so notes and documents are
# really just two labels partitioning one small, already-bounded candidate
# list. Giving each label its own small independent slice (previously 3 and
# 2) meant a query whose results happened to be entirely one kind lost
# candidates it had every right to keep — the 2026-08-16 信用卡 regression had
# 5 link candidates and a document budget of only 2, silently discarding
# ranks 3-5 while the unused notes budget sat empty. Sizing both slices to
# the same upstream ceiling lets whichever kind actually appears use the
# full candidate list instead of an arbitrary split.
RETRIEVAL_CONTEXT_HIT_BUDGET = 5


class ConversationContext:
    def _sender_scoped_key(self, base_key: str) -> str:
        """Scope a per-turn dialogue key to the current message's sender.

        See ``scoped_dialogue_key`` for why: within one group, "last artifact
        I showed you" and "search you were just refining" must not pool
        across members the way the group's own tenant scope otherwise would.
        """

        event = self._current_event or {}
        source = event.get("source") or {}
        return scoped_dialogue_key(
            base_key,
            source_type=str(source.get("type") or ""),
            sender_user_id=str(source.get("userId") or ""),
        )

    def _current_referent(self, user_id: str) -> dict[str, Any] | None:
        artifact_key = self._sender_scoped_key("last_artifact")
        search_key = self._sender_scoped_key("last_search")
        if hasattr(self.database, "get_dialogue_reference"):
            referent = self.database.get_dialogue_reference(user_id, artifact_key)
            if referent:
                return self._enrich_artifact_referent(user_id, referent)
        if hasattr(self.database, "get_conversation_context"):
            referent = (
                self.database.get_conversation_context(user_id, artifact_key)
                or self.database.get_conversation_context(user_id, search_key)
            )
            if referent:
                return self._enrich_artifact_referent(user_id, referent)
        return None

    def _enrich_artifact_referent(
        self,
        user_id: str,
        referent: dict[str, Any],
    ) -> dict[str, Any]:
        """Recover the artifact kind before routing a terse delivery follow-up.

        Older dialogue references can contain only a note id (or only a list of
        note ids).  Delivery phrases such as ``對，傳給我`` are intentionally
        accepted only when the referenced artifact is known, so infer the kind
        from the user-scoped note instead of relying on a phrase-specific list.
        """

        payload = dict(referent.get("payload") or {})
        kind = str(payload.get("kind") or referent.get("kind") or "").strip()
        note_id = referent.get("note_id")
        if note_id is None:
            note_ids = list(referent.get("note_ids") or [])
            if len(note_ids) == 1:
                note_id = note_ids[0]
        if not kind and note_id is not None and hasattr(self.database, "get_note_for_user"):
            note = self.database.get_note_for_user(int(note_id), user_id)
            if note is not None:
                kind = self._result_kind(note) or "note"
                payload["kind"] = kind
        if kind and payload.get("kind") != kind:
            payload["kind"] = kind
        if payload != (referent.get("payload") or {}):
            enriched = dict(referent)
            enriched["payload"] = payload
            return enriched
        return referent

    @staticmethod
    def _referent_kind(referent: dict[str, Any] | None) -> str:
        if not referent:
            return ""
        payload = dict(referent.get("payload") or {})
        return str(payload.get("kind") or referent.get("kind") or "")

    def _record_assistant_response(
        self,
        user_id: str,
        response: str,
        *,
        intent: str | None = None,
        action_status: str | None = None,
    ) -> None:
        if not str(response or "").strip():
            return
        if hasattr(self.database, "add_conversation_turn"):
            self.database.add_conversation_turn(user_id, "assistant", response)
        if hasattr(self.database, "add_conversation_event"):
            self.database.add_conversation_event(
                user_id,
                "assistant",
                response,
                intent=intent,
                action_status=action_status,
            )
        if intent and hasattr(self.database, "set_conversation_context"):
            self.database.set_conversation_context(
                user_id,
                self._sender_scoped_key("dialogue_state"),
                {
                    "last_intent": intent,
                    "last_action_status": action_status or "",
                    "last_response": response[:500],
                },
            )
        event = self._current_event or {}
        source = event.get("source") or {}
        source_type = str(source.get("type") or "")
        sender_user_id = str(source.get("userId") or "").strip()
        if (
            source_type in {"group", "room"}
            and sender_user_id
            and hasattr(self.database, "set_conversation_context")
        ):
            continuation_key = group_continuation_key(sender_user_id)
            try:
                if action_status in {"completed", "clarifying"}:
                    self.database.set_conversation_context(
                        user_id,
                        continuation_key,
                        {
                            "sender_user_id": sender_user_id,
                            "last_response": response[:1000],
                            "last_intent": intent or "",
                            "last_action_status": action_status or "",
                            "source_message_id": self._source_message_id or "",
                        },
                    )
                elif action_status in {"failed", "unavailable"} and hasattr(
                    self.database, "clear_conversation_context"
                ):
                    self.database.clear_conversation_context(user_id, continuation_key)
            except Exception:
                LOGGER.warning(
                    "Could not persist group continuation state for %s",
                    user_id,
                    exc_info=True,
                )

    def _retrieval_conversation_context(self, user_id: str) -> str:
        """Keep only recent dialogue for a retrieval answer, not all state."""

        if not hasattr(self.database, "recent_conversation"):
            return ""
        lines: list[str] = []
        for turn in self._since_reset(user_id, self.database.recent_conversation(
            user_id, limit=6, max_age_seconds=self.settings.conversation_context_ttl_seconds
        )):
            role = str(turn.get("role") or "conversation")
            content = str(turn.get("content") or "").strip()
            if role == "assistant":
                content = self._sanitize_internal_response(content)
            if content:
                lines.append(f"{role}: {content[:1_000]}")
        return "\n".join(lines)

    def _retrieval_memory_context(self, user_id: str, query: str) -> list[str]:
        if not hasattr(self.database, "find_learned_memories"):
            return []
        lines: list[str] = []
        for memory in self.database.find_learned_memories(user_id, query, limit=5):
            if str(memory.get("status") or "active") != "active":
                continue
            key = str(memory.get("memory_key") or "").strip()
            value = str(memory.get("memory_value") or "").strip()
            evidence = str(memory.get("evidence_text") or "").strip()
            rendered = value or evidence
            if rendered:
                lines.append(f"{key}: {rendered}" if key and key != rendered else rendered)
        return lines

    def _retrieval_reminder_context(self, user_id: str, query: str) -> list[str]:
        if not hasattr(self.database, "list_pending_reminders"):
            return []
        return [
            f"{format_due_at(str(reminder['due_at']))}: {reminder['content']}"
            for reminder in self.database.list_pending_reminders(user_id, limit=20)
            if self._reminder_matches_query(reminder, query)
        ]

    def _assemble_retrieval_context(
        self,
        user_id: str,
        hits: list[SearchHit],
        plan: RetrievalPlan,
        query: str,
    ) -> str:
        """Build the final answer context only from pre-approved sources."""

        note_hits = [
            hit
            for hit in hits
            if self._result_kind(hit.note) not in {"file", "link", "image"}
        ][:RETRIEVAL_CONTEXT_HIT_BUDGET]
        document_hits = [
            hit
            for hit in hits
            if self._result_kind(hit.note) in {"file", "link", "image"}
        ][:RETRIEVAL_CONTEXT_HIT_BUDGET]
        # Media is stored as a note but has OCR/vision/file evidence, so it
        # uses the document budget. A query that only found a different allowed
        # kind may still receive up to the global final candidate cap.
        if not note_hits and not document_hits:
            note_hits = hits[:RETRIEVAL_CONTEXT_HIT_BUDGET]
        return self._context_assembler.assemble(
            sources=plan.sources,
            conversation=self._retrieval_conversation_context(user_id),
            notes_context=(
                self.search.build_context(note_hits)
                if RetrievalSource.NOTES in plan.sources
                else ""
            ),
            documents_context=(
                self.search.build_context(document_hits)
                if RetrievalSource.DOCUMENTS in plan.sources
                else ""
            ),
            memories=(
                self._retrieval_memory_context(user_id, query)
                if RetrievalSource.LONG_TERM_MEMORY in plan.sources
                else ()
            ),
            reminders=(
                self._retrieval_reminder_context(user_id, query)
                if RetrievalSource.REMINDERS in plan.sources
                else ()
            ),
        )

    def _conversation_context_text(
        self,
        user_id: str,
        *,
        include_memories: bool = True,
        max_turns: int = 12,
    ) -> str:
        """r184: a search rewrite asks for include_memories=False and only the
        last few turns -- on 12/8 「…」 was rewritten with every learned
        shortcut and reminder habit in it (「…
」)."""

        if not hasattr(self.database, "recent_conversation"):
            return ""
        turns = self._since_reset(user_id, self.database.recent_conversation(
            user_id, max_turns, max_age_seconds=self.settings.conversation_context_ttl_seconds
        ))
        labels = {"user": "使用者", "assistant": "助理", "memory": "已保存內容"}
        context_lines: list[str] = []
        for turn in turns:
            role = str(turn["role"])
            content = str(turn["content"])
            if role == "assistant":
                content = self._sanitize_internal_response(content)
            # r173: a long reply no longer pushes earlier turns out.
            if len(content) > TURN_CHARS:
                content = content[:TURN_CHARS] + "…"
            context_lines.append(f"{labels.get(role, role)}：{content}")
        memories = self._memory_context(user_id) if include_memories else ""
        context = memories + "\n".join(context_lines)
        if hasattr(self.database, "get_active_assistant_task"):
            task = self.database.get_active_assistant_task(user_id)
            if task is not None:
                context += (
                    "\n目前進行中的工具："
                    f"{task['task_type']}；已收集欄位："
                    f"{json.dumps(task['slots'], ensure_ascii=False)}；"
                    f"尚缺欄位：{json.dumps(task['missing_slots'], ensure_ascii=False)}"
                )
        active_search = self._active_search(user_id)
        if active_search is not None:
            context += (
                "\n目前進行中的搜尋："
                f"目標={active_search.get('query') or active_search.get('request') or ''}；"
                f"類型={active_search.get('target_kind') or 'unknown'}；"
                f"需要傳回原始內容={bool(active_search.get('wants_delivery'))}；"
                f"狀態={active_search.get('status') or 'awaiting_refinement'}。"
                "目前訊息若是在補充這個目標的內容、名稱、人物、時間或外觀，"
                "relation 應為 continuation 或 correction。"
            )
        pending_clarification = self._pending_clarification(user_id)
        if pending_clarification is not None:
            # Wrapped in <pending_question> so ROUTING_EVIDENCE_RULES can
            # reference this exact tag by name as an explicit exception to
            # its own "treat every message as a new command" default --
            # a real 2026-09-02 production case showed a plain, untagged
            # paragraph here was not enough to reliably override that
            # default even though this block was confirmed to be correctly
            # injected (see app/prompts.py's ROUTING_EVIDENCE_RULES comment).
            context += (
                "\n<pending_question>\n"
                "你剛才問了這個問題，還在等待對方回答："
                f"「{pending_clarification.get('last_response', '')}」\n"
                "如果目前訊息是在回答這個問題（例如是/不是/對/不對/好/不要，"
                "或直接補充你問的資訊），不要再次判斷為 clarify 或 unknown，"
                "視為延續剛才的話題；intent 依實際內容判斷，relation 為 continuation。"
                "\n</pending_question>"
            )
        return context

    def _quoted_words(
        self, user_id: str, message: dict[str, Any], event: dict[str, Any]
    ) -> str:
        """r173: the message a LINE reply quotes, for every reading of the
        reply (the user, 11/29: 「…」). Nota's own
        (app/sent_messages.py), a saved note, or the user's earlier words; when
        none can be found, that it is a reply to something no longer there --
        so the reader asks instead of guessing. Empty for a message that
        quotes nothing."""

        quote_id = quoted_message_id(message)
        if not quote_id:
            return ""
        said = sent_messages.sent_text(self.database, self._line_target(user_id), quote_id)
        if said:
            return ("使用者這句話是用 LINE 的「回覆」回 Nota 之前傳的這則訊息：\n"
                    f"「{said[:QUOTE_CHARS]}」")
        note: dict[str, Any] | None = None
        try:
            if event.get("_quoted_note_id") is not None:
                note = self.database.get_note(int(event["_quoted_note_id"]), user_id)
            elif hasattr(self.database, "get_note_by_line_message"):
                note = self.database.get_note_by_line_message(quote_id, user_id)
        except Exception:
            note = None
        if note:
            what = str(note.get("summary") or note.get("original_text")
                       or note.get("file_name") or "")
            what = " ".join(what.split())[:QUOTE_CHARS]
            kind = _NOTE_KINDS.get(str(note.get("kind") or ""), "記事")
            return (f"使用者這句話是用 LINE 的「回覆」回一則存過的{kind}（#{note.get('id')}）：\n"
                    f"「{what}」")
        own = str(event.get("_quoted_message_text") or "").strip()
        if own:
            return f"使用者這句話是用 LINE 的「回覆」回自己之前說的：\n「{own[:QUOTE_CHARS]}」"
        return "（使用者這句話是用 LINE 的「回覆」回一則較早的訊息，但已經找不到那則的內容。）"

    def _memory_context(self, user_id: str) -> str:
        """r173: the long-term memories, put before the recent turns (they were
        after them, and the reader keeps the end of a long context: the
        memories stayed and the earliest of the turns went)."""

        context = ""
        if hasattr(self.database, "list_learned_memories"):
            memories = self.database.list_learned_memories(user_id, limit=20)  # r159: facts too
            durable = [
                memory
                for memory in memories
                if str(memory.get("kind") or "")
                in {"preference", "alias", "fact"}
            ]
            if durable:
                memory_lines = []
                for memory in durable:
                    key = str(memory.get("memory_key") or "").strip()
                    value = str(memory.get("memory_value") or "").strip()
                    evidence = str(memory.get("evidence_text") or "").strip()
                    description = value or evidence
                    if key and description and key != description:
                        memory_lines.append(f"- {key}：{description}")
                    elif description:
                        memory_lines.append(f"- {description}")
                if memory_lines:
                    block = "已確認的長期記憶：\n" + "\n".join(memory_lines)
                    context = block[:MEMORY_CHARS] + "\n\n"
        return context

    def _active_search(self, user_id: str) -> dict[str, Any] | None:
        if not hasattr(self.database, "get_conversation_context"):
            return None
        context = self.database.get_conversation_context(
            user_id,
            self._sender_scoped_key("active_search"),
            max_age_minutes=30,
        )
        if not context or context.get("status") not in {
            "awaiting_refinement",
            "ambiguous",
            "temporarily_unavailable",
        }:
            return None
        return context

    _TERMINAL_ACTION_STATUSES = frozenset(
        {"completed", "scheduled", "cancelled", "duplicate", "failed"}
    )

    def _pending_clarification(self, user_id: str) -> dict[str, Any] | None:
        """A clarifying question this assistant asked and has not yet resolved.

        Real 2026-09-01 production case: a direct-chat user answered the
        assistant's own open-ended clarifying question with a bare "…"
        (yes) and got the same generic clarify reply back again -- nothing
        told the model it had just asked this. active_task/active_search
        already get this treatment for their own structured follow-ups
        (see the blocks above); free-form "chat" clarifications never did.

        Originally gated on ``last_action_status == "clarifying"`` -- but a
        real 2026-09-02 reproduction (quote-reply to a note confirmation,
        followed by a bare "…" to the assistant's own follow-up question)
        showed that gate is too narrow in two ways: _handle_non_tool_dialogue
        passes the raw DialoguePolicy action string straight through as
        action_status (PolicyAction's literal is "clarify", not
        "clarifying" -- an exact-match check that only one of the two
        spellings could ever satisfy), and a "chat"-routed answer_question
        reply that can't ground a real answer and asks a follow-up question
        instead (e.g. "…")
        never gets any status resembling "clarify" at all. Enumerating every
        action_status that can produce a genuine follow-up question is the
        same whack-a-mole this project has repeatedly rejected elsewhere
        (e.g. r25); the actual general signal is simpler and matches what a
        human reader would use -- the assistant's last reply reads as an
        open question. So the gate is inverted: exclude only the labels that
        mean the action fully finished (nothing left to answer), and require
        the reply text itself to end in a question mark. This also means a
        currently-unknown future action_status that happens to end a reply
        in "？"/"?" is covered automatically, without touching this check.

        Reads dialogue_state, which _record_assistant_response() already
        writes unconditionally on every reply (r56) -- this is the first
        caller to use it for anything beyond the narrower reminder-referent
        gate in _last_reminder_referent(). A short TTL on purpose: this is
        meant to catch the very next reply, not license an unrelated later
        message to be read as still answering an old, abandoned question.
        """

        if not hasattr(self.database, "get_conversation_context"):
            return None
        state = self.database.get_conversation_context(
            user_id,
            self._sender_scoped_key("dialogue_state"),
            max_age_minutes=10,
        )
        if not state:
            return None
        if str(state.get("last_action_status") or "") in self._TERMINAL_ACTION_STATUSES:
            return None
        if not str(state.get("last_response") or "").rstrip().endswith(("？", "?")):
            return None
        return state

    def _set_active_search(
        self,
        user_id: str,
        *,
        request: str,
        query: str,
        target_kind: str,
        wants_delivery: bool,
        status: str,
        candidate_note_ids: list[int] | None = None,
        reason: str = "",
    ) -> None:
        if not hasattr(self.database, "set_conversation_context"):
            return
        self.database.set_conversation_context(
            user_id,
            self._sender_scoped_key("active_search"),
            {
                "request": request.strip()[:2000],
                "query": query.strip()[:1000],
                "target_kind": target_kind,
                "wants_delivery": bool(wants_delivery),
                "status": status,
                "candidate_note_ids": list(dict.fromkeys(candidate_note_ids or []))[:12],
                "reason": reason.strip()[:500],
            },
        )

    def _clear_active_search(self, user_id: str) -> None:
        if hasattr(self.database, "clear_conversation_context"):
            self.database.clear_conversation_context(
                user_id, self._sender_scoped_key("active_search")
            )

    @staticmethod
    def _merge_active_search_proposal(
        text: str,
        proposal: AssistantCommand,
        active_search: dict[str, Any],
    ) -> AssistantCommand:
        if proposal.intent != "search":
            return proposal
        if proposal.relation == "new_command":
            # A self-contained new command needs nothing merged in from the
            # stale active_search context (that is the whole point of
            # new_command), but its confidence still needs the same
            # structural-evidence floor _normalize_dialogue_proposal applies
            # for the exact same has_transfer_phrasing signal — that floor
            # is deliberately skipped there whenever active_search is not
            # None, on the assumption this merge function floors confidence
            # on its own for every case it touches. That assumption held for
            # the four relations below but never covered "new_command" at
            # all, so a real 2026-08-17 case (relation="new_command",
            # confidence=0.0, an active_search left over from an earlier,
            # unrelated failed query on the same topic) sailed through both
            # functions untouched and still hit DialoguePolicy.validate()'s
            # confidence gate.
            if has_transfer_phrasing(text.strip()):
                return proposal.model_copy(
                    update={"confidence": max(proposal.confidence, 0.95)}
                )
            return proposal
        if proposal.relation not in {
            "slot_answer",
            "correction",
            "continuation",
            "refer_back",
        }:
            return proposal
        previous = str(
            active_search.get("query") or active_search.get("request") or ""
        ).strip()
        addition = (proposal.query or text).strip()
        merged = " ".join(part for part in (previous, addition) if part)
        target_kind = str(active_search.get("target_kind") or proposal.target_kind)
        wants_delivery = bool(
            active_search.get("wants_delivery") or proposal.wants_delivery
        )
        return proposal.model_copy(
            update={
                "query": merged[:2000],
                "target_kind": target_kind,
                "wants_delivery": wants_delivery,
                "output_mode": "send_original" if wants_delivery else "text_only",
                "relation": "continuation",
                # Every other override in this file that rewrites relation
                # to a continuation-like value also floors confidence, so the
                # rewrite itself doesn't get silently rejected by the
                # downstream confidence gate — this merge (which runs after
                # _normalize_dialogue_proposal, right before
                # DialoguePolicy.validate()) had been missing that floor (r29).
                "confidence": max(proposal.confidence, 0.85),
            }
        )

    def _remember_artifact(
        self,
        user_id: str,
        note_id: int,
        kind: str,
        *,
        query: str = "",
    ) -> None:
        if hasattr(self.database, "get_note_for_user"):
            note = self.database.get_note_for_user(note_id, user_id)
            if note is None:
                return
        if hasattr(self.database, "set_dialogue_reference"):
            self.database.set_dialogue_reference(
                user_id=user_id,
                reference_key=self._sender_scoped_key("last_artifact"),
                note_id=note_id,
                payload={"kind": kind, "query": query.strip()[:500]},
                ttl_minutes=24 * 60,
            )
        elif hasattr(self.database, "set_conversation_context"):
            self.database.set_conversation_context(
                user_id,
                self._sender_scoped_key("last_artifact"),
                {"note_id": note_id, "kind": kind, "query": query.strip()[:500]},
            )

    def _refresh_quoted_note_referent(self, user_id: str, note_id: int) -> None:
        """Re-anchor last_artifact to a note the sender just quote-replied to.

        main.py resolves quotedMessageId against outbound_note_messages (the
        bot's own note-confirmation sends) before the job reaches run_job,
        for both direct and group chats through this same code path.
        Refreshing last_artifact lets every existing "this/that" follow-up
        consumer (_current_referent, delivery phrases, editing) resolve the
        quoted note without a parallel resolution mechanism.
        """
        if not hasattr(self.database, "get_note_for_user"):
            return
        note = self.database.get_note_for_user(note_id, user_id)
        if note is None:
            return
        self._remember_artifact(user_id, note_id, self._result_kind(note) or "note")

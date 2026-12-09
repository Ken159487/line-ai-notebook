"""What was said before the recent conversation, kept as a short summary
(r158).

The model reading a message sees the last twelve turns within a day
(_conversation_context_text); anything older was gone. From the open-source
comparison of 2026-11-28 (docs/ai/OSS_COMPARISON_2026-11-28.md): CowAgent,
AstrBot and the n3d1117 Telegram bot summarize the older part of a
conversation instead of dropping it. Here:

- Once eight turns have left that window (or any have, and a day has
  passed), the text model writes the summary again from the one before and
  those turns: at most eight points, each with its date.
- The summary goes to the reader only (_read_message), under its own
  heading that says to use it when the message points back -- not to the
  search rewrite (r156: an unrelated topic there spoils the query).
- It is asked for after the reply has started, in the background, and never
  holds a message up; a failure leaves the summary as it was.
- Kept two weeks after the last turn it covers. 「…」 (a later
  release) clears it.

The summary is Nota's own working note, never shown to the user as a fact.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from typing import Any

LOGGER = logging.getLogger(__name__)

EARLIER_KEY = "earlier_summary"
# The window the reader sees as turns (ConversationContext._conversation_context_text).
RECENT_TURNS = 12
# Turns gone from that window before the summary is written again.
SUMMARY_AFTER = 8
# How far back the summary reaches, and how long it is kept.
SUMMARY_DAYS = 14
POOL_TURNS = 60
# What one call reads: each turn cut to this, the whole to that.
TURN_CHARS = 300
TURNS_CHARS = 6000
# Room for the summary in the reader's context (understanding_prompt keeps
# the last 4,000 characters).
CONTEXT_CHARS = 4000
DELAY_SECONDS = 3.0
HEADING = "較早的對話摘要（只有使用者這句話提到以前的事時才用）："
# r159: facts about the user, proposed with the summary and kept as learned
# memories (shown to the reader as 已確認的長期記憶, listed by 「…」).
FACT_KIND = "fact"
NEW_FACTS = 3
MAX_FACTS = 30
SAME_FACT = 0.7
_COMMAND_RE = re.compile(r"提醒|叫我|記下|記起來|存起來|幫我|找|刪|傳給|設定|記帳|取消")
_PLAIN_RE = re.compile(r"[\s，,。.!！?？、：:；;「」『』\"'（）()～~…-]+")


def _moment(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def with_earlier(summary: str, context: str) -> str:
    """The reader's context: the summary first, then as much of the recent
    conversation as fits."""

    summary = summary.strip()
    if not summary:
        return context
    block = f"{HEADING}\n{summary}"
    room = max(0, CONTEXT_CHARS - len(block) - 2)
    recent = context[-room:] if room else ""
    return f"{block}\n\n{recent}".rstrip() if recent else block


class EarlierConversation:
    """Mixed into Processor; uses self.database, self.settings, self.gemini."""

    def _earlier_summary(self, user_id: str) -> str:
        if not hasattr(self.database, "get_conversation_context"):
            return ""
        state = self.database.get_conversation_context(
            user_id, EARLIER_KEY, max_age_minutes=SUMMARY_DAYS * 24 * 60
        )
        return str((state or {}).get("summary") or "").strip()

    def _turns_to_summarize(
        self, user_id: str, now: datetime | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        """(the summary so far, the turns it does not cover that the reader
        no longer sees), when it is time to write it again; else ('', [])."""

        if not hasattr(self.database, "recent_conversation"):
            return "", []
        now = now or datetime.now(UTC)
        pool = self.database.recent_conversation(
            user_id, POOL_TURNS, max_age_seconds=SUMMARY_DAYS * 24 * 60 * 60
        )
        since_reset = getattr(self, "_since_reset", None)
        if callable(since_reset):  # r164: nothing from before 「…」
            pool = since_reset(user_id, pool)
        ttl = timedelta(seconds=self.settings.conversation_context_ttl_seconds)
        window = [
            turn for turn in pool[-RECENT_TURNS:]
            if (_moment(turn.get("created_at")) or now) >= now - ttl
        ]
        seen = {id(turn) for turn in window}
        state = self.database.get_conversation_context(
            user_id, EARLIER_KEY, max_age_minutes=SUMMARY_DAYS * 24 * 60
        ) if hasattr(self.database, "get_conversation_context") else None
        through = _moment((state or {}).get("through")) if state else None
        gone = [
            turn for turn in pool
            if id(turn) not in seen
            and str(turn.get("content") or "").strip()
            and (through is None or (_moment(turn.get("created_at")) or now) > through)
        ]
        if not gone:
            return "", []
        oldest = _moment(gone[0].get("created_at")) or now
        if len(gone) < SUMMARY_AFTER and not (len(gone) >= 2 and now - oldest >= ttl):
            return "", []
        return str((state or {}).get("summary") or ""), gone

    def _schedule_earlier_summary(self, user_id: str) -> None:
        """r158: write the summary again in the background when it is due."""

        summarize = getattr(getattr(self, "gemini", None), "summarize_conversation", None)
        if not callable(summarize):
            return
        running = getattr(self, "_summarizing", None)
        if running is None:
            running = self._summarizing = set()
        if user_id in running:
            return
        try:
            previous, gone = self._turns_to_summarize(user_id)
        except Exception:
            LOGGER.warning("Could not check the earlier conversation", exc_info=True)
            return
        if not gone:
            return
        running.add(user_id)
        try:
            task = asyncio.create_task(
                self._summarize_earlier(user_id, previous, gone), name="earlier-summary"
            )
        except RuntimeError:
            running.discard(user_id)
            return
        tasks = getattr(self, "_summary_tasks", None)
        if tasks is None:
            tasks = self._summary_tasks = set()
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _summarize_earlier(
        self, user_id: str, previous: str, gone: list[dict[str, Any]], *,
        delay: float = DELAY_SECONDS,
    ) -> str:
        """Ask for the summary (after the reply has gone) and keep it."""

        started = datetime.now(UTC)
        try:
            if delay:
                await asyncio.sleep(delay)
            labels = {"user": "使用者", "assistant": "Nota"}
            lines: list[str] = []
            for turn in gone:
                role = labels.get(str(turn.get("role")))
                if role is None:
                    continue
                moment = _moment(turn.get("created_at"))
                when = moment.astimezone(_taipei()).strftime("%m/%d %H:%M") if moment else ""
                content = " ".join(str(turn.get("content") or "").split())[:TURN_CHARS]
                lines.append(f"{when} {role}：{content}")
            turns = "\n".join(lines)[-TURNS_CHARS:]
            if not turns:
                return ""
            result = await self.gemini.summarize_conversation(previous, turns)
            reset_at = getattr(self, "_reset_at", None)
            reset = reset_at(user_id) if callable(reset_at) else None
            if reset is not None and reset >= started:
                # r165: 「…」 came while this was being written -- what
                # it summarizes is what the user asked to stop using.
                return ""
            points = [
                " ".join(str(point).split())[:80]
                for point in list(getattr(result, "points", []) or [])[:8]
                if str(point).strip()
            ]
            self._keep_facts(user_id, list(getattr(result, "facts", []) or []), gone)
            if not points:
                return ""
            summary = "\n".join(f"- {point}" for point in points)
            self.database.set_conversation_context(
                user_id,
                EARLIER_KEY,
                {
                    "summary": summary,
                    "through": str(_moment(gone[-1].get("created_at")) or datetime.now(UTC)),
                },
            )
            return summary
        except Exception:
            LOGGER.warning("The earlier conversation was not summarized", exc_info=True)
            return ""
        finally:
            getattr(self, "_summarizing", set()).discard(user_id)

    def _own_facts(self, user_id: str) -> list[dict[str, Any]]:
        if not hasattr(self.database, "list_learned_memories"):
            return []
        return [
            memory for memory in self.database.list_learned_memories(user_id, limit=100)
            if memory.get("kind") == FACT_KIND and str(memory.get("memory_value") or "").strip()
        ]

    def _keep_facts(self, user_id: str, proposed: list[Any], gone: list[dict[str, Any]]) -> int:
        """r159: the model's facts that the program can stand behind, kept.

        Each must quote the user's own words in these turns (not Nota's), say
        no time (a plan, not a fact) and give no order to Nota. A fact much
        like one kept is that one again (it is reinforced, not added). Only a
        chat with one person: in a group the turns do not say who spoke."""

        if not str(user_id).startswith("U") or not hasattr(self.database, "upsert_learned_memory"):
            return 0
        said = _plain(" ".join(
            str(turn.get("content") or "") for turn in gone if turn.get("role") == "user"
        ))
        if not said:
            return 0
        from app.reminders import extract_temporal_fragments

        held = self._own_facts(user_id)
        kept = 0
        for item in proposed[:NEW_FACTS]:
            fact = " ".join(str(getattr(item, "fact", "") or "").split())[:60]
            quote = " ".join(str(getattr(item, "quote", "") or "").split())[:60]
            plain = _plain(quote)
            if not fact or len(plain) < 2 or plain not in said or _COMMAND_RE.search(quote):
                continue
            if not _shares_words(fact, quote):
                continue
            pieces = extract_temporal_fragments(quote)
            if pieces.date_text or pieces.clock_text or pieces.relative_text:
                continue
            same = next((
                memory for memory in held
                if SequenceMatcher(None, _plain(str(memory.get("memory_value"))),
                                   _plain(fact)).ratio() >= SAME_FACT
            ), None)
            if same is None and len(held) >= MAX_FACTS:
                continue
            try:
                stored = self.database.upsert_learned_memory(
                    user_id,
                    kind=FACT_KIND,
                    key=str(same.get("memory_key")) if same else fact[:40],
                    value=fact,
                    evidence_text=quote,
                    confidence=0.75,
                )
            except Exception:
                LOGGER.warning("A fact was not kept", exc_info=True)
                continue
            if same is None:
                held.append(stored)
            kept += 1
        return kept


def _plain(text: str) -> str:
    return _PLAIN_RE.sub("", text).lower()


def _shares_words(fact: str, quote: str) -> bool:
    """The fact says something the quote says: two characters in a row."""

    plain = _plain(quote)
    pairs = {plain[i:i + 2] for i in range(len(plain) - 1)}
    return any(pair in _plain(fact) for pair in pairs)


def _taipei() -> Any:
    from app.reminders import TAIPEI

    return TAIPEI

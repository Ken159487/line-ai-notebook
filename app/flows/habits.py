"""Each user's own habits, kept and used (r144; the words are read in app.habits).

- The time a part of day means: learned from reminders said with both
  (「…」 twice or more, mostly the same time) or taught (「…
」); used when a reminder names only the part of day (「…
」), with a note on the card saying so and how to change it.
- Their own words (「…」): kept as a learned
  memory, which the cloud reader sees with the conversation, and added to a
  search that uses the word.
- 「…」 lists them; 「…」「…」 forget one.

Kept per person: in a group each member's own (by LINE user id)."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from app import cards
from app.habits import (
    LEARN_AFTER,
    SHARE,
    HabitRequest,
    clock_text,
    habit_request,
    period_in,
)
from app.reminder_repeat import clock_of
from app.reminders import (
    TAIPEI,
    ReminderCommand,
    extract_temporal_fragments,
    parse_reminder_command,
)

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

_PREFIX = "習慣："
PERIOD_ORDER = ("凌晨", "早上", "中午", "下午", "傍晚", "晚上")


def _norm(text: str) -> str:
    """The databases' own key normalization (letters and digits, lowercased)."""

    return "".join(character.lower() for character in text if character.isalnum())[:300]


class Habits:
    # --- whose, and where kept -------------------------------------------------------

    def _habit_owner(self) -> str:
        """In a group, the member who spoke; "" in a private chat (the chat is theirs)."""

        source = (self._current_event or {}).get("source") or {}
        if source.get("type") in {"group", "room"}:
            return str(source.get("userId") or "")
        return ""

    def _habit_who(self) -> str:
        owner = self._habit_owner()
        return f"成員 {owner} " if owner else ""

    def _time_key(self, period: str) -> str:
        return f"{_PREFIX}{self._habit_who()}{period}的提醒時間"

    def _word_key(self, word: str) -> str:
        return f"{_PREFIX}{self._habit_who()}用語「{word}」"

    def _own_habits(self, user_id: str) -> list[dict[str, Any]]:
        if not hasattr(self.database, "list_learned_memories"):
            return []
        who = self._habit_who()
        mine, members = _norm(f"{_PREFIX}{who}"), _norm(f"{_PREFIX}成員")
        found = []
        for memory in self.database.list_learned_memories(user_id, limit=100):
            key = str(memory.get("normalized_key") or "")
            if str(memory.get("kind") or "") != "preference" or not key.startswith(mine):
                continue
            if not who and key.startswith(members):
                continue  # a group member's, not the chat's own
            found.append(memory)
        return found

    def _habit_memory(self, user_id: str, key: str) -> dict[str, Any] | None:
        wanted = _norm(key)
        return next((m for m in self._own_habits(user_id)
                     if str(m.get("normalized_key") or "") == wanted), None)

    # --- the time a part of day means ------------------------------------------------

    @staticmethod
    def _time_facts(memory: dict[str, Any] | None) -> dict[str, Any]:
        try:
            facts = json.loads(str((memory or {}).get("evidence_text") or "{}"))
        except json.JSONDecodeError:
            facts = {}
        return {"taught": str(facts.get("taught") or ""), "seen": dict(facts.get("seen") or {})}

    def _save_time(self, user_id: str, period: str, facts: dict[str, Any]) -> None:
        """One memory per part of day: a readable value (the cloud reader sees
        it with the conversation) and, as its evidence, the counts."""

        usual = self._usual_from(facts)
        value = (f"{period}提醒時間 {usual[0]}" + ("（使用者指定）" if usual[1] == "taught"
                                                   else "（使用者常用）")
                 if usual else "")
        self.database.upsert_learned_memory(
            user_id,
            kind="preference",
            key=self._time_key(period),
            value=value,
            evidence_text=json.dumps(facts, ensure_ascii=False, sort_keys=True),
            confidence=1.0,
        )

    @staticmethod
    def _usual_from(facts: dict[str, Any]) -> tuple[str, str] | None:
        if facts.get("taught"):
            return str(facts["taught"]), "taught"
        seen = {clock: int(count) for clock, count in dict(facts.get("seen") or {}).items()}
        if not seen:
            return None
        clock, count = max(seen.items(), key=lambda item: item[1])
        if count >= LEARN_AFTER and count / sum(seen.values()) >= SHARE:
            return clock, "learned"
        return None

    def _usual_time(self, user_id: str, period: str) -> tuple[int, int, str] | None:
        usual = self._usual_from(self._time_facts(
            self._habit_memory(user_id, self._time_key(period))))
        if usual is None:
            return None
        hour, minute = (int(part) for part in usual[0].split(":"))
        return hour, minute, usual[1]

    def _observe_time(self, user_id: str, text: str, reminder: dict[str, Any]) -> None:
        """A reminder said with both a part of day and a clock (「…」) is
        one more sign of what that part of day means to whoever said it."""

        try:
            pieces = extract_temporal_fragments(text)
            period = period_in(pieces.period_text)
            if not period or not pieces.clock_text or pieces.relative_text:
                return
            due = datetime.fromisoformat(str(reminder["due_at"])).astimezone(TAIPEI)
            facts = self._time_facts(self._habit_memory(user_id, self._time_key(period)))
            clock = clock_text(due.hour, due.minute)
            facts["seen"][clock] = int(facts["seen"].get(clock, 0)) + 1
            self._save_time(user_id, period, facts)
        except Exception:
            LOGGER.debug("Habit not observed", exc_info=True)

    def _command_at_usual_time(
        self, user_id: str, text: str, command: ReminderCommand
    ) -> tuple[ReminderCommand, str] | None:
        """「…」 with no clock: at the time their 早上 means,
        and the words saying so."""

        pieces = extract_temporal_fragments(text)
        period = period_in(pieces.period_text)
        if not period or pieces.clock_text or pieces.relative_text:
            return None
        usual = self._usual_time(user_id, period)
        if usual is None:
            return None
        hour, minute, how = usual
        said = pieces.period_text
        rebuilt = text.replace(said, f"{said}{hour % 12 or 12}點{minute}分", 1)
        found = parse_reminder_command(rebuilt)
        if found.action != "set" or found.due_at is None or not found.content:
            return None
        local = found.due_at.astimezone(TAIPEI)
        if (local.hour, local.minute) != (hour, minute):
            return None
        why = "你指定的" if how == "taught" else "你常用的"
        return found, (f"用{why}{period}時間 {clock_text(hour, minute)}；要改就說「改成8點」，"
                       f"不要這個習慣就說「忘記{period}的習慣」")

    # --- their own words -------------------------------------------------------------

    def _own_words(self, user_id: str) -> dict[str, str]:
        words: dict[str, str] = {}
        for memory in self._own_habits(user_id):
            key = str(memory.get("memory_key") or "")
            value = str(memory.get("memory_value") or memory.get("value") or "")
            if "用語「" in key and value:
                words[key.split("用語「", 1)[1].rstrip("」")] = value
        return words

    def _with_personal_words(self, user_id: str, text: str) -> str:
        """…"""

        try:
            meanings = [meaning for word, meaning in self._own_words(user_id).items()
                        if word in text and meaning not in text]
        except Exception:
            LOGGER.debug("Personal words not read", exc_info=True)
            return text
        return " ".join([text, *meanings]) if meanings else text

    # --- the requests ----------------------------------------------------------------

    def _is_habit_message(self, user_id: str, text: str) -> bool:
        """For the routing: a message the habits will answer (「…」 is
        not one unless 帶傘 is one of their words)."""

        request = habit_request(text)
        if request is None:
            return False
        if request.action != "forget" or request.everything or request.period:
            return True
        try:
            return request.word in self._own_words(user_id) or bool(
                self._facts_named(user_id, request.word)
            )
        except Exception:
            return False

    def _facts_named(self, user_id: str, words: str) -> list[dict[str, Any]]:
        """r159: the kept facts 「…」 names."""

        plain = _norm(words)
        if len(plain) < 2:
            return []
        return [
            memory for memory in self._own_facts(user_id)
            if plain in _norm(str(memory.get("memory_value") or ""))
            or plain in _norm(str(memory.get("evidence_text") or ""))
        ]

    async def _handle_habit_request(
        self, user_id: str, text: str, request: HabitRequest
    ) -> bool:
        if request.action == "list":
            await self._show_habits(user_id)
            return True
        if request.action == "teach_time":
            clock = clock_of(f"{request.period}{request.clock}")
            if clock is None:
                return False
            facts = self._time_facts(self._habit_memory(user_id, self._time_key(request.period)))
            facts["taught"] = clock_text(*clock)
            self._save_time(user_id, request.period, facts)
            await self._respond(
                user_id,
                f"好，記住了：你說「{request.period}」提醒，就是 {clock_text(*clock)}。\n"
                f"之後說「明天{request.period}提醒我…」就直接設在這個時間。",
                intent="habit", action_status="completed",
            )
            return True
        if request.action == "teach_word":
            self.database.upsert_learned_memory(
                user_id, kind="preference", key=self._word_key(request.word),
                value=request.meaning, evidence_text=text, confidence=1.0,
            )
            await self._respond(
                user_id,
                f"好，記住了：你說「{request.word}」，指的是「{request.meaning}」。",
                intent="habit", action_status="completed",
            )
            return True
        return await self._forget_habit(user_id, request)

    async def _forget_habit(self, user_id: str, request: HabitRequest) -> bool:
        periods = [period for period in PERIOD_ORDER
                   if (request.everything or request.period == period)
                   and self._usual_time(user_id, period) is not None]
        words = [word for word in self._own_words(user_id)
                 if request.everything or word == request.word]
        # One fact at a time, by its words: 「…」 leaves them.
        facts = self._facts_named(user_id, request.word) if request.word and not words else []
        if not periods and not words and not facts:
            if request.everything or request.period:
                await self._respond(user_id, "目前沒有記住這個習慣。",
                                    intent="habit", action_status="completed")
                return True
            return False  # 「…」: not about a habit
        for period in periods:
            self._save_time(user_id, period, {"taught": "", "seen": {}})
        for word in words:
            self.database.upsert_learned_memory(
                user_id, kind="preference", key=self._word_key(word), value="",
                evidence_text=f"忘記「{word}」", confidence=1.0,
            )
        for fact in facts:
            self.database.retract_learned_memories(user_id, str(fact.get("memory_key") or ""))
        forgotten = [f"{period}的時間" for period in periods] + [f"「{word}」" for word in words]
        forgotten += [f"「{fact.get('memory_value')}」" for fact in facts]
        await self._respond(user_id, f"好，已經忘記{'、'.join(forgotten)}。",
                            intent="habit", action_status="completed")
        return True

    async def _show_habits(self, user_id: str) -> None:
        times = []
        for period in PERIOD_ORDER:
            usual = self._usual_time(user_id, period)
            if usual is not None:
                hour, minute, how = usual
                note = "你指定的" if how == "taught" else "你常用的"
                times.append((period, f"{clock_text(hour, minute)}（{note}）"))
        words = sorted(self._own_words(user_id).items())
        facts = [str(fact.get("memory_value") or "") for fact in self._own_facts(user_id)]
        lines = ["你的習慣："] if times or words else [] if facts else ["目前還沒有記住你的習慣。"]
        lines += [f"・{period}提醒：{value}" for period, value in times]
        lines += [f"・「{word}」是指：{meaning}" for word, meaning in words]
        if facts:
            lines += ["你說過的事："] + [f"・{fact}" for fact in facts]
        await self._respond(
            user_id, "\n".join(lines), intent="habit", action_status="completed",
            card=cards.habits_list(times=times, words=words, facts=facts,
                                   icon_base=self.settings.public_base_url),
        )

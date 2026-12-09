"""…"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

from app import cards
from app.calendar_event import added_to_calendar
from app.dialogue import (
    normalize_reminder_content,
    reminder_confirmation,
    reminder_wording,
)
from app.group_context import remove_person_from_text
from app.reminder_repeat import (
    RepeatRequest,
    RepeatRule,
    clock_label,
    clock_of,
    days_answer,
    period_of,
    reminder_repeat,
)
from app.reminders import (
    TAIPEI,
    ReminderCommand,
    format_due_at,
)

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")



class ReminderCards:
    @staticmethod
    def _repeat_label(reminder: dict[str, Any] | None) -> str:
        """「…」 for a repeating reminder, "" for a one-off (r115)."""

        rule = reminder_repeat(reminder)
        return rule.label() if rule else ""

    @classmethod
    def _series_note(cls, reminder: dict[str, Any]) -> str:
        """「…」 after a listed reminder that repeats."""

        label = cls._repeat_label(reminder)
        return f"（{label}）" if label else ""

    def _cancelled_card(self, reminder: dict[str, Any]) -> dict[str, Any] | None:
        return self._action_card(
            "reminder_cancelled",
            content=reminder_wording(str(reminder.get("content") or "")),
            repeat=self._repeat_label(reminder),
            reminder_id=int(reminder["id"]),
            due=self._cancelled_due_label(reminder),
        )

    @classmethod
    def _cancelled_due_label(cls, reminder: dict[str, Any]) -> str:
        """r135: when the cancelled reminder was for -- which one it was."""

        if cls._repeat_label(reminder) or not reminder.get("due_at"):
            return ""
        try:
            return format_due_at(reminder["due_at"])
        except (TypeError, ValueError):
            return ""

    @classmethod
    def _cancelled_text(cls, reminder: dict[str, Any]) -> str:
        what = reminder_wording(str(reminder.get("content") or ""))
        if cls._repeat_label(reminder):
            return f"已停止重複提醒：{what}{cls._series_note(reminder)}。"
        due = cls._cancelled_due_label(reminder)
        return f"好，已取消{due}的{what}提醒。" if due else f"已取消提醒：{what}。"

    def _reminder_list_card(
        self, reminders: list[dict[str, Any]], **titles: Any
    ) -> dict[str, Any] | None:
        """r121: 「…」 as a card. r122: also 「…」 (whose items
        may be tasks: a title, possibly all day) and the empty list."""

        try:
            items = []
            for item in reminders:
                when = item.get("due_at") or item.get("start_at")
                items.append(
                    {
                        "when": "全天" if item.get("all_day") or not when else format_due_at(when),
                        "content": str(item.get("content") or item.get("title") or ""),
                        "repeat": self._repeat_label(item),
                        "id": int(item["id"]) if item.get("id") is not None else "",
                    }
                )
            return cards.reminder_list(
                items=items, icon_base=self.settings.public_base_url, **titles
            )
        except Exception:
            LOGGER.warning("Could not build the reminder list card; sending the text",
                           exc_info=True)
            return None

    async def _repeat_reminder(
        self, user_id: str, message: dict[str, Any], text: str, request: RepeatRequest
    ) -> None:
        """r115: set a repeating reminder; one row is the whole series (see
        app/reminder_repeat.py). r116: a request missing only its time or
        what to remind is kept as a task, so the next message (「…」,
        「…」) completes it, as for a one-off."""

        if request.missing == "unsupported":
            reply = (
                "重複提醒目前可以設定每天、平日、週末、每週幾和每月幾號，例如：\n"
                "・每天早上8點提醒我吃藥\n・每週一三五晚上8點提醒我去健身房"
            )
            await self._respond(
                user_id, reply, intent="create_reminder", action_status="unavailable"
            )
            return
        days = request.rule or request.draft
        if (request.missing == "day" or days is None) and not request.every:
            which = "每月幾號" if "月" in request.days_label else "每週幾"
            reply = (
                f"要{which}提醒你呢？例如：\n"
                "・每週一晚上9點提醒我倒垃圾\n・每月5號早上9點提醒我繳房租"
            )
            await self._respond(
                user_id, reply, intent="create_reminder", action_status="clarifying"
            )
            return
        person = self._current_person_target()
        person_name = str((person or {}).get("display_name") or "").strip()
        if days is None:
            # r140: 「…」 -- only the day is missing;
            # the clock and what to remind wait in the task with it.
            hour, minute = request.clock or (0, 0)
            repeat: dict[str, Any] = {"every": request.every, "hour": hour, "minute": minute}
        else:
            repeat = days.as_dict()
        slots = {
            "content": normalize_reminder_content(
                remove_person_from_text(request.content, person_name)
            ),
            "original_text": text,
            "repeat": repeat,
            "repeat_after": (request.after or datetime.now(TAIPEI)).isoformat(),
            "period_text": request.period,
            "target_user_id": str((person or {}).get("user_id") or ""),
            "target_display_name": person_name,
            "target_name": person_name,
        }
        if days is None:
            missing = ["days"] + ([] if request.clock else ["due_at"])
        else:
            missing = [] if request.rule else ["due_at"]
        if not slots["content"]:
            missing.append("content")
        source_message_id = str(message.get("id") or "") or None
        if missing:
            self.database.start_assistant_task(
                user_id, "create_reminder", slots, missing, source_message_id
            )
            reply, card = self._series_prompt(slots, missing), None
            if missing == ["due_at"]:
                reply, card = self._time_choice_reply(str(slots["content"]), reply)
            await self._respond(
                user_id,
                reply,
                intent="create_reminder",
                action_status="collecting",
                card=card,
            )
            return
        task = self.database.get_active_assistant_task(user_id)
        if task is not None:
            # A whole new request replaces a half-finished one (r30).
            self.database.finish_assistant_task(int(task["id"]), user_id, "superseded")
        await self._set_series(user_id, source_message_id, slots)

    def _time_choice_reply(
        self, content: str, question: str
    ) -> tuple[str, dict[str, Any] | None]:
        """r149: when the model and Nota's own reader took two different
        times from the words (_time_choices), both are offered for the time
        just asked; the one tapped comes back as the user's answer.
        Otherwise the question as it was."""

        choices = list(getattr(self, "_time_choices", None) or [])
        if len(choices) != 2:
            return question, None
        recipient = self._reminder_target_label()
        what = f"提醒 {recipient} {content}" if recipient else f"提醒你{content}"
        reply = f"{what.rstrip()}的時間有兩種讀法：{choices[0]}，或{choices[1]}。要哪一個？"
        card = cards.time_choice(
            what=what.rstrip(), choices=choices, icon_base=self.settings.public_base_url
        )
        return reply, card

    def _series_prompt(self, slots: dict[str, Any], missing: list[str] | set[str]) -> str:
        """「…」 / 「…」"""

        rule = RepeatRule.from_dict(slots["repeat"])
        recipient = self._reminder_target_label()
        content = str(slots.get("content") or "")
        if "days" in missing:
            # r140: 「…」
            month = slots["repeat"].get("every") == "month"
            clock = (
                ""
                if "due_at" in missing
                else clock_label(int(slots["repeat"]["hour"]), int(slots["repeat"]["minute"]))
            )
            who = f" {recipient} " if recipient else "你"
            example = "例如「5號」「20號」" if month else "例如「週一」「一三五」「平日」"
            return f"好，{'每月幾號' if month else '每週幾'}{clock}提醒{who}{content}？{example}"
        if "due_at" in missing:
            days = rule.days_label() if rule else ""
            when = f"{days}{slots.get('period_text') or ''}幾點"
            if recipient:
                return f"好，{when}提醒 {recipient} {content}".rstrip() + "？"
            return f"好，{when}提醒你{content}？"
        label = rule.label() if rule else ""
        if recipient:
            return f"好，{label}要提醒 {recipient} 做什麼？"
        return f"好，{label}要提醒你做什麼？"

    async def _continue_series_task(
        self,
        user_id: str,
        message: dict[str, Any],
        text: str,
        task: dict[str, Any],
        slots: dict[str, Any],
        missing: set[str],
        person_name: str,
    ) -> bool:
        """r116: the answer to 「…」 -- a time (a period
        said earlier still counts: 「…」 then 「…」), then
        what to remind if that is missing too. r140: first the days, when
        the request named none (「…」 also brings the time)."""

        if "days" in missing:
            found = days_answer(text)
            if found is not None:
                every, month_day, days = found
                hour, minute = int(slots["repeat"]["hour"]), int(slots["repeat"]["minute"])
                if "due_at" in missing:
                    clock = clock_of(text, str(slots.get("period_text") or ""))
                    if clock is not None:
                        hour, minute = clock
                        missing.discard("due_at")
                slots["repeat"] = RepeatRule(
                    every, hour, minute, days=days, day=month_day
                ).as_dict()
                missing.discard("days")
            elif "due_at" in missing and (
                clock := clock_of(text, str(slots.get("period_text") or ""))
            ) is not None:
                # 「…」 before the day: kept; the day is still asked.
                slots["repeat"] = {**slots["repeat"], "hour": clock[0], "minute": clock[1]}
                missing.discard("due_at")
        elif "due_at" in missing:
            clock = clock_of(text, str(slots.get("period_text") or ""))
            if clock is not None:
                slots["repeat"] = {**slots["repeat"], "hour": clock[0], "minute": clock[1]}
                missing.discard("due_at")
            elif period_of(text):
                slots["period_text"] = period_of(text)
        elif "content" in missing:
            content = normalize_reminder_content(remove_person_from_text(text, person_name))
            if content:
                slots["content"] = content
                missing.discard("content")
        if missing:
            self.database.update_assistant_task(task["id"], user_id, slots, sorted(missing))
            await self._respond(
                user_id,
                self._series_prompt(slots, missing),
                intent="create_reminder",
                action_status="collecting",
            )
            return True
        self.database.finish_assistant_task(task["id"], user_id)
        source_message_id = task.get("source_line_message_id") or str(message.get("id") or "")
        return await self._set_series(user_id, source_message_id or None, slots)

    async def _set_series(
        self, user_id: str, source_message_id: str | None, slots: dict[str, Any]
    ) -> bool:
        rule = RepeatRule.from_dict(slots["repeat"])
        if rule is None:
            return False
        after = datetime.fromisoformat(str(slots["repeat_after"]))
        first_due = rule.next_after(max(after, datetime.now(TAIPEI)))
        content = str(slots["content"])
        reminder = self.database.create_reminder(
            user_id=user_id,
            source_line_message_id=source_message_id,
            content=content,
            due_at=first_due,
            original_time_text=str(slots.get("original_text") or ""),
            resolution={"repeat": rule.as_dict()},
            target_user_id=str(slots.get("target_user_id") or "") or None,
            target_display_name=str(slots.get("target_display_name") or "") or None,
            target_name=str(slots.get("target_name") or "") or None,
        )
        self._remember_reminder(
            user_id,
            reminder,
            ReminderCommand(
                "set",
                content=content,
                due_at=first_due,
                clock_hour=rule.hour,
                clock_minute=rule.minute,
            ),
            str(slots.get("original_text") or ""),
        )
        await self._respond(
            user_id,
            reminder_confirmation(
                format_due_at(reminder["due_at"]),
                reminder["content"],
                self._reminder_row_target_label(reminder),
                repeat=self._repeat_label(reminder),
            ),
            intent="create_reminder",
            action_status="completed",
            reminder_id=int(reminder["id"]),
            card=self._reminder_card(reminder),
        )
        return True

    def _reminder_card(
        self, reminder: dict[str, Any], *, updated: bool = False, habit: str = ""
    ) -> dict[str, Any] | None:
        """r106: the card for a set or moved reminder; None sends the text."""

        try:
            due = datetime.fromisoformat(str(reminder["due_at"]))
            if due.tzinfo is None:
                return None
            local = due.astimezone(TAIPEI)
            now = datetime.now(TAIPEI)
            relative = {0: "今天", 1: "明天", 2: "後天"}.get((local.date() - now.date()).days, "")
            weekday = "一二三四五六日"[local.weekday()]
            minutes = int((local - now).total_seconds() // 60)
            if minutes < 1:
                countdown = "馬上就到"
            elif minutes < 60:
                countdown = f"還有 {minutes} 分鐘"
            elif minutes < 24 * 60:
                hours, rest = divmod(minutes, 60)
                countdown = f"還有 {hours} 小時 {rest} 分" if rest else f"還有 {hours} 小時"
            else:
                days, rest = divmod(minutes, 24 * 60)
                countdown = f"還有 {days} 天 {rest // 60} 小時" if rest // 60 else f"還有 {days} 天"
            content = str(reminder.get("content") or "")
            links = self._extract_urls(content)
            wording = self._text_without_urls(content) if links else content
            what = normalize_reminder_content(wording).rstrip("。") or (
                "看這個連結" if links else "這件事"
            )
            minimum = now.strftime("%Y-%m-%dT%H:%M")
            repeat = self._repeat_label(reminder)
            if repeat:
                title = "重複提醒的時間已更改" if updated else "重複提醒已設定"
            else:
                title = "提醒時間已更改" if updated else "提醒已設定"
            offer_calendar = self._calendar_offer(reminder)
            return cards.reminder_set(
                title=title,
                repeat=repeat,
                day_label=f"{relative} {local.month}/{local.day}（{weekday}）".strip(),
                time_label=re.sub(
                    r"^(?:今天|明天|後天|\d+月\d+日)", "", format_due_at(due, now=now)
                ),
                countdown=countdown,
                what=what,
                links=links,
                target=self._reminder_row_target_label(reminder),
                reminder_id=int(reminder["id"]),
                picker_initial=max(local.strftime("%Y-%m-%dT%H:%M"), minimum),
                picker_minimum=minimum,
                icon_base=self.settings.public_base_url,
                calendar=offer_calendar,
                in_calendar=offer_calendar and added_to_calendar(reminder),
                habit=habit,
            )
        except Exception:
            LOGGER.warning("Could not build the reminder card; sending the text", exc_info=True)
            return None

"""The calendar subscription, and putting a reminder in or out of it (r139)."""

from __future__ import annotations

import logging
import re
from typing import Any

from app import cards
from app.calendar_event import (
    FEED_SEEN_DAYS,
    FEED_SEEN_KEY,
    feed_url,
    is_personal_chat,
    reminder_title,
)
from app.reminders import format_due_at

# Logged under the name these lines had before r141, so a search of the
# journal for app.processor still finds them.
LOGGER = logging.getLogger("app.processor")

# r128: asking for the calendar subscription -- 「…」「…」
# 「…」「…」 -- the whole message, nothing else.
CALENDAR_FEED_RE = re.compile(
    r"(?:請|麻煩)?(?:幫我|給我|我要|我想要?|怎麼|要怎麼|如何)?"
    r"(?:訂閱|同步(?:到)?|加入|加到|連到)?(?:我的)?"
    r"(?:Apple|apple|APPLE|iPhone|iphone|IPHONE|蘋果|手機|Google|google)?(?:的)?行事曆"
    r"(?:的)?(?:要?怎麼|如何)?(?:訂閱|同步)?(?:的)?(?:連結|網址)?"
    r"[?？。!！~～]*"
)
_CALENDAR_FEED_VERBS = (
    "訂閱", "同步", "加入", "加到", "連到", "連結", "網址",
    "放進", "放到", "加進", "匯入", "連動",  # r133: 「…」
)
def is_calendar_feed_request(text: str) -> bool:
    """「…」 and the like; a bare 「…」 is not one. r133: also
    worded more freely -- 「…」 -- but not a
    reminder about it (「…」)."""

    compact = re.sub(r"\s+", "", text)
    if not any(verb in compact for verb in _CALENDAR_FEED_VERBS):
        return False
    if CALENDAR_FEED_RE.fullmatch(compact):
        return True
    return (
        "行事曆" in compact
        and len(compact) <= 30
        and re.search(r"提醒我|叫我|通知我|[0-9一二三四五六七八九十]點", compact) is None
    )
# r139: taking a reminder out of the calendar, said -- 「…」
# 「…」「…」. The reminder itself stays.
_OUT = r"(?:移除|拿掉|移出|刪掉|刪除|拿出|去掉|拿走)"
_CALENDAR_REMOVE_RE = re.compile(
    rf"從(?:我的)?(?:手機|iPhone|iphone|蘋果|Google|google)?的?行事曆(?:裡|上|中)?面?{_OUT}"
    rf"|(?:不要|不用|別|不想)再?(?:放|加|同步)(?:進|到|入)?(?:我的)?(?:手機的?)?行事曆"
    rf"|行事曆(?:裡|上|中)?面?的?.{{0,12}}{_OUT}"
    rf"|{_OUT}.{{0,12}}行事曆"
    r"|取消(?:加入|加到|放進|同步到?|訂閱)(?:手機的?)?行事曆"
)
# Words around what a calendar request names: 「…」 -> 英文課本.
_CALENDAR_WORDS_RE = re.compile(
    r"請|麻煩|幫我|幫忙|我要|我想要?|可以|能不能|可不可以|把|將|的|提醒|這個|這則|這筆|那個"
    r"|那則|剛剛|剛才|也|再|都|加入|加到|加進|放進|放到|放入|放|同步到?|連到|匯入|移除|拿掉"
    r"|移出|刪掉|刪除|拿出|去掉|拿走|取消|不要|不用|別|不想|從|我的|手機|iPhone|iphone|蘋果"
    r"|Google|google|行事曆|裡面?|上面?|中|嗎|吧|呢|好|謝謝|一下|它|[?？。!！~～,，、]"
)
_CALENDAR_DEICTIC_RE = re.compile(r"這個|這則|這筆|剛剛|剛才|它|那個|那則|上面")
def calendar_request_kind(text: str) -> str:
    """r139: "remove" -- take a reminder out of the calendar; "add" -- put one
    in, or subscribe (is_calendar_feed_request); "" for anything else. A
    request that also cancels a reminder (「…」)
    is the reminder flow's: a cancelled reminder leaves the calendar anyway."""

    compact = re.sub(r"\s+", "", text)
    if "行事曆" in compact and len(compact) <= 40 and _CALENDAR_REMOVE_RE.search(compact):
        if re.search(r"取消[^行]{0,15}提醒", compact) or re.search(
            r"提醒我|叫我|通知我|[0-9一二三四五六七八九十]點", compact
        ):
            return ""
        return "remove"
    return "add" if is_calendar_feed_request(text) else ""


class CalendarSync:
    async def _calendar_feed(
        self, event: dict[str, Any], user_id: str, *, waiting: str = ""
    ) -> None:
        """r128: 「…」 -- this person's own subscription; a group gets
        none (its reminders are the group's, not one person's). r139:
        `waiting` names a reminder just added before subscribing."""

        source_type = str((event.get("source") or {}).get("type") or "user")
        if source_type in {"group", "room"} or not is_personal_chat(user_id):
            await self._respond(
                user_id,
                "群組不支援訂閱行事曆。想把自己的提醒放進手機行事曆，"
                "請在和 Nota 的一對一聊天裡說「訂閱行事曆」。",
                intent="calendar_feed",
                action_status="unavailable",
            )
            return
        url = feed_url(self.settings, user_id)
        if not url:
            await self._respond(
                user_id,
                "目前無法產生行事曆訂閱網址，請稍後再試。",
                intent="calendar_feed",
                action_status="unavailable",
            )
            return
        lead = f"「{waiting}」已經記下來，訂閱好就會出現在行事曆。\n" if waiting else ""
        await self._respond(
            user_id,
            f"{lead}這是你自己的行事曆訂閱：點「訂閱」，iPhone 會打開行事曆，按「尋找」再按"
            "「加入」。之後在提醒卡按「加入行事曆」，那則提醒就會出現在行事曆。"
            f"\n{url}",
            intent="calendar_feed",
            action_status="completed",
            card=cards.calendar_feed(
                feed_url=url,
                icon_base=self.settings.public_base_url,
                subscribed=self._calendar_subscribed(user_id),
                waiting=waiting,
            ),
        )

    def _calendar_subscribed(self, user_id: str) -> bool:
        """r129: a calendar has fetched this person's feed lately."""

        try:
            seen = self.database.get_conversation_context(
                user_id, FEED_SEEN_KEY, max_age_minutes=FEED_SEEN_DAYS * 24 * 60
            )
        except Exception:
            LOGGER.warning("Could not read the calendar subscription", exc_info=True)
            return False
        return seen is not None

    def _calendar_offer(self, reminder: dict[str, Any]) -> bool:
        """r129: 加入行事曆 on a reminder card -- only in a person's own chat;
        a group's reminders never go to anyone's calendar. r130: the button is
        always there; tapping it asks Nota whether it is subscribed."""

        return is_personal_chat(str(reminder.get("user_id") or ""))

    async def _set_calendar(
        self, event: dict[str, Any], user_id: str, reminder_id: int, *, added: bool
    ) -> None:
        """r139: 加入行事曆 / 從行事曆移除 -- the card's button or said. Only
        this puts a reminder in the calendar (r130 answered 「…」
        because the subscription took every reminder). Added before
        subscribing: the subscription card, saying it waits there."""

        if not is_personal_chat(user_id):
            await self._calendar_feed(event, user_id)
            return
        reminder = self.database.get_reminder(reminder_id, user_id)
        if reminder is None or reminder.get("status") == "cancelled":
            await self._respond(
                user_id,
                "這個提醒已經取消了，"
                + ("所以不會放進行事曆。" if added else "行事曆裡也不會再有它。"),
                intent="calendar_feed",
                action_status="unavailable",
            )
            return
        if reminder.get("status") not in {"scheduled", "queued", "sending"}:
            # r131: the calendar holds only what is still to come.
            await self._respond(
                user_id,
                "這個提醒已經提醒過了，"
                + ("行事曆只會放還沒到的提醒。" if added else "行事曆裡也已經沒有它。"),
                intent="calendar_feed",
                action_status="unavailable",
            )
            return
        updated = self.database.set_reminder_calendar(reminder_id, user_id, added) or reminder
        when = self._repeat_label(updated) or format_due_at(updated["due_at"])
        what = reminder_title(str(updated.get("content") or ""))
        icon_base = self.settings.public_base_url
        if not added:
            await self._respond(
                user_id,
                f"已從行事曆移除：{when} {what}。提醒沒有取消，時間到一樣會在 LINE 提醒你。",
                intent="calendar_feed",
                action_status="completed",
                card=cards.out_of_calendar(
                    when=when, what=what, reminder_id=reminder_id, icon_base=icon_base
                ),
            )
            return
        if not self._calendar_subscribed(user_id):
            await self._calendar_feed(event, user_id, waiting=what)
            return
        await self._respond(
            user_id,
            f"已加入行事曆：{when} {what}。手機行事曆下次更新就會出現。",
            intent="calendar_feed",
            action_status="completed",
            card=cards.in_calendar(
                when=when, what=what, reminder_id=reminder_id, icon_base=icon_base
            ),
        )

    def _calendar_target(
        self, user_id: str, text: str, named: str = ""
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """r139: the reminder a calendar request names, and the candidates
        when several fit: 「…」; words that match one reminder still to come
        (「…」, or the cloud reading's `named` target first);
        or 「…」 / nothing at all right after setting one. (None, []) when
        it names none -- a subscription request."""

        number = re.search(r"#\s*(\d{1,9})", text)
        if number:
            return self.database.get_reminder(int(number.group(1)), user_id), []
        compact = re.sub(r"\s+", "", text)
        if "訂閱" in compact and not named:
            return None, []
        subject = _CALENDAR_WORDS_RE.sub("", compact)
        for words in (named, compact):
            wanted = _CALENDAR_WORDS_RE.sub("", re.sub(r"\s+", "", words))
            if len(wanted) < 2:
                continue
            matches = [
                reminder
                for reminder in self.database.list_pending_reminders(user_id, limit=50)
                if wanted in re.sub(r"\s+", "", str(reminder.get("content") or ""))
            ]
            if len(matches) == 1:
                return matches[0], []
            if matches:
                return None, matches
        if subject and not _CALENDAR_DEICTIC_RE.search(compact):
            return None, []
        referent = self._last_reminder_referent(user_id)
        if referent is None:
            return None, []
        reminder_id = referent.get("reminder_id") or (referent.get("payload") or {}).get(
            "reminder_id"
        )
        return self.database.get_reminder(int(reminder_id), user_id), []

    async def _calendar_by_words(
        self,
        event: dict[str, Any],
        user_id: str,
        text: str,
        *,
        remove: bool = False,
        named: str = "",
    ) -> None:
        """r139: a calendar request in words. Naming a reminder adds it (or
        takes it out); naming none is about the subscription itself."""

        if not is_personal_chat(user_id):
            await self._calendar_feed(event, user_id)
            return
        target, candidates = self._calendar_target(user_id, text, named)
        if target is not None:
            await self._set_calendar(event, user_id, int(target["id"]), added=not remove)
            return
        number = re.search(r"#\s*(\d{1,9})", text)
        if number:
            await self._respond(
                user_id,
                f"找不到 #{number.group(1)} 這則提醒，可以說「提醒清單」看看有哪些。",
                intent="calendar_feed",
                action_status="unavailable",
            )
            return
        if candidates:
            listed = "\n".join(
                f"#{int(item['id'])} {self._repeat_label(item) or format_due_at(item['due_at'])}"
                f" {reminder_title(str(item.get('content') or ''))}"
                for item in candidates[:5]
            )
            verb = "從行事曆移除" if remove else "加入行事曆"
            await self._respond(
                user_id,
                f"有 {len(candidates)} 則提醒符合，要哪一則？\n{listed}\n"
                f"可以說「#{int(candidates[0]['id'])} {verb}」。",
                intent="calendar_feed",
                action_status="clarifying",
            )
            return
        if not remove:
            await self._calendar_feed(event, user_id)
            return
        reply = (
            "要從行事曆拿掉哪一則？在那則提醒的卡片按「從行事曆移除」，"
            "或說「把 OO 的提醒從行事曆拿掉」。提醒本身不會取消。"
        )
        if "訂閱" in text:
            reply += (
                "\n想整個取消訂閱：在 iPhone 行事曆 App 點下方的「行事曆」，"
                "按「Nota 提醒」旁邊的 ⓘ 就能刪除這個訂閱。"
            )
        await self._respond(user_id, reply, intent="calendar_feed", action_status="clarifying")

"""Phrases and limits used by more than one part of the processor."""

from __future__ import annotations

import re

# Sentinel distinguishing "caller didn't pass retry_key" (use the per-turn
# default, self._response_retry_key) from an explicit retry_key=None (no
# dedup key at all). LINE's retry_key is meant to make a single logical
# send idempotent against network-level retries of that same send; reusing
# self._response_retry_key (one fixed value per inbound message) across
# multiple, distinct outbound pushes for the same inbound message would
# make LINE's own server-side deduplication silently drop every push after
# the first, since they all look like retries of one send. Any call site
# that ever sends more than once per inbound message must derive its own
# unique key instead of relying on the default.
_UNSET_RETRY_KEY = object()
# A deletion proposed from an inferred target waits this long for 「…」;
# a later 「…」 answering something else must not delete anything.
DELETE_CONFIRMATION_MINUTES = 10
# r135: cancelling the reminder just set, without naming it.
_THIS_ONE = r"(?:它|這個|那個|這則|那則|這筆|那筆|剛剛(?:那個|那則|的)?|剛才(?:那個|那則|的)?)"
GENERIC_CANCEL_RE = re.compile(
    rf"(?:算了[，,]?)?(?:幫我|請|麻煩)?(?:把|將)?{_THIS_ONE}?(?:的)?(?:提醒)?"
    r"(?:取消|刪除|移除|刪掉|拿掉|刪)(?:掉|了|一下)?"
    rf"{_THIS_ONE}?(?:的)?(?:提醒)?(?:吧|好了|喔|啦)?"
    r"|(?:算了[，,]?)?(?:不要了|不用了|不需要了|(?:不用|不必|不要|別)(?:再)?提醒(?:我)?了)(?:吧|喔|啦)?"
)
REMINDER_TARGET_TERMS = ("提醒", "鬧鐘", "通知")

"""Per-message timing of Nota's external calls (r97).

Every processed LINE message gets one timeline. Each model, embedding,
reranker, Telegram, web-page and LINE-send call made while handling it is
recorded with its provider, wall time, success and -- when the API reports
it -- the number of output tokens, and Processor.run_job() logs the whole
timeline as a single ``message_timing`` line. This is observation only:
outside a timeline every function here does nothing, and nothing here raises
into the code it measures.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field


@dataclass(slots=True)
class CallRecord:
    operation: str
    provider: str
    seconds: float
    ok: bool
    output_tokens: int | None = None


@dataclass(slots=True)
class Timeline:
    started: float = field(default_factory=time.perf_counter)
    calls: list[CallRecord] = field(default_factory=list)
    intent: str = ""
    status: str = ""
    replied: float | None = None


_timeline: ContextVar[Timeline | None] = ContextVar("nota_timeline", default=None)
_output_tokens: ContextVar[int | None] = ContextVar("nota_output_tokens", default=None)


def start() -> Token[Timeline | None]:
    _output_tokens.set(None)
    return _timeline.set(Timeline())


def finish(token: Token[Timeline | None]) -> Timeline | None:
    timeline = _timeline.get()
    _timeline.reset(token)
    return timeline


def record(
    operation: str,
    provider: str,
    seconds: float,
    ok: bool,
    output_tokens: int | None = None,
) -> None:
    timeline = _timeline.get()
    if timeline is not None:
        timeline.calls.append(CallRecord(operation, provider, seconds, ok, output_tokens))


def note_output_tokens(count: object) -> None:
    """A provider client reports the output size of the response it just got."""

    _output_tokens.set(count if isinstance(count, int) else None)


def peek_output_tokens() -> int | None:
    """The last reported output size in this context, left in place (r103:
    carried out of a task that made the call)."""

    return _output_tokens.get()


def _take_output_tokens() -> int | None:
    count = _output_tokens.get()
    _output_tokens.set(None)
    return count


def set_outcome(intent: str | None, status: str | None) -> None:
    timeline = _timeline.get()
    if timeline is not None:
        timeline.intent = intent or ""
        timeline.status = status or ""
        # r100: when the user got an answer, as opposed to when the job
        # ended -- a save now keeps working after it replies.
        if timeline.replied is None:
            timeline.replied = time.perf_counter()


@asynccontextmanager
async def timed(operation: str, provider: str) -> AsyncIterator[None]:
    """Record the wrapped call; its own exception still propagates unchanged."""

    _take_output_tokens()
    started = time.perf_counter()
    ok = False
    try:
        yield
        ok = True
    finally:
        record(operation, provider, time.perf_counter() - started, ok, _take_output_tokens())


def as_record(timeline: Timeline) -> dict[str, object]:
    """summary() as data, for the measurements kept on disk (r111)."""

    calls: list[dict[str, object]] = []
    for call in timeline.calls:
        item: dict[str, object] = {
            "op": call.operation,
            "provider": call.provider,
            "ms": round(call.seconds * 1000),
            "ok": call.ok,
        }
        if call.output_tokens is not None:
            item["out"] = call.output_tokens
        calls.append(item)
    return {
        "intent": timeline.intent or None,
        "status": timeline.status or None,
        "total_ms": round((time.perf_counter() - timeline.started) * 1000),
        "reply_ms": (
            round((timeline.replied - timeline.started) * 1000)
            if timeline.replied is not None
            else None
        ),
        "external_ms": round(sum(call.seconds for call in timeline.calls) * 1000),
        "calls": calls,
    }


def summary(timeline: Timeline) -> str:
    total_ms = (time.perf_counter() - timeline.started) * 1000
    external_ms = sum(call.seconds for call in timeline.calls) * 1000
    parts = []
    for call in timeline.calls:
        part = f"{call.operation}:{call.provider}:{call.seconds * 1000:.0f}ms"
        if call.output_tokens is not None:
            part += f":out={call.output_tokens}"
        if not call.ok:
            part += ":fail"
        parts.append(part)
    reply_ms = (
        f"{(timeline.replied - timeline.started) * 1000:.0f}"
        if timeline.replied is not None
        else "-"
    )
    return (
        f"intent={timeline.intent or '-'} status={timeline.status or '-'} "
        f"total_ms={total_ms:.0f} reply_ms={reply_ms} external_ms={external_ms:.0f} "
        f"calls={','.join(parts) or '-'}"
    )

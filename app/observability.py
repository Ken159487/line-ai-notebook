"""Minimal production-safe logging and process-local monitoring primitives."""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
from collections import defaultdict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

_REQUEST_ID: ContextVar[str | None] = ContextVar("request_id", default=None)
_TENANT_ID: ContextVar[str | None] = ContextVar("tenant_id", default=None)
_EVENT_ID: ContextVar[str | None] = ContextVar("event_id", default=None)
_SENSITIVE_KEY = re.compile(
    r"(?:authorization|cookie|secret|token|password|api[_-]?key|signature)", re.IGNORECASE
)
_BEARER_VALUE = re.compile(r"(?i)(bearer\s+)[^\s,;]+")
# r168: what a model wrote back is the user's notes put another way. An error
# that quotes it -- Groq's failed_generation (cut off at 500 characters, so
# perhaps unclosed), a ValidationError's input_value -- keeps only that
# something was there: the logs hold ids and labels, never content (11/27:
# names and student numbers from a saved note were in the log).
_MODEL_OUTPUT = (
    (re.compile(r'(\\?"failed_generation\\?"\s*:\s*)\\?"(?:[^"\\]|\\.)*(?:"|$)', re.S),
     r'\1"(omitted)"'),
    (re.compile(r"input_value=.*?(, input_type=|$)", re.S), r"input_value=(omitted)\1"),
)


def _without_model_output(value: str) -> str:
    for pattern, replacement in _MODEL_OUTPUT:
        value = pattern.sub(replacement, value)
    return value


def redact_value(value: Any) -> Any:
    """Remove secret-bearing fields before they reach structured logs."""

    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]" if _SENSITIVE_KEY.search(str(key)) else redact_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple | set):
        return [redact_value(item) for item in value]
    if isinstance(value, str):
        return _without_model_output(_BEARER_VALUE.sub(r"\1[REDACTED]", value))
    return value


@contextmanager
def log_context(
    *,
    request_id: str | None = None,
    tenant_id: str | None = None,
    event_id: str | None = None,
) -> Iterator[None]:
    """Bind non-secret correlation identifiers for the duration of one task."""

    request_token = _REQUEST_ID.set(request_id)
    tenant_token = _TENANT_ID.set(tenant_id)
    event_token = _EVENT_ID.set(event_id)
    try:
        yield
    finally:
        _REQUEST_ID.reset(request_token)
        _TENANT_ID.reset(tenant_token)
        _EVENT_ID.reset(event_token)


class JsonLogFormatter(logging.Formatter):
    """Emit one redacted JSON object per application log record."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_value(record.getMessage()),
        }
        if request_id := _REQUEST_ID.get():
            payload["request_id"] = request_id
        if tenant_id := _TENANT_ID.get():
            payload["tenant_id"] = tenant_id
        if event_id := _EVENT_ID.get():
            payload["event_id"] = event_id
        if record.exc_info:
            payload["exception"] = redact_value(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False, default=str)


# r152: how long the app's own log lines are kept on disk.
KEEP_LOG_DAYS = 90
# The server's logger for what went wrong in a request (a traceback, a 500).
_SERVER_ERRORS = "uvicorn.error"


class DailyFileHandler(logging.Handler):
    """r152: the app's log lines, one file a day (app-YYYY-MM-DD.log) in a
    folder on the SSD, kept KEEP_LOG_DAYS days.

    The system journal is capped at 200 MB and other services write some
    65,000 lines a day into it, so the app's 90 or so were gone in about four
    days -- an error could not be looked up a week later (2026-11-11 review).
    Each line is appended and the file closed again: a few dozen lines a day,
    and nothing is held open. Writing never raises into the caller."""

    def __init__(self, folder: Path, *, keep_days: int = KEEP_LOG_DAYS) -> None:
        super().__init__()
        self.folder = Path(folder)
        self.keep_days = keep_days
        self._pruned_on: date | None = None
        self._write_lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
            today = datetime.now().astimezone().date()
            with self._write_lock:
                self.folder.mkdir(parents=True, exist_ok=True)
                with (self.folder / f"app-{today:%Y-%m-%d}.log").open(
                    "a", encoding="utf-8"
                ) as out:
                    out.write(line + "\n")
                if self._pruned_on != today:
                    self._prune(today)
                    self._pruned_on = today
        except Exception:
            self.handleError(record)

    def _prune(self, today: date) -> None:
        oldest = today - timedelta(days=self.keep_days)
        for path in self.folder.glob("app-????-??-??.log"):
            try:
                day = date.fromisoformat(path.stem[-10:])
            except ValueError:
                continue
            if day < oldest:
                path.unlink(missing_ok=True)


class _WarningsOnly(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING


def configure_application_logging(
    level_name: str, *, json_logs: bool, folder: Path | None = None
) -> None:
    """Configure only the app logger, leaving server/test loggers untouched.

    r152: with ``folder`` the same lines are also kept there (DailyFileHandler),
    and so are the server's warnings and errors."""

    logger = logging.getLogger("app")
    logger.setLevel(getattr(logging, level_name.upper(), logging.INFO))
    logger.propagate = False
    formatter: logging.Formatter
    if json_logs:
        formatter = JsonLogFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s"
        )
    _keep_on_disk(folder, formatter)
    existing = next(
        (handler for handler in logger.handlers if getattr(handler, "_notebook_handler", False)),
        None,
    )
    if existing is not None:
        existing.setFormatter(formatter)
        return
    handler = logging.StreamHandler(sys.stdout)
    handler._notebook_handler = True  # type: ignore[attr-defined]
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def _keep_on_disk(folder: Path | None, formatter: logging.Formatter) -> None:
    """One DailyFileHandler for the app's lines and one for the server's
    warnings, replacing any from an earlier call (another folder, or none)."""

    for name in ("app", _SERVER_ERRORS):
        logger = logging.getLogger(name)
        for handler in [h for h in logger.handlers if isinstance(h, DailyFileHandler)]:
            logger.removeHandler(handler)
            handler.close()
        if folder is None:
            continue
        handler = DailyFileHandler(folder)
        handler.setFormatter(formatter)
        if name == _SERVER_ERRORS:
            handler.addFilter(_WarningsOnly())
        logger.addHandler(handler)


class RuntimeMetrics:
    """Small metrics registry without user/tenant labels or billing semantics."""

    def __init__(self) -> None:
        self._counters: defaultdict[str, int] = defaultdict(int)
        self._gauges: dict[str, float] = {}
        self._lock = threading.Lock()

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def adjust_gauge(self, name: str, delta: float) -> None:
        with self._lock:
            self._gauges[name] = max(0, self._gauges.get(name, 0) + delta)

    def observe_milliseconds(self, name: str, value: float) -> None:
        with self._lock:
            self._counters[f"{name}_count"] += 1
            self._counters[f"{name}_sum_milliseconds"] += max(0, round(value))

    def prometheus(self) -> str:
        with self._lock:
            entries = {**self._counters, **self._gauges}
        return "".join(
            f"line_ai_notebook_{name} {value}\n"
            for name, value in sorted(entries.items())
        )

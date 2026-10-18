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
from datetime import UTC, datetime
from typing import Any

_REQUEST_ID: ContextVar[str | None] = ContextVar("request_id", default=None)
_TENANT_ID: ContextVar[str | None] = ContextVar("tenant_id", default=None)
_EVENT_ID: ContextVar[str | None] = ContextVar("event_id", default=None)
_SENSITIVE_KEY = re.compile(
    r"(?:authorization|cookie|secret|token|password|api[_-]?key|signature)", re.IGNORECASE
)
_BEARER_VALUE = re.compile(r"(?i)(bearer\s+)[^\s,;]+")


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
        return _BEARER_VALUE.sub(r"\1[REDACTED]", value)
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


def configure_application_logging(level_name: str, *, json_logs: bool) -> None:
    """Configure only the app logger, leaving server/test loggers untouched."""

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


class RuntimeMetrics:
    """Small metrics registry without user/tenant labels or billing semantics."""

    def __init__(self) -> None:
        self._counters: defaultdict[str, int] = defaultdict(int)
        self._gauges: dict[str, float] = {}
        self._lock = threading.Lock()

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = value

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

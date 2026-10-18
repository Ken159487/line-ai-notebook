"""Small, explicit primitives for RLS-scoped PostgreSQL transactions.

No query receives a tenant UUID as a discretionary filter.  The transaction
sets ``app.tenant_id`` with ``SET LOCAL`` before repository SQL runs, allowing
PostgreSQL Row-Level Security to enforce the same boundary even if a query is
later changed incorrectly.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Protocol

from app.tenancy import ScopeType, TenantContext, tenant_setting

LOGGER = logging.getLogger(__name__)


class Cursor(Protocol):
    def execute(self, query: str, params: tuple[Any, ...] = ()) -> Any: ...


class Connection(Protocol):
    def cursor(self) -> Cursor: ...


@contextmanager
def tenant_transaction(connection: Connection, context: TenantContext) -> Iterator[Cursor]:
    """Open a transaction cursor with a non-forgeable, parameterized RLS scope.

    Callers must use this helper rather than embedding a tenant condition into
    query text.  ``SET LOCAL`` is transaction-scoped, so a pooled connection
    cannot leak one tenant's identity to the next request.
    """

    name, value = tenant_setting(context)
    cursor = connection.cursor()
    cursor.execute("SELECT set_config(%s, %s, true)", (name, value))
    if context.actor_user_id is not None:
        cursor.execute(
            "SELECT set_config('app.actor_user_id', %s, true)",
            (str(context.actor_user_id),),
        )
    try:
        yield cursor
    finally:
        close = getattr(cursor, "close", None)
        if callable(close):
            close()


def connect(
    database_url: str,
    *,
    connect_timeout_seconds: int,
    row_factory: Any | None = None,
) -> Any:
    """Create a PostgreSQL connection without importing psycopg for SQLite tests."""

    try:
        import psycopg
    except ImportError as error:  # pragma: no cover - depends on deployment extras
        raise RuntimeError(
            "PostgreSQL support requires the psycopg package. Install project dependencies first."
        ) from error
    options: dict[str, Any] = {"connect_timeout": connect_timeout_seconds}
    if row_factory is not None:
        options["row_factory"] = row_factory
    return psycopg.connect(database_url, **options)


class TenantBootstrapRepository:
    """Create or refresh only the identities required by an RLS transaction.

    The insert statements are scoped by the same tenant context that protects
    later note, reminder, and retrieval operations. This permits first-contact
    provisioning without using a database role that bypasses RLS.
    """

    @staticmethod
    def ensure_context(connection: Connection, context: TenantContext) -> None:
        with tenant_transaction(connection, context) as cursor:
            if context.actor_user_id is not None and context.actor_line_user_id:
                cursor.execute(
                    """
                    INSERT INTO users(id, line_user_id)
                    VALUES (%s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        updated_at = now(),
                        deleted_at = NULL
                    """,
                    (str(context.actor_user_id), context.actor_line_user_id),
                )

            direct_user_id = (
                str(context.actor_user_id)
                if context.scope_type is ScopeType.DIRECT and context.actor_user_id
                else None
            )
            cursor.execute(
                """
                INSERT INTO tenant_scopes(id, scope_type, line_scope_id, direct_user_id)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    updated_at = now(),
                    archived_at = NULL
                """,
                (
                    str(context.tenant_id),
                    context.scope_type.value,
                    context.line_scope_id,
                    direct_user_id,
                ),
            )
            if context.actor_user_id is not None:
                cursor.execute(
                    """
                    INSERT INTO tenant_memberships(tenant_id, user_id, member_role)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (tenant_id, user_id) DO UPDATE SET left_at = NULL
                    """,
                    (
                        str(context.tenant_id),
                        str(context.actor_user_id),
                        "owner" if context.scope_type is ScopeType.DIRECT else "member",
                    ),
                )


def run_notify_listener(
    database_url: str,
    channel: str,
    on_notify: Callable[[], None],
    stop_event: threading.Event,
    *,
    connect_timeout_seconds: int,
    notify_timeout_seconds: float = 5.0,
    reconnect_backoff_seconds: float = 3.0,
) -> None:
    """Block the calling thread, calling ``on_notify`` for each LISTEN wake-up.

    Meant to run in a dedicated background thread (LISTEN/``notifies()`` is a
    blocking call with no asyncio equivalent in psycopg3). A single connection
    is kept open across many notify-wait cycles -- ``notify_timeout_seconds``
    only bounds how often ``stop_event`` is rechecked, it is not a reconnect
    interval. On any connection error, backs off and reconnects; a caller
    relying solely on notifications (no polling fallback) would go silently
    deaf during that gap, so callers should still poll on some longer
    interval as a safety net.
    """

    try:
        import psycopg
        from psycopg import sql
    except ImportError as error:  # pragma: no cover - deployment dependency
        raise RuntimeError(
            "PostgreSQL support requires the psycopg package. "
            "Install project dependencies first."
        ) from error

    listen_statement = sql.SQL("LISTEN {}").format(sql.Identifier(channel))
    while not stop_event.is_set():
        try:
            with psycopg.connect(
                database_url, autocommit=True, connect_timeout=connect_timeout_seconds
            ) as conn:
                conn.execute(listen_statement)
                while not stop_event.is_set():
                    for _ in conn.notifies(timeout=notify_timeout_seconds):
                        on_notify()
        except Exception:
            LOGGER.warning("Job notify listener lost its connection; reconnecting", exc_info=True)
            stop_event.wait(reconnect_backoff_seconds)

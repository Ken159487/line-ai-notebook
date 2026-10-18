"""Direct-scope-only PostgreSQL request interface for data governance."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from app.postgres import Connection, tenant_transaction
from app.tenancy import ScopeType, TenantContext


class DataGovernanceScopeError(ValueError):
    """Raised before a group or room can queue a personal-data operation."""


def require_direct_scope_owner(context: TenantContext) -> UUID:
    """Permit only the owner of a direct LINE scope to govern personal data."""

    if (
        context.scope_type is not ScopeType.DIRECT
        or context.actor_user_id is None
        or context.actor_line_user_id != context.line_scope_id
    ):
        raise DataGovernanceScopeError(
            "Data export and deletion are available only to the direct scope owner"
        )
    return context.actor_user_id


def queue_data_export(connection: Connection, context: TenantContext) -> UUID:
    """Queue a direct user's export request within the active RLS transaction."""

    actor_id = require_direct_scope_owner(context)
    with tenant_transaction(connection, context) as cursor:
        cursor.execute(
            """
            INSERT INTO data_export_requests(tenant_id, requested_by_user_id)
            VALUES (%s, %s)
            RETURNING id
            """,
            (context.tenant_id, actor_id),
        )
        row = cursor.fetchone()
    if row is None:
        raise RuntimeError("Data export request was not created")
    return UUID(str(row[0]))


def queue_data_deletion(
    connection: Connection,
    context: TenantContext,
    *,
    execute_after: datetime,
) -> UUID:
    """Queue, but never immediately perform, a direct user's deletion request."""

    actor_id = require_direct_scope_owner(context)
    with tenant_transaction(connection, context) as cursor:
        cursor.execute(
            """
            INSERT INTO data_deletion_requests(
                tenant_id, requested_by_user_id, status, execute_after
            ) VALUES (%s, %s, 'awaiting_grace_period', %s)
            RETURNING id
            """,
            (context.tenant_id, actor_id, execute_after),
        )
        row = cursor.fetchone()
    if row is None:
        raise RuntimeError("Data deletion request was not created")
    return UUID(str(row[0]))


def governance_request_metadata(request_id: UUID, *, kind: str) -> dict[str, Any]:
    """Return non-sensitive metadata suitable for an audit event or LINE reply."""

    if kind not in {"export", "deletion"}:
        raise ValueError("Unsupported governance request kind")
    return {"request_id": str(request_id), "kind": kind}

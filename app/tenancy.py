"""Explicit LINE scope and PostgreSQL tenant-context contracts.

The legacy SQLite repository uses a string named ``user_id`` as both the
direct-user identity and the group/room data scope.  New PostgreSQL code must
not repeat that ambiguity: a LINE source is resolved to a stable tenant UUID,
then every request and worker transaction carries that UUID explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid5


class ScopeType(StrEnum):
    DIRECT = "direct"
    GROUP = "group"
    ROOM = "room"


@dataclass(frozen=True, slots=True)
class LineScope:
    """A validated LINE conversation source before it is resolved in PostgreSQL."""

    scope_type: ScopeType
    line_scope_id: str
    actor_line_user_id: str | None

    @classmethod
    def from_event(cls, event: dict[str, Any]) -> LineScope:
        source = event.get("source") or {}
        source_type = str(source.get("type") or "")
        actor = str(source.get("userId") or "").strip() or None
        if source_type == "user":
            line_scope_id = str(source.get("userId") or "").strip()
            if not line_scope_id:
                raise ValueError("LINE direct event is missing source.userId")
            return cls(ScopeType.DIRECT, line_scope_id, line_scope_id)
        if source_type == "group":
            line_scope_id = str(source.get("groupId") or "").strip()
            if not line_scope_id:
                raise ValueError("LINE group event is missing source.groupId")
            return cls(ScopeType.GROUP, line_scope_id, actor)
        if source_type == "room":
            line_scope_id = str(source.get("roomId") or "").strip()
            if not line_scope_id:
                raise ValueError("LINE room event is missing source.roomId")
            return cls(ScopeType.ROOM, line_scope_id, actor)
        raise ValueError(f"Unsupported LINE source type: {source_type or '<missing>'}")


@dataclass(frozen=True, slots=True)
class TenantContext:
    """Resolved scope required by every tenant-scoped database transaction."""

    tenant_id: UUID
    scope_type: ScopeType
    line_scope_id: str
    actor_user_id: UUID | None = None
    actor_line_user_id: str | None = None
    request_id: str | None = None

    def __post_init__(self) -> None:
        if not self.line_scope_id.strip():
            raise ValueError("line_scope_id must not be empty")
        if self.scope_type is ScopeType.DIRECT and self.actor_line_user_id:
            if self.actor_line_user_id != self.line_scope_id:
                raise ValueError("A direct scope actor must match its LINE user ID")


def tenant_setting(context: TenantContext) -> tuple[str, str]:
    """Return the session variable pair used by RLS-aware PostgreSQL sessions."""

    return "app.tenant_id", str(context.tenant_id)


def tenant_context_from_line_event(
    event: dict[str, Any],
    *,
    namespace: UUID,
    request_id: str | None = None,
) -> TenantContext:
    """Create stable internal IDs from a verified LINE event.

    The UUID namespace is a deployment secret/configuration invariant. It is
    not generated at runtime: changing it would make existing direct, group,
    and room data unreachable. The source itself is still signature-verified
    before this helper is called by the webhook layer.
    """

    scope = LineScope.from_event(event)
    tenant_id = uuid5(namespace, f"line-scope:{scope.scope_type}:{scope.line_scope_id}")
    actor_user_id = (
        uuid5(namespace, f"line-user:{scope.actor_line_user_id}")
        if scope.actor_line_user_id
        else None
    )
    return TenantContext(
        tenant_id=tenant_id,
        scope_type=scope.scope_type,
        line_scope_id=scope.line_scope_id,
        actor_user_id=actor_user_id,
        actor_line_user_id=scope.actor_line_user_id,
        request_id=request_id,
    )

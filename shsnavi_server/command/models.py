from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from shsnavi_server.core.connection_state import utc_timestamp


class CommandState(str, Enum):
    CREATED = "CREATED"
    SENT = "SENT"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    ACK_TIMEOUT = "ACK_TIMEOUT"
    RESULT_TIMEOUT = "RESULT_TIMEOUT"
    CONNECTION_LOST = "CONNECTION_LOST"


TERMINAL_STATES = {
    CommandState.COMPLETED,
    CommandState.REJECTED,
    CommandState.FAILED,
    CommandState.ACK_TIMEOUT,
    CommandState.RESULT_TIMEOUT,
    CommandState.CONNECTION_LOST,
}


@dataclass(slots=True)
class PendingCommand:
    command_id: str
    message_id: str
    action: str
    params: dict[str, Any]
    request: dict[str, Any]
    state: CommandState
    created_at: datetime
    session_id: str
    sent_at: datetime | None = None
    ack_at: datetime | None = None
    completed_at: datetime | None = None
    ack: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: Any = None
    ack_future: asyncio.Future[Any] = field(repr=False, compare=False, default=None)
    result_future: asyncio.Future[Any] = field(
        repr=False, compare=False, default=None
    )

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def as_dict(self) -> dict[str, Any]:
        timing: dict[str, float | None] = {"ack_ms": None, "total_ms": None}
        if self.sent_at is not None and self.ack_at is not None:
            timing["ack_ms"] = round(
                max(0.0, (self.ack_at - self.sent_at).total_seconds() * 1000), 3
            )
        if self.sent_at is not None and self.completed_at is not None:
            timing["total_ms"] = round(
                max(
                    0.0,
                    (self.completed_at - self.sent_at).total_seconds() * 1000,
                ),
                3,
            )
        return {
            "command_id": self.command_id,
            "message_id": self.message_id,
            "action": self.action,
            "params": self.params,
            "request": self.request,
            "state": self.state.value,
            "created_at": utc_timestamp(self.created_at),
            "sent_at": utc_timestamp(self.sent_at) if self.sent_at else None,
            "ack_at": utc_timestamp(self.ack_at) if self.ack_at else None,
            "completed_at": (
                utc_timestamp(self.completed_at) if self.completed_at else None
            ),
            "session_id": self.session_id,
            "acknowledged": bool(self.ack and self.ack.get("accepted") is True),
            "ack": self.ack,
            "result": self.result,
            "error": self.error,
            "timing": timing,
        }

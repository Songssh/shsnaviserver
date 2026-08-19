from __future__ import annotations

import asyncio
import copy
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from shsnavi_server.core.connection_state import utc_now, utc_timestamp
from shsnavi_server.protocol.navigation_voice import NavigationVoiceEnvelope


class NavigationVoiceValidationError(ValueError):
    """A rejected voice event; callers may continue the transport session."""

    def __init__(self, message: str, *, errors: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.errors = errors


@dataclass(frozen=True, slots=True)
class NavigationVoiceEvent:
    id: str
    event_at: str
    received_at: str
    latency_ms: float
    android_session_id: str
    data: dict[str, Any]
    raw_event: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "event_at": self.event_at,
            "received_at": self.received_at,
            "latency_ms": self.latency_ms,
            "android_session_id": self.android_session_id,
            "data": copy.deepcopy(self.data),
            "raw_event": copy.deepcopy(self.raw_event),
        }


def _aware_datetime(value: datetime | str) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise NavigationVoiceValidationError(
                "received_at is not a valid ISO-8601 timestamp",
                errors=[{"loc": ["received_at"], "msg": str(exc)}],
            ) from exc
    else:
        parsed = value
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise NavigationVoiceValidationError(
            "received_at must include a UTC offset",
            errors=[{"loc": ["received_at"], "msg": "timezone is required"}],
        )
    return parsed.astimezone(timezone.utc)


class NavigationVoiceService:
    """Validates and retains transient navigation voice events for observers."""

    def __init__(
        self,
        *,
        history_limit: int = 500,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if history_limit < 1:
            raise ValueError("history_limit must be at least 1")
        self._history_limit = history_limit
        self._clock = clock
        self._events: deque[NavigationVoiceEvent] = deque(maxlen=history_limit)
        self._lock = asyncio.Lock()

    @property
    def history_limit(self) -> int:
        return self._history_limit

    async def accept(
        self,
        *,
        session_id: str,
        message: Any,
        received_at: datetime | str | None = None,
    ) -> NavigationVoiceEvent:
        try:
            envelope = NavigationVoiceEnvelope.model_validate(message)
        except ValidationError as exc:
            raise NavigationVoiceValidationError(
                "navigation.voice_guide does not match Protocol v1",
                errors=exc.errors(include_context=False),
            ) from exc

        received = _aware_datetime(received_at or self._clock())
        event_time = envelope.timestamp.astimezone(timezone.utc)
        event = NavigationVoiceEvent(
            id=envelope.id,
            event_at=utc_timestamp(event_time),
            received_at=utc_timestamp(received),
            latency_ms=round((received - event_time).total_seconds() * 1000, 3),
            android_session_id=session_id,
            data=envelope.data.model_dump(mode="json", exclude_unset=True),
            raw_event=copy.deepcopy(message),
        )
        async with self._lock:
            self._events.append(event)
        return event

    async def recent(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if limit < 1 or limit > self._history_limit:
            raise ValueError(f"limit must be between 1 and {self._history_limit}")
        async with self._lock:
            latest = list(self._events)[-limit:]
            return [event.as_dict() for event in reversed(latest)]

    async def count(self) -> int:
        async with self._lock:
            return len(self._events)

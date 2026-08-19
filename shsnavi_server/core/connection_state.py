from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Callable


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_timestamp(value: datetime | None = None) -> str:
    current = value or utc_now()
    return current.isoformat(timespec="milliseconds").replace("+00:00", "Z")


class ConnectionState:
    """Async-safe server and current Android connection state."""

    def __init__(
        self,
        *,
        server_version: str,
        protocol_version: int,
        heartbeat_healthy_seconds: float,
        heartbeat_stale_seconds: float,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._lock = asyncio.Lock()
        self._server_version = server_version
        self._protocol_version = protocol_version
        self._heartbeat_healthy_seconds = heartbeat_healthy_seconds
        self._heartbeat_stale_seconds = heartbeat_stale_seconds
        self._clock = clock
        self._server_started_at = self._clock()

        self._connected = False
        self._connected_at: datetime | None = None
        self._disconnected_at: datetime | None = None
        self._last_message_at: datetime | None = None
        self._last_heartbeat_at: datetime | None = None
        self._remote_ip: str | None = None
        self._session_id: str | None = None
        self._device: dict[str, Any] = {}
        self._capabilities: dict[str, Any] | None = None
        self._capabilities_received_at: datetime | None = None
        self._total_received_messages = 0
        self._session_received_messages = 0

    async def connect(self, *, session_id: str, remote_ip: str | None) -> None:
        async with self._lock:
            self._connected = True
            self._connected_at = self._clock()
            self._disconnected_at = None
            self._last_message_at = None
            self._last_heartbeat_at = None
            self._remote_ip = remote_ip
            self._session_id = session_id
            self._device = {}
            self._capabilities = None
            self._capabilities_received_at = None
            self._session_received_messages = 0

    async def disconnect(self, *, session_id: str) -> bool:
        """Disconnect only if the session is still current."""

        async with self._lock:
            if self._session_id != session_id or not self._connected:
                return False
            self._connected = False
            self._disconnected_at = self._clock()
            return True

    async def note_message(self, *, session_id: str, is_heartbeat: bool) -> bool:
        async with self._lock:
            self._total_received_messages += 1
            if self._session_id != session_id or not self._connected:
                return False
            current = self._clock()
            self._last_message_at = current
            self._session_received_messages += 1
            if is_heartbeat:
                self._last_heartbeat_at = current
            return True

    async def update_hello(self, *, session_id: str, data: Any) -> bool:
        if not isinstance(data, dict):
            return False

        allowed_fields = {
            "device_name",
            "manufacturer",
            "model",
            "android_version",
            "app_version",
        }
        async with self._lock:
            if self._session_id != session_id or not self._connected:
                return False
            self._device = {
                key: value for key, value in data.items() if key in allowed_fields
            }
            return True

    async def update_capabilities(self, *, session_id: str, data: Any) -> bool:
        """Store capabilities for the current session, preserving reported fields."""

        if not isinstance(data, dict):
            return False
        actions = data.get("actions")
        if not isinstance(actions, list) or not all(
            isinstance(action, str) for action in actions
        ):
            return False
        async with self._lock:
            if self._session_id != session_id or not self._connected:
                return False
            self._capabilities = dict(data)
            self._capabilities["actions"] = list(actions)
            self._capabilities_received_at = self._clock()
            return True

    async def capabilities_for_session(
        self, *, session_id: str
    ) -> dict[str, Any] | None:
        """Return None when this session has not reported capabilities."""

        async with self._lock:
            if self._session_id != session_id or not self._connected:
                return None
            if self._capabilities is None:
                return None
            return dict(self._capabilities)

    async def snapshot(self) -> dict[str, Any]:
        async with self._lock:
            current = self._clock()
            uptime_seconds = max(
                0.0, (current - self._server_started_at).total_seconds()
            )
            heartbeat_age = self._age(current, self._last_heartbeat_at)
            connected_age = self._age(current, self._connected_at)

            if not self._connected:
                health = "DISCONNECTED"
            else:
                health_age = heartbeat_age if heartbeat_age is not None else connected_age
                if health_age is None or health_age <= self._heartbeat_healthy_seconds:
                    health = "HEALTHY"
                elif health_age <= self._heartbeat_stale_seconds:
                    health = "STALE"
                else:
                    health = "UNRESPONSIVE"

            return {
                "server": {
                    "online": True,
                    "started_at": utc_timestamp(self._server_started_at),
                    "uptime_seconds": round(uptime_seconds, 3),
                    "current_time": utc_timestamp(current),
                    "version": self._server_version,
                    "protocol_version": self._protocol_version,
                    "total_received_messages": self._total_received_messages,
                },
                "android": {
                    "connected": self._connected,
                    "socket_state": "CONNECTED" if self._connected else "DISCONNECTED",
                    "health": health,
                    "connected_at": (
                        utc_timestamp(self._connected_at)
                        if self._connected_at
                        else None
                    ),
                    "disconnected_at": (
                        utc_timestamp(self._disconnected_at)
                        if self._disconnected_at
                        else None
                    ),
                    "last_message_at": (
                        utc_timestamp(self._last_message_at)
                        if self._last_message_at
                        else None
                    ),
                    "last_heartbeat_at": (
                        utc_timestamp(self._last_heartbeat_at)
                        if self._last_heartbeat_at
                        else None
                    ),
                    "heartbeat_age_seconds": (
                        round(heartbeat_age, 3)
                        if heartbeat_age is not None
                        else None
                    ),
                    "connected_age_seconds": (
                        round(connected_age, 3)
                        if connected_age is not None
                        else None
                    ),
                    "heartbeat_status": health.lower(),
                    "heartbeat_healthy_seconds": self._heartbeat_healthy_seconds,
                    "heartbeat_stale_after_seconds": self._heartbeat_stale_seconds,
                    "remote_ip": self._remote_ip,
                    "session_id": self._session_id,
                    "messages_received": self._session_received_messages,
                    "device": dict(self._device),
                    "capabilities": (
                        {
                            **dict(self._capabilities),
                            "received_at": utc_timestamp(
                                self._capabilities_received_at
                            ),
                        }
                        if self._capabilities is not None
                        and self._capabilities_received_at is not None
                        else None
                    ),
                    "capabilities_received_at": (
                        utc_timestamp(self._capabilities_received_at)
                        if self._capabilities_received_at is not None
                        else None
                    ),
                },
            }

    @staticmethod
    def _age(current: datetime, value: datetime | None) -> float | None:
        if value is None:
            return None
        return max(0.0, (current - value).total_seconds())

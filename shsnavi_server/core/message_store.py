from __future__ import annotations

import asyncio
import json
import math
from collections import Counter, OrderedDict, deque
from datetime import datetime
from typing import Any

from .connection_state import utc_timestamp


def _json_safe(value: Any, *, _depth: int = 0, _seen: set[int] | None = None) -> Any:
    """Return a JSON-serializable representation without dropping valid JSON data."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if _depth >= 24:
        return "<maximum nesting depth exceeded>"

    seen = _seen if _seen is not None else set()
    if isinstance(value, (dict, list, tuple, set)):
        marker = id(value)
        if marker in seen:
            return "<circular reference>"
        seen.add(marker)
        try:
            if isinstance(value, dict):
                return {
                    str(key): _json_safe(item, _depth=_depth + 1, _seen=seen)
                    for key, item in value.items()
                }
            return [
                _json_safe(item, _depth=_depth + 1, _seen=seen) for item in value
            ]
        finally:
            seen.discard(marker)

    try:
        json.dumps(value, allow_nan=False)
        return value
    except (TypeError, ValueError, OverflowError):
        return repr(value)


def _is_json_serializable(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False)
        return True
    except (TypeError, ValueError, OverflowError):
        return False


def _message_type(message: Any) -> str:
    if isinstance(message, dict) and isinstance(message.get("type"), str):
        return message["type"]
    if isinstance(message, list):
        return "json.array"
    if message is None:
        return "json.null"
    return f"json.{type(message).__name__}"


def _protocol_data(message: Any) -> dict[str, Any] | None:
    data = message.get("data") if isinstance(message, dict) else None
    return data if isinstance(data, dict) else None


def _parse_timestamp(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed


class MessageStore:
    """An async-safe, bounded, structured in-memory debug event buffer."""

    def __init__(self, max_items: int = 1000) -> None:
        if max_items < 1:
            raise ValueError("max_items must be at least 1")
        self._max_items = max_items
        self._items: deque[dict[str, Any]] = deque()
        self._type_counts: Counter[str] = Counter()
        self._command_actions: OrderedDict[str, str] = OrderedDict()
        self._command_sent_at: OrderedDict[str, str] = OrderedDict()
        self._next_id = 1
        self._lock = asyncio.Lock()

    async def add(
        self,
        *,
        kind: str,
        session_id: str | None,
        remote_ip: str | None,
        message: Any,
        direction: str = "android_to_server",
        raw_text: str | None = None,
        parse_error: str | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            received_at = utc_timestamp()
            serialization_error = not _is_json_serializable(message)
            safe_message = _json_safe(message)
            data = _protocol_data(safe_message)
            message_type = _message_type(safe_message)
            command_id = (
                data.get("command_id")
                if isinstance(data, dict) and isinstance(data.get("command_id"), str)
                else None
            )
            action = (
                data.get("action")
                if isinstance(data, dict) and isinstance(data.get("action"), str)
                else None
            )
            if command_id and action:
                self._remember(self._command_actions, command_id, action)
            elif command_id:
                action = self._command_actions.get(command_id)

            if (
                command_id
                and direction == "server_to_android"
                and message_type == "command.request"
            ):
                self._remember(self._command_sent_at, command_id, received_at)

            status = self._status(kind, message_type, data)
            latency_ms = self._latency_ms(
                command_id, received_at, message_type, safe_message
            )
            if (
                latency_ms is None
                and isinstance(data, dict)
                and isinstance(data.get("latency_ms"), (int, float))
                and not isinstance(data.get("latency_ms"), bool)
            ):
                latency_ms = round(float(data["latency_ms"]), 3)
            level = self._level(kind, message_type, status, parse_error)
            summary = self._summary(
                kind=kind,
                message_type=message_type,
                action=action,
                status=status,
                data=data,
                latency_ms=latency_ms,
                parse_error=parse_error,
            )
            event: dict[str, Any] = {
                "id": self._next_id,
                "seq": self._next_id,
                "timestamp": received_at,
                "received_at": received_at,
                "level": level,
                "kind": kind,
                "direction": direction,
                "message_type": message_type,
                "action": action,
                "command_id": command_id,
                "session_id": session_id,
                "status": status,
                "latency_ms": latency_ms,
                "summary": summary,
                "remote_ip": remote_ip,
                "message": safe_message,
            }
            if data is not None:
                event["payload"] = data
            if raw_text is not None:
                event["raw_text"] = str(raw_text)
            if parse_error is not None:
                event["parse_error"] = str(parse_error)
            if serialization_error:
                event["serialization_error"] = (
                    "One or more non-JSON values were converted to safe text"
                )

            if len(self._items) == self._max_items:
                removed = self._items.popleft()
                removed_type = self._event_type(removed)
                self._type_counts[removed_type] -= 1
                if self._type_counts[removed_type] <= 0:
                    del self._type_counts[removed_type]
            self._next_id += 1
            self._items.append(event)
            self._type_counts[self._event_type(event)] += 1
            return dict(event)

    async def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return the latest retained events in legacy chronological order."""

        async with self._lock:
            return [dict(item) for item in list(self._items)[-limit:]]

    async def query(
        self,
        *,
        page: int = 1,
        limit: int | None = None,
        level: str | None = None,
        direction: str | None = None,
        message_type: str | None = None,
        action: str | None = None,
        command_id: str | None = None,
        session_id: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        """Return a newest-first, filtered page without exposing the backing deque."""

        page_limit = min(50, self._max_items) if limit is None else limit
        if page < 1:
            raise ValueError("page must be at least 1")
        if page_limit < 1 or page_limit > self._max_items:
            raise ValueError(f"limit must be between 1 and {self._max_items}")

        normalized_search = (search or "").strip().casefold()
        async with self._lock:
            retained = len(self._items)
            filtered = [
                item
                for item in reversed(self._items)
                if self._matches(
                    item,
                    level=level,
                    direction=direction,
                    message_type=message_type,
                    action=action,
                    command_id=command_id,
                    session_id=session_id,
                    search=normalized_search,
                )
            ]
            total = len(filtered)
            start = (page - 1) * page_limit
            page_items = filtered[start : start + page_limit]
            total_pages = max(1, (total + page_limit - 1) // page_limit)
            newest_seq = self._items[-1]["seq"] if self._items else None
            oldest_seq = self._items[0]["seq"] if self._items else None
            return {
                "items": [dict(item) for item in page_items],
                "page": page,
                "limit": page_limit,
                "total": total,
                "total_pages": total_pages,
                "retained": retained,
                "newest_seq": newest_seq,
                "oldest_seq": oldest_seq,
            }

    async def count(self) -> int:
        async with self._lock:
            return len(self._items)

    async def type_counts(self) -> dict[str, int]:
        async with self._lock:
            ordered = sorted(
                self._type_counts.items(), key=lambda item: (-item[1], item[0])
            )
            return dict(ordered)

    def _remember(
        self, mapping: OrderedDict[str, str], key: str, value: str
    ) -> None:
        mapping[key] = value
        mapping.move_to_end(key)
        while len(mapping) > self._max_items:
            mapping.popitem(last=False)

    def _latency_ms(
        self,
        command_id: str | None,
        received_at: str,
        message_type: str,
        message: Any,
    ) -> float | None:
        sent = None
        if command_id and message_type in {"command.ack", "command.result"}:
            sent_at = self._command_sent_at.get(command_id)
            sent = _parse_timestamp(sent_at) if sent_at else None
        elif message_type == "navigation.voice_guide" and isinstance(message, dict):
            event_at = message.get("timestamp")
            sent = _parse_timestamp(event_at) if isinstance(event_at, str) else None
        else:
            return None
        received = _parse_timestamp(received_at)
        if sent is None or received is None:
            return None
        latency = (received - sent).total_seconds() * 1000
        if message_type in {"command.ack", "command.result"}:
            latency = max(0.0, latency)
        return round(latency, 3)

    @staticmethod
    def _status(
        kind: str, message_type: str, data: dict[str, Any] | None
    ) -> str | None:
        if kind == "malformed":
            return "error"
        if data is None:
            return None
        status = data.get("status")
        if isinstance(status, str):
            return status
        if message_type == "command.ack" and isinstance(data.get("accepted"), bool):
            return "accepted" if data["accepted"] else "rejected"
        return None

    @staticmethod
    def _level(
        kind: str,
        message_type: str,
        status: str | None,
        parse_error: str | None,
    ) -> str:
        if (
            kind == "malformed"
            or parse_error
            or message_type == "server.error"
            or status
            in {
                "error",
                "failed",
                "rejected",
                "ack_timeout",
                "result_timeout",
                "connection_lost",
            }
        ):
            return "error"
        if kind == "disconnection" or message_type.endswith("disconnected"):
            return "warning"
        return "info"

    @staticmethod
    def _summary(
        *,
        kind: str,
        message_type: str,
        action: str | None,
        status: str | None,
        data: dict[str, Any] | None,
        latency_ms: float | None,
        parse_error: str | None,
    ) -> str:
        if parse_error:
            return f"Malformed protocol frame: {parse_error}"
        if message_type == "navigation.voice_guide" and data is not None:
            category = data.get("category")
            subtype = data.get(category) if isinstance(category, str) else None
            semantic_type = (
                subtype.get("type")
                if isinstance(subtype, dict)
                else data.get("voice_code")
            )
            node = subtype.get("node_name") if isinstance(subtype, dict) else None
            remaining = (
                subtype.get("remaining_distance_m")
                if isinstance(subtype, dict)
                else None
            )
            details = [
                f"category={category or '-'}",
                f"distance={data.get('voice_distance') or '-'}",
                f"type={semantic_type or '-'}",
            ]
            if node:
                details.append(f"node={node}")
            if remaining is not None:
                details.append(f"remaining={remaining}m")
            if latency_ms is not None:
                details.append(f"latency={latency_ms}ms")
            return "Navigation voice event received: " + " ".join(details)
        parts = [message_type]
        if action:
            parts.append(action)
        if status:
            parts.append(status)
        if kind not in {"message", "malformed"}:
            parts.append(kind)
        return " · ".join(parts)

    @staticmethod
    def _matches(
        event: dict[str, Any],
        *,
        level: str | None,
        direction: str | None,
        message_type: str | None,
        action: str | None,
        command_id: str | None,
        session_id: str | None,
        search: str,
    ) -> bool:
        exact_filters = (
            ("level", level),
            ("direction", direction),
            ("message_type", message_type),
            ("action", action),
            ("command_id", command_id),
            ("session_id", session_id),
        )
        if any(expected is not None and event.get(key) != expected for key, expected in exact_filters):
            return False
        if not search:
            return True
        try:
            searchable = json.dumps(event, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError, OverflowError):
            searchable = repr(event)
        return search in searchable.casefold()

    @staticmethod
    def _event_type(event: dict[str, Any]) -> str:
        message_type = event.get("message_type") or _message_type(event.get("message"))
        if event.get("kind") == "malformed":
            return f"malformed:{message_type}"
        return str(message_type)

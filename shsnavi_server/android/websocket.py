from __future__ import annotations

import asyncio
import base64
import logging
import uuid
from dataclasses import dataclass
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from shsnavi_server.config import DEFAULT_PROTOCOL_VERSION, SERVER_VERSION
from shsnavi_server.core.capture import CaptureError
from shsnavi_server.core.connection_state import utc_timestamp
from shsnavi_server.protocol.messages import parse_text_frame

logger = logging.getLogger(__name__)
router = APIRouter()


def server_envelope(
    message_type: str,
    data: dict[str, Any],
    *,
    protocol_version: int = DEFAULT_PROTOCOL_VERSION,
    message_id: str | None = None,
) -> dict[str, Any]:
    message = {
        "version": protocol_version,
        "type": message_type,
        "timestamp": utc_timestamp(),
        "source": "vehicle_server",
        "data": data,
    }
    if message_id is not None:
        message["id"] = message_id
    return message


class AndroidConnectionError(RuntimeError):
    """Base error for Server -> Android delivery."""


class AndroidNotConnected(AndroidConnectionError):
    pass


class AndroidConnectionChanged(AndroidConnectionError):
    pass


class AndroidSendError(AndroidConnectionError):
    pass


@dataclass(frozen=True, slots=True)
class AndroidSession:
    session_id: str
    remote_ip: str | None
    websocket: WebSocket


SentHandler = Callable[[AndroidSession, dict[str, Any]], Awaitable[None]]
LostHandler = Callable[[AndroidSession, str], Awaitable[None]]


class AndroidSessionManager:
    """Owns the single current Android WebSocket."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._websocket: WebSocket | None = None
        self._session_id: str | None = None
        self._remote_ip: str | None = None
        self._on_sent: SentHandler | None = None
        self._on_connection_lost: LostHandler | None = None

    def set_handlers(
        self,
        *,
        on_sent: SentHandler,
        on_connection_lost: LostHandler,
    ) -> None:
        self._on_sent = on_sent
        self._on_connection_lost = on_connection_lost

    async def activate(
        self,
        *,
        websocket: WebSocket,
        session_id: str,
        remote_ip: str | None,
    ) -> bool:
        """Activate only when no Android is connected (first connected wins)."""

        async with self._lock:
            if self._websocket is not None and self._session_id is not None:
                return False
            self._websocket = websocket
            self._session_id = session_id
            self._remote_ip = remote_ip
            return True

    async def release(self, *, session_id: str) -> bool:
        async with self._lock:
            if self._session_id != session_id:
                return False
            self._websocket = None
            self._session_id = None
            self._remote_ip = None
            return True

    async def current_session(self) -> AndroidSession | None:
        async with self._lock:
            if self._websocket is None or self._session_id is None:
                return None
            return AndroidSession(
                session_id=self._session_id,
                remote_ip=self._remote_ip,
                websocket=self._websocket,
            )

    async def send_message(
        self,
        message: dict[str, Any],
        *,
        expected_session_id: str | None = None,
    ) -> AndroidSession:
        """Safely send to the current session and record successful traffic."""

        failed_session: AndroidSession | None = None
        error: Exception | None = None
        async with self._lock:
            if self._websocket is None or self._session_id is None:
                raise AndroidNotConnected("No active Android connection")
            if (
                expected_session_id is not None
                and self._session_id != expected_session_id
            ):
                raise AndroidConnectionChanged(
                    "The active Android session changed before the message was sent"
                )
            session = AndroidSession(
                session_id=self._session_id,
                remote_ip=self._remote_ip,
                websocket=self._websocket,
            )
            try:
                # The manager lock serializes concurrent writes and prevents an
                # activation from changing the target midway through a send.
                await session.websocket.send_json(message)
            except Exception as exc:
                error = exc
                failed_session = session
                if self._session_id == session.session_id:
                    self._websocket = None
                    self._session_id = None
                    self._remote_ip = None

        if error is not None:
            if failed_session is not None and self._on_connection_lost is not None:
                await self._on_connection_lost(failed_session, "send_failed")
            raise AndroidSendError(
                f"Unable to send to Android session {session.session_id}: {error}"
            ) from error

        if self._on_sent is not None:
            await self._on_sent(session, message)
        return session


class DebugWebSocketHub:
    """Broadcasts events and status changes to browser clients."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._clients: dict[WebSocket, asyncio.Lock] = {}

    async def register(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients[websocket] = asyncio.Lock()

    async def unregister(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.pop(websocket, None)

    async def send(self, websocket: WebSocket, payload: dict[str, Any]) -> bool:
        async with self._lock:
            send_lock = self._clients.get(websocket)
        if send_lock is None:
            return False
        try:
            async with send_lock:
                await websocket.send_json(payload)
            return True
        except Exception:
            await self.unregister(websocket)
            return False

    async def broadcast(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            clients = list(self._clients)
        if clients:
            await asyncio.gather(
                *(self.send(client, payload) for client in clients),
                return_exceptions=True,
            )


async def _broadcast_status(websocket: WebSocket) -> None:
    state = websocket.app.state.connection_state
    hub = websocket.app.state.debug_hub
    await hub.broadcast({"event": "status", "data": await state.snapshot()})


async def _broadcast_navigation(websocket: WebSocket) -> None:
    await websocket.app.state.debug_hub.broadcast(
        {
            "event": "navigation_snapshot",
            "data": await websocket.app.state.navigation_state.snapshot(),
        }
    )


async def record_and_broadcast(
    application: Any,
    *,
    kind: str,
    session_id: str | None,
    remote_ip: str | None,
    message: Any,
    direction: str,
    raw_text: str | None = None,
    parse_error: str | None = None,
) -> dict[str, Any]:
    store = application.state.message_store
    hub = application.state.debug_hub
    event = await store.add(
        kind=kind,
        session_id=session_id,
        remote_ip=remote_ip,
        message=message,
        direction=direction,
        raw_text=raw_text,
        parse_error=parse_error,
    )
    capture_updated = False
    if kind in {"message", "malformed"} and direction in {
        "android_to_server",
        "server_to_android",
    }:
        try:
            capture_updated = await application.state.capture_manager.append_event(
                event
            )
        except CaptureError:
            logger.exception("Capture append failed: event_id=%s", event["id"])
    await hub.broadcast({"event": "message", "data": event})
    await hub.broadcast(
        {"event": "type_counts", "data": await store.type_counts()}
    )
    if capture_updated:
        await hub.broadcast(
            {
                "event": "capture_status",
                "data": await application.state.capture_manager.status(),
            }
        )
    return event


@router.websocket("/ws/android")
async def android_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    session_id = str(uuid.uuid4())
    remote_ip = websocket.client.host if websocket.client else None
    state = websocket.app.state.connection_state
    sessions = websocket.app.state.android_sessions
    protocol_version = websocket.app.state.settings.protocol.version

    activated = await sessions.activate(
        websocket=websocket,
        session_id=session_id,
        remote_ip=remote_ip,
    )
    if not activated:
        error = server_envelope(
            "server.error",
            {
                "code": "ANDROID_ALREADY_CONNECTED",
                "message": "Another Android device is already connected.",
            },
            protocol_version=protocol_version,
        )
        try:
            await websocket.send_json(error)
            await websocket.close(
                code=1008, reason="Another Android device is already connected"
            )
        except Exception:
            logger.debug("Rejected Android connection closed before error delivery")
        logger.debug("Additional Android connection rejected: remote_ip=%s", remote_ip)
        return

    await state.connect(session_id=session_id, remote_ip=remote_ip)
    await websocket.app.state.navigation_state.activate_session(session_id=session_id)

    try:
        await sessions.send_message(
            server_envelope(
                "server.hello",
                {
                    "server_version": SERVER_VERSION,
                    "protocol_version": protocol_version,
                    "session_id": session_id,
                },
                protocol_version=protocol_version,
            ),
            expected_session_id=session_id,
        )

        await record_and_broadcast(
            websocket.app,
            kind="connection",
            session_id=session_id,
            remote_ip=remote_ip,
            message=server_envelope(
                "server.android_connected", {}, protocol_version=protocol_version
            ),
            direction="server_internal",
        )
        await _broadcast_status(websocket)
        logger.info(
            "Android connected: session=%s remote_ip=%s", session_id, remote_ip
        )

        while True:
            frame = await websocket.receive()
            if frame["type"] == "websocket.disconnect":
                break

            raw_text = frame.get("text")
            raw_bytes = frame.get("bytes")
            if raw_text is None and raw_bytes is not None:
                await state.note_message(session_id=session_id, is_heartbeat=False)
                encoded = base64.b64encode(raw_bytes).decode("ascii")
                await record_and_broadcast(
                    websocket.app,
                    kind="malformed",
                    session_id=session_id,
                    remote_ip=remote_ip,
                    message=server_envelope(
                        "server.unsupported_binary_frame",
                        {
                            "byte_length": len(raw_bytes),
                            "base64": encoded,
                        },
                        protocol_version=protocol_version,
                    ),
                    parse_error="Binary WebSocket frames are not supported",
                    direction="android_to_server",
                )
                logger.warning(
                    "Malformed message: binary frame session=%s bytes=%d",
                    session_id,
                    len(raw_bytes),
                )
                await _broadcast_status(websocket)
                continue

            if raw_text is None:
                continue

            parsed = parse_text_frame(raw_text)
            is_heartbeat = parsed.message_type == "client.heartbeat"
            await state.note_message(
                session_id=session_id,
                is_heartbeat=is_heartbeat,
            )

            if not parsed.is_json:
                await record_and_broadcast(
                    websocket.app,
                    kind="malformed",
                    session_id=session_id,
                    remote_ip=remote_ip,
                    message=server_envelope(
                        "server.malformed_message",
                        {"raw_text": raw_text, "error": parsed.error},
                        protocol_version=protocol_version,
                    ),
                    raw_text=raw_text,
                    parse_error=parsed.error,
                    direction="android_to_server",
                )
                logger.warning(
                    "Malformed message: session=%s error=%s",
                    session_id,
                    parsed.error,
                )
                await _broadcast_status(websocket)
                continue

            protocol_event = await record_and_broadcast(
                websocket.app,
                kind="message",
                session_id=session_id,
                remote_ip=remote_ip,
                message=parsed.value,
                raw_text=raw_text,
                direction="android_to_server",
            )

            navigation_updated = False
            if parsed.message_type == "navigation.voice_guide":
                try:
                    voice_event = await websocket.app.state.navigation_voice.accept(
                        session_id=session_id,
                        message=parsed.value,
                        received_at=protocol_event["received_at"],
                    )
                except ValueError as exc:
                    logger.warning(
                        "Invalid navigation voice event ignored: session=%s errors=%s",
                        session_id,
                        getattr(exc, "errors", str(exc)),
                    )
                else:
                    data = voice_event.data
                    category = data.get("category")
                    subtype = data.get(category) if isinstance(category, str) else None
                    semantic_type = (
                        subtype.get("type")
                        if isinstance(subtype, dict)
                        else data.get("voice_code")
                    )
                    logger.info(
                        "Navigation voice event received: category=%s distance=%s "
                        "type=%s latency=%sms",
                        category,
                        data.get("voice_distance"),
                        semantic_type,
                        voice_event.latency_ms,
                    )
                    submitted = await websocket.app.state.tts_coordinator.submit(
                        voice_event
                    )
                    if not submitted:
                        logger.info(
                            "Navigation voice event was not queued for TTS: "
                            "source_event_id=%s",
                            voice_event.id,
                        )
                    await websocket.app.state.debug_hub.broadcast(
                        {
                            "event": "navigation_voice_event",
                            "data": voice_event.as_dict(),
                        }
                    )
            elif parsed.message_type == "navigation.location":
                data = (
                    parsed.value.get("data")
                    if isinstance(parsed.value, dict)
                    else None
                )
                navigation_updated = await websocket.app.state.navigation_state.update_location(
                    session_id=session_id,
                    data=data,
                )
            elif parsed.message_type == "navigation.state":
                data = (
                    parsed.value.get("data")
                    if isinstance(parsed.value, dict)
                    else None
                )
                source = (
                    parsed.value.get("source")
                    if isinstance(parsed.value, dict)
                    and isinstance(parsed.value.get("source"), str)
                    else None
                )
                navigation_updated = await websocket.app.state.navigation_state.update_navigation_state(
                    session_id=session_id,
                    data=data,
                    source=source,
                )
            elif parsed.message_type == "command.result":
                result_data = (
                    parsed.value.get("data")
                    if isinstance(parsed.value, dict)
                    else None
                )
                if (
                    isinstance(result_data, dict)
                    and result_data.get("action") == "navigation.get_state"
                    and result_data.get("status") == "ok"
                ):
                    # The get_state result uses exactly the same canonical
                    # snapshot schema as navigation.state.data.
                    navigation_updated = await websocket.app.state.navigation_state.update_navigation_state(
                        session_id=session_id,
                        data=result_data.get("result"),
                        source="command.result",
                    )

            if parsed.message_type == "client.hello":
                data = (
                    parsed.value.get("data")
                    if isinstance(parsed.value, dict)
                    else None
                )
                await state.update_hello(session_id=session_id, data=data)
                logger.info("client.hello received: session=%s", session_id)
            elif parsed.message_type == "client.heartbeat":
                logger.debug("Heartbeat received: session=%s", session_id)
            elif parsed.message_type == "client.capabilities":
                data = (
                    parsed.value.get("data")
                    if isinstance(parsed.value, dict)
                    else None
                )
                if await state.update_capabilities(session_id=session_id, data=data):
                    actions = data.get("actions", [])
                    logger.info(
                        "Android capabilities updated: session=%s actions=%d",
                        session_id,
                        len(actions),
                    )
                else:
                    logger.warning(
                        "Invalid Android capabilities ignored: session=%s", session_id
                    )
            elif parsed.message_type == "command.ack":
                await websocket.app.state.command_manager.handle_ack(
                    session_id=session_id, message=parsed.value
                )
            elif parsed.message_type == "command.result":
                await websocket.app.state.command_manager.handle_result(
                    session_id=session_id, message=parsed.value
                )

            if navigation_updated:
                await _broadcast_navigation(websocket)
            await _broadcast_status(websocket)
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Unexpected Android WebSocket error: session=%s", session_id)
    finally:
        was_current = await sessions.release(session_id=session_id)
        if was_current and await state.disconnect(session_id=session_id):
            await websocket.app.state.command_manager.handle_disconnect(
                session_id=session_id
            )
            await websocket.app.state.navigation_state.clear_session(
                session_id=session_id
            )
            await record_and_broadcast(
                websocket.app,
                kind="disconnection",
                session_id=session_id,
                remote_ip=remote_ip,
                message=server_envelope(
                    "server.android_disconnected",
                    {},
                    protocol_version=protocol_version,
                ),
                direction="server_internal",
            )
            await _broadcast_status(websocket)
            await _broadcast_navigation(websocket)
            logger.info(
                "Android disconnected: session=%s remote_ip=%s",
                session_id,
                remote_ip,
            )


@router.websocket("/ws/debug")
async def debug_websocket(websocket: WebSocket) -> None:
    hub = websocket.app.state.debug_hub
    await hub.register(websocket)
    snapshot = {
        "status": await websocket.app.state.connection_state.snapshot(),
        # Browser clients receive only a compact live seed. The Debug Console
        # pages/filtering use the paginated REST query and never mirror history.
        "messages": await websocket.app.state.message_store.recent(limit=50),
        "type_counts": await websocket.app.state.message_store.type_counts(),
        "capture": await websocket.app.state.capture_manager.status(),
        "navigation": await websocket.app.state.navigation_state.snapshot(),
        "voice_events": await websocket.app.state.navigation_voice.recent(
            limit=min(100, websocket.app.state.navigation_voice.history_limit)
        ),
        "tts_jobs": await websocket.app.state.tts_coordinator.recent(
            limit=min(50, websocket.app.state.tts_coordinator.history_limit)
        ),
        "tts_status": await websocket.app.state.tts_coordinator.status(),
    }
    await hub.send(websocket, {"event": "snapshot", "data": snapshot})
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.debug("Debug browser WebSocket closed unexpectedly", exc_info=True)
    finally:
        await hub.unregister(websocket)

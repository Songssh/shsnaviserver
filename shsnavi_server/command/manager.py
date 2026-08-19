from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import OrderedDict
from typing import Any

from shsnavi_server.android.websocket import (
    AndroidConnectionChanged,
    AndroidNotConnected,
    AndroidSendError,
    AndroidSessionManager,
    server_envelope,
)
from shsnavi_server.core.connection_state import ConnectionState, utc_now

from .errors import CommandError
from .models import CommandState, PendingCommand, TERMINAL_STATES

logger = logging.getLogger(__name__)


class CommandManager:
    """Correlates command.request with Android ACK/result lifecycle messages."""

    def __init__(
        self,
        *,
        android_sessions: AndroidSessionManager,
        connection_state: ConnectionState,
        protocol_version: int,
        ack_timeout_seconds: float = 3.0,
        result_timeout_seconds: float = 20.0,
        history_limit: int = 200,
    ) -> None:
        self._android_sessions = android_sessions
        self._connection_state = connection_state
        self._protocol_version = protocol_version
        self._ack_timeout_seconds = ack_timeout_seconds
        self._result_timeout_seconds = result_timeout_seconds
        self._history_limit = history_limit
        self._commands: OrderedDict[str, PendingCommand] = OrderedDict()
        self._lock = asyncio.Lock()

    async def execute(
        self,
        *,
        action: str,
        params: dict[str, Any],
        expected_session_id: str | None = None,
        prepared_message: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = await self._android_sessions.current_session()
        if session is None:
            raise CommandError(
                "CLIENT_NOT_CONNECTED",
                "No active Android connection",
                status_code=503,
            )
        if (
            expected_session_id is not None
            and session.session_id != expected_session_id
        ):
            raise CommandError(
                "CLIENT_SESSION_CHANGED",
                "The active Android session does not match the requested state",
                status_code=409,
            )

        capabilities = await self._connection_state.capabilities_for_session(
            session_id=session.session_id
        )
        if capabilities is None:
            raise CommandError(
                "CLIENT_CAPABILITIES_NOT_REPORTED",
                "The active Android client has not reported capabilities",
                status_code=409,
            )
        actions = capabilities.get("actions", [])
        if action not in actions:
            raise CommandError(
                "CLIENT_UNSUPPORTED_ACTION",
                f"The active Android client does not advertise action '{action}'",
                status_code=409,
            )

        message_id, command_id, message = self._prepare_message(
            action=action,
            params=params,
            prepared_message=prepared_message,
        )

        loop = asyncio.get_running_loop()
        command = PendingCommand(
            command_id=command_id,
            message_id=message_id,
            action=action,
            params=dict(params),
            request=message,
            state=CommandState.CREATED,
            created_at=utc_now(),
            session_id=session.session_id,
            ack_future=loop.create_future(),
            result_future=loop.create_future(),
        )

        # Registration deliberately precedes WebSocket send so a very fast
        # client ACK can always be correlated.
        async with self._lock:
            if command.command_id in self._commands:
                raise CommandError(
                    "COMMAND_ID_CONFLICT",
                    f"Command ID '{command.command_id}' is already in use",
                    status_code=409,
                )
            self._commands[command.command_id] = command
            self._prune_locked()
        logger.info(
            "Command created: command_id=%s message_id=%s action=%s session=%s",
            command.command_id,
            command.message_id,
            action,
            session.session_id,
        )

        async with self._lock:
            command.state = CommandState.SENT
            command.sent_at = utc_now()
        try:
            await self._android_sessions.send_message(
                message, expected_session_id=session.session_id
            )
        except (AndroidNotConnected, AndroidConnectionChanged, AndroidSendError) as exc:
            await self._finish(
                command,
                state=CommandState.CONNECTION_LOST,
                error={"code": "CONNECTION_LOST", "message": str(exc)},
            )
            raise self._execution_error(command) from exc
        logger.info(
            "Command sent: command_id=%s action=%s session=%s",
            command.command_id,
            action,
            session.session_id,
        )

        try:
            await asyncio.wait_for(
                asyncio.shield(command.ack_future), self._ack_timeout_seconds
            )
        except TimeoutError:
            async with self._lock:
                if command.state == CommandState.SENT:
                    self._finish_locked(
                        command,
                        state=CommandState.ACK_TIMEOUT,
                        error={
                            "code": "ACK_TIMEOUT",
                            "message": (
                                f"No command.ack received within "
                                f"{self._ack_timeout_seconds:g} seconds"
                            ),
                        },
                    )
                    logger.warning(
                        "Command ACK timeout: command_id=%s action=%s",
                        command.command_id,
                        action,
                    )

        if command.state in TERMINAL_STATES:
            if command.state == CommandState.COMPLETED:
                return command.as_dict()
            raise self._execution_error(command)

        try:
            await asyncio.wait_for(
                asyncio.shield(command.result_future), self._result_timeout_seconds
            )
        except TimeoutError:
            async with self._lock:
                if command.state == CommandState.ACKNOWLEDGED:
                    self._finish_locked(
                        command,
                        state=CommandState.RESULT_TIMEOUT,
                        error={
                            "code": "RESULT_TIMEOUT",
                            "message": (
                                f"No command.result received within "
                                f"{self._result_timeout_seconds:g} seconds"
                            ),
                        },
                    )
                    logger.warning(
                        "Command result timeout: command_id=%s action=%s",
                        command.command_id,
                        action,
                    )

        if command.state == CommandState.COMPLETED:
            return command.as_dict()
        raise self._execution_error(command)

    def _prepare_message(
        self,
        *,
        action: str,
        params: dict[str, Any],
        prepared_message: dict[str, Any] | None,
    ) -> tuple[str, str, dict[str, Any]]:
        if prepared_message is None:
            command_id = str(uuid.uuid4())
            message_id = str(uuid.uuid4())
            message = server_envelope(
                "command.request",
                {
                    "command_id": command_id,
                    "action": action,
                    "params": dict(params),
                },
                protocol_version=self._protocol_version,
                message_id=message_id,
            )
        else:
            message = prepared_message
            data = message.get("data") if isinstance(message, dict) else None
            message_id = message.get("id") if isinstance(message, dict) else None
            command_id = data.get("command_id") if isinstance(data, dict) else None
            valid = (
                isinstance(message, dict)
                and message.get("version") == self._protocol_version
                and message.get("type") == "command.request"
                and message.get("source") == "vehicle_server"
                and isinstance(message.get("timestamp"), str)
                and bool(message["timestamp"].strip())
                and isinstance(message_id, str)
                and bool(message_id.strip())
                and isinstance(command_id, str)
                and bool(command_id.strip())
                and isinstance(data, dict)
                and data.get("action") == action
                and data.get("params") == params
            )
            if not valid:
                raise CommandError(
                    "INVALID_COMMAND_ENVELOPE",
                    "Prepared command must be a Protocol v1 command.request matching action and params",
                    status_code=422,
                )

        try:
            # Freeze the exact payload so the lifecycle response, log and wire send
            # all expose the same JSON object even if caller-owned data later changes.
            frozen = json.loads(
                json.dumps(message, ensure_ascii=False, allow_nan=False)
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise CommandError(
                "INVALID_COMMAND_JSON",
                f"Command payload is not JSON serializable: {exc}",
                status_code=422,
            ) from exc
        return str(message_id), str(command_id), frozen

    async def handle_ack(self, *, session_id: str, message: Any) -> bool:
        data = message.get("data") if isinstance(message, dict) else None
        command_id = data.get("command_id") if isinstance(data, dict) else None
        if not isinstance(command_id, str):
            logger.warning("command.ack missing command_id: session=%s", session_id)
            return False
        async with self._lock:
            command = self._commands.get(command_id)
            if command is None:
                logger.warning("Unknown or expired command ACK: command_id=%s", command_id)
                return False
            if command.session_id != session_id:
                logger.warning(
                    "Command ACK session mismatch: command_id=%s expected=%s actual=%s",
                    command_id,
                    command.session_id,
                    session_id,
                )
                return False
            if command.terminal or command.state == CommandState.ACKNOWLEDGED:
                logger.debug(
                    "Duplicate or late command ACK ignored: command_id=%s state=%s",
                    command_id,
                    command.state.value,
                )
                return False

            command.ack = dict(data)
            command.ack_at = utc_now()
            accepted = data.get("accepted") is True
            if accepted:
                command.state = CommandState.ACKNOWLEDGED
                logger.info(
                    "Command acknowledged: command_id=%s action=%s",
                    command_id,
                    command.action,
                )
            else:
                self._finish_locked(
                    command,
                    state=CommandState.REJECTED,
                    error=data.get("error")
                    or {
                        "code": "COMMAND_REJECTED",
                        "message": "Android rejected the command",
                    },
                )
                logger.info(
                    "Command rejected: command_id=%s action=%s",
                    command_id,
                    command.action,
                )
            if not command.ack_future.done():
                command.ack_future.set_result(command.ack)
            return True

    async def handle_result(self, *, session_id: str, message: Any) -> bool:
        data = message.get("data") if isinstance(message, dict) else None
        command_id = data.get("command_id") if isinstance(data, dict) else None
        if not isinstance(command_id, str):
            logger.warning("command.result missing command_id: session=%s", session_id)
            return False
        async with self._lock:
            command = self._commands.get(command_id)
            if command is None:
                logger.warning(
                    "Unknown or expired command result: command_id=%s", command_id
                )
                return False
            if command.session_id != session_id:
                logger.warning(
                    "Command result session mismatch: command_id=%s expected=%s actual=%s",
                    command_id,
                    command.session_id,
                    session_id,
                )
                return False
            if command.terminal:
                logger.debug(
                    "Duplicate or late command result ignored: command_id=%s state=%s",
                    command_id,
                    command.state.value,
                )
                return False

            command.result = dict(data)
            status = data.get("status")
            if status == "ok":
                self._finish_locked(command, state=CommandState.COMPLETED)
                logger.info(
                    "Command completed: command_id=%s action=%s",
                    command_id,
                    command.action,
                )
            else:
                self._finish_locked(
                    command,
                    state=CommandState.FAILED,
                    error=data.get("error")
                    or {
                        "code": "COMMAND_FAILED",
                        "message": "Android returned a non-ok command result",
                    },
                )
                logger.info(
                    "Command failed: command_id=%s action=%s",
                    command_id,
                    command.action,
                )
            # A final result is sufficient to wake an execution even if a broken
            # client omitted its ACK; acknowledged remains false in the response.
            if not command.ack_future.done():
                command.ack_future.set_result(None)
            if not command.result_future.done():
                command.result_future.set_result(command.result)
            return True

    async def handle_disconnect(self, *, session_id: str) -> int:
        async with self._lock:
            affected = [
                command
                for command in self._commands.values()
                if command.session_id == session_id and not command.terminal
            ]
            for command in affected:
                self._finish_locked(
                    command,
                    state=CommandState.CONNECTION_LOST,
                    error={
                        "code": "CONNECTION_LOST",
                        "message": "Android disconnected while the command was pending",
                    },
                )
                logger.info(
                    "Pending command cancelled because Android disconnected: "
                    "command_id=%s action=%s session=%s",
                    command.command_id,
                    command.action,
                    session_id,
                )
            return len(affected)

    async def recent(self, *, limit: int = 50) -> list[dict[str, Any]]:
        async with self._lock:
            commands = list(self._commands.values())[-limit:]
            return [command.as_dict() for command in reversed(commands)]

    async def get(self, command_id: str) -> dict[str, Any] | None:
        async with self._lock:
            command = self._commands.get(command_id)
            return command.as_dict() if command is not None else None

    async def _finish(
        self,
        command: PendingCommand,
        *,
        state: CommandState,
        error: Any = None,
    ) -> None:
        async with self._lock:
            if not command.terminal:
                self._finish_locked(command, state=state, error=error)

    def _finish_locked(
        self,
        command: PendingCommand,
        *,
        state: CommandState,
        error: Any = None,
    ) -> None:
        command.state = state
        command.error = error
        command.completed_at = utc_now()
        if not command.ack_future.done() and state in {
            CommandState.REJECTED,
            CommandState.ACK_TIMEOUT,
            CommandState.CONNECTION_LOST,
            CommandState.FAILED,
        }:
            command.ack_future.set_result(None)
        if not command.result_future.done() and state in TERMINAL_STATES:
            command.result_future.set_result(command.result)
        self._prune_locked()

    def _prune_locked(self) -> None:
        while len(self._commands) > self._history_limit:
            removable = next(
                (
                    command_id
                    for command_id, command in self._commands.items()
                    if command.terminal
                ),
                None,
            )
            if removable is None:
                break
            self._commands.pop(removable, None)

    @staticmethod
    def _execution_error(command: PendingCommand) -> CommandError:
        status_codes = {
            CommandState.REJECTED: 409,
            CommandState.ACK_TIMEOUT: 504,
            CommandState.RESULT_TIMEOUT: 504,
            CommandState.CONNECTION_LOST: 503,
            CommandState.FAILED: 502,
        }
        error = command.error if isinstance(command.error, dict) else {}
        return CommandError(
            str(error.get("code") or command.state.value),
            str(error.get("message") or f"Command ended in {command.state.value}"),
            status_code=status_codes.get(command.state, 500),
            command=command.as_dict(),
        )

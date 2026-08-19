from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from shsnavi_server.android.websocket import AndroidSessionManager
from shsnavi_server.command.errors import CommandError
from shsnavi_server.command.manager import CommandManager
from shsnavi_server.state.models import NavigationSnapshot
from shsnavi_server.state.navigation import NavigationStateStore

from .results import command_result_payload


def _nonempty_string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _selected_route_id(payload: dict[str, Any]) -> str | None:
    direct = _nonempty_string(payload.get("selected_route_id"))
    if direct is not None:
        return direct
    direct = _nonempty_string(payload.get("route_id"))
    if direct is not None:
        return direct
    selected = payload.get("selected_route")
    if isinstance(selected, dict):
        return _nonempty_string(selected.get("route_id")) or _nonempty_string(
            selected.get("id")
        )
    return None


class NavigationService:
    def __init__(
        self,
        *,
        command_manager: CommandManager,
        android_sessions: AndroidSessionManager,
        state_store: NavigationStateStore,
    ) -> None:
        self._commands = command_manager
        self._sessions = android_sessions
        self._state = state_store

    async def plan_route(
        self,
        *,
        destination: dict[str, Any],
        strategy: str = "recommended",
        present_ui: bool = False,
    ) -> dict[str, Any]:
        _, payload = await self.execute_plan_route(
            destination=destination,
            strategy=strategy,
            present_ui=present_ui,
        )
        return payload

    async def execute_plan_route(
        self,
        *,
        destination: dict[str, Any],
        strategy: str = "recommended",
        present_ui: bool = False,
        prepared_message: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        prepared = (
            {"prepared_message": prepared_message}
            if prepared_message is not None
            else {}
        )
        command = await self._commands.execute(
            action="navigation.plan_route",
            params={
                "destination": dict(destination),
                "strategy": strategy,
                "present_ui": present_ui,
            },
            **prepared,
        )
        payload = command_result_payload(
            command,
            code="INVALID_ROUTE_RESULT",
            message="Android returned an invalid navigation.plan_route result",
        )
        route_session_id = _nonempty_string(payload.get("route_session_id"))
        selected_route_id = _selected_route_id(payload)
        routes_value = payload.get("routes")
        routes = list(routes_value) if isinstance(routes_value, list) else None
        if route_session_id is None or selected_route_id is None:
            raise CommandError(
                "INVALID_ROUTE_RESULT",
                "Android route result is missing route_session_id or selected_route_id",
                status_code=502,
                command=command,
            )
        if not await self._state.set_current_route(
            session_id=command["session_id"],
            destination=destination,
            route_session_id=route_session_id,
            selected_route_id=selected_route_id,
            routes=routes,
            raw_result=payload,
        ):
            raise CommandError(
                "CLIENT_SESSION_CHANGED",
                "Android disconnected or changed before route state could be saved",
                status_code=409,
                command=command,
            )
        return command, payload

    async def start_guidance(
        self,
        *,
        route_session_id: str | None = None,
        route_id: str | None = None,
    ) -> dict[str, Any]:
        _, payload = await self.execute_start_guidance(
            route_session_id=route_session_id,
            route_id=route_id,
        )
        return payload

    async def execute_start_guidance(
        self,
        *,
        route_session_id: str | None = None,
        route_id: str | None = None,
        prepared_message: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        expected_session_id: str | None = None
        if route_session_id is None and route_id is None:
            context = await self._state.current_route()
            if context is None:
                raise CommandError(
                    "NO_CURRENT_ROUTE",
                    "No current route is available for guidance",
                    status_code=409,
                )
            route_session_id = context.route_session_id
            route_id = context.selected_route_id
            expected_session_id = context.android_session_id
        elif route_session_id is None or route_id is None:
            raise CommandError(
                "INVALID_ROUTE_REFERENCE",
                "route_session_id and route_id must be provided together",
                status_code=400,
            )

        prepared = (
            {"prepared_message": prepared_message}
            if prepared_message is not None
            else {}
        )
        command = await self._commands.execute(
            action="navigation.start_guidance",
            params={
                "route_session_id": route_session_id,
                "route_id": route_id,
            },
            expected_session_id=expected_session_id,
            **prepared,
        )
        payload = command_result_payload(
            command,
            code="INVALID_NAVIGATION_RESULT",
            message="Android returned an invalid navigation.start_guidance result",
        )
        return command, payload

    async def stop_guidance(self) -> dict[str, Any]:
        _, payload = await self.execute_stop_guidance()
        return payload

    async def execute_stop_guidance(
        self, *, prepared_message: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        prepared = (
            {"prepared_message": prepared_message}
            if prepared_message is not None
            else {}
        )
        command = await self._commands.execute(
            action="navigation.stop_guidance",
            params={},
            **prepared,
        )
        payload = command_result_payload(
            command,
            code="INVALID_NAVIGATION_RESULT",
            message="Android returned an invalid navigation.stop_guidance result",
        )
        return command, payload

    async def clear_route(self) -> dict[str, Any]:
        _, payload = await self.execute_clear_route()
        return payload

    async def execute_clear_route(
        self, *, prepared_message: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        session = await self._sessions.current_session()
        if session is None:
            raise CommandError(
                "CLIENT_NOT_CONNECTED", "No active Android connection", status_code=503
            )
        prepared = (
            {"prepared_message": prepared_message}
            if prepared_message is not None
            else {}
        )
        command = await self._commands.execute(
            action="navigation.clear_route",
            params={},
            expected_session_id=session.session_id,
            **prepared,
        )
        payload = command_result_payload(
            command,
            code="INVALID_NAVIGATION_RESULT",
            message="Android returned an invalid navigation.clear_route result",
        )
        if not await self._state.clear_current_route(session_id=command["session_id"]):
            raise CommandError(
                "CLIENT_SESSION_CHANGED",
                "Android disconnected or changed before route state could be cleared",
                status_code=409,
                command=command,
            )
        return command, payload

    async def get_state(self, *, refresh: bool = True) -> dict[str, Any] | None:
        if not refresh:
            return (await self._state.snapshot())["navigation_state"]

        _, state = await self.execute_get_state()
        return state

    async def execute_get_state(
        self, *, prepared_message: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:

        prepared = (
            {"prepared_message": prepared_message}
            if prepared_message is not None
            else {}
        )
        command = await self._commands.execute(
            action="navigation.get_state",
            params={},
            **prepared,
        )
        payload = command_result_payload(
            command,
            code="INVALID_NAVIGATION_STATE",
            message="Android returned an invalid navigation.get_state result",
        )
        # Protocol v1 defines command.result.data.result itself as the canonical
        # navigation snapshot. Do not guess legacy state/navigation_state wrappers.
        try:
            state_data = NavigationSnapshot.model_validate(payload).as_dict()
        except ValidationError as exc:
            raise CommandError(
                "INVALID_NAVIGATION_STATE",
                "Android returned a navigation.get_state result that does not match Protocol v1",
                status_code=502,
                command=command,
            ) from exc
        if not await self._state.update_navigation_state(
            session_id=command["session_id"],
            data=state_data,
            source="command.result",
        ):
            raise CommandError(
                "CLIENT_SESSION_CHANGED",
                "Android disconnected or changed before navigation state could be saved",
                status_code=409,
                command=command,
            )
        return command, (await self._state.snapshot())["navigation_state"]

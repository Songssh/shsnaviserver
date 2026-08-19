from __future__ import annotations

import asyncio
from typing import Any

from shsnavi_server.core.connection_state import utc_timestamp

from pydantic import ValidationError

from .models import (
    CurrentRouteContext,
    LatestLocation,
    NavigationSnapshot,
    NavigationStateSnapshot,
)


class NavigationStateStore:
    """Owns only the latest state for the currently active Android session."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._android_session_id: str | None = None
        self._latest_location: LatestLocation | None = None
        self._navigation_state: NavigationStateSnapshot | None = None
        self._current_route: CurrentRouteContext | None = None

    async def activate_session(self, *, session_id: str) -> None:
        async with self._lock:
            self._android_session_id = session_id
            self._latest_location = None
            self._navigation_state = None
            self._current_route = None

    async def clear_session(self, *, session_id: str) -> bool:
        async with self._lock:
            if self._android_session_id != session_id:
                return False
            self._android_session_id = None
            self._latest_location = None
            self._navigation_state = None
            self._current_route = None
            return True

    async def update_location(
        self,
        *,
        session_id: str,
        data: Any,
        received_at: str | None = None,
    ) -> bool:
        if not isinstance(data, dict):
            return False
        async with self._lock:
            if self._android_session_id != session_id:
                return False
            self._latest_location = LatestLocation(
                data=dict(data),
                received_at=received_at or utc_timestamp(),
                android_session_id=session_id,
            )
            return True

    async def update_navigation_state(
        self,
        *,
        session_id: str,
        data: Any,
        source: str | None,
        received_at: str | None = None,
    ) -> bool:
        if not isinstance(data, dict):
            return False
        try:
            canonical = NavigationSnapshot.model_validate(data)
        except ValidationError:
            return False
        async with self._lock:
            if self._android_session_id != session_id:
                return False
            self._navigation_state = NavigationStateSnapshot(
                data=canonical,
                received_at=received_at or utc_timestamp(),
                android_session_id=session_id,
                source=source,
            )
            return True

    async def set_current_route(
        self,
        *,
        session_id: str,
        destination: dict[str, Any],
        route_session_id: str,
        selected_route_id: str,
        routes: list[Any] | None,
        raw_result: dict[str, Any],
        planned_at: str | None = None,
    ) -> bool:
        async with self._lock:
            if self._android_session_id != session_id:
                return False
            self._current_route = CurrentRouteContext(
                destination=dict(destination),
                route_session_id=route_session_id,
                selected_route_id=selected_route_id,
                routes=list(routes) if routes is not None else None,
                planned_at=planned_at or utc_timestamp(),
                android_session_id=session_id,
                raw_result=dict(raw_result),
            )
            return True

    async def clear_current_route(self, *, session_id: str) -> bool:
        async with self._lock:
            if self._android_session_id != session_id:
                return False
            self._current_route = None
            return True

    async def current_route(self) -> CurrentRouteContext | None:
        async with self._lock:
            route = self._current_route
            if (
                route is None
                or self._android_session_id is None
                or route.android_session_id != self._android_session_id
            ):
                return None
            return route

    async def snapshot(self) -> dict[str, Any]:
        async with self._lock:
            session_id = self._android_session_id
            location = self._latest_location
            navigation = self._navigation_state
            route = self._current_route
            return {
                "android_session_id": session_id,
                "connected": session_id is not None,
                "navigation_state": (
                    navigation.as_dict()
                    if navigation is not None
                    and navigation.android_session_id == session_id
                    else None
                ),
                "current_route": (
                    route.as_dict()
                    if route is not None and route.android_session_id == session_id
                    else None
                ),
                "latest_location": (
                    location.as_dict()
                    if location is not None
                    and location.android_session_id == session_id
                    else None
                ),
            }

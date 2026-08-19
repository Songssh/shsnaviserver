from __future__ import annotations

from typing import Any

from shsnavi_server.command.errors import CommandError
from shsnavi_server.command.manager import CommandManager

from .results import command_result_payload


class PlacesService:
    def __init__(self, *, command_manager: CommandManager) -> None:
        self._commands = command_manager

    async def search_places(
        self,
        query: str,
        *,
        limit: int = 5,
        present_ui: bool = False,
    ) -> list[dict[str, Any]]:
        _, places = await self.execute_search_places(
            query,
            limit=limit,
            present_ui=present_ui,
        )
        return places

    async def execute_search_places(
        self,
        query: str,
        *,
        limit: int = 5,
        present_ui: bool = False,
        prepared_message: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Execute the typed action and retain its managed lifecycle response."""

        prepared = (
            {"prepared_message": prepared_message}
            if prepared_message is not None
            else {}
        )
        command = await self._commands.execute(
            action="places.search",
            params={
                "query": query,
                "limit": limit,
                "present_ui": present_ui,
            },
            **prepared,
        )
        payload = command_result_payload(
            command,
            code="INVALID_PLACES_RESULT",
            message="Android returned an invalid places.search result",
        )
        places = payload.get("places")
        if not isinstance(places, list) or not all(
            isinstance(place, dict) for place in places
        ):
            raise CommandError(
                "INVALID_PLACES_RESULT",
                "Android places.search result does not contain a places list",
                status_code=502,
                command=command,
            )
        return command, [dict(place) for place in places]

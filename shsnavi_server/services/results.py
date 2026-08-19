from __future__ import annotations

from typing import Any

from shsnavi_server.command.errors import CommandError


def command_result_payload(
    command: dict[str, Any], *, code: str, message: str
) -> dict[str, Any]:
    """Return Android's successful result payload without normalizing its fields."""

    result_message = command.get("result")
    payload = result_message.get("result") if isinstance(result_message, dict) else None
    if not isinstance(payload, dict):
        raise CommandError(code, message, status_code=502, command=command)
    return dict(payload)

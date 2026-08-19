from __future__ import annotations

from typing import Any


class CommandError(RuntimeError):
    """Structured error returned by the command REST API."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int,
        command: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.command = command

    def detail(self) -> dict[str, Any]:
        value: dict[str, Any] = {"code": self.code, "message": str(self)}
        if self.command is not None:
            value["command"] = self.command
        return value

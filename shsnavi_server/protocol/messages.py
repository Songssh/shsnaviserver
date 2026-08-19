from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ParsedFrame:
    """The lossless result of parsing an Android text frame."""

    raw_text: str
    value: Any = None
    error: str | None = None

    @property
    def is_json(self) -> bool:
        return self.error is None

    @property
    def message_type(self) -> str | None:
        if isinstance(self.value, dict):
            value = self.value.get("type")
            return value if isinstance(value, str) else None
        return None


def parse_text_frame(raw_text: str) -> ParsedFrame:
    """Parse JSON without validating away unknown types or extra fields."""

    try:
        return ParsedFrame(raw_text=raw_text, value=json.loads(raw_text))
    except json.JSONDecodeError as exc:
        return ParsedFrame(
            raw_text=raw_text,
            error=f"{exc.msg} (line {exc.lineno}, column {exc.colno})",
        )

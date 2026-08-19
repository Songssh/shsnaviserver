from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _ExtensibleVoiceModel(BaseModel):
    """Typed Protocol v1 fields with lossless support for future additions."""

    model_config = ConfigDict(extra="allow")


class NavigationVoiceTarget(_ExtensibleVoiceModel):
    coordinate_system: str
    x: float
    y: float
    route_offset_m: int | None = Field(default=None, ge=0)


class NavigationVoiceTurn(_ExtensibleVoiceModel):
    type: str = Field(min_length=1)
    raw_type: int | None = None
    raw_name: str | None = None
    node_name: str | None = None
    direction_names: list[str] | None = None
    angle_deg: float | None = None
    target: NavigationVoiceTarget | None = None
    remaining_distance_m: int | None = Field(default=None, ge=0)


class NavigationVoiceData(_ExtensibleVoiceModel):
    """Normalized fields used by server logic plus optional raw SDK metadata."""

    voice_profile_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    guidance_mode: str = Field(min_length=1)
    voice_code: str = Field(min_length=1)
    voice_code_raw: int | None = None
    voice_code_name: str | None = None
    voice_distance: str = Field(min_length=1)
    voice_distance_raw: int | None = None
    voice_distance_name: str | None = None
    turn: NavigationVoiceTurn | None = None
    safety: dict[str, Any] | None = None
    route: dict[str, Any] | None = None

    @model_validator(mode="after")
    def require_turn_payload_for_turn_category(self) -> NavigationVoiceData:
        if self.category == "turn" and self.turn is None:
            raise ValueError("turn payload is required when category is 'turn'")
        return self


class NavigationVoiceEnvelope(_ExtensibleVoiceModel):
    version: Literal[1]
    id: str = Field(min_length=1)
    type: Literal["navigation.voice_guide"]
    timestamp: datetime
    source: Literal["android"]
    data: NavigationVoiceData

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_include_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must include a UTC offset")
        return value

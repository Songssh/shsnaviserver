from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


VoiceStatus = Literal["available", "invalid", "missing"]


class VoiceManifest(BaseModel):
    """Metadata for one reusable voice-cloning reference profile."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    name: str = Field(min_length=1)
    reference_audio: str = Field(min_length=1)
    reference_text: str = ""
    language: str = Field(min_length=1)
    description: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "id",
        "name",
        "reference_audio",
        "language",
        "description",
    )
    @classmethod
    def strip_text_fields(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    @field_validator("reference_text")
    @classmethod
    def strip_optional_reference_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("reference_audio")
    @classmethod
    def require_reference_file(cls, value: str) -> str:
        if value.replace("\\", "/").rstrip("/") == ".":
            raise ValueError("must identify a reference audio file")
        return value


class VoiceProfileRecord(BaseModel):
    """Read-only voice profile discovery result exposed by the REST API."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str
    path: str
    reference_audio: str
    reference_text: str
    language: str
    available: bool
    status: VoiceStatus
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

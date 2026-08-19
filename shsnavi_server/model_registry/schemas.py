from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


ModelStatus = Literal["available", "invalid", "missing"]


class ModelDownloadMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["huggingface"]
    repo_id: str = Field(
        min_length=3,
        max_length=200,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$",
    )
    revision: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("repo_id", "revision")
    @classmethod
    def strip_download_fields(cls, value: str | None) -> str | None:
        return value.strip() if isinstance(value, str) else value


class ModelManifest(BaseModel):
    """Common model.json fields; type-specific data remains opaque metadata."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    name: str = Field(min_length=1)
    type: str = Field(min_length=1)
    version: str = Field(min_length=1)
    runtime: str = Field(min_length=1)
    entrypoint: str = Field(min_length=1)
    description: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    download: ModelDownloadMetadata | None = None

    @field_validator(
        "id",
        "name",
        "type",
        "version",
        "runtime",
        "entrypoint",
        "description",
    )
    @classmethod
    def strip_text_fields(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    @field_validator("entrypoint")
    @classmethod
    def require_representative_artifact(cls, value: str) -> str:
        if value.replace("\\", "/").rstrip("/") == ".":
            raise ValueError("must identify a representative model artifact file")
        return value


class ModelRecord(BaseModel):
    """Read-only discovery result exposed by the registry and REST API."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    type: str
    version: str
    runtime: str
    description: str
    path: str
    entrypoint: str
    available: bool
    status: ModelStatus
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    download: ModelDownloadMetadata | None = None

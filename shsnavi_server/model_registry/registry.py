from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .errors import ModelNotFoundError
from .schemas import ModelManifest, ModelRecord


class ModelRegistry:
    """Discovers and validates model manifests without loading model runtimes."""

    def __init__(self, *, root_directory: str | Path) -> None:
        # Construction is deliberately side-effect free. Discovery happens only when
        # list/get is requested, and the directory is never created by the registry.
        self._root_directory = Path(root_directory).expanduser().resolve()

    @property
    def root_directory(self) -> Path:
        return self._root_directory

    def list_models(self, *, model_type: str | None = None) -> list[ModelRecord]:
        records = self._discover()
        normalized_type = model_type.strip().casefold() if model_type else None
        if normalized_type:
            records = [
                record
                for record in records
                if record.type.casefold() == normalized_type
            ]
        return records

    def get_model(self, model_id: str) -> ModelRecord:
        for record in self._discover():
            if record.id == model_id:
                return record
        raise ModelNotFoundError(f"Model '{model_id}' was not found")

    def _discover(self) -> list[ModelRecord]:
        if not self._root_directory.is_dir():
            return []

        try:
            manifests = sorted(
                self._root_directory.rglob("model.json"),
                key=lambda path: str(path).casefold(),
            )
        except OSError:
            # A missing/unreadable root is an empty registry, not a server failure.
            return []

        records = [self._read_manifest(path) for path in manifests]
        records = self._mark_duplicate_ids(records)
        return sorted(
            records,
            key=lambda record: (
                record.type.casefold(),
                record.name.casefold(),
                record.id.casefold(),
                record.path.casefold(),
            ),
        )

    def _read_manifest(self, manifest_path: Path) -> ModelRecord:
        model_directory = manifest_path.parent.resolve()
        raw: Any = None
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return self._invalid_record(
                model_directory,
                raw=None,
                error=(
                    f"Invalid JSON in model.json at line {exc.lineno}, "
                    f"column {exc.colno}: {exc.msg}"
                ),
            )
        except (OSError, UnicodeError) as exc:
            return self._invalid_record(
                model_directory,
                raw=None,
                error=f"Unable to read model.json: {exc}",
            )

        try:
            manifest = ModelManifest.model_validate(raw)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in exc.errors(include_context=False, include_url=False)
            )
            return self._invalid_record(
                model_directory,
                raw=raw,
                error=f"Manifest validation failed: {details}",
            )

        entrypoint_path = (model_directory / manifest.entrypoint).resolve()
        try:
            entrypoint_path.relative_to(model_directory)
        except ValueError:
            return self._record_from_manifest(
                manifest,
                model_directory=model_directory,
                available=False,
                status="invalid",
                error="Entrypoint must resolve inside the model directory",
            )

        if not entrypoint_path.is_file():
            return self._record_from_manifest(
                manifest,
                model_directory=model_directory,
                available=False,
                status="missing",
                error=f"Entrypoint file does not exist: {manifest.entrypoint}",
            )

        return self._record_from_manifest(
            manifest,
            model_directory=model_directory,
            available=True,
            status="available",
            error=None,
        )

    def _record_from_manifest(
        self,
        manifest: ModelManifest,
        *,
        model_directory: Path,
        available: bool,
        status: str,
        error: str | None,
    ) -> ModelRecord:
        return ModelRecord(
            id=manifest.id,
            name=manifest.name,
            type=manifest.type,
            version=manifest.version,
            runtime=manifest.runtime,
            description=manifest.description,
            path=str(model_directory),
            entrypoint=manifest.entrypoint,
            available=available,
            status=status,
            error=error,
            metadata=dict(manifest.metadata),
            download=manifest.download,
        )

    def _invalid_record(
        self,
        model_directory: Path,
        *,
        raw: Any,
        error: str,
    ) -> ModelRecord:
        data = raw if isinstance(raw, dict) else {}
        return ModelRecord(
            id=self._text_or_default(data.get("id"), model_directory.name),
            name=self._text_or_default(data.get("name"), model_directory.name),
            type=self._text_or_default(
                data.get("type"), self._type_from_path(model_directory)
            ),
            version=self._text_or_default(data.get("version"), "unknown"),
            runtime=self._text_or_default(data.get("runtime"), "unknown"),
            description=self._text_or_default(data.get("description"), ""),
            path=str(model_directory),
            entrypoint=self._text_or_default(data.get("entrypoint"), ""),
            available=False,
            status="invalid",
            error=error,
            metadata=(
                dict(data["metadata"])
                if isinstance(data.get("metadata"), dict)
                else {}
            ),
            download=None,
        )

    def _type_from_path(self, model_directory: Path) -> str:
        try:
            relative = model_directory.relative_to(self._root_directory)
        except ValueError:
            return "unknown"
        return relative.parts[0] if len(relative.parts) >= 2 else "unknown"

    @staticmethod
    def _text_or_default(value: Any, default: str) -> str:
        return value.strip() if isinstance(value, str) and value.strip() else default

    @staticmethod
    def _mark_duplicate_ids(records: list[ModelRecord]) -> list[ModelRecord]:
        indexes: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            indexes[record.id].append(index)

        updated = list(records)
        for model_id, duplicate_indexes in indexes.items():
            if len(duplicate_indexes) < 2:
                continue
            for index in duplicate_indexes:
                existing = updated[index]
                duplicate_error = f"Duplicate model id '{model_id}'"
                if existing.error:
                    duplicate_error = f"{existing.error}; {duplicate_error}"
                updated[index] = existing.model_copy(
                    update={
                        "available": False,
                        "status": "invalid",
                        "error": duplicate_error,
                    }
                )
        return updated

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .errors import VoiceProfileNotFoundError
from .schemas import VoiceManifest, VoiceProfileRecord


class VoiceProfileRegistry:
    """Discovers voice manifests without loading audio or a TTS runtime."""

    def __init__(self, *, root_directory: str | Path) -> None:
        self._root_directory = Path(root_directory).expanduser().resolve()

    @property
    def root_directory(self) -> Path:
        return self._root_directory

    def list_voices(self) -> list[VoiceProfileRecord]:
        return self._discover()

    def get_voice(self, voice_id: str) -> VoiceProfileRecord:
        for record in self._discover():
            if record.id == voice_id:
                return record
        raise VoiceProfileNotFoundError(f"Voice profile '{voice_id}' was not found")

    def _discover(self) -> list[VoiceProfileRecord]:
        if not self._root_directory.is_dir():
            return []

        try:
            manifests = sorted(
                self._root_directory.rglob("voice.json"),
                key=lambda path: str(path).casefold(),
            )
        except OSError:
            return []

        records = [self._read_manifest(path) for path in manifests]
        records = self._mark_duplicate_ids(records)
        return sorted(
            records,
            key=lambda record: (
                record.name.casefold(),
                record.id.casefold(),
                record.path.casefold(),
            ),
        )

    def _read_manifest(self, manifest_path: Path) -> VoiceProfileRecord:
        profile_directory = manifest_path.parent.resolve()
        raw: Any = None
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return self._invalid_record(
                profile_directory,
                raw=None,
                error=(
                    f"Invalid JSON in voice.json at line {exc.lineno}, "
                    f"column {exc.colno}: {exc.msg}"
                ),
            )
        except (OSError, UnicodeError) as exc:
            return self._invalid_record(
                profile_directory,
                raw=None,
                error=f"Unable to read voice.json: {exc}",
            )

        try:
            manifest = VoiceManifest.model_validate(raw)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in exc.errors(include_context=False, include_url=False)
            )
            return self._invalid_record(
                profile_directory,
                raw=raw,
                error=f"Manifest validation failed: {details}",
            )

        reference_path = (profile_directory / manifest.reference_audio).resolve()
        try:
            reference_path.relative_to(profile_directory)
        except ValueError:
            return self._record_from_manifest(
                manifest,
                profile_directory=profile_directory,
                available=False,
                status="invalid",
                error="Reference audio must resolve inside the voice profile directory",
            )

        if not reference_path.is_file():
            return self._record_from_manifest(
                manifest,
                profile_directory=profile_directory,
                available=False,
                status="missing",
                error=f"Reference audio file does not exist: {manifest.reference_audio}",
            )

        return self._record_from_manifest(
            manifest,
            profile_directory=profile_directory,
            available=True,
            status="available",
            error=None,
        )

    @staticmethod
    def _record_from_manifest(
        manifest: VoiceManifest,
        *,
        profile_directory: Path,
        available: bool,
        status: str,
        error: str | None,
    ) -> VoiceProfileRecord:
        return VoiceProfileRecord(
            id=manifest.id,
            name=manifest.name,
            description=manifest.description,
            path=str(profile_directory),
            reference_audio=manifest.reference_audio,
            reference_text=manifest.reference_text,
            language=manifest.language,
            available=available,
            status=status,
            error=error,
            metadata=dict(manifest.metadata),
        )

    def _invalid_record(
        self,
        profile_directory: Path,
        *,
        raw: Any,
        error: str,
    ) -> VoiceProfileRecord:
        data = raw if isinstance(raw, dict) else {}
        return VoiceProfileRecord(
            id=self._text_or_default(data.get("id"), profile_directory.name),
            name=self._text_or_default(data.get("name"), profile_directory.name),
            description=self._text_or_default(data.get("description"), ""),
            path=str(profile_directory),
            reference_audio=self._text_or_default(data.get("reference_audio"), ""),
            reference_text=self._text_or_default(data.get("reference_text"), ""),
            language=self._text_or_default(data.get("language"), ""),
            available=False,
            status="invalid",
            error=error,
            metadata=(
                dict(data["metadata"])
                if isinstance(data.get("metadata"), dict)
                else {}
            ),
        )

    @staticmethod
    def _text_or_default(value: Any, default: str) -> str:
        return value.strip() if isinstance(value, str) and value.strip() else default

    @staticmethod
    def _mark_duplicate_ids(
        records: list[VoiceProfileRecord],
    ) -> list[VoiceProfileRecord]:
        indexes: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            indexes[record.id].append(index)

        updated = list(records)
        for voice_id, duplicate_indexes in indexes.items():
            if len(duplicate_indexes) < 2:
                continue
            for index in duplicate_indexes:
                existing = updated[index]
                duplicate_error = f"Duplicate voice profile id '{voice_id}'"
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

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from shsnavi_server.voice_registry import (
    VoiceProfileNotFoundError,
    VoiceProfileRecord,
    VoiceProfileRegistry,
)


class VoiceProfileResolutionError(RuntimeError):
    """No usable requested or default voice profile is available."""


@dataclass(frozen=True, slots=True)
class ResolvedVoiceProfile:
    requested_id: str
    resolved_id: str
    fallback_used: bool
    reference_audio_path: Path
    reference_text: str
    language: str
    record: VoiceProfileRecord


class VoiceProfileResolver:
    def __init__(
        self,
        *,
        registry: VoiceProfileRegistry,
        default_voice_id: str = "default",
    ) -> None:
        self._registry = registry
        self._default_voice_id = default_voice_id

    def resolve(self, requested_id: str) -> ResolvedVoiceProfile:
        requested = self._get(requested_id)
        if self._usable(requested):
            return self._resolved(requested_id, requested, fallback_used=False)

        default = self._get(self._default_voice_id)
        if requested_id != self._default_voice_id and self._usable(default):
            return self._resolved(requested_id, default, fallback_used=True)

        requested_reason = self._reason(requested_id, requested)
        default_reason = self._reason(self._default_voice_id, default)
        raise VoiceProfileResolutionError(
            f"Voice profile resolution failed: requested={requested_reason}; "
            f"default={default_reason}"
        )

    def _get(self, voice_id: str) -> VoiceProfileRecord | None:
        try:
            return self._registry.get_voice(voice_id)
        except VoiceProfileNotFoundError:
            return None

    @staticmethod
    def _usable(record: VoiceProfileRecord | None) -> bool:
        return bool(
            record is not None
            and record.available
            and record.status == "available"
            and record.language
        )

    @staticmethod
    def _reason(voice_id: str, record: VoiceProfileRecord | None) -> str:
        if record is None:
            return f"{voice_id}:not_found"
        return f"{voice_id}:{record.status}"

    @staticmethod
    def _resolved(
        requested_id: str,
        record: VoiceProfileRecord,
        *,
        fallback_used: bool,
    ) -> ResolvedVoiceProfile:
        return ResolvedVoiceProfile(
            requested_id=requested_id,
            resolved_id=record.id,
            fallback_used=fallback_used,
            reference_audio_path=(Path(record.path) / record.reference_audio).resolve(),
            reference_text=record.reference_text,
            language=record.language,
            record=record,
        )

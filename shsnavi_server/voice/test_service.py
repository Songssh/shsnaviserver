from __future__ import annotations

import asyncio
import time
import wave
from pathlib import Path
from typing import Any

from shsnavi_server.voice_registry import (
    VoiceProfileNotFoundError,
    VoiceProfileRegistry,
)

from .audio_store import TemporaryAudioStore


class TtsTestError(RuntimeError):
    pass


class TtsTestBusyError(TtsTestError):
    pass


class TtsTestVoiceUnavailableError(TtsTestError):
    pass


class TtsTestService:
    """One-at-a-time direct TTS test path sharing runtime and temporary audio."""

    def __init__(
        self,
        *,
        synthesizer: Any,
        voice_registry: VoiceProfileRegistry,
        audio_store: TemporaryAudioStore,
    ) -> None:
        self._synthesizer = synthesizer
        self._voice_registry = voice_registry
        self._audio_store = audio_store
        self._lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self._lock.locked()

    async def generate(self, *, text: str, voice_profile_id: str) -> dict[str, Any]:
        if self._lock.locked():
            raise TtsTestBusyError("Another Test TTS request is already running")
        async with self._lock:
            return await asyncio.to_thread(
                self._generate_sync,
                text=text,
                voice_profile_id=voice_profile_id,
            )

    def _generate_sync(self, *, text: str, voice_profile_id: str) -> dict[str, Any]:
        try:
            voice = self._voice_registry.get_voice(voice_profile_id)
        except VoiceProfileNotFoundError as exc:
            raise TtsTestVoiceUnavailableError(str(exc)) from exc
        if not voice.available or voice.status != "available":
            raise TtsTestVoiceUnavailableError(
                f"Voice profile '{voice_profile_id}' is {voice.status}: "
                f"{voice.error or 'reference audio is unavailable'}"
            )
        reference_audio = (Path(voice.path) / voice.reference_audio).resolve()

        started = time.perf_counter()
        synthesis = self._synthesizer.synthesize(
            text=text,
            reference_audio=reference_audio,
            reference_text=voice.reference_text,
            language=voice.language,
        )
        generation_ms = round((time.perf_counter() - started) * 1000, 3)
        artifact = self._audio_store.save_wav(
            synthesis.waveform,
            synthesis.sample_rate,
        )
        runtime = getattr(synthesis, "runtime", None)
        if not isinstance(runtime, dict):
            try:
                current = self._synthesizer.status()
            except Exception:
                current = {}
            runtime = dict(current) if isinstance(current, dict) else {}

        duration_seconds: float | None = None
        try:
            with wave.open(str(artifact.path), "rb") as audio:
                frame_rate = audio.getframerate()
                if frame_rate > 0:
                    duration_seconds = round(audio.getnframes() / frame_rate, 3)
        except (OSError, wave.Error):
            duration_seconds = None

        model_id = runtime.get("loaded_model_id") or runtime.get("model_id")
        return {
            "model_id": model_id,
            "voice_clone_mode": runtime.get("voice_clone_mode"),
            "voice_profile_id": voice.id,
            "voice_profile_name": voice.name,
            "text": text,
            "generation_ms": generation_ms,
            "audio_duration_seconds": duration_seconds,
            "audio_id": artifact.audio_id,
            "audio_status": "available",
            "format": artifact.format,
            "created_at": artifact.created_at,
            "expires_at": artifact.expires_at,
            "runtime": runtime,
        }

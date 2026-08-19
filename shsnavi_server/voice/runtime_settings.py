from __future__ import annotations

import json
import logging
import os
import threading
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from shsnavi_server.model_registry import ModelNotFoundError, ModelRegistry


logger = logging.getLogger(__name__)

QWEN_TTS_MODEL_NAMES = {
    "qwen3_tts_0_6b": "Qwen3-TTS 0.6B Base",
    "qwen3_tts_1_7b": "Qwen3-TTS 1.7B Base",
}
SUPPORTED_QWEN_TTS_MODEL_IDS = frozenset(QWEN_TTS_MODEL_NAMES)
DEFAULT_QWEN_TTS_MODEL_ID = "qwen3_tts_1_7b"


class VoiceCloneMode(str, Enum):
    AUDIO_TEXT = "audio_text"
    AUDIO_ONLY = "audio_only"


class TtsRuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    voice_clone_mode: VoiceCloneMode = VoiceCloneMode.AUDIO_TEXT

    def validate_supported(self) -> TtsRuntimeSettings:
        if self.model_id not in SUPPORTED_QWEN_TTS_MODEL_IDS:
            supported = ", ".join(sorted(SUPPORTED_QWEN_TTS_MODEL_IDS))
            raise ValueError(
                f"Unsupported Qwen3-TTS model '{self.model_id}'; supported: {supported}"
            )
        return self


class TtsSettingsError(RuntimeError):
    pass


class TtsSettingsModelUnavailableError(TtsSettingsError):
    pass


class TtsSettingsPersistenceError(TtsSettingsError):
    pass


class TtsRuntimeNotConfigurableError(TtsSettingsError):
    pass


class TtsRuntimeSettingsStore:
    """Small atomic JSON store for runtime choices; config.yaml remains read-only."""

    def __init__(
        self,
        *,
        path: str | Path,
        default_model_id: str = DEFAULT_QWEN_TTS_MODEL_ID,
        default_voice_clone_mode: VoiceCloneMode = VoiceCloneMode.AUDIO_TEXT,
    ) -> None:
        self._path = Path(path).expanduser().resolve()
        self._lock = threading.RLock()
        try:
            self._default = TtsRuntimeSettings(
                model_id=default_model_id,
                voice_clone_mode=default_voice_clone_mode,
            ).validate_supported()
        except ValueError:
            logger.error(
                "Unsupported config.yaml TTS model '%s'; using compatibility default '%s'",
                default_model_id,
                DEFAULT_QWEN_TTS_MODEL_ID,
            )
            self._default = TtsRuntimeSettings(
                model_id=DEFAULT_QWEN_TTS_MODEL_ID,
                voice_clone_mode=VoiceCloneMode.AUDIO_TEXT,
            )

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> TtsRuntimeSettings:
        with self._lock:
            if not self._path.is_file():
                return self._default
            try:
                payload = json.loads(self._path.read_text(encoding="utf-8"))
                return TtsRuntimeSettings.model_validate(payload).validate_supported()
            except Exception as exc:
                logger.error(
                    "Unable to load TTS runtime settings from %s; using defaults: %s",
                    self._path,
                    exc,
                )
                return self._default

    def save(self, settings: TtsRuntimeSettings) -> None:
        settings = settings.validate_supported()
        temporary_path = self._path.with_suffix(f"{self._path.suffix}.tmp")
        with self._lock:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                temporary_path.write_text(
                    json.dumps(
                        settings.model_dump(mode="json"),
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                os.replace(temporary_path, self._path)
            except Exception as exc:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise TtsSettingsPersistenceError(
                    f"Unable to persist TTS settings: {exc}"
                ) from exc


class TtsRuntimeSettingsManager:
    """Validates, persists, and applies selected Qwen runtime settings."""

    def __init__(
        self,
        *,
        store: TtsRuntimeSettingsStore,
        model_registry: ModelRegistry,
        synthesizer: Any,
        initial_settings: TtsRuntimeSettings | None = None,
    ) -> None:
        self._store = store
        self._model_registry = model_registry
        self._synthesizer = synthesizer
        self._settings = initial_settings or store.load()
        self._lock = threading.RLock()

    @property
    def settings(self) -> TtsRuntimeSettings:
        with self._lock:
            return self._settings

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            settings = self._settings
        models = []
        for model_id, name in QWEN_TTS_MODEL_NAMES.items():
            try:
                record = self._model_registry.get_model(model_id)
            except ModelNotFoundError as exc:
                models.append(
                    {
                        "id": model_id,
                        "name": name,
                        "available": False,
                        "status": "missing",
                        "error": str(exc),
                    }
                )
            else:
                models.append(
                    {
                        "id": record.id,
                        "name": record.name,
                        "available": record.available,
                        "status": record.status,
                        "error": record.error,
                    }
                )
        try:
            runtime = self._synthesizer.status()
        except Exception as exc:
            runtime = {
                "state": "error",
                "selected_model_id": settings.model_id,
                "loaded_model_id": None,
                "voice_clone_mode": settings.voice_clone_mode.value,
                "last_error": f"Runtime status unavailable: {exc}",
            }
        return {
            "model_id": settings.model_id,
            "voice_clone_mode": settings.voice_clone_mode.value,
            "available_models": models,
            "runtime": runtime,
            "settings_path": str(self._store.path),
        }

    def apply(self, settings: TtsRuntimeSettings) -> dict[str, Any]:
        settings = settings.validate_supported()
        try:
            record = self._model_registry.get_model(settings.model_id)
        except ModelNotFoundError as exc:
            raise TtsSettingsModelUnavailableError(str(exc)) from exc
        if not record.available or record.status != "available":
            raise TtsSettingsModelUnavailableError(
                f"Model '{settings.model_id}' is {record.status}: "
                f"{record.error or 'download it from Models first'}"
            )

        with self._lock:
            current = self._settings
            if settings == current:
                self._store.save(settings)
                return self.snapshot()
            configure = getattr(self._synthesizer, "configure", None)
            if not callable(configure):
                raise TtsRuntimeNotConfigurableError(
                    "The active TTS synthesizer does not support runtime settings changes"
                )
            self._store.save(settings)
            try:
                configure(
                    model_id=settings.model_id,
                    voice_clone_mode=settings.voice_clone_mode,
                )
            except Exception:
                try:
                    self._store.save(current)
                except TtsSettingsPersistenceError:
                    logger.exception("Unable to restore previous TTS settings")
                raise
            self._settings = settings
        return self.snapshot()

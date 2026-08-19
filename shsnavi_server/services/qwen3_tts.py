from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shsnavi_server.model_registry import ModelNotFoundError, ModelRegistry


class QwenTtsError(RuntimeError):
    pass


class QwenTtsUnavailableError(QwenTtsError):
    pass


@dataclass(frozen=True, slots=True)
class TtsSynthesisResult:
    waveform: object
    sample_rate: int
    runtime: dict[str, Any] | None = None


RuntimeLoader = Callable[[Path, str], Any]


def _voice_clone_mode_value(value: Any) -> str:
    normalized = getattr(value, "value", value)
    if normalized not in {"audio_text", "audio_only"}:
        raise ValueError(f"Unsupported voice clone mode: {normalized}")
    return str(normalized)


class Qwen3TTSService:
    """Lazy, serialized adapter for selectable Qwen3-TTS Base models."""

    def __init__(
        self,
        *,
        model_registry: ModelRegistry,
        model_id: str = "qwen3_tts_1_7b",
        voice_clone_mode: Any = "audio_text",
        device: str = "auto",
        runtime_loader: RuntimeLoader | None = None,
    ) -> None:
        self._model_registry = model_registry
        self._selected_model_id = model_id
        self._voice_clone_mode = _voice_clone_mode_value(voice_clone_mode)
        self._configured_device = device
        self._runtime_loader = runtime_loader or self._load_qwen_runtime
        self._model: Any | None = None
        self._loaded_model_id: str | None = None
        self._model_path: str | None = None
        self._resolved_device: str | None = None
        self._state = "not_loaded"
        self._last_error: str | None = None
        self._switch_pending = False
        self._state_lock = threading.RLock()
        self._operation_lock = threading.Lock()

    def synthesize(
        self,
        *,
        text: str,
        reference_audio: Path,
        reference_text: str,
        language: str,
    ) -> TtsSynthesisResult:
        with self._operation_lock:
            with self._state_lock:
                selected_model_id = self._selected_model_id
                clone_mode = self._voice_clone_mode
            try:
                if clone_mode == "audio_text" and not reference_text.strip():
                    raise QwenTtsError(
                        "Reference text is required for Reference Audio + Text mode"
                    )
                model = self._ensure_loaded(selected_model_id)
                with self._state_lock:
                    runtime_snapshot = self._runtime_snapshot_locked(
                        model_id=selected_model_id,
                        voice_clone_mode=clone_mode,
                    )
                try:
                    wavs, sample_rate = model.generate_voice_clone(
                        text=text,
                        language=language,
                        ref_audio=str(reference_audio),
                        ref_text=(
                            reference_text
                            if clone_mode == "audio_text"
                            else None
                        ),
                        x_vector_only_mode=(clone_mode == "audio_only"),
                    )
                    if not wavs:
                        raise QwenTtsError("Qwen3-TTS returned no waveform")
                    result = TtsSynthesisResult(
                        waveform=wavs[0],
                        sample_rate=int(sample_rate),
                        runtime=runtime_snapshot,
                    )
                except Exception as exc:
                    with self._state_lock:
                        self._state = "error"
                        self._last_error = f"Inference failed: {exc}"
                    if isinstance(exc, QwenTtsError):
                        raise
                    raise QwenTtsError(f"Qwen3-TTS inference failed: {exc}") from exc
                else:
                    with self._state_lock:
                        self._state = "ready"
                        self._last_error = None
                    return result
            finally:
                with self._state_lock:
                    if self._selected_model_id != selected_model_id:
                        self._reset_model_locked(clear_error=True)

    def configure(
        self,
        *,
        model_id: str,
        voice_clone_mode: Any,
    ) -> None:
        """Apply selection metadata immediately and unload only at a safe point."""

        clone_mode = _voice_clone_mode_value(voice_clone_mode)
        with self._state_lock:
            model_changed = model_id != self._selected_model_id
            self._selected_model_id = model_id
            self._voice_clone_mode = clone_mode
            if not model_changed:
                return
            self._last_error = None
            self._switch_pending = (
                self._loaded_model_id is not None
                and self._loaded_model_id != model_id
            )

        if self._operation_lock.acquire(blocking=False):
            try:
                with self._state_lock:
                    if self._loaded_model_id != self._selected_model_id:
                        self._reset_model_locked(clear_error=True)
            finally:
                self._operation_lock.release()

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "model_id": self._selected_model_id,
                "selected_model_id": self._selected_model_id,
                "loaded_model_id": self._loaded_model_id,
                "voice_clone_mode": self._voice_clone_mode,
                "state": self._state,
                "switch_pending": self._switch_pending,
                "model_path": self._model_path,
                "configured_device": self._configured_device,
                "device": self._resolved_device,
                "error": self._last_error,
                "last_error": self._last_error,
            }

    def close(self) -> None:
        with self._operation_lock:
            with self._state_lock:
                self._reset_model_locked(clear_error=True)
                self._state = "closed"

    def _ensure_loaded(self, model_id: str) -> Any:
        with self._state_lock:
            if self._model is not None and self._loaded_model_id == model_id:
                self._state = "ready"
                self._switch_pending = False
                return self._model
            if self._model is not None:
                self._reset_model_locked(clear_error=True)
            self._state = "loading"
            self._last_error = None
        try:
            record = self._model_registry.get_model(model_id)
        except ModelNotFoundError as exc:
            return self._fail_load(f"Model registry entry is missing: {exc}")
        if not record.available or record.status != "available":
            return self._fail_load(
                f"Model '{model_id}' is {record.status}: {record.error or 'unavailable'}"
            )

        model_path = Path(record.path).resolve()
        with self._state_lock:
            self._model_path = str(model_path)
        try:
            model = self._runtime_loader(model_path, self._configured_device)
        except Exception as exc:
            return self._fail_load(f"Qwen runtime load failed: {exc}", cause=exc)
        with self._state_lock:
            self._model = model
            self._loaded_model_id = model_id
            self._switch_pending = self._selected_model_id != model_id
            self._state = "ready"
        return model

    def _runtime_snapshot_locked(
        self,
        *,
        model_id: str,
        voice_clone_mode: str,
    ) -> dict[str, Any]:
        return {
            "model_id": model_id,
            "selected_model_id": model_id,
            "loaded_model_id": model_id,
            "voice_clone_mode": voice_clone_mode,
            "state": "ready",
            "model_path": self._model_path,
            "configured_device": self._configured_device,
            "device": self._resolved_device,
            "error": None,
            "last_error": None,
        }

    def _reset_model_locked(self, *, clear_error: bool) -> None:
        self._model = None
        self._loaded_model_id = None
        self._model_path = None
        self._resolved_device = None
        self._switch_pending = False
        self._state = "not_loaded"
        if clear_error:
            self._last_error = None

    def _fail_load(self, message: str, *, cause: Exception | None = None) -> Any:
        with self._state_lock:
            self._state = "unavailable" if cause is None else "error"
            self._last_error = message
        error = QwenTtsUnavailableError(message)
        if cause is not None:
            raise error from cause
        raise error

    def _load_qwen_runtime(self, model_path: Path, device: str) -> Any:
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except Exception as exc:
            raise QwenTtsUnavailableError(
                "Optional qwen-tts runtime is not installed or could not be imported"
            ) from exc

        resolved_device = device
        if device.casefold() == "auto":
            resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if resolved_device.startswith("cuda") else torch.float32
        with self._state_lock:
            self._resolved_device = resolved_device
        return Qwen3TTSModel.from_pretrained(
            str(model_path),
            device_map=resolved_device,
            dtype=dtype,
        )

from __future__ import annotations

import threading
import time
import uuid
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True, slots=True)
class AudioArtifact:
    audio_id: str
    path: Path
    media_type: str
    format: str
    created_at: str
    expires_at: str


@dataclass(frozen=True, slots=True)
class _StoredArtifact:
    artifact: AudioArtifact
    created_epoch: float
    expires_epoch: float


def _timestamp(epoch: float) -> str:
    return (
        datetime.fromtimestamp(epoch, tz=timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class TemporaryAudioStore:
    """Short-lived delivery artifacts; this is deliberately not a TTS cache."""

    def __init__(
        self,
        *,
        directory: str | Path,
        ttl_seconds: float = 300.0,
        max_files: int = 50,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero")
        if max_files < 1:
            raise ValueError("max_files must be at least 1")
        self._directory = Path(directory).expanduser().resolve()
        self._ttl_seconds = float(ttl_seconds)
        self._max_files = max_files
        self._clock = clock
        self._records: dict[str, _StoredArtifact] = {}
        self._lock = threading.RLock()

    @property
    def directory(self) -> Path:
        return self._directory

    def prepare(self) -> None:
        """Start with no replayable artifacts, including leftovers from a crash."""

        with self._lock:
            self._directory.mkdir(parents=True, exist_ok=True)
            for pattern in ("*.wav", "*.tmp"):
                for path in self._directory.glob(pattern):
                    self._unlink(path)
            self._records.clear()

    def save_wav(self, waveform: object, sample_rate: int) -> AudioArtifact:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 1:
            raise ValueError("sample_rate must be a positive integer")

        samples = np.asarray(waveform)
        samples = np.squeeze(samples)
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("waveform must contain one non-empty mono channel")
        if not np.issubdtype(samples.dtype, np.number):
            raise ValueError("waveform must be numeric")
        pcm = np.asarray(np.clip(samples.astype(np.float32), -1.0, 1.0) * 32767, dtype="<i2")

        with self._lock:
            self._directory.mkdir(parents=True, exist_ok=True)
            self._cleanup_locked()
            audio_id = f"audio-{uuid.uuid4().hex}"
            path = self._directory / f"{audio_id}.wav"
            temporary_path = self._directory / f"{audio_id}.tmp"
            try:
                with wave.open(str(temporary_path), "wb") as output:
                    output.setnchannels(1)
                    output.setsampwidth(2)
                    output.setframerate(sample_rate)
                    output.writeframes(pcm.tobytes())
                temporary_path.replace(path)
            except Exception:
                self._unlink(temporary_path)
                self._unlink(path)
                raise

            now = self._clock()
            artifact = AudioArtifact(
                audio_id=audio_id,
                path=path,
                media_type="audio/wav",
                format="wav",
                created_at=_timestamp(now),
                expires_at=_timestamp(now + self._ttl_seconds),
            )
            self._records[audio_id] = _StoredArtifact(
                artifact=artifact,
                created_epoch=now,
                expires_epoch=now + self._ttl_seconds,
            )
            self._enforce_bound_locked()
            return artifact

    def get(self, audio_id: str) -> AudioArtifact | None:
        with self._lock:
            self._cleanup_locked()
            stored = self._records.get(audio_id)
            if stored is None or not stored.artifact.path.is_file():
                if stored is not None:
                    self._records.pop(audio_id, None)
                return None
            return stored.artifact

    def delete(self, audio_id: str) -> bool:
        with self._lock:
            stored = self._records.pop(audio_id, None)
            if stored is None:
                return False
            self._unlink(stored.artifact.path)
            return True

    def cleanup(self) -> int:
        with self._lock:
            return self._cleanup_locked()

    def close(self) -> None:
        with self._lock:
            for stored in list(self._records.values()):
                self._unlink(stored.artifact.path)
            self._records.clear()
            if self._directory.is_dir():
                for pattern in ("*.wav", "*.tmp"):
                    for path in self._directory.glob(pattern):
                        self._unlink(path)

    def _cleanup_locked(self) -> int:
        now = self._clock()
        expired = [
            audio_id
            for audio_id, stored in self._records.items()
            if stored.expires_epoch <= now or not stored.artifact.path.is_file()
        ]
        for audio_id in expired:
            stored = self._records.pop(audio_id)
            self._unlink(stored.artifact.path)
        return len(expired)

    def _enforce_bound_locked(self) -> None:
        while len(self._records) > self._max_files:
            oldest_id = min(
                self._records,
                key=lambda audio_id: self._records[audio_id].created_epoch,
            )
            stored = self._records.pop(oldest_id)
            self._unlink(stored.artifact.path)

    @staticmethod
    def _unlink(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from shsnavi_server.android.websocket import (
    AndroidConnectionError,
    AndroidSessionManager,
    server_envelope,
)
from shsnavi_server.core.connection_state import utc_timestamp
from shsnavi_server.services.navigation_voice import NavigationVoiceEvent
from shsnavi_server.services.qwen3_tts import TtsSynthesisResult

from .audio_store import TemporaryAudioStore
from .phrase_generator import OllamaPhraseGenerator, PhraseGenerator
from .profile_resolver import VoiceProfileResolver
from .situation_resolver import VoiceSituationResolver

logger = logging.getLogger(__name__)


class TtsSynthesizer(Protocol):
    def synthesize(
        self,
        *,
        text: str,
        reference_audio: Any,
        reference_text: str,
        language: str,
    ) -> TtsSynthesisResult: ...

    def status(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


JobNotifier = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass(slots=True)
class TtsJobRecord:
    job_id: str
    source_event_id: str
    android_session_id: str
    requested_voice_profile_id: str
    queued_at: str
    status: str = "queued"
    situation_key: str | None = None
    text: str | None = None
    resolved_voice_profile_id: str | None = None
    fallback_used: bool = False
    started_at: str | None = None
    completed_at: str | None = None
    generation_ms: float | None = None
    phrase_source: str | None = None
    llm_model: str | None = None
    llm_generation_ms: float | None = None
    llm_error: str | None = None
    tts_runtime: dict[str, Any] | None = None
    tts_model_id: str | None = None
    voice_clone_mode: str | None = None
    error: str | None = None
    audio_id: str | None = None
    audio_status: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "source_event_id": self.source_event_id,
            "android_session_id": self.android_session_id,
            "situation_key": self.situation_key,
            "text": self.text,
            "requested_voice_profile_id": self.requested_voice_profile_id,
            "resolved_voice_profile_id": self.resolved_voice_profile_id,
            "fallback_used": self.fallback_used,
            "queued_at": self.queued_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "generation_ms": self.generation_ms,
            "phrase_source": self.phrase_source,
            "llm_model": self.llm_model,
            "llm_generation_ms": self.llm_generation_ms,
            "llm_error": self.llm_error,
            "tts_runtime": self.tts_runtime,
            "tts_model_id": self.tts_model_id,
            "voice_clone_mode": self.voice_clone_mode,
            "status": self.status,
            "error": self.error,
            "audio_id": self.audio_id,
            "audio_status": self.audio_status,
        }


@dataclass(frozen=True, slots=True)
class _WorkItem:
    event: NavigationVoiceEvent
    record: TtsJobRecord


class TtsCoordinator:
    """Bounded one-worker orchestration for time-sensitive voice guide jobs."""

    def __init__(
        self,
        *,
        situation_resolver: VoiceSituationResolver,
        phrase_generator: PhraseGenerator | OllamaPhraseGenerator,
        profile_resolver: VoiceProfileResolver,
        synthesizer: TtsSynthesizer,
        audio_store: TemporaryAudioStore,
        android_sessions: AndroidSessionManager,
        protocol_version: int,
        queue_size: int = 4,
        history_limit: int = 100,
        notifier: JobNotifier | None = None,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be at least 1")
        if history_limit < 1:
            raise ValueError("history_limit must be at least 1")
        self._situation_resolver = situation_resolver
        self._phrase_generator = phrase_generator
        self._profile_resolver = profile_resolver
        self._synthesizer = synthesizer
        self._audio_store = audio_store
        self._android_sessions = android_sessions
        self._protocol_version = protocol_version
        self._queue: asyncio.Queue[_WorkItem] = asyncio.Queue(maxsize=queue_size)
        self._queue_size = queue_size
        self._history: deque[TtsJobRecord] = deque(maxlen=history_limit)
        self._history_limit = history_limit
        self._seen_ids: set[str] = set()
        self._seen_order: deque[str] = deque()
        self._notifier = notifier
        self._worker_task: asyncio.Task[None] | None = None
        self._closing = False
        self._lock = asyncio.Lock()

    @property
    def audio_store(self) -> TemporaryAudioStore:
        return self._audio_store

    @property
    def history_limit(self) -> int:
        return self._history_limit

    async def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._closing = False
        try:
            await asyncio.to_thread(self._audio_store.prepare)
        except Exception:
            logger.exception(
                "Temporary TTS audio directory could not be prepared; "
                "individual jobs will remain isolated"
            )
        self._worker_task = asyncio.create_task(
            self._worker(), name="shsnavi-tts-worker"
        )

    async def submit(self, event: NavigationVoiceEvent) -> bool:
        async with self._lock:
            if self._closing or event.id in self._seen_ids:
                if event.id in self._seen_ids:
                    logger.info("Duplicate TTS source event ignored: source_event_id=%s", event.id)
                return False
            self._remember_source_id(event.id)
            requested_id = event.data.get("voice_profile_id")
            if not isinstance(requested_id, str) or not requested_id.strip():
                requested_id = "default"
            else:
                requested_id = requested_id.strip()
            record = TtsJobRecord(
                job_id=f"tts-job-{uuid.uuid4().hex}",
                source_event_id=event.id,
                android_session_id=event.android_session_id,
                requested_voice_profile_id=requested_id,
                queued_at=utc_timestamp(),
            )
            self._history.append(record)

            if self._queue.full():
                stale = self._queue.get_nowait()
                self._queue.task_done()
                stale.record.status = "dropped"
                stale.record.error = "Superseded by a newer navigation voice event"
                stale.record.completed_at = utc_timestamp()
            self._queue.put_nowait(_WorkItem(event=event, record=record))
            return True

    async def recent(self, *, limit: int = 50) -> list[dict[str, Any]]:
        if limit < 1 or limit > self._history_limit:
            raise ValueError(f"limit must be between 1 and {self._history_limit}")
        async with self._lock:
            jobs = [
                record.as_dict()
                for record in reversed(list(self._history)[-limit:])
            ]
        for job in jobs:
            audio_id = job.get("audio_id")
            if job.get("status") == "completed" and isinstance(audio_id, str):
                artifact = await asyncio.to_thread(self._audio_store.get, audio_id)
                job["audio_status"] = (
                    "available" if artifact is not None else "expired"
                )
        return jobs

    async def status(self) -> dict[str, Any]:
        async with self._lock:
            worker_running = self._worker_task is not None and not self._worker_task.done()
            history_count = len(self._history)
        return {
            "worker_running": worker_running,
            "queue_size": self._queue.qsize(),
            "queue_capacity": self._queue_size,
            "history_count": history_count,
            "runtime": self._synthesizer.status(),
        }

    async def close(self) -> None:
        async with self._lock:
            self._closing = True
            while not self._queue.empty():
                item = self._queue.get_nowait()
                self._queue.task_done()
                item.record.status = "cancelled"
                item.record.error = "Server is shutting down"
                item.record.completed_at = utc_timestamp()
            worker = self._worker_task
            self._worker_task = None
        if worker is not None:
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
        try:
            await asyncio.to_thread(self._synthesizer.close)
        except Exception:
            logger.exception("Qwen3-TTS service close failed")
        try:
            await asyncio.to_thread(self._audio_store.close)
        except Exception:
            logger.exception("Temporary TTS audio cleanup failed")

    async def _worker(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                await self._process(item)
            except asyncio.CancelledError:
                item.record.status = "cancelled"
                item.record.error = "TTS worker was stopped"
                item.record.completed_at = utc_timestamp()
                raise
            except Exception as exc:
                logger.exception(
                    "Unexpected TTS worker error: source_event_id=%s",
                    item.event.id,
                )
                await self._finish_failed(item.record, exc)
            finally:
                self._queue.task_done()

    async def _process(self, item: _WorkItem) -> None:
        record = item.record
        record.status = "running"
        record.started_at = utc_timestamp()
        await self._notify(record)
        try:
            situation = self._situation_resolver.resolve(item.event.data)
            phrase = await asyncio.to_thread(
                self._phrase_generator.generate, situation
            )
            profile = await asyncio.to_thread(
                self._profile_resolver.resolve,
                record.requested_voice_profile_id,
            )
            record.situation_key = phrase.situation_key
            record.text = phrase.text
            record.phrase_source = phrase.phrase_source
            record.llm_model = phrase.llm_model
            record.llm_generation_ms = phrase.llm_generation_ms
            record.llm_error = phrase.llm_error
            record.resolved_voice_profile_id = profile.resolved_id
            record.fallback_used = profile.fallback_used

            started = time.perf_counter()
            synthesis = await asyncio.to_thread(
                self._synthesizer.synthesize,
                text=phrase.text,
                reference_audio=profile.reference_audio_path,
                reference_text=profile.reference_text,
                language=profile.language,
            )
            record.generation_ms = round((time.perf_counter() - started) * 1000, 3)
            runtime = getattr(synthesis, "runtime", None)
            if not isinstance(runtime, dict):
                try:
                    runtime = self._synthesizer.status()
                except Exception:
                    logger.debug("Unable to capture TTS runtime status", exc_info=True)
                    runtime = None
            if isinstance(runtime, dict):
                record.tts_runtime = dict(runtime)
                model_id = (
                    runtime.get("loaded_model_id")
                    or runtime.get("model_id")
                    or runtime.get("selected_model_id")
                )
                clone_mode = runtime.get("voice_clone_mode")
                record.tts_model_id = model_id if isinstance(model_id, str) else None
                record.voice_clone_mode = (
                    clone_mode if isinstance(clone_mode, str) else None
                )
            artifact = await asyncio.to_thread(
                self._audio_store.save_wav,
                synthesis.waveform,
                synthesis.sample_rate,
            )
            record.audio_id = artifact.audio_id
            record.audio_status = "available"
        except Exception as exc:
            await self._finish_failed(record, exc)
            return

        payload = {
            "source_event_id": record.source_event_id,
            "situation_key": record.situation_key,
            "voice_profile_id": record.resolved_voice_profile_id,
            "requested_voice_profile_id": record.requested_voice_profile_id,
            "resolved_voice_profile_id": record.resolved_voice_profile_id,
            "fallback_used": record.fallback_used,
            "text": record.text,
            "audio_id": record.audio_id,
            "format": "wav",
            "generation_ms": record.generation_ms,
            "phrase_source": record.phrase_source,
            "llm_model": record.llm_model,
            "llm_generation_ms": record.llm_generation_ms,
            "llm_error": record.llm_error,
        }
        message = server_envelope(
            "tts.audio_ready",
            payload,
            protocol_version=self._protocol_version,
            message_id=f"tts-result-{uuid.uuid4().hex}",
        )
        try:
            await self._android_sessions.send_message(
                message,
                expected_session_id=record.android_session_id,
            )
        except AndroidConnectionError as exc:
            if record.audio_id is not None:
                await asyncio.to_thread(self._audio_store.delete, record.audio_id)
                record.audio_id = None
                record.audio_status = "unavailable"
            record.status = "delivery_failed"
            record.error = str(exc)
            record.completed_at = utc_timestamp()
            logger.warning(
                "TTS result not delivered: source_event_id=%s error=%s",
                record.source_event_id,
                exc,
            )
            await self._notify(record)
            return

        record.status = "completed"
        record.completed_at = utc_timestamp()
        logger.info(
            "TTS completed: source_event_id=%s situation=%s requested_voice=%s "
            "resolved_voice=%s fallback=%s phrase_source=%s model=%s clone_mode=%s "
            "generation_ms=%s audio_id=%s",
            record.source_event_id,
            record.situation_key,
            record.requested_voice_profile_id,
            record.resolved_voice_profile_id,
            record.fallback_used,
            record.phrase_source,
            record.tts_model_id,
            record.voice_clone_mode,
            record.generation_ms,
            record.audio_id,
        )
        await self._notify(record)

    async def _finish_failed(self, record: TtsJobRecord, exc: Exception) -> None:
        record.status = "failed"
        record.error = str(exc)
        record.completed_at = utc_timestamp()
        logger.error(
            "TTS job failed: source_event_id=%s situation=%s requested_voice=%s "
            "resolved_voice=%s error=%s",
            record.source_event_id,
            record.situation_key,
            record.requested_voice_profile_id,
            record.resolved_voice_profile_id,
            exc,
        )
        await self._notify(record)

    async def _notify(self, record: TtsJobRecord) -> None:
        if self._notifier is None:
            return
        try:
            await self._notifier(record.as_dict())
        except Exception:
            logger.debug("Unable to publish TTS job update", exc_info=True)

    def _remember_source_id(self, source_event_id: str) -> None:
        self._seen_ids.add(source_event_id)
        self._seen_order.append(source_event_id)
        maximum = self._history_limit * 2
        while len(self._seen_order) > maximum:
            expired = self._seen_order.popleft()
            self._seen_ids.discard(expired)

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from typing import Any

from shsnavi_server.core.connection_state import utc_timestamp

from .ollama_llm import OllamaLlmService, validate_model_reference

logger = logging.getLogger(__name__)


class OllamaPullJobNotFoundError(LookupError):
    """An in-memory Ollama pull job ID is unknown."""


@dataclass(slots=True)
class OllamaPullJob:
    job_id: str
    model: str
    status: str
    created_at: str
    provider: str = "ollama"
    started_at: str | None = None
    completed_at: str | None = None
    progress: float | None = None
    completed: int | None = None
    total: int | None = None
    message: str = "Queued for pull"
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model_id": self.model,
            "model": self.model,
            "provider": self.provider,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "progress": self.progress,
            "completed": self.completed,
            "total": self.total,
            "message": self.message,
            "error": self.error,
        }


class OllamaPullManager:
    """One-worker lifecycle for non-blocking Ollama model pulls."""

    def __init__(self, *, service: OllamaLlmService) -> None:
        self._service = service
        self._jobs: dict[str, OllamaPullJob] = {}
        self._latest_job_id: str | None = None
        self._active_by_model: dict[str, str] = {}
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._closing = False

    async def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._closing = False
        self._worker_task = asyncio.create_task(
            self._worker(), name="shsnavi-ollama-pull-worker"
        )

    async def close(self) -> None:
        async with self._lock:
            self._closing = True
            while True:
                try:
                    job_id = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                self._queue.task_done()
                if job_id is not None and job_id in self._jobs:
                    job = self._jobs[job_id]
                    job.status = "failed"
                    job.message = "Pull was not started before shutdown"
                    job.error = "Server is shutting down"
                    job.completed_at = utc_timestamp()
                    self._active_by_model.pop(job.model.casefold(), None)
            worker = self._worker_task
            self._worker_task = None
            if worker is not None:
                self._queue.put_nowait(None)
        if worker is not None:
            await worker

    async def start_pull(self, model: str) -> dict[str, Any]:
        selected = validate_model_reference(model)
        key = selected.casefold()
        async with self._lock:
            if self._closing:
                raise RuntimeError("Ollama pull manager is shutting down")
            active_id = self._active_by_model.get(key)
            active = self._jobs.get(active_id or "")
            if active is not None and active.status in {"queued", "downloading"}:
                return active.as_dict()
            job_id = f"ollama-pull-{uuid.uuid4().hex}"
            job = OllamaPullJob(
                job_id=job_id,
                model=selected,
                status="queued",
                created_at=utc_timestamp(),
            )
            self._jobs[job_id] = job
            self._latest_job_id = job_id
            self._active_by_model[key] = job_id
            self._queue.put_nowait(job_id)
            return job.as_dict()

    async def get_job(self, job_id: str) -> dict[str, Any]:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise OllamaPullJobNotFoundError(
                    f"Ollama pull job '{job_id}' was not found"
                )
            return job.as_dict()

    async def latest_job(self) -> dict[str, Any] | None:
        async with self._lock:
            job = self._jobs.get(self._latest_job_id or "")
            return job.as_dict() if job is not None else None

    async def _worker(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                if job_id is None:
                    return
                await self._run_pull(job_id)
            finally:
                self._queue.task_done()

    async def _run_pull(self, job_id: str) -> None:
        job = self._jobs[job_id]
        job.status = "downloading"
        job.started_at = utc_timestamp()
        job.message = "Pulling model..."

        def update_progress(update: dict[str, Any]) -> None:
            message = update.get("status")
            if isinstance(message, str) and message.strip():
                job.message = message.strip()
            completed = update.get("completed")
            total = update.get("total")
            if (
                not isinstance(completed, bool)
                and isinstance(completed, (int, float))
                and not isinstance(total, bool)
                and isinstance(total, (int, float))
                and total > 0
                and completed >= 0
            ):
                job.completed = int(completed)
                job.total = int(total)
                job.progress = round(min(float(completed) / float(total), 1.0) * 100, 2)

        try:
            await asyncio.to_thread(
                self._service.pull,
                model=job.model,
                on_progress=update_progress,
            )
        except Exception as exc:
            logger.warning(
                "Ollama pull failed: model=%s job_id=%s error=%s",
                job.model,
                job.job_id,
                exc,
            )
            job.status = "failed"
            job.message = "Pull failed"
            job.error = str(exc) or exc.__class__.__name__
        else:
            job.status = "completed"
            job.message = "Model pull completed"
            job.error = None
        finally:
            job.completed_at = utc_timestamp()
            async with self._lock:
                self._active_by_model.pop(job.model.casefold(), None)

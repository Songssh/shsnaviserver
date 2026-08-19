from __future__ import annotations

import asyncio
import logging
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shsnavi_server.core.connection_state import utc_timestamp

from .errors import ModelNotFoundError, ModelRegistryError
from .registry import ModelRegistry

logger = logging.getLogger(__name__)

SnapshotDownloader = Callable[..., str | Path]


class ModelDownloadError(ModelRegistryError):
    """Base error for model download requests."""


class ModelNotDownloadableError(ModelDownloadError):
    """The manifest does not opt the model into a supported download."""


class ModelAlreadyAvailableError(ModelDownloadError):
    """The requested model is already installed and valid."""


class ModelDownloadJobNotFoundError(ModelDownloadError):
    """An in-memory download job ID is unknown."""


@dataclass(slots=True)
class ModelDownloadJob:
    job_id: str
    model_id: str
    provider: str
    status: str
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    progress: float | None = None
    message: str = "Queued for download"
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "provider": self.provider,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "progress": self.progress,
            "message": self.message,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class _DownloadWork:
    job_id: str
    repo_id: str
    revision: str | None
    entrypoint: str
    target_directory: Path


def huggingface_snapshot_download(
    *, repo_id: str, local_dir: str | Path, revision: str | None = None
) -> str | Path:
    """Import the optional Hub client only when an actual job runs."""

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on deployment extras
        raise RuntimeError(
            "huggingface_hub is required for Hugging Face model downloads"
        ) from exc
    return snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(local_dir),
    )


class ModelDownloadManager:
    """One-worker, in-memory lifecycle for manifest-authorized downloads."""

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        staging_directory: str | Path,
        snapshot_downloader: SnapshotDownloader | None = None,
    ) -> None:
        self._registry = registry
        self._staging_directory = Path(staging_directory).expanduser().resolve()
        self._snapshot_downloader = (
            snapshot_downloader or huggingface_snapshot_download
        )
        self._jobs: dict[str, ModelDownloadJob] = {}
        self._latest_by_model: dict[str, str] = {}
        self._queue: asyncio.Queue[_DownloadWork | None] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._closing = False

    async def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        await asyncio.to_thread(self._prepare_staging)
        self._closing = False
        self._worker_task = asyncio.create_task(
            self._worker(), name="shsnavi-model-download-worker"
        )

    async def close(self) -> None:
        async with self._lock:
            self._closing = True
            while True:
                try:
                    work = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                self._queue.task_done()
                if work is not None:
                    job = self._jobs.get(work.job_id)
                    if job is not None:
                        job.status = "failed"
                        job.message = "Download was not started before shutdown"
                        job.error = "Server is shutting down"
                        job.completed_at = utc_timestamp()
            worker = self._worker_task
            self._worker_task = None
            if worker is not None:
                self._queue.put_nowait(None)
        # Downloads are deliberately not cancellable. A graceful shutdown waits for
        # an in-flight snapshot to finish so it cannot promote files after teardown.
        if worker is not None:
            await worker

    async def start_download(self, model_id: str) -> dict[str, Any]:
        try:
            model = await asyncio.to_thread(self._registry.get_model, model_id)
        except ModelNotFoundError:
            raise
        if model.download is None or model.download.provider != "huggingface":
            raise ModelNotDownloadableError(
                f"Model '{model_id}' has no supported download metadata"
            )
        if model.available:
            raise ModelAlreadyAvailableError(
                f"Model '{model_id}' is already available"
            )
        if model.status != "missing":
            raise ModelNotDownloadableError(
                f"Model '{model_id}' must have a valid missing manifest before download"
            )
        target_directory = Path(model.path).resolve()
        try:
            target_directory.relative_to(self._registry.root_directory)
        except ValueError as exc:
            raise ModelNotDownloadableError(
                f"Model '{model_id}' resolves outside the configured model directory"
            ) from exc

        async with self._lock:
            if self._closing:
                raise ModelDownloadError("Model downloader is shutting down")
            previous_id = self._latest_by_model.get(model_id)
            previous = self._jobs.get(previous_id or "")
            if previous is not None and previous.status in {"queued", "downloading"}:
                return previous.as_dict()
            job_id = f"model-download-{uuid.uuid4().hex}"
            job = ModelDownloadJob(
                job_id=job_id,
                model_id=model_id,
                provider="huggingface",
                status="queued",
                created_at=utc_timestamp(),
            )
            self._jobs[job_id] = job
            self._latest_by_model[model_id] = job_id
            self._queue.put_nowait(
                _DownloadWork(
                    job_id=job_id,
                    repo_id=model.download.repo_id,
                    revision=model.download.revision,
                    entrypoint=model.entrypoint,
                    target_directory=target_directory,
                )
            )
            return job.as_dict()

    async def get_job(self, job_id: str) -> dict[str, Any]:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ModelDownloadJobNotFoundError(
                    f"Model download job '{job_id}' was not found"
                )
            return job.as_dict()

    async def latest_jobs(self) -> dict[str, dict[str, Any]]:
        async with self._lock:
            return {
                model_id: self._jobs[job_id].as_dict()
                for model_id, job_id in self._latest_by_model.items()
                if job_id in self._jobs
            }

    async def _worker(self) -> None:
        while True:
            work = await self._queue.get()
            try:
                if work is None:
                    return
                await self._run_download(work)
            finally:
                self._queue.task_done()

    async def _run_download(self, work: _DownloadWork) -> None:
        job = self._jobs[work.job_id]
        job.status = "downloading"
        job.started_at = utc_timestamp()
        job.message = "Downloading from Hugging Face..."
        job_directory = self._staging_directory / work.job_id
        snapshot_directory = job_directory / "snapshot"
        try:
            await asyncio.to_thread(job_directory.mkdir, parents=True, exist_ok=False)
            await asyncio.to_thread(
                self._snapshot_downloader,
                repo_id=work.repo_id,
                revision=work.revision,
                local_dir=snapshot_directory,
            )
            job.message = "Validating downloaded snapshot..."
            await asyncio.to_thread(self._install_snapshot, work, snapshot_directory)
            model = await asyncio.to_thread(
                self._registry.get_model, self._jobs[work.job_id].model_id
            )
            if not model.available:
                raise RuntimeError(
                    f"Installed snapshot did not validate: {model.error or model.status}"
                )
        except Exception as exc:
            logger.exception(
                "Model download failed: model_id=%s job_id=%s",
                job.model_id,
                job.job_id,
            )
            job.status = "failed"
            job.message = "Download failed"
            job.error = str(exc) or exc.__class__.__name__
            job.completed_at = utc_timestamp()
        else:
            job.status = "completed"
            job.message = "Model installed"
            job.completed_at = utc_timestamp()
            job.error = None
        finally:
            await asyncio.to_thread(shutil.rmtree, job_directory, True)

    def _prepare_staging(self) -> None:
        self._staging_directory.mkdir(parents=True, exist_ok=True)
        for child in self._staging_directory.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)

    def _install_snapshot(
        self, work: _DownloadWork, snapshot_directory: Path
    ) -> None:
        snapshot_directory = snapshot_directory.resolve()
        if not snapshot_directory.is_dir():
            raise RuntimeError("Hugging Face download did not create a snapshot directory")
        entrypoint = (snapshot_directory / work.entrypoint).resolve()
        try:
            entrypoint.relative_to(snapshot_directory)
        except ValueError as exc:
            raise RuntimeError("Downloaded entrypoint resolves outside the snapshot") from exc
        if not entrypoint.is_file():
            raise RuntimeError(
                f"Downloaded snapshot is missing required entrypoint: {work.entrypoint}"
            )

        manifest_path = work.target_directory / "model.json"
        manifest_bytes = manifest_path.read_bytes()
        (snapshot_directory / "model.json").write_bytes(manifest_bytes)
        shutil.rmtree(snapshot_directory / ".cache", ignore_errors=True)

        backup_directory = snapshot_directory.parent / "previous"
        moved_previous = False
        try:
            work.target_directory.rename(backup_directory)
            moved_previous = True
            snapshot_directory.rename(work.target_directory)
            installed = self._registry.get_model(self._jobs[work.job_id].model_id)
            if not installed.available:
                raise RuntimeError(
                    f"Installed snapshot did not validate: {installed.error or installed.status}"
                )
        except Exception:
            if moved_previous:
                if work.target_directory.exists():
                    shutil.rmtree(work.target_directory, ignore_errors=True)
                backup_directory.rename(work.target_directory)
            raise
        else:
            shutil.rmtree(backup_directory, ignore_errors=True)

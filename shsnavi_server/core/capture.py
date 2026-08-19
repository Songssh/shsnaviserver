from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from .connection_state import utc_now, utc_timestamp

logger = logging.getLogger(__name__)


class CaptureError(RuntimeError):
    """Base capture error."""


class CaptureAlreadyActive(CaptureError):
    pass


class CaptureNotActive(CaptureError):
    pass


@dataclass(slots=True)
class _ActiveCapture:
    capture_id: str
    directory: Path
    display_path: str
    metadata_path: Path
    events_path: Path
    events_file: TextIO
    started_at: str
    metadata: dict[str, Any]
    event_count: int = 0
    bytes_written: int = 0


def _write_metadata_atomic(path: Path, metadata: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def _create_capture_files(
    directory: Path,
    metadata_path: Path,
    events_path: Path,
    metadata: dict[str, Any],
) -> TextIO:
    directory.mkdir(parents=True, exist_ok=False)
    _write_metadata_atomic(metadata_path, metadata)
    return events_path.open("a", encoding="utf-8", newline="\n")


def _append_line(file: TextIO, line: str) -> None:
    file.write(line)
    file.flush()


def _finalize_capture(active: _ActiveCapture, stopped_at: str) -> int:
    active.events_file.flush()
    active.events_file.close()
    bytes_written = active.events_path.stat().st_size
    metadata = dict(active.metadata)
    metadata.update(
        {
            "stopped_at": stopped_at,
            "event_count": active.event_count,
        }
    )
    _write_metadata_atomic(active.metadata_path, metadata)
    return bytes_written


class CaptureManager:
    """Serializes one active bidirectional NDJSON capture without blocking."""

    def __init__(
        self,
        *,
        directory: Path,
        project_root: Path,
        server_version: str,
        protocol_version: int,
    ) -> None:
        self._directory = directory
        self._project_root = project_root
        self._server_version = server_version
        self._protocol_version = protocol_version
        self._lock = asyncio.Lock()
        self._active: _ActiveCapture | None = None

    def _display_path(self, path: Path) -> str:
        try:
            return path.relative_to(self._project_root).as_posix()
        except ValueError:
            return str(path)

    async def start(
        self,
        *,
        android_session_id: str | None,
        android_device: dict[str, Any],
    ) -> dict[str, Any]:
        async with self._lock:
            if self._active is not None:
                raise CaptureAlreadyActive("A capture is already recording")

            capture_id = str(uuid.uuid4())
            started_at_datetime = utc_now()
            started_at = utc_timestamp(started_at_datetime)
            folder_name = (
                f"{started_at_datetime.strftime('%Y-%m-%d_%H%M%S')}_"
                f"{capture_id[:8]}"
            )
            capture_directory = self._directory / folder_name
            metadata_path = capture_directory / "metadata.json"
            events_path = capture_directory / "events.ndjson"
            metadata = {
                "capture_id": capture_id,
                "started_at": started_at,
                "stopped_at": None,
                "server_version": self._server_version,
                "protocol_version": self._protocol_version,
                "event_count": 0,
                "android_session_id": android_session_id,
                "android_device": dict(android_device),
            }

            try:
                events_file = await asyncio.to_thread(
                    _create_capture_files,
                    capture_directory,
                    metadata_path,
                    events_path,
                    metadata,
                )
            except OSError as exc:
                raise CaptureError(f"Unable to start capture: {exc}") from exc

            display_path = self._display_path(capture_directory)
            self._active = _ActiveCapture(
                capture_id=capture_id,
                directory=capture_directory,
                display_path=display_path,
                metadata_path=metadata_path,
                events_path=events_path,
                events_file=events_file,
                started_at=started_at,
                metadata=metadata,
            )
            logger.info("Capture started: id=%s path=%s", capture_id, display_path)
            return self._status_for(self._active)

    async def append_event(self, event: dict[str, Any]) -> bool:
        """Append one protocol traffic event; return False when not recording."""

        async with self._lock:
            active = self._active
            if active is None:
                return False
            line = json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
            try:
                await asyncio.to_thread(_append_line, active.events_file, line)
            except (OSError, ValueError) as exc:
                raise CaptureError(f"Unable to append capture event: {exc}") from exc
            active.event_count += 1
            active.bytes_written += len(line.encode("utf-8"))
            return True

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            active = self._active
            if active is None:
                raise CaptureNotActive("No capture is currently recording")
            stopped_at = utc_timestamp()
            try:
                active.bytes_written = await asyncio.to_thread(
                    _finalize_capture, active, stopped_at
                )
            except OSError as exc:
                raise CaptureError(f"Unable to finalize capture: {exc}") from exc
            finally:
                self._active = None

            result = {
                "recording": False,
                "capture_id": active.capture_id,
                "path": active.display_path,
                "started_at": active.started_at,
                "stopped_at": stopped_at,
                "event_count": active.event_count,
                "bytes_written": active.bytes_written,
            }
            logger.info(
                "Capture stopped: id=%s events=%d bytes=%d",
                active.capture_id,
                active.event_count,
                active.bytes_written,
            )
            return result

    async def status(self) -> dict[str, Any]:
        async with self._lock:
            if self._active is None:
                return {
                    "recording": False,
                    "capture_id": None,
                    "path": None,
                    "started_at": None,
                    "event_count": 0,
                    "bytes_written": 0,
                }
            return self._status_for(self._active)

    def _status_for(self, active: _ActiveCapture) -> dict[str, Any]:
        return {
            "recording": True,
            "capture_id": active.capture_id,
            "path": active.display_path,
            "started_at": active.started_at,
            "event_count": active.event_count,
            "bytes_written": active.bytes_written,
        }

    async def close(self) -> None:
        """Gracefully finalize an active capture during application shutdown."""

        try:
            if (await self.status())["recording"]:
                await self.stop()
        except CaptureError:
            logger.exception("Unable to finalize active capture during shutdown")

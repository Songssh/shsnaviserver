from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .camera import CameraFrame, MAX_CAMERA_FPS, MAX_CAMERA_HEIGHT, MAX_CAMERA_WIDTH


logger = logging.getLogger(__name__)


class VideoRecordingError(RuntimeError):
    """Base error for camera video recording operations."""


class RecordingAlreadyActive(VideoRecordingError):
    pass


class RecordingNotActive(VideoRecordingError):
    pass


class RecordingSettingsLocked(VideoRecordingError):
    pass


class RecordingCameraUnavailable(VideoRecordingError):
    pass


class RecordingEncoderError(VideoRecordingError):
    pass


class CameraFrameSource(Protocol):
    def wait_for_frame(
        self,
        *,
        after_sequence: int | None,
        timeout_seconds: float,
        copy: bool = False,
    ) -> CameraFrame | None: ...

    def get_latest_frame(self, *, copy: bool = True) -> CameraFrame | None: ...

    def status(self) -> dict[str, Any]: ...


class VideoEncoder(Protocol):
    @property
    def is_open(self) -> bool: ...

    @property
    def backend(self) -> str | None: ...

    def open(
        self,
        *,
        path: Path,
        width: int,
        height: int,
        fps: float,
        codec: str,
        container: str,
    ) -> None: ...

    def write(self, frame_bgr: np.ndarray) -> None: ...

    def close(self) -> None: ...


EncoderFactory = Callable[[], VideoEncoder]


@dataclass(frozen=True, slots=True)
class VideoRecordingSettings:
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    codec: str = "mp4v"
    container: str = "mp4"
    segment_seconds: float = 300.0
    queue_size: int = 4

    def __post_init__(self) -> None:
        if isinstance(self.width, bool) or not isinstance(self.width, int):
            raise ValueError("Recording width must be an integer")
        if isinstance(self.height, bool) or not isinstance(self.height, int):
            raise ValueError("Recording height must be an integer")
        if self.width < 2 or self.width > MAX_CAMERA_WIDTH or self.width % 2:
            raise ValueError(
                "Recording width must be an even integer between 2 and "
                f"{MAX_CAMERA_WIDTH}"
            )
        if self.height < 2 or self.height > MAX_CAMERA_HEIGHT or self.height % 2:
            raise ValueError(
                "Recording height must be an even integer between 2 and "
                f"{MAX_CAMERA_HEIGHT}"
            )
        if isinstance(self.fps, bool) or not isinstance(self.fps, (int, float)):
            raise ValueError("Recording FPS must be a number")
        if (
            not math.isfinite(float(self.fps))
            or not 0 < float(self.fps) <= MAX_CAMERA_FPS
        ):
            raise ValueError(
                f"Recording FPS must be greater than 0 and at most {MAX_CAMERA_FPS:g}"
            )
        if self.codec != "mp4v":
            raise ValueError("Recording codec currently supports only 'mp4v'")
        if self.container != "mp4":
            raise ValueError("Recording container currently supports only 'mp4'")
        if (
            isinstance(self.segment_seconds, bool)
            or not isinstance(self.segment_seconds, (int, float))
            or not math.isfinite(float(self.segment_seconds))
            or float(self.segment_seconds) <= 0
        ):
            raise ValueError("Recording segment_seconds must be positive")
        if (
            isinstance(self.queue_size, bool)
            or not isinstance(self.queue_size, int)
            or not 1 <= self.queue_size <= 64
        ):
            raise ValueError("Recording queue_size must be between 1 and 64")

    def as_dict(self) -> dict[str, int | float | str]:
        return {
            "width": self.width,
            "height": self.height,
            "fps": float(self.fps),
            "codec": self.codec,
            "container": self.container,
            "segment_seconds": float(self.segment_seconds),
            "queue_size": self.queue_size,
        }


class TimestampFrameSelector:
    """Select at most one real source frame for each target-FPS time interval."""

    def __init__(self, fps: float) -> None:
        if not math.isfinite(float(fps)) or float(fps) <= 0:
            raise ValueError("FPS must be positive")
        self._period = 1.0 / float(fps)
        self._tolerance = self._period * 0.1
        self._next_due: float | None = None

    def reset(self) -> None:
        self._next_due = None

    def select(self, captured_monotonic: float) -> bool:
        timestamp = float(captured_monotonic)
        if not math.isfinite(timestamp):
            raise ValueError("Capture timestamp must be finite")
        if self._next_due is None:
            self._next_due = timestamp + self._period
            return True
        if timestamp < self._next_due - self._tolerance:
            return False
        while self._next_due <= timestamp + self._tolerance:
            self._next_due += self._period
        return True


def validate_recording_resolution(
    *,
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
) -> None:
    if output_width > source_width or output_height > source_height:
        raise ValueError(
            "Recording resolution cannot upscale the camera frame "
            f"({source_width}x{source_height} -> {output_width}x{output_height})"
        )
    if source_width * output_height != source_height * output_width:
        raise ValueError(
            "Recording resolution must preserve the camera aspect ratio "
            f"({source_width}x{source_height} -> {output_width}x{output_height})"
        )


def prepare_recording_frame(
    frame_bgr: np.ndarray,
    *,
    width: int,
    height: int,
) -> np.ndarray:
    if not isinstance(frame_bgr, np.ndarray):
        raise ValueError("Recording source frame must be a numpy ndarray")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Recording source frame must have HxWx3 BGR shape")
    source_height, source_width = frame_bgr.shape[:2]
    validate_recording_resolution(
        source_width=int(source_width),
        source_height=int(source_height),
        output_width=width,
        output_height=height,
    )
    if source_width == width and source_height == height:
        return frame_bgr
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - OpenCV is a base dependency
        raise RecordingEncoderError(
            "OpenCV is required to resize recording frames"
        ) from exc
    return cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)


class OpenCVVideoEncoder:
    """Thin OpenCV VideoWriter adapter used by recording v1."""

    def __init__(self) -> None:
        self._writer: Any = None
        self._backend: str | None = None

    @property
    def is_open(self) -> bool:
        writer = self._writer
        return writer is not None and bool(writer.isOpened())

    @property
    def backend(self) -> str | None:
        return self._backend

    def open(
        self,
        *,
        path: Path,
        width: int,
        height: int,
        fps: float,
        codec: str,
        container: str,
    ) -> None:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - OpenCV is a base dependency
            raise RecordingEncoderError(
                "OpenCV is required for video recording"
            ) from exc
        if path.suffix.casefold() != f".{container.casefold()}":
            raise RecordingEncoderError(
                f"Recording path extension must match container '.{container}'"
            )
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*codec),
            float(fps),
            (int(width), int(height)),
        )
        self._writer = writer
        if not writer.isOpened():
            writer.release()
            self._writer = None
            raise RecordingEncoderError(
                f"OpenCV could not open the {codec}/{container} video writer"
            )
        try:
            self._backend = str(writer.getBackendName())
        except Exception:  # pragma: no cover - backend-specific optional API
            self._backend = None

    def write(self, frame_bgr: np.ndarray) -> None:
        if not self.is_open:
            raise RecordingEncoderError("Video encoder is not open")
        try:
            self._writer.write(frame_bgr)
        except Exception as exc:
            raise RecordingEncoderError(f"Video frame write failed: {exc}") from exc
        if not self.is_open:
            raise RecordingEncoderError("Video encoder closed during frame write")

    def close(self) -> None:
        writer = self._writer
        self._writer = None
        if writer is None:
            return
        try:
            writer.release()
        except Exception as exc:
            raise RecordingEncoderError(f"Video encoder close failed: {exc}") from exc


@dataclass(frozen=True, slots=True)
class _QueuedFrame:
    camera_frame: CameraFrame


@dataclass(frozen=True, slots=True)
class _SegmentBoundary:
    reason: str
    terminal: bool = False


QueueItem = _QueuedFrame | _SegmentBoundary


class _BoundedRecordingQueue:
    """A tiny frame queue that preserves control boundaries and drops old frames."""

    def __init__(self, max_items: int) -> None:
        self._max_items = max_items
        self._condition = threading.Condition()
        self._items: list[QueueItem] = []
        self._closed = False

    def put_frame(self, frame: _QueuedFrame) -> int:
        with self._condition:
            if self._closed:
                return 1
            dropped = 0
            if len(self._items) >= self._max_items:
                frame_index = next(
                    (
                        index
                        for index, item in enumerate(self._items)
                        if isinstance(item, _QueuedFrame)
                    ),
                    None,
                )
                if frame_index is None:
                    return 1
                self._items.pop(frame_index)
                dropped = 1
            self._items.append(frame)
            self._condition.notify()
            return dropped

    def put_boundary(self, boundary: _SegmentBoundary) -> int:
        with self._condition:
            if self._closed:
                return 0
            if (
                not boundary.terminal
                and self._items
                and isinstance(self._items[-1], _SegmentBoundary)
                and not self._items[-1].terminal
                and self._items[-1].reason == boundary.reason
            ):
                return 0
            dropped = 0
            while len(self._items) >= self._max_items:
                frame_index = next(
                    (
                        index
                        for index, item in enumerate(self._items)
                        if isinstance(item, _QueuedFrame)
                    ),
                    None,
                )
                if frame_index is None:
                    self._items.pop(0)
                else:
                    self._items.pop(frame_index)
                    dropped += 1
            self._items.append(boundary)
            self._condition.notify()
            return dropped

    def get(self, timeout: float) -> QueueItem | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self._closed or bool(self._items),
                timeout=timeout,
            )
            if self._items:
                return self._items.pop(0)
            return None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


@dataclass(slots=True)
class _ActiveSegment:
    index: int
    partial_path: Path
    final_path: Path
    metadata: dict[str, Any]
    encoder: VideoEncoder
    started_monotonic: float
    counter_start: dict[str, int]


@dataclass(slots=True)
class _RecordingSession:
    recording_id: str
    directory: Path
    display_path: str
    metadata_path: Path
    started_at: str
    started_monotonic: float
    settings: VideoRecordingSettings
    source_camera: dict[str, Any]
    segments: list[dict[str, Any]] = field(default_factory=list)
    stopped_at: str | None = None
    stopped_monotonic: float | None = None
    stop_reason: str | None = None
    frames_received: int = 0
    frames_written: int = 0
    frames_skipped_fps: int = 0
    frames_dropped_source_gap: int = 0
    frames_dropped_queue: int = 0
    finalized_bytes: int = 0
    current_segment: _ActiveSegment | None = None

    def counters(self) -> dict[str, int]:
        return {
            "frames_received": self.frames_received,
            "frames_written": self.frames_written,
            "frames_skipped_fps": self.frames_skipped_fps,
            "frames_dropped_source_gap": self.frames_dropped_source_gap,
            "frames_dropped_queue": self.frames_dropped_queue,
        }


def _utc_iso(timestamp: float | None = None) -> str:
    value = time.time() if timestamp is None else timestamp
    return (
        datetime.fromtimestamp(value, tz=timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class VideoRecordingService:
    """Independent raw CameraFrame consumer with bounded, segmented video writing."""

    def __init__(
        self,
        *,
        camera: CameraFrameSource,
        output_directory: str | Path,
        project_root: str | Path,
        settings: VideoRecordingSettings | None = None,
        encoder_factory: EncoderFactory | None = None,
        frame_wait_timeout_seconds: float = 0.25,
        initial_frame_timeout_seconds: float = 2.0,
        thread_join_timeout_seconds: float = 3.0,
        monotonic: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        if frame_wait_timeout_seconds <= 0:
            raise ValueError("frame_wait_timeout_seconds must be positive")
        if initial_frame_timeout_seconds <= 0:
            raise ValueError("initial_frame_timeout_seconds must be positive")
        if thread_join_timeout_seconds <= 0:
            raise ValueError("thread_join_timeout_seconds must be positive")
        self._camera = camera
        self._output_directory = Path(output_directory).expanduser().resolve()
        self._project_root = Path(project_root).expanduser().resolve()
        self._settings = settings or VideoRecordingSettings()
        self._encoder_factory = encoder_factory or OpenCVVideoEncoder
        self._frame_wait_timeout_seconds = frame_wait_timeout_seconds
        self._initial_frame_timeout_seconds = initial_frame_timeout_seconds
        self._thread_join_timeout_seconds = thread_join_timeout_seconds
        self._monotonic = monotonic or time.monotonic
        self._wall_clock = wall_clock or time.time

        self._lifecycle_lock = threading.RLock()
        self._condition = threading.Condition(threading.RLock())
        self._state = "idle"
        self._desired_recording = False
        self._closed = False
        self._last_error: str | None = None
        self._session: _RecordingSession | None = None
        self._queue: _BoundedRecordingQueue | None = None
        self._pump_stop: threading.Event | None = None
        self._pump_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None
        self._writer_started: threading.Event | None = None
        self._writer_done: threading.Event | None = None

    def get_settings(self) -> dict[str, Any]:
        with self._condition:
            return {
                **self._settings.as_dict(),
                "output_directory": self._display_path(self._output_directory),
            }

    def update_settings(
        self,
        *,
        width: int,
        height: int,
        fps: float,
        codec: str,
        container: str,
        segment_seconds: float,
        queue_size: int,
    ) -> dict[str, Any]:
        with self._lifecycle_lock:
            return self._update_settings(
                width=width,
                height=height,
                fps=fps,
                codec=codec,
                container=container,
                segment_seconds=segment_seconds,
                queue_size=queue_size,
            )

    def _update_settings(
        self,
        *,
        width: int,
        height: int,
        fps: float,
        codec: str,
        container: str,
        segment_seconds: float,
        queue_size: int,
    ) -> dict[str, Any]:
        updated = VideoRecordingSettings(
            width=width,
            height=height,
            fps=fps,
            codec=codec,
            container=container,
            segment_seconds=segment_seconds,
            queue_size=queue_size,
        )
        with self._condition:
            if self._closed:
                raise VideoRecordingError("Video recording service is already closed")
            workers_alive = any(
                thread is not None and thread.is_alive()
                for thread in (self._pump_thread, self._writer_thread)
            )
            if self._desired_recording or workers_alive or self._state in {
                "starting",
                "recording",
                "waiting_for_camera",
                "stopping",
            }:
                raise RecordingSettingsLocked(
                    "Recording settings cannot be changed while a recording "
                    "session is active"
                )
        current = self._camera.get_latest_frame(copy=False)
        if current is not None:
            source_height, source_width = current.frame.shape[:2]
            validate_recording_resolution(
                source_width=int(source_width),
                source_height=int(source_height),
                output_width=updated.width,
                output_height=updated.height,
            )
        with self._condition:
            self._settings = updated
            self._last_error = None
        return self.get_settings()

    def start(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            return self._start()

    def _start(self) -> dict[str, Any]:
        with self._condition:
            if self._closed:
                raise VideoRecordingError("Video recording service is already closed")
            workers_alive = any(
                thread is not None and thread.is_alive()
                for thread in (self._pump_thread, self._writer_thread)
            )
            if self._desired_recording or workers_alive or self._state in {
                "starting",
                "recording",
                "waiting_for_camera",
                "stopping",
            }:
                raise RecordingAlreadyActive(
                    "A camera recording session is already active"
                )
            self._state = "starting"
            self._desired_recording = True
            self._last_error = None
            settings = self._settings

        initial_frame = self._camera.get_latest_frame(copy=False)
        if initial_frame is None:
            initial_frame = self._camera.wait_for_frame(
                after_sequence=None,
                timeout_seconds=self._initial_frame_timeout_seconds,
                copy=False,
            )
        if initial_frame is None:
            self._fail_start("No camera frame is available for recording")
            raise RecordingCameraUnavailable(
                "No camera frame is available for recording"
            )

        try:
            source_height, source_width = initial_frame.frame.shape[:2]
            validate_recording_resolution(
                source_width=int(source_width),
                source_height=int(source_height),
                output_width=settings.width,
                output_height=settings.height,
            )
            camera_status = self._camera.status()
            session = self._create_session(settings, camera_status)
        except ValueError as exc:
            self._fail_start(str(exc))
            raise
        except OSError as exc:
            message = f"Unable to create recording output: {exc}"
            self._fail_start(message)
            raise VideoRecordingError(message) from exc

        frame_queue = _BoundedRecordingQueue(settings.queue_size)
        pump_stop = threading.Event()
        writer_started = threading.Event()
        writer_done = threading.Event()
        selector = TimestampFrameSelector(settings.fps)
        assert selector.select(initial_frame.captured_monotonic)

        with self._condition:
            self._session = session
            self._queue = frame_queue
            self._pump_stop = pump_stop
            self._writer_started = writer_started
            self._writer_done = writer_done
            session.frames_received = 1

        writer_thread = threading.Thread(
            target=self._writer_worker,
            args=(session, frame_queue, pump_stop, writer_started, writer_done),
            name="video-recording-writer",
            daemon=True,
        )
        pump_thread = threading.Thread(
            target=self._frame_pump,
            args=(
                session,
                frame_queue,
                pump_stop,
                selector,
                initial_frame.sequence,
                initial_frame.generation,
            ),
            name="video-recording-pump",
            daemon=True,
        )
        with self._condition:
            self._writer_thread = writer_thread
            self._pump_thread = pump_thread
        frame_queue.put_frame(_QueuedFrame(initial_frame))
        writer_thread.start()
        pump_thread.start()

        if not writer_started.wait(self._initial_frame_timeout_seconds):
            self._abort_failed_start("Video writer did not start in time")
            raise RecordingEncoderError("Video writer did not start in time")
        with self._condition:
            start_error = (
                self._last_error or "Unable to start video recording"
                if self._state == "error"
                else None
            )
        if start_error is not None:
            self._abort_failed_start(start_error)
            raise RecordingEncoderError(start_error)
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            return self._stop(reason="user_stop", raise_when_inactive=True)

    def close(self) -> None:
        with self._lifecycle_lock:
            self._close()

    def _close(self) -> None:
        with self._condition:
            if self._closed:
                return
            active = self._desired_recording or self._state in {
                "starting",
                "recording",
                "waiting_for_camera",
                "stopping",
            }
        if active:
            try:
                self._stop(reason="shutdown", raise_when_inactive=False)
            except VideoRecordingError:
                logger.exception("Unable to finalize camera recording during shutdown")
        with self._condition:
            self._closed = True
            frame_queue = self._queue
            pump_stop = self._pump_stop
            pump_thread = self._pump_thread
            writer_thread = self._writer_thread
            self._condition.notify_all()
        if pump_stop is not None:
            pump_stop.set()
        if frame_queue is not None:
            frame_queue.close()
        for thread in (pump_thread, writer_thread):
            if (
                thread is not None
                and thread is not threading.current_thread()
                and thread.is_alive()
            ):
                thread.join(timeout=self._thread_join_timeout_seconds)
        with self._condition:
            self._pump_thread = None
            self._writer_thread = None
            self._pump_stop = None
            self._writer_started = None
            self._writer_done = None
            self._queue = None

    def status(self) -> dict[str, Any]:
        with self._condition:
            return self._status_locked()

    def _stop(self, *, reason: str, raise_when_inactive: bool) -> dict[str, Any]:
        with self._condition:
            active = self._desired_recording or self._state in {
                "starting",
                "recording",
                "waiting_for_camera",
                "stopping",
            }
            if not active:
                if raise_when_inactive:
                    raise RecordingNotActive("No camera recording session is active")
                return self._status_locked()
            self._desired_recording = False
            self._state = "stopping"
            pump_stop = self._pump_stop
            pump_thread = self._pump_thread
            writer_thread = self._writer_thread
            frame_queue = self._queue

        if pump_stop is not None:
            pump_stop.set()
        if (
            pump_thread is not None
            and pump_thread is not threading.current_thread()
            and pump_thread.is_alive()
        ):
            pump_thread.join(timeout=self._thread_join_timeout_seconds)
        if frame_queue is not None:
            dropped = frame_queue.put_boundary(_SegmentBoundary(reason, terminal=True))
            self._add_queue_drops(dropped)
        if (
            writer_thread is not None
            and writer_thread is not threading.current_thread()
            and writer_thread.is_alive()
        ):
            writer_thread.join(timeout=self._thread_join_timeout_seconds)
        if writer_thread is not None and writer_thread.is_alive():
            if frame_queue is not None:
                frame_queue.close()
            message = "Video recording writer thread did not stop in time"
            with self._condition:
                self._state = "error"
                self._last_error = message
            raise VideoRecordingError(message)

        error_message: str | None = None
        with self._condition:
            result = self._status_locked()
            if self._state != "error":
                self._state = "idle"
                self._last_error = None
                result = self._status_locked()
                if self._session is not None:
                    result.update(
                        {
                            "recording_id": self._session.recording_id,
                            "path": self._session.display_path,
                            "started_at": self._session.started_at,
                            "duration_seconds": self._duration_locked(self._session),
                            **self._session.counters(),
                            "bytes_written": self._session_bytes(self._session),
                        }
                    )
            self._pump_thread = None
            self._writer_thread = None
            self._pump_stop = None
            self._writer_started = None
            self._writer_done = None
            if frame_queue is not None:
                frame_queue.close()
            self._queue = None
            if self._state == "idle":
                self._session = None
            else:
                error_message = (
                    self._last_error or "Video recording failed while stopping"
                )
        if error_message is not None:
            raise VideoRecordingError(error_message)
        return result

    def _frame_pump(
        self,
        session: _RecordingSession,
        frame_queue: _BoundedRecordingQueue,
        stop_event: threading.Event,
        selector: TimestampFrameSelector,
        initial_sequence: int,
        initial_generation: int,
    ) -> None:
        last_sequence = initial_sequence
        current_generation = initial_generation
        boundary_notified_generation: int | None = None
        while not stop_event.is_set():
            frame = self._camera.wait_for_frame(
                after_sequence=last_sequence,
                timeout_seconds=self._frame_wait_timeout_seconds,
                copy=False,
            )
            if stop_event.is_set():
                break
            if frame is None:
                status = self._camera.status()
                reported_generation = status.get("generation")
                unavailable = not status.get("opened") or bool(status.get("recovering"))
                if (
                    (unavailable or reported_generation != current_generation)
                    and boundary_notified_generation != current_generation
                ):
                    reason = "camera_disconnect" if unavailable else "generation_change"
                    dropped = frame_queue.put_boundary(_SegmentBoundary(reason))
                    self._add_queue_drops(dropped)
                    boundary_notified_generation = current_generation
                    with self._condition:
                        if self._desired_recording and self._state != "error":
                            self._state = "waiting_for_camera"
                continue

            gap = max(0, frame.sequence - last_sequence - 1)
            last_sequence = frame.sequence
            with self._condition:
                if self._session is not session:
                    return
                session.frames_received += 1
                session.frames_dropped_source_gap += gap

            if frame.generation != current_generation:
                if boundary_notified_generation != current_generation:
                    dropped = frame_queue.put_boundary(
                        _SegmentBoundary("generation_change")
                    )
                    self._add_queue_drops(dropped)
                current_generation = frame.generation
                boundary_notified_generation = None
                selector.reset()

            if not selector.select(frame.captured_monotonic):
                with self._condition:
                    if self._session is session:
                        session.frames_skipped_fps += 1
                continue
            dropped = frame_queue.put_frame(_QueuedFrame(frame))
            self._add_queue_drops(dropped)

    def _writer_worker(
        self,
        session: _RecordingSession,
        frame_queue: _BoundedRecordingQueue,
        pump_stop: threading.Event,
        started_event: threading.Event,
        done_event: threading.Event,
    ) -> None:
        terminal_reason: str | None = None
        try:
            while True:
                item = frame_queue.get(timeout=0.25)
                if item is None:
                    if pump_stop.is_set() and not self._desired_recording:
                        terminal_reason = "writer_error"
                        break
                    continue
                if isinstance(item, _SegmentBoundary):
                    self._finalize_segment(session, item.reason)
                    if item.terminal:
                        terminal_reason = item.reason
                        break
                    with self._condition:
                        if self._session is session and self._desired_recording:
                            self._state = "waiting_for_camera"
                    continue

                frame = item.camera_frame
                active = session.current_segment
                if active is not None:
                    metadata = active.metadata
                    if frame.generation != metadata["camera_generation"]:
                        self._finalize_segment(session, "generation_change")
                        active = None
                    elif (
                        frame.captured_monotonic - active.started_monotonic
                        >= session.settings.segment_seconds
                    ):
                        self._finalize_segment(session, "duration")
                        active = None
                if active is None:
                    self._open_segment(session, frame)
                    started_event.set()
                self._write_frame(session, frame)
        except Exception as exc:
            logger.exception("Video recording writer failed")
            message = str(exc)
            try:
                self._finalize_segment(session, "writer_error", error=message)
            except Exception:
                logger.exception("Unable to finalize failed recording segment")
            pump_stop.set()
            with self._condition:
                if self._session is session:
                    self._desired_recording = False
                    self._state = "error"
                    self._last_error = message
            terminal_reason = "writer_error"
            started_event.set()
        finally:
            if terminal_reason is not None:
                try:
                    self._finalize_session(session, terminal_reason)
                except Exception as exc:
                    logger.exception("Unable to finalize recording metadata")
                    with self._condition:
                        if self._session is session:
                            self._state = "error"
                            self._last_error = (
                                f"Recording metadata finalization failed: {exc}"
                            )
            started_event.set()
            done_event.set()

    def _open_segment(self, session: _RecordingSession, frame: CameraFrame) -> None:
        source_height, source_width = frame.frame.shape[:2]
        validate_recording_resolution(
            source_width=int(source_width),
            source_height=int(source_height),
            output_width=session.settings.width,
            output_height=session.settings.height,
        )
        index = len(session.segments)
        final_path = session.directory / (
            f"segment_{index:03d}.{session.settings.container}"
        )
        partial_path = session.directory / (
            f"segment_{index:03d}.partial.{session.settings.container}"
        )
        encoder = self._encoder_factory()
        segment_metadata: dict[str, Any] = {
            "filename": final_path.name,
            "partial_filename": partial_path.name,
            "started_at": _utc_iso(frame.captured_at),
            "stopped_at": None,
            "camera_generation": frame.generation,
            "source_width": int(source_width),
            "source_height": int(source_height),
            "output_width": session.settings.width,
            "output_height": session.settings.height,
            "recording_fps": float(session.settings.fps),
            "codec": session.settings.codec,
            "container": session.settings.container,
            "encoder_backend": None,
            "first_sequence": frame.sequence,
            "last_sequence": None,
            "frames_received": 0,
            "frames_written": 0,
            "frames_skipped_fps": 0,
            "frames_dropped_source_gap": 0,
            "frames_dropped_queue": 0,
            "bytes_written": 0,
            "finalized": False,
            "stop_reason": None,
            "error": None,
        }
        session.segments.append(segment_metadata)
        try:
            encoder.open(
                path=partial_path,
                width=session.settings.width,
                height=session.settings.height,
                fps=session.settings.fps,
                codec=session.settings.codec,
                container=session.settings.container,
            )
        except Exception as exc:
            segment_metadata.update(
                {
                    "stopped_at": _utc_iso(self._wall_clock()),
                    "stop_reason": "writer_error",
                    "error": str(exc),
                }
            )
            self._write_metadata(session)
            if isinstance(exc, VideoRecordingError):
                raise
            raise RecordingEncoderError(
                f"Unable to open video encoder: {exc}"
            ) from exc
        if not encoder.is_open:
            raise RecordingEncoderError(
                "Video encoder reported a closed writer after open"
            )
        segment_metadata["encoder_backend"] = encoder.backend
        session.current_segment = _ActiveSegment(
            index=index,
            partial_path=partial_path,
            final_path=final_path,
            metadata=segment_metadata,
            encoder=encoder,
            started_monotonic=frame.captured_monotonic,
            counter_start=session.counters(),
        )
        with self._condition:
            if self._session is session:
                self._state = "recording"
                self._last_error = None
        self._write_metadata(session)

    def _write_frame(self, session: _RecordingSession, frame: CameraFrame) -> None:
        active = session.current_segment
        if active is None:
            raise RecordingEncoderError("Recording segment is not open")
        output = prepare_recording_frame(
            frame.frame,
            width=session.settings.width,
            height=session.settings.height,
        )
        active.encoder.write(output)
        active.metadata["last_sequence"] = frame.sequence
        active.metadata["frames_written"] += 1
        with self._condition:
            if self._session is session:
                session.frames_written += 1

    def _finalize_segment(
        self,
        session: _RecordingSession,
        reason: str,
        *,
        error: str | None = None,
    ) -> None:
        active = session.current_segment
        if active is None:
            return
        session.current_segment = None
        close_error: str | None = error
        try:
            active.encoder.close()
        except Exception as exc:
            close_error = close_error or str(exc)
        finalized = False
        try:
            if close_error is None and active.partial_path.exists():
                os.replace(active.partial_path, active.final_path)
                finalized = True
        except OSError as exc:
            close_error = str(exc)
        file_path = active.final_path if finalized else active.partial_path
        try:
            bytes_written = file_path.stat().st_size if file_path.exists() else 0
        except OSError:
            bytes_written = 0
        session.finalized_bytes += bytes_written
        counters = session.counters()
        for key in (
            "frames_received",
            "frames_written",
            "frames_skipped_fps",
            "frames_dropped_source_gap",
            "frames_dropped_queue",
        ):
            active.metadata[key] = max(0, counters[key] - active.counter_start[key])
        active.metadata.update(
            {
                "stopped_at": _utc_iso(self._wall_clock()),
                "bytes_written": bytes_written,
                "finalized": finalized,
                "stop_reason": "writer_error" if close_error is not None else reason,
                "error": close_error,
            }
        )
        self._write_metadata(session)
        if close_error is not None and error is None:
            raise RecordingEncoderError(close_error)

    def _create_session(
        self,
        settings: VideoRecordingSettings,
        camera_status: dict[str, Any],
    ) -> _RecordingSession:
        started_wall = self._wall_clock()
        local_started = datetime.fromtimestamp(started_wall).astimezone()
        recording_id = str(uuid.uuid4())
        date_directory = self._output_directory / local_started.strftime("%Y-%m-%d")
        folder_name = (
            f"drive_{local_started.strftime('%Y%m%d_%H%M%S')}_"
            f"{local_started.microsecond // 1000:03d}_{recording_id[:8]}"
        )
        directory = date_directory / folder_name
        directory.mkdir(parents=True, exist_ok=False)
        session = _RecordingSession(
            recording_id=recording_id,
            directory=directory,
            display_path=self._display_path(directory),
            metadata_path=directory / "metadata.json",
            started_at=_utc_iso(started_wall),
            started_monotonic=self._monotonic(),
            settings=settings,
            source_camera={
                "selected_device": camera_status.get("selected_device"),
                "backend": camera_status.get("backend"),
                "fourcc": camera_status.get("fourcc"),
                "settings": camera_status.get("settings"),
                "generation": camera_status.get("generation"),
            },
        )
        self._write_metadata(session)
        return session

    def _finalize_session(self, session: _RecordingSession, reason: str) -> None:
        if session.current_segment is not None:
            self._finalize_segment(session, reason)
        session.stopped_at = _utc_iso(self._wall_clock())
        session.stopped_monotonic = self._monotonic()
        session.stop_reason = reason
        self._write_metadata(session)

    def _write_metadata(self, session: _RecordingSession) -> None:
        payload = {
            "recording_id": session.recording_id,
            "started_at": session.started_at,
            "stopped_at": session.stopped_at,
            "stop_reason": session.stop_reason,
            "requested_settings": {
                **session.settings.as_dict(),
                "output_directory": self._display_path(self._output_directory),
            },
            "source_camera": session.source_camera,
            "frames_received": session.frames_received,
            "frames_written": session.frames_written,
            "frames_skipped_fps": session.frames_skipped_fps,
            "frames_dropped_source_gap": session.frames_dropped_source_gap,
            "frames_dropped_queue": session.frames_dropped_queue,
            "bytes_written": self._session_bytes(session),
            "segments": session.segments,
        }
        _write_json_atomic(session.metadata_path, payload)

    def _status_locked(self) -> dict[str, Any]:
        session = self._session
        active = session.current_segment if session is not None else None
        settings = session.settings if session is not None else self._settings
        source_resolution = None
        camera_generation = None
        filename = None
        segment_index = None
        if active is not None:
            source_resolution = {
                "width": active.metadata["source_width"],
                "height": active.metadata["source_height"],
            }
            camera_generation = active.metadata["camera_generation"]
            filename = active.final_path.name
            segment_index = active.index
        return {
            "state": self._state,
            "recording": self._desired_recording,
            "recording_id": session.recording_id if session is not None else None,
            "path": session.display_path if session is not None else None,
            "filename": filename,
            "segment_index": segment_index,
            "started_at": session.started_at if session is not None else None,
            "duration_seconds": (
                self._duration_locked(session) if session is not None else 0.0
            ),
            "source_resolution": source_resolution,
            "resolution": {"width": settings.width, "height": settings.height},
            "fps": float(settings.fps),
            "codec": settings.codec,
            "container": settings.container,
            "camera_generation": camera_generation,
            "frames_received": session.frames_received if session is not None else 0,
            "frames_written": session.frames_written if session is not None else 0,
            "frames_skipped_fps": (
                session.frames_skipped_fps if session is not None else 0
            ),
            "frames_dropped_source_gap": (
                session.frames_dropped_source_gap if session is not None else 0
            ),
            "frames_dropped_queue": (
                session.frames_dropped_queue if session is not None else 0
            ),
            "bytes_written": self._session_bytes(session) if session is not None else 0,
            "last_error": self._last_error,
        }

    def _duration_locked(self, session: _RecordingSession) -> float:
        end = (
            session.stopped_monotonic
            if session.stopped_monotonic is not None
            else self._monotonic()
        )
        return round(max(0.0, end - session.started_monotonic), 3)

    @staticmethod
    def _session_bytes(session: _RecordingSession | None) -> int:
        if session is None:
            return 0
        current_bytes = 0
        active = session.current_segment
        if active is not None:
            try:
                if active.partial_path.exists():
                    current_bytes = active.partial_path.stat().st_size
            except OSError:
                current_bytes = 0
        return session.finalized_bytes + current_bytes

    def _display_path(self, path: Path) -> str:
        try:
            return path.relative_to(self._project_root).as_posix()
        except ValueError:
            return str(path)

    def _add_queue_drops(self, count: int) -> None:
        if count <= 0:
            return
        with self._condition:
            if self._session is not None:
                self._session.frames_dropped_queue += count

    def _fail_start(self, message: str) -> None:
        with self._condition:
            self._desired_recording = False
            self._state = "error"
            self._last_error = message

    def _abort_failed_start(self, message: str) -> None:
        with self._condition:
            pump_stop = self._pump_stop
            frame_queue = self._queue
            pump_thread = self._pump_thread
            writer_thread = self._writer_thread
            self._desired_recording = False
            self._state = "error"
            self._last_error = message
        if pump_stop is not None:
            pump_stop.set()
        if frame_queue is not None:
            dropped = frame_queue.put_boundary(
                _SegmentBoundary("writer_error", terminal=True)
            )
            self._add_queue_drops(dropped)
        for thread in (pump_thread, writer_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=self._thread_join_timeout_seconds)
        if frame_queue is not None:
            frame_queue.close()
        with self._condition:
            workers_stopped = all(
                thread is None or not thread.is_alive()
                for thread in (pump_thread, writer_thread)
            )
            if workers_stopped:
                self._pump_thread = None
                self._writer_thread = None
                self._pump_stop = None
                self._writer_started = None
                self._writer_done = None
                self._queue = None

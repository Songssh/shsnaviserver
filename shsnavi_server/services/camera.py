from __future__ import annotations

import logging
import math
import platform
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised on installations without extras
    cv2 = None


logger = logging.getLogger(__name__)

CAP_PROP_FRAME_WIDTH = 3
CAP_PROP_FRAME_HEIGHT = 4
CAP_PROP_FPS = 5
MAX_CAMERA_WIDTH = 7680
MAX_CAMERA_HEIGHT = 4320
MAX_CAMERA_FPS = 240.0


class CameraError(RuntimeError):
    """Base error for camera lifecycle operations."""


class CameraDeviceNotFound(CameraError):
    """Raised when a requested enumerated device does not exist."""


class CameraOpenError(CameraError):
    """Raised when OpenCV cannot open a selected device."""


class CameraNotOpen(CameraError):
    """Raised when settings are changed without an active camera."""


class CameraReconfigureError(CameraError):
    """Raised when runtime settings cannot be applied safely."""


class VideoCaptureLike(Protocol):
    def isOpened(self) -> bool: ...

    def read(self) -> tuple[bool, Any]: ...

    def get(self, property_id: int) -> float: ...

    def set(self, property_id: int, value: float) -> bool: ...

    def release(self) -> None: ...


CaptureFactory = Callable[[int, int], VideoCaptureLike]
JpegEncoder = Callable[[Any], bytes]


@dataclass(frozen=True, slots=True)
class CameraBackend:
    key: str
    code: int
    name: str


@dataclass(frozen=True, slots=True)
class CameraDevice:
    device_id: str
    name: str
    index: int
    backend: CameraBackend

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.device_id,
            "name": self.name,
            "index": self.index,
            "backend": self.backend.key,
            "backend_name": self.backend.name,
        }


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """A raw, uncompressed frame snapshot for future perception consumers."""

    frame: Any
    sequence: int
    generation: int
    captured_at: float
    captured_monotonic: float


@dataclass(frozen=True, slots=True)
class CameraSettings:
    """A complete, validated camera settings request."""

    width: int
    height: int
    fps: float

    def as_dict(self) -> dict[str, int | float]:
        return {"width": self.width, "height": self.height, "fps": self.fps}


@dataclass(frozen=True, slots=True)
class ActiveCameraSettings:
    """Values reported by the active camera after configuration."""

    width: int | None
    height: int | None
    fps: float | None

    def as_dict(self) -> dict[str, int | float | None]:
        return {"width": self.width, "height": self.height, "fps": self.fps}

    def as_request(self) -> CameraSettings | None:
        if self.width is None or self.height is None or self.fps is None:
            return None
        return CameraSettings(width=self.width, height=self.height, fps=self.fps)


def _default_backends() -> tuple[CameraBackend, ...]:
    if platform.system() == "Windows":
        return (
            CameraBackend(
                key="dshow",
                code=int(getattr(cv2, "CAP_DSHOW", 700)),
                name="DirectShow",
            ),
            CameraBackend(
                key="msmf",
                code=int(getattr(cv2, "CAP_MSMF", 1400)),
                name="Media Foundation",
            ),
        )
    return (
        CameraBackend(
            key="any",
            code=int(getattr(cv2, "CAP_ANY", 0)),
            name="OpenCV Auto",
        ),
    )


def _opencv_capture_factory(index: int, backend: int) -> VideoCaptureLike:
    if cv2 is None:
        raise CameraOpenError(
            "OpenCV is not installed. Install the server requirements to use cameras."
        )
    return cv2.VideoCapture(index, backend)


def _opencv_jpeg_encoder(frame: Any) -> bytes:
    if cv2 is None:
        raise CameraError(
            "OpenCV is not installed. Install the server requirements to use cameras."
        )
    encoded, buffer = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
    )
    if not encoded:
        raise CameraError("OpenCV failed to encode the camera preview frame")
    return bytes(buffer)


def _utc_iso(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return (
        datetime.fromtimestamp(timestamp, tz=timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _positive_number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result) or result <= 0:
        return None
    return result


class CameraManager:
    """Own one VideoCapture and fan its latest frame out to all consumers.

    Enumeration uses short-lived probe captures. Once selected, exactly one persistent
    capture is owned by this manager and read by one background thread. Raw frames and
    JPEG preview frames are stored separately so perception code never has to decode
    the browser representation.
    """

    MJPEG_BOUNDARY = b"frame"

    def __init__(
        self,
        *,
        capture_factory: CaptureFactory | None = None,
        jpeg_encoder: JpegEncoder | None = None,
        backends: tuple[CameraBackend, ...] | None = None,
        max_device_index: int = 10,
        probe_read_attempts: int = 2,
        read_failure_threshold: int = 10,
        thread_join_timeout_seconds: float = 2.0,
    ) -> None:
        if max_device_index < 1:
            raise ValueError("max_device_index must be at least 1")
        if probe_read_attempts < 1:
            raise ValueError("probe_read_attempts must be at least 1")
        if read_failure_threshold < 1:
            raise ValueError("read_failure_threshold must be at least 1")

        self._capture_factory = capture_factory or _opencv_capture_factory
        self._jpeg_encoder = jpeg_encoder or _opencv_jpeg_encoder
        self._backends = backends or _default_backends()
        self._max_device_index = max_device_index
        self._probe_read_attempts = probe_read_attempts
        self._read_failure_threshold = read_failure_threshold
        self._thread_join_timeout_seconds = thread_join_timeout_seconds
        self._dependency_available = cv2 is not None or capture_factory is not None

        self._control_lock = threading.RLock()
        self._frame_condition = threading.Condition(threading.RLock())

        self._available_devices: tuple[CameraDevice, ...] = ()
        self._devices_enumerated = False
        self._selected_device: CameraDevice | None = None
        self._capture: VideoCaptureLike | None = None
        self._capture_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._generation = 0
        self._opened = False
        self._closed = False
        self._last_stop_clean = True

        self._requested_settings: CameraSettings | None = None
        self._active_settings: ActiveCameraSettings | None = None
        self._settings_explicit = False
        self._width: int | None = None
        self._height: int | None = None
        self._reported_fps: float | None = None
        self._actual_fps: float | None = None
        self._latest_frame: Any = None
        self._latest_jpeg: bytes | None = None
        self._frame_sequence = 0
        self._jpeg_sequence = 0
        self._last_frame_timestamp: float | None = None
        self._last_frame_monotonic: float | None = None
        self._frame_times: deque[float] = deque(maxlen=120)
        self._last_error: str | None = None

    def _safe_release(self, capture: VideoCaptureLike) -> str | None:
        try:
            capture.release()
        except Exception as exc:  # pragma: no cover - defensive for camera drivers
            logger.exception("Camera release failed")
            return f"Camera release failed: {exc}"
        return None

    @staticmethod
    def _validate_settings(*, width: int, height: int, fps: float) -> CameraSettings:
        if isinstance(width, bool) or not isinstance(width, int):
            raise ValueError("Camera width must be an integer")
        if isinstance(height, bool) or not isinstance(height, int):
            raise ValueError("Camera height must be an integer")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)):
            raise ValueError("Camera FPS must be a number")
        normalized_fps = float(fps)
        if width < 1 or width > MAX_CAMERA_WIDTH:
            raise ValueError(
                f"Camera width must be between 1 and {MAX_CAMERA_WIDTH} pixels"
            )
        if height < 1 or height > MAX_CAMERA_HEIGHT:
            raise ValueError(
                f"Camera height must be between 1 and {MAX_CAMERA_HEIGHT} pixels"
            )
        if not math.isfinite(normalized_fps) or not 0 < normalized_fps <= MAX_CAMERA_FPS:
            raise ValueError(
                f"Camera FPS must be greater than 0 and at most {MAX_CAMERA_FPS:g}"
            )
        return CameraSettings(width=width, height=height, fps=normalized_fps)

    @staticmethod
    def _frame_dimensions(frame: Any) -> tuple[int | None, int | None]:
        shape = getattr(frame, "shape", None)
        if isinstance(shape, tuple) and len(shape) >= 2:
            return int(shape[1]), int(shape[0])
        return None, None

    @staticmethod
    def _capture_property(
        capture: VideoCaptureLike,
        property_id: int,
    ) -> float | None:
        try:
            return _positive_number(capture.get(property_id))
        except Exception:
            logger.debug(
                "Unable to read camera property: id=%d",
                property_id,
                exc_info=True,
            )
            return None

    def _read_active_settings(
        self,
        capture: VideoCaptureLike,
        *,
        verified_frame: Any = None,
    ) -> ActiveCameraSettings:
        reported_width = self._capture_property(capture, CAP_PROP_FRAME_WIDTH)
        reported_height = self._capture_property(capture, CAP_PROP_FRAME_HEIGHT)
        reported_fps = self._capture_property(capture, CAP_PROP_FPS)
        frame_width, frame_height = self._frame_dimensions(verified_frame)
        return ActiveCameraSettings(
            width=(
                int(round(reported_width))
                if reported_width is not None
                else frame_width
            ),
            height=(
                int(round(reported_height))
                if reported_height is not None
                else frame_height
            ),
            fps=reported_fps,
        )

    @staticmethod
    def _apply_capture_settings(
        capture: VideoCaptureLike,
        settings: CameraSettings,
    ) -> None:
        for property_id, value, label in (
            (CAP_PROP_FRAME_WIDTH, settings.width, "width"),
            (CAP_PROP_FRAME_HEIGHT, settings.height, "height"),
            (CAP_PROP_FPS, settings.fps, "FPS"),
        ):
            try:
                accepted = capture.set(property_id, float(value))
            except Exception as exc:
                raise CameraOpenError(
                    f"Camera driver failed while setting {label}: {exc}"
                ) from exc
            if not accepted:
                logger.info(
                    "Camera driver did not confirm requested %s=%s; actual value will be read back",
                    label,
                    value,
                )

    def _open_capture(
        self,
        device: CameraDevice,
        *,
        requested: CameraSettings | None = None,
        verify_frame: bool = False,
    ) -> tuple[VideoCaptureLike, ActiveCameraSettings]:
        capture: VideoCaptureLike | None = None
        try:
            capture = self._capture_factory(device.index, device.backend.code)
            if not capture.isOpened():
                raise CameraOpenError(
                    f"Unable to open {device.name} with {device.backend.name}"
                )
            if requested is not None:
                self._apply_capture_settings(capture, requested)

            verified_frame = None
            if verify_frame:
                readable, verified_frame = capture.read()
                if not readable or verified_frame is None:
                    raise CameraOpenError(
                        "Camera did not produce a frame after applying settings"
                    )

            # VideoCapture.set() is advisory on several backends. CAP_PROP values are
            # therefore read only after all requested properties (and the verification
            # frame, when reconfiguring) have been applied.
            actual = self._read_active_settings(
                capture,
                verified_frame=verified_frame,
            )
            return capture, actual
        except CameraOpenError:
            if capture is not None:
                self._safe_release(capture)
            raise
        except Exception as exc:
            if capture is not None:
                self._safe_release(capture)
            raise CameraOpenError(f"Unable to open {device.name}: {exc}") from exc

    def _start_capture_locked(
        self,
        *,
        device: CameraDevice,
        capture: VideoCaptureLike,
        active_settings: ActiveCameraSettings,
    ) -> None:
        stop_event = threading.Event()
        with self._frame_condition:
            self._generation += 1
            generation = self._generation
            self._capture = capture
            self._stop_event = stop_event
            self._opened = True
            self._active_settings = active_settings
            self._width = active_settings.width
            self._height = active_settings.height
            self._reported_fps = active_settings.fps
            self._actual_fps = None
            self._latest_frame = None
            self._latest_jpeg = None
            self._last_frame_timestamp = None
            self._last_frame_monotonic = None
            self._frame_times.clear()
            self._last_error = None

        capture_thread = threading.Thread(
            target=self._capture_loop,
            args=(capture, stop_event, generation),
            name=f"camera-capture-{device.backend.key}-{device.index}",
            daemon=True,
        )
        with self._frame_condition:
            self._capture_thread = capture_thread
        capture_thread.start()

    def _probe(self, *, index: int, backend: CameraBackend) -> bool:
        capture: VideoCaptureLike | None = None
        try:
            capture = self._capture_factory(index, backend.code)
            if not capture.isOpened():
                return False
            for _ in range(self._probe_read_attempts):
                readable, frame = capture.read()
                if readable and frame is not None:
                    return True
            return False
        except Exception:
            logger.debug(
                "Camera probe failed: backend=%s index=%d",
                backend.key,
                index,
                exc_info=True,
            )
            return False
        finally:
            if capture is not None:
                self._safe_release(capture)

    def refresh_devices(self) -> list[dict[str, Any]]:
        """Probe for frame-producing devices and replace the cached device list."""

        with self._control_lock:
            if not self._dependency_available:
                message = (
                    "OpenCV is not installed. Install the server requirements to use cameras."
                )
                with self._frame_condition:
                    self._available_devices = ()
                    self._devices_enumerated = True
                    self._last_error = message
                return []

            with self._frame_condition:
                active_device = self._selected_device if self._opened else None

            selected_backends = self._backends
            if active_device is not None:
                selected_backends = (active_device.backend,)

            discovered: list[CameraDevice] = []
            for backend in selected_backends:
                backend_devices: list[CameraDevice] = []
                for index in range(self._max_device_index):
                    if (
                        active_device is not None
                        and active_device.backend.key == backend.key
                        and active_device.index == index
                    ):
                        backend_devices.append(active_device)
                        continue
                    if self._probe(index=index, backend=backend):
                        backend_devices.append(
                            CameraDevice(
                                device_id=f"{backend.key}:{index}",
                                name=f"Camera {index}",
                                index=index,
                                backend=backend,
                            )
                        )
                if backend_devices:
                    discovered = backend_devices
                    # Avoid duplicate physical cameras exposed by both Windows APIs.
                    # DirectShow is preferred and MSMF is the fallback.
                    break

            with self._frame_condition:
                self._available_devices = tuple(discovered)
                self._devices_enumerated = True
                if (
                    not self._opened
                    and self._selected_device is not None
                    and all(
                        device.device_id != self._selected_device.device_id
                        for device in discovered
                    )
                ):
                    self._selected_device = None
                self._frame_condition.notify_all()
                return [device.as_dict() for device in self._available_devices]

    def devices(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if refresh or not self._devices_enumerated:
            return self.refresh_devices()
        with self._frame_condition:
            return [device.as_dict() for device in self._available_devices]

    def _find_device(self, device_id: str) -> CameraDevice | None:
        with self._frame_condition:
            return next(
                (
                    device
                    for device in self._available_devices
                    if device.device_id == device_id
                ),
                None,
            )

    def select(self, device_id: str) -> dict[str, Any]:
        """Release the current capture, open the device, and start capture."""

        normalized_id = device_id.strip()
        with self._control_lock:
            if self._closed:
                raise CameraOpenError("Camera manager is already closed")
            if not self._devices_enumerated:
                self.refresh_devices()
            device = self._find_device(normalized_id)
            if device is None:
                raise CameraDeviceNotFound(
                    f"Camera device '{normalized_id}' is not in the current device list"
                )

            with self._frame_condition:
                if self._opened and self._selected_device == device:
                    return self.status()
                previous_device = self._selected_device
                requested = (
                    self._requested_settings
                    if self._settings_explicit and previous_device == device
                    else None
                )

            self._stop_locked(clear_error=False)
            with self._frame_condition:
                if not self._last_stop_clean:
                    raise CameraOpenError(
                        self._last_error or "Previous camera capture did not stop safely"
                    )
            with self._frame_condition:
                self._selected_device = device
                self._last_error = None

            try:
                capture, active_settings = self._open_capture(
                    device,
                    requested=requested,
                )
            except CameraOpenError as exc:
                with self._frame_condition:
                    self._last_error = str(exc)
                raise

            with self._frame_condition:
                if requested is None:
                    self._requested_settings = active_settings.as_request()
                    self._settings_explicit = False
            self._start_capture_locked(
                device=device,
                capture=capture,
                active_settings=active_settings,
            )
            logger.info(
                "Camera opened: id=%s backend=%s index=%d",
                device.device_id,
                device.backend.name,
                device.index,
            )
            return self.status()

    @staticmethod
    def _empty_settings() -> dict[str, None]:
        return {"width": None, "height": None, "fps": None}

    def get_settings(self) -> dict[str, dict[str, int | float | None]]:
        """Return the requested and driver-reported active camera settings."""

        with self._frame_condition:
            return {
                "requested": (
                    self._requested_settings.as_dict()
                    if self._requested_settings is not None
                    else self._empty_settings()
                ),
                "actual": (
                    self._active_settings.as_dict()
                    if self._active_settings is not None
                    else self._empty_settings()
                ),
            }

    def update_settings(
        self,
        *,
        width: int,
        height: int,
        fps: float,
    ) -> dict[str, dict[str, int | float | None]]:
        """Reopen only the selected camera with new settings and verify one frame.

        The control lock serializes this transaction with select/stop/close. The old
        capture is stopped and released before another capture opens the same device.
        If applying the request fails, the previous active values are reopened before
        the error is returned to the caller.
        """

        requested = self._validate_settings(width=width, height=height, fps=fps)
        with self._control_lock:
            if self._closed:
                raise CameraNotOpen("Camera manager is already closed")
            with self._frame_condition:
                if not self._opened or self._selected_device is None:
                    raise CameraNotOpen("Open a camera before changing its settings")
                device = self._selected_device
                previous_requested = self._requested_settings
                previous_active = self._active_settings
                previous_explicit = self._settings_explicit

            self._stop_locked(clear_error=False)
            with self._frame_condition:
                if not self._last_stop_clean:
                    self._requested_settings = previous_requested
                    self._settings_explicit = previous_explicit
                    raise CameraReconfigureError(
                        self._last_error or "Previous camera capture did not stop safely"
                    )
            try:
                capture, active_settings = self._open_capture(
                    device,
                    requested=requested,
                    verify_frame=True,
                )
            except CameraOpenError as update_error:
                rollback_requested = (
                    previous_active.as_request()
                    if previous_active is not None
                    else None
                ) or previous_requested
                try:
                    rollback_capture, rollback_active = self._open_capture(
                        device,
                        requested=rollback_requested,
                        verify_frame=True,
                    )
                except CameraOpenError as rollback_error:
                    message = (
                        f"Unable to apply camera settings: {update_error}. "
                        f"Rollback also failed: {rollback_error}"
                    )
                    with self._frame_condition:
                        self._requested_settings = previous_requested
                        self._settings_explicit = previous_explicit
                        self._last_error = message
                        self._frame_condition.notify_all()
                    raise CameraReconfigureError(message) from update_error

                with self._frame_condition:
                    self._requested_settings = previous_requested
                    self._settings_explicit = previous_explicit
                self._start_capture_locked(
                    device=device,
                    capture=rollback_capture,
                    active_settings=rollback_active,
                )
                message = (
                    f"Unable to apply camera settings: {update_error}. "
                    "Previous settings were restored."
                )
                logger.warning(message)
                raise CameraReconfigureError(message) from update_error

            with self._frame_condition:
                self._requested_settings = requested
                self._settings_explicit = True
            self._start_capture_locked(
                device=device,
                capture=capture,
                active_settings=active_settings,
            )
            logger.info(
                "Camera settings applied: id=%s requested=%s actual=%s",
                device.device_id,
                requested.as_dict(),
                active_settings.as_dict(),
            )
            return self.get_settings()

    def _capture_loop(
        self,
        capture: VideoCaptureLike,
        stop_event: threading.Event,
        generation: int,
    ) -> None:
        consecutive_failures = 0
        while not stop_event.is_set():
            try:
                readable, frame = capture.read()
            except Exception as exc:
                readable, frame = False, None
                read_exception = exc
            else:
                read_exception = None

            if stop_event.is_set():
                break

            if not readable or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= self._read_failure_threshold:
                    detail = (
                        f": {read_exception}" if read_exception is not None else ""
                    )
                    with self._frame_condition:
                        if self._capture is capture and self._generation == generation:
                            self._last_error = (
                                "Camera frame read failed repeatedly"
                                f" ({consecutive_failures} attempts){detail}"
                            )
                            self._frame_condition.notify_all()
                stop_event.wait(0.03)
                continue

            consecutive_failures = 0
            captured_at = time.time()
            captured_monotonic = time.monotonic()
            with self._frame_condition:
                if self._capture is not capture or self._generation != generation:
                    break
                self._frame_sequence += 1
                frame_sequence = self._frame_sequence
                self._latest_frame = frame
                self._last_frame_timestamp = captured_at
                self._last_frame_monotonic = captured_monotonic
                self._frame_times.append(captured_monotonic)
                if len(self._frame_times) >= 2:
                    elapsed = self._frame_times[-1] - self._frame_times[0]
                    if elapsed > 0:
                        self._actual_fps = (len(self._frame_times) - 1) / elapsed
                shape = getattr(frame, "shape", None)
                if isinstance(shape, tuple) and len(shape) >= 2:
                    self._height = int(shape[0])
                    self._width = int(shape[1])
                self._frame_condition.notify_all()

            try:
                jpeg = self._jpeg_encoder(frame)
            except Exception as exc:
                with self._frame_condition:
                    if self._capture is capture and self._generation == generation:
                        self._last_error = f"Camera preview encoding failed: {exc}"
                        self._frame_condition.notify_all()
                continue

            with self._frame_condition:
                if self._capture is not capture or self._generation != generation:
                    break
                self._latest_jpeg = jpeg
                self._jpeg_sequence = frame_sequence
                self._last_error = None
                self._frame_condition.notify_all()

    def _stop_locked(self, *, clear_error: bool) -> dict[str, Any]:
        with self._frame_condition:
            stop_event = self._stop_event
            capture = self._capture
            capture_thread = self._capture_thread
            selected = self._selected_device
            self._generation += 1
            self._stop_event = None
            self._capture = None
            self._capture_thread = None
            self._opened = False
            self._active_settings = None
            self._width = None
            self._height = None
            self._reported_fps = None
            self._actual_fps = None
            self._latest_frame = None
            self._latest_jpeg = None
            self._last_frame_timestamp = None
            self._last_frame_monotonic = None
            self._frame_times.clear()
            if clear_error:
                self._last_error = None
            self._frame_condition.notify_all()

        if stop_event is not None:
            stop_event.set()
        release_error = self._safe_release(capture) if capture is not None else None
        if (
            capture_thread is not None
            and capture_thread is not threading.current_thread()
            and capture_thread.is_alive()
        ):
            capture_thread.join(timeout=self._thread_join_timeout_seconds)
        if capture_thread is not None and capture_thread.is_alive():
            release_error = release_error or "Camera capture thread did not stop in time"
            logger.warning("Camera capture thread did not stop before timeout")
        with self._frame_condition:
            self._last_stop_clean = release_error is None
            if release_error:
                self._last_error = release_error
        if capture is not None and selected is not None:
            logger.info("Camera released: id=%s", selected.device_id)
        return self.status()

    def stop(self) -> dict[str, Any]:
        """Stop capture and release the selected VideoCapture, if any."""

        with self._control_lock:
            return self._stop_locked(clear_error=True)

    def close(self) -> None:
        """Release camera resources during application shutdown."""

        with self._control_lock:
            with self._frame_condition:
                self._closed = True
                self._frame_condition.notify_all()
            self._stop_locked(clear_error=True)

    def status(self) -> dict[str, Any]:
        with self._frame_condition:
            age_seconds = (
                max(0.0, time.monotonic() - self._last_frame_monotonic)
                if self._last_frame_monotonic is not None
                else None
            )
            return {
                "selected_device": (
                    self._selected_device.as_dict()
                    if self._selected_device is not None
                    else None
                ),
                "opened": self._opened,
                "width": self._width,
                "height": self._height,
                "reported_fps": (
                    round(self._reported_fps, 2)
                    if self._reported_fps is not None
                    else None
                ),
                "actual_fps": (
                    round(self._actual_fps, 2)
                    if self._actual_fps is not None
                    else None
                ),
                "measured_fps": (
                    round(self._actual_fps, 2)
                    if self._actual_fps is not None
                    else None
                ),
                "settings": self.get_settings(),
                "generation": self._generation,
                "frame_sequence": self._frame_sequence,
                "last_frame_at": _utc_iso(self._last_frame_timestamp),
                "last_frame_age_seconds": (
                    round(age_seconds, 3) if age_seconds is not None else None
                ),
                "last_error": self._last_error,
            }

    def get_latest_frame(self, *, copy: bool = True) -> CameraFrame | None:
        """Return the latest raw OpenCV frame without opening another camera.

        The default copy protects the shared frame from consumer mutation. A read-only
        high-throughput consumer may request ``copy=False`` and must not mutate it.
        """

        with self._frame_condition:
            if self._latest_frame is None or self._last_frame_timestamp is None:
                return None
            frame = self._latest_frame
            if copy and hasattr(frame, "copy"):
                frame = frame.copy()
            return CameraFrame(
                frame=frame,
                sequence=self._frame_sequence,
                generation=self._generation,
                captured_at=self._last_frame_timestamp,
                captured_monotonic=self._last_frame_monotonic,
            )

    def wait_for_frame(
        self,
        *,
        after_sequence: int | None,
        timeout_seconds: float = 1.0,
        copy: bool = False,
    ) -> CameraFrame | None:
        """Wait for and return the newest raw frame after ``after_sequence``.

        There is deliberately no per-consumer queue. If several frames arrive while a
        consumer is busy, the next call returns only the most recent snapshot. A
        ``copy=False`` consumer must treat the published OpenCV BGR array as read-only.
        """

        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must be non-negative")
        with self._frame_condition:
            self._frame_condition.wait_for(
                lambda: (
                    self._closed
                    or (
                        self._latest_frame is not None
                        and self._last_frame_timestamp is not None
                        and self._last_frame_monotonic is not None
                        and (
                            after_sequence is None
                            or self._frame_sequence > after_sequence
                        )
                    )
                ),
                timeout=timeout_seconds,
            )
            if (
                self._latest_frame is None
                or self._last_frame_timestamp is None
                or self._last_frame_monotonic is None
                or (
                    after_sequence is not None
                    and self._frame_sequence <= after_sequence
                )
            ):
                return None
            frame = self._latest_frame
            if copy and hasattr(frame, "copy"):
                frame = frame.copy()
            return CameraFrame(
                frame=frame,
                sequence=self._frame_sequence,
                generation=self._generation,
                captured_at=self._last_frame_timestamp,
                captured_monotonic=self._last_frame_monotonic,
            )

    def wait_for_jpeg(
        self,
        *,
        after_sequence: int,
        timeout_seconds: float = 1.0,
    ) -> tuple[int, bytes] | None:
        """Wait for a newer cached JPEG; this never creates a VideoCapture."""

        with self._frame_condition:
            self._frame_condition.wait_for(
                lambda: (
                    self._closed
                    or (
                        self._latest_jpeg is not None
                        and self._jpeg_sequence > after_sequence
                    )
                ),
                timeout=timeout_seconds,
            )
            if (
                self._latest_jpeg is None
                or self._jpeg_sequence <= after_sequence
            ):
                return None
            return self._jpeg_sequence, self._latest_jpeg

    def iter_mjpeg(self) -> Iterator[bytes]:
        """Yield the shared JPEG cache to one MJPEG client."""

        last_sequence = -1
        while True:
            with self._frame_condition:
                if self._closed:
                    break
            available = self.wait_for_jpeg(
                after_sequence=last_sequence,
                timeout_seconds=1.0,
            )
            if available is None:
                with self._frame_condition:
                    if self._closed:
                        break
                # Returning control lets StreamingResponse observe a browser
                # disconnect even while the camera is stopped and no JPEG exists.
                yield b""
                continue
            last_sequence, jpeg = available
            yield (
                b"--"
                + self.MJPEG_BOUNDARY
                + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpeg)).encode("ascii")
                + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )

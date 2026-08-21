from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from shsnavi_server.perception import (
    LaneContractError,
    LaneCorrectionResult,
    LaneCorrectionProcessor,
    LaneDetectorError,
    LaneFrameMetadata,
    LaneModelMissingError,
    LaneObservation,
    LaneOverlayRenderer,
    LanePrediction,
)

from .camera import CameraFrame


logger = logging.getLogger(__name__)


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


class LaneDetectorLike(Protocol):
    def ensure_loaded(self) -> None: ...

    def detect(self, frame_bgr: np.ndarray) -> LanePrediction: ...

    def describe(self) -> dict[str, Any]: ...

    def unload(self) -> None: ...

    def close(self) -> None: ...


JpegEncoder = Callable[[np.ndarray], bytes]


@dataclass(frozen=True, slots=True)
class LaneDetectionResult:
    source_sequence: int
    camera_generation: int
    captured_at: float
    captured_monotonic: float
    completed_monotonic: float
    original_width: int
    original_height: int
    mask: np.ndarray
    correction: LaneCorrectionResult | None
    inference_ms: float
    preprocessing_ms: float
    postprocessing_ms: float
    correction_ms: float | None
    overlay_ms: float
    processing_ms: float
    prediction: LanePrediction | None = None


def _opencv_jpeg_encoder(frame: np.ndarray) -> bytes:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to encode the lane overlay stream") from exc
    encoded, buffer = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
    )
    if not encoded:
        raise RuntimeError("OpenCV failed to encode the lane overlay frame")
    return bytes(buffer)


class LaneDetectionService:
    """Single latest-only inference worker plus shared overlay JPEG cache."""

    MJPEG_BOUNDARY = b"frame"

    def __init__(
        self,
        *,
        camera: CameraFrameSource,
        detector: LaneDetectorLike,
        renderer: LaneOverlayRenderer,
        corrector: LaneCorrectionProcessor | None = None,
        enabled: bool = False,
        correction_enabled: bool = False,
        jpeg_encoder: JpegEncoder | None = None,
        frame_wait_timeout_seconds: float = 0.5,
        thread_join_timeout_seconds: float = 2.0,
    ) -> None:
        if frame_wait_timeout_seconds <= 0:
            raise ValueError("frame_wait_timeout_seconds must be positive")
        if thread_join_timeout_seconds <= 0:
            raise ValueError("thread_join_timeout_seconds must be positive")
        if correction_enabled and corrector is None:
            raise ValueError("A lane corrector is required when correction is enabled")
        self._camera = camera
        self._detector = detector
        self._renderer = renderer
        self._corrector = corrector
        self._jpeg_encoder = jpeg_encoder or _opencv_jpeg_encoder
        self._frame_wait_timeout_seconds = frame_wait_timeout_seconds
        self._thread_join_timeout_seconds = thread_join_timeout_seconds

        self._condition = threading.Condition(threading.RLock())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self._enabled = bool(enabled)
        self._correction_enabled = bool(correction_enabled)
        self._settings_revision = 0
        self._load_blocked = False
        self._state = "loading" if enabled else "disabled"
        self._error: str | None = None

        self._last_result: LaneDetectionResult | None = None
        self._latest_overlay_jpeg: bytes | None = None
        self._overlay_sequence = 0
        self._overlay_generation: int | None = None
        self._completion_times: deque[float] = deque(maxlen=60)
        self._fps: float | None = None
        self._last_processed_sequence: int | None = None
        self._dropped_stale_results = 0

    def start(self) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("Lane detection service is already closed")
            if self._started:
                return
            self._started = True
            thread = threading.Thread(
                target=self._worker,
                name="lane-detection-worker",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        return self.update_settings(enabled=enabled)

    def set_correction_enabled(self, enabled: bool) -> dict[str, Any]:
        return self.update_settings(correction_enabled=enabled)

    def update_settings(
        self,
        *,
        enabled: bool | None = None,
        correction_enabled: bool | None = None,
    ) -> dict[str, Any]:
        if enabled is None and correction_enabled is None:
            raise ValueError("At least one lane setting must be provided")
        normalized_enabled = bool(enabled) if enabled is not None else None
        normalized_correction = (
            bool(correction_enabled) if correction_enabled is not None else None
        )
        if normalized_correction and self._corrector is None:
            raise RuntimeError("Lane correction is unavailable")
        unload = False
        reset_correction = False
        with self._condition:
            if self._closed:
                raise RuntimeError("Lane detection service is already closed")
            detection_changed = (
                normalized_enabled is not None
                and normalized_enabled != self._enabled
            )
            correction_changed = (
                normalized_correction is not None
                and normalized_correction != self._correction_enabled
            )
            if detection_changed:
                self._enabled = normalized_enabled
                unload = not self._enabled
                reset_correction = True
                self._load_blocked = False
                self._error = None
                self._clear_output_locked(clear_result=True)
                self._completion_times.clear()
                self._fps = None
                self._state = "loading" if self._enabled else "disabled"
            if correction_changed:
                self._correction_enabled = normalized_correction
                reset_correction = True
                self._clear_output_locked(clear_result=True)
                self._completion_times.clear()
                self._fps = None
            if detection_changed or correction_changed:
                self._settings_revision += 1
            self._condition.notify_all()
        if reset_correction:
            self._reset_corrector()
        if unload:
            self._unload_detector()
        return self.status()

    def status(self) -> dict[str, Any]:
        description = self._describe_detector()
        camera_status = self._camera.status()
        camera_generation = camera_status.get("generation")
        now = time.monotonic()
        with self._condition:
            result = self._last_result
            overlay_available = (
                self._enabled
                and self._latest_overlay_jpeg is not None
                and self._overlay_generation is not None
                and camera_generation == self._overlay_generation
            )
            return {
                "enabled": self._enabled,
                "correction_enabled": self._correction_enabled,
                "available": bool(description.get("available")),
                "loaded": bool(description.get("loaded")),
                "overlay_available": overlay_available,
                "model_id": description.get("id"),
                "model": description.get("model"),
                "device": description.get("device", "cpu"),
                "input_size": description.get("input_size"),
                "threshold": description.get("threshold"),
                "outputs": description.get("outputs"),
                "stage": description.get("stage"),
                "threshold_calibrated": description.get("threshold_calibrated"),
                "model_load_ms": self._rounded_metric(
                    description.get("model_load_ms")
                ),
                "warmup_ms": self._rounded_metric(description.get("warmup_ms")),
                "preprocessing_ms": (
                    round(result.preprocessing_ms, 2) if result is not None else None
                ),
                "inference_ms": (
                    round(result.inference_ms, 2) if result is not None else None
                ),
                "postprocessing_ms": (
                    round(result.postprocessing_ms, 2) if result is not None else None
                ),
                "correction_ms": (
                    round(result.correction_ms, 2)
                    if result is not None and result.correction_ms is not None
                    else None
                ),
                "tracks": (
                    result.correction.track_count
                    if result is not None and result.correction is not None
                    else 0
                ),
                "lanes": self._serialize_lanes(result),
                "overlay_ms": (
                    round(result.overlay_ms, 2) if result is not None else None
                ),
                "processing_ms": (
                    round(result.processing_ms, 2) if result is not None else None
                ),
                "fps": round(self._fps, 2) if self._fps is not None else None,
                "last_result_age_ms": (
                    round(max(0.0, now - result.completed_monotonic) * 1000.0, 1)
                    if result is not None
                    else None
                ),
                "source_sequence": result.source_sequence if result is not None else None,
                "camera_generation": (
                    result.camera_generation if result is not None else None
                ),
                "state": self._state,
                "error": self._error,
                "model_error": description.get("error"),
                "dropped_stale_results": self._dropped_stale_results,
            }

    def latest_result(self) -> LaneDetectionResult | None:
        with self._condition:
            return self._last_result

    def wait_for_overlay_jpeg(
        self,
        *,
        after_sequence: int,
        timeout_seconds: float = 1.0,
    ) -> tuple[int, bytes] | None:
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must be non-negative")
        camera_generation = self._camera.status().get("generation")
        with self._condition:
            if (
                self._overlay_generation is not None
                and self._overlay_generation != camera_generation
            ):
                self._clear_output_locked(clear_result=False)
            self._condition.wait_for(
                lambda: (
                    self._closed
                    or not self._enabled
                    or (
                        self._latest_overlay_jpeg is not None
                        and self._overlay_sequence > after_sequence
                    )
                ),
                timeout=timeout_seconds,
            )
            if (
                self._latest_overlay_jpeg is None
                or self._overlay_sequence <= after_sequence
            ):
                return None
            return self._overlay_sequence, self._latest_overlay_jpeg

    def iter_mjpeg(self) -> Iterator[bytes]:
        last_sequence = -1
        while True:
            with self._condition:
                if self._closed:
                    break
            available = self.wait_for_overlay_jpeg(
                after_sequence=last_sequence,
                timeout_seconds=1.0,
            )
            if available is None:
                with self._condition:
                    if self._closed:
                        break
                self._stop_event.wait(0.1)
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

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._enabled = False
            self._state = "disabled"
            self._stop_event.set()
            thread = self._thread
            self._condition.notify_all()
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout=self._thread_join_timeout_seconds)
        if thread is not None and thread.is_alive():
            logger.warning("Lane detection worker did not stop before timeout")
        try:
            self._detector.close()
        except Exception:
            logger.exception("Lane detector close failed")
        self._reset_corrector()
        with self._condition:
            self._clear_output_locked(clear_result=True)
            self._condition.notify_all()

    def _worker(self) -> None:
        last_sequence: int | None = None
        while not self._stop_event.is_set():
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed
                    or (self._enabled and not self._load_blocked),
                )
                if self._closed:
                    return
                if not self._enabled or self._load_blocked:
                    continue
                self._state = "loading"
                self._error = None

            try:
                self._detector.ensure_loaded()
            except LaneModelMissingError as exc:
                self._block_load("model_missing", str(exc))
                continue
            except (LaneContractError, LaneDetectorError) as exc:
                self._block_load("error", str(exc))
                continue
            except Exception as exc:
                logger.exception("Unexpected lane model load failure")
                self._block_load("error", f"Unexpected lane model load failure: {exc}")
                continue

            while not self._stop_event.is_set():
                with self._condition:
                    if not self._enabled or self._closed:
                        break
                frame = self._camera.wait_for_frame(
                    after_sequence=last_sequence,
                    timeout_seconds=self._frame_wait_timeout_seconds,
                    copy=False,
                )
                if self._stop_event.is_set():
                    return
                with self._condition:
                    if not self._enabled or self._closed:
                        break
                if frame is None:
                    with self._condition:
                        if self._enabled:
                            self._state = "no_camera"
                            self._clear_output_locked(clear_result=False)
                    continue

                last_sequence = frame.sequence
                with self._condition:
                    self._last_processed_sequence = frame.sequence
                    correction_enabled = self._correction_enabled
                    settings_revision = self._settings_revision
                processing_started = time.perf_counter()
                try:
                    prediction = self._detector.detect(frame.frame)
                    correction: LaneCorrectionResult | None = None
                    correction_ms: float | None = None
                    if correction_enabled:
                        if self._corrector is None:
                            raise RuntimeError("Lane correction is unavailable")
                        correction_started = time.perf_counter()
                        height, width = frame.frame.shape[:2]
                        correction = self._corrector.process(
                            LaneObservation(
                                mask=prediction.mask,
                                lane_probability=prediction.lane_probability,
                                color_map=prediction.color_map,
                                color_confidence=prediction.color_confidence,
                                color_classes=prediction.color_classes,
                                type_map=prediction.type_map,
                                type_confidence=prediction.type_confidence,
                                type_classes=prediction.type_classes,
                            ),
                            LaneFrameMetadata(
                                source_sequence=frame.sequence,
                                camera_generation=frame.generation,
                                captured_monotonic=frame.captured_monotonic,
                                width=int(width),
                                height=int(height),
                            ),
                        )
                        correction_ms = (
                            time.perf_counter() - correction_started
                        ) * 1000.0
                    overlay_started = time.perf_counter()
                    if correction is None:
                        overlay = self._renderer.render(frame.frame, prediction.mask)
                    else:
                        overlay = self._renderer.render_curves(
                            frame.frame,
                            [curve.points for curve in correction.curves],
                        )
                    jpeg = self._jpeg_encoder(overlay)
                    overlay_ms = (time.perf_counter() - overlay_started) * 1000.0
                except Exception as exc:
                    logger.exception(
                        "Lane frame processing failed: generation=%d sequence=%d",
                        frame.generation,
                        frame.sequence,
                    )
                    with self._condition:
                        if self._enabled:
                            self._state = "error"
                            self._error = str(exc)
                            self._clear_output_locked(clear_result=False)
                            self._condition.notify_all()
                    continue

                completed = time.monotonic()
                processing_ms = (time.perf_counter() - processing_started) * 1000.0
                current = self._camera.get_latest_frame(copy=False)
                if current is None or current.generation != frame.generation:
                    with self._condition:
                        self._dropped_stale_results += 1
                        self._clear_output_locked(clear_result=False)
                        self._state = "no_camera" if current is None else "running"
                        self._condition.notify_all()
                    continue

                height, width = frame.frame.shape[:2]
                result = LaneDetectionResult(
                    source_sequence=frame.sequence,
                    camera_generation=frame.generation,
                    captured_at=frame.captured_at,
                    captured_monotonic=frame.captured_monotonic,
                    completed_monotonic=completed,
                    original_width=int(width),
                    original_height=int(height),
                    mask=prediction.mask,
                    correction=correction,
                    inference_ms=prediction.inference_ms,
                    preprocessing_ms=prediction.preprocessing_ms,
                    postprocessing_ms=prediction.postprocessing_ms,
                    correction_ms=correction_ms,
                    overlay_ms=overlay_ms,
                    processing_ms=processing_ms,
                    prediction=prediction,
                )
                with self._condition:
                    if (
                        not self._enabled
                        or self._closed
                        or settings_revision != self._settings_revision
                    ):
                        continue
                    current_generation = self._camera.status().get("generation")
                    if current_generation != frame.generation:
                        self._dropped_stale_results += 1
                        self._clear_output_locked(clear_result=False)
                        self._condition.notify_all()
                        continue
                    previous = self._last_result
                    if previous is not None and previous.camera_generation != frame.generation:
                        self._completion_times.clear()
                    self._last_result = result
                    self._latest_overlay_jpeg = jpeg
                    self._overlay_sequence += 1
                    self._overlay_generation = frame.generation
                    self._completion_times.append(completed)
                    if len(self._completion_times) >= 2:
                        elapsed = self._completion_times[-1] - self._completion_times[0]
                        if elapsed > 0:
                            self._fps = (len(self._completion_times) - 1) / elapsed
                    self._state = "running"
                    self._error = None
                    self._condition.notify_all()

    def _block_load(self, state: str, error: str) -> None:
        with self._condition:
            if not self._enabled:
                return
            self._state = state
            self._error = error
            self._load_blocked = True
            self._clear_output_locked(clear_result=True)
            self._condition.notify_all()

    def _clear_output_locked(self, *, clear_result: bool) -> None:
        self._latest_overlay_jpeg = None
        self._overlay_generation = None
        if clear_result:
            self._last_result = None

    def _unload_detector(self) -> None:
        unload = getattr(self._detector, "unload", None)
        if not callable(unload):
            return
        try:
            unload()
        except Exception:
            logger.exception("Lane detector unload failed")

    def _reset_corrector(self) -> None:
        if self._corrector is None:
            return
        try:
            self._corrector.reset()
        except Exception:
            logger.exception("Lane corrector reset failed")

    @staticmethod
    def _rounded_metric(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return round(float(value), 2)

    def _describe_detector(self) -> dict[str, Any]:
        describe = getattr(self._detector, "describe", None)
        if callable(describe):
            try:
                description = describe()
                if isinstance(description, dict):
                    return description
            except Exception as exc:
                logger.debug("Unable to inspect lane detector", exc_info=True)
                return {
                    "id": None,
                    "model": None,
                    "device": "cpu",
                    "available": False,
                    "input_size": None,
                    "threshold": None,
                    "error": str(exc),
                }
        return {
            "id": None,
            "model": None,
            "device": "cpu",
            "available": True,
            "input_size": None,
            "threshold": None,
            "error": None,
        }

    @staticmethod
    def _serialize_lanes(result: LaneDetectionResult | None) -> list[dict[str, Any]]:
        if result is None or result.correction is None:
            return []
        return [
            {
                "id": curve.track_id,
                "geometry": {
                    "points": curve.points.tolist(),
                    "coefficients": list(curve.coefficients),
                },
                "confidence": round(curve.confidence, 4),
                "age": curve.age,
                "matched_frames": curve.matched_frames,
                "missed_frames": curve.missed_frames,
                "color": curve.color,
                "color_confidence": (
                    round(curve.color_confidence, 4)
                    if curve.color_confidence is not None
                    else None
                ),
                "type": curve.lane_type,
                "type_confidence": (
                    round(curve.type_confidence, 4)
                    if curve.type_confidence is not None
                    else None
                ),
            }
            for curve in result.correction.curves
        ]

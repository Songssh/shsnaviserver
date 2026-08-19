from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from shsnavi_server.app import create_app
from shsnavi_server.config import (
    AndroidSettings,
    CaptureSettings,
    DebugSettings,
    LaneDetectionSettings,
    LoggingSettings,
    ModelRegistrySettings,
    ProtocolSettings,
    ServerSettings,
    Settings,
)
from shsnavi_server.model_registry import ModelRegistry
from shsnavi_server.perception import (
    LaneContractError,
    LaneDetector,
    LaneModelMissingError,
    LaneOverlayRenderer,
    LanePrediction,
)
from shsnavi_server.services import CameraFrame, LaneDetectionService


def wait_until(predicate: Any, *, message: str, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(message)


class FakeCameraSource:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._frame: CameraFrame | None = None
        self._sequence = 0
        self._generation = 1
        self._opened = False
        self._closed = False

    def publish(self, value: int, *, size: tuple[int, int] = (6, 8)) -> CameraFrame:
        height, width = size
        now_wall = time.time()
        now_mono = time.monotonic()
        with self._condition:
            self._opened = True
            self._sequence += 1
            self._frame = CameraFrame(
                frame=np.full((height, width, 3), value, dtype=np.uint8),
                sequence=self._sequence,
                generation=self._generation,
                captured_at=now_wall,
                captured_monotonic=now_mono,
            )
            self._condition.notify_all()
            return self._frame

    def reconfigure(self) -> None:
        with self._condition:
            self._generation += 1
            self._frame = None
            self._condition.notify_all()

    def stop(self) -> None:
        with self._condition:
            self._generation += 1
            self._opened = False
            self._frame = None
            self._condition.notify_all()

    def wait_for_frame(
        self,
        *,
        after_sequence: int | None,
        timeout_seconds: float,
        copy: bool = False,
    ) -> CameraFrame | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self._closed
                or (
                    self._frame is not None
                    and (after_sequence is None or self._frame.sequence > after_sequence)
                ),
                timeout=timeout_seconds,
            )
            frame = self._frame
            if frame is None or (
                after_sequence is not None and frame.sequence <= after_sequence
            ):
                return None
            array = frame.frame.copy() if copy else frame.frame
            return CameraFrame(
                frame=array,
                sequence=frame.sequence,
                generation=frame.generation,
                captured_at=frame.captured_at,
                captured_monotonic=frame.captured_monotonic,
            )

    def get_latest_frame(self, *, copy: bool = True) -> CameraFrame | None:
        return self.wait_for_frame(
            after_sequence=None,
            timeout_seconds=0,
            copy=copy,
        )

    def status(self) -> dict[str, Any]:
        with self._condition:
            return {
                "opened": self._opened,
                "generation": self._generation,
                "frame_sequence": self._sequence,
            }

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._opened = False
            self._frame = None
            self._condition.notify_all()


class FakeLaneDetector:
    def __init__(self, *, load_error: Exception | None = None) -> None:
        self.load_error = load_error
        self.load_calls = 0
        self.detected_values: list[int] = []
        self.errors: set[int] = set()
        self.blocks: dict[int, tuple[threading.Event, threading.Event]] = {}
        self.closed = False
        self._lock = threading.Lock()

    def ensure_loaded(self) -> None:
        self.load_calls += 1
        if self.load_error is not None:
            raise self.load_error

    def detect(self, frame_bgr: np.ndarray) -> LanePrediction:
        value = int(frame_bgr[0, 0, 0])
        with self._lock:
            self.detected_values.append(value)
        block = self.blocks.get(value)
        if block is not None:
            block[0].set()
            if not block[1].wait(2):
                raise RuntimeError("test detector release timed out")
        if value in self.errors:
            raise RuntimeError(f"simulated detector failure {value}")
        mask = np.zeros(frame_bgr.shape[:2], dtype=np.bool_)
        mask[:, frame_bgr.shape[1] // 2] = True
        return LanePrediction(mask=mask, inference_ms=1.25)

    def describe(self) -> dict[str, Any]:
        missing = isinstance(self.load_error, LaneModelMissingError)
        return {
            "id": "shslane_tiny_v0",
            "model": "SHSLane-Tiny v0",
            "device": "cpu",
            "available": not missing,
            "loaded": self.load_calls > 0 and self.load_error is None,
            "input_size": [8, 6],
            "threshold": 0.5,
            "error": str(self.load_error) if missing else None,
        }

    def close(self) -> None:
        self.closed = True


class RecordingEncoder:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, frame: np.ndarray) -> bytes:
        self.calls += 1
        return b"\xff\xd8lane-overlay\xff\xd9"


def make_service(
    camera: FakeCameraSource,
    detector: FakeLaneDetector,
    *,
    enabled: bool = True,
    encoder: RecordingEncoder | None = None,
) -> LaneDetectionService:
    return LaneDetectionService(
        camera=camera,
        detector=detector,
        renderer=LaneOverlayRenderer(opacity=0.5),
        enabled=enabled,
        jpeg_encoder=encoder or RecordingEncoder(),
        frame_wait_timeout_seconds=0.02,
        thread_join_timeout_seconds=0.5,
    )


def test_overlay_preserves_source_and_changes_only_mask_pixels() -> None:
    frame = np.full((3, 4, 3), 100, dtype=np.uint8)
    original = frame.copy()
    mask = np.zeros((3, 4), dtype=np.bool_)
    mask[1, 2] = True

    output = LaneOverlayRenderer(color_bgr=(0, 200, 0), opacity=0.5).render(
        frame, mask
    )

    assert output.shape == frame.shape
    assert np.array_equal(frame, original)
    assert np.array_equal(output[~mask], original[~mask])
    assert output[1, 2].tolist() == [50, 150, 50]


def test_service_is_latest_only_and_enable_disable_controls_inference() -> None:
    camera = FakeCameraSource()
    detector = FakeLaneDetector()
    first_started = threading.Event()
    first_release = threading.Event()
    detector.blocks[100] = (first_started, first_release)
    encoder = RecordingEncoder()
    service = make_service(camera, detector, enabled=False, encoder=encoder)
    service.start()
    try:
        camera.publish(90)
        time.sleep(0.06)
        assert detector.detected_values == []

        camera.stop()
        service.set_enabled(True)
        camera.publish(100)
        assert first_started.wait(1)
        camera.publish(101)
        camera.publish(102)
        latest = camera.publish(103)
        first_release.set()

        wait_until(
            lambda: detector.detected_values[:2] == [100, 103],
            message="worker did not skip directly to the latest frame",
        )
        wait_until(
            lambda: service.latest_result() is not None
            and service.latest_result().source_sequence == latest.sequence,
            message="latest result was not published",
        )
        time.sleep(0.05)
        assert detector.detected_values == [100, 103]
        assert encoder.calls == 2

        service.set_enabled(False)
        camera.publish(104)
        time.sleep(0.06)
        assert detector.detected_values == [100, 103]
        assert service.status()["state"] == "disabled"
        assert service.status()["overlay_available"] is False
    finally:
        service.close()
    assert detector.closed is True


def test_service_drops_result_from_previous_camera_generation() -> None:
    camera = FakeCameraSource()
    detector = FakeLaneDetector()
    first_started = threading.Event()
    first_release = threading.Event()
    second_started = threading.Event()
    second_release = threading.Event()
    detector.blocks[10] = (first_started, first_release)
    detector.blocks[20] = (second_started, second_release)
    service = make_service(camera, detector)
    service.start()
    try:
        first = camera.publish(10)
        assert first_started.wait(1)
        camera.reconfigure()
        second = camera.publish(20)
        assert first.generation != second.generation
        first_release.set()

        wait_until(
            lambda: service.status()["dropped_stale_results"] == 1,
            message="stale generation result was not dropped",
        )
        assert second_started.wait(1)
        assert service.latest_result() is None
        assert service.status()["overlay_available"] is False

        second_release.set()
        wait_until(
            lambda: service.latest_result() is not None
            and service.latest_result().camera_generation == second.generation,
            message="new generation result was not published",
        )
    finally:
        first_release.set()
        second_release.set()
        service.close()


def test_service_reports_no_camera_and_recovers_after_detector_exception() -> None:
    camera = FakeCameraSource()
    detector = FakeLaneDetector()
    detector.errors.add(30)
    service = make_service(camera, detector)
    service.start()
    try:
        wait_until(
            lambda: service.status()["state"] == "no_camera",
            message="no-camera state was not reported",
        )
        camera.publish(30)
        wait_until(
            lambda: service.status()["state"] == "error",
            message="detector error was not recorded",
        )
        camera.publish(31)
        wait_until(
            lambda: service.status()["state"] == "running",
            message="worker did not recover on a later frame",
        )
        assert service.status()["error"] is None

        camera.stop()
        wait_until(
            lambda: service.status()["state"] == "no_camera",
            message="camera stop did not clear the overlay",
        )
        assert service.status()["overlay_available"] is False
    finally:
        service.close()


def test_model_missing_blocks_without_killing_service_and_retries_on_toggle() -> None:
    camera = FakeCameraSource()
    detector = FakeLaneDetector(
        load_error=LaneModelMissingError("shslane_tiny_v0.pt is missing")
    )
    service = make_service(camera, detector)
    service.start()
    try:
        wait_until(
            lambda: service.status()["state"] == "model_missing",
            message="model-missing state was not reported",
        )
        first_load_calls = detector.load_calls
        time.sleep(0.06)
        assert detector.load_calls == first_load_calls

        service.set_enabled(False)
        detector.load_error = None
        service.set_enabled(True)
        camera.publish(40)
        wait_until(
            lambda: service.status()["state"] == "running",
            message="explicit disable/enable did not retry model loading",
        )
    finally:
        service.close()


def test_overlay_jpeg_is_encoded_once_and_shared_by_mjpeg_clients() -> None:
    camera = FakeCameraSource()
    detector = FakeLaneDetector()
    encoder = RecordingEncoder()
    service = make_service(camera, detector, encoder=encoder)
    service.start()
    try:
        camera.publish(50)
        wait_until(
            lambda: service.status()["overlay_available"],
            message="overlay cache was not published",
        )
        first = next(service.iter_mjpeg())
        second = next(service.iter_mjpeg())
        assert first.startswith(b"--frame\r\nContent-Type: image/jpeg")
        assert b"lane-overlay" in first
        assert second == first
        assert encoder.calls == 1
    finally:
        service.close()


def deployment_contract(**overrides: Any) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "model": "SHSLane-Tiny v0",
        "runtime": "torchscript",
        "input_width": 2,
        "input_height": 2,
        "input_channels": 3,
        "input_color": "RGB",
        "input_dtype": "float32",
        "input_layout": "NCHW",
        "input_range": [0.0, 1.0],
        "normalization": {"type": "none"},
        "resize_mode": "resize",
        "output_type": "probability",
        "activation": "none",
        "output_path": [],
        "output_layout": "NCHW",
        "output_channel": 0,
        "output_width": 2,
        "output_height": 2,
        "threshold": 0.5,
    }
    contract.update(overrides)
    return contract


def create_lane_artifact(root: Path, *, include_deployment: bool = True) -> Path:
    model_dir = root / "lane" / "shslane_tiny_v0"
    model_dir.mkdir(parents=True)
    (model_dir / "model.json").write_text(
        json.dumps(
            {
                "id": "shslane_tiny_v0",
                "name": "SHSLane-Tiny v0",
                "type": "lane",
                "version": "v0",
                "runtime": "torchscript",
                "entrypoint": "shslane_tiny_v0.pt",
                "description": "test lane artifact",
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "shslane_tiny_v0.pt").write_bytes(b"test placeholder")
    if include_deployment:
        (model_dir / "deployment.json").write_text(
            json.dumps(deployment_contract()), encoding="utf-8"
        )
    return model_dir


def test_detector_uses_strict_contract_and_loads_runtime_once(tmp_path: Path) -> None:
    model_root = tmp_path / "model_data"
    model_dir = create_lane_artifact(model_root)
    loaded: list[tuple[Path, str]] = []
    inputs: list[np.ndarray] = []

    def loader(path: Path, device: str) -> object:
        loaded.append((path, device))
        return object()

    def runner(_model: object, input_array: np.ndarray) -> np.ndarray:
        inputs.append(input_array.copy())
        return np.asarray([[[[0.0, 1.0], [1.0, 0.0]]]], dtype=np.float32)

    detector = LaneDetector(
        model_registry=ModelRegistry(root_directory=model_root),
        model_id="shslane_tiny_v0",
        runtime_loader=loader,
        runtime_runner=runner,
    )
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[:, :] = [10, 20, 30]

    first = detector.detect(frame)
    second = detector.detect(frame)

    assert loaded == [(model_dir / "shslane_tiny_v0.pt", "cpu")]
    assert len(inputs) == 2
    assert inputs[0].shape == (1, 3, 2, 2)
    assert inputs[0][0, :, 0, 0] == pytest.approx(
        np.asarray([30, 20, 10], dtype=np.float32) / 255.0
    )
    assert first.mask.shape == frame.shape[:2]
    assert first.mask.dtype == np.bool_
    assert first.mask[0, 0] == np.bool_(False)
    assert first.mask[0, -1] == np.bool_(True)
    assert np.array_equal(first.mask, second.mask)


def test_detector_rejects_missing_or_mismatched_deployment_contract(
    tmp_path: Path,
) -> None:
    model_root = tmp_path / "model_data"
    model_dir = create_lane_artifact(model_root, include_deployment=False)
    detector = LaneDetector(
        model_registry=ModelRegistry(root_directory=model_root),
        model_id="shslane_tiny_v0",
        runtime_loader=lambda _path, _device: object(),
        runtime_runner=lambda _model, _input: np.zeros((1, 1, 2, 2)),
    )
    assert detector.describe()["available"] is False
    with pytest.raises(LaneModelMissingError, match="deployment.json"):
        detector.ensure_loaded()

    (model_dir / "deployment.json").write_text(
        json.dumps(deployment_contract(output_layout="HW")), encoding="utf-8"
    )
    with pytest.raises(LaneContractError, match="output_channel"):
        detector.ensure_loaded()


def app_settings(root: Path) -> Settings:
    return Settings(
        project_root=root,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(),
        debug=DebugSettings(memory_event_limit=100),
        logging=LoggingSettings(directory=root / "logs", max_file_mb=1, backup_count=1),
        capture=CaptureSettings(directory=root / "captures"),
        models=ModelRegistrySettings(directory=root / "model_data"),
        lane_detection=LaneDetectionSettings(enabled=False),
    )


def test_lane_api_ui_and_fake_detector_end_to_end(tmp_path: Path) -> None:
    camera = FakeCameraSource()
    detector = FakeLaneDetector()
    encoder = RecordingEncoder()
    service = make_service(camera, detector, enabled=False, encoder=encoder)
    application = create_app(
        app_settings(tmp_path),
        camera_manager=camera,  # type: ignore[arg-type]
        lane_detection_service=service,
    )

    with TestClient(application) as client:
        status = client.get("/api/perception/lane/status")
        assert status.status_code == 200
        assert status.json()["enabled"] is False
        disabled_stream = client.get("/api/perception/lane/stream")
        assert disabled_stream.status_code == 409
        assert disabled_stream.json()["detail"]["code"] == "lane_detection_disabled"

        view = client.get("/camera/view")
        script = client.get("/static/camera-view.js")
        assert 'id="lane-detection-enabled"' in view.text
        assert 'id="lane-overlay-enabled"' in view.text
        assert 'data-lane-stream-src="/api/perception/lane/stream"' in view.text
        assert "shsnavi.cameraView.laneOverlay" in script.text
        assert "/api/perception/lane/settings" in script.text

        enabled = client.put(
            "/api/perception/lane/settings", json={"enabled": True}
        )
        assert enabled.status_code == 200
        camera.publish(60)
        wait_until(
            lambda: service.status()["overlay_available"],
            message="API pipeline did not produce an overlay",
        )

        with ThreadPoolExecutor(max_workers=1) as executor:
            response_future = executor.submit(
                client.get, "/api/perception/lane/stream"
            )
            time.sleep(0.05)
            service.close()
            response = response_future.result(timeout=2)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(
            "multipart/x-mixed-replace; boundary=frame"
        )
        assert b"lane-overlay" in response.content
        assert encoder.calls == 1

    paths = application.openapi()["paths"]
    assert "/api/perception/lane/status" in paths
    assert "/api/perception/lane/settings" in paths
    assert "/api/perception/lane/stream" in paths


def test_lane_api_reports_model_missing_without_breaking_camera(tmp_path: Path) -> None:
    camera = FakeCameraSource()
    detector = FakeLaneDetector(load_error=LaneModelMissingError("model file missing"))
    service = make_service(camera, detector, enabled=True)
    application = create_app(
        app_settings(tmp_path),
        camera_manager=camera,  # type: ignore[arg-type]
        lane_detection_service=service,
    )

    with TestClient(application) as client:
        wait_until(
            lambda: service.status()["state"] == "model_missing",
            message="model missing state was not reached",
        )
        status = client.get("/api/perception/lane/status").json()
        assert status["available"] is False
        assert status["state"] == "model_missing"
        unavailable = client.get("/api/perception/lane/stream")
        assert unavailable.status_code == 503
        assert unavailable.json()["detail"]["code"] == "lane_overlay_unavailable"
        assert client.get("/api/camera/status").status_code == 200

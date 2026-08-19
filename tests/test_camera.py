from __future__ import annotations

import shutil
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shsnavi_server.app import create_app
from shsnavi_server.config import (
    AndroidSettings,
    CaptureSettings,
    DebugSettings,
    LoggingSettings,
    ProtocolSettings,
    ServerSettings,
    Settings,
)
from shsnavi_server.services.camera import (
    CameraBackend,
    CameraManager,
    CameraReconfigureError,
)


TEST_RUN_ROOT = Path(__file__).resolve().parent / "runtime" / uuid.uuid4().hex
MOCK_BACKEND = CameraBackend(key="mock", code=1234, name="Mock Backend")


@dataclass(slots=True)
class FakeFrame:
    number: int
    width: int = 1280
    height: int = 720

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, 3)

    def copy(self) -> FakeFrame:
        return FakeFrame(number=self.number, width=self.width, height=self.height)


class FakeVideoCapture:
    def __init__(
        self,
        *,
        index: int,
        opened: bool,
        fail_reads: threading.Event,
        adjusted_values: dict[tuple[int, float], float],
        fail_on_set: bool,
    ) -> None:
        self.index = index
        self._opened = opened
        self._fail_reads = fail_reads
        self._frame_number = 0
        self._lock = threading.Lock()
        self._properties = {3: 1280.0, 4: 720.0, 5: 30.0}
        self._adjusted_values = adjusted_values
        self._fail_on_set = fail_on_set
        self.set_calls: list[tuple[int, float]] = []
        self.release_count = 0

    def isOpened(self) -> bool:
        with self._lock:
            return self._opened

    def read(self) -> tuple[bool, FakeFrame | None]:
        time.sleep(0.004)
        with self._lock:
            if not self._opened or self._fail_reads.is_set():
                return False, None
            self._frame_number += 1
            return True, FakeFrame(
                number=self._frame_number,
                width=int(self._properties[3]),
                height=int(self._properties[4]),
            )

    def get(self, property_id: int) -> float:
        with self._lock:
            return self._properties.get(property_id, 0.0)

    def set(self, property_id: int, value: float) -> bool:
        with self._lock:
            if self._fail_on_set:
                raise RuntimeError("simulated settings failure")
            self.set_calls.append((property_id, value))
            self._properties[property_id] = self._adjusted_values.get(
                (property_id, value),
                value,
            )
            return True

    def release(self) -> None:
        with self._lock:
            self.release_count += 1
            self._opened = False


class FakeCaptureFactory:
    def __init__(self, available_indices: set[int]) -> None:
        self.available_indices = available_indices
        self.created: list[FakeVideoCapture] = []
        self.fail_reads = {
            index: threading.Event() for index in available_indices
        }
        self.adjusted_values: dict[tuple[int, float], float] = {}
        self.fail_next_configure = False

    def __call__(self, index: int, backend: int) -> FakeVideoCapture:
        assert backend == MOCK_BACKEND.code
        capture = FakeVideoCapture(
            index=index,
            opened=index in self.available_indices,
            fail_reads=self.fail_reads.setdefault(index, threading.Event()),
            adjusted_values=self.adjusted_values,
            fail_on_set=self.fail_next_configure,
        )
        self.fail_next_configure = False
        self.created.append(capture)
        return capture

    def latest_open_capture(self, index: int) -> FakeVideoCapture:
        return next(
            capture
            for capture in reversed(self.created)
            if capture.index == index and capture.isOpened()
        )


def encode_fake_jpeg(frame: FakeFrame) -> bytes:
    return b"\xff\xd8fake-jpeg-" + str(frame.number).encode("ascii") + b"\xff\xd9"


def make_manager(
    factory: FakeCaptureFactory,
    *,
    read_failure_threshold: int = 3,
) -> CameraManager:
    return CameraManager(
        capture_factory=factory,
        jpeg_encoder=encode_fake_jpeg,
        backends=(MOCK_BACKEND,),
        max_device_index=3,
        probe_read_attempts=1,
        read_failure_threshold=read_failure_threshold,
        thread_join_timeout_seconds=0.5,
    )


def wait_for_frame(manager: CameraManager) -> None:
    for _ in range(100):
        if manager.get_latest_frame() is not None:
            return
        time.sleep(0.01)
    raise AssertionError("Camera manager did not publish a frame")


def wait_for_error(manager: CameraManager) -> str:
    for _ in range(100):
        error = manager.status()["last_error"]
        if error:
            return str(error)
        time.sleep(0.01)
    raise AssertionError("Camera manager did not report a read error")


def wait_for_measured_fps(manager: CameraManager) -> float:
    for _ in range(100):
        measured_fps = manager.status()["measured_fps"]
        if measured_fps is not None:
            return float(measured_fps)
        time.sleep(0.01)
    raise AssertionError("Camera manager did not measure capture FPS")


@pytest.fixture
def camera_settings(request: pytest.FixtureRequest) -> Iterator[Settings]:
    runtime_path = TEST_RUN_ROOT / request.node.name
    runtime_path.mkdir(parents=True, exist_ok=True)
    yield Settings(
        project_root=runtime_path,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(
            heartbeat_healthy_seconds=10,
            heartbeat_stale_seconds=30,
        ),
        debug=DebugSettings(memory_event_limit=1000),
        logging=LoggingSettings(
            directory=runtime_path / "logs",
            max_file_mb=1,
            backup_count=1,
        ),
        capture=CaptureSettings(directory=runtime_path / "captures"),
    )
    shutil.rmtree(runtime_path, ignore_errors=True)


def test_device_enumeration_only_returns_frame_producing_devices() -> None:
    factory = FakeCaptureFactory({0, 2})
    manager = make_manager(factory)

    devices = manager.devices(refresh=True)

    assert devices == [
        {
            "id": "mock:0",
            "name": "Camera 0",
            "index": 0,
            "backend": "mock",
            "backend_name": "Mock Backend",
        },
        {
            "id": "mock:2",
            "name": "Camera 2",
            "index": 2,
            "backend": "mock",
            "backend_name": "Mock Backend",
        },
    ]
    assert len(factory.created) == 3
    assert all(capture.release_count == 1 for capture in factory.created)


def test_select_switch_stop_and_status_release_each_persistent_capture() -> None:
    factory = FakeCaptureFactory({0, 1})
    manager = make_manager(factory)
    manager.devices(refresh=True)

    first_status = manager.select("mock:0")
    first_capture = factory.latest_open_capture(0)
    wait_for_frame(manager)

    assert first_status["opened"] is True
    assert first_status["selected_device"]["id"] == "mock:0"
    live_status = manager.status()
    assert live_status["width"] == 1280
    assert live_status["height"] == 720
    assert live_status["reported_fps"] == 30.0
    assert live_status["last_frame_at"] is not None
    assert live_status["last_frame_age_seconds"] is not None

    switched = manager.select("mock:1")
    second_capture = factory.latest_open_capture(1)

    assert first_capture.release_count == 1
    assert switched["opened"] is True
    assert switched["selected_device"]["id"] == "mock:1"

    stopped = manager.stop()

    assert second_capture.release_count == 1
    assert stopped["opened"] is False
    assert stopped["selected_device"]["id"] == "mock:1"
    assert stopped["width"] is None
    assert manager.get_latest_frame() is None


def test_runtime_settings_reopen_camera_and_report_driver_adjustment() -> None:
    factory = FakeCaptureFactory({0})
    factory.adjusted_values[(5, 60.0)] = 30.0
    manager = make_manager(factory)
    manager.devices(refresh=True)
    manager.select("mock:0")
    wait_for_frame(manager)
    original_capture = factory.latest_open_capture(0)

    settings = manager.update_settings(width=1920, height=1080, fps=60)
    configured_capture = factory.latest_open_capture(0)
    wait_for_frame(manager)

    assert original_capture.release_count == 1
    assert configured_capture is not original_capture
    assert configured_capture.set_calls == [
        (3, 1920.0),
        (4, 1080.0),
        (5, 60.0),
    ]
    assert settings == {
        "requested": {"width": 1920, "height": 1080, "fps": 60.0},
        "actual": {"width": 1920, "height": 1080, "fps": 30.0},
    }
    assert manager.status()["settings"] == settings
    assert wait_for_measured_fps(manager) > 0
    frame = manager.get_latest_frame()
    assert frame is not None
    assert frame.frame.shape[:2] == (1080, 1920)
    manager.close()


def test_runtime_settings_failure_rolls_back_and_keeps_stream_alive() -> None:
    factory = FakeCaptureFactory({0})
    manager = make_manager(factory)
    manager.devices(refresh=True)
    manager.select("mock:0")
    wait_for_frame(manager)
    original_settings = manager.get_settings()
    original_capture = factory.latest_open_capture(0)
    factory.fail_next_configure = True

    with pytest.raises(CameraReconfigureError, match="Previous settings were restored"):
        manager.update_settings(width=1920, height=1080, fps=60)

    wait_for_frame(manager)
    failed_capture = factory.created[-2]
    rollback_capture = factory.latest_open_capture(0)
    assert original_capture.release_count == 1
    assert failed_capture.release_count == 1
    assert rollback_capture is factory.created[-1]
    assert manager.status()["opened"] is True
    assert manager.status()["last_error"] is None
    assert manager.get_settings() == original_settings
    chunk = next(manager.iter_mjpeg())
    assert b"fake-jpeg" in chunk
    manager.close()


def test_repeated_mjpeg_consumers_share_cached_jpeg_and_one_capture() -> None:
    factory = FakeCaptureFactory({0})
    manager = make_manager(factory)
    manager.devices(refresh=True)
    manager.select("mock:0")
    wait_for_frame(manager)
    created_before_clients = len(factory.created)

    first_client = manager.iter_mjpeg()
    second_client = manager.iter_mjpeg()
    first_chunk = next(first_client)
    second_chunk = next(second_client)

    assert first_chunk.startswith(b"--frame\r\nContent-Type: image/jpeg")
    assert b"fake-jpeg" in first_chunk
    assert second_chunk.startswith(b"--frame\r\nContent-Type: image/jpeg")
    assert len(factory.created) == created_before_clients
    assert len([capture for capture in factory.created if capture.isOpened()]) == 1
    manager.stop()
    assert next(first_client) == b""
    manager.close()
    with pytest.raises(StopIteration):
        next(first_client)


def test_sustained_capture_read_failure_updates_status() -> None:
    factory = FakeCaptureFactory({0})
    manager = make_manager(factory, read_failure_threshold=2)
    manager.devices(refresh=True)
    manager.select("mock:0")
    wait_for_frame(manager)

    factory.fail_reads[0].set()
    error = wait_for_error(manager)

    assert "read failed repeatedly" in error
    assert manager.status()["opened"] is True
    manager.stop()


def test_raw_frame_wait_api_returns_newest_frame_with_generation_metadata() -> None:
    factory = FakeCaptureFactory({0})
    manager = make_manager(factory)
    manager.devices(refresh=True)
    manager.select("mock:0")

    first = manager.wait_for_frame(
        after_sequence=None,
        timeout_seconds=1.0,
        copy=False,
    )
    assert first is not None
    second = manager.wait_for_frame(
        after_sequence=first.sequence,
        timeout_seconds=1.0,
        copy=True,
    )
    assert second is not None
    assert second.sequence > first.sequence
    assert second.generation == first.generation
    assert second.generation == manager.status()["generation"]
    assert second.captured_monotonic > 0

    manager.update_settings(width=1920, height=1080, fps=30)
    reconfigured = manager.wait_for_frame(
        after_sequence=second.sequence,
        timeout_seconds=1.0,
        copy=False,
    )
    assert reconfigured is not None
    assert reconfigured.generation != first.generation
    manager.close()


def test_camera_api_dashboard_and_shutdown_use_injected_manager(
    camera_settings: Settings,
) -> None:
    factory = FakeCaptureFactory({0, 1})
    manager = make_manager(factory)
    manager.devices(refresh=True)

    with TestClient(create_app(camera_settings, camera_manager=manager)) as client:
        captures_before_views = len(factory.created)
        first_view = client.get("/camera/view")
        second_view = client.get("/camera/view")
        view_script = client.get("/static/camera-view.js")
        view_style = client.get("/static/camera-view.css")

        assert first_view.status_code == 200
        assert second_view.status_code == 200
        assert first_view.headers["cache-control"] == "no-store"
        assert 'data-stream-src="/api/camera/stream"' in first_view.text
        assert 'id="camera-settings-panel"' in first_view.text
        assert 'id="camera-settings-apply"' in first_view.text
        assert 'aria-label="Camera settings"' in first_view.text
        assert 'title="Camera settings"' in first_view.text
        assert '<svg viewBox="0 0 24 24"' in first_view.text
        assert 'id="show-camera-info"' in first_view.text
        assert 'id="show-camera-info" type="checkbox" role="switch">' in first_view.text
        assert 'type="checkbox" role="switch" checked' not in first_view.text
        assert "3840 × 2160" in first_view.text
        assert "/api/camera/status" in view_script.text
        assert "/api/camera/settings" in view_script.text
        assert 'method: "PUT"' in view_script.text
        assert "Applied with camera fallback" not in view_script.text
        assert "Settings applied with camera fallback" in view_script.text
        assert "shsnavi.cameraView.showCameraInfo" in view_script.text
        assert "window.localStorage.getItem" in view_script.text
        assert "window.localStorage.setItem" in view_script.text
        assert "cameraInfo.hidden = !showCameraInfo" in view_script.text
        assert "    return false;\n  }\n\n  function storeCameraInfoPreference" in view_script.text
        assert "preview.dataset.streamSrc" in view_script.text
        assert "object-fit: contain" in view_style.text
        assert ".camera-settings-panel" in view_style.text
        assert ".camera-telemetry[hidden]" in view_style.text
        assert ".display-toggle" in view_style.text
        assert "Camera stopped" in view_script.text
        assert "Waiting for camera frame..." in view_script.text
        assert "Camera error" in view_script.text
        same_origin_assets = first_view.text + view_script.text
        assert "http://" not in same_origin_assets
        assert "https://" not in same_origin_assets
        assert "localhost" not in same_origin_assets
        assert "8765" not in same_origin_assets
        assert "getUserMedia" not in same_origin_assets
        assert len(factory.created) == captures_before_views

        devices = client.get("/api/camera/devices")
        assert devices.status_code == 200
        assert devices.json()["count"] == 2

        opened = client.post(
            "/api/camera/select",
            json={"device_id": "mock:0"},
        )
        assert opened.status_code == 200
        assert opened.json()["opened"] is True
        active_capture = factory.latest_open_capture(0)

        status = client.get("/api/camera/status")
        assert status.status_code == 200
        assert status.json()["selected_device"]["id"] == "mock:0"

        missing = client.post(
            "/api/camera/select",
            json={"device_id": "mock:99"},
        )
        assert missing.status_code == 404
        assert missing.json()["detail"]["code"] == "camera_device_not_found"

        dashboard = client.get("/")
        assert dashboard.status_code == 200
        assert "PC Camera &amp; Live Preview" in dashboard.text
        assert "No camera devices detected" in dashboard.text

        paths = client.get("/openapi.json").json()["paths"]
        assert "/camera/view" not in paths
        assert "/api/camera/devices" in paths
        assert "/api/camera/status" in paths
        assert "/api/camera/settings" in paths
        assert "/api/camera/select" in paths
        assert "/api/camera/stop" in paths
        assert "/api/camera/stream" in paths

    assert active_capture.release_count == 1
    assert manager.status()["opened"] is False


def test_camera_settings_api_get_update_validation_and_driver_fallback(
    camera_settings: Settings,
) -> None:
    factory = FakeCaptureFactory({0})
    factory.adjusted_values[(5, 60.0)] = 30.0
    manager = make_manager(factory)
    manager.devices(refresh=True)

    with TestClient(create_app(camera_settings, camera_manager=manager)) as client:
        empty = client.get("/api/camera/settings")
        assert empty.status_code == 200
        assert empty.json() == {
            "requested": {"width": None, "height": None, "fps": None},
            "actual": {"width": None, "height": None, "fps": None},
        }

        stopped_update = client.put(
            "/api/camera/settings",
            json={"width": 1280, "height": 720, "fps": 30},
        )
        assert stopped_update.status_code == 409
        assert stopped_update.json()["detail"]["code"] == "camera_not_open"

        client.post("/api/camera/select", json={"device_id": "mock:0"})
        original_capture = factory.latest_open_capture(0)
        initial = client.get("/api/camera/settings")
        assert initial.json() == {
            "requested": {"width": 1280, "height": 720, "fps": 30.0},
            "actual": {"width": 1280, "height": 720, "fps": 30.0},
        }

        updated = client.put(
            "/api/camera/settings",
            json={"width": 1920, "height": 1080, "fps": 60},
        )
        assert updated.status_code == 200
        assert updated.json() == {
            "requested": {"width": 1920, "height": 1080, "fps": 60.0},
            "actual": {"width": 1920, "height": 1080, "fps": 30.0},
        }
        assert original_capture.release_count == 1
        active_capture = factory.latest_open_capture(0)

        invalid_payloads = (
            {"width": 0, "height": 720, "fps": 30},
            {"width": 7681, "height": 720, "fps": 30},
            {"width": 1280, "height": 0, "fps": 30},
            {"width": 1280, "height": 4321, "fps": 30},
            {"width": 1280, "height": 720, "fps": 0},
            {"width": 1280, "height": 720, "fps": 241},
        )
        for payload in invalid_payloads:
            assert client.put("/api/camera/settings", json=payload).status_code == 422

        assert factory.latest_open_capture(0) is active_capture
        assert client.get("/api/camera/settings").json() == updated.json()

    assert active_capture.release_count == 1


def test_camera_settings_api_failed_update_returns_rollback_state(
    camera_settings: Settings,
) -> None:
    factory = FakeCaptureFactory({0})
    manager = make_manager(factory)
    manager.devices(refresh=True)

    with TestClient(create_app(camera_settings, camera_manager=manager)) as client:
        client.post("/api/camera/select", json={"device_id": "mock:0"})
        before = client.get("/api/camera/settings").json()
        factory.fail_next_configure = True

        failed = client.put(
            "/api/camera/settings",
            json={"width": 1920, "height": 1080, "fps": 60},
        )

        assert failed.status_code == 503
        detail = failed.json()["detail"]
        assert detail["code"] == "camera_settings_update_failed"
        assert "Previous settings were restored" in detail["message"]
        assert detail["settings"] == before
        wait_for_frame(manager)
        assert manager.status()["opened"] is True
        assert manager.status()["last_error"] is None


def test_multiple_camera_stream_clients_share_the_selected_capture(
    camera_settings: Settings,
) -> None:
    factory = FakeCaptureFactory({0})
    manager = make_manager(factory)
    manager.devices(refresh=True)

    with TestClient(create_app(camera_settings, camera_manager=manager)) as client:
        manager.select("mock:0")
        wait_for_frame(manager)
        created_before_clients = len(factory.created)

        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = [
                executor.submit(client.get, "/api/camera/stream")
                for _ in range(2)
            ]
            time.sleep(0.08)
            assert len(factory.created) == created_before_clients
            assert len(
                [capture for capture in factory.created if capture.isOpened()]
            ) == 1
            manager.close()
            completed = [response.result(timeout=2) for response in responses]

        for response in completed:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith(
                "multipart/x-mixed-replace; boundary=frame"
            )
            assert b"fake-jpeg" in response.content

from __future__ import annotations

import json
import inspect
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import shsnavi_server.services.video_recording as video_recording_module
from shsnavi_server.app import create_app
from shsnavi_server.config import (
    AndroidSettings,
    CaptureSettings,
    ConfigurationError,
    DebugSettings,
    LoggingSettings,
    ProtocolSettings,
    RecordingSettings,
    ServerSettings,
    Settings,
    load_settings,
)
from shsnavi_server.services.camera import CameraFrame
from shsnavi_server.services.video_recording import (
    OpenCVVideoEncoder,
    RecordingEncoderError,
    TimestampFrameSelector,
    VideoRecordingError,
    VideoRecordingService,
    VideoRecordingSettings,
    prepare_recording_frame,
    validate_recording_resolution,
)


class FakeCameraSource:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: CameraFrame | None = None
        self._generation = 1
        self._opened = False
        self._recovering = False
        self.wait_calls = 0

    def publish(
        self,
        sequence: int,
        *,
        generation: int = 1,
        captured_monotonic: float | None = None,
        width: int = 64,
        height: int = 48,
    ) -> CameraFrame:
        timestamp = (
            float(sequence) / 30.0
            if captured_monotonic is None
            else captured_monotonic
        )
        frame = np.full((height, width, 3), sequence % 256, dtype=np.uint8)
        snapshot = CameraFrame(
            frame=frame,
            sequence=sequence,
            generation=generation,
            captured_at=1_700_000_000.0 + timestamp,
            captured_monotonic=timestamp,
        )
        with self._condition:
            self._latest = snapshot
            self._generation = generation
            self._opened = True
            self._recovering = False
            self._condition.notify_all()
        return snapshot

    def disconnect(self, *, generation: int) -> None:
        with self._condition:
            self._latest = None
            self._generation = generation
            self._opened = False
            self._recovering = True
            self._condition.notify_all()

    def wait_for_frame(
        self,
        *,
        after_sequence: int | None,
        timeout_seconds: float,
        copy: bool = False,
    ) -> CameraFrame | None:
        del copy
        with self._condition:
            self.wait_calls += 1
            self._condition.wait_for(
                lambda: self._latest is None
                or after_sequence is None
                or self._latest.sequence > after_sequence,
                timeout=timeout_seconds,
            )
            if self._latest is None:
                return None
            if after_sequence is not None and self._latest.sequence <= after_sequence:
                return None
            return self._latest

    def get_latest_frame(self, *, copy: bool = True) -> CameraFrame | None:
        del copy
        with self._condition:
            return self._latest

    def status(self) -> dict[str, Any]:
        with self._condition:
            return {
                "opened": self._opened,
                "recovering": self._recovering,
                "generation": self._generation,
                "selected_device": {"id": "fake:0", "name": "Raw fake camera"},
                "backend": "FAKE",
                "fourcc": "BGR3",
                "settings": {
                    "actual": {"width": 64, "height": 48, "fps": 30.0}
                },
            }


class MemoryEncoder:
    def __init__(
        self,
        *,
        fail_open: bool = False,
        fail_write: bool = False,
        fail_close: bool = False,
        first_write_gate: threading.Event | None = None,
    ) -> None:
        self.path: Path | None = None
        self.opened = False
        self.fail_open = fail_open
        self.fail_write = fail_write
        self.fail_close = fail_close
        self.first_write_gate = first_write_gate
        self.frames: list[np.ndarray] = []
        self.closed = False

    @property
    def is_open(self) -> bool:
        return self.opened

    @property
    def backend(self) -> str:
        return "memory-test"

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
        assert (width, height, codec, container) == (64, 48, "mp4v", "mp4")
        assert fps > 0
        if self.fail_open:
            raise RecordingEncoderError("simulated unavailable encoder")
        self.path = path
        path.write_bytes(b"partial-video")
        self.opened = True

    def write(self, frame_bgr: np.ndarray) -> None:
        if self.first_write_gate is not None and not self.frames:
            assert self.first_write_gate.wait(timeout=2.0)
        assert self.opened
        if self.fail_write:
            raise RecordingEncoderError("simulated disk write failure")
        self.frames.append(frame_bgr.copy())
        assert self.path is not None
        with self.path.open("ab") as stream:
            stream.write(bytes((int(frame_bgr[0, 0, 0]),)))

    def close(self) -> None:
        self.opened = False
        self.closed = True
        if self.fail_close:
            raise RecordingEncoderError("simulated encoder close failure")


class MemoryEncoderFactory:
    def __init__(
        self,
        *,
        fail_open: bool = False,
        fail_write: bool = False,
        fail_close: bool = False,
        first_write_gate: threading.Event | None = None,
    ) -> None:
        self.fail_open = fail_open
        self.fail_write = fail_write
        self.fail_close = fail_close
        self.first_write_gate = first_write_gate
        self.encoders: list[MemoryEncoder] = []

    def __call__(self) -> MemoryEncoder:
        encoder = MemoryEncoder(
            fail_open=self.fail_open,
            fail_write=self.fail_write,
            fail_close=self.fail_close,
            first_write_gate=(
                self.first_write_gate if not self.encoders else None
            ),
        )
        self.encoders.append(encoder)
        return encoder


def wait_until(predicate: Any, *, message: str, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(message)


def make_service(
    tmp_path: Path,
    camera: FakeCameraSource,
    factory: MemoryEncoderFactory,
    *,
    fps: float = 30.0,
    queue_size: int = 4,
    segment_seconds: float = 300.0,
) -> VideoRecordingService:
    return VideoRecordingService(
        camera=camera,
        output_directory=tmp_path / "recordings",
        project_root=tmp_path,
        settings=VideoRecordingSettings(
            width=64,
            height=48,
            fps=fps,
            segment_seconds=segment_seconds,
            queue_size=queue_size,
        ),
        encoder_factory=factory,
        frame_wait_timeout_seconds=0.02,
        initial_frame_timeout_seconds=0.1,
        thread_join_timeout_seconds=1.0,
    )


def test_timestamp_selector_uses_capture_time_without_frame_duplication() -> None:
    selector = TimestampFrameSelector(30.0)
    selected = [
        index
        for index in range(60)
        if selector.select(index / 60.0)
    ]

    assert 29 <= len(selected) <= 31
    assert len(selected) == len(set(selected))
    assert selected[0] == 0


@pytest.mark.parametrize(
    ("source_fps", "recording_fps", "expected"),
    [(30, 30, 30), (30, 20, 20), (30, 15, 15), (60, 30, 30)],
)
def test_timestamp_selector_common_camera_recording_rates(
    source_fps: int,
    recording_fps: int,
    expected: int,
) -> None:
    selector = TimestampFrameSelector(float(recording_fps))
    selected = [
        index
        for index in range(source_fps)
        if selector.select(index / source_fps)
    ]

    assert len(selected) == expected
    assert len(selected) == len(set(selected))


@pytest.mark.parametrize(
    ("output_width", "output_height", "message"),
    [
        (128, 96, "cannot upscale"),
        (64, 32, "preserve the camera aspect ratio"),
    ],
)
def test_recording_resolution_rejects_upscale_and_aspect_change(
    output_width: int,
    output_height: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_recording_resolution(
            source_width=64,
            source_height=48,
            output_width=output_width,
            output_height=output_height,
        )


def test_recording_downscale_preserves_raw_pixels_and_does_not_mutate_source() -> None:
    source = np.zeros((48, 64, 3), dtype=np.uint8)
    source[:, :, 1] = 177
    before = source.copy()

    output = prepare_recording_frame(source, width=32, height=24)

    assert output.shape == (24, 32, 3)
    assert np.all(output[:, :, 1] == 177)
    assert np.array_equal(source, before)


def test_recording_module_has_no_camera_capture_or_lane_overlay_dependency() -> None:
    source = inspect.getsource(video_recording_module)

    assert "VideoCapture(" not in source
    assert "LaneDetection" not in source
    assert "LaneOverlay" not in source


def test_service_records_raw_frames_finalizes_segment_and_metadata(
    tmp_path: Path,
) -> None:
    camera = FakeCameraSource()
    camera.publish(1)
    factory = MemoryEncoderFactory()
    service = make_service(tmp_path, camera, factory)

    started = service.start()
    for sequence in range(2, 5):
        camera.publish(sequence)
        wait_until(
            lambda sequence=sequence: service.status()["frames_received"] >= sequence,
            message=f"frame {sequence} was not received",
        )
    wait_until(
        lambda: service.status()["frames_written"] == 4,
        message="raw frames were not written",
    )
    stopped = service.stop()

    assert started["recording"] is True
    assert stopped["recording"] is False
    assert stopped["frames_written"] == 4
    assert [int(frame[0, 0, 0]) for frame in factory.encoders[0].frames] == [1, 2, 3, 4]
    session_directory = tmp_path / stopped["path"]
    assert (session_directory / "segment_000.mp4").is_file()
    assert not (session_directory / "segment_000.partial.mp4").exists()
    metadata = json.loads((session_directory / "metadata.json").read_text("utf-8"))
    assert metadata["recording_id"] == stopped["recording_id"]
    assert metadata["frames_written"] == 4
    assert metadata["segments"][0]["frames_written"] == 4
    assert metadata["segments"][0]["finalized"] is True
    assert metadata["segments"][0]["stop_reason"] == "user_stop"
    assert metadata["source_camera"]["selected_device"]["id"] == "fake:0"


def test_bounded_queue_drops_oldest_frames_when_encoder_is_slow(tmp_path: Path) -> None:
    camera = FakeCameraSource()
    camera.publish(1)
    gate = threading.Event()
    factory = MemoryEncoderFactory(first_write_gate=gate)
    service = make_service(tmp_path, camera, factory, queue_size=2)

    start_result: list[dict[str, Any]] = []
    start_thread = threading.Thread(target=lambda: start_result.append(service.start()))
    start_thread.start()
    wait_until(lambda: bool(factory.encoders), message="encoder did not open")
    for sequence in range(2, 8):
        camera.publish(sequence)
        wait_until(
            lambda sequence=sequence: service.status()["frames_received"] >= sequence,
            message=f"frame {sequence} was not pumped",
        )
    assert service.status()["frames_dropped_queue"] >= 3
    gate.set()
    start_thread.join(timeout=2.0)
    assert not start_thread.is_alive()
    wait_until(
        lambda: service.status()["frames_written"] >= 2,
        message="queued frames were not drained",
    )
    service.stop()

    written_sequences = [
        int(frame[0, 0, 0])
        for encoder in factory.encoders
        for frame in encoder.frames
    ]
    assert written_sequences[0] == 1
    assert written_sequences[-1] == 7
    assert len(written_sequences) == len(set(written_sequences))


def test_disconnect_reconnect_creates_new_segment_in_same_session(
    tmp_path: Path,
) -> None:
    camera = FakeCameraSource()
    camera.publish(1, generation=1)
    factory = MemoryEncoderFactory()
    service = make_service(tmp_path, camera, factory)

    first = service.start()
    camera.disconnect(generation=2)
    wait_until(
        lambda: service.status()["state"] == "waiting_for_camera",
        message="recording did not wait across camera disconnect",
    )
    camera.publish(2, generation=2, captured_monotonic=1.0)
    wait_until(
        lambda: service.status()["segment_index"] == 1,
        message="a new generation segment was not opened",
    )
    assert service.status()["recording_id"] == first["recording_id"]
    stopped = service.stop()

    metadata = json.loads(
        (tmp_path / stopped["path"] / "metadata.json").read_text("utf-8")
    )
    assert len(metadata["segments"]) == 2
    assert metadata["segments"][0]["camera_generation"] == 1
    assert metadata["segments"][0]["stop_reason"] == "camera_disconnect"
    assert metadata["segments"][1]["camera_generation"] == 2
    assert all(segment["finalized"] for segment in metadata["segments"])
    first_values = [int(frame[0, 0, 0]) for frame in factory.encoders[0].frames]
    second_values = [int(frame[0, 0, 0]) for frame in factory.encoders[1].frames]
    assert first_values == [1]
    assert second_values == [2]


def test_segment_duration_rotates_without_duplicating_boundary_frame(
    tmp_path: Path,
) -> None:
    camera = FakeCameraSource()
    camera.publish(1, captured_monotonic=0.0)
    factory = MemoryEncoderFactory()
    service = make_service(tmp_path, camera, factory, segment_seconds=0.09)

    service.start()
    for sequence in range(2, 6):
        camera.publish(sequence, captured_monotonic=(sequence - 1) / 30.0)
        wait_until(
            lambda sequence=sequence: service.status()["frames_received"] >= sequence,
            message=f"frame {sequence} was not received",
        )
    wait_until(
        lambda: len(factory.encoders) == 2,
        message="duration boundary did not rotate the segment",
    )
    stopped = service.stop()

    written = [
        int(frame[0, 0, 0])
        for encoder in factory.encoders
        for frame in encoder.frames
    ]
    assert written == [1, 2, 3, 4, 5]
    metadata = json.loads(
        (tmp_path / stopped["path"] / "metadata.json").read_text("utf-8")
    )
    assert metadata["segments"][0]["stop_reason"] == "duration"
    assert metadata["segments"][0]["last_sequence"] == 3
    assert metadata["segments"][1]["first_sequence"] == 4


def test_frame_loss_counters_remain_independent(tmp_path: Path) -> None:
    camera = FakeCameraSource()
    camera.publish(1, captured_monotonic=0.0)
    factory = MemoryEncoderFactory()
    service = make_service(tmp_path, camera, factory, fps=15.0)

    service.start()
    camera.publish(4, captured_monotonic=0.01)
    wait_until(
        lambda: service.status()["frames_received"] == 2,
        message="gap frame was not received",
    )
    camera.publish(5, captured_monotonic=0.07)
    wait_until(
        lambda: service.status()["frames_written"] == 2,
        message="selected frame was not written",
    )
    stopped = service.stop()

    assert stopped["frames_received"] == 3
    assert stopped["frames_written"] == 2
    assert stopped["frames_skipped_fps"] == 1
    assert stopped["frames_dropped_source_gap"] == 2
    assert stopped["frames_dropped_queue"] == 0


@pytest.mark.parametrize("failure", ["write", "close"])
def test_encoder_failure_preserves_partial_file_and_error_metadata(
    tmp_path: Path,
    failure: str,
) -> None:
    camera = FakeCameraSource()
    camera.publish(1)
    factory = MemoryEncoderFactory(
        fail_write=failure == "write",
        fail_close=failure == "close",
    )
    service = make_service(tmp_path, camera, factory)

    if failure == "write":
        try:
            started = service.start()
            session_path = started["path"]
        except RecordingEncoderError:
            status = service.status()
            assert status["path"] is not None
            session_path = status["path"]
        wait_until(
            lambda: service.status()["state"] == "error",
            message="write failure was not reported",
        )
    else:
        started = service.start()
        session_path = started["path"]
        with pytest.raises(
            VideoRecordingError, match="simulated encoder close failure"
        ):
            service.stop()

    directory = tmp_path / session_path
    metadata = json.loads((directory / "metadata.json").read_text("utf-8"))
    assert (directory / "segment_000.partial.mp4").is_file()
    assert not (directory / "segment_000.mp4").exists()
    assert metadata["segments"][0]["finalized"] is False
    assert metadata["segments"][0]["stop_reason"] == "writer_error"
    assert "simulated" in metadata["segments"][0]["error"]
    service.close()


def test_shutdown_finalizes_active_session_and_two_sessions_never_collide(
    tmp_path: Path,
) -> None:
    camera = FakeCameraSource()
    camera.publish(1)
    factory = MemoryEncoderFactory()
    first_service = make_service(tmp_path, camera, factory)
    first = first_service.start()
    first_service.close()

    first_directory = tmp_path / first["path"]
    first_metadata = json.loads((first_directory / "metadata.json").read_text("utf-8"))
    assert first_metadata["stop_reason"] == "shutdown"
    assert (first_directory / "segment_000.mp4").is_file()

    second_service = make_service(tmp_path, camera, factory)
    second = second_service.start()
    second_service.stop()

    assert second["recording_id"] != first["recording_id"]
    assert second["path"] != first["path"]
    assert (tmp_path / second["path"] / "segment_000.mp4").is_file()


def test_output_directory_creation_failure_leaves_no_recording_workers(
    tmp_path: Path,
) -> None:
    blocked_output = tmp_path / "recordings"
    blocked_output.write_text("not a directory", encoding="utf-8")
    camera = FakeCameraSource()
    camera.publish(1)
    service = VideoRecordingService(
        camera=camera,
        output_directory=blocked_output,
        project_root=tmp_path,
        settings=VideoRecordingSettings(width=64, height=48),
        encoder_factory=MemoryEncoderFactory(),
        initial_frame_timeout_seconds=0.05,
    )

    with pytest.raises(
        VideoRecordingError, match="Unable to create recording output"
    ):
        service.start()

    status = service.status()
    assert status["state"] == "error"
    assert status["recording"] is False
    assert status["recording_id"] is None
    service.close()


def test_recording_config_defaults_and_validation(tmp_path: Path) -> None:
    defaults = load_settings(tmp_path / "missing.yaml")
    assert defaults.recording == RecordingSettings(
        output_directory=(tmp_path / "recordings").resolve(),
        width=1920,
        height=1080,
        fps=30.0,
        codec="mp4v",
        container="mp4",
        segment_seconds=300.0,
        queue_size=4,
    )

    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text(
        "recording:\n  width: 641\n  height: 480\n  queue_size: 65\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="recording.width"):
        load_settings(invalid_path)


def test_lifespan_closes_recording_before_lane_and_camera(tmp_path: Path) -> None:
    events: list[str] = []

    class CameraLifecycleSpy:
        def close(self) -> None:
            events.append("camera")

    class LaneLifecycleSpy:
        def start(self) -> None:
            events.append("lane_start")

        def close(self) -> None:
            events.append("lane")

    class RecordingLifecycleSpy:
        def close(self) -> None:
            events.append("recording")

    application = create_app(
        app_settings(tmp_path),
        camera_manager=CameraLifecycleSpy(),  # type: ignore[arg-type]
        lane_detection_service=LaneLifecycleSpy(),  # type: ignore[arg-type]
        video_recording_service=RecordingLifecycleSpy(),  # type: ignore[arg-type]
    )
    with TestClient(application):
        pass

    assert events.index("recording") < events.index("lane") < events.index("camera")


def app_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(),
        debug=DebugSettings(memory_event_limit=100),
        logging=LoggingSettings(directory=tmp_path / "logs"),
        capture=CaptureSettings(directory=tmp_path / "captures"),
        recording=RecordingSettings(
            output_directory=tmp_path / "recordings",
            width=64,
            height=48,
            fps=30.0,
        ),
    )


def test_recording_api_contract_conflicts_validation_and_ui(tmp_path: Path) -> None:
    camera = FakeCameraSource()
    camera.publish(1)
    factory = MemoryEncoderFactory()
    service = make_service(tmp_path, camera, factory)

    with TestClient(
        create_app(app_settings(tmp_path), video_recording_service=service)
    ) as client:
        settings = client.get("/api/camera/recording/settings")
        assert settings.status_code == 200
        assert settings.json()["output_directory"] == "recordings"

        invalid = client.put(
            "/api/camera/recording/settings",
            json={
                "width": 63,
                "height": 48,
                "fps": 30,
                "codec": "mp4v",
                "container": "mp4",
                "segment_seconds": 300,
                "queue_size": 4,
            },
        )
        assert invalid.status_code == 422

        aspect_change = client.put(
            "/api/camera/recording/settings",
            json={
                "width": 64,
                "height": 32,
                "fps": 30,
                "codec": "mp4v",
                "container": "mp4",
                "segment_seconds": 300,
                "queue_size": 4,
            },
        )
        assert aspect_change.status_code == 422
        assert aspect_change.json()["detail"]["code"] == "invalid_recording_settings"

        assert client.post("/api/camera/recording/start").status_code == 200
        duplicate_start = client.post("/api/camera/recording/start")
        assert duplicate_start.status_code == 409
        assert duplicate_start.json()["detail"]["code"] == "recording_already_active"
        locked = client.put(
            "/api/camera/recording/settings",
            json={
                "width": 64,
                "height": 48,
                "fps": 15,
                "codec": "mp4v",
                "container": "mp4",
                "segment_seconds": 300,
                "queue_size": 4,
            },
        )
        assert locked.status_code == 409
        assert locked.json()["detail"]["code"] == "recording_settings_locked"
        assert client.get("/api/camera/recording/status").json()["recording"] is True
        assert client.post("/api/camera/recording/stop").status_code == 200
        duplicate_stop = client.post("/api/camera/recording/stop")
        assert duplicate_stop.status_code == 409
        assert duplicate_stop.json()["detail"]["code"] == "recording_not_active"

        camera_page = client.get("/camera/view")
        camera_script = client.get("/static/camera-view.js")
        assert 'id="recording-toggle"' in camera_page.text
        assert 'id="recording-settings-form"' in camera_page.text
        assert "/api/camera/recording/status" in camera_script.text
        paths = client.get("/openapi.json").json()["paths"]
        assert "/api/camera/recording/status" in paths
        assert "/api/camera/recording/settings" in paths
        assert "/api/camera/recording/start" in paths
        assert "/api/camera/recording/stop" in paths


def test_recording_api_reports_camera_and_encoder_failures(tmp_path: Path) -> None:
    no_camera = FakeCameraSource()
    no_camera_service = make_service(
        tmp_path / "no-camera", no_camera, MemoryEncoderFactory()
    )
    with TestClient(
        create_app(
            app_settings(tmp_path / "no-camera"),
            video_recording_service=no_camera_service,
        )
    ) as client:
        unavailable = client.post("/api/camera/recording/start")
        assert unavailable.status_code == 409
        assert unavailable.json()["detail"]["code"] == "recording_camera_unavailable"

    camera = FakeCameraSource()
    camera.publish(1)
    failed_service = make_service(
        tmp_path / "encoder", camera, MemoryEncoderFactory(fail_open=True)
    )
    with TestClient(
        create_app(
            app_settings(tmp_path / "encoder"),
            video_recording_service=failed_service,
        )
    ) as client:
        unavailable = client.post("/api/camera/recording/start")
        assert unavailable.status_code == 503
        assert unavailable.json()["detail"]["code"] == "recording_encoder_unavailable"
        status = client.get("/api/camera/recording/status").json()
        assert status["state"] == "error"
        assert "simulated unavailable encoder" in status["last_error"]


def test_actual_opencv_writer_initializes_writes_and_closes_mp4(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    partial_path = tmp_path / "synthetic.partial.mp4"
    final_path = tmp_path / "synthetic.mp4"
    encoder = OpenCVVideoEncoder()

    encoder.open(
        path=partial_path,
        width=64,
        height=48,
        fps=10.0,
        codec="mp4v",
        container="mp4",
    )
    for index in range(8):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :, index % 3] = 40 + index * 20
        encoder.write(frame)
    encoder.close()
    os.replace(partial_path, final_path)

    assert final_path.stat().st_size > 0
    capture = cv2.VideoCapture(str(final_path))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 8
        readable, decoded = capture.read()
        assert readable is True
        assert decoded.shape == (48, 64, 3)
    finally:
        capture.release()

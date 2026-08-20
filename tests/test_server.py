from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shsnavi_server.app import create_app
from shsnavi_server.config import (
    AndroidSettings,
    CaptureSettings,
    ConfigurationError,
    DebugSettings,
    LoggingSettings,
    ProtocolSettings,
    SERVER_VERSION,
    ServerSettings,
    Settings,
    load_settings,
)
from shsnavi_server.core.connection_state import ConnectionState

TEST_RUN_ROOT = Path(__file__).resolve().parent / "runtime" / uuid.uuid4().hex


@pytest.fixture
def runtime_path(request: pytest.FixtureRequest) -> Iterator[Path]:
    path = TEST_RUN_ROOT / request.node.name
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def settings(runtime_path: Path) -> Settings:
    return Settings(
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


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def receive_server_hello(websocket) -> dict:
    message = websocket.receive_json()
    assert message["type"] == "server.hello"
    assert message["version"] == 1
    assert message["source"] == "vehicle_server"
    return message


def wait_for_capture_count(client: TestClient, expected: int) -> dict:
    for _ in range(100):
        status = client.get("/api/capture/status").json()
        if status["event_count"] >= expected:
            return status
        time.sleep(0.01)
    raise AssertionError(f"Capture did not reach {expected} events")


def test_status_reports_v04_protocol_online_and_disconnected(
    client: TestClient, settings: Settings
) -> None:
    response = client.get("/api/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["server"]["online"] is True
    assert payload["server"]["version"] == "0.4.0"
    assert payload["server"]["protocol_version"] == 1
    assert payload["server"]["total_received_messages"] == 0
    assert payload["android"]["connected"] is False
    assert payload["android"]["socket_state"] == "DISCONNECTED"
    assert payload["android"]["health"] == "DISCONNECTED"
    assert (settings.logging.directory / "server.log").exists()


def test_server_hello_session_matches_current_connection(client: TestClient) -> None:
    with client.websocket_connect("/ws/android") as websocket:
        server_hello = receive_server_hello(websocket)
        status = client.get("/api/status").json()

        assert server_hello["data"]["server_version"] == SERVER_VERSION
        assert server_hello["data"]["protocol_version"] == 1
        assert server_hello["data"]["session_id"] == status["android"]["session_id"]
        assert status["android"]["connected"] is True


def test_android_hello_optional_id_unknown_fields_store_and_disconnect(
    client: TestClient,
) -> None:
    hello = {
        "version": 1,
        "id": "hello-request-id",
        "type": "client.hello",
        "timestamp": "2026-08-12T04:20:30.123Z",
        "source": "android",
        "data": {
            "device_name": "Galaxy Tab A",
            "manufacturer": "Samsung",
            "model": "SM-Txxx",
            "android_version": "15",
            "app_version": "1.2.3",
        },
        "future_field": "must be preserved",
    }
    arbitrary = {
        "version": 99,
        "id": "location-request-id",
        "type": "navigation.location",
        "timestamp": "2026-08-12T04:20:31.000Z",
        "source": "android",
        "data": {"latitude": 37.123, "longitude": 127.123},
        "unknown_top_level": {"enabled": True},
    }

    with client.websocket_connect("/ws/android") as websocket:
        receive_server_hello(websocket)
        websocket.send_json(hello)
        websocket.send_json(arbitrary)

        status = client.get("/api/status").json()
        assert status["android"]["connected"] is True
        assert status["android"]["device"]["device_name"] == "Galaxy Tab A"
        assert status["android"]["device"]["app_version"] == "1.2.3"
        assert status["android"]["messages_received"] == 2
        assert status["server"]["total_received_messages"] == 2

        response = client.get("/api/messages?limit=10")
        assert response.status_code == 200
        received_messages = [
            event["message"]
            for event in response.json()["messages"]
            if event["kind"] == "message"
        ]
        assert hello in received_messages
        assert arbitrary in received_messages
        assert received_messages[-1]["id"] == "location-request-id"
        assert received_messages[-1]["unknown_top_level"]["enabled"] is True

    disconnected = client.get("/api/status").json()
    assert disconnected["android"]["connected"] is False
    assert disconnected["android"]["health"] == "DISCONNECTED"
    assert disconnected["android"]["disconnected_at"] is not None


def test_heartbeat_and_malformed_text_are_recorded_without_disconnect(
    client: TestClient,
) -> None:
    heartbeat = {
        "version": 1,
        "type": "client.heartbeat",
        "timestamp": "2026-08-12T04:20:32.000Z",
        "source": "android",
        "data": {},
    }

    with client.websocket_connect("/ws/android") as websocket:
        receive_server_hello(websocket)
        websocket.send_json(heartbeat)
        websocket.send_text("plain text, not json")

        status = client.get("/api/status").json()
        assert status["android"]["connected"] is True
        assert status["android"]["last_heartbeat_at"] is not None
        assert status["android"]["health"] == "HEALTHY"
        assert status["android"]["heartbeat_status"] == "healthy"
        assert status["server"]["total_received_messages"] == 2

        events = client.get("/api/messages?limit=10").json()["messages"]
        malformed = [event for event in events if event["kind"] == "malformed"]
        assert len(malformed) == 1
        assert malformed[0]["raw_text"] == "plain text, not json"
        assert malformed[0]["message"]["type"] == "server.malformed_message"


def test_health_transitions_healthy_stale_unresponsive_and_disconnected() -> None:
    current = [datetime(2026, 8, 12, tzinfo=timezone.utc)]
    state = ConnectionState(
        server_version="0.4.0",
        protocol_version=1,
        heartbeat_healthy_seconds=10,
        heartbeat_stale_seconds=30,
        clock=lambda: current[0],
    )

    async def scenario() -> None:
        await state.connect(session_id="session-health", remote_ip="127.0.0.1")
        await state.note_message(session_id="session-health", is_heartbeat=True)
        assert (await state.snapshot())["android"]["health"] == "HEALTHY"

        current[0] += timedelta(seconds=11)
        assert (await state.snapshot())["android"]["health"] == "STALE"

        current[0] += timedelta(seconds=20)
        assert (await state.snapshot())["android"]["health"] == "UNRESPONSIVE"

        await state.disconnect(session_id="session-health")
        assert (await state.snapshot())["android"]["health"] == "DISCONNECTED"

    asyncio.run(scenario())


def test_capture_start_record_stop_and_metadata_finalization(
    client: TestClient, settings: Settings
) -> None:
    hello = {
        "version": 1,
        "type": "client.hello",
        "timestamp": "2026-08-12T04:20:30.123Z",
        "source": "android",
        "data": {
            "device_name": "Capture Device",
            "manufacturer": "Samsung",
            "model": "SM-CAPTURE",
            "android_version": "15",
            "app_version": "0.2.0",
        },
    }
    location = {
        "version": 1,
        "id": "captured-location-id",
        "type": "navigation.location",
        "timestamp": "2026-08-12T04:20:31.000Z",
        "source": "android",
        "data": {"latitude": 37.501, "longitude": 127.02},
        "unknown_capture_field": True,
    }

    with client.websocket_connect("/ws/android") as websocket:
        server_hello = receive_server_hello(websocket)
        websocket.send_json(hello)
        assert client.get("/api/status").json()["android"]["device"]["model"] == "SM-CAPTURE"

        initial = client.get("/api/capture/status")
        assert initial.status_code == 200
        assert initial.json()["recording"] is False

        start = client.post("/api/capture/start")
        assert start.status_code == 200
        started = start.json()
        assert started["recording"] is True
        assert started["capture_id"]
        assert started["path"].startswith("captures/")

        duplicate = client.post("/api/capture/start")
        assert duplicate.status_code == 409
        assert duplicate.json()["detail"]["code"] == "capture_already_active"

        websocket.send_json(location)
        websocket.send_text("capture malformed frame")
        recording = wait_for_capture_count(client, 2)
        assert recording["recording"] is True
        assert recording["bytes_written"] > 0

        stop = client.post("/api/capture/stop")
        assert stop.status_code == 200
        stopped = stop.json()
        assert stopped["recording"] is False
        assert stopped["event_count"] == 2
        assert stopped["bytes_written"] > 0

    capture_directory = settings.project_root / started["path"]
    events_path = capture_directory / "events.ndjson"
    metadata_path = capture_directory / "metadata.json"
    assert events_path.exists()
    assert metadata_path.exists()

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 2
    assert events[0]["message"]["id"] == "captured-location-id"
    assert events[0]["message"]["unknown_capture_field"] is True
    assert events[1]["kind"] == "malformed"

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["capture_id"] == started["capture_id"]
    assert metadata["stopped_at"] is not None
    assert metadata["event_count"] == 2
    assert metadata["android_session_id"] == server_hello["data"]["session_id"]
    assert metadata["android_device"]["device_name"] == "Capture Device"

    assert client.get("/api/capture/status").json()["recording"] is False
    no_capture = client.post("/api/capture/stop")
    assert no_capture.status_code == 409
    assert no_capture.json()["detail"]["code"] == "capture_not_active"


def test_messages_limit_and_debug_type_counts(client: TestClient) -> None:
    with client.websocket_connect("/ws/android") as websocket:
        receive_server_hello(websocket)
        for sequence in range(5):
            websocket.send_json(
                {
                    "type": "debug.sequence",
                    "source": "android",
                    "timestamp": "2026-08-12T04:20:33.000Z",
                    "data": {"sequence": sequence},
                }
            )

        response = client.get("/api/messages?limit=2")
        assert response.status_code == 200
        assert response.json()["count"] == 2

        with client.websocket_connect("/ws/debug") as debug_socket:
            snapshot = debug_socket.receive_json()
            assert snapshot["event"] == "snapshot"
            assert snapshot["data"]["type_counts"]["debug.sequence"] == 5
            assert "capture" in snapshot["data"]


def test_first_connected_android_wins_and_new_client_can_connect_after_disconnect(
    client: TestClient,
) -> None:
    with client.websocket_connect("/ws/android") as first:
        first_hello = receive_server_hello(first)
        first.send_json(
            {
                "type": "client.capabilities",
                "source": "android",
                "data": {"actions": ["places.search"]},
            }
        )
        assert client.get("/api/status").json()["android"]["capabilities"]
        with client.websocket_connect("/ws/android") as second:
            rejection = second.receive_json()
            assert rejection["type"] == "server.error"
            assert rejection["data"]["code"] == "ANDROID_ALREADY_CONNECTED"
            assert second.receive()["type"] == "websocket.close"

            status = client.get("/api/status").json()
            assert status["android"]["connected"] is True
            assert status["android"]["session_id"] == first_hello["data"]["session_id"]
            assert status["android"]["capabilities"]["actions"] == ["places.search"]

        assert client.get("/api/status").json()["android"]["connected"] is True

    assert client.get("/api/status").json()["android"]["connected"] is False
    with client.websocket_connect("/ws/android") as next_client:
        next_hello = receive_server_hello(next_client)
        assert next_hello["data"]["session_id"] != first_hello["data"]["session_id"]


def test_configuration_defaults_and_clear_validation_error(runtime_path: Path) -> None:
    partial = runtime_path / "partial.yaml"
    partial.write_text("server:\n  port: 9001\n", encoding="utf-8")
    loaded = load_settings(partial)
    assert loaded.server.port == 9001
    assert loaded.server.host == "0.0.0.0"
    assert loaded.protocol.version == 1
    assert loaded.capture.directory == (runtime_path / "captures").resolve()
    assert loaded.commands.ack_timeout_seconds == 3
    assert loaded.commands.result_timeout_seconds == 20
    assert loaded.commands.history_limit == 200
    assert loaded.lane_detection is not None
    assert loaded.lane_detection.enabled is False
    assert loaded.lane_detection.correction_enabled is False
    assert loaded.lane_detection.model_id == "shslane_tiny_v0"
    assert loaded.lane_detection.device == "cpu"
    assert loaded.lane_detection.overlay_opacity == 0.45

    correction = runtime_path / "correction.yaml"
    correction.write_text(
        "lane_detection:\n  correction_enabled: true\n",
        encoding="utf-8",
    )
    assert load_settings(correction).lane_detection.correction_enabled is True

    invalid = runtime_path / "invalid.yaml"
    invalid.write_text(
        "android:\n  heartbeat_healthy_seconds: 30\n  heartbeat_stale_seconds: 10\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="must be greater"):
        load_settings(invalid)

    invalid_lane = runtime_path / "invalid-lane.yaml"
    invalid_lane.write_text(
        "lane_detection:\n  enabled: true\n  overlay_opacity: 1.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="overlay_opacity"):
        load_settings(invalid_lane)


def test_dashboard_debug_capture_and_openapi_are_served(client: TestClient) -> None:
    dashboard = client.get("/")
    debug = client.get("/debug")
    control = client.get("/control")
    docs = client.get("/openapi.json")

    assert dashboard.status_code == 200
    assert "SHSNavi Server" in dashboard.text
    assert "Start Capture" in dashboard.text
    assert debug.status_code == 200
    assert "Protocol v1 Debug Console" in debug.text
    assert "COMMAND WORKBENCH" in debug.text
    assert "Structured protocol history" in debug.text
    assert "RAW PROTOCOL" in debug.text
    assert control.status_code == 200
    assert "Protocol v1 Debug Console" in control.text
    assert "Send Raw" in control.text
    assert docs.status_code == 200
    assert "/api/status" in docs.json()["paths"]
    assert "/api/capture/start" in docs.json()["paths"]
    assert "/api/commands" in docs.json()["paths"]
    assert "/api/debug/commands" in docs.json()["paths"]
    assert "/api/debug/logs" in docs.json()["paths"]
    assert "/api/android/send" in docs.json()["paths"]
    assert "/api/navigation/snapshot" in docs.json()["paths"]

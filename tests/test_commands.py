from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from shsnavi_server.app import create_app
from shsnavi_server.command.manager import CommandManager
from shsnavi_server.config import (
    AndroidSettings,
    CaptureSettings,
    CommandSettings,
    DebugSettings,
    LoggingSettings,
    ProtocolSettings,
    ServerSettings,
    Settings,
)
from shsnavi_server.core.connection_state import ConnectionState

TEST_RUN_ROOT = Path(__file__).resolve().parent / "runtime" / uuid.uuid4().hex


def receive_hello(websocket) -> dict[str, Any]:
    message = websocket.receive_json()
    assert message["type"] == "server.hello"
    return message


def capabilities(actions: list[str] | None = None) -> dict[str, Any]:
    return {
        "version": 1,
        "type": "client.capabilities",
        "timestamp": "2026-08-12T07:00:00.000Z",
        "source": "android",
        "data": {"actions": actions if actions is not None else ["places.search"]},
    }


def ack(command_id: str, accepted: bool = True, error: Any = None) -> dict[str, Any]:
    data: dict[str, Any] = {"command_id": command_id, "accepted": accepted}
    if error is not None:
        data["error"] = error
    return {
        "version": 1,
        "type": "command.ack",
        "timestamp": "2026-08-12T07:00:01.000Z",
        "source": "android",
        "data": data,
    }


def result(command_id: str, status: str = "ok", error: Any = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "command_id": command_id,
        "action": "places.search",
        "status": status,
    }
    if status == "ok":
        data["result"] = {"places": [{"provider": "mock", "name": "Seoul"}]}
    if error is not None:
        data["error"] = error
    return {
        "version": 1,
        "type": "command.result",
        "timestamp": "2026-08-12T07:00:02.000Z",
        "source": "android",
        "data": data,
    }


@pytest.fixture
def command_settings(request: pytest.FixtureRequest) -> Iterator[Settings]:
    runtime_path = TEST_RUN_ROOT / request.node.name
    runtime_path.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        project_root=runtime_path,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(
            heartbeat_healthy_seconds=10,
            heartbeat_stale_seconds=30,
        ),
        debug=DebugSettings(memory_event_limit=1000),
        logging=LoggingSettings(
            directory=runtime_path / "logs", max_file_mb=1, backup_count=1
        ),
        capture=CaptureSettings(directory=runtime_path / "captures"),
        commands=CommandSettings(
            ack_timeout_seconds=0.12,
            result_timeout_seconds=0.12,
            history_limit=20,
        )
    )
    yield settings
    shutil.rmtree(runtime_path, ignore_errors=True)


@pytest.fixture
def command_client(command_settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(command_settings)) as test_client:
        yield test_client


def test_capabilities_are_stored_and_reset_per_session(
    command_client: TestClient,
) -> None:
    with command_client.websocket_connect("/ws/android") as first:
        receive_hello(first)
        initial = command_client.get("/api/status").json()["android"]
        assert initial["capabilities"] is None

        first.send_json(capabilities(["places.search", "test.custom"]))
        reported = command_client.get("/api/status").json()["android"]
        assert reported["capabilities"]["actions"] == [
            "places.search",
            "test.custom",
        ]
        assert reported["capabilities"]["received_at"]
        assert reported["capabilities_received_at"]

        with command_client.websocket_connect("/ws/android") as second:
            rejection = second.receive_json()
            assert rejection["data"]["code"] == "ANDROID_ALREADY_CONNECTED"
            assert second.receive()["type"] == "websocket.close"
            still_active = command_client.get("/api/status").json()["android"]
            assert still_active["capabilities"]["actions"] == [
                "places.search",
                "test.custom",
            ]

    with command_client.websocket_connect("/ws/android") as next_session:
        receive_hello(next_session)
        assert command_client.get("/api/status").json()["android"]["capabilities"] is None


def test_active_outbound_send_and_raw_api_preserve_unknown_fields(
    command_client: TestClient,
) -> None:
    direct = {
        "version": 77,
        "type": "test.direct",
        "source": "vehicle_server",
        "unknown": {"preserve": True},
    }
    raw = {
        "version": 1,
        "type": "my.experimental.message",
        "source": "vehicle_server",
        "data": {"anything": True},
        "future_field": [1, 2, 3],
    }
    with command_client.websocket_connect("/ws/android") as websocket:
        hello = receive_hello(websocket)
        sent_session = command_client.portal.call(
            command_client.app.state.android_sessions.send_message, direct
        )
        assert sent_session.session_id == hello["data"]["session_id"]
        assert websocket.receive_json() == direct

        response = command_client.post("/api/android/send", json=raw)
        assert response.status_code == 200
        assert response.json()["sent"] is True
        assert response.json()["session_id"] == hello["data"]["session_id"]
        assert websocket.receive_json() == raw

        messages = command_client.get("/api/messages?limit=20").json()["messages"]
        outbound = [
            event
            for event in messages
            if event["direction"] == "server_to_android"
        ]
        assert direct in [event["message"] for event in outbound]
        assert raw in [event["message"] for event in outbound]


def test_raw_api_rejects_non_object_and_missing_android(
    command_client: TestClient,
) -> None:
    missing = command_client.post("/api/android/send", json={"type": "test"})
    assert missing.status_code == 503
    assert missing.json()["detail"]["code"] == "CLIENT_NOT_CONNECTED"

    invalid = command_client.post("/api/android/send", json=["not", "an", "object"])
    assert invalid.status_code == 400
    assert invalid.json()["detail"]["code"] == "INVALID_JSON_OBJECT"


def test_command_success_correlates_ack_result_and_history(
    command_client: TestClient,
) -> None:
    with command_client.websocket_connect("/ws/android") as websocket:
        hello = receive_hello(websocket)
        websocket.send_json(capabilities())
        assert command_client.get("/api/status").json()["android"]["capabilities"]

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                command_client.post,
                "/api/commands",
                json={
                    "action": "places.search",
                    "params": {"query": "서울역", "limit": 5},
                },
            )
            request_message = websocket.receive_json()
            assert request_message["type"] == "command.request"
            assert request_message["id"]
            command_id = request_message["data"]["command_id"]
            assert command_id != request_message["id"]
            assert request_message["data"]["action"] == "places.search"
            assert request_message["data"]["params"]["query"] == "서울역"
            websocket.send_json(ack(command_id))
            websocket.send_json(result(command_id))
            response = future.result(timeout=2)

        assert response.status_code == 200
        completed = response.json()
        assert completed["command_id"] == command_id
        assert completed["message_id"] == request_message["id"]
        assert completed["state"] == "COMPLETED"
        assert completed["acknowledged"] is True
        assert completed["ack"]["accepted"] is True
        assert completed["result"]["result"]["places"][0]["provider"] == "mock"
        assert completed["session_id"] == hello["data"]["session_id"]
        assert completed["timing"]["ack_ms"] is not None

        history = command_client.get("/api/commands?limit=10")
        assert history.status_code == 200
        assert history.json()["commands"][0]["command_id"] == command_id
        fetched = command_client.get(f"/api/commands/{command_id}")
        assert fetched.status_code == 200
        assert fetched.json()["state"] == "COMPLETED"
        assert command_client.get("/api/commands/not-found").status_code == 404


def test_rejected_ack_returns_immediately_with_android_error(
    command_client: TestClient,
) -> None:
    android_error = {"code": "BUSY", "message": "Search is already running"}
    with command_client.websocket_connect("/ws/android") as websocket:
        receive_hello(websocket)
        websocket.send_json(capabilities())
        command_client.get("/api/status")
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                command_client.post,
                "/api/commands",
                json={"action": "places.search", "params": {}},
            )
            command_request = websocket.receive_json()
            command_id = command_request["data"]["command_id"]
            websocket.send_json(ack(command_id, False, android_error))
            response = future.result(timeout=2)

        assert response.status_code == 409
        detail = response.json()["detail"]
        assert detail["code"] == "BUSY"
        assert detail["command"]["state"] == "REJECTED"
        assert detail["command"]["error"] == android_error


def test_capability_validation_happens_before_send(command_client: TestClient) -> None:
    with command_client.websocket_connect("/ws/android") as websocket:
        receive_hello(websocket)
        no_report = command_client.post(
            "/api/commands", json={"action": "places.search", "params": {}}
        )
        assert no_report.status_code == 409
        assert no_report.json()["detail"]["code"] == "CLIENT_CAPABILITIES_NOT_REPORTED"

        websocket.send_json(capabilities(["places.search"]))
        command_client.get("/api/status")
        unsupported = command_client.post(
            "/api/commands",
            json={"action": "navigation.start_guidance", "params": {}},
        )
        assert unsupported.status_code == 409
        assert unsupported.json()["detail"]["code"] == "CLIENT_UNSUPPORTED_ACTION"

        raw = {"type": "command.request", "unknown": "still allowed"}
        assert command_client.post("/api/android/send", json=raw).status_code == 200
        assert websocket.receive_json() == raw


def test_android_error_result_becomes_failed_and_preserves_error(
    command_client: TestClient,
) -> None:
    android_error = {"code": "NO_RESULTS", "message": "No matching place"}
    with command_client.websocket_connect("/ws/android") as websocket:
        receive_hello(websocket)
        websocket.send_json(capabilities())
        command_client.get("/api/status")
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                command_client.post,
                "/api/commands",
                json={"action": "places.search", "params": {"query": "none"}},
            )
            request_message = websocket.receive_json()
            command_id = request_message["data"]["command_id"]
            websocket.send_json(ack(command_id))
            websocket.send_json(result(command_id, "error", android_error))
            response = future.result(timeout=2)

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["code"] == "NO_RESULTS"
    assert detail["command"]["state"] == "FAILED"
    assert detail["command"]["result"]["error"] == android_error
    assert detail["command"]["error"] == android_error


def test_ack_timeout_is_terminal(command_client: TestClient) -> None:
    with command_client.websocket_connect("/ws/android") as websocket:
        receive_hello(websocket)
        websocket.send_json(capabilities())
        command_client.get("/api/status")
        response = command_client.post(
            "/api/commands", json={"action": "places.search", "params": {}}
        )
        request_message = websocket.receive_json()
        assert response.status_code == 504
        detail = response.json()["detail"]
        assert detail["code"] == "ACK_TIMEOUT"
        assert detail["command"]["state"] == "ACK_TIMEOUT"
        websocket.send_json(result(request_message["data"]["command_id"]))
        assert command_client.get(
            f"/api/commands/{request_message['data']['command_id']}"
        ).json()["state"] == "ACK_TIMEOUT"


def test_result_timeout_and_duplicate_messages_are_stable(
    command_client: TestClient,
) -> None:
    with command_client.websocket_connect("/ws/android") as websocket:
        receive_hello(websocket)
        websocket.send_json(capabilities())
        command_client.get("/api/status")
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                command_client.post,
                "/api/commands",
                json={"action": "places.search", "params": {}},
            )
            request_message = websocket.receive_json()
            command_id = request_message["data"]["command_id"]
            websocket.send_json(ack(command_id))
            websocket.send_json(ack(command_id))
            response = future.result(timeout=2)

        assert response.status_code == 504
        assert response.json()["detail"]["command"]["state"] == "RESULT_TIMEOUT"
        websocket.send_json(result(command_id))
        websocket.send_json(result(command_id))
        websocket.send_json(ack("unknown-command"))
        websocket.send_json(result("unknown-command"))
        events = command_client.get("/api/messages?limit=20").json()["messages"]
        received_types = [
            event["message"].get("type")
            for event in events
            if event["direction"] == "android_to_server"
        ]
        assert received_types.count("command.ack") >= 3
        assert received_types.count("command.result") >= 3
        assert command_client.get(f"/api/commands/{command_id}").json()["state"] == "RESULT_TIMEOUT"


def test_disconnect_completes_pending_as_connection_lost(
    command_client: TestClient,
) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        with command_client.websocket_connect("/ws/android") as websocket:
            receive_hello(websocket)
            websocket.send_json(capabilities())
            command_client.get("/api/status")
            future = executor.submit(
                command_client.post,
                "/api/commands",
                json={"action": "places.search", "params": {}},
            )
            request_message = websocket.receive_json()
            command_id = request_message["data"]["command_id"]
        response = future.result(timeout=2)

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "CONNECTION_LOST"
    assert detail["command"]["state"] == "CONNECTION_LOST"
    assert command_client.get(f"/api/commands/{command_id}").json()["state"] == "CONNECTION_LOST"


def test_capture_records_both_directions(command_client: TestClient) -> None:
    outbound = {"type": "test.outbound", "source": "vehicle_server", "extra": True}
    inbound = {"type": "test.inbound", "source": "android", "extra": True}
    with command_client.websocket_connect("/ws/android") as websocket:
        receive_hello(websocket)
        started = command_client.post("/api/capture/start").json()
        command_client.post("/api/android/send", json=outbound)
        assert websocket.receive_json() == outbound
        websocket.send_json(inbound)
        for _ in range(20):
            if command_client.get("/api/capture/status").json()["event_count"] >= 2:
                break
        stopped = command_client.post("/api/capture/stop").json()
        assert stopped["event_count"] == 2

    events_path = command_client.app.state.settings.project_root / started["path"] / "events.ndjson"
    captured = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert [event["direction"] for event in captured] == [
        "server_to_android",
        "android_to_server",
    ]
    assert captured[0]["message"] == outbound
    assert captured[1]["message"] == inbound


def test_pending_is_registered_before_even_an_immediate_ack_and_result() -> None:
    async def scenario() -> None:
        state = ConnectionState(
            server_version="0.4.0",
            protocol_version=1,
            heartbeat_healthy_seconds=10,
            heartbeat_stale_seconds=30,
        )
        await state.connect(session_id="race-session", remote_ip="127.0.0.1")
        await state.update_capabilities(
            session_id="race-session", data={"actions": ["places.search"]}
        )

        class ImmediateAndroid:
            manager: CommandManager

            async def current_session(self):
                return SimpleNamespace(session_id="race-session")

            async def send_message(self, message, *, expected_session_id=None):
                command_id = message["data"]["command_id"]
                registered = await self.manager.get(command_id)
                assert registered is not None
                assert registered["state"] == "SENT"
                await self.manager.handle_ack(
                    session_id="race-session", message=ack(command_id)
                )
                await self.manager.handle_result(
                    session_id="race-session", message=result(command_id)
                )
                return SimpleNamespace(session_id="race-session")

        android = ImmediateAndroid()
        manager = CommandManager(
            android_sessions=android,  # type: ignore[arg-type]
            connection_state=state,
            protocol_version=1,
            ack_timeout_seconds=0.1,
            result_timeout_seconds=0.1,
            history_limit=10,
        )
        android.manager = manager
        completed = await manager.execute(action="places.search", params={})
        assert completed["state"] == "COMPLETED"

    asyncio.run(scenario())


def test_command_history_is_bounded() -> None:
    async def scenario() -> None:
        state = ConnectionState(
            server_version="0.4.0",
            protocol_version=1,
            heartbeat_healthy_seconds=10,
            heartbeat_stale_seconds=30,
        )
        await state.connect(session_id="history-session", remote_ip=None)
        await state.update_capabilities(
            session_id="history-session", data={"actions": ["places.search"]}
        )

        class CompletingAndroid:
            manager: CommandManager

            async def current_session(self):
                return SimpleNamespace(session_id="history-session")

            async def send_message(self, message, *, expected_session_id=None):
                command_id = message["data"]["command_id"]
                await self.manager.handle_ack(
                    session_id="history-session", message=ack(command_id)
                )
                await self.manager.handle_result(
                    session_id="history-session", message=result(command_id)
                )
                return SimpleNamespace(session_id="history-session")

        android = CompletingAndroid()
        manager = CommandManager(
            android_sessions=android,  # type: ignore[arg-type]
            connection_state=state,
            protocol_version=1,
            history_limit=2,
        )
        android.manager = manager
        ids = []
        for _ in range(3):
            ids.append(
                (await manager.execute(action="places.search", params={}))[
                    "command_id"
                ]
            )
        assert await manager.get(ids[0]) is None
        assert [item["command_id"] for item in await manager.recent(limit=10)] == [
            ids[2],
            ids[1],
        ]

    asyncio.run(scenario())


def test_debug_workbench_sends_exact_preview_and_related_logs_are_structured(
    command_client: TestClient,
) -> None:
    prepared = {
        "version": 1,
        "id": "message-preview-exact",
        "type": "command.request",
        "timestamp": "2026-08-12T12:34:56.789Z",
        "source": "vehicle_server",
        "data": {
            "command_id": "command-preview-exact",
            "action": "places.search",
            "params": {"query": "서울역", "limit": 5, "present_ui": False},
        },
    }

    with command_client.websocket_connect("/ws/android") as websocket:
        receive_hello(websocket)
        websocket.send_json(capabilities(["places.search"]))
        assert command_client.get("/api/status").json()["android"]["capabilities"]

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                command_client.post,
                "/api/debug/commands",
                json={"payload": prepared},
            )
            outbound = websocket.receive_json()
            assert outbound == prepared
            websocket.send_json(ack("command-preview-exact"))
            websocket.send_json(result("command-preview-exact"))
            response = future.result(timeout=2)

        assert response.status_code == 200
        lifecycle = response.json()
        assert lifecycle["state"] == "COMPLETED"
        assert lifecycle["request"] == prepared
        assert lifecycle["command_id"] == "command-preview-exact"
        assert lifecycle["message_id"] == "message-preview-exact"

        related = command_client.get(
            "/api/debug/logs?command_id=command-preview-exact&limit=20"
        ).json()
        assert [item["seq"] for item in related["items"]] == sorted(
            [item["seq"] for item in related["items"]], reverse=True
        )
        assert {item["message_type"] for item in related["items"]} == {
            "command.request",
            "command.ack",
            "command.result",
            "debug.command_lifecycle",
        }
        assert all(item["action"] == "places.search" for item in related["items"])

        invalid = {**prepared, "version": 2, "id": "invalid-version"}
        invalid["data"] = {**prepared["data"], "command_id": "invalid-command"}
        rejected = command_client.post(
            "/api/debug/commands", json={"payload": invalid}
        )
        assert rejected.status_code == 422
        assert rejected.json()["detail"]["code"] == "INVALID_COMMAND_ENVELOPE"

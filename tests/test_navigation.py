from __future__ import annotations

import asyncio
import shutil
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from shsnavi_server.app import create_app
from shsnavi_server.command.errors import CommandError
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
from shsnavi_server.services import NavigationService, PlacesService
from shsnavi_server.state import NavigationSnapshot, NavigationStateStore

TEST_RUN_ROOT = Path(__file__).resolve().parent / "runtime" / uuid.uuid4().hex
NAVIGATION_ACTIONS = [
    "places.search",
    "navigation.plan_route",
    "navigation.start_guidance",
    "navigation.stop_guidance",
    "navigation.clear_route",
    "navigation.get_state",
]


@pytest.fixture
def navigation_client(request: pytest.FixtureRequest) -> Iterator[TestClient]:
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
            ack_timeout_seconds=0.3,
            result_timeout_seconds=0.5,
            history_limit=100,
        ),
    )
    with TestClient(create_app(settings)) as client:
        yield client
    shutil.rmtree(runtime_path, ignore_errors=True)


def capabilities() -> dict[str, Any]:
    return {
        "version": 1,
        "type": "client.capabilities",
        "source": "android",
        "data": {"actions": NAVIGATION_ACTIONS},
    }


def ack(command_id: str, accepted: bool = True) -> dict[str, Any]:
    return {
        "version": 1,
        "type": "command.ack",
        "source": "android",
        "data": {"command_id": command_id, "accepted": accepted},
    }


def result(
    command_id: str,
    action: str,
    payload: dict[str, Any] | None = None,
    *,
    status: str = "ok",
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "command_id": command_id,
        "action": action,
        "status": status,
    }
    if payload is not None:
        data["result"] = payload
    if error is not None:
        data["error"] = error
    return {
        "version": 1,
        "type": "command.result",
        "source": "android",
        "data": data,
    }


def complete_rest_command(
    client: TestClient,
    websocket: Any,
    executor: ThreadPoolExecutor,
    *,
    path: str,
    expected_action: str,
    result_payload: dict[str, Any],
    body: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    if body is None:
        future = executor.submit(client.post, path)
    else:
        future = executor.submit(client.post, path, json=body)
    request_message = websocket.receive_json()
    assert request_message["type"] == "command.request"
    assert request_message["data"]["action"] == expected_action
    command_id = request_message["data"]["command_id"]
    websocket.send_json(ack(command_id))
    websocket.send_json(result(command_id, expected_action, result_payload))
    return future.result(timeout=2), request_message


def test_canonical_navigation_snapshot_preserves_protocol_v1_omissions() -> None:
    minimal = NavigationSnapshot.model_validate(
        {"mode": "idle", "guidance_active": False}
    )
    assert minimal.as_dict() == {"mode": "idle", "guidance_active": False}

    route_planned = NavigationSnapshot.model_validate(
        {
            "mode": "route_planned",
            "guidance_active": False,
            "destination": {"name": "Seoul Station"},
            "route": {},
            "route_session_id": "session-1",
            "selected_route_id": "route-1",
        }
    ).as_dict()
    assert route_planned["route"] == {}
    assert "address" not in route_planned["destination"]

    full = {
        "mode": "guidance",
        "guidance_active": True,
        "location": {
            "latitude": 37.5513,
            "longitude": 126.9545,
            "source": "matched",
            "trusted": False,
            "age_ms": 30001,
        },
        "motion": {
            "speed_kmh": 0,
            "speed_trusted": False,
            "heading_deg": 0,
            "heading_trusted": False,
        },
        "road": {"traffic_state_raw": 0, "traffic_speed_kmh": 0},
        "destination": {"name": "Seoul Station"},
        "route": {
            "remaining_distance_m": 0,
            "remaining_time_sec": 0,
        },
        "maneuver": {
            "current": {"type": "right", "raw_type": 12, "distance_m": 0}
        },
        "safety": {
            "speeding": False,
            "upcoming": [
                {"type": "speed_camera", "raw_type": 101, "distance_m": 0}
            ],
        },
        "lane": {"available": True, "recommended": [], "total": 4},
        "route_session_id": "session-2",
        "selected_route_id": "route-2",
    }
    canonical = NavigationSnapshot.model_validate(full).as_dict()
    assert canonical == full
    assert canonical["location"]["latitude"] == 37.5513
    assert canonical["location"]["trusted"] is False
    assert canonical["motion"]["speed_kmh"] == 0
    assert canonical["motion"]["speed_trusted"] is False
    assert canonical["road"]["traffic_state_raw"] == 0
    assert canonical["lane"]["recommended"] == []

    with pytest.raises(ValidationError):
        NavigationSnapshot.model_validate(
            {"mode": "route_preview", "guidance_active": False}
        )


def test_navigation_state_store_is_session_scoped_and_preserves_telemetry() -> None:
    async def scenario() -> None:
        store = NavigationStateStore()
        await store.activate_session(session_id="android-a")
        assert await store.update_location(
            session_id="android-a",
            data={"latitude": 37.5, "longitude": 127.0},
            received_at="2026-08-12T08:00:00.000Z",
        )
        assert await store.update_navigation_state(
            session_id="android-a",
            data={"mode": "route_planned", "guidance_active": False},
            source="android",
            received_at="2026-08-12T08:00:01.000Z",
        )
        snapshot = await store.snapshot()
        assert snapshot["latest_location"]["data"] == {
            "latitude": 37.5,
            "longitude": 127.0,
        }
        assert "speed_mps" not in snapshot["latest_location"]["data"]
        assert snapshot["navigation_state"]["android_session_id"] == "android-a"

        assert await store.clear_session(session_id="android-a")
        disconnected = await store.snapshot()
        assert disconnected["connected"] is False
        assert disconnected["latest_location"] is None
        assert disconnected["navigation_state"] is None
        assert disconnected["current_route"] is None

        await store.activate_session(session_id="android-b")
        assert not await store.update_location(
            session_id="android-a", data={"latitude": 1}
        )
        assert (await store.snapshot())["latest_location"] is None

    asyncio.run(scenario())


def test_full_typed_navigation_flow_is_browser_independent(
    navigation_client: TestClient,
) -> None:
    destination = {
        "provider": "mock",
        "provider_place_id": "seoul-station",
        "name": "서울역",
        "address": "서울 용산구",
        "latitude": 37.5547,
        "longitude": 126.9706,
    }
    route_result = {
        "route_session_id": "route-session-a",
        "selected_route_id": "route-1",
        "routes": [
            {"route_id": "route-1", "distance_m": 12400, "duration_seconds": 1860}
        ],
        "future_android_field": {"preserved": True},
    }

    with navigation_client.websocket_connect("/ws/android") as websocket:
        hello = websocket.receive_json()
        session_id = hello["data"]["session_id"]
        websocket.send_json(capabilities())
        websocket.send_json(
            {
                "type": "navigation.location",
                "source": "android",
                "data": {"latitude": 37.5, "longitude": 127.0, "accuracy_m": 4.1},
            }
        )
        websocket.send_json(
            {
                "type": "navigation.state",
                "source": "android",
                "data": {"mode": "idle", "guidance_active": False},
            }
        )
        assert navigation_client.get("/api/status").json()["android"]["capabilities"]
        initial = navigation_client.get("/api/navigation/snapshot").json()
        assert initial["android_session_id"] == session_id
        assert initial["latest_location"]["data"]["accuracy_m"] == 4.1
        assert initial["navigation_state"]["data"]["mode"] == "idle"

        with ThreadPoolExecutor(max_workers=1) as executor:
            search_response, _ = complete_rest_command(
                navigation_client,
                websocket,
                executor,
                path="/api/places/search",
                expected_action="places.search",
                body={"query": "서울역", "limit": 5, "present_ui": False},
                result_payload={"places": [destination]},
            )
            assert search_response.status_code == 200
            assert search_response.json()["places"][0] == destination

            plan_response, plan_request = complete_rest_command(
                navigation_client,
                websocket,
                executor,
                path="/api/navigation/plan-route",
                expected_action="navigation.plan_route",
                body={
                    "destination": destination,
                    "strategy": "recommended",
                    "present_ui": False,
                },
                result_payload=route_result,
            )
            assert plan_response.status_code == 200
            assert plan_request["data"]["params"]["destination"] == destination

            # A fresh GET represents closing/reopening the browser: route IDs are
            # recovered from server state, never from JavaScript memory.
            reloaded = navigation_client.get("/api/navigation/snapshot").json()
            current = reloaded["current_route"]
            assert current["destination"] == destination
            assert current["route_session_id"] == "route-session-a"
            assert current["selected_route_id"] == "route-1"
            assert current["raw_result"] == route_result

            start_response, start_request = complete_rest_command(
                navigation_client,
                websocket,
                executor,
                path="/api/navigation/start-guidance",
                expected_action="navigation.start_guidance",
                result_payload={"started": True},
            )
            assert start_response.status_code == 200
            assert start_request["data"]["params"] == {
                "route_session_id": "route-session-a",
                "route_id": "route-1",
            }

            refresh_response, _ = complete_rest_command(
                navigation_client,
                websocket,
                executor,
                path="/api/navigation/state/refresh",
                expected_action="navigation.get_state",
                result_payload={
                    "mode": "guidance",
                    "guidance_active": True,
                    "destination": destination,
                },
            )
            assert refresh_response.status_code == 200
            assert refresh_response.json()["navigation_state"]["data"][
                "guidance_active"
            ] is True

            stop_response, _ = complete_rest_command(
                navigation_client,
                websocket,
                executor,
                path="/api/navigation/stop-guidance",
                expected_action="navigation.stop_guidance",
                result_payload={"stopped": True},
            )
            assert stop_response.status_code == 200
            assert navigation_client.get("/api/navigation/snapshot").json()[
                "current_route"
            ] is not None

            clear_response, _ = complete_rest_command(
                navigation_client,
                websocket,
                executor,
                path="/api/navigation/clear-route",
                expected_action="navigation.clear_route",
                result_payload={"cleared": True},
            )
            assert clear_response.status_code == 200
            assert navigation_client.get("/api/navigation/snapshot").json()[
                "current_route"
            ] is None

    disconnected = navigation_client.get("/api/navigation/snapshot").json()
    assert disconnected == {
        "android_session_id": None,
        "connected": False,
        "navigation_state": None,
        "current_route": None,
        "latest_location": None,
    }


def test_start_without_current_route_fails_before_android_send(
    navigation_client: TestClient,
) -> None:
    with navigation_client.websocket_connect("/ws/android") as websocket:
        websocket.receive_json()
        websocket.send_json(capabilities())
        assert navigation_client.get("/api/status").json()["android"]["capabilities"]
        response = navigation_client.post("/api/navigation/start-guidance")
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "NO_CURRENT_ROUTE"
        assert navigation_client.get("/api/commands").json()["count"] == 0


def test_generic_get_state_command_result_updates_canonical_snapshot(
    navigation_client: TestClient,
) -> None:
    canonical = {
        "mode": "guidance",
        "guidance_active": True,
        "motion": {
            "speed_kmh": 0,
            "speed_trusted": True,
            "heading_trusted": False,
        },
        "lane": {"available": True, "recommended": [], "total": 3},
    }
    with navigation_client.websocket_connect("/ws/android") as websocket:
        websocket.receive_json()
        websocket.send_json(capabilities())
        assert navigation_client.get("/api/status").json()["android"]["capabilities"]
        with ThreadPoolExecutor(max_workers=1) as executor:
            response, _ = complete_rest_command(
                navigation_client,
                websocket,
                executor,
                path="/api/commands",
                expected_action="navigation.get_state",
                body={"action": "navigation.get_state", "params": {}},
                result_payload=canonical,
            )
        assert response.status_code == 200
        saved = navigation_client.get("/api/navigation/snapshot").json()[
            "navigation_state"
        ]
        assert saved["source"] == "command.result"
        assert saved["data"] == canonical


def test_python_services_run_without_a_browser_and_keep_valid_route_on_failure() -> None:
    class FakeCommands:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any], str | None]] = []
            self.invalid_next_plan = False

        async def execute(
            self,
            *,
            action: str,
            params: dict[str, Any],
            expected_session_id: str | None = None,
        ) -> dict[str, Any]:
            self.calls.append((action, params, expected_session_id))
            payloads = {
                "places.search": {"places": [{"name": "서울역", "provider": "mock"}]},
                "navigation.start_guidance": {"started": True},
                "navigation.get_state": {
                    "mode": "guidance",
                    "guidance_active": True,
                },
            }
            if action == "navigation.plan_route":
                payload = (
                    {"unexpected": True}
                    if self.invalid_next_plan
                    else {
                        "route_session_id": "python-route-session",
                        "selected_route_id": "python-route-1",
                        "routes": [{"route_id": "python-route-1"}],
                    }
                )
            else:
                payload = payloads[action]
            return {"session_id": "python-session", "result": {"result": payload}}

    async def scenario() -> None:
        commands = FakeCommands()
        sessions = SimpleNamespace(
            current_session=lambda: None
        )  # clear_route is not used in this scenario
        store = NavigationStateStore()
        await store.activate_session(session_id="python-session")
        places_service = PlacesService(command_manager=commands)  # type: ignore[arg-type]
        navigation_service = NavigationService(
            command_manager=commands,  # type: ignore[arg-type]
            android_sessions=sessions,  # type: ignore[arg-type]
            state_store=store,
        )

        places = await places_service.search_places("서울역", limit=5, present_ui=False)
        route = await navigation_service.plan_route(destination=places[0])
        assert route["route_session_id"] == "python-route-session"
        await navigation_service.start_guidance()
        assert commands.calls[-1] == (
            "navigation.start_guidance",
            {
                "route_session_id": "python-route-session",
                "route_id": "python-route-1",
            },
            "python-session",
        )
        state = await navigation_service.get_state(refresh=True)
        assert state["data"]["guidance_active"] is True

        valid_route = (await store.snapshot())["current_route"]
        commands.invalid_next_plan = True
        with pytest.raises(CommandError, match="missing route_session_id"):
            await navigation_service.plan_route(destination={"name": "invalid"})
        assert (await store.snapshot())["current_route"] == valid_route

    asyncio.run(scenario())

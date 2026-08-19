from __future__ import annotations

import asyncio
import shutil
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
from shsnavi_server.services import NavigationVoiceService


TEST_RUN_ROOT = Path(__file__).resolve().parent / "runtime" / uuid.uuid4().hex


@pytest.fixture
def voice_client(request: pytest.FixtureRequest) -> Iterator[TestClient]:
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
    )
    with TestClient(create_app(settings)) as client:
        yield client
    shutil.rmtree(runtime_path, ignore_errors=True)


def voice_event(
    *,
    event_id: str,
    category: str = "turn",
    timestamp: str = "2026-08-18T12:34:56.000Z",
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "voice_profile_id": "default",
        "category": category,
        "guidance_mode": "route_guidance",
        "voice_code": category,
        "voice_code_raw": 0,
        "voice_code_name": f"KNVoiceCode_{category.title()}",
        "voice_distance": "near",
        "voice_distance_raw": 3,
        "voice_distance_name": "KNVoiceDist_Near",
    }
    if category == "turn":
        data["turn"] = {
            "type": "right",
            "raw_type": 2,
            "raw_name": "KNRGCode_RightTurn",
            "node_name": "공덕오거리",
            "direction_names": ["서울역", "마포대로"],
            "angle_deg": 87,
            "target": {
                "coordinate_system": "katec",
                "x": 321000.0,
                "y": 543000.0,
                "route_offset_m": 1250,
            },
            "remaining_distance_m": 180,
        }
    return {
        "version": 1,
        "id": event_id,
        "type": "navigation.voice_guide",
        "timestamp": timestamp,
        "source": "android",
        "data": data,
    }


def receive_server_hello(websocket: Any) -> dict[str, Any]:
    message = websocket.receive_json()
    assert message["type"] == "server.hello"
    return message


def test_turn_event_is_observed_without_command_or_canonical_state_changes(
    voice_client: TestClient,
) -> None:
    event = voice_event(event_id="voice-turn-1")

    with voice_client.websocket_connect("/ws/android") as android:
        receive_server_hello(android)
        before = voice_client.get("/api/navigation/snapshot").json()

        with voice_client.websocket_connect("/ws/debug") as debug:
            assert debug.receive_json()["event"] == "snapshot"
            android.send_json(event)
            packets = [debug.receive_json(), debug.receive_json(), debug.receive_json()]

        recent = voice_client.get("/api/navigation/voice-events").json()
        commands = voice_client.get("/api/commands").json()
        after = voice_client.get("/api/navigation/snapshot").json()
        protocol_messages = voice_client.get("/api/messages?limit=30").json()[
            "messages"
        ]

        assert recent["count"] == 1
        stored = recent["events"][0]
        assert stored["id"] == "voice-turn-1"
        assert stored["event_at"] == "2026-08-18T12:34:56.000Z"
        assert stored["received_at"].endswith("Z")
        assert isinstance(stored["latency_ms"], float)
        assert stored["data"]["turn"]["type"] == "right"
        assert stored["data"]["turn"]["node_name"] == "공덕오거리"
        assert stored["raw_event"] == event
        assert any(packet["event"] == "navigation_voice_event" for packet in packets)

        assert commands == {"count": 0, "commands": []}
        assert before == after
        assert not any(
            item["direction"] == "server_to_android"
            and item["message_type"] in {"command.ack", "command.result"}
            for item in protocol_messages
        )
        raw = [
            item
            for item in protocol_messages
            if item["message_type"] == "navigation.voice_guide"
        ]
        assert len(raw) == 1
        assert raw[0]["message"] == event
        assert "category=turn" in raw[0]["summary"]


@pytest.mark.parametrize("category", ["safety", "route", "future-guidance"])
def test_extensible_categories_preserve_subtype_fields(
    voice_client: TestClient, category: str
) -> None:
    event = voice_event(event_id=f"voice-{category}", category=category)
    subtype_name = category if category in {"safety", "route"} else "future_payload"
    event["data"][subtype_name] = {
        "type": "reroute" if category == "route" else "future-semantic",
        "remaining_distance_m": 92,
        "android_future_field": {"preserved": True},
    }

    with voice_client.websocket_connect("/ws/android") as android:
        receive_server_hello(android)
        android.send_json(event)
        status = voice_client.get("/api/status").json()
        stored = voice_client.get("/api/navigation/voice-events").json()["events"][0]

        assert status["android"]["connected"] is True
        assert stored["data"]["category"] == category
        assert stored["data"][subtype_name]["android_future_field"] == {
            "preserved": True
        }


def test_malformed_voice_event_is_rejected_without_closing_websocket(
    voice_client: TestClient,
) -> None:
    malformed = voice_event(event_id="voice-invalid", timestamp="not-a-timestamp")
    missing_turn = voice_event(event_id="voice-missing-turn")
    del missing_turn["data"]["turn"]
    heartbeat = {
        "version": 1,
        "type": "client.heartbeat",
        "timestamp": "2026-08-18T12:35:00Z",
        "source": "android",
        "data": {},
    }

    with voice_client.websocket_connect("/ws/android") as android:
        receive_server_hello(android)
        android.send_json(malformed)
        android.send_json(missing_turn)
        android.send_json(heartbeat)

        status = voice_client.get("/api/status").json()
        events = voice_client.get("/api/navigation/voice-events").json()["events"]
        raw = voice_client.get(
            "/api/debug/logs?type=navigation.voice_guide&limit=10"
        ).json()

        assert status["android"]["connected"] is True
        assert status["android"]["last_heartbeat_at"] is not None
        assert status["android"]["messages_received"] == 3
        assert events == []
        assert raw["total"] == 2
        assert {item["message"]["id"] for item in raw["items"]} == {
            "voice-invalid",
            "voice-missing-turn",
        }


def test_voice_history_is_bounded_and_timestamps_are_deterministic() -> None:
    service = NavigationVoiceService(
        history_limit=2,
        clock=lambda: datetime(2026, 8, 18, 12, 34, 56, 17_000, tzinfo=timezone.utc),
    )

    async def scenario() -> None:
        first = await service.accept(
            session_id="session-a", message=voice_event(event_id="voice-1")
        )
        assert first.event_at == "2026-08-18T12:34:56.000Z"
        assert first.received_at == "2026-08-18T12:34:56.017Z"
        assert first.latency_ms == 17.0

        await service.accept(
            session_id="session-a", message=voice_event(event_id="voice-2")
        )
        await service.accept(
            session_id="session-b", message=voice_event(event_id="voice-3")
        )
        recent = await service.recent(limit=2)
        assert [event["id"] for event in recent] == ["voice-3", "voice-2"]
        assert await service.count() == 2

    asyncio.run(scenario())


def test_reconnect_does_not_replay_or_request_voice_events(
    voice_client: TestClient,
) -> None:
    with voice_client.websocket_connect("/ws/android") as first:
        receive_server_hello(first)
        first.send_json(voice_event(event_id="voice-before-reconnect"))
        assert voice_client.get("/api/navigation/voice-events").json()["count"] == 1

    with voice_client.websocket_connect("/ws/android") as second:
        receive_server_hello(second)
        outbound = [
            event
            for event in voice_client.get("/api/messages?limit=50").json()["messages"]
            if event["direction"] == "server_to_android"
        ]
        assert all(
            event["message_type"]
            not in {"navigation.voice_guide", "command.request"}
            for event in outbound
        )
        assert voice_client.get("/api/commands").json()["count"] == 0
        assert voice_client.get("/api/navigation/voice-events").json()["count"] == 1


def test_debug_console_contains_voice_event_observer(voice_client: TestClient) -> None:
    page = voice_client.get("/debug")
    script = voice_client.get("/static/debug.js")

    assert page.status_code == 200
    assert "VOICE EVENTS" in page.text
    assert 'data-tab="voice"' in page.text
    assert "/api/navigation/voice-events" in script.text
    assert "navigation_voice_event" in script.text

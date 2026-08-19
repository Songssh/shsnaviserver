from __future__ import annotations

import asyncio
import shutil
import subprocess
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
from shsnavi_server.core.message_store import MessageStore


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_structured_store_is_bounded_newest_first_filterable_and_serializable() -> None:
    async def scenario() -> None:
        store = MessageStore(max_items=4)
        request = {
            "version": 1,
            "type": "command.request",
            "source": "vehicle_server",
            "data": {
                "command_id": "cmd-related",
                "action": "places.search",
                "params": {"query": "서울역"},
            },
        }
        await store.add(
            kind="message",
            session_id="session-old",
            remote_ip=None,
            message={"type": "client.heartbeat", "data": {}},
        )
        await store.add(
            kind="message",
            session_id="session-current",
            remote_ip=None,
            direction="server_to_android",
            message=request,
        )
        await store.add(
            kind="message",
            session_id="session-current",
            remote_ip=None,
            message={
                "type": "command.ack",
                "data": {"command_id": "cmd-related", "accepted": True},
            },
        )
        await store.add(
            kind="message",
            session_id="session-current",
            remote_ip=None,
            message={
                "type": "command.result",
                "data": {
                    "command_id": "cmd-related",
                    "action": "places.search",
                    "status": "ok",
                    "result": {"places": []},
                },
            },
        )
        unsafe = await store.add(
            kind="message",
            session_id="session-current",
            remote_ip=None,
            message={"type": "debug.unsafe", "data": {"value": {1, 2}}},
        )

        assert await store.count() == 4
        assert unsafe["serialization_error"]
        assert isinstance(unsafe["payload"]["value"], list)

        first_page = await store.query(page=1, limit=2)
        second_page = await store.query(page=2, limit=2)
        assert [item["seq"] for item in first_page["items"]] == [5, 4]
        assert [item["seq"] for item in second_page["items"]] == [3, 2]
        assert first_page["retained"] == 4
        assert first_page["total_pages"] == 2

        related = await store.query(
            command_id="cmd-related",
            action="places.search",
            session_id="session-current",
        )
        assert [item["message_type"] for item in related["items"]] == [
            "command.result",
            "command.ack",
            "command.request",
        ]
        assert all(item["action"] == "places.search" for item in related["items"])
        assert (await store.query(search="서울역"))["total"] == 1
        assert (await store.query(direction="server_to_android"))["total"] == 1

    asyncio.run(scenario())


def test_debug_log_query_validation_and_pagination(tmp_path: Path) -> None:
    settings = Settings(
        project_root=tmp_path,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(),
        debug=DebugSettings(memory_event_limit=3),
        logging=LoggingSettings(directory=tmp_path / "logs"),
        capture=CaptureSettings(directory=tmp_path / "captures"),
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/debug/logs?page=0").status_code == 422
        assert client.get("/api/debug/logs?limit=4").status_code == 422
        assert client.get("/api/debug/logs?level=verbose").status_code == 422
        assert client.get("/api/debug/logs?direction=sideways").status_code == 422

        with client.websocket_connect("/ws/android") as websocket:
            websocket.receive_json()
            for sequence in range(4):
                websocket.send_json(
                    {
                        "type": "debug.sequence",
                        "source": "android",
                        "data": {"sequence": sequence},
                    }
                )
            payload = client.get("/api/debug/logs?limit=2&page=1").json()
            assert payload["retained"] == 3
            assert payload["total"] == 3
            assert payload["total_pages"] == 2
            assert [item["payload"]["sequence"] for item in payload["items"]] == [
                3,
                2,
            ]


def test_debug_console_static_contract_and_javascript_syntax() -> None:
    html = (PROJECT_ROOT / "shsnavi_server" / "web" / "debug.html").read_text(
        encoding="utf-8"
    )
    script_path = PROJECT_ROOT / "shsnavi_server" / "web" / "debug.js"
    script = script_path.read_text(encoding="utf-8")
    guided_path = PROJECT_ROOT / "shsnavi_server" / "web" / "guided-testing.js"

    for tab in ["COMMAND", "STATE", "LOGS", "RAW PROTOCOL"]:
        assert tab in html
    for action in [
        "places.search",
        "navigation.plan_route",
        "navigation.start_guidance",
        "navigation.stop_guidance",
        "navigation.clear_route",
        "navigation.get_state",
    ]:
        assert action in script

    assert 'body: { payload: exactPayload }' in script
    assert '$("request-preview").textContent = pretty(exactPayload)' in script
    assert '"/api/debug/commands"' in script
    assert '"/api/android/send"' in script
    assert "/api/debug/logs?" in script
    assert "window.scrollTo" not in script
    assert "scrollIntoView" not in script
    assert "state.logs.page = 1" in script
    assert "newCount" in script
    assert "/static/guided-testing.js" in html
    assert "TEST CONTEXT" in html
    assert "GUIDED RESULT" in html

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not available for JavaScript syntax validation")
    for checked_path in [guided_path, script_path]:
        result = subprocess.run(
            [node, "--check", str(checked_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_guided_testing_context_helpers() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not available for Guided Testing helper validation")
    guided_path = PROJECT_ROOT / "shsnavi_server" / "web" / "guided-testing.js"
    program = r"""
const assert = require("node:assert/strict");
const guided = require(process.argv[1]);

const place = {
  name: "서울역",
  address: "서울 용산구",
  provider: "mock",
  provider_place_id: "seoul-station",
  latitude: "37.5547",
  longitude: 126.9706,
  unsupported: "must not leak",
};
assert.deepEqual(guided.destinationFromPlace(place), {
  name: "서울역",
  address: "서울 용산구",
  provider: "mock",
  provider_place_id: "seoul-station",
  latitude: 37.5547,
  longitude: 126.9706,
});
assert.equal(guided.destinationFromPlace(null), null);

const lifecycle = {
  action: "places.search",
  state: "COMPLETED",
  result: { result: { places: [place, null] } },
};
assert.equal(guided.placesFromLifecycle(lifecycle).length, 1);
assert.deepEqual(guided.placesFromLifecycle({ action: "places.search", state: "FAILED" }), []);

const selectedDestination = guided.destinationFromPlace(place);
const setup = guided.formSetup(
  "navigation.plan_route",
  { selectedDestination },
  { strategy: "recommended", present_ui: false },
);
assert.deepEqual(setup.values.destination, selectedDestination);
assert.equal(setup.sources["destination.name"], "SELECTED PLACE");
assert.equal(setup.sources.strategy, "DEFAULT");

const routeSetup = guided.formSetup(
  "navigation.start_guidance",
  { currentRoute: { route_session_id: "session-a", selected_route_id: "route-1" } },
  {},
);
assert.deepEqual(routeSetup.values, { route_session_id: "session-a", route_id: "route-1" });
assert.equal(routeSetup.sources.route_id, "CURRENT ROUTE");
assert.equal(guided.readinessForAction("navigation.start_guidance", {}).label, "NO CURRENT ROUTE");
assert.equal(guided.readinessForAction("navigation.stop_guidance", { guidanceActive: false }).tone, "warning");
"""
    result = subprocess.run(
        [node, "-e", program, str(guided_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Any

import websockets

DEFAULT_URL = "ws://127.0.0.1:8765/ws/android"
CAPABILITIES = [
    "places.search",
    "navigation.plan_route",
    "navigation.start_guidance",
    "navigation.stop_guidance",
    "navigation.clear_route",
    "navigation.get_state",
]


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def envelope(message_type: str, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": 1,
        "id": str(uuid.uuid4()),
        "type": message_type,
        "timestamp": timestamp(),
        "source": "android",
        "data": data,
    }


class Transport:
    def __init__(self, socket: Any) -> None:
        self.socket = socket
        self._send_lock = asyncio.Lock()

    async def send(self, message: dict[str, Any]) -> None:
        async with self._send_lock:
            await self.socket.send(json.dumps(message, ensure_ascii=False))


class MockNavigation:
    def __init__(self) -> None:
        self.mode = "idle"
        self.guidance_active = False
        self.destination: dict[str, Any] | None = None
        self.route_session_id: str | None = None
        self.selected_route_id: str | None = None
        self.routes: list[dict[str, Any]] = []

    def state(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "mode": self.mode,
            "guidance_active": self.guidance_active,
        }
        if self.destination is not None:
            data["destination"] = dict(self.destination)
        if self.route_session_id is not None:
            data["route_session_id"] = self.route_session_id
        if self.selected_route_id is not None:
            data["selected_route_id"] = self.selected_route_id
        return data

    def plan(self, destination: dict[str, Any]) -> dict[str, Any]:
        self.mode = "route_planned"
        self.guidance_active = False
        self.destination = dict(destination)
        self.route_session_id = f"mock-session-{uuid.uuid4().hex[:12]}"
        self.selected_route_id = "mock-route-1"
        self.routes = [
            {
                "route_id": self.selected_route_id,
                "strategy": "recommended",
                "distance_m": 12400,
                "duration_seconds": 1860,
            }
        ]
        return {
            "route_session_id": self.route_session_id,
            "selected_route_id": self.selected_route_id,
            "routes": list(self.routes),
        }

    def start(self, params: dict[str, Any]) -> dict[str, Any] | None:
        if (
            self.route_session_id is None
            or params.get("route_session_id") != self.route_session_id
            or params.get("route_id") != self.selected_route_id
        ):
            return None
        self.mode = "guidance"
        self.guidance_active = True
        return self.state()

    def stop(self) -> dict[str, Any] | None:
        if not self.guidance_active:
            return None
        self.mode = "route_planned"
        self.guidance_active = False
        return self.state()

    def clear(self) -> dict[str, Any] | None:
        if self.guidance_active:
            return None
        self.mode = "idle"
        self.guidance_active = False
        self.destination = None
        self.route_session_id = None
        self.selected_route_id = None
        self.routes = []
        return self.state()


async def heartbeat_loop(transport: Transport, interval: float) -> None:
    while True:
        await transport.send(envelope("client.heartbeat", {}))
        await asyncio.sleep(interval)


async def location_loop(transport: Transport, interval: float) -> None:
    sequence = 0
    while True:
        await transport.send(
            envelope(
                "navigation.location",
                {
                    "latitude": round(37.501000 + sequence * 0.0000105, 6),
                    "longitude": round(127.020000 + sequence * 0.0000055, 6),
                    "speed_mps": round(8.2 + (sequence % 8) * 0.12, 2),
                    "bearing_deg": round((180.0 + sequence * 1.5) % 360, 1),
                    "accuracy_m": 4.0,
                },
            )
        )
        sequence += 1
        await asyncio.sleep(interval)


async def send_ack(
    transport: Transport,
    command_id: Any,
    *,
    accepted: bool,
    error: dict[str, Any] | None = None,
) -> None:
    data: dict[str, Any] = {"command_id": command_id, "accepted": accepted}
    if error is not None:
        data["error"] = error
    await transport.send(envelope("command.ack", data))


async def send_result(
    transport: Transport,
    command_id: Any,
    action: Any,
    result: dict[str, Any],
) -> None:
    await transport.send(
        envelope(
            "command.result",
            {
                "command_id": command_id,
                "action": action,
                "status": "ok",
                "result": result,
            },
        )
    )


async def command_receive_loop(
    transport: Transport, navigation: MockNavigation, result_delay: float
) -> None:
    async for raw_message in transport.socket:
        try:
            message = json.loads(raw_message)
        except (json.JSONDecodeError, TypeError):
            print(f"Received non-JSON server message: {raw_message!r}")
            continue
        message_type = message.get("type") if isinstance(message, dict) else None
        print(f"Received Server -> Android: {message_type or 'json.value'}")
        if message_type != "command.request":
            continue

        data = message.get("data") if isinstance(message.get("data"), dict) else {}
        command_id = data.get("command_id")
        action = data.get("action")
        params = data.get("params") if isinstance(data.get("params"), dict) else {}
        if action not in CAPABILITIES:
            await send_ack(
                transport,
                command_id,
                accepted=False,
                error={
                    "code": "UNSUPPORTED_ACTION",
                    "message": f"Mock Android does not support action '{action}'",
                },
            )
            continue

        result: dict[str, Any] | None = None
        state_changed = False
        error: dict[str, Any] | None = None
        if action == "places.search":
            query = str(params.get("query") or "place")
            result = {
                "places": [
                    {
                        "provider": "mock",
                        "provider_place_id": "mock-seoul-station",
                        "name": f"Mock {query}",
                        "address": "Mock Address",
                        "latitude": 37.5547,
                        "longitude": 126.9706,
                    }
                ]
            }
        elif action == "navigation.plan_route":
            destination = params.get("destination")
            if isinstance(destination, dict):
                result = navigation.plan(destination)
                state_changed = True
            else:
                error = {"code": "NOT_READY", "message": "Destination is missing"}
        elif action == "navigation.start_guidance":
            result = navigation.start(params)
            state_changed = result is not None
            if result is None:
                error = {
                    "code": "NOT_READY",
                    "message": "Route session or selected route does not match",
                }
        elif action == "navigation.stop_guidance":
            result = navigation.stop()
            state_changed = result is not None
            if result is None:
                error = {"code": "NOT_READY", "message": "Guidance is not active"}
        elif action == "navigation.clear_route":
            result = navigation.clear()
            state_changed = result is not None
            if result is None:
                error = {"code": "BUSY", "message": "Stop guidance before clearing"}
        elif action == "navigation.get_state":
            result = navigation.state()

        if error is not None:
            await send_ack(transport, command_id, accepted=False, error=error)
            print(f"Rejected command: command_id={command_id} action={action}")
            continue

        await send_ack(transport, command_id, accepted=True)
        print(f"Acknowledged command: command_id={command_id} action={action}")
        await asyncio.sleep(result_delay)
        await send_result(transport, command_id, action, result or {})
        if state_changed:
            await transport.send(envelope("navigation.state", navigation.state()))
        print(f"Completed command: command_id={command_id} action={action}")


async def run(args: argparse.Namespace) -> None:
    print(f"Connecting to {args.url}")
    async with websockets.connect(args.url) as socket:
        raw_hello = await asyncio.wait_for(socket.recv(), timeout=5)
        server_hello = json.loads(raw_hello)
        if server_hello.get("type") != "server.hello":
            raise RuntimeError(f"Expected server.hello, received: {server_hello!r}")
        hello_data = server_hello.get("data", {})
        print("Connected")
        print("server.hello:")
        print(f"  server_version: {hello_data.get('server_version')}")
        print(f"  protocol_version: {hello_data.get('protocol_version')}")
        print(f"  session_id: {hello_data.get('session_id')}")

        transport = Transport(socket)
        navigation = MockNavigation()
        await transport.send(
            envelope(
                "client.hello",
                {
                    "device_name": "Mock Galaxy Tab",
                    "manufacturer": "SHSNavi Tools",
                    "model": "MOCK-ANDROID-01",
                    "android_version": "15",
                    "app_version": "0.4-mock",
                },
            )
        )
        await transport.send(envelope("client.capabilities", {"actions": CAPABILITIES}))
        await transport.send(envelope("navigation.state", navigation.state()))
        print("Sending capabilities, navigation state, heartbeat, and location telemetry")

        tasks = [
            asyncio.create_task(
                heartbeat_loop(transport, args.heartbeat_interval), name="heartbeat"
            ),
            asyncio.create_task(
                location_loop(transport, args.location_interval), name="location"
            ),
            asyncio.create_task(
                command_receive_loop(transport, navigation, args.command_result_delay),
                name="commands",
            ),
        ]
        try:
            if args.duration is None:
                await tasks[-1]
            else:
                await asyncio.sleep(args.duration)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Development-only mock Android navigation client for SHSNavi"
    )
    parser.add_argument("url", nargs="?", default=DEFAULT_URL)
    parser.add_argument("--heartbeat-interval", type=float, default=5.0)
    parser.add_argument("--location-interval", type=float, default=1.0)
    parser.add_argument("--command-result-delay", type=float, default=0.25)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional run duration in seconds; default runs until Ctrl+C",
    )
    return parser.parse_args()


def main() -> None:
    try:
        asyncio.run(run(parse_args()))
    except KeyboardInterrupt:
        print("\nMock Android stopped")


if __name__ == "__main__":
    main()

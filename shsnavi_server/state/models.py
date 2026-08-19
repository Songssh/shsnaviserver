from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


NavigationMode = Literal["idle", "route_planned", "guidance"]
LocationSource = Literal["origin", "matched", "android", "fallback"]
ManeuverType = Literal[
    "start",
    "destination",
    "waypoint",
    "straight",
    "left",
    "right",
    "u_turn",
    "slight_left",
    "slight_right",
    "keep_left",
    "keep_right",
    "exit",
    "exit_left",
    "exit_right",
    "enter",
    "enter_left",
    "enter_right",
    "lane_change_left",
    "lane_change_right",
    "ferry_entrance",
    "ferry_exit",
    "roundabout",
    "rotary",
    "tunnel",
    "tollgate",
    "unknown",
]
SafetyType = Literal[
    "section_speed_camera",
    "signal_speed_camera",
    "speed_camera",
    "signal_camera",
    "bus_lane_camera",
    "parking_camera",
    "traffic_collection_camera",
    "camera",
    "school_zone",
    "speed_bump",
    "railroad_crossing",
    "sharp_turn",
    "caution",
]


class _SnapshotSection(BaseModel):
    """A Protocol v1 section that keeps future Android fields losslessly."""

    model_config = ConfigDict(extra="allow")


class NavigationLocation(_SnapshotSection):
    latitude: float
    longitude: float
    source: LocationSource
    trusted: bool
    age_ms: int = Field(ge=0)


class NavigationMotion(_SnapshotSection):
    speed_kmh: float | None = None
    speed_trusted: bool
    heading_deg: float | None = None
    heading_trusted: bool
    altitude_m: float | None = None


class NavigationRoad(_SnapshotSection):
    name: str | None = None
    traffic_state: Any | None = None
    traffic_state_raw: int | None = None
    traffic_speed_kmh: float | None = None


class NavigationDestination(_SnapshotSection):
    name: str
    address: str | None = None
    latitude: float | None = None
    longitude: float | None = None


class NavigationRoute(_SnapshotSection):
    remaining_distance_m: int | None = None
    remaining_time_sec: int | None = None
    total_distance_m: int | None = None
    total_time_sec: int | None = None


class ManeuverPoint(_SnapshotSection):
    type: ManeuverType
    raw_type: int
    name: str | None = None
    toward: str | None = None
    distance_m: int | None = None


class NavigationManeuver(_SnapshotSection):
    current: ManeuverPoint | None = None
    next: ManeuverPoint | None = None


class SafetyEvent(_SnapshotSection):
    type: SafetyType
    raw_type: int
    distance_m: int | None = None
    speed_limit_kmh: int | None = None


class NavigationSafety(_SnapshotSection):
    speed_limit_kmh: int | None = None
    speeding: bool | None = None
    upcoming: list[SafetyEvent]


class NavigationLane(_SnapshotSection):
    available: bool
    recommended: list[int]
    total: int = Field(ge=0)


class NavigationSnapshot(_SnapshotSection):
    """Canonical SHSNavi Android Protocol v1 navigation snapshot.

    Optional fields use ``None`` only as their construction default. Calling
    :meth:`as_dict` excludes fields that Android omitted while retaining
    explicit ``False``, numeric zero, empty arrays, and empty objects.
    """

    mode: NavigationMode
    guidance_active: bool
    location: NavigationLocation | None = None
    motion: NavigationMotion | None = None
    road: NavigationRoad | None = None
    destination: NavigationDestination | None = None
    route: NavigationRoute | None = None
    maneuver: NavigationManeuver | None = None
    safety: NavigationSafety | None = None
    lane: NavigationLane | None = None
    route_session_id: str | None = None
    selected_route_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_unset=True)


@dataclass(frozen=True, slots=True)
class LatestLocation:
    data: dict[str, Any]
    received_at: str
    android_session_id: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "data": dict(self.data),
            "received_at": self.received_at,
            "android_session_id": self.android_session_id,
        }


@dataclass(frozen=True, slots=True)
class NavigationStateSnapshot:
    data: NavigationSnapshot
    received_at: str
    android_session_id: str
    source: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "data": self.data.as_dict(),
            "received_at": self.received_at,
            "android_session_id": self.android_session_id,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class CurrentRouteContext:
    destination: dict[str, Any]
    route_session_id: str
    selected_route_id: str
    routes: list[Any] | None
    planned_at: str
    android_session_id: str
    raw_result: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "destination": dict(self.destination),
            "route_session_id": self.route_session_id,
            "selected_route_id": self.selected_route_id,
            "routes": list(self.routes) if self.routes is not None else None,
            "planned_at": self.planned_at,
            "android_session_id": self.android_session_id,
            "raw_result": dict(self.raw_result),
        }

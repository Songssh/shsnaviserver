from __future__ import annotations

import re
from typing import Any

from .situation import VoiceSituation


_TOKEN_PATTERN = re.compile(r"[^a-z0-9]+")
_DOMAIN_BY_CATEGORY = {
    "turn": "maneuver",
    "safety": "safety",
    "route": "route",
}
_CONTEXT_KEYS = (
    "description",
    "label",
    "raw_name",
    "road_name",
    "route_name",
    "speed_limit",
    "speed_limit_kph",
    "remaining_time_sec",
)


def _token(value: Any, *, fallback: str = "unknown") -> str:
    if not isinstance(value, str) or not value.strip():
        return fallback
    normalized = _TOKEN_PATTERN.sub("_", value.strip().casefold()).strip("_")
    return normalized or fallback


class VoiceSituationResolver:
    """Deterministically converts a validated voice event into a compact key."""

    def resolve(self, data: dict[str, Any]) -> VoiceSituation:
        category = _token(data.get("category"))
        domain = _DOMAIN_BY_CATEGORY.get(category, category)
        raw_subtype = data.get(category)
        subtype = raw_subtype if isinstance(raw_subtype, dict) else {}

        action = _token(
            subtype.get("type")
            or subtype.get("code")
            or subtype.get("event")
            or subtype.get("name")
            or data.get("voice_code")
        )
        timing = _token(data.get("voice_distance"))
        remaining = subtype.get("remaining_distance_m", data.get("remaining_distance_m"))
        if isinstance(remaining, bool) or not isinstance(remaining, int):
            remaining = None

        directions = subtype.get("direction_names")
        direction_names = (
            tuple(str(item) for item in directions if isinstance(item, str))
            if isinstance(directions, list)
            else ()
        )
        node_name = subtype.get("node_name")
        if not isinstance(node_name, str) or not node_name.strip():
            node_name = None

        context: list[tuple[str, str | int | float | bool]] = []
        for key in _CONTEXT_KEYS:
            value = subtype.get(key)
            if isinstance(value, str):
                value = value.strip()
                if value:
                    context.append((key, value))
            elif isinstance(value, (int, float, bool)):
                context.append((key, value))

        return VoiceSituation(
            domain=domain,
            action=action,
            timing=timing,
            situation_key=f"{domain}.{action}.{timing}",
            remaining_distance_m=remaining,
            node_name=node_name,
            direction_names=direction_names,
            source_category=category,
            context=tuple(context),
        )

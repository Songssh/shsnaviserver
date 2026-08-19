from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VoiceSituation:
    domain: str
    action: str
    timing: str
    situation_key: str
    remaining_distance_m: int | None = None
    node_name: str | None = None
    direction_names: tuple[str, ...] = ()
    source_category: str = "unknown"
    context: tuple[tuple[str, str | int | float | bool], ...] = ()

from __future__ import annotations

import re
from typing import Any


_EXPLICIT_CELL_TARGET = re.compile(
    r"^(?:cell\s+)?([+-]?\d+)\s*(?:,\s*|\s+)([+-]?\d+)$",
    re.IGNORECASE,
)
_RELATIVE_CELL_TARGET = re.compile(
    r"^(\d+)\s+cells?\s+(north|south|east|west)\s+of\s+(.+)$",
    re.IGNORECASE,
)


def resolve_location_id(state: dict[str, Any], value: Any) -> str | None:
    if not isinstance(value, str):
        return None

    locations = state.get("locations", [])
    entries: list[tuple[str | None, Any]] = []
    if isinstance(locations, list):
        entries = [(None, location) for location in locations]
    elif isinstance(locations, dict):
        entries = [
            (key if isinstance(key, str) else None, location)
            for key, location in locations.items()
        ]

    for key, location in entries:
        if not isinstance(location, dict):
            continue
        location_id = location.get("id")
        if location_id == value:
            return value
        if location_id is None and key == value:
            return value

    value_folded = value.casefold()
    for key, location in entries:
        if not isinstance(location, dict):
            continue
        location_id = location.get("id")
        if not isinstance(location_id, str):
            location_id = key
        name = location.get("name")
        if (
            isinstance(location_id, str)
            and isinstance(name, str)
            and name.casefold() == value_folded
        ):
            return location_id
    return None


def resolve_cell_target(
    state: dict[str, Any],
    value: Any,
) -> tuple[int, int] | None:
    if not isinstance(value, str):
        return None

    target = value.strip().rstrip(".!?").strip()
    explicit = _EXPLICIT_CELL_TARGET.fullmatch(target)
    if explicit is not None:
        return int(explicit.group(1)), int(explicit.group(2))

    relative = _RELATIVE_CELL_TARGET.fullmatch(target)
    if relative is None:
        return None

    distance = int(relative.group(1))
    if distance < 1:
        return None

    reference = relative.group(3).strip().rstrip(".!?").strip()
    normalized_reference = _normalize_location_reference(reference)
    matches = [
        (location_id, location)
        for location_id, location in _location_entries(state)
        if (
            _normalize_location_reference(location_id) == normalized_reference
            or _normalize_location_reference(
                str(location.get("name", ""))
            ) == normalized_reference
        )
    ]
    if len(matches) != 1:
        return None

    coordinates = matches[0][1].get("coordinates")
    if not isinstance(coordinates, dict):
        return None
    x, y = coordinates.get("x"), coordinates.get("y")
    if type(x) is not int or type(y) is not int:
        return None

    direction = relative.group(2).casefold()
    offsets = {
        "north": (0, 1),
        "south": (0, -1),
        "east": (1, 0),
        "west": (-1, 0),
    }
    dx, dy = offsets[direction]
    return x + dx * distance, y + dy * distance


def _location_entries(
    state: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    locations = state.get("locations", [])
    if isinstance(locations, list):
        return [
            (str(location.get("id", "")), location)
            for location in locations
            if isinstance(location, dict)
        ]
    if isinstance(locations, dict):
        return [
            (str(location.get("id", key)), location)
            for key, location in locations.items()
            if isinstance(location, dict)
        ]
    return []


def _normalize_location_reference(value: str) -> str:
    normalized = value.strip().casefold()
    if normalized.startswith("the "):
        normalized = normalized[4:].strip()
    return normalized

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from environment_content import (
    ENVIRONMENT_STATS,
    EnvironmentContent,
    load_environment_content,
)
from road_network import _stable_hash


ENVIRONMENT_PROFILE_VERSION = 2
_BUILT_OVER_LOCATION_TYPES = {"paved_lot", "apartment", "industrial"}


class EnvironmentProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    soil: float = Field(ge=0.0, le=1.0)
    water_access: float = Field(ge=0.0, le=1.0)
    cold: float = Field(ge=0.0, le=1.0)
    contamination: float = Field(ge=0.0, le=1.0)


def _fraction(seed: int, namespace: str) -> float:
    return int(_stable_hash(f"{seed}:{namespace}"), 16) / 16**12


def _district_profile(
    district: dict[str, Any],
    seed: int,
    content: EnvironmentContent,
) -> dict[str, float]:
    existing = district.get("environment")
    if isinstance(existing, dict):
        try:
            return EnvironmentProfile.model_validate(existing).model_dump()
        except ValidationError:
            pass

    role = str(district.get("role", "default")).casefold()
    ranges = content.district_profiles.get(
        role,
        content.district_profiles["default"],
    )
    profile: dict[str, float] = {}
    for stat in ENVIRONMENT_STATS:
        value_range = getattr(ranges, stat)
        fraction = _fraction(seed, f"district-environment:{district.get('id')}:{stat}")
        profile[stat] = round(
            value_range.minimum
            + fraction * (value_range.maximum - value_range.minimum),
            4,
        )
    return EnvironmentProfile.model_validate(profile).model_dump()


def _river_cells(rivers: list[dict[str, Any]]) -> list[tuple[int, int]]:
    cells = []
    for river in rivers:
        raw_cells = river.get("cells")
        if not isinstance(raw_cells, list):
            continue
        for cell in raw_cells:
            if (
                isinstance(cell, list)
                and len(cell) == 2
                and all(isinstance(value, int) for value in cell)
            ):
                cells.append((cell[0], cell[1]))
    return cells


def environment_profile_for_coordinates(
    coordinates: Any,
    district: dict[str, Any],
    location_type: str,
    rivers: list[dict[str, Any]],
    content: EnvironmentContent | None = None,
    *,
    river_cells: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    active_content = content or load_environment_content()
    return _environment_profile_for_coordinates(
        coordinates,
        district,
        location_type,
        river_cells if river_cells is not None else _river_cells(rivers),
        active_content,
    )


def _environment_profile_for_coordinates(
    coordinates: Any,
    district: dict[str, Any],
    location_type: str,
    river_cells: list[tuple[int, int]],
    content: EnvironmentContent,
) -> dict[str, Any]:
    district_environment = district.get("environment")
    if not isinstance(district_environment, dict):
        raise ValueError(
            f"District {district.get('id')!r} has no environment profile."
        )
    base = dict(district_environment)
    normalized_type = location_type.casefold()
    modifier = content.location_type_modifiers.get(normalized_type)
    if modifier is not None:
        for stat in ENVIRONMENT_STATS:
            base[stat] += getattr(modifier, stat)

    coordinate = coordinates if isinstance(coordinates, dict) else {}
    x, y = coordinate.get("x"), coordinate.get("y")
    distance = None
    if isinstance(x, int) and isinstance(y, int) and river_cells:
        distance = min(
            abs(x - cell_x) + abs(y - cell_y)
            for cell_x, cell_y in river_cells
        )
        for override in content.river_distance_overrides:
            if distance <= override.maximum_distance_cells:
                base["water_access"] += override.water_access_delta
                is_built_over = normalized_type in _BUILT_OVER_LOCATION_TYPES
                if modifier is not None and modifier.soil < 0.0:
                    is_built_over = True
                if not is_built_over:
                    base["soil"] += override.soil_delta
                break

    return {
        **EnvironmentProfile.model_validate({
            stat: max(0.0, min(1.0, base[stat]))
            for stat in ENVIRONMENT_STATS
        }).model_dump(),
        "riverDistance": distance,
    }


def apply_environment_profiles(
    districts: list[dict[str, Any]],
    locations: list[dict[str, Any]],
    rivers: list[dict[str, Any]],
    seed: int,
    content: EnvironmentContent | None = None,
) -> None:
    active_content = content or load_environment_content()
    district_by_id: dict[str, dict[str, Any]] = {}
    for district in sorted(districts, key=lambda item: str(item.get("id", ""))):
        district_id = str(district.get("id", ""))
        if not district_id:
            continue
        district["environment"] = _district_profile(
            district,
            seed,
            active_content,
        )
        district_by_id[district_id] = district

    cells = _river_cells(rivers)
    for location in sorted(locations, key=lambda item: str(item.get("id", ""))):
        district = district_by_id.get(str(location.get("district", "")))
        if district is None:
            continue
        location["environment"] = environment_profile_for_coordinates(
            location.get("coordinates", {}),
            district,
            str(location.get("type", "")),
            rivers,
            active_content,
            river_cells=cells,
        )

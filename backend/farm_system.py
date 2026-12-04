from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from calendar_data import calendar_for_day
from crops_content import CropDefinition, CropsContent, load_crops_content
from factor_library import FactorLibrary, get_library
from plan_features import PlanFeatures


_ENVIRONMENT_STATS = ("soil", "water_access", "cold")


@dataclass(frozen=True)
class FarmFactorAction:
    actionType: str
    actor: str
    target: str
    parameters: dict[str, Any]


def resolve_farm_size(value: Any, content: CropsContent | None = None) -> int:
    rules = (content or load_crops_content()).farms
    if value is None:
        return rules.size_levels.get("small", rules.minimum_size)
    if isinstance(value, bool):
        raise ValueError("Farm size must be small, medium, large, or a supported integer.")
    if isinstance(value, int):
        size = value
    elif isinstance(value, str):
        normalized = value.strip().casefold()
        size = rules.size_levels.get(normalized)
        if size is None:
            raise ValueError(
                f"Unknown farm size {value!r}; choose one of "
                f"{', '.join(rules.size_levels)}."
            )
    else:
        raise ValueError("Farm size must be small, medium, large, or a supported integer.")
    if not rules.minimum_size <= size <= rules.maximum_size:
        raise ValueError(
            f"Farm size must be between {rules.minimum_size} and {rules.maximum_size}."
        )
    return size


def crop_fit(
    crop: CropDefinition,
    environment: Any,
    season: str,
    content: CropsContent | None = None,
) -> tuple[bool, float, str | None]:
    farm_rules = (content or load_crops_content()).farms
    if not isinstance(environment, dict):
        return False, 0.0, "The location has no effective environment profile."
    scores: list[float] = []
    for stat in _ENVIRONMENT_STATS:
        value = environment.get(stat)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            return False, 0.0, f"The location has no valid {stat} environment value."
        allowed = getattr(crop.allowed_environment, stat)
        numeric_value = float(value)
        if not allowed.minimum <= numeric_value <= allowed.maximum:
            return (
                False,
                0.0,
                f"{crop.name} requires {stat} between {allowed.minimum:.2f} "
                f"and {allowed.maximum:.2f}; this location has {numeric_value:.2f}.",
            )
        span = allowed.maximum - allowed.minimum
        if span == 0:
            scores.append(1.0)
        else:
            midpoint = (allowed.minimum + allowed.maximum) / 2
            scores.append(
                max(
                    farm_rules.minimum_environment_fit,
                    1.0 - abs(numeric_value - midpoint) / (span / 2),
                )
            )
    if season not in crop.allowed_environment.seasons:
        allowed_seasons = ", ".join(crop.allowed_environment.seasons)
        return (
            False,
            0.0,
            f"{crop.name} can only be planted in {allowed_seasons}; "
            f"the current season is {season}.",
        )
    return True, sum(scores) / len(scores), None


def farm_quality(
    crop: CropDefinition,
    plan_features: PlanFeatures | None,
    content: CropsContent | None = None,
) -> float:
    rules = (content or load_crops_content()).farms
    multiplier = 1.0
    if plan_features is not None:
        if plan_features.hasFallback:
            multiplier += rules.fallback_quality_bonus
        multiplier += min(
            rules.maximum_countermeasure_bonus,
            len(plan_features.countermeasures)
            * rules.countermeasure_quality_bonus,
        )
        planned_items = {
            " ".join(item.replace("_", " ").casefold().split())
            for item in plan_features.itemsPlanned
        }
        if any(
            " ".join(term.replace("_", " ").casefold().split()) in planned_items
            for term in rules.planned_tool_terms
        ):
            multiplier += rules.planned_tools_quality_bonus
    return round(
        min(
            rules.maximum_quality,
            crop.base_quality * multiplier,
        ),
        4,
    )


def stable_farm_id(seed: int, action_id: str, location_id: str, crop_id: str) -> str:
    digest = hashlib.sha256(
        f"{seed}:farm:{action_id}:{location_id}:{crop_id}".encode("utf-8")
    ).hexdigest()
    return f"farm_{digest[:20]}"


def farm_daily_harvest(
    farm: dict[str, Any],
    location: dict[str, Any],
    state: dict[str, Any],
    *,
    day: int,
    seed: int,
    content: CropsContent | None = None,
    library: FactorLibrary | None = None,
) -> int:
    if farm.get("status") == "failed":
        return 0
    crops = content or load_crops_content()
    crop = crops.crop_by_id(str(farm.get("crop", "")))
    if crop is None:
        raise ValueError(f"Farm {farm.get('id')!r} references an unknown crop.")
    farm_size = resolve_farm_size(farm.get("size"), crops)

    season = str(calendar_for_day(day)["currentSeason"])
    fits, environment_fit, _ = crop_fit(
        crop,
        location.get("environment"),
        season,
        crops,
    )
    if not fits:
        farm["status"] = "dormant"
        return 0
    farm["status"] = "growing"

    active_library = library or get_library()
    factor_state = dict(state)
    factor_state["currentDay"] = day
    action = FarmFactorAction(
        actionType="farm_tick",
        actor="",
        target=str(location.get("id", "")),
        parameters={},
    )
    context = active_library.make_context(factor_state, action)
    factors = active_library.evaluate_factors(
        factor_state,
        action,
        context,
        step_kind="farm",
        rules="current",
    )
    failure_chance = crop.daily_failure_chance
    failure_chance += sum(
        delta if factor.role == "modifier" else -delta
        for factor, delta in factors
    )
    failure_chance = max(0.0, min(1.0, failure_chance))
    digest = hashlib.sha256(
        f"{seed}:farm-failure:{farm.get('id')}:{day}".encode("utf-8")
    ).digest()
    failure_roll = int.from_bytes(digest[:8], "big") / 2**64
    if failure_roll < failure_chance:
        farm["status"] = "failed"
        return 0

    yield_factor_values = {
        "size": float(farm_size),
        "quality": float(farm.get("quality", crop.base_quality)),
        "season": crop.season_yield_multipliers[season],
        "environment_fit": environment_fit,
    }
    raw_yield = crop.base_yield_per_size
    for factor in crop.yield_factors:
        raw_yield *= yield_factor_values[factor.source] * factor.multiplier
    return max(0, math.floor(raw_yield + 0.5))

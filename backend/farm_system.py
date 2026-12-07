from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from calendar_data import calendar_for_day, load_calendar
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
    if not isinstance(environment, dict):
        return False, 0.0, "The location has no effective environment profile."
    fit_score = 1.0
    for stat in _ENVIRONMENT_STATS:
        value = environment.get(stat)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            return False, 0.0, f"The location has no valid {stat} environment value."
        suitability = getattr(crop.allowed_environment, stat)
        numeric_value = float(value)
        possible = suitability.possible
        comfortable = suitability.comfortable
        if not possible.minimum <= numeric_value <= possible.maximum:
            return (
                False,
                0.0,
                f"{crop.name} requires {stat} between {possible.minimum:.2f} "
                f"and {possible.maximum:.2f}; this location has {numeric_value:.2f}.",
            )
        if comfortable.minimum <= numeric_value <= comfortable.maximum:
            continue
        if numeric_value < comfortable.minimum:
            marginal_span = comfortable.minimum - possible.minimum
            distance = comfortable.minimum - numeric_value
        else:
            marginal_span = possible.maximum - comfortable.maximum
            distance = numeric_value - comfortable.maximum
        marginal_progress = distance / marginal_span
        stat_fit = 1.0 - marginal_progress * (1.0 - suitability.edge_fit)
        fit_score *= stat_fit
    if season not in crop.allowed_environment.seasons:
        allowed_seasons = ", ".join(crop.allowed_environment.seasons)
        return (
            False,
            0.0,
            f"{crop.name} can only be planted in {allowed_seasons}; "
            f"the current season is {season}.",
        )
    return True, fit_score, None


def _interpolate_fertility_curve(points: Any, value: float) -> float:
    bounded_value = max(0.0, min(1.0, value))
    for lower, upper in zip(points, points[1:]):
        if bounded_value <= upper.value:
            fraction = (bounded_value - lower.value) / (upper.value - lower.value)
            return lower.multiplier + fraction * (upper.multiplier - lower.multiplier)
    return points[-1].multiplier


def crop_fertility_multiplier(
    crop: CropDefinition,
    environment: Any,
) -> float:
    if not isinstance(environment, dict):
        raise ValueError("The location has no effective environment profile.")
    multipliers = []
    for stat in ("soil", "water_access"):
        value = environment.get(stat)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"The location has no valid {stat} environment value.")
        points = getattr(crop.fertility_curve, stat)
        multipliers.append(_interpolate_fertility_curve(points, float(value)))
    return math.prod(multipliers)


def best_fitting_crop(
    candidates: tuple[str, ...],
    environment: Any,
    season: str,
    content: CropsContent | None = None,
) -> tuple[CropDefinition, float] | None:
    crops = content or load_crops_content()
    best: tuple[CropDefinition, float] | None = None
    for crop_id in candidates:
        crop = crops.crop_by_id(crop_id)
        if crop is None:
            raise ValueError(f"Unknown crop candidate {crop_id!r}.")
        fits, fit_score, _reason = crop_fit(crop, environment, season, crops)
        if fits and (best is None or fit_score > best[1]):
            best = (crop, fit_score)
    return best


def best_season_resilient_crop(
    candidates: tuple[str, ...],
    environment: Any,
    season: str,
    content: CropsContent | None = None,
) -> tuple[CropDefinition, float] | None:
    crops = content or load_crops_content()
    calendar = load_calendar()
    best: tuple[CropDefinition, float] | None = None
    best_rank: tuple[bool, float, float, float] | None = None
    for crop_id in candidates:
        crop = crops.crop_by_id(crop_id)
        if crop is None:
            raise ValueError(f"Unknown crop candidate {crop_id!r}.")
        fits, fit_score, _reason = crop_fit(crop, environment, season, crops)
        if not fits:
            continue
        winter_yield = (
            crop.season_yield_multipliers.get("winter", 0.0)
            if "winter" in crop.allowed_environment.seasons
            else 0.0
        )
        annual_yield = 0.0
        for season_rule in calendar.seasons:
            seasonal_fit, fit_score, _reason = crop_fit(
                crop,
                environment,
                season_rule.id,
                crops,
            )
            if seasonal_fit:
                annual_yield += (
                    season_rule.days
                    * crop.season_yield_multipliers[season_rule.id]
                    * fit_score
                )
        annual_yield /= calendar.days_per_year
        annual_yield *= crop_fertility_multiplier(crop, environment)
        rank = (
            winter_yield > 0.0,
            annual_yield,
            fit_score,
            winter_yield,
        )
        if best_rank is None or rank > best_rank:
            best = (crop, fit_score)
            best_rank = rank
    return best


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
    crops = content or load_crops_content()
    crop = crops.crop_by_id(str(farm.get("crop", "")))
    if crop is None:
        raise ValueError(f"Farm {farm.get('id')!r} references an unknown crop.")
    if farm.get("status") == "failed":
        failed_day = int(farm.get("failed_day", farm.get("planted_day", 1)))
        if day - failed_day <= crops.farms.recovery_days:
            return 0
        farm["status"] = "growing"
        farm.pop("failed_day", None)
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
    planted_day = int(farm.get("planted_day", 1))
    if day - planted_day < crop.growth_days:
        return 0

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
        farm["failed_day"] = day
        return 0

    yield_credit = float(farm.get("yield_credit", 0.0))
    if not math.isfinite(yield_credit) or not 0.0 <= yield_credit < 1.0:
        raise ValueError(
            f"Farm {farm.get('id')!r} has invalid yield_credit {yield_credit!r}."
        )
    yield_factor_values = {
        "size": float(farm_size),
        "quality": float(farm.get("quality", crop.base_quality)),
        "season": crop.season_yield_multipliers[season],
        "environment_fit": environment_fit,
        "fertility": crop_fertility_multiplier(
            crop,
            location.get("environment"),
        ),
    }
    raw_yield = crop.base_yield_per_size
    for factor in crop.yield_factors:
        raw_yield *= yield_factor_values[factor.source] * factor.multiplier
    total_credit = round(math.fsum((yield_credit, raw_yield)), 12)
    harvested_food = math.floor(total_credit)
    farm["yield_credit"] = round(total_credit - harvested_food, 12)
    return max(0, harvested_food)

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from animals_content import load_animals_content
from action_registry import get_action_chain_map
from calendar_data import calendar_for_day
from probability_config import (
    APPROACH_FIT_BANDS,
    DEFAULT_CURRENT_DAY,
    DEFAULT_CURRENT_TIME,
    TIME_BANDS,
)
from location_lookup import resolve_location_id
from plan_features import PlanFeatures


CONTENT_DIR = Path(__file__).resolve().parent / "content"
STEP_KINDS = frozenset({"gate", "encounter", "farm", "hunt"})
_SNAKE_CASE = re.compile(r"^[a-z][a-z0-9_]*$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LinearCalc(StrictModel):
    type: Literal["linear"]
    input: str
    per_unit: float
    unit_size: float
    floor: StrictBool
    clamp_min: float | None = None
    max_units: float | None = None

    @model_validator(mode="after")
    def validate_numbers(self) -> LinearCalc:
        _require_finite("per_unit", self.per_unit)
        if self.per_unit < 0.0:
            raise ValueError("per_unit must be non-negative")
        _require_finite("unit_size", self.unit_size)
        if self.unit_size <= 0.0:
            raise ValueError("unit_size must be greater than zero")
        if self.floor and int(self.unit_size) <= 0:
            raise ValueError("unit_size must be at least one when floor is true")
        if self.clamp_min is not None:
            _require_finite("clamp_min", self.clamp_min)
        if self.max_units is not None:
            _require_finite("max_units", self.max_units)
            if self.max_units < 0.0:
                raise ValueError("max_units must be non-negative")
        return self


class ThresholdCalc(StrictModel):
    type: Literal["threshold"]
    input: str
    op: Literal["eq", "in", "gte", "lte", "gt", "lt"]
    value: Any
    delta: float

    @field_validator("value", mode="before")
    @classmethod
    def freeze_value_list(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def validate_numbers_and_shape(self) -> ThresholdCalc:
        _require_finite("delta", self.delta)
        if self.delta < 0.0:
            raise ValueError("delta must be non-negative")
        if self.op == "in":
            if not isinstance(self.value, tuple):
                raise ValueError("value must be a list when op is 'in'")
            for item in self.value:
                _validate_finite_scalar(item, "in value")
        elif self.op in {"gte", "lte", "gt", "lt"}:
            _validate_finite_number(self.value, "comparison value")
        elif isinstance(self.value, (dict, list)):
            raise ValueError("value for 'eq' must be a scalar")
        else:
            _validate_finite_scalar(self.value, "comparison value")
        return self


class FlagCalc(StrictModel):
    type: Literal["flag"]

    @model_validator(mode="after")
    def unsupported(self) -> FlagCalc:
        raise NotImplementedError("flag calc is not yet supported")


class TableCalc(StrictModel):
    type: Literal["table"]

    @model_validator(mode="after")
    def unsupported(self) -> TableCalc:
        raise NotImplementedError("table calc is not yet supported")


Calc = Annotated[
    Union[LinearCalc, ThresholdCalc, FlagCalc, TableCalc],
    Field(discriminator="type"),
]


class AppliesTo(StrictModel):
    step_kinds: tuple[Literal["gate", "encounter", "farm", "hunt"], ...] = Field(min_length=1)
    chains: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_unique_steps(self) -> AppliesTo:
        if len(set(self.step_kinds)) != len(self.step_kinds):
            raise ValueError("step_kinds must not contain duplicates")
        if len(set(self.chains)) != len(self.chains):
            raise ValueError("chains must not contain duplicates")
        return self


class Factor(StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    log_source: str | None = None
    order: StrictInt
    label: str = Field(min_length=1)
    category: str
    kind: Literal["situation", "plan"]
    role: Literal["modifier", "counter", "scale"]
    applies_to: AppliesTo
    calc: Calc
    cap: float | None = None
    explanation: str = Field(min_length=1)
    status: Literal["live", "draft"]
    source: Literal["human", "adjudicator", "playtest"]
    rules: tuple[Literal["legacy", "current"], ...] = ("legacy", "current")
    notes: str = ""

    @model_validator(mode="after")
    def validate_values(self) -> Factor:
        if not _SNAKE_CASE.fullmatch(self.id):
            raise ValueError("id must be snake_case")
        if not self.label.strip():
            raise ValueError("label must be non-empty")
        if not self.explanation.strip():
            raise ValueError("explanation must be non-empty")
        if self.log_source is not None and not self.log_source.strip():
            raise ValueError("log_source must be non-empty when supplied")
        if self.cap is not None:
            _require_finite("cap", self.cap)
            if self.cap < 0.0:
                raise ValueError("cap must be non-negative")
        if self.role == "scale":
            if self.kind != "situation" or not isinstance(self.calc, ThresholdCalc):
                raise ValueError("scale factors must be situation threshold factors")
            if not 0.0 < self.calc.delta <= 1.0:
                raise ValueError("scale factor values must be greater than zero and at most one")
        return self


class ChainStep(StrictModel):
    name: str = Field(min_length=1)
    kind: Literal["gate", "encounter"]
    base: float
    interrupt: StrictBool
    requires: str | None

    @model_validator(mode="after")
    def validate_base(self) -> ChainStep:
        _require_finite("base", self.base)
        if not 0.0 < self.base < 1:
            raise ValueError("base must be between zero and one")
        return self


class ChainTemplate(StrictModel):
    steps: tuple[ChainStep, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_step_order(self) -> ChainTemplate:
        seen: set[str] = set()
        for step in self.steps:
            if step.name in seen:
                raise ValueError(f"duplicate step name {step.name!r}")
            if step.requires is not None and step.requires not in seen:
                raise ValueError(
                    f"step {step.name!r} requires unknown or later step {step.requires!r}"
                )
            seen.add(step.name)
        return self


class AmbientNightConfig(StrictModel):
    enabled: StrictBool = True
    chain_template: str


class ChainFile(StrictModel):
    templates: dict[str, ChainTemplate]
    actions: dict[str, str] = Field(default_factory=dict)
    ambient_night: AmbientNightConfig | None = None


@dataclass(frozen=True)
class InputContext:
    actor: dict[str, Any] | None
    location: dict[str, Any] | None
    district: dict[str, Any] | None
    day: Any
    time_str: str
    plan_features: PlanFeatures | None = None


InputFunction = Callable[[dict[str, Any], Any, InputContext], int | float | str | bool | None]


def _finite_number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _get_player(players: Any, actor_id: str) -> dict[str, Any] | None:
    if isinstance(players, dict):
        player = players.get(actor_id)
        return player if isinstance(player, dict) else None
    if isinstance(players, list):
        return next(
            (
                player
                for player in players
                if isinstance(player, dict) and player.get("id") == actor_id
            ),
            None,
        )
    return None


def _get_action_location(
    locations: Any,
    target: Any,
    actor: dict[str, Any] | None,
) -> dict[str, Any] | None:
    state = {"locations": locations}
    location_id = resolve_location_id(state, target)
    if location_id is None and actor is not None:
        location_id = resolve_location_id(state, actor.get("location"))
    if location_id is None:
        return None
    if isinstance(locations, list):
        return next(
            (
                item for item in locations
                if isinstance(item, dict) and item.get("id") == location_id
            ),
            None,
        )
    if isinstance(locations, dict):
        location = locations.get(location_id)
        if isinstance(location, dict):
            return location
        return next(
            (
                item for item in locations.values()
                if isinstance(item, dict) and item.get("id") == location_id
            ),
            None,
        )
    return None


def _is_active_status_effect(effect: Any, day: Any) -> bool:
    if not isinstance(effect, dict):
        return False
    expires_day = effect.get("expiresDay")
    if expires_day is None:
        return True
    try:
        return int(expires_day) > int(day)
    except (TypeError, ValueError):
        return True


def _input_location_danger(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    if ctx.location is None:
        return None
    return _finite_number(ctx.location.get("dangerLevel", 0))


def _action_district(
    state: dict[str, Any],
    action: Any,
    location: dict[str, Any] | None,
) -> dict[str, Any] | None:
    layout = state.get("cityLayout")
    districts = layout.get("districts", []) if isinstance(layout, dict) else []
    if not isinstance(districts, list):
        return None
    parameters = action.parameters if isinstance(action.parameters, dict) else {}
    requested_id = parameters.get("districtId", parameters.get("district_id"))
    if not isinstance(requested_id, str) and location is not None:
        requested_id = location.get("district")
    if not isinstance(requested_id, str):
        requested_id = action.target
    return next(
        (
            district for district in districts
            if isinstance(district, dict)
            and district.get("id") == requested_id
        ),
        None,
    )


def _input_district_danger(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    if ctx.district is not None:
        value = ctx.district.get("dangerLevel")
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            return float(value)
    if (
        ctx.location is not None
        and (
            ctx.district is None
            or ctx.location.get("district") == ctx.district.get("id")
        )
    ):
        value = ctx.location.get("dangerLevel")
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            return float(value)
    return None


def _input_location_environment_value(
    ctx: InputContext,
    stat: str,
) -> float | None:
    if ctx.location is None:
        return None
    environment = ctx.location.get("environment")
    if not isinstance(environment, dict):
        return None
    value = environment.get(stat)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return float(value)


def _input_location_environment_soil(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    return _input_location_environment_value(ctx, "soil")


def _input_location_environment_water_access(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    return _input_location_environment_value(ctx, "water_access")


def _input_location_environment_cold(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    return _input_location_environment_value(ctx, "cold")


def _input_location_fortified(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    if ctx.location is None:
        return None
    flags = ctx.location.get("flags", {})
    if not isinstance(flags, dict) or flags.get("fortified") not in (True, 1):
        return 0.0
    expiries = ctx.location.get("flagExpiries", {})
    expires_day = expiries.get("fortified") if isinstance(expiries, dict) else None
    try:
        if expires_day is not None and int(ctx.day) >= int(expires_day):
            return 0.0
    except (TypeError, ValueError):
        pass
    return 1.0


def _input_zombie_population(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    if ctx.location is None:
        return None
    return int(_finite_number(ctx.location.get("zombiePopulation", 0)))


def _input_clock_hour(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    # Missing time historically defaults to midnight, which is part of the golden behavior.
    time_str = state.get("currentTime", DEFAULT_CURRENT_TIME)
    if not isinstance(time_str, str):
        return None
    hour_text, separator, _ = time_str.partition(":")
    try:
        return int(hour_text)
    except ValueError:
        return None


def _input_weather(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> str | None:
    weather = state.get("weather", "clear")
    return weather if isinstance(weather, str) else None


def _input_calendar_season(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> str:
    try:
        day = int(state.get("currentDay", DEFAULT_CURRENT_DAY))
    except (TypeError, ValueError):
        day = DEFAULT_CURRENT_DAY
    return str(calendar_for_day(day)["currentSeason"])


def _input_action_type(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> str:
    return action.actionType


def _input_stealth_intent(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> bool:
    parameters = action.parameters if isinstance(action.parameters, dict) else {}
    policy = parameters.get("policy", {})
    focus = policy.get("focus", "") if isinstance(policy, dict) else ""
    return isinstance(focus, str) and any(
        phrase in focus.casefold() for phrase in ("stealth", "sneak", "quiet")
    )


def _state_value(state: Any, key: str, default: Any = None) -> Any:
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def known_location_ids(
    state: Any,
    actor: dict[str, Any] | None,
) -> set[str]:
    locations = _state_value(state, "locations", [])
    if isinstance(locations, dict):
        records = [
            {"id": location_id, **location}
            for location_id, location in locations.items()
            if isinstance(location, dict)
        ]
    elif isinstance(locations, list):
        records = [location for location in locations if isinstance(location, dict)]
    else:
        records = []

    valid_ids = {
        record["id"].strip().casefold()
        for record in records
        if isinstance(record.get("id"), str)
    }
    known_ids: set[str] = set()
    known_ids.update(
        record["id"].strip().casefold()
        for record in records
        if isinstance(record.get("id"), str)
        and record.get("discovered") is True
    )
    known_world = _state_value(state, "playerKnownWorld")
    known_locations = (
        known_world.get("locations", [])
        if isinstance(known_world, dict)
        else []
    )
    if isinstance(known_locations, list):
        known_ids.update(
            location["id"].strip().casefold()
            for location in known_locations
            if isinstance(location, dict) and isinstance(location.get("id"), str)
        )

    return known_ids & valid_ids


def owned_item_ids(
    state: Any,
    actor: dict[str, Any] | None,
) -> set[str]:
    owned: set[str] = set()

    def add_item(name: Any) -> None:
        if (
            isinstance(name, str)
            and name.strip()
        ):
            owned.add(" ".join(name.replace("_", " ").casefold().split()))

    def add_entries(entries: Any) -> None:
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, str):
                    add_item(entry)
                elif isinstance(entry, dict):
                    add_item(entry.get("name"))

    if actor is not None:
        add_entries(actor.get("inventory", []))
        entities = actor.get("entities")
        if isinstance(entities, dict):
            add_entries(entities.get("possessions", []))

    resources = _state_value(state, "resources")
    if isinstance(resources, dict):
        for name, quantity in resources.items():
            if (
                isinstance(quantity, (int, float))
                and not isinstance(quantity, bool)
                and math.isfinite(float(quantity))
                and quantity > 0
            ):
                add_item(name)
    return owned


def _plan_ratio(
    values: list[str] | None,
    qualifies: Callable[[Any], bool],
) -> float | None:
    if not values:
        return None
    return sum(qualifies(value) for value in values) / len(values)


def _input_plan_known_location_ratio(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    known_ids = known_location_ids(state, ctx.actor)
    return _plan_ratio(
        ctx.plan_features.targetLocationIds if ctx.plan_features else None,
        lambda value: value.casefold() in known_ids,
    )


def _input_plan_unknown_location_ratio(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    ratio = _input_plan_known_location_ratio(state, action, ctx)
    return 1.0 - ratio if ratio is not None else None


def _input_plan_owned_item_ratio(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    owned_items = owned_item_ids(state, ctx.actor)
    return _plan_ratio(
        ctx.plan_features.itemsPlanned if ctx.plan_features else None,
        lambda value: " ".join(
            value.replace("_", " ").casefold().split()
        ) in owned_items,
    )


def _input_plan_missing_item_ratio(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    ratio = _input_plan_owned_item_ratio(state, action, ctx)
    return 1.0 - ratio if ratio is not None else None


def _input_plan_has_fallback(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> bool | None:
    return ctx.plan_features.hasFallback if ctx.plan_features else None


def _input_plan_countermeasure_count(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    return (
        len(ctx.plan_features.countermeasures)
        if ctx.plan_features is not None
        else None
    )


def _plan_hunting_tool_ratio(
    state: dict[str, Any],
    ctx: InputContext,
) -> float | None:
    if ctx.plan_features is None:
        return None
    keywords = tuple(
        keyword.casefold()
        for keyword in load_animals_content().hunting.tool_keywords
    )
    planned_tools = [
        " ".join(item.replace("_", " ").casefold().split())
        for item in ctx.plan_features.itemsPlanned
        if any(
            keyword in " ".join(item.replace("_", " ").casefold().split())
            for keyword in keywords
        )
    ]
    if not planned_tools:
        return None
    owned = owned_item_ids(state, ctx.actor)
    return sum(item in owned for item in planned_tools) / len(planned_tools)


def _input_plan_hunting_tool_ratio(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    return _plan_hunting_tool_ratio(state, ctx)


def _input_plan_missing_hunting_tool_ratio(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    ratio = _plan_hunting_tool_ratio(state, ctx)
    return 1.0 - ratio if ratio is not None else None


def _clock_time_band(time_value: Any) -> str | None:
    if not isinstance(time_value, str):
        return None
    parts = time_value.strip().split(":")
    if (
        len(parts) != 2
        or not parts[0].isdigit()
        or not parts[1].isdigit()
        or len(parts[1]) != 2
    ):
        return None
    hour, minute = int(parts[0]), int(parts[1])
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return None
    minute_of_day = hour * 60 + minute
    for band, intervals in TIME_BANDS.items():
        if any(start <= minute_of_day <= end for start, end in intervals):
            return band
    return None


def _plan_time_band(state: dict[str, Any], ctx: InputContext) -> str | None:
    timing = ctx.plan_features.timing if ctx.plan_features is not None else None
    if timing is None or timing == "unspecified":
        return _clock_time_band(state.get("currentTime"))
    return timing if timing in TIME_BANDS else None


def _plan_approach_fit(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> bool | None:
    approach_name = (
        ctx.plan_features.approach
        if ctx.plan_features is not None
        else "unspecified"
    )
    if approach_name == "unspecified" or approach_name not in APPROACH_FIT_BANDS:
        return None

    timing_band = _plan_time_band(state, ctx)
    if timing_band is None:
        return None

    rules = APPROACH_FIT_BANDS.get(approach_name)
    if rules is None:
        return None
    weather = state.get("weather", "clear")
    weather_name = weather.strip().casefold() if isinstance(weather, str) else "clear"
    return (
        timing_band in rules["bands"]
        or weather_name in rules["extra_weather"]
    )


def _input_plan_approach_fits_conditions(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> bool | None:
    return _plan_approach_fit(state, action, ctx)


def _input_plan_approach_mismatch(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> bool | None:
    fits = _plan_approach_fit(state, action, ctx)
    return not fits if fits is not None else None


def _input_actor_stress(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    if ctx.actor is None:
        return None
    return int(max(0, _finite_number(ctx.actor.get("stress", 0))))


def _input_active_status_effect_count(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    if ctx.actor is None:
        return None
    effects = ctx.actor.get("statusEffects", [])
    if not isinstance(effects, list):
        return 0
    return sum(_is_active_status_effect(effect, ctx.day) for effect in effects)


def _input_companion_count(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int:
    entities = ctx.actor.get("entities", {}) if ctx.actor else {}
    companions = entities.get("companions", []) if isinstance(entities, dict) else []
    if not isinstance(companions, list):
        return 0
    return sum(companion is not None for companion in companions)


def _input_living_player_count(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int:
    players = state.get("players", [])
    if isinstance(players, dict):
        records = list(players.values())
    elif isinstance(players, list):
        records = players
    else:
        return 0
    living_count = sum(
        player.get("alive", True) is not False
        and _finite_number(player.get("health", 100)) > 0
        for player in records
        if isinstance(player, dict)
    )
    return living_count


def _input_membership_previous_standing_delta(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    from membership_system import previous_standing_delta

    return previous_standing_delta(state, action)


def _input_membership_outsider_openness_delta(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    from membership_system import outsider_openness_delta

    return outsider_openness_delta(state, action)


def _input_membership_offer_need_match_count(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    from membership_system import matching_offer_need_count

    return matching_offer_need_count(state, action)


def _input_membership_settlement_pressure_delta(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> float | None:
    from membership_system import settlement_pressure_delta

    return settlement_pressure_delta(state, action)


def _input_membership_declared_role_match(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    from membership_system import declared_role_match

    return declared_role_match(state, action)


def _input_membership_cohort_demand_fit(
    state: dict[str, Any], action: Any, ctx: InputContext
) -> int | None:
    from membership_system import cohort_demand_fit

    return cohort_demand_fit(state, action)


def _cohort_metric_input(metric_id: str) -> InputFunction:
    def read_metric(
        state: dict[str, Any],
        action: Any,
        ctx: InputContext,
    ) -> int | float | None:
        from cohort_system import settlement_cohort_metric

        return settlement_cohort_metric(state, action, metric_id)

    return read_metric


_BASE_INPUT_REGISTRY: dict[str, InputFunction] = {
    "location.dangerLevel": _input_location_danger,
    "district.dangerLevel": _input_district_danger,
    "location.environment.soil": _input_location_environment_soil,
    "location.environment.water_access": _input_location_environment_water_access,
    "location.environment.cold": _input_location_environment_cold,
    "location.fortified": _input_location_fortified,
    "location.zombiePopulation": _input_zombie_population,
    "clock.hour": _input_clock_hour,
    "world.weather": _input_weather,
    "calendar.season": _input_calendar_season,
    "action.type": _input_action_type,
    "action.stealth_intent": _input_stealth_intent,
    "plan.known_location_ratio": _input_plan_known_location_ratio,
    "plan.unknown_location_ratio": _input_plan_unknown_location_ratio,
    "plan.owned_item_ratio": _input_plan_owned_item_ratio,
    "plan.missing_item_ratio": _input_plan_missing_item_ratio,
    "plan.has_fallback": _input_plan_has_fallback,
    "plan.countermeasure_count": _input_plan_countermeasure_count,
    "plan.hunting_tool_ratio": _input_plan_hunting_tool_ratio,
    "plan.missing_hunting_tool_ratio": _input_plan_missing_hunting_tool_ratio,
    "plan.approach_fits_conditions": _input_plan_approach_fits_conditions,
    "plan.approach_mismatch": _input_plan_approach_mismatch,
    "actor.stress": _input_actor_stress,
    "actor.active_status_effect_count": _input_active_status_effect_count,
    "actor.companion_count": _input_companion_count,
    "world.living_player_count": _input_living_player_count,
    "membership.previous_standing_delta": _input_membership_previous_standing_delta,
    "membership.outsider_openness_delta": _input_membership_outsider_openness_delta,
    "membership.offer_need_match_count": _input_membership_offer_need_match_count,
    "membership.settlement_pressure_delta": _input_membership_settlement_pressure_delta,
    "membership.declared_role_match": _input_membership_declared_role_match,
    "membership.cohort_demand_fit": _input_membership_cohort_demand_fit,
}
from cohorts_content import load_cohorts_content

_COHORT_METRIC_INPUTS = {
    f"settlement.cohort_metric.{metric.id}": _cohort_metric_input(metric.id)
    for metric in sorted(
        load_cohorts_content().metrics,
        key=lambda item: item.id,
    )
}
_duplicate_inputs = set(_BASE_INPUT_REGISTRY) & set(_COHORT_METRIC_INPUTS)
if _duplicate_inputs:
    raise ValueError(
        "Cohort metric input ids conflict with existing inputs: "
        + ", ".join(sorted(_duplicate_inputs))
    )
INPUT_REGISTRY: Mapping[str, InputFunction] = MappingProxyType({
    **_BASE_INPUT_REGISTRY,
    **_COHORT_METRIC_INPUTS,
})
_NUMERIC_INPUTS = frozenset({
    "location.dangerLevel",
    "district.dangerLevel",
    "location.environment.soil",
    "location.environment.water_access",
    "location.environment.cold",
    "location.fortified",
    "location.zombiePopulation",
    "clock.hour",
    "actor.stress",
    "actor.active_status_effect_count",
    "actor.companion_count",
    "world.living_player_count",
    "membership.previous_standing_delta",
    "membership.outsider_openness_delta",
    "membership.offer_need_match_count",
    "membership.settlement_pressure_delta",
    "membership.declared_role_match",
    "membership.cohort_demand_fit",
    "plan.known_location_ratio",
    "plan.unknown_location_ratio",
    "plan.owned_item_ratio",
    "plan.missing_item_ratio",
    "plan.countermeasure_count",
    "plan.hunting_tool_ratio",
    "plan.missing_hunting_tool_ratio",
} | set(_COHORT_METRIC_INPUTS))
_INPUT_TYPES = {
    **{name: "number" for name in _NUMERIC_INPUTS},
    "world.weather": "string",
    "calendar.season": "string",
    "action.type": "string",
    "action.stealth_intent": "bool",
    "plan.has_fallback": "bool",
    "plan.approach_fits_conditions": "bool",
    "plan.approach_mismatch": "bool",
}


@dataclass(frozen=True)
class FactorLibrary:
    factors: tuple[Factor, ...]
    templates: Mapping[str, ChainTemplate]
    actions: Mapping[str, str]
    ambient_night: AmbientNightConfig | None = None

    def template_for(self, action_type: str) -> ChainTemplate | None:
        template_name = self.actions.get(action_type)
        return self.templates.get(template_name) if template_name is not None else None

    def make_context(
        self,
        state: dict[str, Any],
        action: Any,
        plan_features: PlanFeatures | None = None,
    ) -> InputContext:
        players = state.get("players", [])
        actor = _get_player(players, action.actor)
        locations = state.get("locations", [])
        location = _get_action_location(locations, action.target, actor)
        district = _action_district(state, action, location)
        day = state.get("currentDay", DEFAULT_CURRENT_DAY)
        time_value = state.get("currentTime", DEFAULT_CURRENT_TIME)
        time_str = time_value if isinstance(time_value, str) else DEFAULT_CURRENT_TIME
        return InputContext(
            actor=actor,
            location=location,
            district=district,
            day=day,
            time_str=time_str,
            plan_features=plan_features,
        )

    def evaluate_factors(
        self,
        state: dict[str, Any],
        action: Any,
        ctx: InputContext,
        step_kind: str,
        chain_template: str | None = None,
        rules: Literal["legacy", "current"] = "legacy",
    ) -> list[tuple[Factor, float]]:
        evaluated = []
        for factor in self.factors:
            if factor.status != "live" or step_kind not in factor.applies_to.step_kinds:
                continue
            if rules not in factor.rules:
                continue
            if (
                factor.applies_to.chains
                and chain_template not in factor.applies_to.chains
            ):
                continue
            if factor.kind == "plan" and ctx.plan_features is None:
                continue
            value = INPUT_REGISTRY[factor.calc.input](state, action, ctx)
            if value is None:
                continue
            delta = _evaluate_calc(factor, value)
            if delta != 0.0:
                evaluated.append((factor, delta))
        return evaluated


def _evaluate_calc(factor: Factor, value: int | float | str | bool) -> float:
    calc = factor.calc
    if isinstance(calc, LinearCalc):
        numeric_value = float(value)
        if calc.clamp_min is not None:
            numeric_value = max(numeric_value, calc.clamp_min)
        if calc.floor:
            units = int(numeric_value) // int(calc.unit_size)
        else:
            units = numeric_value / calc.unit_size
        if calc.max_units is not None:
            units = min(units, calc.max_units)
        delta = units * calc.per_unit
        if factor.cap is not None:
            delta = min(delta, factor.cap)
        return delta

    if isinstance(calc, ThresholdCalc):
        matches = _threshold_matches(value, calc.op, calc.value)
        return calc.delta if matches else 0.0

    raise NotImplementedError(f"{calc.type} calc is not yet supported")


def _threshold_matches(value: Any, op: str, expected: Any) -> bool:
    if op == "eq":
        return _compare_equal(value, expected)
    if op == "in":
        return any(_compare_equal(value, item) for item in expected)
    if op == "gte":
        return value >= expected
    if op == "lte":
        return value <= expected
    if op == "gt":
        return value > expected
    return value < expected


def _compare_equal(left: Any, right: Any) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.casefold() == right.casefold()
    return left == right


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_finite_number(value: Any, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")


def _validate_finite_scalar(value: Any, label: str) -> None:
    if isinstance(value, bool | str):
        return
    if isinstance(value, (int, float)):
        _validate_finite_number(value, label)
        return
    raise ValueError(f"{label} must be a finite number, string, or boolean")


def _validate_factor_calc(factor: Factor, path: Path) -> None:
    calc = factor.calc
    if calc.input not in INPUT_REGISTRY:
        raise ValueError(f"{path}: factor {factor.id}: unknown input {calc.input!r}")
    if factor.kind == "plan" and not calc.input.startswith("plan."):
        raise ValueError(
            f"{path}: factor {factor.id}: plan factors must use plan.* inputs"
        )
    if factor.kind == "situation" and calc.input.startswith("plan."):
        raise ValueError(
            f"{path}: factor {factor.id}: situation factors must not use plan.* inputs"
        )
    if isinstance(calc, LinearCalc):
        if calc.input not in _NUMERIC_INPUTS:
            raise ValueError(
                f"{path}: factor {factor.id}: linear input {calc.input!r} is not numeric"
            )
        return
    if isinstance(calc, ThresholdCalc):
        input_type = _INPUT_TYPES[calc.input]
        values = calc.value if calc.op == "in" else [calc.value]
        for value in values:
            if input_type == "number":
                _validate_finite_number(
                    value,
                    f"{path}: factor {factor.id}: threshold value",
                )
            elif input_type == "string" and not isinstance(value, str):
                raise ValueError(
                    f"{path}: factor {factor.id}: threshold value must be a string"
                )
            elif input_type == "bool" and not isinstance(value, bool):
                raise ValueError(
                    f"{path}: factor {factor.id}: threshold value must be boolean"
                )


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path}: invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc


def load_library(content_dir: str | Path) -> FactorLibrary:
    root = Path(content_dir).resolve()
    factor_dir = root / "factors"
    if not factor_dir.is_dir():
        raise ValueError(f"{factor_dir}: factors directory does not exist")

    factors = []
    factor_ids: set[str] = set()
    factor_files = sorted(factor_dir.glob("*.json"), key=lambda path: path.name)
    if not factor_files:
        raise ValueError(f"{factor_dir}: no factor files found")
    for path in factor_files:
        raw_factors = _read_json(path)
        if not isinstance(raw_factors, list):
            raise ValueError(f"{path}: expected a JSON array of factors")
        for raw_factor in raw_factors:
            factor_id = (
                raw_factor.get("id", "<missing id>")
                if isinstance(raw_factor, dict)
                else "<invalid factor>"
            )
            try:
                factor = Factor.model_validate(raw_factor)
            except NotImplementedError as exc:
                raise NotImplementedError(
                    f"{path}: factor {factor_id}: {exc}"
                ) from exc
            except ValidationError as exc:
                raise ValueError(
                    f"{path}: factor {factor_id}: {exc}"
                ) from exc
            if factor.id in factor_ids:
                raise ValueError(f"{path}: factor {factor.id}: duplicate factor id")
            factor_ids.add(factor.id)
            if factor.category != path.stem:
                raise ValueError(
                    f"{path}: factor {factor.id}: category must be {path.stem!r}"
                )
            _validate_factor_calc(factor, path)
            factors.append(factor)

    chains_path = root / "chains.json"
    raw_chains = _read_json(chains_path)
    try:
        chain_file = ChainFile.model_validate(raw_chains)
    except ValidationError as exc:
        chain_id = _chain_id_from_error(exc)
        raise ValueError(f"{chains_path}: chain {chain_id}: {exc}") from exc
    action_chain_map = (
        get_action_chain_map(root / "actions")
        if (root / "actions").is_dir()
        else chain_file.actions
    )
    for action_type, template_name in action_chain_map.items():
        if template_name not in chain_file.templates:
            raise ValueError(
                f"{chains_path}: action {action_type}: unknown chain template {template_name!r}"
            )
    if (
        chain_file.ambient_night is not None
        and chain_file.ambient_night.chain_template not in chain_file.templates
    ):
        raise ValueError(
            f"{chains_path}: ambient_night references unknown chain template "
            f"{chain_file.ambient_night.chain_template!r}"
        )
    for factor in factors:
        unknown_chains = sorted(
            set(factor.applies_to.chains) - set(chain_file.templates)
        )
        if unknown_chains:
            raise ValueError(
                f"factor {factor.id}: applies_to.chains references unknown "
                f"chain template(s): {', '.join(unknown_chains)}"
            )

    ordered_factors = tuple(sorted(factors, key=lambda factor: (factor.order, factor.id)))
    templates = MappingProxyType(dict(chain_file.templates))
    actions = MappingProxyType(dict(action_chain_map))
    return FactorLibrary(
        factors=ordered_factors,
        templates=templates,
        actions=actions,
        ambient_night=chain_file.ambient_night,
    )


def _chain_id_from_error(exc: ValidationError) -> str:
    for error in exc.errors():
        location = error.get("loc", ())
        if len(location) >= 2 and location[0] == "templates":
            return str(location[1])
        if len(location) >= 2 and location[0] == "actions":
            return str(location[1])
    return "<chain definitions>"


@lru_cache(maxsize=8)
def _cached_library(content_path: str) -> FactorLibrary:
    return load_library(content_path)


def get_library(content_dir: str | Path | None = None) -> FactorLibrary:
    path = CONTENT_DIR if content_dir is None else Path(content_dir)
    return _cached_library(str(path.resolve()))


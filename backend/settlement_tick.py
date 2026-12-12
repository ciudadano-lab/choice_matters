from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Literal

from economy import get_yield_for_location
from animals_content import load_animals_content
from animals_system import herd_daily_food, recover_district_wildlife
from calendar_data import calendar_for_day, load_calendar
from cohort_dynamics import (
    cohort_unrest_delta,
    update_cohort_grievances,
    update_cohort_mood,
)
from character_system import (
    ensure_character,
    get_settlement_leader,
    role_reference,
    role_label,
    update_character_lifecycle,
)
from cohort_system import (
    initialize_settlement_cohorts,
    migration_preferred_tags,
    reconcile_settlement_cohorts,
    reevaluate_settlement_cohort_templates,
)
from crops_content import load_crops_content
from farm_system import (
    best_season_resilient_crop,
    crop_fit,
    crop_fertility_multiplier,
    farm_daily_harvest,
    resolve_farm_size,
    stable_farm_id,
)
from world_content import WorldContent, load_world_content
from world_state import WorldState, normalize_settlement_record, settlement_tier
from unrest_events_content import UnrestEvent, load_unrest_events_content
from territory_system import initialize_settlement_radii, update_settlement_radii


_WORSENING_STATUS = {
    "growing": "strained",
    "stable": "strained",
    "strained": "starving",
    "starving": "collapsing",
    "collapsing": "abandoned",
    "abandoned": "abandoned",
}
_RECOVERY_STATUS = {
    "abandoned": "abandoned",
    "collapsing": "starving",
    "starving": "strained",
    "strained": "stable",
    "stable": "stable",
    "growing": "growing",
}


def _group_cohorts_by_settlement(
    cohorts: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    ordered_cohorts = sorted(
        (cohort for cohort in cohorts if isinstance(cohort, dict)),
        key=lambda cohort: str(cohort.get("id", "")),
    )
    for cohort in ordered_cohorts:
        settlement_id = str(cohort.get("settlement_id", ""))
        if settlement_id:
            grouped.setdefault(settlement_id, []).append(cohort)
    return grouped


class SettlementTick:
    def __init__(
        self,
        seed: int,
        content: WorldContent | None = None,
        *,
        rules: Literal["legacy", "current"] = "legacy",
        npc_farming_enabled: bool = True,
    ) -> None:
        if rules not in {"legacy", "current"}:
            raise ValueError(f"Unsupported settlement rules: {rules}")
        self.seed = seed
        self.content = content or load_world_content()
        self.rules = self.content.settlements.defaults
        self.rules_mode = rules
        self.npc_farming_enabled = npc_farming_enabled
        self.unrest_events = (
            load_unrest_events_content()
            if rules == "current"
            else None
        )

    def advance_days(
        self,
        world_state: WorldState | dict[str, Any],
        days: int,
        *,
        first_day: int | None = None,
    ) -> WorldState:
        if days < 0:
            raise ValueError("days must be non-negative")
        if hasattr(world_state, "to_dict"):
            world = world_state
        else:
            world = WorldState.from_dict(copy.deepcopy(world_state))
        if days == 0:
            return world

        if self.rules_mode == "current":
            for settlement in world.settlements:
                if isinstance(settlement, dict):
                    initialize_settlement_radii(settlement)

        day_start = first_day if first_day is not None else world.currentDay + 1
        for day in range(day_start, day_start + days):
            event_count = 0
            cohorts_by_settlement = (
                _group_cohorts_by_settlement(world.cohorts)
                if self.rules_mode == "current"
                else None
            )
            active_characters_by_settlement: dict[str, list[dict[str, Any]]] = {}
            if self.rules_mode == "current":
                for character in world.characters:
                    if (
                        isinstance(character, dict)
                        and character.get("status") == "active"
                    ):
                        active_characters_by_settlement.setdefault(
                            str(character.get("settlement_id", "")),
                            [],
                        ).append(character)
            if self.rules_mode == "current":
                recover_district_wildlife(world.cityLayout)
            for settlement in sorted(
                (item for item in world.settlements if isinstance(item, dict)),
                key=lambda item: str(item.get("id", "")),
            ):
                before_needs = set(settlement.get("needs", []))
                before_status = settlement.get("status")
                before_population = self._int_value(
                    settlement.get("population"),
                    0,
                )
                reasons = self._tick_settlement(
                    world,
                    settlement,
                    day,
                    cohorts_by_settlement=cohorts_by_settlement,
                )
                population_changed = before_population != self._int_value(
                    settlement.get("population"),
                    0,
                )
                lifecycle_changed = before_status != settlement.get("status")
                has_active_characters = bool(
                    active_characters_by_settlement.get(
                        str(settlement.get("id", "")),
                    )
                )
                if (
                    self.rules_mode == "current"
                    and has_active_characters
                    and (
                        population_changed
                        or lifecycle_changed
                        or (
                            settlement.get("status") == "abandoned"
                            and day == day_start
                        )
                    )
                ):
                    update_character_lifecycle(
                        world,
                        settlement,
                        day=day,
                    )
                needs_changed = before_needs != set(settlement.get("needs", []))
                status_changed = before_status != settlement.get("status")
                weekly = day % self.rules.weekly.interval_days == 0
                if (status_changed or needs_changed or weekly) and event_count < self.rules.max_events_per_day:
                    world.internalEvents.append({
                        "type": "settlement_tick",
                        "day": day,
                        "settlementId": settlement.get("id"),
                        "statusChanged": status_changed,
                        "status": settlement.get("status"),
                        "reasons": reasons,
                    })
                    event_count += 1

            if day % self.rules.weekly.interval_days == 0:
                for faction_id, changes in self._recompute_faction_populations(world).items():
                    if not changes or event_count >= self.rules.max_events_per_day:
                        continue
                    world.internalEvents.append({
                        "type": "faction_population_recomputed",
                        "day": day,
                        "factionId": faction_id,
                        "reasons": changes,
                    })
                    event_count += 1
        retention = self.content.faction_rules.retention
        world.internalEvents = world.internalEvents[-retention.internal_events:]
        return world

    def apply_foundation_grant(
        self,
        world_state: dict[str, Any],
        *,
        settlement_id: str,
        location_id: str,
        action_id: str,
    ) -> dict[str, Any]:
        state = copy.deepcopy(world_state)
        settlements = state.get("settlements", [])
        if not isinstance(settlements, list):
            raise ValueError("World settlements must be a list")
        settlement = next(
            (
                item for item in settlements
                if isinstance(item, dict)
                and item.get("location_id", item.get("location")) == location_id
            ),
            None,
        )
        if settlement is None or settlement.get("foundation_grant_applied") is True:
            return state

        normalized = normalize_settlement_record(
            settlement,
            self.content,
            current_day=self._int_value(state.get("currentDay"), 1),
        )
        stores = normalized["stores"]
        world_resources = state.get("resources")
        if not isinstance(world_resources, dict):
            world_resources = {}
            state["resources"] = world_resources

        transferred: dict[str, int] = {}
        for resource, requested in sorted(self.rules.foundation_grant.items()):
            current = self._int_value(stores.get(resource), 0)
            available = max(0, self._int_value(world_resources.get(resource), 0))
            cap = self.rules.daily.store_caps.get(resource, current + requested)
            amount = min(requested, available, max(0, cap - current))
            if amount <= 0:
                continue
            stores[resource] = current + amount
            world_resources[resource] = available - amount
            transferred[resource] = amount

        normalized["foundation_grant_applied"] = True
        normalized["needs"] = self._needs(stores)
        for index, item in enumerate(settlements):
            if item is settlement:
                settlements[index] = normalized
                break

        internal_events = state.setdefault("internalEvents", [])
        if not isinstance(internal_events, list):
            raise ValueError("World internalEvents must be a list")
        internal_events.append({
            "type": "settlement_foundation_grant",
            "day": self._int_value(state.get("currentDay"), 1),
            "settlementId": settlement_id,
            "actionId": action_id,
            "transferredResources": transferred,
            "reasons": ["Transferred available shared stores to the newly founded settlement."],
        })
        return state

    def _tick_settlement(
        self,
        world: WorldState,
        settlement: dict[str, Any],
        day: int,
        *,
        cohorts_by_settlement: dict[str, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        settlement_cohorts: list[dict[str, Any]] = []
        if self.rules_mode == "current":
            settlement_id = str(settlement.get("id", ""))
            settlement_cohorts = initialize_settlement_cohorts(
                world,
                settlement,
                world.cohorts,
                settlement_cohorts=(
                    cohorts_by_settlement.get(settlement_id, [])
                    if cohorts_by_settlement is not None
                    else None
                ),
            )
            if cohorts_by_settlement is not None:
                cohorts_by_settlement[settlement_id] = (
                    settlement_cohorts
                )
        before_stores = copy.deepcopy(settlement["stores"])
        self._decay_player_attention(settlement)
        population_before = max(0, self._int_value(settlement.get("population"), 0))
        location = self._find_location(
            world.locations,
            settlement.get("location_id", settlement.get("location")),
        )
        location_type = location.get("type") if location is not None else None
        if self.rules_mode == "current":
            self._prune_farm_output_modifiers(settlement, day=day)
        farm_food = (
            self._harvest_farms(world, settlement, location, day)
            if self.rules_mode == "current" and location is not None
            else 0
        )
        herd_food = (
            self._feed_herds(
                world,
                settlement,
                location,
                day,
                available_food=farm_food,
            )
            if self.rules_mode == "current" and location is not None
            else 0
        )
        location_yield = get_yield_for_location(
            self.rules.daily.production_action,
            location_type,
        )
        population_units = math.ceil(
            population_before / self.rules.daily.population_unit
        )

        consumption: dict[str, int] = {}
        production: dict[str, int] = {}
        resource_names = sorted(
            set(self.rules.daily.consumption_per_unit)
            | set(location_yield)
            | set(settlement["stores"])
        )
        for resource in resource_names:
            used = (
                population_units
                * self.rules.daily.consumption_per_unit.get(resource, 0)
            )
            if (
                resource == "food"
                and self.rules_mode == "current"
                and world.foodEconomyVersion >= 1
            ):
                produced = 0
            else:
                produced = (
                    max(0, location_yield.get(resource, 0))
                    * population_units
                    * self.rules.daily.production_multiplier
                    // self.rules.daily.production_divisor
                )
            if resource == "food":
                produced += farm_food + herd_food
            consumption[resource] = used
            production[resource] = produced
            change = max(
                -self.rules.daily.max_store_change,
                min(self.rules.daily.max_store_change, produced - used),
            )
            current = self._int_value(settlement["stores"].get(resource), 0)
            cap = self.rules.daily.store_caps.get(resource, current)
            if self.rules_mode == "current" and resource == "food":
                tier = settlement_tier(
                    population_before,
                    self.content.settlements,
                )
                cap = self.rules.food_store_caps_by_tier[str(tier)]
            settlement["stores"][resource] = max(0, min(cap, current + change))

        settlement["needs"] = self._needs(settlement["stores"])
        pressure = any(
            settlement["stores"].get(resource, 0)
            <= self.rules.needs_thresholds.get(resource, 0)
            for resource in self.rules.hysteresis.pressure_resources
        )
        supplied = all(
            settlement["stores"].get(resource, 0)
            >= self.rules.needs_thresholds.get(resource, 0)
            + self.rules.hysteresis.recovery_margin
            for resource in self.rules.hysteresis.pressure_resources
        )
        morale_before = settlement["morale"]
        unrest_before = settlement["unrest"]
        morale_delta = (
            self.rules.daily.morale_supplied_delta
            if supplied and morale_before < self.rules.daily.morale_target
            else self.rules.daily.morale_depleted_delta
            if pressure
            else 0
        )
        settlement["morale"] = self._clamp_stat(
            morale_before,
            morale_delta,
            self.rules.daily.max_stat_change,
        )
        unrest_delta = (
            self.rules.daily.unrest_supplied_delta
            if supplied
            else self.rules.daily.unrest_depleted_delta
            if pressure
            else 0
        )
        settlement["unrest"] = self._clamp_stat(
            unrest_before,
            unrest_delta,
            self.rules.daily.max_stat_change,
        )

        prior_status = settlement["status"]
        status_reasons = (
            self._advance_current_survival(
                settlement,
                pressure=pressure,
                supplied=supplied,
            )
            if self.rules_mode == "current"
            else self._advance_status(
                settlement,
                day=day,
                pressure=pressure,
                supplied=supplied,
            )
        )
        if (
            self.rules_mode == "current"
            and settlement["population"] != population_before
        ):
            reconcile_settlement_cohorts(
                settlement,
                world.cohorts,
                cohort_records=settlement_cohorts,
            )

        if self.rules_mode == "current":
            driver_targets = update_cohort_mood(
                settlement_cohorts,
                self._cohort_morale_metrics(
                    world,
                    settlement,
                    day=day,
                    farm_food=farm_food,
                ),
            )
            update_cohort_grievances(
                settlement_cohorts,
                driver_targets,
                day=day,
            )

        weekly_changes: dict[str, Any] = {}
        if day % self.rules.weekly.interval_days == 0:
            weekly_changes = self._apply_weekly_changes(
                world,
                settlement,
                day=day,
                supplied=supplied,
                settlement_cohorts=settlement_cohorts,
            )

        settlement["tier"] = settlement_tier(
            settlement["population"],
            self.content.settlements,
        )
        settlement["location"] = settlement.get("location_id")
        settlement["foundedDay"] = settlement.get("founded_day", 1)

        return {
            "locationType": location_type or "default",
            "populationBefore": population_before,
            "populationAfter": settlement["population"],
            "consumption": consumption,
            "production": production,
            "storesBefore": before_stores,
            "storesAfter": copy.deepcopy(settlement["stores"]),
            "needs": list(settlement["needs"]),
            "morale": {
                "before": morale_before,
                "after": settlement["morale"],
            },
            "unrest": {
                "before": unrest_before,
                "after": settlement["unrest"],
            },
            "status": {
                "before": prior_status,
                "after": settlement["status"],
                "reason": status_reasons,
            },
            "weekly": weekly_changes,
        }

    def _cohort_morale_metrics(
        self,
        world: WorldState,
        settlement: dict[str, Any],
        *,
        day: int,
        farm_food: int,
    ) -> dict[str, int]:
        population = max(0, self._int_value(settlement.get("population"), 0))
        population_units = (
            population + self.rules.daily.population_unit - 1
        ) // self.rules.daily.population_unit
        food_need = (
            population_units
            * self.rules.daily.consumption_per_unit.get("food", 0)
        )
        stores = settlement.get("stores")
        if not isinstance(stores, dict):
            raise ValueError("Settlement stores must be a mapping.")
        food = max(0, self._int_value(stores.get("food"), 0))
        food_security_days = food // food_need if food_need else 0
        farm_coverage_percent = (
            max(0, farm_food) * 100 // food_need
            if food_need
            else 0
        )

        population_cap = self.rules.weekly.population_cap
        population_capacity_percent = (
            population * 100 // population_cap
            if population_cap
            else 0
        )

        settlement_id = str(settlement.get("id", ""))
        last_event_day = max(
            (
                self._int_value(event.get("day"), 0)
                for event in world.internalEvents
                if isinstance(event, dict)
                and event.get("settlementId") == settlement_id
            ),
            default=0,
        )
        days_since_last_event = max(
            0,
            day - last_event_day if last_event_day else day,
        )
        return {
            "food_security_days": food_security_days,
            "population_capacity_percent": population_capacity_percent,
            "unrest": max(0, self._int_value(settlement.get("unrest"), 0)),
            "medical_supplies": max(0, self._int_value(stores.get("medical_supplies"), 0)),
            "defense": max(0, self._int_value(settlement.get("defense"), 0)),
            "farm_coverage_percent": farm_coverage_percent,
            "building_materials": max(
                0,
                self._int_value(stores.get("building_materials"), 0),
            ),
            "days_since_last_event": days_since_last_event,
        }

    def _harvest_farms(
        self,
        world: WorldState,
        settlement: dict[str, Any],
        location: dict[str, Any],
        day: int,
    ) -> int:
        settlement_location_id = settlement.get(
            "location_id",
            settlement.get("location"),
        )
        farms = [
            farm
            for farm in world.farms
            if isinstance(farm, dict)
            and farm.get("location_id") == settlement_location_id
        ]
        if not farms:
            return 0

        state = world._to_dict_shallow()
        harvest = sum(
            farm_daily_harvest(
                farm,
                location,
                state,
                day=day,
                seed=self.seed,
                content=None,
            )
            for farm in sorted(farms, key=lambda farm: str(farm.get("id", "")))
        )
        return (
            harvest * self._farm_output_multiplier_percent(settlement, day=day)
            // 100
        )

    def _feed_herds(
        self,
        world: WorldState,
        settlement: dict[str, Any],
        location: dict[str, Any],
        day: int,
        *,
        available_food: int = 0,
    ) -> int:
        settlement_location_id = settlement.get(
            "location_id",
            settlement.get("location"),
        )
        herds = [
            herd
            for herd in world.herds
            if isinstance(herd, dict)
            and herd.get("location_id") == settlement_location_id
        ]
        if not herds:
            return 0
        settlement_for_herds = settlement
        if available_food:
            settlement_for_herds = dict(settlement)
            settlement_stores = settlement.get("stores")
            if isinstance(settlement_stores, dict):
                settlement_for_herds["stores"] = dict(settlement_stores)
                settlement_for_herds["stores"]["food"] = (
                    int(settlement_stores.get("food", 0)) + available_food
                )
        content = load_animals_content()
        total_food = 0
        for herd in sorted(herds, key=lambda herd: str(herd.get("id", ""))):
            herd_population = sum(
                int(other.get("count", 0))
                for other in herds
                if other.get("species") == herd.get("species")
            )
            total_food += herd_daily_food(
                herd,
                location,
                settlement_for_herds,
                day=day,
                seed=self.seed,
                herd_population=herd_population,
                content=content,
            )
        return total_food

    def _expected_farm_food_per_day(
        self,
        world: WorldState,
        settlement: dict[str, Any],
        *,
        day: int,
    ) -> float:
        location_id = settlement.get(
            "location_id",
            settlement.get("location"),
        )
        location = self._find_location(world.locations, location_id)
        if location is None:
            return 0.0
        environment = location.get("environment")
        crops = load_crops_content()
        calendar = load_calendar()
        yearly_yield: list[float] = []
        for farm in world.farms:
            if (
                not isinstance(farm, dict)
                or farm.get("location_id") != location_id
            ):
                continue
            crop = crops.crop_by_id(str(farm.get("crop", "")))
            if crop is None:
                raise ValueError(f"Farm {farm.get('id')!r} references an unknown crop.")
            if farm.get("status") == "failed":
                failed_day = int(farm.get("failed_day", farm.get("planted_day", 1)))
                if day - failed_day <= crops.farms.recovery_days:
                    continue
            planted_day = int(farm.get("planted_day", 1))
            if day - planted_day < crop.growth_days:
                continue
            size = resolve_farm_size(farm.get("size"), crops)
            quality = float(farm.get("quality", crop.base_quality))
            annual_yield = 0.0
            for season in calendar.seasons:
                fits, fit_score, _reason = crop_fit(
                    crop,
                    environment,
                    season.id,
                    crops,
                )
                if not fits:
                    continue
                annual_yield += (
                    season.days
                    * crop.base_yield_per_size
                    * size
                    * quality
                    * crop.season_yield_multipliers[season.id]
                    * fit_score
                    * crop_fertility_multiplier(crop, environment)
                    * (1.0 - crop.daily_failure_chance)
                )
            yearly_yield.append(annual_yield / calendar.days_per_year)
        expected_food = math.fsum(yearly_yield)
        return (
            expected_food
            * self._farm_output_multiplier_percent(settlement, day=day)
            / 100
        )

    def _decay_player_attention(self, settlement: dict[str, Any]) -> None:
        attention = settlement.get("attention_by_player")
        if not isinstance(attention, dict):
            return
        faction_rules = self.content.faction_rules
        for player_id in sorted(tuple(attention)):
            try:
                current = max(0, int(attention[player_id]))
            except (TypeError, ValueError):
                raise ValueError(
                    f"Invalid attention value for player {player_id!r}: "
                    f"{attention[player_id]!r}"
                )
            updated = max(
                0,
                min(faction_rules.max_player_attention, current)
                - faction_rules.attention_decay_per_day,
            )
            if updated:
                attention[player_id] = updated
            else:
                attention.pop(player_id)

    def _advance_status(
        self,
        settlement: dict[str, Any],
        *,
        day: int,
        pressure: bool,
        supplied: bool,
    ) -> str:
        current = settlement.get("status", self.rules.status)
        grace_until = self._int_value(
            settlement.get("legacy_grace_until_day"),
            0,
        )
        pressure_ticks = self._int_value(
            settlement.get("status_pressure_ticks"),
            0,
        )
        recovery_ticks = self._int_value(
            settlement.get("status_recovery_ticks"),
            0,
        )

        if day <= grace_until:
            settlement["status_pressure_ticks"] = 0
            settlement["status_recovery_ticks"] = 0
            return "legacy_grace_period"

        if pressure:
            pressure_ticks += 1
            settlement["status_pressure_ticks"] = pressure_ticks
            settlement["status_recovery_ticks"] = 0
            if pressure_ticks >= self.rules.hysteresis.worsening_days:
                settlement["status"] = _WORSENING_STATUS.get(
                    current,
                    self.rules.status,
                )
                settlement["status_pressure_ticks"] = 0
                return "resources_below_threshold_for_consecutive_days"
            return "resources_below_threshold"

        settlement["status_pressure_ticks"] = 0
        if supplied:
            recovery_ticks += 1
            settlement["status_recovery_ticks"] = recovery_ticks
            if recovery_ticks >= self.rules.hysteresis.recovery_days:
                settlement["status"] = _RECOVERY_STATUS.get(
                    current,
                    self.rules.status,
                )
                settlement["status_recovery_ticks"] = 0
                return "stores_recovered_with_hysteresis_margin"
            return "stores_recovering"

        settlement["status_recovery_ticks"] = 0
        return "stores_between_pressure_and_recovery_thresholds"

    def _advance_current_survival(
        self,
        settlement: dict[str, Any],
        *,
        pressure: bool,
        supplied: bool,
    ) -> str:
        if settlement.get("status") == "abandoned":
            return "settlement_already_abandoned"

        starvation = self.rules.starvation
        stores = settlement.get("stores", {})
        food_empty = (
            not isinstance(stores, dict)
            or self._int_value(stores.get("food"), 0) <= 0
        )
        if food_empty:
            zero_days = self._int_value(
                settlement.get("zero_food_store_days"),
                0,
            ) + 1
            settlement["zero_food_store_days"] = zero_days
            population = max(
                0,
                self._int_value(settlement.get("population"), 0),
            )
            deaths, death_credit = self._accrue_population_loss(
                population,
                self._credit_value(settlement, "starvation_death_credit"),
                starvation.daily_death_rate,
            )
            emigration, emigration_credit = self._accrue_population_loss(
                population,
                self._credit_value(settlement, "starvation_emigration_credit"),
                starvation.daily_emigration_rate,
            )
            settlement["population"] = max(0, population - deaths - emigration)
            settlement["starvation_death_credit"] = death_credit
            settlement["starvation_emigration_credit"] = emigration_credit
        else:
            zero_days = 0
            settlement["zero_food_store_days"] = 0
            if supplied:
                settlement["starvation_death_credit"] = 0.0
                settlement["starvation_emigration_credit"] = 0.0

        population = self._int_value(settlement.get("population"), 0)
        if (
            population
            <= starvation.minimum_population_before_abandonment
            or zero_days >= starvation.abandonment_after_days
        ):
            settlement["status"] = "abandoned"
            settlement["status_pressure_ticks"] = 0
            settlement["status_recovery_ticks"] = 0
            return (
                "population_below_abandonment_threshold"
                if population <= starvation.minimum_population_before_abandonment
                else "food_stores_empty_for_abandonment_period"
            )

        if zero_days >= starvation.collapsing_after_days:
            settlement["status"] = "collapsing"
            settlement["status_pressure_ticks"] = 0
            settlement["status_recovery_ticks"] = 0
            return "food_stores_empty_for_collapse_period"
        if zero_days >= starvation.strained_after_days:
            settlement["status"] = "strained"
            settlement["status_pressure_ticks"] = 0
            settlement["status_recovery_ticks"] = 0
            return "food_stores_empty_for_strain_period"

        if pressure:
            pressure_ticks = self._int_value(
                settlement.get("status_pressure_ticks"),
                0,
            ) + 1
            settlement["status_pressure_ticks"] = pressure_ticks
            settlement["status_recovery_ticks"] = 0
            if pressure_ticks >= self.rules.hysteresis.worsening_days:
                if settlement.get("status") in {"growing", "stable"}:
                    settlement["status"] = "strained"
                settlement["status_pressure_ticks"] = 0
                return "resources_below_threshold_for_consecutive_days"
            return "resources_below_threshold"

        settlement["status_pressure_ticks"] = 0
        if supplied:
            recovery_ticks = self._int_value(
                settlement.get("status_recovery_ticks"),
                0,
            ) + 1
            settlement["status_recovery_ticks"] = recovery_ticks
            if recovery_ticks >= self.rules.hysteresis.recovery_days:
                if settlement.get("status") in {
                    "strained",
                    "starving",
                    "collapsing",
                }:
                    settlement["status"] = "stable"
                settlement["status_recovery_ticks"] = 0
                return "stores_recovered_with_hysteresis_margin"
            return "stores_recovering"

        settlement["status_recovery_ticks"] = 0
        return "stores_between_pressure_and_recovery_thresholds"

    @staticmethod
    def _credit_value(settlement: dict[str, Any], key: str) -> float:
        try:
            credit = float(settlement.get(key, 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid settlement {key}: {settlement.get(key)!r}") from exc
        if not math.isfinite(credit) or not 0.0 <= credit < 1.0:
            raise ValueError(f"Invalid settlement {key}: {credit!r}")
        return credit

    @staticmethod
    def _accrue_population_loss(
        population: int,
        credit: float,
        rate: float,
    ) -> tuple[int, float]:
        total = credit + population * rate
        loss = math.floor(total)
        return loss, round(total - loss, 12)

    def _apply_weekly_changes(
        self,
        world: WorldState,
        settlement: dict[str, Any],
        *,
        day: int,
        supplied: bool,
        settlement_cohorts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.rules_mode == "current":
            settlement_cohorts = initialize_settlement_cohorts(
                world,
                settlement,
                world.cohorts,
                settlement_cohorts=settlement_cohorts,
            )
        before_population = self._int_value(settlement.get("population"), 0)
        before_defense = self._int_value(settlement.get("defense"), 0)
        population_delta = 0
        population_cap = (
            self.rules.weekly.population_cap
            if self.rules_mode == "current"
            else self.rules.weekly.legacy_population_cap
        )
        if self.rules_mode != "current" and settlement.get("status") in {
            "starving",
            "collapsing",
            "abandoned",
        }:
            population_delta = -min(
                self.rules.weekly.population_decline,
                self.rules.weekly.max_population_change,
            )
        elif self.rules_mode == "current":
            if settlement.get("status") not in {"collapsing", "abandoned"}:
                population_delta = self._migration_arrivals(
                    settlement,
                    day=day,
                    capacity=population_cap,
                    food_economy_version=world.foodEconomyVersion,
                    expected_farm_food_per_day=self._expected_farm_food_per_day(
                        world,
                        settlement,
                        day=day,
                    ),
                )
        elif supplied and settlement.get("status") in {"stable", "growing"}:
            population_delta = min(
                self.rules.weekly.population_growth,
                self.rules.weekly.max_population_change,
            )
        settlement["population"] = max(
            0,
            min(
                population_cap,
                before_population + population_delta,
            ),
        )
        if self.rules_mode == "current":
            arrivals = max(
                0,
                settlement["population"] - before_population,
            )
            reconcile_settlement_cohorts(
                settlement,
                world.cohorts,
                cohort_records=settlement_cohorts,
                arrivals=arrivals,
                preferred_tags=migration_preferred_tags(world, settlement),
                arrival_key=str(day),
                seed=world.seed,
            )
        established_farms = []
        if (
            self.rules_mode == "current"
            and self.npc_farming_enabled
            and world.foodEconomyVersion >= 1
        ):
            established_farms = self._establish_npc_farms(
                world,
                settlement,
                day=day,
            )

        if self.rules_mode == "current":
            reevaluate_settlement_cohort_templates(
                world,
                settlement,
                world.cohorts,
                day=day,
                settlement_cohorts=settlement_cohorts,
            )

        unrest_event = (
            self._apply_unrest_event(
                world,
                settlement,
                settlement_cohorts,
                day=day,
            )
            if self.rules_mode == "current"
            else None
        )

        defense_delta = (
            self.rules.weekly.defense_supplied_delta
            if supplied
            else self.rules.weekly.defense_depleted_delta
        )
        settlement["defense"] = self._clamp_stat(
            before_defense,
            defense_delta,
            self.rules.weekly.max_stat_change,
        )

        leader_change = self._check_leader(world, settlement)
        cohort_unrest_change = None
        if self.rules_mode == "current":
            unrest_before = self._int_value(settlement.get("unrest"), 0)
            unrest_after = self._clamp_stat(
                unrest_before,
                cohort_unrest_delta(settlement_cohorts or []),
                self.rules.weekly.max_stat_change,
            )
            settlement["unrest"] = unrest_after
            cohort_unrest_change = {
                "before": unrest_before,
                "delta": unrest_after - unrest_before,
                "after": unrest_after,
            }
        abandonment_population = (
            self.rules.starvation.minimum_population_before_abandonment
            if self.rules_mode == "current"
            else 0
        )
        if settlement["population"] <= abandonment_population:
            settlement["status"] = "abandoned"
        if self.rules_mode == "current":
            update_settlement_radii(
                settlement,
                world.cohorts,
            )
        changes: dict[str, Any] = {
            "population": {
                "before": before_population,
                "after": settlement["population"],
            },
            "defense": {
                "before": before_defense,
                "after": settlement["defense"],
            },
            "leader": leader_change,
        }
        if cohort_unrest_change is not None:
            changes["cohortUnrest"] = cohort_unrest_change
        if unrest_event is not None:
            changes["unrestEvent"] = unrest_event
        if established_farms:
            changes["farmsEstablished"] = established_farms
        settlement["populationLastChangedDay"] = day
        return changes

    def _apply_unrest_event(
        self,
        world: WorldState,
        settlement: dict[str, Any],
        cohorts: list[dict[str, Any]],
        *,
        day: int,
    ) -> dict[str, Any] | None:
        if (
            self.unrest_events is None
            or settlement.get("status") == "abandoned"
        ):
            return None

        settlement_id = str(settlement.get("id", ""))
        population = max(0, self._int_value(settlement.get("population"), 0))
        cooldowns = settlement.get("unrest_event_last_days", {})
        if cooldowns is None:
            cooldowns = {}
        if not isinstance(cooldowns, dict):
            raise ValueError("Settlement unrest_event_last_days must be a mapping.")

        for event in sorted(self.unrest_events.events, key=lambda item: item.id):
            trigger = event.trigger
            if self._int_value(settlement.get("unrest"), 0) < trigger.minimum_unrest:
                continue
            if (
                trigger.maximum_population is not None
                and population > trigger.maximum_population
            ):
                continue

            last_day = cooldowns.get(event.id)
            if last_day is not None:
                if isinstance(last_day, bool) or not isinstance(last_day, int):
                    raise ValueError(
                        f"Invalid unrest-event cooldown for {event.id!r}."
                    )
                if day - last_day < event.cooldown_days:
                    continue

            affected_cohorts = []
            affected_population = 0
            for cohort in sorted(cohorts, key=lambda item: str(item.get("id", ""))):
                tags = cohort.get("tags", [])
                if not isinstance(tags, list):
                    raise ValueError(
                        f"Cohort {cohort.get('id', '<unknown>')!r} has invalid tags."
                    )
                normalized_tags = {
                    tag.casefold() for tag in tags if isinstance(tag, str)
                }
                if (
                    trigger.required_cohort_tag is not None
                    and trigger.required_cohort_tag not in normalized_tags
                ):
                    continue
                grievances = cohort.get("grievances", [])
                if grievances is None:
                    grievances = []
                if not isinstance(grievances, list):
                    raise ValueError(
                        f"Cohort {cohort.get('id', '<unknown>')!r} has invalid grievances."
                    )
                has_grievance = (
                    trigger.grievance_kind is None
                    or any(
                        isinstance(grievance, dict)
                        and grievance.get("kind") == trigger.grievance_kind
                        for grievance in grievances
                    )
                )
                if not has_grievance:
                    continue
                count = cohort.get("count", 0)
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise ValueError(
                        f"Cohort {cohort.get('id', '<unknown>')!r} has invalid count."
                    )
                if count:
                    affected_cohorts.append(cohort)
                    affected_population += count

            affected_share = (
                affected_population / population
                if population
                else 0.0
            )
            if (
                trigger.grievance_kind is not None
                and affected_share
                < trigger.minimum_affected_population_share
            ):
                continue
            if trigger.required_cohort_tag is not None and not affected_cohorts:
                continue
            roll = self._hash_fraction(
                f"unrest-event:{settlement_id}:{event.id}:{day}"
            )
            if roll >= event.base_chance:
                continue

            leader = ensure_character(
                world,
                settlement,
                role_reference("settlement_leader"),
                day=day,
            )
            representative = (
                ensure_character(
                    world,
                    settlement,
                    role_reference("cohort_representative"),
                    affected_cohorts[0],
                    day=day,
                )
                if affected_cohorts
                else None
            )
            effects = event.effects
            settlement["unrest"] = max(
                0,
                min(
                    100,
                    self._int_value(settlement.get("unrest"), 0)
                    + effects.unrest_delta,
                ),
            )
            settlement["morale"] = max(
                0,
                min(
                    100,
                    self._int_value(settlement.get("morale"), 0)
                    + effects.morale_delta,
                ),
            )
            settlement["defense"] = max(
                0,
                min(
                    100,
                    self._int_value(settlement.get("defense"), 0)
                    + effects.defense_delta,
                ),
            )
            stores = settlement.get("stores")
            if not isinstance(stores, dict):
                raise ValueError("Settlement stores must be a mapping.")
            for resource, delta in sorted(effects.resource_deltas.items()):
                stores[resource] = max(
                    0,
                    self._int_value(stores.get(resource), 0) + delta,
                )

            for cohort in affected_cohorts:
                cohort["morale"] = max(
                    0,
                    min(
                        100,
                        self._int_value(cohort.get("morale"), 50)
                        + effects.affected_cohort_morale_delta,
                    ),
                )
                if effects.grievance_severity_delta:
                    grievances = cohort.get("grievances", [])
                    for grievance in grievances:
                        if (
                            isinstance(grievance, dict)
                            and grievance.get("kind") == trigger.grievance_kind
                        ):
                            severity = grievance.get("severity", 1)
                            if (
                                isinstance(severity, bool)
                                or not isinstance(severity, int)
                            ):
                                raise ValueError(
                                    "Unrest-event grievance severity must be an integer."
                                )
                            grievance["severity"] = max(
                                1,
                                min(3, severity + effects.grievance_severity_delta),
                            )

            if effects.emigration_percent is not None:
                if (
                    effects.emigration_minimum is None
                    or effects.emigration_maximum is None
                ):
                    raise ValueError(
                        f"Unrest event {event.id!r} has incomplete emigration bounds."
                    )
                percentage_loss = int(population * effects.emigration_percent)
                requested_loss = min(
                    effects.emigration_maximum,
                    max(effects.emigration_minimum, percentage_loss),
                )
                population_loss = min(
                    max(0, population - 1),
                    requested_loss,
                )
            else:
                population_loss = min(population, effects.emigration_count)
            if population_loss:
                settlement["population"] = population - population_loss
                reconcile_settlement_cohorts(
                    settlement,
                    world.cohorts,
                    cohort_records=cohorts,
                )
            if effects.farm_output_multiplier_percent is not None:
                duration = effects.farm_output_duration_days
                if duration is None:
                    raise ValueError(
                        f"Unrest event {event.id!r} is missing modifier duration."
                    )
                modifiers = settlement.get("farm_output_modifiers", [])
                if modifiers is None:
                    modifiers = []
                if not isinstance(modifiers, list):
                    raise ValueError(
                        "Settlement farm_output_modifiers must be a list."
                    )
                modifiers.append({
                    "event_id": event.id,
                    "multiplier_percent": effects.farm_output_multiplier_percent,
                    "starts_day": day + 1,
                    "expires_day": day + 1 + duration,
                })
                settlement["farm_output_modifiers"] = modifiers

            cooldowns = dict(cooldowns)
            cooldowns[event.id] = day
            settlement["unrest_event_last_days"] = cooldowns
            if (
                settlement["population"]
                <= self.rules.starvation.minimum_population_before_abandonment
            ):
                settlement["status"] = "abandoned"
            update_character_lifecycle(world, settlement, day=day)

            record = {
                "type": "settlement_unrest_event",
                "day": day,
                "settlementId": settlement_id,
                "eventId": event.id,
                "label": event.label,
                "summary": event.summary,
            }
            if leader is not None:
                record.update({
                    "characterId": leader["id"],
                    "characterName": leader["name"],
                    "characterRole": role_label(leader["role"]),
                })
            if representative is not None:
                record.update({
                    "cohortCharacterId": representative["id"],
                    "cohortCharacterName": representative["name"],
                    "cohortCharacterRole": role_label(representative["role"]),
                })
            if not isinstance(world.internalEvents, list):
                raise ValueError("World internalEvents must be a list.")
            world.internalEvents.append(record)
            result = {
                "eventId": event.id,
                "label": event.label,
                "populationLoss": population_loss,
                "unrest": settlement["unrest"],
            }
            if leader is not None:
                result.update({
                    "characterId": leader["id"],
                    "characterName": leader["name"],
                    "characterRole": role_label(leader["role"]),
                })
            if representative is not None:
                result.update({
                    "cohortCharacterId": representative["id"],
                    "cohortCharacterName": representative["name"],
                    "cohortCharacterRole": role_label(representative["role"]),
                })
            return result
        return None

    @staticmethod
    def _prune_farm_output_modifiers(
        settlement: dict[str, Any],
        *,
        day: int,
    ) -> None:
        modifiers = settlement.get("farm_output_modifiers")
        if modifiers is None:
            return
        if not isinstance(modifiers, list):
            raise ValueError("Settlement farm_output_modifiers must be a list.")
        active_modifiers = []
        for modifier in modifiers:
            if not isinstance(modifier, dict):
                raise ValueError("Settlement farm output modifier must be a mapping.")
            expires_day = modifier.get("expires_day")
            starts_day = modifier.get("starts_day")
            if (
                isinstance(expires_day, bool)
                or not isinstance(expires_day, int)
                or isinstance(starts_day, bool)
                or not isinstance(starts_day, int)
            ):
                raise ValueError("Farm output modifier dates must be integers.")
            if day < expires_day:
                active_modifiers.append(modifier)
        if active_modifiers:
            settlement["farm_output_modifiers"] = active_modifiers
        else:
            settlement.pop("farm_output_modifiers", None)

    @staticmethod
    def _farm_output_multiplier_percent(
        settlement: dict[str, Any],
        *,
        day: int,
    ) -> int:
        modifiers = settlement.get("farm_output_modifiers", [])
        if modifiers is None:
            return 100
        if not isinstance(modifiers, list):
            raise ValueError("Settlement farm_output_modifiers must be a list.")
        if not all(isinstance(modifier, dict) for modifier in modifiers):
            raise ValueError("Settlement farm output modifier must be a mapping.")
        multiplier = 100
        for modifier in sorted(
            modifiers,
            key=lambda item: (
                str(item.get("event_id", "")),
                int(item.get("starts_day", 0)),
            ),
        ):
            starts_day = modifier.get("starts_day")
            expires_day = modifier.get("expires_day")
            percent = modifier.get("multiplier_percent")
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (starts_day, expires_day, percent)
            ):
                raise ValueError("Farm output modifier values must be integers.")
            if starts_day <= day < expires_day:
                if not 1 <= percent <= 100:
                    raise ValueError(
                        f"Invalid farm output multiplier: {percent!r}."
                    )
                multiplier = multiplier * percent // 100
        return multiplier

    def _establish_npc_farms(
        self,
        world: WorldState,
        settlement: dict[str, Any],
        *,
        day: int,
    ) -> list[str]:
        rules = self.rules.npc_farming
        maximum = rules.max_new_farms_per_settlement_per_week
        if maximum <= 0 or settlement.get("status") == "abandoned":
            return []

        location_id = str(
            settlement.get("location_id", settlement.get("location", ""))
        )
        location = next(
            (
                item for item in world.locations
                if isinstance(item, dict) and str(item.get("id", "")) == location_id
            ),
            None,
        )
        if location is None:
            return []

        crops = load_crops_content()
        farm_size = resolve_farm_size(None, crops)
        tier = settlement_tier(
            max(0, self._int_value(settlement.get("population"), 0)),
            self.content.settlements,
        )
        farm_cap = crops.farms.max_farms_for_tier(tier)
        farms_at_location = sum(
            1
            for farm in world.farms
            if isinstance(farm, dict)
            and farm.get("location_id") == location_id
        )
        if farms_at_location >= farm_cap:
            return []

        season = str(calendar_for_day(day)["currentSeason"])
        best_crop = best_season_resilient_crop(
            self.rules.starting_assets.farm_crop_candidates,
            location.get("environment"),
            season,
            crops,
        )
        if best_crop is None:
            return []
        crop, _fit_score = best_crop
        planting_cost = crops.farms.planting_cost(farm_size)
        stores = settlement.get("stores")
        if not isinstance(stores, dict) or any(
            self._int_value(stores.get(resource), 0) < amount
            for resource, amount in planting_cost.items()
        ):
            return []

        established: list[str] = []
        period = day // self.rules.weekly.interval_days
        output_multiplier = self._farm_output_multiplier_percent(
            settlement,
            day=day,
        )
        for index in range(min(maximum, farm_cap - farms_at_location)):
            if any(
                self._int_value(stores.get(resource), 0) < amount
                for resource, amount in planting_cost.items()
            ):
                break
            roll = self._hash_fraction(
                f"settlement:{settlement.get('id', location_id)}:"
                f"npc-farm:{period}:{index}"
            )
            if roll >= rules.weekly_chance * output_multiplier / 100:
                continue

            farm_id = stable_farm_id(
                self.seed,
                f"npc:{day}:{index}",
                location_id,
                crop.id,
            )
            for resource, amount in planting_cost.items():
                stores[resource] = self._int_value(stores.get(resource), 0) - amount
            world.farms.append({
                "id": farm_id,
                "location_id": location_id,
                "crop": crop.id,
                "size": farm_size,
                "quality": crop.base_quality,
                "status": "growing",
                "planted_day": day,
                "yield_credit": 0.0,
            })
            established.append(farm_id)
            farms_at_location += 1
        return established

    def _migration_arrivals(
        self,
        settlement: dict[str, Any],
        *,
        day: int,
        capacity: int,
        food_economy_version: int = 0,
        expected_farm_food_per_day: float | None = None,
    ) -> int:
        population = max(0, self._int_value(settlement.get("population"), 0))
        if population >= capacity:
            return 0

        migration = self.rules.weekly.migration
        status = settlement.get("status", self.rules.status)
        if status in {"starving", "collapsing", "abandoned"}:
            return 0

        stores = settlement.get("stores", {})
        if not isinstance(stores, dict):
            return 0
        if self._int_value(stores.get("water"), 0) <= self.rules.needs_thresholds.get(
            "water",
            0,
        ):
            return 0
        water_ratio = min(
            1.0,
            max(0, self._int_value(stores.get("water"), 0))
            / migration.water_attraction_stores,
        )
        food_need = 0
        if food_economy_version >= 1:
            food_need = (
                math.ceil(population / self.rules.daily.population_unit)
                * self.rules.daily.consumption_per_unit.get("food", 0)
            )
            if (
                expected_farm_food_per_day is not None
                and expected_farm_food_per_day
                < food_need * migration.farm_food_coverage_minimum
            ):
                return 0
            if food_need > 0:
                food_days = max(0, self._int_value(stores.get("food"), 0)) / food_need
                food_security = (
                    (food_days - migration.food_security_zero_at_days)
                    / (
                        migration.food_security_full_at_days
                        - migration.food_security_zero_at_days
                    )
                )
                food_security = max(0.0, min(1.0, food_security))
            else:
                food_security = 1.0
            if food_security <= 0.0:
                return 0
            attractiveness = (
                migration.base_attractiveness
                + migration.food_attractiveness
                + migration.water_attractiveness * water_ratio
            ) * food_security * migration.status_multipliers.get(str(status), 0.0)
        else:
            if self._int_value(stores.get("food"), 0) <= self.rules.needs_thresholds.get(
                "food",
                0,
            ):
                return 0
            food_ratio = min(
                1.0,
                max(0, self._int_value(stores.get("food"), 0))
                / migration.food_attraction_stores,
            )
            attractiveness = (
                migration.base_attractiveness
                + migration.food_attractiveness * food_ratio
                + migration.water_attractiveness * water_ratio
            ) * migration.status_multipliers.get(str(status), 0.0)
        expected_arrivals = (
            migration.growth_rate
            * population
            * max(0.0, 1.0 - population / capacity)
            * attractiveness
        )
        mean_group_size = (
            migration.group_size_min + migration.group_size_max
        ) / 2
        expected_groups = expected_arrivals / mean_group_size
        settlement_id = str(
            settlement.get("id", settlement.get("location_id", "unknown"))
        )
        credit = settlement.get("migration_group_credit")
        if credit is None:
            credit = self._hash_fraction(
                f"settlement:{settlement_id}:migration-phase"
            )
        else:
            try:
                credit = float(credit)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Invalid migration group credit for settlement "
                    f"{settlement_id!r}: {credit!r}"
                )
            if not math.isfinite(credit) or not 0 <= credit < 1:
                raise ValueError(
                    f"Invalid migration group credit for settlement "
                    f"{settlement_id!r}: {credit!r}"
                )
        accumulated_groups = credit + expected_groups
        group_count = math.floor(accumulated_groups)
        settlement["migration_group_credit"] = (
            accumulated_groups - group_count
        )
        period = day // self.rules.weekly.interval_days
        roll_key = f"settlement:{settlement_id}:migration:{period}"

        arrivals = sum(
            migration.group_size_min
            + self._hash_index(
                f"{roll_key}:group:{index}",
                migration.group_size_max - migration.group_size_min + 1,
            )
            for index in range(group_count)
        )
        if expected_farm_food_per_day is not None and food_need > 0:
            coverage_target = (
                self.rules.daily.consumption_per_unit.get("food", 0)
                * migration.farm_food_coverage_minimum
            )
            if coverage_target > 0:
                supported_units = math.floor(
                    expected_farm_food_per_day / coverage_target
                )
                supported_population = (
                    supported_units * self.rules.daily.population_unit
                )
                arrivals = min(
                    arrivals,
                    max(0, supported_population - population),
                )
        return min(arrivals, capacity - population)

    def _hash_fraction(self, namespace: str) -> float:
        digest = hashlib.sha256(
            f"{self.seed}:{namespace}".encode("utf-8")
        ).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    def _hash_index(self, namespace: str, size: int) -> int:
        if size <= 0:
            raise ValueError("Cannot choose an index from an empty collection")
        digest = hashlib.sha256(
            f"{self.seed}:{namespace}".encode("utf-8")
        ).digest()
        return int.from_bytes(digest[:8], "big") % size

    def _check_leader(
        self,
        world: WorldState,
        settlement: dict[str, Any],
    ) -> dict[str, Any] | None:
        if self.rules_mode == "current":
            if get_settlement_leader(world, settlement) is not None:
                return None
            leader_role = role_reference("settlement_leader")
            previous_leaders = [
                character
                for character in world.characters
                if isinstance(character, dict)
                and character.get("settlement_id") == settlement.get("id")
                and character.get("role") == leader_role
            ]
            if not previous_leaders:
                return None
            previous = max(
                previous_leaders,
                key=lambda character: (
                    character.get("ordinal", 0)
                    if isinstance(character.get("ordinal"), int)
                    else 0,
                    str(character.get("id", "")),
                ),
            )
            replacement = ensure_character(
                world,
                settlement,
                leader_role,
                day=max(1, world.currentDay),
            )
            return {
                "previous": previous.get("id"),
                "replacement": replacement.get("id") if replacement else None,
                "reason": (
                    "current_leader_unavailable"
                    if replacement is not None
                    else "no_named_character_available"
                ),
            }

        npcs = world.npcs
        # Deprecated: legacy rules preserve settlement NPC leadership for old saves.
        current_id = settlement.get("leader_npc_id")
        current = npcs.get(str(current_id)) if isinstance(npcs, dict) else None
        if isinstance(current, dict) and current.get("status", "alive") == "alive":
            return None

        faction_id = settlement.get("faction_id")
        candidates = sorted(
            (
                (str(npc_id), npc)
                for npc_id, npc in npcs.items()
                if isinstance(npc, dict)
                and isinstance(faction_id, str)
                and npc.get("faction_id") == faction_id
                and npc.get("status", "alive") == "alive"
            ),
            key=lambda item: item[0],
        )
        if not candidates:
            return {
                "previous": current_id,
                "replacement": None,
                "reason": "no_living_faction_npc_available",
            }
        replacement_id = candidates[0][0]
        settlement["leader_npc_id"] = replacement_id
        return {
            "previous": current_id,
            "replacement": replacement_id,
            "reason": "current_leader_unavailable",
        }

    def _recompute_faction_populations(
        self,
        world: WorldState,
    ) -> dict[str, dict[str, Any]]:
        settlement_populations: dict[str, int] = {}
        for settlement in world.settlements:
            if not isinstance(settlement, dict):
                continue
            faction_id = settlement.get("faction_id")
            if isinstance(faction_id, str):
                settlement_populations[faction_id] = (
                    settlement_populations.get(faction_id, 0)
                    + max(0, self._int_value(settlement.get("population"), 0))
                )

        changes: dict[str, dict[str, Any]] = {}
        factions = sorted(
            (item for item in world.factions if isinstance(item, dict)),
            key=lambda item: str(item.get("id", "")),
        )
        for faction in factions:
            faction_id = str(faction.get("id", ""))
            settlement_population = settlement_populations.get(faction_id, 0)
            current_population = max(
                0,
                self._int_value(faction.get("population"), 0),
            )
            roaming = faction.get("roaming_population")
            if not isinstance(roaming, int):
                roaming = max(0, current_population - settlement_population)
            else:
                last_derived = faction.get("population_last_derived")
                if isinstance(last_derived, int):
                    roaming += current_population - last_derived
            roaming = max(
                0,
                min(
                    self.rules.weekly.roaming_population_cap,
                    roaming,
                ),
            )
            total = settlement_population + roaming
            previous = faction.get("population")
            faction["roaming_population"] = roaming
            faction["population"] = total
            faction["population_last_derived"] = total
            if previous != total:
                changes[faction_id] = {
                    "settlementPopulation": settlement_population,
                    "roamingPopulation": roaming,
                    "populationBefore": previous,
                    "populationAfter": total,
                    "reason": "settlement_population_plus_roaming_population",
                }
        return changes

    def _needs(self, stores: dict[str, Any]) -> list[str]:
        return sorted(
            resource
            for resource, threshold in self.rules.needs_thresholds.items()
            if self._int_value(stores.get(resource), 0) <= threshold
        )

    @staticmethod
    def _find_location(
        locations: Any,
        location_id: Any,
    ) -> dict[str, Any] | None:
        if isinstance(locations, dict):
            location = locations.get(location_id)
            if isinstance(location, dict):
                return location
            return next(
                (
                    item
                    for item in locations.values()
                    if isinstance(item, dict) and item.get("id") == location_id
                ),
                None,
            )
        if isinstance(locations, list):
            return next(
                (
                    item for item in locations
                    if isinstance(item, dict) and item.get("id") == location_id
                ),
                None,
            )
        return None

    @staticmethod
    def _int_value(value: Any, default: int) -> int:
        return value if isinstance(value, int) else default

    @staticmethod
    def _clamp_stat(current: int, delta: int, max_change: int) -> int:
        bounded_delta = max(-max_change, min(max_change, delta))
        return max(0, min(100, current + bounded_delta))

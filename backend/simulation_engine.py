from __future__ import annotations

import copy
import hashlib
import math
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from action_registry import EFFECT_HANDLER_NAMES, EffectRecord, get_live_actions
from animals_content import load_animals_content
from animals_system import (
    harvest_wildlife,
    herd_capacity,
    stable_herd_id,
)
from calendar_data import calendar_for_day
from calendar_data import update_calendar_fields
from cohort_system import initialize_settlement_cohorts
from territory_system import initialize_settlement_radii
from character_system import get_settlement_leader
from economy import apply_action_yield, cap_resource_stores, get_health_recovery_config
from crops_content import load_crops_content
from farm_system import crop_fit, farm_quality, resolve_farm_size, stable_farm_id
from environment_profiles import environment_profile_for_coordinates
from probability_config import (
    DEFAULT_PLAN_QUALITY,
    PLAN_TIER_SHIFT,
    ZERO_CHANCE,
    clamp_player_stat,
)
from location_lookup import resolve_cell_target, resolve_location_id
from plan_features import PlanFeatures
from probability_engine import (
    ChainResult,
    ProbabilityStep,
    evaluate_probability_step,
    run_chain,
)
from membership_content import load_membership_content
from membership_system import (
    active_memberships,
    apply_rejected_attention,
    consume_offered_items,
    credit_offered_items,
    grant_founder_membership,
    grant_join_membership,
    leave_membership,
    offered_item_names,
    resolve_settlement_id,
    set_rejected_join_cooldown,
    validate_offerings,
)
from world_content import load_world_content

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from world_state import (
    GRID_SIZE,
    materialize_poi,
    settlement_tier,
    stable_founded_site_id,
    sync_settlement_locations,
)
from settlement_tick import SettlementTick
from information_layer import InformationLayer
from road_network import attach_location

_ACTION_REGISTRY = get_live_actions()
_REGISTRY_ONLY_ACTIONS = frozenset({"fortify", "craft_repair", "signal"})


def _location_cell(location: dict[str, Any]) -> tuple[int, int] | None:
    coordinates = location.get("coordinates")
    if not isinstance(coordinates, dict):
        return None
    x, y = coordinates.get("x"), coordinates.get("y")
    if type(x) is not int or type(y) is not int:
        return None
    return x, y


def _districts_for_cell(
    layout: Any,
    cell: tuple[int, int],
) -> list[dict[str, Any]]:
    if not isinstance(layout, dict):
        return []
    districts = layout.get("districts", [])
    if not isinstance(districts, list):
        return []
    x, y = cell
    matches = []
    for district in districts:
        if not isinstance(district, dict):
            continue
        area = district.get("area")
        if not isinstance(area, dict):
            continue
        area_x, area_y = area.get("x"), area.get("y")
        width, height = area.get("width"), area.get("height")
        if not all(type(value) is int for value in (area_x, area_y, width, height)):
            continue
        if width > 0 and height > 0 and (
            area_x <= x < area_x + width
            and area_y <= y < area_y + height
        ):
            matches.append(district)
    return matches


def _world_river_cells(state: dict[str, Any]) -> set[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()

    def add_cell(value: Any) -> None:
        if (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and type(value[0]) is int
            and type(value[1]) is int
        ):
            cells.add((value[0], value[1]))

    def add_feature(feature: Any) -> None:
        if not isinstance(feature, dict) or feature.get("type") != "river":
            return
        raw_cells = feature.get("cells", [])
        if isinstance(raw_cells, list):
            for value in raw_cells:
                add_cell(value)
        raw_path = feature.get("path", [])
        if isinstance(raw_path, list):
            for point in raw_path:
                if isinstance(point, dict):
                    add_cell((point.get("x"), point.get("y")))
                else:
                    add_cell(point)

    for feature in state.get("geography", []):
        add_feature(feature)
    layout = state.get("cityLayout")
    if isinstance(layout, dict):
        for feature in layout.get("geography", []):
            add_feature(feature)
        network = layout.get("roadNetwork")
        if isinstance(network, dict):
            for cell in network.get("riverCells", []):
                add_cell(cell)
            for path in network.get("riverPaths", []):
                if isinstance(path, list):
                    for cell in path:
                        add_cell(cell)
    return cells


@dataclass(frozen=True)
class StructuredAction:
    actionId: str
    actionType: str
    actor: str
    target: str
    parameters: dict[str, Any] = field(default_factory=dict)
    timeCost: int | None = None
    resourceCost: dict[str, int] = field(default_factory=dict)
    risks: list[str] = field(default_factory=list)
    prerequisites: list[str] = field(default_factory=list)


@dataclass
class SimulationResult:
    actionId: str
    actionType: str
    timeConsumed: int
    resourceChanges: dict[str, int]
    playerStatusChanges: list[dict[str, Any]]
    locationChanges: list[dict[str, Any]]
    encounterProbability: float
    encounterOccurred: bool
    encounterDetails: dict[str, Any]
    factionRelationshipChanges: list[dict[str, Any]]
    informationDiscovered: list[dict[str, Any]]
    worldEventsTriggered: list[dict[str, Any]]
    updatedWorldState: dict[str, Any]
    outcomeTier: str = "success"
    socialOutcome: dict[str, Any] = field(default_factory=dict)
    rejected: bool = False
    rejectionReason: str | None = None
    physicallyImpossible: bool = False
    impossibleReason: str | None = None
    rollLog: list[dict[str, Any]] = field(default_factory=list)
    interruptStep: str | None = None
    planQuality: float = 0.0
    planReasons: list[dict[str, str]] = field(default_factory=list)
    encounterOutcome: dict[str, Any] | None = None
    resolvedAction: StructuredAction | None = None


class SimulationEngine:
    POLICY_ACTIONS = {
        "resource_policy",
        "diplomatic_stance",
        "infrastructure_investment",
        "population_policy",
        "personal_development",
    }
    ACTIONS = {
        "resource_policy",
        "diplomatic_stance",
        "infrastructure_investment",
        "population_policy",
        "personal_development",
        "travel",
        "search",
        "scavenge",
        "gather",
        "build",
        "reinforce",
        "rest",
        "communicate",
        "negotiate",
        "attack",
        "defend",
        "trade",
        "recruit",
        "send_mission",
        "establish_settlement",
        "establish_farm",
        "establish_herd",
        "hunt",
        "slaughter",
        "join_settlement",
        "leave_settlement",
        "fortify",
        "craft_repair",
        "signal",
        "forage",
        "failed_attempt",
        "ambient_noise",
    }

    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed if seed is not None else 1337

    def auto_resolve_policy_day(
        self,
        world_state: dict | Any,
        actor_id: str,
        policy: dict[str, Any],
        day_index: int,
        *,
        _owned_world: bool = False,
    ) -> SimulationResult:
        """Resolve one internal tactical day from the player's strategic policy."""
        if _owned_world and hasattr(world_state, "_to_dict_shallow"):
            raw_state = world_state._to_dict_shallow()
        else:
            raw_state = world_state.to_dict() if hasattr(world_state, "to_dict") else world_state
        player = self._get_player(raw_state, actor_id)
        location = resolve_location_id(raw_state, player.get("location")) if player else None
        if not location:
            locations = raw_state.get("locations", [])
            if isinstance(locations, dict):
                location_entries = locations.items()
            elif isinstance(locations, list):
                location_entries = ((None, item) for item in locations)
            else:
                location_entries = ()
            for location_key, item in location_entries:
                if not isinstance(item, dict) or not item.get("discovered"):
                    continue
                location_value = item.get("id")
                if not isinstance(location_value, str):
                    location_value = location_key
                location = resolve_location_id(raw_state, location_value)
                if location is not None:
                    break
            if not location:
                location = "location_shelter"

        action_type = str(policy.get("actionType", policy.get("type", ""))).casefold()
        focus = str(policy.get("focus", policy.get("stance", ""))).casefold()
        start_day = int(policy.get("startDay", day_index))
        days_since_commitment = day_index - start_day
        commitment_days = max(1, int(policy.get("commitmentDays", 21)))
        pivotal_timing = str(policy.get("pivotalTiming", "culmination")).casefold()
        pivotal_day = 0 if pivotal_timing == "immediate" else commitment_days - 1
        mission_target = self._policy_mission_target(raw_state, focus)
        pivotal_target = self._policy_location_target(raw_state, focus, location)
        tactical_target = location

        pivotal_action_type: str | None = None
        if days_since_commitment == pivotal_day and mission_target:
            pivotal_action_type = "send_mission"
            tactical_target = mission_target
        elif days_since_commitment == pivotal_day and action_type == "infrastructure_investment" and "herd" in focus:
            pivotal_action_type = "establish_herd"
        elif days_since_commitment == pivotal_day and action_type == "infrastructure_investment" and "farm" in focus:
            pivotal_action_type = "establish_farm"
        elif days_since_commitment == pivotal_day and action_type == "infrastructure_investment" and any(
            keyword in focus for keyword in ("settlement", "found", "establish")
        ):
            pivotal_action_type = "establish_settlement"
        elif days_since_commitment == pivotal_day and action_type == "resource_policy" and pivotal_target:
            pivotal_action_type = "travel"
            tactical_target = pivotal_target
        elif days_since_commitment == pivotal_day and action_type in {"personal_development", "infrastructure_investment", "diplomatic_stance"}:
            if any(keyword in focus for keyword in ("attack", "aggressive", "hostile", "raid", "assault")):
                pivotal_action_type = "attack"
            elif any(keyword in focus for keyword in ("defend", "defensive", "protect", "guard", "security")):
                pivotal_action_type = "defend"

        if action_type == "resource_policy":
            if pivotal_action_type is not None:
                tactical_type = pivotal_action_type
            elif mission_target:
                tactical_type = "search"
            elif any(keyword in focus for keyword in ("slaughter", "cull")):
                tactical_type = "slaughter"
            elif "hunt" in focus:
                tactical_type = "hunt"
            elif any(keyword in focus for keyword in ("scavenge", "loot", "salvage", "raid")):
                tactical_type = "scavenge"
            elif "search" in focus or "scout" in focus:
                tactical_type = "search"
            else:
                tactical_type = "gather"
        elif action_type == "diplomatic_stance":
            if pivotal_action_type is not None:
                tactical_type = pivotal_action_type
            elif mission_target:
                tactical_type = "rest"
            elif any(keyword in focus for keyword in ("communicate", "message", "talk", "contact")):
                tactical_type = "communicate"
            elif "alliance" in focus or "negotiate" in focus:
                tactical_type = "negotiate"
            else:
                tactical_type = "trade"
        elif action_type == "infrastructure_investment":
            if pivotal_action_type is not None:
                tactical_type = pivotal_action_type
            elif mission_target:
                tactical_type = "rest"
            elif any(keyword in focus for keyword in ("attack", "aggressive", "hostile", "raid", "assault")):
                tactical_type = "reinforce"
            elif "fortif" in focus:
                tactical_type = "fortify"
            elif "defen" in focus:
                tactical_type = "reinforce"
            else:
                tactical_type = "build"
        elif action_type == "population_policy":
            tactical_type = pivotal_action_type or ("rest" if mission_target else ("recruit" if "recruit" in focus else "search"))
        elif action_type == "personal_development":
            tactical_type = pivotal_action_type or (
                "rest"
                if mission_target or any(keyword in focus for keyword in ("attack", "aggressive", "hostile", "raid", "assault", "defend", "defensive"))
                else ("gather" if "crop" in focus or "invest" in focus else "rest")
            )
        else:
            tactical_type = pivotal_action_type or "rest"

        parameters: dict[str, Any] = {
            "autopilot": True,
            "policy": copy.deepcopy(policy),
        }
        if tactical_type == "establish_farm":
            crop_content = load_crops_content()
            crop = next(
                (
                    candidate for candidate in crop_content.crops
                    if candidate.id in focus
                    or candidate.name.casefold() in focus
                ),
                None,
            )
            if crop is not None:
                parameters["crop"] = crop.id
            size = next(
                (
                    label for label in crop_content.farms.size_levels
                    if label in focus
                ),
                None,
            )
            if size is not None:
                parameters["size"] = size
        elif tactical_type in {"establish_herd", "slaughter"}:
            animal_content = load_animals_content()
            species = next(
                (
                    candidate for candidate in animal_content.species
                    if candidate.id.replace("_", " ") in focus
                    or candidate.name.casefold() in focus
                    or f"{candidate.name.casefold()}s" in focus
                ),
                animal_content.species[0],
            )
            parameters["species"] = species.id
            count = re.search(r"\b(\d+)\b", focus)
            if count is not None:
                parameters["count"] = int(count.group(1))
            elif tactical_type == "establish_herd":
                parameters["count"] = animal_content.herds.default_count
            else:
                parameters["count"] = 1
        action = StructuredAction(
            actionId=f"autopilot-{actor_id}-{day_index}-{tactical_type}",
            actionType=tactical_type,
            actor=actor_id,
            target=tactical_target,
            parameters=parameters,
            timeCost=0,
            resourceCost={},
        )
        result = self.apply(
            world_state,
            action,
            rules="current",
            _copy_state=not _owned_world,
        )
        apply_action_yield(world_state, result, action)
        self.apply_rest_recovery(result, actor_id)
        result.resolvedAction = action
        return result

    def apply_rest_recovery(self, result: SimulationResult, actor_id: str) -> None:
        if result.actionType != "rest" or result.rejected or result.physicallyImpossible:
            return
        updated_state = result.updatedWorldState
        state = (
            updated_state.get("world_state", updated_state)
            if isinstance(updated_state, dict)
            else {}
        )
        player = self._get_player(state, actor_id)
        if player is None:
            return
        before = player.get("health", 100)
        after = clamp_player_stat(
            before + get_health_recovery_config()["rest_health_recovery"]
        )
        if after == before:
            return
        player["health"] = after
        change = next(
            (
                item for item in result.playerStatusChanges
                if item.get("playerId") == actor_id
            ),
            None,
        )
        if change is None:
            result.playerStatusChanges.append({
                "playerId": actor_id,
                "health": after - before,
            })
        else:
            change["health"] = after - before

    def _policy_location_target(self, state: dict[str, Any], focus: str, current_location: str) -> str | None:
        if not any(keyword in focus for keyword in ("travel", "move", "relocate", "explore")):
            return None
        current = self._get_location(state, current_location)
        current_coordinates = (current or {}).get("coordinates", {})
        locations = state.get("locations", [])
        if isinstance(locations, dict):
            location_entries = locations.items()
        elif isinstance(locations, list):
            location_entries = ((None, location) for location in locations)
        else:
            location_entries = ()
        for location_key, location in location_entries:
            if not isinstance(location, dict):
                continue
            location_id = str(location.get("id", location_key or ""))
            name = str(location.get("name", "")).casefold()
            tokens = [token for token in re.findall(r"[a-z0-9]+", name) if len(token) >= 4]
            named = location_id.casefold() in focus or (tokens and all(token in focus for token in tokens))
            if not named or location_id == current_location:
                continue
            coordinates = location.get("coordinates", {})
            distance = abs(int(coordinates.get("x", 0)) - int(current_coordinates.get("x", 0))) + abs(
                int(coordinates.get("y", 0)) - int(current_coordinates.get("y", 0))
            )
            if not location.get("discovered", False) or distance > 10:
                return location_id
        return None

    def _policy_mission_target(self, state: dict[str, Any], focus: str) -> str | None:
        if not any(keyword in focus for keyword in ("mission", "assign", "send")):
            return None
        player_match = re.search(r"player\s*#?\s*(\d+)", focus)
        if player_match:
            return f"player_{player_match.group(1)}"
        for faction in state.get("factions", []):
            faction_id = str(faction.get("id", ""))
            faction_name = str(faction.get("name", "")).casefold()
            if faction_id.casefold() in focus or faction_name and faction_name in focus:
                return faction_id
        return None

    def apply(
        self,
        world_state: dict | Any,
        action: StructuredAction,
        *,
        rules: Literal["legacy", "current"] = "legacy",
        _copy_state: bool = True,
    ) -> SimulationResult:
        if rules not in {"legacy", "current"}:
            raise ValueError(f"Unsupported action rules: {rules}")
        if _copy_state:
            raw_state = copy.deepcopy(
                world_state.to_dict()
                if hasattr(world_state, "to_dict")
                else world_state
            )
        elif hasattr(world_state, "_to_dict_shallow"):
            raw_state = world_state._to_dict_shallow()
        else:
            raw_state = world_state
        if "world_state" not in raw_state:
            raw_state = {"world_state": raw_state}
        state = raw_state["world_state"]

        if action.actionType not in self.ACTIONS:
            raise ValueError(f"Unsupported action type: {action.actionType}")
        if action.timeCost is None:
            definition = _ACTION_REGISTRY.get(action.actionType)
            action = replace(
                action,
                timeCost=definition.time_cost if definition is not None else 1,
            )

        rejection_reason = self._validate_target_entity(state, action, rules)
        if rejection_reason is not None:
            return SimulationResult(
                actionId=action.actionId,
                actionType=action.actionType,
                timeConsumed=0,
                resourceChanges={},
                playerStatusChanges=[],
                locationChanges=[],
                encounterProbability=ZERO_CHANCE,
                encounterOccurred=False,
                encounterDetails={"type": "hostile_encounter", "outcome": "not_applicable"},
                factionRelationshipChanges=[],
                informationDiscovered=[],
                worldEventsTriggered=[],
                updatedWorldState=state,
                outcomeTier="failure",
                rejected=True,
                rejectionReason=rejection_reason,
            )

        deterministic_seed = self._stable_seed(action.actionId, action.parameters.get("seed", self.seed))
        rng = deterministic_seed
        policy = action.parameters.get("policy")
        raw_plan_features = action.parameters.get("planFeatures")
        if raw_plan_features is None and isinstance(policy, dict):
            raw_plan_features = policy.get("planFeatures")
        plan_features = PlanFeatures.from_untrusted(raw_plan_features)
        chain = (
            ChainResult([], None, ZERO_CHANCE, False, None)
            if action.actionType == "leave_settlement"
            else run_chain(
                state,
                action,
                action.parameters.get("seed", self.seed),
                plan_quality=action.parameters.get("planQuality", DEFAULT_PLAN_QUALITY),
                plan_features=plan_features,
                chain_template=action.parameters.get("chainTemplate"),
                rules=rules,
            )
        )
        hunt_step = None
        if action.actionType == "hunt" and rules == "current":
            hunt_rules = load_animals_content().hunting
            hunt_step = evaluate_probability_step(
                state,
                action,
                action.parameters.get("seed", self.seed),
                name="hunt_success",
                kind="hunt",
                base=hunt_rules.success_base,
                plan_features=plan_features,
                rules=rules,
            )
            chain.steps.insert(0, hunt_step)

        if action.actionType in self.POLICY_ACTIONS:
            result = self._resolve_policy_commitment(state, action)
        elif action.actionType == "failed_attempt":
            result = self._resolve_failed_attempt(state, action)
        elif action.actionType == "travel":
            result = self._resolve_travel(state, action, rng)
        elif action.actionType == "search":
            result = self._resolve_search(state, action, rng)
        elif action.actionType == "scavenge":
            result = self._resolve_scavenge(state, action, rng)
        elif action.actionType == "gather":
            result = self._resolve_gather(state, action, rng)
        elif action.actionType == "forage":
            result = self._resolve_forage(state, action, rng)
        elif action.actionType == "build":
            result = self._resolve_build(state, action, rng)
        elif action.actionType == "reinforce":
            result = self._resolve_reinforce(state, action, rng)
        elif action.actionType == "rest":
            result = self._resolve_rest(state, action, rng)
        elif action.actionType == "communicate":
            result = self._resolve_communicate(state, action, rng)
        elif action.actionType == "negotiate":
            result = self._resolve_negotiate(state, action, rng)
        elif action.actionType == "attack":
            result = self._resolve_attack(state, action, rng)
        elif action.actionType == "defend":
            result = self._resolve_defend(state, action, rng)
        elif action.actionType == "trade":
            result = self._resolve_trade(state, action, rng)
        elif action.actionType == "recruit":
            result = self._resolve_recruit(state, action, rng)
        elif action.actionType == "send_mission":
            result = self._resolve_send_mission(state, action, rng)
        elif action.actionType in _REGISTRY_ONLY_ACTIONS:
            result = self._resolve_registry_action(state, action, rng)
        elif action.actionType == "ambient_noise":
            result = self._empty_result(action, 0, {})
        elif action.actionType == "establish_farm":
            result = self._resolve_establish_farm(
                state,
                action,
                plan_features,
            )
        elif action.actionType == "establish_herd":
            result = self._resolve_establish_herd(state, action)
        elif action.actionType == "hunt":
            result = self._resolve_hunt(
                state,
                action,
                hunt_step,
                encounter_probability=chain.encounter_probability,
            )
        elif action.actionType == "slaughter":
            result = self._resolve_slaughter(state, action)
        elif action.actionType == "join_settlement":
            result = self._resolve_join_settlement(
                state,
                action,
                chain,
                rules=rules,
            )
        elif action.actionType == "leave_settlement":
            result = self._resolve_leave_settlement(state, action)
        else:
            result = self._resolve_establish_settlement(state, action, rng, rules)
            if action.actionType == "establish_settlement":
                target_location_id = result.get(
                    "settlementLocationId",
                    resolve_location_id(state, action.target) or action.target,
                )
                if result.get("_applyFoundationGrantAfterCosts") is True:
                    result["_foundationGrantLocationId"] = target_location_id
                else:
                    granted_state = SettlementTick(
                        seed=self.seed,
                        rules=rules,
                    ).apply_foundation_grant(
                        state,
                        settlement_id=action.actionId,
                        location_id=target_location_id,
                        action_id=action.actionId,
                    )
                    state.clear()
                    state.update(granted_state)

        definition = _ACTION_REGISTRY.get(action.actionType)
        if definition is not None and result.get("worldEventsTriggered"):
            self._apply_registry_effects(
                state,
                action,
                result,
                definition,
                additive=action.actionType in _REGISTRY_ONLY_ACTIONS,
                rules=rules,
            )

        physically_impossible = bool(result.get("physicallyImpossible", False))
        if physically_impossible:
            chain = ChainResult([], None, ZERO_CHANCE, False, None)

        encounter_probability = chain.encounter_probability
        encounter_roll = chain.encounter_roll
        encounter_occurred = chain.encounter_occurred
        encounter_details = {
            "type": "hostile_encounter",
            "roll": encounter_roll,
            "outcome": (
                "occurred"
                if encounter_occurred
                else "avoided"
                if encounter_roll is not None
                else "not_applicable"
            ),
        }
        if encounter_occurred:
            result["worldEventsTriggered"].append({
                "type": "encounter",
                "seed": encounter_roll,
                "details": encounter_details,
            })

        new_time, day_delta = self._advance_time(state.get("currentTime", "00:00"), result["timeConsumed"])
        state["currentTime"] = new_time
        state["currentDay"] = state.get("currentDay", 1) + day_delta
        update_calendar_fields(state)
        state["players"] = state.get("players", [])
        state["locations"] = state.get("locations", [])
        state["factions"] = state.get("factions", [])
        state["resources"] = {
            **state.get("resources", {}),
            **{k: state.get("resources", {}).get(k, 0) + v for k, v in result["resourceChanges"].items()},
        }
        state["resources"] = cap_resource_stores(
            state["resources"],
            len(state["players"]),
        )
        if result.get("_applyFoundationGrantAfterCosts") is True:
            granted_state = SettlementTick(
                seed=self.seed,
                rules=rules,
            ).apply_foundation_grant(
                state,
                settlement_id=action.actionId,
                location_id=result["_foundationGrantLocationId"],
                action_id=action.actionId,
            )
            state.clear()
            state.update(granted_state)
        state["activeEvents"] = state.get("activeEvents", []) + result["worldEventsTriggered"]
        state["discoveredInformation"] = state.get("discoveredInformation", []) + result["informationDiscovered"]
        state["relationships"] = state.get("relationships", []) + result["factionRelationshipChanges"]
        state["worldHistory"] = state.get("worldHistory", []) + [{
            "day": state.get("currentDay", 1),
            "summary": f"{action.actionType} resolved",
            "visibility": "private",
            "playerId": action.actor,
        }]

        for change in result["playerStatusChanges"]:
            player = next((item for item in state["players"] if item.get("id") == change.get("playerId")), None)
            if player is None:
                continue
            effect_updates = change.get("statusEffects")
            if isinstance(effect_updates, list):
                player.setdefault("statusEffects", [])
                for effect in effect_updates:
                    if not isinstance(effect, dict):
                        continue
                    existing = next((item for item in player["statusEffects"] if item.get("id") == effect.get("id")), None)
                    if existing is None:
                        player["statusEffects"].append(effect)
                    else:
                        existing.update(effect)
            for key, value in change.items():
                if key in {"playerId", "statusEffects"}:
                    continue
                if isinstance(value, (int, float)) and key in {"health", "stamina", "hunger", "thirst", "stress"}:
                    player[key] = clamp_player_stat(player.get(key, 0) + value)
                else:
                    player[key] = value

        for change in result["locationChanges"]:
            location = next((item for item in state["locations"] if item.get("id") == change.get("locationId")), None)
            if location is not None:
                location["visibleState"] = {"status": change.get("state", "visited")}

        outcome_tier = self._resolve_outcome_tier(
            state,
            action,
            result,
            rng,
            chain.plan_quality,
        )
        social_outcome = self._resolve_social_outcome(state, action, rng)
        self._apply_injury_if_needed(state, action, outcome_tier, rng)
        if social_outcome:
            result["socialOutcome"] = social_outcome
            result["informationDiscovered"].append({
                "id": f"social_{action.actionId}",
                "content": social_outcome.get("summary", f"{social_outcome.get('targetId', action.target)} reacted {social_outcome.get('reaction', 'quietly')}.") ,
                "targetId": social_outcome.get("targetId", action.target),
                "reaction": social_outcome.get("reaction"),
            })

        return SimulationResult(
            actionId=action.actionId,
            actionType=action.actionType,
            timeConsumed=result["timeConsumed"],
            resourceChanges=result["resourceChanges"],
            playerStatusChanges=result["playerStatusChanges"],
            locationChanges=result["locationChanges"],
            encounterProbability=encounter_probability,
            encounterOccurred=encounter_occurred,
            encounterDetails=encounter_details,
            factionRelationshipChanges=result["factionRelationshipChanges"],
            informationDiscovered=result["informationDiscovered"],
            worldEventsTriggered=result["worldEventsTriggered"],
            updatedWorldState=state,
            outcomeTier=outcome_tier,
            socialOutcome=result.get("socialOutcome", {}),
            physicallyImpossible=physically_impossible,
            impossibleReason=result.get("impossibleReason"),
            rollLog=[step.to_dict() for step in chain.steps],
            interruptStep=chain.interrupt_step,
            planQuality=chain.plan_quality,
            planReasons=chain.plan_reasons,
        )

    def _resolve_policy_commitment(self, state: dict[str, Any], action: StructuredAction) -> dict[str, Any]:
        player = self._get_player(state, action.actor)
        if player is None:
            return self._empty_result(action, 0, {})
        policy = copy.deepcopy(action.parameters.get("policy", {}))
        policy.setdefault("actionType", action.actionType)
        policy.setdefault("focus", action.parameters.get("focus", ""))
        policy.setdefault("commitmentDays", 21)
        policy.setdefault("startDay", int(state.get("currentDay", 1)))
        policy.setdefault("pivotalTiming", "culmination")
        player["currentPolicy"] = policy
        return {
            "timeConsumed": 0,
            "resourceChanges": {},
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [{
                "id": f"policy_{action.actionId}",
                "content": f"Policy committed for {policy['commitmentDays']} days: {action.actionType}.",
            }],
            "worldEventsTriggered": [{
                "type": "policy_committed",
                "seed": action.actionId,
                "policy": policy,
            }],
        }

    def _apply_injury_if_needed(self, state: dict[str, Any], action: StructuredAction, outcome_tier: str, rng: int) -> None:
        if outcome_tier not in {"partial_success", "failure", "critical_failure"}:
            return
        if action.actionType not in {"travel", "search", "gather", "build", "reinforce", "attack", "defend", "trade", "recruit", "send_mission", "establish_settlement", "hunt"}:
            return

        player = self._get_player(state, action.actor)
        if player is None:
            return

        injury_names = ["sprained ankle", "laceration", "bite scare"]
        injury_name = injury_names[rng % len(injury_names)]
        mechanical_effect = {"stamina": -20, "health": -5}
        if injury_name == "laceration":
            mechanical_effect = {"health": -10, "stamina": -10}
        elif injury_name == "bite scare":
            mechanical_effect = {"stress": 10, "stamina": -5}

        status_effect = {
            "id": f"effect_{action.actionId}_{self._stable_seed(action.actionId, rng) % 997}",
            "name": injury_name,
            "appliedDay": state.get("currentDay", 1),
            "expiresDay": state.get("currentDay", 1) + (2 if outcome_tier == "critical_failure" else 1),
            "mechanicalEffect": mechanical_effect,
        }
        existing = player.setdefault("statusEffects", [])
        if not any(item.get("name") == injury_name for item in existing):
            existing.append(status_effect)
        player["stamina"] = clamp_player_stat(player.get("stamina", 0) + mechanical_effect.get("stamina", 0))
        player["health"] = clamp_player_stat(player.get("health", 0) + mechanical_effect.get("health", 0))
        player["stress"] = clamp_player_stat(player.get("stress", 0) + mechanical_effect.get("stress", 0))

    def _resolve_social_outcome(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        if action.actionType not in {"recruit", "negotiate", "trade"}:
            return {}

        target_id = action.target
        actor_player = self._get_player(state, action.actor)
        if actor_player is None:
            return {}

        actor_entities = actor_player.get("entities", {})
        known = (
            actor_entities.get("knownCharacters", [])
            if isinstance(actor_entities, dict)
            else []
        )
        known_reference = next(
            (
                item for item in known
                if isinstance(item, dict)
                and (
                    str(item.get("npcId", "")) == str(target_id)
                    or (
                        not item.get("npcId")
                        and str(item.get("id", "")) == str(target_id)
                    )
                )
            ),
            None,
        )
        target_npc = None
        if isinstance(known_reference, dict) and known_reference.get("npcId"):
            world_npcs = state.get("npcs", {})
            target_npc = (
                world_npcs.get(known_reference["npcId"])
                if isinstance(world_npcs, dict)
                else None
            )
            if isinstance(target_npc, dict) and target_npc.get("status") == "dead":
                return {}
        elif isinstance(known_reference, dict):
            target_npc = known_reference
        if target_npc is None:
            return {}

        reference_relationship = (
            known_reference.get("relationship", {})
            if isinstance(known_reference, dict)
            else {}
        )
        relationship = actor_player.get("trustRelationships", {}).get(
            target_id,
            reference_relationship,
        )
        relationship_value = float(relationship.get("trust", 0.5)) if isinstance(relationship, dict) else 0.5
        trait_names = {str(item).lower() for item in target_npc.get("traits", []) if isinstance(item, str)}

        threat_adjustment = 0.12 if "cautious" in trait_names else 0.0
        if "guarded" in trait_names:
            threat_adjustment += 0.08
        if "resourceful" in trait_names and action.actionType == "trade":
            threat_adjustment -= 0.12
        if "charismatic" in trait_names and action.actionType == "negotiate":
            threat_adjustment -= 0.1
        if "stubborn" in trait_names:
            threat_adjustment += 0.08

        threshold = 0.62 - (relationship_value * 0.35) + threat_adjustment
        if action.actionType == "trade":
            threshold = 0.55 - (relationship_value * 0.28) + (0.12 if "resourceful" in trait_names else 0.0)
        elif action.actionType == "recruit":
            threshold = 0.68 - (relationship_value * 0.38) + (0.08 if "charismatic" in trait_names else 0.0)
        threshold = max(0.15, min(0.9, threshold))

        roll = (self._stable_seed(f"social:{action.actionId}:{target_id}:{rng}", rng) % 100) / 100.0
        if roll <= threshold - 0.12:
            reaction = "accepted"
        elif roll <= threshold + 0.16:
            reaction = "countered"
        else:
            reaction = "declined"

        summary = {
            "targetId": target_id,
            "reaction": reaction,
            "threshold": round(threshold, 3),
            "roll": round(roll, 3),
            "relationshipTrust": round(relationship_value, 3),
            "traits": sorted(trait_names),
            "actionType": action.actionType,
        }
        if action.actionType == "trade":
            summary["summary"] = f"{target_npc.get('name', target_id)} {('accepts the trade' if reaction == 'accepted' else 'counters the trade offer' if reaction == 'countered' else 'declines the trade')}."
        elif action.actionType == "negotiate":
            summary["summary"] = f"{target_npc.get('name', target_id)} {('agrees to the terms' if reaction == 'accepted' else 'offers a counterproposal' if reaction == 'countered' else 'refuses the terms')}."
        else:
            summary["summary"] = f"{target_npc.get('name', target_id)} {('accepts the offer to join' if reaction == 'accepted' else 'wants to negotiate before joining' if reaction == 'countered' else 'turns down the invitation')}."
        return summary

    def _resolve_failed_attempt(self, state: dict[str, Any], action: StructuredAction) -> dict[str, Any]:
        return {
            "timeConsumed": max(0, action.timeCost),
            "resourceChanges": {},
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [],
            "worldEventsTriggered": [{"type": "failed_attempt", "reason": "physically impossible"}],
            "physicallyImpossible": True,
            "impossibleReason": "Nothing happens because the claimed effect is not possible in this world.",
        }

    def _resolve_outcome_tier(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        result: dict[str, Any],
        rng: int,
        plan_quality: float = 0.0,
    ) -> str:
        if result.get("physicallyImpossible"):
            return "failure"
        if action.actionType == "join_settlement":
            return "success" if result.get("_membershipJoinAccepted") else "failure"
        if action.actionType == "leave_settlement":
            return "success"
        if action.actionType == "hunt" and result.get("huntFailed"):
            return "failure"

        if action.actionType in {"travel", "search", "gather", "build", "reinforce", "rest", "communicate", "negotiate", "trade", "recruit", "send_mission", "establish_settlement", "establish_farm", "establish_herd", "hunt", "slaughter"}:
            actor = self._get_player(state, action.actor)
            if actor is None:
                actor = {"stamina": 50, "health": 100, "stress": 0}

            actor_location_id = resolve_location_id(state, actor.get("location"))
            target_location_id = resolve_location_id(state, action.target)
            if action.actionType == "travel" and actor_location_id is not None and actor_location_id == target_location_id:
                return "failure"
            if action.actionType == "travel" and target_location_id is None:
                return "failure"

            physical = float(actor.get("stamina", 50)) / 100.0
            health = float(actor.get("health", 100)) / 100.0
            stress = float(actor.get("stress", 0)) / 100.0
            trust = 0.5
            if action.actionType in {"communicate", "negotiate", "trade", "recruit"}:
                relationship_bucket = state.get("relationships", [])
                if relationship_bucket:
                    trust = 0.5
                for item in relationship_bucket:
                    if isinstance(item, dict) and item.get("targetId") == action.target:
                        trust = float(item.get("trust", 0.5))
                        break

            base = (rng % 100) / 100.0
            if action.actionType in {"attack", "defend", "build", "reinforce"}:
                score = (physical * 0.5) + (health * 0.3) - (stress * 0.3) + (base * 0.2)
            elif action.actionType in {"communicate", "negotiate", "trade", "recruit"}:
                score = (trust * 0.7) + (health * 0.1) + (base * 0.2)
            else:
                score = (physical * 0.4) + (health * 0.2) + (base * 0.4)

            score += PLAN_TIER_SHIFT * plan_quality

            if score >= 0.82:
                return "critical_success"
            if score >= 0.62:
                return "success"
            if score >= 0.38:
                return "partial_success"
            if score >= 0.18:
                return "failure"
            return "critical_failure"

        return "success"

    def _validate_target_entity(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        rules: Literal["legacy", "current"] = "current",
    ) -> str | None:
        if action.actionType in {"join_settlement", "leave_settlement"}:
            return self._validate_membership_action(state, action, rules)
        if (
            action.actionType == "establish_settlement"
            and rules == "current"
            and resolve_location_id(state, action.target) is None
        ):
            cell_validation = self._validate_free_cell_founding(state, action)
            if cell_validation is not None:
                return cell_validation
        if action.actionType == "establish_farm":
            return self._validate_farm_planting(state, action, rules)
        if action.actionType in {"establish_herd", "hunt", "slaughter"}:
            return self._validate_animal_action(state, action, rules)
        target_entity = action.parameters.get("targetEntity")
        if not isinstance(target_entity, dict):
            return None

        owner = str(target_entity.get("owner", ""))
        entity_type = str(target_entity.get("type", ""))
        entity_name = str(target_entity.get("name", "")).strip()
        entity_type = {
            "companions": "companion",
            "possessions": "possession",
        }.get(entity_type, entity_type)
        if not owner and not entity_type and not entity_name:
            return None
        if not owner or entity_type not in {"companion", "possession"} or not entity_name:
            return "The claimed target entity is incomplete or invalid."
        if owner == action.actor:
            return None

        owner_player = self._get_player(state, owner)
        if owner_player is None:
            return f"No player exists with owner {owner}."
        ledger_key = "companions" if entity_type == "companion" else "possessions"
        entities = owner_player.get("entities", {})
        ledger = entities.get(ledger_key, []) if isinstance(entities, dict) else []
        for entity in ledger:
            name = entity.get("name") if isinstance(entity, dict) else entity
            if isinstance(name, str) and name.casefold() == entity_name.casefold():
                return None
        return f"Player {owner} has no known {entity_type} named {entity_name}."

    def _validate_membership_action(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        rules: Literal["legacy", "current"],
    ) -> str | None:
        if rules != "current":
            return "Settlement membership actions require current rules."
        player = self._get_player(state, action.actor)
        if player is None:
            return f"No player exists with id {action.actor}."
        day = int(state.get("currentDay", 1))

        if action.actionType == "join_settlement":
            settlement_id = resolve_settlement_id(state, action.target)
            settlement = self._get_settlement(state, settlement_id)
            if settlement_id is None or settlement is None:
                return f"No known settlement by that name: {action.target!r}."
            from information_layer import InformationLayer

            known_settlements = InformationLayer().get_player_known_world(
                state,
                player_id=action.actor,
            ).get("settlements", [])
            if not any(
                isinstance(item, dict)
                and item.get("id") == settlement_id
                and item.get("discoveryLevel") == "known"
                for item in known_settlements
            ):
                return "You must know the settlement before joining it."
            if str(settlement.get("status", "")).casefold() == "abandoned":
                return "An abandoned settlement cannot accept new members."
            memberships = player.get("memberships", {})
            membership = (
                memberships.get(settlement_id)
                if isinstance(memberships, dict)
                else None
            )
            if isinstance(membership, dict):
                rejected_until = membership.get("rejected_until_day")
                if type(rejected_until) is int and day < rejected_until:
                    return (
                        f"The settlement will consider another request on day "
                        f"{rejected_until}."
                    )
                if membership.get("status") == "member":
                    return "You are already a member of this settlement."
            active = active_memberships(player)
            if len(active) >= load_membership_content().max_memberships:
                return "You already belong to the maximum number of settlements."

            role_tags = action.parameters.get(
                "roleTags",
                action.parameters.get("role_tags", []),
            )
            if not isinstance(role_tags, list) or any(
                not isinstance(tag, str) or not tag.strip()
                for tag in role_tags
            ):
                return "roleTags must be a list of non-empty strings."
            return validate_offerings(state, action, player, settlement)

        settlement_id = self._membership_target(state, player, action.target)
        if settlement_id is None:
            return "You are not an active member of the targeted settlement."
        memberships = player.get("memberships")
        membership = (
            memberships.get(settlement_id, {})
            if isinstance(memberships, dict)
            else {}
        )
        if not isinstance(membership, dict) or membership.get("status") != "member":
            return "You are not an active member of the targeted settlement."
        return None

    def _validate_free_cell_founding(
        self,
        state: dict[str, Any],
        action: StructuredAction,
    ) -> str | None:
        cell = resolve_cell_target(state, action.target)
        if cell is None:
            return (
                "Could not resolve a free-cell target; specify grid coordinates "
                "or an offset from a known location."
            )
        x, y = cell
        layout = state.get("cityLayout")
        grid_size = (
            layout.get("gridSize", GRID_SIZE)
            if isinstance(layout, dict)
            else GRID_SIZE
        )
        if not isinstance(grid_size, int) or isinstance(grid_size, bool) or grid_size < 1:
            grid_size = GRID_SIZE
        if not (0 <= x < grid_size and 0 <= y < grid_size):
            return f"Cell ({x},{y}) is outside the {grid_size}x{grid_size} map."

        river_cells = _world_river_cells(state)
        if cell in river_cells:
            return f"Cell ({x},{y}) is a river cell and cannot host a settlement."

        world_seed = state.get("seed", self.seed)
        if not isinstance(world_seed, int) or isinstance(world_seed, bool):
            world_seed = self.seed
        founded_site_id = stable_founded_site_id(world_seed, x, y)

        locations = state.get("locations", [])
        if not isinstance(locations, list):
            return "The world location records are invalid; cannot found a settlement."
        locations_at_cell = [
            location
            for location in locations
            if isinstance(location, dict)
            and _location_cell(location) == cell
        ]
        if any(
            location.get("playerFounded") is True
            or location.get("type") == "founded_site"
            for location in locations_at_cell
        ):
            return f"Cell ({x},{y}) already hosts a founded site."

        location_ids_at_cell = {
            str(location.get("id"))
            for location in locations_at_cell
            if location.get("id") is not None
        }
        settlements = state.get("settlements", [])
        if not isinstance(settlements, list):
            return "The world settlement records are invalid; cannot found a settlement."
        for settlement in settlements:
            if not isinstance(settlement, dict):
                continue
            if (
                _location_cell(settlement) == cell
                or str(
                    settlement.get(
                        "location_id",
                        settlement.get("location", ""),
                    )
                )
                in location_ids_at_cell
                or settlement.get("location_id", settlement.get("location"))
                == founded_site_id
            ):
                return f"Cell ({x},{y}) already hosts a settlement."

        if locations_at_cell:
            return f"Cell ({x},{y}) is already occupied by a location."

        if any(
            location.get("id") == founded_site_id
            for location in locations
            if isinstance(location, dict)
        ):
            return f"Cell ({x},{y}) already has a founded-site identity."

        district_matches = _districts_for_cell(layout, cell)
        if len(district_matches) != 1:
            return (
                f"Cell ({x},{y}) does not belong to exactly one district; "
                "cannot found a settlement there."
            )
        district = district_matches[0]
        if (
            not isinstance(district.get("id"), str)
            or not district["id"].strip()
            or not isinstance(district.get("environment"), dict)
        ):
            return f"Cell ({x},{y}) has no usable district environment."

        founding = load_world_content().settlements.defaults.free_cell_founding
        resources = state.get("resources")
        if not isinstance(resources, dict):
            resources = {}
        for resource, cost in founding.cost.model_dump().items():
            available = resources.get(resource, 0)
            if (
                not isinstance(available, int)
                or isinstance(available, bool)
                or available < cost
            ):
                return (
                    f"Insufficient {resource} to found a settlement on open land "
                    f"(need {cost}, have {available})."
                )
        return None

    def _validate_farm_planting(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        rules: Literal["legacy", "current"],
    ) -> str | None:
        if rules == "legacy":
            return "Farms require current world rules."
        content = load_crops_content()
        raw_crop = action.parameters.get("crop")
        if not isinstance(raw_crop, str) or not raw_crop.strip():
            return (
                "Choose a crop from content/crops.json "
                f"({', '.join(crop.id for crop in content.crops)})."
            )
        crop = content.crop_by_id(raw_crop) or content.crop_by_name(raw_crop)
        if crop is None:
            return f"Unknown crop {raw_crop!r}; choose a crop listed in crops.json."

        location_id = resolve_location_id(state, action.target)
        if location_id is None:
            return f"Unknown farm location: {action.target}."
        location = self._get_location(state, location_id)
        if location is None:
            return f"Unknown farm location: {action.target}."
        settlements = state.get("settlements", [])
        if not isinstance(settlements, list):
            return "Establish a settlement at this location before planting a farm."
        settlement = next(
            (
                item for item in settlements
                if isinstance(item, dict)
                and item.get("location_id", item.get("location")) == location_id
            ),
            None,
        )
        if settlement is None:
            return "Establish a settlement at this location before planting a farm."

        season = str(
            calendar_for_day(int(state.get("currentDay", 1)))["currentSeason"]
        )
        fits, _fit_score, reason = crop_fit(
            crop,
            location.get("environment"),
            season,
            content,
        )
        if not fits:
            return reason or f"{crop.name} is unsuitable for this location."
        try:
            farm_size = resolve_farm_size(action.parameters.get("size"), content)
        except ValueError as exc:
            return str(exc)
        farm_tier = settlement_tier(
            max(0, int(settlement.get("population", 0))),
            load_world_content().settlements,
        )
        farm_limit = content.farms.max_farms_for_tier(farm_tier)
        farms = state.get("farms", [])
        if not isinstance(farms, list):
            raise ValueError("World farms must be a list.")
        location_farm_count = sum(
            1
            for farm in farms
            if isinstance(farm, dict)
            and farm.get("location_id") == location_id
        )
        if location_farm_count >= farm_limit:
            return (
                f"This settlement's tier {farm_tier} allows at most "
                f"{farm_limit} farms at this location."
            )

        planting_cost = content.farms.planting_cost(farm_size)
        stores = settlement.get("stores")
        if not isinstance(stores, dict):
            return "The settlement has no valid stores for farm planting."
        unaffordable = [
            f"{resource} (need {amount}, have {int(stores.get(resource, 0))})"
            for resource, amount in planting_cost.items()
            if int(stores.get(resource, 0)) < amount
        ]
        if unaffordable:
            return (
                "Cannot afford farm planting cost: "
                + ", ".join(unaffordable)
                + "."
            )

        expected_id = stable_farm_id(
            self.seed,
            action.actionId,
            location_id,
            crop.id,
        )
        if any(
            isinstance(farm, dict) and farm.get("id") == expected_id
            for farm in farms
        ):
            return f"Farm action {action.actionId!r} has already been applied."
        return None

    def _resolve_establish_farm(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        plan_features: PlanFeatures | None,
    ) -> dict[str, Any]:
        content = load_crops_content()
        raw_crop = action.parameters.get("crop")
        crop = (
            content.crop_by_id(raw_crop) or content.crop_by_name(raw_crop)
            if isinstance(raw_crop, str)
            else None
        )
        if crop is None:
            raise ValueError("Validated farm action lost its crop definition.")
        location_id = resolve_location_id(state, action.target)
        if location_id is None:
            raise ValueError("Validated farm action lost its location.")
        location = self._get_location(state, location_id)
        if location is None:
            raise ValueError("Validated farm action lost its location record.")
        settlement = next(
            (
                item for item in state.get("settlements", [])
                if isinstance(item, dict)
                and item.get("location_id", item.get("location")) == location_id
            ),
            None,
        )
        if settlement is None:
            raise ValueError("Validated farm action lost its settlement.")
        farms = state.setdefault("farms", [])
        if not isinstance(farms, list):
            raise ValueError("World farms must be a list.")
        farm_size = resolve_farm_size(action.parameters.get("size"), content)
        for resource, amount in content.farms.planting_cost(farm_size).items():
            settlement["stores"][resource] = (
                int(settlement["stores"].get(resource, 0)) - amount
            )
        farm_id = stable_farm_id(
            self.seed,
            action.actionId,
            location_id,
            crop.id,
        )
        farm = {
            "id": farm_id,
            "location_id": location_id,
            "crop": crop.id,
            "size": farm_size,
            "quality": farm_quality(crop, plan_features, content),
            "status": "growing",
            "planted_day": max(1, int(state.get("currentDay", 1))),
            "yield_credit": 0.0,
        }
        farms.append(farm)
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {},
            "playerStatusChanges": [],
            "locationChanges": [{
                "locationId": location_id,
                "state": "farmed",
            }],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [{
                "id": farm_id,
                "content": f"Established a size-{farm['size']} {crop.name} farm.",
            }],
            "worldEventsTriggered": [{
                "type": "farm_established",
                "farmId": farm_id,
                "locationId": location_id,
            }],
        }

    def _validate_animal_action(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        rules: Literal["legacy", "current"],
    ) -> str | None:
        if rules == "legacy":
            return "Animal actions require current world rules."
        content = load_animals_content()
        if action.actionType == "establish_herd":
            raw_species = action.parameters.get("species")
            if not isinstance(raw_species, str) or not raw_species.strip():
                return (
                    "Choose a species from content/animals.json "
                    f"({', '.join(species.id for species in content.species)})."
                )
            species = content.species_by_id(raw_species) or content.species_by_name(raw_species)
            if species is None:
                return f"Unknown animal species {raw_species!r}; choose one listed in animals.json."
            location_id = resolve_location_id(state, action.target)
            if location_id is None:
                return f"Unknown herd location: {action.target}."
            location = self._get_location(state, location_id)
            if location is None:
                return f"Unknown herd location: {action.target}."
            settlement = self._settlement_at(state, location_id)
            if settlement is None:
                return "Establish a settlement at this location before establishing a herd."
            capacity, reason = herd_capacity(species, location.get("environment"))
            if reason:
                return reason
            raw_count = action.parameters.get("count", content.herds.default_count)
            if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count <= 0:
                return "Herd count must be a positive whole number."
            herds = state.get("herds", [])
            if not isinstance(herds, list):
                raise ValueError("World herds must be a list.")
            settlement_content = load_world_content().settlements
            tier = settlement_tier(
                max(0, int(settlement.get("population", 0))),
                settlement_content,
            )
            herd_limit = content.herds.max_herds_for_tier(tier)
            active_herds = sum(
                1
                for herd in herds
                if isinstance(herd, dict)
                and herd.get("location_id") == location_id
                and int(herd.get("count", 0)) > 0
            )
            if active_herds >= herd_limit:
                return (
                    f"This settlement's tier {tier} allows at most "
                    f"{herd_limit} active herds at this location."
                )
            existing_count = sum(
                int(herd.get("count", 0))
                for herd in herds
                if isinstance(herd, dict)
                and herd.get("location_id") == location_id
                and herd.get("species") == species.id
            )
            if existing_count + raw_count > capacity:
                return (
                    f"{species.name} capacity at this location is {capacity}; "
                    f"{existing_count} are already present."
                )
            costs = {
                "food": species.establishment_cost.food_per_animal * raw_count,
                "building_materials": (
                    species.establishment_cost.building_materials_per_animal
                    * raw_count
                ),
            }
            stores = settlement.get("stores")
            if not isinstance(stores, dict):
                return "The settlement has no valid stores for herd establishment."
            unaffordable = [
                f"{resource} (need {amount}, have {int(stores.get(resource, 0))})"
                for resource, amount in costs.items()
                if int(stores.get(resource, 0)) < amount
            ]
            if unaffordable:
                return (
                    f"Cannot afford {species.name.lower()} herd: "
                    + ", ".join(unaffordable)
                    + "."
                )
            herd_id = stable_herd_id(
                self.seed,
                action.actionId,
                location_id,
                species.id,
            )
            if any(
                isinstance(herd, dict) and herd.get("id") == herd_id
                for herd in herds
            ):
                return f"Herd action {action.actionId!r} has already been applied."
            return None

        if action.actionType == "hunt":
            _district_id, district = self._find_hunt_district(state, action)
            if district is None:
                return f"Unknown hunting district: {action.target}."
            if int(district.get("wild_population", 0)) <= 0:
                return f"There is no wildlife left in district {district.get('name', district.get('id'))}."
            return None

        herd = self._find_target_herd(state, action)
        if herd is None:
            return "Choose an existing herd by herdId or an unambiguous herd location."
        raw_count = action.parameters.get("count", 1)
        if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count <= 0:
            return "Slaughter count must be a positive whole number."
        if raw_count > int(herd.get("count", 0)):
            return (
                f"Cannot slaughter {raw_count}; this herd has "
                f"{int(herd.get('count', 0))} animals."
            )
        return None

    def _settlement_at(
        self,
        state: dict[str, Any],
        location_id: str,
    ) -> dict[str, Any] | None:
        settlements = state.get("settlements", [])
        if not isinstance(settlements, list):
            return None
        return next(
            (
                settlement for settlement in settlements
                if isinstance(settlement, dict)
                and settlement.get("location_id", settlement.get("location")) == location_id
            ),
            None,
        )

    def _find_hunt_district(
        self,
        state: dict[str, Any],
        action: StructuredAction,
    ) -> tuple[str | None, dict[str, Any] | None]:
        layout = state.get("cityLayout")
        districts = layout.get("districts", []) if isinstance(layout, dict) else []
        if not isinstance(districts, list):
            return None, None
        requested = action.parameters.get("districtId")
        if not isinstance(requested, str):
            requested = action.parameters.get("district_id")
        if isinstance(requested, str):
            district = next(
                (
                    item for item in districts
                    if isinstance(item, dict) and item.get("id") == requested
                ),
                None,
            )
            return (requested, district)

        location_id = resolve_location_id(state, action.target)
        if location_id is not None:
            location = self._get_location(state, location_id)
            district_id = location.get("district") if location is not None else None
            district = next(
                (
                    item for item in districts
                    if isinstance(item, dict) and item.get("id") == district_id
                ),
                None,
            )
            return (district_id if isinstance(district_id, str) else None, district)
        key = str(action.target).casefold()
        district = next(
            (
                item for item in districts
                if isinstance(item, dict)
                and key in {
                    str(item.get("id", "")).casefold(),
                    str(item.get("name", "")).casefold(),
                }
            ),
            None,
        )
        return (
            str(district.get("id")) if district is not None else None,
            district,
        )

    def _find_target_herd(
        self,
        state: dict[str, Any],
        action: StructuredAction,
    ) -> dict[str, Any] | None:
        herds = state.get("herds", [])
        if not isinstance(herds, list):
            return None
        requested_id = action.parameters.get("herdId")
        if not isinstance(requested_id, str):
            requested_id = action.parameters.get("herd_id")
        if not isinstance(requested_id, str) and any(
            isinstance(herd, dict) and herd.get("id") == action.target
            for herd in herds
        ):
            requested_id = action.target
        if isinstance(requested_id, str):
            return next(
                (
                    herd for herd in herds
                    if isinstance(herd, dict) and herd.get("id") == requested_id
                ),
                None,
            )
        location_id = resolve_location_id(state, action.target)
        requested_species = action.parameters.get("species")
        matches = [
            herd for herd in herds
            if isinstance(herd, dict)
            and herd.get("location_id") == location_id
            and int(herd.get("count", 0)) > 0
            and (
                not isinstance(requested_species, str)
                or str(herd.get("species", "")).casefold()
                == requested_species.casefold()
            )
        ]
        return matches[0] if len(matches) == 1 else None

    def _resolve_establish_herd(
        self,
        state: dict[str, Any],
        action: StructuredAction,
    ) -> dict[str, Any]:
        content = load_animals_content()
        raw_species = action.parameters.get("species")
        species = (
            content.species_by_id(raw_species) or content.species_by_name(raw_species)
            if isinstance(raw_species, str)
            else None
        )
        location_id = resolve_location_id(state, action.target)
        if species is None or location_id is None:
            raise ValueError("Validated herd action lost its species or location.")
        raw_count = action.parameters.get("count", content.herds.default_count)
        if not isinstance(raw_count, int) or isinstance(raw_count, bool):
            raise ValueError("Validated herd action lost its count.")
        settlement = self._settlement_at(state, location_id)
        if settlement is None:
            raise ValueError("Validated herd action lost its settlement.")
        settlement_stores = settlement.get("stores")
        if not isinstance(settlement_stores, dict):
            raise ValueError("Validated herd action lost its stores.")
        establishment_cost = {
            "food": species.establishment_cost.food_per_animal * raw_count,
            "building_materials": (
                species.establishment_cost.building_materials_per_animal
                * raw_count
            ),
        }
        for resource, amount in establishment_cost.items():
            settlement_stores[resource] = (
                int(settlement_stores.get(resource, 0)) - amount
            )
        herd_id = stable_herd_id(self.seed, action.actionId, location_id, species.id)
        herd = {
            "id": herd_id,
            "species": species.id,
            "count": raw_count,
            "location_id": location_id,
            "health": 1.0,
            "food_credit": 0.0,
        }
        state.setdefault("herds", []).append(herd)
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {},
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [{
                "id": herd_id,
                "content": f"Established a herd of {raw_count} {species.name.lower()}s.",
            }],
            "worldEventsTriggered": [{
                "type": "herd_established",
                "herdId": herd_id,
                "locationId": location_id,
                "species": species.id,
                "count": raw_count,
                "cost": establishment_cost,
            }],
        }

    def _resolve_hunt(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        success_step: ProbabilityStep | None,
        *,
        encounter_probability: float,
    ) -> dict[str, Any]:
        if success_step is None:
            raise ValueError("Validated hunt action lost its success probability.")
        district_id, district = self._find_hunt_district(state, action)
        if district is None or district_id is None:
            raise ValueError("Validated hunt action lost its district.")
        if not success_step.triggered:
            stress = load_animals_content().hunting.failure_stress
            return {
                "timeConsumed": action.timeCost,
                "resourceChanges": {},
                "playerStatusChanges": (
                    [{"playerId": action.actor, "stress": stress}]
                    if stress > 0
                    else []
                ),
                "locationChanges": [],
                "encounterProbability": encounter_probability,
                "factionRelationshipChanges": [],
                "informationDiscovered": [{
                    "id": f"hunt_{action.actionId}",
                    "content": (
                        f"The hunt in {district.get('name', district_id)} failed; "
                        "no food was found."
                    ),
                }],
                "worldEventsTriggered": [{
                    "type": "wildlife_hunt_failed",
                    "districtId": district_id,
                    "successChance": success_step.chance,
                    "roll": success_step.roll,
                }],
                "huntFailed": True,
            }
        hunted, food = harvest_wildlife(
            district,
            seed=self.seed,
            action_id=action.actionId,
            day=max(1, int(state.get("currentDay", 1))),
        )
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {"food": food} if food else {},
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": encounter_probability,
            "factionRelationshipChanges": [],
            "informationDiscovered": [{
                "id": f"hunt_{action.actionId}",
                "content": f"Hunted {hunted} animals in {district.get('name', district_id)}.",
            }],
            "worldEventsTriggered": [{
                "type": "wildlife_hunted",
                "districtId": district_id,
                "count": hunted,
                "food": food,
                "successChance": success_step.chance,
                "roll": success_step.roll,
            }],
        }

    def _resolve_slaughter(
        self,
        state: dict[str, Any],
        action: StructuredAction,
    ) -> dict[str, Any]:
        herd = self._find_target_herd(state, action)
        if herd is None:
            raise ValueError("Validated slaughter action lost its target herd.")
        count = action.parameters.get("count", 1)
        if not isinstance(count, int) or isinstance(count, bool):
            raise ValueError("Validated slaughter action lost its count.")
        species = load_animals_content().species_by_id(str(herd.get("species", "")))
        if species is None:
            raise ValueError(f"Herd {herd.get('id')!r} references an unknown species.")
        herd["count"] = int(herd["count"]) - count
        if herd["count"] == 0:
            herd["health"] = 0.0
            herd["food_credit"] = 0.0
        food = count * species.meat_per_animal
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {"food": food},
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [{
                "id": f"slaughter_{action.actionId}",
                "content": f"Slaughtered {count} {species.name.lower()} for {food} food.",
            }],
            "worldEventsTriggered": [{
                "type": "herd_slaughtered",
                "herdId": herd.get("id"),
                "count": count,
                "food": food,
            }],
        }

    def _stable_seed(self, action_id: str, seed: int) -> int:
        digest = hashlib.sha256(f"{action_id}:{seed}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16)

    def _resolve_travel(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        player = self._get_player(state, action.actor)
        if not player:
            return self._empty_result(action, 0, {})
        target = resolve_location_id(state, action.target)
        if target is None:
            return self._empty_result(action, 0, {})
        location = self._get_location(state, target)
        if location is None:
            return self._empty_result(action, 0, {})

        player["location"] = target
        self._apply_resource_cost(state, action.resourceCost)
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": self._resource_delta(action.resourceCost),
            "playerStatusChanges": [{"playerId": action.actor, "location": target, "stamina": -1}],
            "locationChanges": [{"locationId": target, "state": "visited"}],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [{"id": f"travel_{action.actionId}", "content": f"Arrived at {location['name']}"}],
            "worldEventsTriggered": [{"type": "travel", "seed": rng}],
        }

    def _resolve_search(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        location = self._get_location(state, action.target)
        if location is None:
            return self._empty_result(action, 1, {})
        location["discovered"] = True
        location["visibleState"] = {"status": "searched"}
        info = {"id": f"search_{action.actionId}", "content": f"Searched {location['name']}"}

        for proposal in list(state.get("proposedDiscoveries", []) or []):
            if proposal.get("kind") != "poi":
                continue
            confidence = float(proposal.get("confidence", 0.0))
            if confidence < 0.5:
                continue
            template_id = proposal.get("templateId")
            if not template_id:
                continue
            materialize_poi(state, template_id)
            break

        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": self._resource_delta(action.resourceCost),
            "playerStatusChanges": [{"playerId": action.actor, "stress": 2}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [info],
            "worldEventsTriggered": [{"type": "search", "seed": rng}],
        }

    def _resolve_scavenge(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        location = self._get_location(state, action.target)
        location_id = resolve_location_id(state, action.target)
        if location is None or location_id is None:
            return self._empty_result(action, 1, {})

        resources = location.get("resources", {})
        harvested: dict[str, int] = {}
        if isinstance(resources, dict):
            for resource, available_value in list(resources.items()):
                available = max(0, int(available_value))
                if available <= 0:
                    continue
                harvest_seed = self._stable_seed(f"{action.actionId}:{resource}", rng)
                taken = min(available, 1 + harvest_seed % min(available, 3))
                harvested[resource] = taken
                resources[resource] = max(0, available - taken)

        location["visibleState"] = {"status": "scavenged"}
        if harvested:
            information = {
                "id": f"scavenge_{action.actionId}",
                "content": f"Scavenged {location['name']}: " + ", ".join(
                    f"{amount} {resource.replace('_', ' ')}" for resource, amount in harvested.items()
                ),
            }
        else:
            information = {
                "id": f"scavenge_{action.actionId}",
                "content": f"{location['name']} has been picked clean.",
            }

        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": harvested,
            "playerStatusChanges": [{"playerId": action.actor, "stamina": -1, "stress": 1}],
            "locationChanges": [{"locationId": location_id, "state": "scavenged"}],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [information],
            "worldEventsTriggered": [{"type": "scavenge", "seed": rng}],
        }

    def _resolve_gather(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        self._apply_resource_cost(state, action.resourceCost)
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {"food": 2, "water": 1},
            "playerStatusChanges": [{"playerId": action.actor, "hunger": -2}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [],
            "worldEventsTriggered": [{"type": "gather", "seed": rng}],
        }

    def _resolve_forage(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": self._resource_delta(action.resourceCost),
            "playerStatusChanges": [{"playerId": action.actor, "stamina": -1}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [],
            "worldEventsTriggered": [{"type": "forage", "seed": rng}],
        }

    def _resolve_build(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        self._apply_resource_cost(state, action.resourceCost)
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {"food": -1},
            "playerStatusChanges": [{"playerId": action.actor, "stress": 1}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [],
            "worldEventsTriggered": [{"type": "build", "seed": rng}],
        }

    def _resolve_reinforce(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        self._apply_resource_cost(state, action.resourceCost)
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {},
            "playerStatusChanges": [{"playerId": action.actor, "stress": -1}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [],
            "worldEventsTriggered": [{"type": "reinforce", "seed": rng}],
        }

    def _resolve_rest(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {},
            "playerStatusChanges": [{"playerId": action.actor, "stress": -3, "stamina": 10}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [],
            "worldEventsTriggered": [{"type": "rest", "seed": rng}],
        }

    def _resolve_communicate(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {},
            "playerStatusChanges": [{"playerId": action.actor, "stress": -1}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [{"factionId": "faction_survivors", "delta": 1}],
            "informationDiscovered": [{"id": f"communicate_{action.actionId}", "content": "Messages exchanged"}],
            "worldEventsTriggered": [{"type": "communicate", "seed": rng}],
        }

    def _resolve_negotiate(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {},
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [{"factionId": "faction_survivors", "delta": 2}],
            "informationDiscovered": [{"id": f"negotiate_{action.actionId}", "content": "Negotiation succeeded"}],
            "worldEventsTriggered": [{"type": "negotiate", "seed": rng}],
        }

    def _resolve_attack(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        self._apply_resource_cost(state, action.resourceCost)
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {"food": -1},
            "playerStatusChanges": [{"playerId": action.actor, "stress": 4}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [{"factionId": "faction_survivors", "delta": -3}],
            "informationDiscovered": [],
            "worldEventsTriggered": [{"type": "attack", "seed": rng}],
        }

    def _resolve_defend(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {},
            "playerStatusChanges": [{"playerId": action.actor, "stress": -2, "health": 0}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [],
            "worldEventsTriggered": [{"type": "defend", "seed": rng}],
        }

    def _resolve_trade(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {"water": -1, "food": 1},
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [{"factionId": "faction_survivors", "delta": 1}],
            "informationDiscovered": [{"id": f"trade_{action.actionId}", "content": "Trade completed"}],
            "worldEventsTriggered": [{"type": "trade", "seed": rng}],
        }

    def _resolve_recruit(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {"food": -1},
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [{"factionId": "faction_survivors", "delta": 1}],
            "informationDiscovered": [{"id": f"recruit_{action.actionId}", "content": "Recruitment offer sent"}],
            "worldEventsTriggered": [{"type": "recruit", "seed": rng}],
        }

    def _resolve_send_mission(self, state: dict[str, Any], action: StructuredAction, rng: int) -> dict[str, Any]:
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {"water": -1},
            "playerStatusChanges": [{"playerId": action.target, "stress": 2}],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [{"id": f"mission_{action.actionId}", "content": "Mission assigned"}],
            "worldEventsTriggered": [{"type": "mission", "seed": rng}],
        }

    def _resolve_establish_settlement(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        rng: int,
        rules: Literal["legacy", "current"],
    ) -> dict[str, Any]:
        resolved_location_id = resolve_location_id(state, action.target)
        if rules == "current" and resolved_location_id is None:
            return self._resolve_free_cell_settlement(state, action, rng)

        location = self._get_location(state, action.target)
        target_name = (location or {}).get("name", action.target)
        target_location_id = resolved_location_id or action.target
        settlement_name = f"{target_name} Settlement"
        settlements = state.setdefault("settlements", [])
        if not isinstance(settlements, list):
            settlements = []
            state["settlements"] = settlements

        existing_index = next(
            (idx for idx, settlement in enumerate(settlements) if isinstance(settlement, dict) and settlement.get("location") == target_location_id),
            None,
        )

        if existing_index is not None:
            existing = settlements[existing_index]
            population = int(existing.get("population", 0)) + max(
                1,
                int(rng % 5) + 1,
            )
            if rules == "current":
                population = min(
                    load_world_content().settlements.defaults.weekly.population_cap,
                    population,
                )
            existing["population"] = population
            existing["tier"] = settlement_tier(
                population,
                load_world_content().settlements,
            )
            if not existing.get("founderId"):
                existing["founderId"] = action.actor
            settlement_record = existing
        else:
            population = 3 + (rng % 8)
            settlement_record = {
                "id": action.actionId,
                "name": settlement_name,
                "location": target_location_id,
                "coordinates": copy.deepcopy((location or {}).get("coordinates", {"x": 0, "y": 0})),
                "population": population,
                "tier": settlement_tier(
                    population,
                    load_world_content().settlements,
                ),
                "foundedDay": int(state.get("currentDay", 1)),
                "founderId": action.actor,
            }
            if rules == "legacy":
                settlement_record["faction_id"] = "faction_survivors"
                # Preserve the legacy normalized record shape.
                settlement_record["leader_npc_id"] = None
            else:
                settlement_record["faction_id"] = None
            settlements.append(settlement_record)
        if rules == "current":
            cohorts = state.setdefault("cohorts", [])
            if not isinstance(cohorts, list):
                raise ValueError("World cohorts must be a list.")
            initialize_settlement_cohorts(
                state,
                settlement_record,
                cohorts,
            )
            initialize_settlement_radii(settlement_record)
            if settlement_record.get("founderId") == action.actor:
                player = self._get_player(state, action.actor)
                if player is not None:
                    grant_founder_membership(
                        state,
                        player,
                        settlement_record,
                        day=int(state.get("currentDay", 1)),
                    )
        sync_settlement_locations(state)

        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {"food": -2, "water": -1},
            "playerStatusChanges": [{"playerId": action.actor, "stress": -1}],
            "locationChanges": [{"locationId": target_location_id, "state": "settled"}],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [{"factionId": "faction_survivors", "delta": 2}],
            "informationDiscovered": [{"id": f"settlement_{action.actionId}", "content": f"Settlement founded at {target_name}: {settlement_record['population']} residents"}],
            "worldEventsTriggered": [{"type": "settlement", "seed": rng}],
        }

    def _resolve_free_cell_settlement(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        rng: int,
    ) -> dict[str, Any]:
        cell = resolve_cell_target(state, action.target)
        if cell is None:
            raise ValueError("Validated free-cell settlement lost its target cell.")
        x, y = cell
        layout = state.get("cityLayout")
        districts = _districts_for_cell(layout, cell)
        if len(districts) != 1:
            raise ValueError("Validated free-cell settlement lost its district.")
        district = districts[0]
        founding = load_world_content().settlements.defaults.free_cell_founding
        grid_size = (
            layout.get("gridSize", GRID_SIZE)
            if isinstance(layout, dict)
            else GRID_SIZE
        )
        if not isinstance(grid_size, int) or isinstance(grid_size, bool) or grid_size < 1:
            grid_size = GRID_SIZE
        world_seed = state.get("seed", self.seed)
        if not isinstance(world_seed, int) or isinstance(world_seed, bool):
            world_seed = self.seed
        location_id = stable_founded_site_id(world_seed, x, y)
        coordinates = {"x": x, "y": y}
        rivers = [
            feature
            for feature in state.get("geography", [])
            if isinstance(feature, dict) and feature.get("type") == "river"
        ]
        location = {
            "id": location_id,
            "name": f"Founded Site {x},{y}",
            "type": "founded_site",
            "category": "Player-founded",
            "district": str(district["id"]),
            "coordinates": coordinates,
            "discovered": True,
            "locationKind": "player_founded",
            "playerFounded": True,
            "founderId": action.actor,
            "isSettled": False,
            "settlementId": None,
            "actualState": {"status": "secure"},
            "visibleState": {"status": "secure"},
            "zombiePopulation": 0,
            "resources": {},
            "resourcesMax": {},
            "securityLevel": 1,
            "dangerLevel": 1,
            "connections": [],
            "environment": environment_profile_for_coordinates(
                coordinates,
                district,
                "founded_site",
                rivers,
            ),
        }

        locations = state.get("locations")
        if not isinstance(locations, list):
            raise ValueError("World locations must be a list to found a settlement.")
        road_connected, road_failure = self._attach_founded_site_to_roads(
            state,
            location,
            locations,
            grid_size,
        )
        locations.append(location)

        defaults = load_world_content().settlements.defaults
        group_range = (
            founding.maximum_starting_group
            - founding.minimum_starting_group
            + 1
        )
        population = founding.minimum_starting_group + rng % group_range
        day = int(state.get("currentDay", 1))
        settlement = {
            "id": action.actionId,
            "name": f"{district.get('name', 'Open Land')} Settlement",
            "location": location_id,
            "location_id": location_id,
            "coordinates": copy.deepcopy(coordinates),
            "population": population,
            "tier": settlement_tier(population, load_world_content().settlements),
            "foundedDay": day,
            "founded_day": day,
            "founderId": action.actor,
            "faction_id": None,
            "morale": defaults.morale,
            "unrest": defaults.unrest,
            "defense": defaults.defense,
            "stores": copy.deepcopy(defaults.stores),
            "status": defaults.status,
        }
        state.setdefault("settlements", []).append(settlement)
        cohorts = state.setdefault("cohorts", [])
        if not isinstance(cohorts, list):
            raise ValueError("World cohorts must be a list.")
        initialize_settlement_cohorts(state, settlement, cohorts)
        initialize_settlement_radii(settlement)
        player = self._get_player(state, action.actor)
        if player is not None:
            grant_founder_membership(
                state,
                player,
                settlement,
                day=day,
            )
        sync_settlement_locations(state)
        information_layer = InformationLayer()
        information_layer.discover_location(
            state,
            player_id=action.actor,
            location_id=location_id,
            level="known",
        )
        information_layer.discover_settlement(
            state,
            player_id=action.actor,
            settlement_id=action.actionId,
            level="known",
        )

        cost = founding.cost.model_dump()
        road_message = (
            "Road access was attached."
            if road_connected
            else f"Road access could not be attached: {road_failure}"
        )
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {
                resource: -amount for resource, amount in cost.items()
            },
            "playerStatusChanges": [{"playerId": action.actor, "stress": -1}],
            "locationChanges": [{
                "locationId": location_id,
                "state": "settled",
            }],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [{
                "factionId": "faction_survivors",
                "delta": 2,
            }],
            "informationDiscovered": [{
                "id": f"settlement_{action.actionId}",
                "content": (
                    f"{settlement['name']} was founded at cell ({x},{y}). "
                    f"{road_message}"
                ),
            }],
            "worldEventsTriggered": [{
                "type": "settlement",
                "seed": rng,
                "locationId": location_id,
                "coordinates": coordinates,
                "cost": cost,
                "roadConnected": road_connected,
                "roadFailureReason": road_failure,
            }],
            "settlementLocationId": location_id,
            "_applyFoundationGrantAfterCosts": True,
        }

    def _resolve_join_settlement(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        chain: ChainResult,
        *,
        rules: Literal["legacy", "current"] = "legacy",
    ) -> dict[str, Any]:
        settlement_id = resolve_settlement_id(state, action.target)
        player = self._get_player(state, action.actor)
        settlement = self._get_settlement(state, settlement_id)
        if settlement_id is None or player is None or settlement is None:
            raise ValueError("Validated settlement join lost its target or player.")
        acceptance = next(
            (step for step in chain.steps if step.name == "join_acceptance"),
            None,
        )
        if acceptance is None:
            raise ValueError("The settlement join chain has no join_acceptance step.")

        day = int(state.get("currentDay", 1))
        if acceptance.triggered:
            offered_items = consume_offered_items(player, action)
            credited = credit_offered_items(settlement, offered_items)
            role_tags = action.parameters.get(
                "roleTags",
                action.parameters.get("role_tags", []),
            )
            membership = grant_join_membership(
                state,
                player,
                settlement_id,
                day=day,
                role_tags=role_tags,
            )
            result = {
                "timeConsumed": action.timeCost,
                "resourceChanges": {},
                "playerStatusChanges": [],
                "locationChanges": [],
                "encounterProbability": 0.0,
                "factionRelationshipChanges": [],
                "informationDiscovered": [{
                    "id": f"membership_{action.actionId}",
                    "content": (
                        f"Membership in {settlement.get('name', settlement_id)} "
                        f"was accepted at standing {membership['standing']}/100."
                    ),
                }],
                "worldEventsTriggered": [{
                    "type": "settlement_membership",
                    "outcome": "accepted",
                    "settlementId": settlement_id,
                    "membershipId": membership["id"],
                    "standing": membership["standing"],
                    "offeredItems": offered_items,
                    "creditedResources": credited,
                }],
                "_membershipJoinAccepted": True,
            }
        else:
            cooldown_until = set_rejected_join_cooldown(
                player,
                settlement_id,
                current_day=day,
            )
            attention_delta = apply_rejected_attention(settlement, action.actor)
            offered_items = offered_item_names(action)
            item_text = (
                f" The offered items ({', '.join(offered_items)}) were returned."
                if offered_items
                else ""
            )
            result = {
                "timeConsumed": action.timeCost,
                "resourceChanges": {},
                "playerStatusChanges": [],
                "locationChanges": [],
                "encounterProbability": 0.0,
                "factionRelationshipChanges": [],
                "informationDiscovered": [{
                    "id": f"membership_{action.actionId}",
                    "content": (
                        f"{settlement.get('name', settlement_id)} declined the offer."
                        f"{item_text}"
                    ),
                }],
                "worldEventsTriggered": [{
                    "type": "settlement_membership",
                    "outcome": "rejected",
                    "settlementId": settlement_id,
                    "offeredItemsReturned": offered_items,
                    "cooldownUntilDay": cooldown_until,
                    "attentionDelta": attention_delta,
                }],
                "_membershipJoinAccepted": False,
            }
        if rules == "current":
            if not acceptance.triggered:
                cohorts = state.setdefault("cohorts", [])
                if not isinstance(cohorts, list):
                    raise ValueError("World cohorts must be a list.")
                if not any(
                    isinstance(cohort, dict)
                    and str(cohort.get("settlement_id", "")) == settlement_id
                    for cohort in cohorts
                ):
                    initialize_settlement_cohorts(
                        state,
                        settlement,
                        cohorts,
                    )
            from character_system import (
                ensure_character,
                role_label,
                role_reference,
            )

            gatekeeper = ensure_character(
                state,
                settlement,
                role_reference("join_gatekeeper"),
                day=day,
            )
            if gatekeeper is not None:
                membership_event = next(
                    (
                        event for event in result["worldEventsTriggered"]
                        if event.get("type") == "settlement_membership"
                    ),
                    None,
                )
                if membership_event is not None:
                    membership_event.update({
                        "characterId": gatekeeper["id"],
                        "characterName": gatekeeper["name"],
                        "characterRole": role_label(gatekeeper["role"]),
                    })
        return result

    def _resolve_leave_settlement(
        self,
        state: dict[str, Any],
        action: StructuredAction,
    ) -> dict[str, Any]:
        player = self._get_player(state, action.actor)
        settlement_id = self._membership_target(state, player, action.target)
        if player is None or settlement_id is None:
            raise ValueError("Validated settlement leave lost its membership.")
        if not leave_membership(
            player,
            settlement_id,
            day=int(state.get("currentDay", 1)),
        ):
            raise ValueError("Validated settlement membership is no longer active.")
        settlement = self._get_settlement(state, settlement_id)
        name = settlement.get("name", settlement_id) if settlement else settlement_id
        return {
            "timeConsumed": action.timeCost,
            "resourceChanges": {},
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [{
                "id": f"membership_{action.actionId}",
                "content": f"You left your membership in {name}. Your standing is remembered.",
            }],
            "worldEventsTriggered": [{
                "type": "settlement_membership",
                "outcome": "left",
                "settlementId": settlement_id,
            }],
            "_membershipJoinAccepted": False,
        }

    def _get_settlement(
        self,
        state: dict[str, Any],
        settlement_id: str | None,
    ) -> dict[str, Any] | None:
        if settlement_id is None:
            return None
        settlements = state.get("settlements", [])
        if isinstance(settlements, dict):
            settlement = settlements.get(settlement_id)
            return settlement if isinstance(settlement, dict) else None
        if isinstance(settlements, list):
            return next(
                (
                    item
                    for item in settlements
                    if isinstance(item, dict)
                    and item.get("id") == settlement_id
                ),
                None,
            )
        return None

    def _membership_target(
        self,
        state: dict[str, Any],
        player: dict[str, Any] | None,
        target: str,
    ) -> str | None:
        if player is None:
            return None
        if target.strip().casefold() in {"", "current", "my settlement"}:
            memberships = active_memberships(player)
            return memberships[0][0] if memberships else None
        return resolve_settlement_id(state, target)

    def _attach_founded_site_to_roads(
        self,
        state: dict[str, Any],
        location: dict[str, Any],
        locations: list[dict[str, Any]],
        grid_size: int,
    ) -> tuple[bool, str | None]:
        layout = state.get("cityLayout")
        network = layout.get("roadNetwork") if isinstance(layout, dict) else None
        if not isinstance(network, dict):
            return False, "No existing road network is available for attachment."

        network_copy = copy.deepcopy(network)
        locations_copy = copy.deepcopy(locations)
        location_copy = copy.deepcopy(location)
        river_paths = [
            [
                (cell[0], cell[1])
                for cell in path
                if (
                    isinstance(cell, (list, tuple))
                    and len(cell) == 2
                    and type(cell[0]) is int
                    and type(cell[1]) is int
                )
            ]
            for path in network_copy.get("riverPaths", [])
            if isinstance(path, list)
        ]
        try:
            attach_location(
                network_copy,
                location_copy,
                locations_copy,
                state.get("seed", self.seed),
                grid_size,
                river_cells=_world_river_cells(state),
                river_crossing_cost=float(
                    network_copy.get("riverCrossingCost", 0.0)
                ),
                river_paths=river_paths,
            )
        except ValueError as exc:
            return False, str(exc)

        location_id = location.get("id")
        if location_id not in network_copy.get("access", {}):
            return False, "The road network did not create an access gate."

        layout["roadNetwork"] = network_copy
        copied_connections = {
            item.get("id"): item.get("connections", [])
            for item in locations_copy
            if isinstance(item, dict)
        }
        for existing in locations:
            if (
                isinstance(existing, dict)
                and existing.get("id") in copied_connections
            ):
                existing["connections"] = copied_connections[existing["id"]]
        location["connections"] = location_copy.get("connections", [])
        return True, None

    def _resolve_registry_action(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        rng: int,
    ) -> dict[str, Any]:
        definition = _ACTION_REGISTRY[action.actionType]
        self._apply_resource_cost(state, action.resourceCost)
        return {
            "timeConsumed": definition.time_cost,
            "resourceChanges": self._resource_delta(action.resourceCost),
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [{
                "id": f"{action.actionType}_{action.actionId}",
                "content": f"{definition.label} completed.",
            }],
            "worldEventsTriggered": [{"type": action.actionType, "seed": rng}],
        }

    def _apply_registry_effects(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        result: dict[str, Any],
        definition: Any,
        *,
        additive: bool,
        rules: Literal["legacy", "current"],
    ) -> None:
        result["timeConsumed"] = action.timeCost
        for effect in definition.effects:
            if effect.rules not in {"all", rules}:
                continue
            if (
                action.actionType == "establish_settlement"
                and result.get("_applyFoundationGrantAfterCosts") is True
                and effect.type == "change_resource"
            ):
                continue
            handler_name = EFFECT_HANDLER_NAMES[effect.type]
            handler = getattr(self, handler_name)
            if handler_name in {
                "_effect_change_settlement_stat",
                "_effect_change_npc_loyalty",
            }:
                handler(state, action, result, effect, additive, rules=rules)
            else:
                handler(state, action, result, effect, additive)

    def apply_effect_records_to_state(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        effects: list[dict[str, Any]],
    ) -> None:
        effect_records = [
            EffectRecord.model_validate(effect)
            for effect in effects
        ]
        result: dict[str, Any] = {
            "resourceChanges": {},
            "playerStatusChanges": [],
            "locationChanges": [],
            "informationDiscovered": [],
        }
        for effect in effect_records:
            if effect.rules not in {"all", "current"}:
                continue
            handler = getattr(self, EFFECT_HANDLER_NAMES[effect.type])
            if EFFECT_HANDLER_NAMES[effect.type] == "_effect_change_npc_loyalty":
                handler(state, action, result, effect, True, rules="current")
            else:
                handler(state, action, result, effect, True)

        if result["resourceChanges"]:
            resources = state.setdefault("resources", {})
            for resource, delta in result["resourceChanges"].items():
                resources[resource] = max(
                    0,
                    int(resources.get(resource, 0)) + int(delta),
                )
        for change in result["playerStatusChanges"]:
            player = self._get_player(state, change.get("playerId", action.actor))
            if player is None:
                continue
            for key, value in change.items():
                if key == "playerId":
                    continue
                if isinstance(value, (int, float)) and key in {
                    "health", "stamina", "hunger", "thirst", "stress",
                }:
                    player[key] = clamp_player_stat(player.get(key, 0) + value)
                else:
                    player[key] = value
        if result["informationDiscovered"]:
            state.setdefault("discoveredInformation", []).extend(
                result["informationDiscovered"]
            )
            from information_layer import InformationLayer

            location_id = resolve_location_id(state, action.target)
            if location_id is None:
                player = self._get_player(state, action.actor)
                location_id = (
                    resolve_location_id(state, player.get("location"))
                    if player is not None
                    else None
                )
            if location_id is not None:
                information_layer = InformationLayer()
                for information in result["informationDiscovered"]:
                    information_layer.apply_information(
                        state,
                        {
                            "source": "tactical_encounter",
                            "reliability": 0.8,
                            "confidence": 0.8,
                            "timestamp": state.get("currentDay", 1),
                            "player_id": information.get("player_id", action.actor),
                            "content": information.get("content", ""),
                        },
                        target_location=location_id,
                    )

    def _effect_change_resource(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
    ) -> None:
        if effect.resource is None or effect.amount is None:
            raise ValueError(f"{action.actionType}: change_resource requires resource and amount")
        resource_changes = result.setdefault("resourceChanges", {})
        prior = resource_changes.get(effect.resource, 0) if additive else 0
        resource_changes[effect.resource] = prior + effect.amount

    def _effect_change_stat(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
    ) -> None:
        if effect.stat is None or effect.amount is None:
            raise ValueError(f"{action.actionType}: change_stat requires stat and amount")
        self._set_player_change(
            result.setdefault("playerStatusChanges", []),
            self._effect_player_id(action, effect.target),
            effect.stat,
            effect.amount,
            additive=additive,
        )

    def _effect_move(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
    ) -> None:
        location_ref = effect.location or action.target
        location_id = resolve_location_id(state, location_ref)
        if location_id is None:
            return
        player_changes = result.setdefault("playerStatusChanges", [])
        self._set_player_change(
            player_changes,
            self._effect_player_id(action, effect.target),
            "location",
            location_id,
            additive=False,
        )
        location_changes = result.setdefault("locationChanges", [])
        location_changes[:] = [
            change for change in location_changes
            if change.get("locationId") != location_id
        ]
        location_changes.append({"locationId": location_id, "state": "visited"})

    def _effect_status(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
    ) -> None:
        self._apply_status_effect(state, action, effect)

    def _effect_inventory(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
    ) -> None:
        self._apply_inventory_effect(state, action, effect)

    def _effect_set_flag(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
    ) -> None:
        self._apply_flag_effect(state, action, effect)

    def _effect_change_location_stat(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
    ) -> None:
        if effect.stat not in {"noise", "dangerLevel"} or effect.amount is None:
            raise ValueError(
                f"{action.actionType}: change_location_stat supports noise or "
                "dangerLevel and requires amount"
            )
        location_id = resolve_location_id(state, effect.location or action.target)
        location = self._get_location(state, location_id) if location_id else None
        if location is None:
            raise ValueError(
                f"{action.actionType}: target location {action.target!r} is missing"
            )
        from tactical_options import load_tactical_options

        options = load_tactical_options()
        maximum = (
            options.max_location_noise
            if effect.stat == "noise"
            else options.max_location_danger
        )
        value = int(location.get(effect.stat, 0)) + int(effect.amount)
        location[effect.stat] = max(0, min(maximum, value))

    def _effect_discover_information(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
    ) -> None:
        if not effect.information:
            raise ValueError(
                f"{action.actionType}: discover_information requires information"
            )
        digest = hashlib.sha256(
            f"{action.actionId}:{state.get('currentDay', 1)}:{effect.information}".encode(
                "utf-8"
            )
        ).hexdigest()
        result.setdefault("informationDiscovered", []).append({
            "id": f"tactical_{digest[:16]}",
            "content": effect.information,
            "player_id": action.actor,
            "source": "tactical_encounter",
            "timestamp": state.get("currentDay", 1),
        })

    def _effect_change_faction_disposition(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
    ) -> None:
        if effect.amount is None:
            raise ValueError(f"{action.actionType}: change_faction_disposition requires amount")
        faction_id = self._target_faction_id(state, action) or effect.faction_id
        faction = next(
            (item for item in state.get("factions", []) if item.get("id") == faction_id),
            None,
        )
        if faction is None:
            return
        player_id = self._effect_player_id(action, effect.player_id or effect.target)
        dispositions = faction.setdefault("player_dispositions", {})
        if not isinstance(dispositions, dict):
            dispositions = {}
            faction["player_dispositions"] = dispositions
        delta = self._bounded_registry_delta(effect.amount)
        prior = dispositions.get(player_id, 0)
        limit = load_world_content().faction_rules.max_player_disposition
        dispositions[player_id] = max(-limit, min(limit, int(prior) + delta))

    def _effect_change_settlement_stat(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
        *,
        rules: Literal["legacy", "current"] = "current",
    ) -> None:
        if effect.stat is None or effect.amount is None:
            raise ValueError(f"{action.actionType}: change_settlement_stat requires stat and amount")
        settlement = self._settlement_for_effect(state, action, effect.settlement_id)
        if settlement is None:
            return
        delta = self._bounded_registry_delta(effect.amount)
        if effect.stat == "attention":
            player_id = self._effect_player_id(action, effect.player_id or effect.target)
            attention = settlement.setdefault("attention_by_player", {})
            if not isinstance(attention, dict):
                attention = {}
                settlement["attention_by_player"] = attention
            cap = load_world_content().faction_rules.max_player_attention
            attention[player_id] = max(0, min(cap, int(attention.get(player_id, 0)) + delta))
            return
        if effect.stat.startswith("stores."):
            resource = effect.stat.removeprefix("stores.")
            stores = settlement.setdefault("stores", {})
            cap = load_world_content().settlements.defaults.daily.store_caps.get(resource)
            updated = max(0, int(stores.get(resource, 0)) + delta)
            stores[resource] = min(cap, updated) if cap is not None else updated
            return
        if effect.stat not in {"population", "morale", "unrest", "defense"}:
            raise ValueError(f"{action.actionType}: unsupported settlement stat {effect.stat!r}")
        lower = 0
        upper = 100 if effect.stat in {"morale", "unrest", "defense"} else None
        value = int(settlement.get(effect.stat, 0)) + delta
        settlement_content = load_world_content().settlements
        if effect.stat == "population":
            value = min(
                (
                    settlement_content.defaults.weekly.population_cap
                    if rules == "current"
                    else settlement_content.defaults.weekly.legacy_population_cap
                ),
                value,
            )
        settlement[effect.stat] = max(lower, min(upper, value) if upper is not None else value)
        if effect.stat == "population":
            settlement["tier"] = settlement_tier(
                settlement["population"],
                settlement_content,
            )
            if rules == "current":
                cohorts = state.setdefault("cohorts", [])
                if not isinstance(cohorts, list):
                    raise ValueError("World cohorts must be a list.")
                initialize_settlement_cohorts(
                    state,
                    settlement,
                    cohorts,
                )

    def _effect_change_npc_loyalty(
        self, state: dict[str, Any], action: StructuredAction, result: dict[str, Any],
        effect: Any, additive: bool,
        *,
        rules: Literal["legacy", "current"] = "current",
    ) -> None:
        if effect.amount is None:
            raise ValueError(f"{action.actionType}: change_npc_loyalty requires amount")
        npc_id = effect.npc_id
        if npc_id == "settlement_leader":
            settlement = self._settlement_for_effect(state, action, effect.settlement_id)
            if rules == "current":
                leader = (
                    get_settlement_leader(state, settlement)
                    if settlement is not None
                    else None
                )
                npc_id = leader.get("id") if leader is not None else None
            else:
                # Deprecated: legacy rules still read saved settlement leader ids.
                npc_id = settlement.get("leader_npc_id") if settlement else None
        elif npc_id == "faction_leader":
            faction = next(
                (
                    item for item in state.get("factions", [])
                    if item.get("id") == effect.faction_id
                ),
                None,
            )
            npc_id = faction.get("leader_npc_id") if faction else None
        if npc_id is None:
            target_entity = action.parameters.get("targetEntity")
            npc_id = target_entity.get("npcId") if isinstance(target_entity, dict) else None
        npcs = state.get("npcs", {})
        npc = npcs.get(npc_id) if isinstance(npcs, dict) and npc_id is not None else None
        if npc is None:
            return
        npc["loyalty"] = max(
            0,
            min(100, int(npc.get("loyalty", 0)) + self._bounded_registry_delta(effect.amount)),
        )

    @staticmethod
    def _bounded_registry_delta(amount: int | float) -> int:
        configured_cap = load_world_content().faction_rules.max_effect_change
        return max(-configured_cap, min(configured_cap, int(amount)))

    @staticmethod
    def _target_faction_id(state: dict[str, Any], action: StructuredAction) -> str | None:
        target_entity = action.parameters.get("targetEntity")
        if isinstance(target_entity, dict):
            faction_id = target_entity.get("factionId", target_entity.get("faction_id"))
            if isinstance(faction_id, str):
                return faction_id

        target = str(action.target)
        factions = state.get("factions", [])
        if any(isinstance(item, dict) and item.get("id") == target for item in factions):
            return target

        players = state.get("players", [])
        target_player = (
            players.get(target)
            if isinstance(players, dict)
            else next(
                (item for item in players if isinstance(item, dict) and item.get("id") == target),
                None,
            )
        )
        if isinstance(target_player, dict):
            faction_id = target_player.get("factionId", target_player.get("faction_id"))
            if isinstance(faction_id, str):
                return faction_id

        location_id = resolve_location_id(state, target)
        settlements = state.get("settlements", [])
        settlement = next(
            (
                item for item in settlements
                if isinstance(item, dict)
                and (
                    item.get("id") == target
                    or item.get("location_id", item.get("location")) == location_id
                )
            ),
            None,
        )
        if isinstance(settlement, dict) and isinstance(settlement.get("faction_id"), str):
            return settlement["faction_id"]

        raw_locations = state.get("locations", [])
        if isinstance(raw_locations, dict):
            location = raw_locations.get(location_id) if location_id else None
        elif isinstance(raw_locations, list):
            location = next(
                (
                    item for item in raw_locations
                    if isinstance(item, dict) and item.get("id") == location_id
                ),
                None,
            )
        else:
            location = None
        controlling_faction = location.get("controllingFaction") if location else None
        return controlling_faction if isinstance(controlling_faction, str) else None

    @staticmethod
    def _settlement_for_effect(
        state: dict[str, Any], action: StructuredAction, settlement_id: str | None,
    ) -> dict[str, Any] | None:
        if settlement_id == "created":
            settlement_id = action.actionId
        target_location_id = resolve_location_id(state, action.target) or action.target
        if settlement_id not in {None, "target"}:
            return next(
                (
                    item for item in state.get("settlements", [])
                    if item.get("id") == settlement_id
                ),
                None,
            )
        return next(
            (
                item for item in state.get("settlements", [])
                if item.get("location_id", item.get("location")) == target_location_id
            ),
            None,
        )

    @staticmethod
    def _effect_player_id(action: StructuredAction, target: str | None) -> str:
        if target in (None, "actor"):
            return action.actor
        if target == "target":
            return action.target
        return target

    @staticmethod
    def _set_player_change(
        player_changes: list[dict[str, Any]],
        player_id: str,
        stat: str,
        amount: Any,
        *,
        additive: bool,
    ) -> None:
        if not additive:
            for record in player_changes:
                if record.get("playerId") == player_id:
                    record.pop(stat, None)
            player_changes[:] = [
                record for record in player_changes
                if set(record) != {"playerId"}
            ]
        record = next(
            (item for item in player_changes if item.get("playerId") == player_id),
            None,
        )
        if record is None:
            record = {"playerId": player_id}
            player_changes.append(record)
        record[stat] = record.get(stat, 0) + amount if additive else amount

    def _effect_player(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        target: str | None,
    ) -> dict[str, Any]:
        player_id = self._effect_player_id(action, target)
        player = self._get_player(state, player_id)
        if player is None:
            raise ValueError(
                f"{action.actionType}: registry effect target player {player_id!r} is missing"
            )
        return player

    def _apply_status_effect(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        effect: Any,
    ) -> None:
        if not effect.status:
            raise ValueError(f"{action.actionType}: status effects require a status name")
        player = self._effect_player(state, action, effect.target)
        statuses = player.setdefault("statusEffects", [])
        if effect.type == "add_status":
            statuses.append({
                "id": f"effect_{action.actionId}_{effect.status}",
                "name": effect.status,
                "appliedDay": state.get("currentDay", 1),
                "mechanicalEffect": {},
            })
        else:
            player["statusEffects"] = [
                status for status in statuses
                if not (
                    isinstance(status, dict)
                    and effect.status in {status.get("id"), status.get("name")}
                )
            ]

    def _apply_inventory_effect(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        effect: Any,
    ) -> None:
        if not effect.item:
            raise ValueError(f"{action.actionType}: item effects require an item name")
        player = self._effect_player(state, action, effect.target)
        inventory = player.setdefault("inventory", [])
        if effect.type == "add_item":
            inventory.append(effect.item)
            return
        for index, item in enumerate(inventory):
            name = (
                item.get("name", item.get("id", item.get("itemId")))
                if isinstance(item, dict)
                else item
            )
            if name == effect.item:
                inventory.pop(index)
                return
        raise ValueError(
            f"{action.actionType}: cannot remove missing item {effect.item!r}"
        )

    def _apply_flag_effect(
        self,
        state: dict[str, Any],
        action: StructuredAction,
        effect: Any,
    ) -> None:
        if not effect.flag:
            raise ValueError(f"{action.actionType}: set_flag requires a flag name")
        value = effect.value if effect.value is not None else 1
        if effect.target == "location":
            location_id = resolve_location_id(state, action.target)
            location = self._get_location(state, location_id) if location_id else None
            if location is None:
                raise ValueError(
                    f"{action.actionType}: flag target location {action.target!r} is missing"
                )
            location.setdefault("flags", {})[effect.flag] = value
            expiries = location.setdefault("flagExpiries", {})
            if effect.duration_days is None:
                expiries.pop(effect.flag, None)
            else:
                expiries[effect.flag] = (
                    int(state.get("currentDay", 1)) + effect.duration_days
                )
        elif effect.target in {"actor", "target"}:
            player = self._effect_player(state, action, effect.target)
            player.setdefault("flags", {})[effect.flag] = value
        else:
            state.setdefault("flags", {})[effect.flag] = value

    def _empty_result(self, action: StructuredAction, time_cost: int, resource_cost: dict[str, int]) -> dict[str, Any]:
        return {
            "timeConsumed": time_cost,
            "resourceChanges": self._resource_delta(resource_cost),
            "playerStatusChanges": [],
            "locationChanges": [],
            "encounterProbability": 0.0,
            "factionRelationshipChanges": [],
            "informationDiscovered": [],
            "worldEventsTriggered": [],
        }

    def _get_player(self, state: dict[str, Any], actor_id: str) -> dict[str, Any] | None:
        players = state.get("players", [])
        if isinstance(players, dict):
            return players.get(actor_id)
        return next((player for player in players if player.get("id") == actor_id), None)

    def _get_location(self, state: dict[str, Any], location_id: str) -> dict[str, Any] | None:
        resolved_id = resolve_location_id(state, location_id)
        locations = state.get("locations", [])
        if resolved_id is None:
            return None
        if isinstance(locations, dict):
            location = locations.get(resolved_id)
            if isinstance(location, dict):
                return location
            return next(
                (
                    item for item in locations.values()
                    if isinstance(item, dict) and item.get("id") == resolved_id
                ),
                None,
            )
        if isinstance(locations, list):
            return next(
                (
                    item for item in locations
                    if isinstance(item, dict) and item.get("id") == resolved_id
                ),
                None,
            )
        return None

    def _apply_resource_cost(self, state: dict[str, Any], resource_cost: dict[str, int]) -> None:
        for resource_name, value in resource_cost.items():
            state.setdefault("resources", {})[resource_name] = state.setdefault("resources", {}).get(resource_name, 0) - value

    def _resource_delta(self, resource_cost: dict[str, int]) -> dict[str, int]:
        return {name: -value for name, value in resource_cost.items() if value}

    def _clamp(self, value: float) -> float:
        return max(0.0, min(1.0, value))

    def _advance_time(self, current_time: str, hours: int) -> tuple[str, int]:
        """Returns (new "HH:MM" string, number of days that rolled over).
        Previously this silently dropped the day rollover, so currentDay
        never advanced no matter how many hours/actions passed."""
        parts = current_time.split(":")
        if len(parts) != 2:
            return current_time, 0
        hour = int(parts[0]) + hours
        minute = int(parts[1])
        day_delta = hour // 24
        hour = hour % 24
        return f"{hour:02d}:{minute:02d}", day_delta

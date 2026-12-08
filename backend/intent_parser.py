from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from game_data import TACTICAL_ACTION_TYPES
from animals_content import load_animals_content
from crops_content import load_crops_content
from location_lookup import resolve_cell_target, resolve_location_id
from membership_system import resolve_settlement_id as resolve_known_settlement_id
from simulation_engine import StructuredAction
from world_state import WorldState


@dataclass
class ParsedIntent:
    actions: list[StructuredAction]
    error: str | None = None


class IntentParser:
    _TACTICAL_ACTION_TYPES = frozenset(TACTICAL_ACTION_TYPES)
    _SPECIAL_ACTION_TYPES = frozenset({"reinforce", "search", "fortify"})

    def __init__(self) -> None:
        self._action_patterns = {
            "reinforce": re.compile(r"\breinforce\b|\bboard up\b", re.IGNORECASE),
            "fortify": re.compile(r"\bfortify\b", re.IGNORECASE),
            "search": re.compile(r"\bsearch\b|\bscout\b|\bcheck\b", re.IGNORECASE),
            "scavenge": re.compile(r"\bscavenge\b|\bloot\b|\bsalvage\b|\braid\b.*\bsupplies\b", re.IGNORECASE),
            "gather": re.compile(r"\bgather\b|\bcollect\b", re.IGNORECASE),
            "build": re.compile(r"\bbuild\b|\bconstruct\b", re.IGNORECASE),
            "travel": re.compile(r"\btravel\b|\bgo to\b|\bmove to\b", re.IGNORECASE),
            "rest": re.compile(r"\brest\b|\bsleep\b", re.IGNORECASE),
            "communicate": re.compile(r"\bcommunicate\b|\bmessage\b|\btalk\b", re.IGNORECASE),
            "negotiate": re.compile(r"\bnegotiate\b|\bparley\b", re.IGNORECASE),
            "attack": re.compile(r"\battack\b|\bassault\b", re.IGNORECASE),
            "defend": re.compile(r"\bdefend\b|\bhold\b", re.IGNORECASE),
            "trade": re.compile(r"\btrade\b|\bbarter\b", re.IGNORECASE),
            "recruit": re.compile(r"\brecruit\b|\bconvince\b", re.IGNORECASE),
            "send_mission": re.compile(r"\bsend\b.*\bplayer\b|\bassign\b.*\bmission\b", re.IGNORECASE),
            "establish_settlement": re.compile(r"\bestablish\b.*\bsettlement\b|\bfound\b.*\bsettlement\b", re.IGNORECASE),
            "join_settlement": re.compile(r"\bjoin\b", re.IGNORECASE),
            "leave_settlement": re.compile(r"\bleave\b", re.IGNORECASE),
            "establish_farm": re.compile(
                r"\b(?:establish|start|create|build)\b.*\bfarm\b"
                r"|\bplant\b.*\b(?:barley|beans|rice)\b",
                re.IGNORECASE,
            ),
            "establish_herd": re.compile(
                r"\b(?:establish|start|create|raise)\b.*\bherd\b"
                r"|\b(?:raise|keep)\b.*\b(?:goats?|chickens?)\b",
                re.IGNORECASE,
            ),
            "hunt": re.compile(r"\bhunt\b", re.IGNORECASE),
            "slaughter": re.compile(r"\bslaughter\b|\bcull\b", re.IGNORECASE),
        }

    def parse(self, text: str, *, actor: str, world_state: WorldState | dict[str, Any]) -> ParsedIntent:
        normalized = world_state.to_dict() if hasattr(world_state, "to_dict") else world_state
        actions: list[StructuredAction] = []
        lowered = text.lower()

        clauses = self._split_clauses(text)
        for clause in clauses:
            clause_lower = clause.lower()
            matched_builtin = False
            if self._action_patterns["fortify"].search(clause_lower):
                matched_builtin = True
                target = self._extract_target(clause, default="school")
                validation_error = self._validate_action(
                    "fortify",
                    actor,
                    target,
                    normalized,
                )
                if validation_error:
                    return ParsedIntent([], validation_error)
                actions.append(
                    StructuredAction(
                        actionId=f"fortify-{len(actions)+1}",
                        actionType="fortify",
                        actor=actor,
                        target=target,
                        parameters={"target": target},
                        timeCost=1,
                        resourceCost={},
                        risks=["exposure"],
                        prerequisites=[],
                    )
                )
            if self._action_patterns["reinforce"].search(clause_lower):
                matched_builtin = True
                target = self._extract_target(clause, default="school")
                validation_error = self._validate_action("reinforce", actor, target, normalized)
                if validation_error:
                    return ParsedIntent([], validation_error)
                actions.append(
                    StructuredAction(
                        actionId=f"reinforce-{len(actions)+1}",
                        actionType="reinforce",
                        actor=actor,
                        target=target,
                        parameters={"materials": "desks", "target": "windows"},
                        timeCost=1,
                        resourceCost={"water": 1},
                        risks=["exposure"],
                        prerequisites=["can_reinforce"],
                    )
                )
            if self._action_patterns["search"].search(clause_lower):
                matched_builtin = True
                target = self._extract_target(clause, default="pharmacy")
                actor_id = actor
                if self._mentions_player_two(clause):
                    actor_id = "player_2"
                validation_error = self._validate_action("search", actor_id, target, normalized)
                if validation_error:
                    return ParsedIntent([], validation_error)
                actions.append(
                    StructuredAction(
                        actionId=f"search-{len(actions)+1}",
                        actionType="search",
                        actor=actor_id,
                        target=target,
                        parameters={"target": target},
                        timeCost=1,
                        resourceCost={},
                        risks=["zombie_encounter"],
                        prerequisites=["can_search"],
                    )
                )

            if not matched_builtin:
                generic_action = self._match_generic_action(
                    clause,
                    clause_lower,
                    actor,
                    normalized,
                    len(actions) + 1,
                    original_text=text,
                )
                if generic_action is not None:
                    actions.append(generic_action)

        if not actions:
            return ParsedIntent([], "I couldn't understand that command.")
        return ParsedIntent(actions)

    # Action types beyond reinforce/search that the rule-based fallback
    # can still resolve when the AI JSON parse fails. Each entry mirrors
    # the style of the reinforce/search handling above: a default target,
    # whether the target must be a real location id, and the flavor cost.
    _GENERIC_ACTION_CONFIG: dict[str, dict[str, Any]] = {
        "establish_farm": {"default_target": "school", "needs_location": True, "timeCost": 2, "resourceCost": {}, "risks": ["exposure"], "prerequisites": ["can_farm"]},
        "establish_herd": {"default_target": "school", "needs_location": True, "timeCost": 2, "resourceCost": {}, "risks": ["exposure"], "prerequisites": ["can_herd"]},
        "hunt": {"default_target": "school", "needs_location": False, "timeCost": 1, "resourceCost": {}, "risks": ["exposure"], "prerequisites": []},
        "slaughter": {"default_target": "school", "needs_location": False, "timeCost": 1, "resourceCost": {}, "risks": [], "prerequisites": ["has_herd"]},
        "travel": {"default_target": "school", "needs_location": True, "timeCost": 2, "resourceCost": {}, "risks": ["zombie_encounter"], "prerequisites": ["can_travel"]},
        "scavenge": {"default_target": "supermarket", "needs_location": True, "timeCost": 1, "resourceCost": {}, "risks": ["zombie_encounter"], "prerequisites": []},
        "gather": {"default_target": "supermarket", "needs_location": False, "timeCost": 1, "resourceCost": {}, "risks": ["exposure"], "prerequisites": []},
        "build": {"default_target": "shelter", "needs_location": False, "timeCost": 2, "resourceCost": {"food": 1}, "risks": ["exposure"], "prerequisites": []},
        "rest": {"default_target": "shelter", "needs_location": False, "timeCost": 1, "resourceCost": {}, "risks": [], "prerequisites": []},
        "communicate": {"default_target": "camp", "needs_location": False, "timeCost": 1, "resourceCost": {}, "risks": [], "prerequisites": []},
        "negotiate": {"default_target": "faction_survivors", "needs_location": False, "timeCost": 1, "resourceCost": {}, "risks": [], "prerequisites": []},
        "attack": {"default_target": "school", "needs_location": False, "timeCost": 1, "resourceCost": {"food": 1}, "risks": ["injury", "retaliation"], "prerequisites": []},
        "defend": {"default_target": "shelter", "needs_location": False, "timeCost": 1, "resourceCost": {}, "risks": ["injury"], "prerequisites": []},
        "trade": {"default_target": "faction_survivors", "needs_location": False, "timeCost": 1, "resourceCost": {"water": 1}, "risks": [], "prerequisites": []},
        "recruit": {"default_target": "faction_survivors", "needs_location": False, "timeCost": 1, "resourceCost": {"food": 1}, "risks": [], "prerequisites": []},
        "send_mission": {"default_target": "player_2", "needs_location": False, "timeCost": 2, "resourceCost": {"water": 1}, "risks": ["unknown"], "prerequisites": []},
        "establish_settlement": {"default_target": "school", "needs_location": True, "timeCost": 3, "resourceCost": {"food": 2, "water": 1}, "risks": ["exposure"], "prerequisites": ["can_settle"]},
        "join_settlement": {"default_target": "", "needs_location": False, "timeCost": 1, "resourceCost": {}, "risks": [], "prerequisites": []},
        "leave_settlement": {"default_target": "current", "needs_location": False, "timeCost": 1, "resourceCost": {}, "risks": [], "prerequisites": []},
    }

    def _match_generic_action(
        self,
        clause: str,
        clause_lower: str,
        actor: str,
        world_state: dict[str, Any],
        next_index: int,
        *,
        original_text: str | None = None,
    ) -> StructuredAction | None:
        for action_type, config in self._GENERIC_ACTION_CONFIG.items():
            if not self._action_patterns[action_type].search(clause_lower):
                continue
            rules_version = world_state.get("foodEconomyVersion", 0)
            if (
                action_type in {"join_settlement", "leave_settlement"}
                and (type(rules_version) is not int or rules_version < 1)
            ):
                continue

            if action_type == "establish_farm":
                target = self._extract_farm_target(
                    clause,
                    world_state,
                    config["default_target"],
                )
            elif action_type == "establish_settlement":
                target = self._extract_settlement_target(
                    clause,
                    world_state,
                    config["default_target"],
                )
            elif action_type in {"join_settlement", "leave_settlement"}:
                target = self._extract_membership_target(
                    clause,
                    world_state,
                    config["default_target"],
                )
            elif action_type == "send_mission":
                target = self._extract_target_player(clause) or config["default_target"]
            else:
                target = self._extract_target(clause, default=config["default_target"])

            parameters: dict[str, Any] = {"target": target}
            if action_type == "join_settlement":
                parameters["offeredItems"] = self._extract_offered_items(
                    original_text or clause
                )
            if action_type == "establish_farm":
                parameters["crop"] = self._extract_farm_crop(clause)
                size = next(
                    (
                        word
                        for word in load_crops_content().farms.size_levels
                        if re.search(rf"\b{re.escape(word)}\b", clause_lower)
                    ),
                    None,
                )
                if size is not None:
                    parameters["size"] = size
            elif action_type == "establish_herd":
                parameters["species"] = self._extract_animal_species(clause)
                count_match = re.search(r"\b(\d+)\b", clause)
                if count_match:
                    parameters["count"] = int(count_match.group(1))
            elif action_type in {"hunt", "slaughter"}:
                count_match = re.search(r"\b(\d+)\b", clause)
                if count_match:
                    parameters["count"] = int(count_match.group(1))
                species = self._extract_animal_species(clause)
                if species is not None:
                    parameters["species"] = species

            if action_type in {"hunt", "slaughter"}:
                target = self._extract_animal_target(
                    clause,
                    world_state,
                    config["default_target"],
                )
                parameters["target"] = target
            elif action_type == "establish_herd":
                target = self._extract_farm_target(
                    clause,
                    world_state,
                    config["default_target"],
                )
                parameters["target"] = target

            if (
                config["needs_location"]
                and action_type != "establish_settlement"
                and not self._has_location(world_state, target)
            ):
                # Rather than hard-failing the whole command, fall back to
                # the default target so an unrecognized location phrase
                # doesn't silently drop the action.
                target = config["default_target"] if self._has_location(world_state, config["default_target"]) else target
                parameters["target"] = target

            return StructuredAction(
                actionId=f"{action_type}-{next_index}",
                actionType=action_type,
                actor=actor,
                target=target,
                parameters=parameters,
                timeCost=config["timeCost"],
                resourceCost=dict(config["resourceCost"]),
                risks=list(config["risks"]),
                prerequisites=list(config["prerequisites"]),
            )
        return None

    def _extract_farm_crop(self, text: str) -> str | None:
        normalized = text.casefold()
        for crop in load_crops_content().crops:
            names = (crop.id.replace("_", " "), crop.name.casefold())
            if any(
                re.search(rf"\b{re.escape(name)}\b", normalized)
                for name in names
            ):
                return crop.id
        return None

    def _extract_animal_species(self, text: str) -> str | None:
        normalized = text.casefold()
        for species in load_animals_content().species:
            names = (species.id.replace("_", " "), species.name.casefold())
            if any(
                re.search(rf"\b{re.escape(name)}s?\b", normalized)
                for name in names
            ):
                return species.id
        return None

    def _extract_animal_target(
        self,
        text: str,
        world_state: dict[str, Any],
        default: str,
    ) -> str:
        layout = world_state.get("cityLayout")
        districts = layout.get("districts", []) if isinstance(layout, dict) else []
        lowered = text.casefold()
        if isinstance(districts, list):
            for district in districts:
                if not isinstance(district, dict):
                    continue
                for value in (district.get("id"), district.get("name")):
                    if isinstance(value, str) and value.strip():
                        if re.search(rf"\b{re.escape(value.casefold())}\b", lowered):
                            return str(district.get("id", value))
        return self._extract_farm_target(text, world_state, default)

    def _extract_farm_target(
        self,
        text: str,
        world_state: dict[str, Any],
        default: str,
    ) -> str:
        locations = world_state.get("locations", [])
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
        candidates: list[tuple[int, str]] = []
        lowered = text.casefold()
        for location in records:
            location_id = location.get("id")
            if not isinstance(location_id, str):
                continue
            aliases = (location_id.replace("_", " "), location.get("name"))
            for alias in aliases:
                if isinstance(alias, str) and alias.strip():
                    normalized = alias.strip().casefold()
                    if re.search(rf"\b{re.escape(normalized)}\b", lowered):
                        candidates.append((len(normalized), location_id))
        return max(candidates, default=(0, default))[1]

    def _extract_target_player(self, text: str) -> str | None:
        match = re.search(r"player\s*#?\s*(\d+)", text, re.IGNORECASE)
        return f"player_{match.group(1)}" if match else None

    def _split_clauses(self, text: str) -> list[str]:
        clauses = re.split(r"\s+and\s+", text, flags=re.IGNORECASE)
        return [clause.strip() for clause in clauses if clause.strip()]

    def _extract_target(self, text: str, *, default: str) -> str:
        cleaned = text.strip().lower()
        if "the school" in cleaned:
            return "school"
        if "the pharmacy" in cleaned:
            return "pharmacy"
        match = re.search(r"the\s+([a-zA-Z0-9_\- ]+)", text)
        if match:
            return match.group(1).strip().lower().replace(" ", "_")
        return default

    def _extract_settlement_target(
        self,
        text: str,
        world_state: dict[str, Any],
        default: str,
    ) -> str:
        target_match = re.search(
            r"\b(?:at|on)\s+(.+?)\s*[.!?]*$",
            text,
            re.IGNORECASE,
        )
        if target_match is None:
            target_match = re.search(
                r"(cell\s+[+-]?\d+\s+[+-]?\d+|"
                r"[+-]?\d+\s*,\s*[+-]?\d+|"
                r"\d+\s+cells?\s+(?:north|south|east|west)\s+of\s+.+?)\s*[.!?]*$",
                text,
                re.IGNORECASE,
            )
        if target_match is None:
            return default

        target = target_match.group(1).strip()
        target = target.strip().rstrip(".!?").strip()
        if target.casefold().startswith("the "):
            target_without_article = target[4:].strip()
            if resolve_location_id(world_state, target) is None:
                target = target_without_article
        location_id = resolve_location_id(world_state, target)
        if location_id is not None:
            return location_id
        if resolve_cell_target(world_state, target) is not None:
            return target
        return target or default

    def _extract_membership_target(
        self,
        text: str,
        world_state: dict[str, Any],
        default: str,
    ) -> str:
        settlements = world_state.get("settlements", [])
        if isinstance(settlements, dict):
            records = [
                {"id": settlement_id, **settlement}
                for settlement_id, settlement in settlements.items()
                if isinstance(settlement, dict)
            ]
        elif isinstance(settlements, list):
            records = [item for item in settlements if isinstance(item, dict)]
        else:
            records = []
        locations = world_state.get("locations", [])
        if isinstance(locations, dict):
            location_records = [
                {"id": location_id, **location}
                for location_id, location in locations.items()
                if isinstance(location, dict)
            ]
        elif isinstance(locations, list):
            location_records = [item for item in locations if isinstance(item, dict)]
        else:
            location_records = []
        location_names = {
            str(location.get("id")): location.get("name")
            for location in location_records
            if location.get("id") is not None
        }
        lowered = text.casefold()
        matches: list[tuple[int, str]] = []
        for settlement in records:
            settlement_id = settlement.get("id")
            if not isinstance(settlement_id, str):
                continue
            location_id = str(
                settlement.get("location_id", settlement.get("location", ""))
            )
            aliases = (
                settlement_id.replace("_", " "),
                settlement.get("name"),
                location_id.replace("_", " "),
                location_names.get(location_id),
            )
            for alias in aliases:
                if not isinstance(alias, str) or not alias.strip():
                    continue
                normalized = alias.strip().casefold()
                if re.search(rf"\b{re.escape(normalized)}\b", lowered):
                    matches.append((len(normalized), settlement_id))
        if not matches:
            if default == "current":
                return default
            return resolve_known_settlement_id(world_state, text) or default
        matches.sort(key=lambda item: (-item[0], item[1]))
        return matches[0][1]

    def _extract_offered_items(self, text: str) -> list[str]:
        match = re.search(
            r"\b(?:offer|bring|contribute)\s+(.+?)"
            r"(?:\s+(?:to|when|while)\s+.+)?$",
            text,
            re.IGNORECASE,
        )
        if match is None:
            return []
        offered = match.group(1).strip().rstrip(".!?")
        return [
            item.strip()
            for item in re.split(r"\s*,\s*|\s+and\s+", offered)
            if item.strip()
        ]

    def _mentions_player_two(self, text: str) -> bool:
        return "player 2" in text.lower() or "player2" in text.lower()

    def _validate_action(self, action_type: str, actor: str, target: str, world_state: dict[str, Any]) -> str | None:
        target_id = resolve_location_id(world_state, target)
        if target_id is None:
            return f"Unknown location: {target}."

        actor_player = self._find_player(world_state, actor)
        actor_location = (
            resolve_location_id(world_state, actor_player.get("location"))
            if actor_player else None
        )

        if action_type == "search" and actor_location != target_id:
            distance = self._distance(actor_location, target_id, world_state)
            if distance > 10:
                return "Action requires travel first.\nEstimated travel time: 2 days."
        return None

    def _has_location(self, world_state: dict[str, Any], target: str) -> bool:
        return resolve_location_id(world_state, target) is not None

    def _find_player(self, world_state: dict[str, Any], actor_id: str) -> dict[str, Any] | None:
        for player in world_state.get("players", []):
            if player.get("id") == actor_id:
                return player
        return None

    def _find_location(self, world_state: dict[str, Any], target: str) -> dict[str, Any] | None:
        location_id = resolve_location_id(world_state, target)
        locations = world_state.get("locations", [])
        if location_id is None:
            return None
        if isinstance(locations, dict):
            location = locations.get(location_id)
            if isinstance(location, dict):
                return location
            return next(
                (item for item in locations.values() if isinstance(item, dict) and item.get("id") == location_id),
                None,
            )
        if isinstance(locations, list):
            return next(
                (item for item in locations if isinstance(item, dict) and item.get("id") == location_id),
                None,
            )
        return None

    def _distance(self, actor_location: str | None, target: str, world_state: dict[str, Any]) -> int:
        actor_location_id = resolve_location_id(world_state, actor_location)
        target_id = resolve_location_id(world_state, target)
        if not actor_location_id or actor_location_id == target_id:
            return 0
        actor_location_data = self._find_location(world_state, actor_location_id)
        target_location_data = self._find_location(world_state, target_id)
        if not actor_location_data or not target_location_data:
            return 0
        actor_coords = actor_location_data.get("coordinates", {})
        target_coords = target_location_data.get("coordinates", {})
        return abs(int(actor_coords.get("x", 0)) - int(target_coords.get("x", 0))) + abs(int(actor_coords.get("y", 0)) - int(target_coords.get("y", 0)))


def parse_player_intent(text: str, *, actor: str, world_state: WorldState | dict[str, Any]) -> tuple[list[StructuredAction], str | None]:
    parser = IntentParser()
    parsed = parser.parse(text, actor=actor, world_state=world_state)
    return parsed.actions, parsed.error

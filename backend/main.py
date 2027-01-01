import asyncio
import ast
import hashlib
import json
import copy
import logging
import math
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from fastapi.responses import Response

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from action_registry import get_live_actions, get_prompt_action_types
from economy import apply_action_yield
from env_config import (
    INTERRUPT_TIMEOUT_SECONDS,
    PAUSED_RUN_RECOVERY_INTERVAL_SECONDS,
    load_backend_env,
)
from game_data import (
    POLICY_ACTION_TYPES,
    STRATEGIC_PERIOD_DAYS,
    VALID_PLAYERS,
    build_story_summary_prompt,
    build_system_prompt,
)
from information_layer import InformationLayer
from location_lookup import resolve_location_id
from llm_client import (
    GEMINI_MODEL,
    NarratorError,
    call_narrator,
    set_debug_logger,
    track_request_counts,
)
from narrator import narrate_simulation_result
from relationships import RelationshipSystem
from rooms_store import (
    _seed_from_code,
    create_room,
    get_room,
    init_db,
    list_rooms,
    normalize_room_state,
    room_exists,
    save_room,
)
from plan_features import PlanFeatures
from simulation_engine import SimulationEngine, SimulationResult, StructuredAction
from world_state import WorldState
from world_tick import PausedRun, WorldTick, WorldEventQueue
from world_content import load_world_content
from world_rules import load_world_rules, render_world_rules
from probability_config import TIME_BANDS
from ws_manager import manager
from encounter_resolution import (
    get_available_tactical_options,
    get_default_tactical_option_id,
    preview_tactical_options,
)
from tactical_options import load_tactical_options

load_backend_env()

MAX_STRIPPED_CLAIM_LENGTH = 240
INTERRUPTS_ENABLED = os.getenv("INTERRUPTS_ENABLED", "").strip().casefold() in {
    "1",
    "true",
    "yes",
    "on",
}
# The interactive encounter path is retained for a possible later return.
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await recover_paused_period_timers()
    recovery_task = asyncio.create_task(_paused_period_timer_recovery_loop())
    try:
        yield
    finally:
        recovery_task.cancel()
        try:
            await recovery_task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Zombie Sandbox Online", lifespan=lifespan)

frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
LOG_DIR = Path(__file__).resolve().parent.parent / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
ENCOUNTER_SCENES_PATH = BACKEND_DIR / "content" / "encounter_scenes.json"
INTERRUPT_NARRATION_TIMEOUT_SECONDS = 20
INTERRUPT_NARRATION_BACKLOG_LIMIT = 5
INTERRUPT_NARRATION_PROMPT_TOKEN_LIMIT = 1500


def append_debug_log(message: str) -> None:
    log_path = LOG_DIR / "decision_errors.log"
    room_match = re.search(
        r"""["']?room["']?\s*[:=]\s*["']?([A-Za-z0-9_-]+)""",
        message,
    )
    room_code = room_match.group(1) if room_match else "unknown"
    with log_path.open("a", encoding="utf-8") as handle:
        for line in message.splitlines() or [""]:
            timestamp = datetime.now(timezone.utc).isoformat()
            formatted = f"[{timestamp}] room={room_code} {line}"
            handle.write(formatted + "\n")
            print(formatted, flush=True)


set_debug_logger(append_debug_log)


def _apply_live_action(
    engine: SimulationEngine,
    world_state: Any,
    action: StructuredAction,
) -> Any:
    engine_action = copy.deepcopy(action)
    policy = engine_action.parameters.get("policy")
    if isinstance(policy, dict):
        policy.pop("strippedClaim", None)
        policy.pop("_partialFeasibility", None)
    result = engine.apply(world_state, engine_action, rules="current")
    WorldTick(seed=engine.seed, rules="current").apply_faction_relationship_changes(result, action)
    InformationLayer().record_action_discoveries(
        result.updatedWorldState,
        action_type=action.actionType,
        actor_id=action.actor,
        target=action.target,
        parameters=action.parameters,
        outcome_tier=result.outcomeTier,
    )
    return result


def _log_player_command_parse(
    room_code: str,
    slot: int,
    player_text: str,
    raw_llm_output: str | None,
    action: StructuredAction,
    fallback_used: bool,
    fallback_reason: str | None,
    feasibility: str = "grounded",
) -> None:
    record = {
        "event": "player_command_parse",
        "room": room_code,
        "slot": slot,
        "player_text": player_text,
        "raw_llm_output": raw_llm_output if not fallback_used else None,
        "action_used": {
            "actionId": action.actionId,
            "actionType": action.actionType,
            "actor": action.actor,
            "target": action.target,
            "parameters": action.parameters,
            "timeCost": action.timeCost,
            "resourceCost": action.resourceCost,
            "risks": action.risks,
            "prerequisites": action.prerequisites,
        },
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "feasibility": feasibility,
    }
    append_debug_log(json.dumps(record, ensure_ascii=False, separators=(",", ":")))


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten before hosting this anywhere public
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()


async def recover_paused_period_timers() -> None:
    if not INTERRUPTS_ENABLED:
        return
    persisted_rooms = list_rooms()
    paused_room_codes = {
        room_code
        for room_code, state in persisted_rooms
        if isinstance(state.get("pausedRun"), dict)
    }
    _paused_rooms.intersection_update(paused_room_codes)
    _paused_rooms.update(paused_room_codes)
    await _announce_awaiting_paused_runs()
    await _recover_tracked_paused_room_timers()


async def _recover_tracked_paused_room_timers() -> None:
    for room_code in sorted(_paused_rooms):
        async with get_room_lock(room_code):
            state = get_room(room_code)
            paused = state.get("pausedRun") if isinstance(state, dict) else None
            if not isinstance(paused, dict):
                _paused_rooms.discard(room_code)
                continue
            _paused_rooms.add(room_code)
            if paused.get("announcementState") in {
                "awaiting_announce",
                "announcing",
            }:
                task = _interrupt_timeout_tasks.pop(room_code, None)
                if task is not None and task is not asyncio.current_task():
                    task.cancel()
                continue
            if _has_live_interrupt_timer(room_code):
                continue
            deadline = state.get("interruptDeadline")
            try:
                if not isinstance(deadline, str):
                    raise ValueError("missing interrupt deadline")
                _interrupt_seconds_until(deadline)
            except ValueError:
                deadline = _new_interrupt_deadline()
                state["interruptDeadline"] = deadline
                await save_room(room_code, state)
            _schedule_interrupt_timeout(room_code, paused, deadline)


async def _paused_period_timer_recovery_loop() -> None:
    while True:
        await asyncio.sleep(PAUSED_RUN_RECOVERY_INTERVAL_SECONDS)
        await _announce_awaiting_paused_runs()
        await _recover_tracked_paused_room_timers()


@app.get('/ping', status_code=status.HTTP_200_OK, include_in_schema=False)
def ping():
    return {'ping':'pong'}

@app.get("/assets/environment-manifest")
def environment_manifest():
    base = frontend_dir / "assets" / "environment"
    manifest: dict[str, list[str]] = {}
    if base.is_dir():
        for role in os.listdir(base):
            role_dir = base / role
            if role_dir.is_dir():
                manifest[role] = sorted(
                    filename
                    for filename in os.listdir(role_dir)
                    if filename.lower().endswith((".png", ".webp"))
                )
    return manifest

@app.get("/assets/locations-manifest")
def locations_manifest():
    base = frontend_dir / "assets" / "locations"
    if not base.is_dir():
        return []
    return sorted(filename for filename in os.listdir(base) if filename.lower().endswith(".svg"))

@app.get("/assets/environment/{role}/{filename}", include_in_schema=False)
def environment_asset(role: str, filename: str):
    base = (frontend_dir / "assets" / "environment").resolve()
    asset_path = (base / role / filename).resolve()
    if base not in asset_path.parents or asset_path.suffix.lower() not in {".png", ".webp"} or not asset_path.is_file():
        raise HTTPException(404, "Environment asset not found")
    return FileResponse(asset_path)

@app.get("/assets/locations/{filename}", include_in_schema=False)
def location_asset(filename: str):
    base = (frontend_dir / "assets" / "locations").resolve()
    asset_path = (base / filename).resolve()
    if base not in asset_path.parents or asset_path.suffix.lower() != ".svg" or not asset_path.is_file():
        raise HTTPException(404, "Location asset not found")
    return FileResponse(asset_path)

@app.get("/assets/roads/{filename}", include_in_schema=False)
def roads_asset(filename: str):
    base = (frontend_dir / "assets" / "roads").resolve()
    asset_path = (base / filename).resolve()
    if base not in asset_path.parents or asset_path.suffix.lower() not in {".png", ".webp", ".svg"} or not asset_path.is_file():
        raise HTTPException(404, "Road asset not found")
    return FileResponse(asset_path)

@app.get("/assets/rivers/{filename}", include_in_schema=False)
def rivers_asset(filename: str):
    base = (frontend_dir / "assets" / "rivers").resolve()
    asset_path = (base / filename).resolve()
    if base not in asset_path.parents or asset_path.suffix.lower() not in {".png", ".webp", ".svg"} or not asset_path.is_file():
        raise HTTPException(404, "River asset not found")
    return FileResponse(asset_path)

@app.get("/assets/district/{filename}", include_in_schema=False)
def district_asset(filename: str):
    base = (frontend_dir / "assets" / "district").resolve()
    asset_path = (base / filename).resolve()
    if base not in asset_path.parents or asset_path.name != "ground_texture.svg" or not asset_path.is_file():
        raise HTTPException(404, "District asset not found")
    return FileResponse(asset_path)

@app.get("/assets/icons/{filename}", include_in_schema=False)
def asset_icon(filename: str):
    base = (frontend_dir / "assets" / "icons").resolve()
    asset_path = (base / filename).resolve()
    if base not in asset_path.parents or asset_path.suffix.lower() != ".svg" or not asset_path.is_file():
        raise HTTPException(404, "Asset icon not found")
    return FileResponse(asset_path)

@app.head('/ping', include_in_schema=False)
def ping_head():
    return Response(status_code=status.HTTP_200_OK)

@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(frontend_dir / "index.html")


@app.get("/api/rooms/{code}", include_in_schema=False)
def api_get_room(code: str):
    state = get_room(code.upper())
    if state is None:
        raise HTTPException(404, "Room not found")
    return {"code": code.upper(), "state": build_client_state(state, None)}


# One lock per room so concurrent rooms don't block each other, but two
# actions inside the SAME room (e.g. two people submitting at once) still
# resolve one at a time against consistent state.
_room_locks: dict[str, asyncio.Lock] = {}
_round_processing: set[str] = set()
_round_narration_tasks: set[asyncio.Task] = set()
_resume_in_progress: set[str] = set()
_paused_rooms: set[str] = set()
_round_timeout_tasks: dict[str, asyncio.Task] = {}
_interrupt_timeout_tasks: dict[str, asyncio.Task] = {}
_pause_announcements_in_progress: set[str] = set()
_interrupt_narration_queues: dict[str, asyncio.Queue] = {}
_interrupt_narration_tasks: dict[str, asyncio.Task] = {}
ROUND_TIMEOUT_SECONDS = 90
RESUME_RETRY_DELAY_SECONDS = 0.05
SURVIVOR_CALLSIGNS = ["Ash", "Beacon", "Cinder", "Drift", "Ember", "Flint", "Harbor", "Morrow", "Rook"]


@lru_cache(maxsize=1)
def _load_encounter_scenes() -> dict[str, Any]:
    try:
        content = json.loads(ENCOUNTER_SCENES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to load encounter_scenes.json: {error}") from error
    if not isinstance(content, dict):
        raise ValueError("encounter_scenes.json must contain an object.")
    scenes = content.get("scenes")
    choices = content.get("choice_templates")
    outcomes = content.get("outcome_templates")
    if not isinstance(scenes, list) or not isinstance(choices, dict) or not isinstance(outcomes, dict):
        raise ValueError("encounter_scenes.json has invalid scene or template sections.")
    for scene in scenes:
        if (
            not isinstance(scene, dict)
            or not all(
                isinstance(scene.get(key), str)
                for key in ("source", "locationType", "timeBand", "dangerBand", "noiseBand", "headline")
            )
            or not isinstance(scene.get("details"), list)
            or len(scene["details"]) > 3
            or not all(isinstance(line, str) for line in scene["details"])
        ):
            raise ValueError("encounter_scenes.json contains an invalid scene.")
    if set(choices) != {
        "investigate", "hide", "ambush", "barricade",
        "flee", "fight", "eat", "hold",
    }:
        raise ValueError("encounter_scenes.json must define every tactical choice.")
    if set(outcomes) != {"evaded", "close_call", "hurt", "serious"}:
        raise ValueError("encounter_scenes.json must define every encounter outcome.")
    if not all(isinstance(value, str) for value in (*choices.values(), *outcomes.values())):
        raise ValueError("Encounter scene templates must be text.")
    return content


def get_room_lock(room_code: str) -> asyncio.Lock:
    if room_code not in _room_locks:
        _room_locks[room_code] = asyncio.Lock()
    return _room_locks[room_code]


def _has_live_interrupt_timer(room_code: str) -> bool:
    task = _interrupt_timeout_tasks.get(room_code)
    if task is None:
        return False
    if task.done():
        _interrupt_timeout_tasks.pop(room_code, None)
        return False
    return True


def _option_cost_labels(costs: dict[str, Any]) -> list[str]:
    labels = []
    stamina = int(costs.get("stamina", 0))
    if stamina:
        labels.append(f"Stamina: {stamina}")
    items = costs.get("items", [])
    if items:
        labels.append("Items: " + ", ".join(str(item) for item in items))
    noise = int(costs.get("noise", 0))
    if noise:
        labels.append(f"Noise: +{noise}")
    return labels or ["No cost"]


def _option_requirement_labels(requirements: dict[str, Any]) -> list[str]:
    labels = [f"Item: {item}" for item in requirements.get("items", [])]
    labels.extend(
        f"{stat.replace('_', ' ').title()}: at least {minimum}"
        for stat, minimum in sorted(requirements.get("stat_minimums", {}).items())
    )
    labels.extend(
        f"Location: {flag.replace('_', ' ')}"
        for flag in requirements.get("location_flags", [])
    )
    return labels or ["No requirements"]


def _location_for_pending(state: dict[str, Any], pending: dict[str, Any]) -> dict[str, Any]:
    world = state.get("world_state", {})
    locations = world.get("locations", []) if isinstance(world, dict) else []
    target = pending.get("target")
    resolved_target = (
        resolve_location_id(world, target)
        if isinstance(world, dict)
        else None
    )
    location_id = resolved_target or target
    if isinstance(locations, dict):
        location = locations.get(location_id)
        if isinstance(location, dict):
            return location
        return next(
            (
                item for item in locations.values()
                if isinstance(item, dict) and item.get("id") == location_id
            ),
            {},
        )
    if isinstance(locations, list):
        return next(
            (
                item for item in locations
                if isinstance(item, dict) and item.get("id") == location_id
            ),
            {},
        )
    return {}


def _time_band_for(time_value: Any) -> str:
    if not isinstance(time_value, str):
        return "unknown"
    try:
        hour_text, minute_text = time_value.split(":", maxsplit=1)
        minute_of_day = int(hour_text) * 60 + int(minute_text)
    except (ValueError, TypeError):
        return "unknown"
    for band_name, ranges in TIME_BANDS.items():
        if any(start <= minute_of_day <= end for start, end in ranges):
            return band_name
    return "unknown"


def _visible_risk_band(visible_state: dict[str, Any], key: str) -> tuple[str, str]:
    value = visible_state.get(key)
    if isinstance(value, str):
        normalized = value.casefold()
        if normalized in {"low", "medium", "high"}:
            return normalized, normalized.title()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value <= 2:
            return "low", "Low"
        if value <= 3:
            return "medium", "Moderate"
        return "high", "High"
    return "unknown", "Not observed"


def _doing_label(pending: dict[str, Any]) -> str:
    parameters = pending.get("parameters", {})
    policy = parameters.get("policy") if isinstance(parameters, dict) else None
    focus = policy.get("focus") if isinstance(policy, dict) else None
    if isinstance(focus, str) and focus.strip():
        return focus.strip()
    action_type = str(pending.get("actionType", "act")).replace("_", " ")
    gerunds = {
        "search": "searching",
        "scavenge": "scavenging",
        "gather": "gathering supplies",
        "travel": "traveling",
        "rest": "resting",
        "build": "building",
        "reinforce": "reinforcing your position",
        "ambient noise": "listening to nearby sounds",
    }
    return gerunds.get(action_type, action_type)


def _build_encounter_scene(
    state: dict[str, Any],
    pending: dict[str, Any],
) -> dict[str, Any]:
    location = _location_for_pending(state, pending)
    raw_name = location.get("name")
    location_name = raw_name if isinstance(raw_name, str) and raw_name else str(
        pending.get("target", "nearby")
    )
    raw_type = location.get("type")
    location_type = raw_type if isinstance(raw_type, str) and raw_type else "unknown"
    band = _time_band_for(pending.get("time"))
    visible_state = {}
    player_id = pending.get("playerId")
    location_id = location.get("id")
    world = state.get("world_state")
    if isinstance(world, dict) and isinstance(player_id, str):
        scoped_state = InformationLayer().get_visible_state(
            world,
            player_id=player_id,
        )
        scoped_location = scoped_state.get(location_id, {})
        if isinstance(scoped_location, dict):
            candidate_state = scoped_location.get("visibleState")
            if isinstance(candidate_state, dict):
                visible_state = candidate_state
    danger_band, danger_label = _visible_risk_band(
        visible_state,
        "dangerLevel",
    )
    noise_band, noise_label = _visible_risk_band(visible_state, "noise")
    source = "ambient" if pending.get("isAmbient") is True else "primary"
    content = _load_encounter_scenes()
    matching = []
    for candidate in content["scenes"]:
        selectors = {
            "source": source,
            "locationType": location_type,
            "timeBand": band,
            "dangerBand": danger_band,
            "noiseBand": noise_band,
        }
        if any(
            candidate[key] not in {"*", selectors[key]}
            for key in selectors
        ):
            continue
        specificity = sum(candidate[key] != "*" for key in selectors)
        matching.append((specificity, candidate))

    details: list[str] = []
    if matching:
        best_specificity = max(item[0] for item in matching)
        best_scenes = [
            item[1] for item in matching
            if item[0] == best_specificity
        ]
        digest = hashlib.sha256(
            (
                f"{pending.get('seed', 0)}:{pending.get('actionId', '')}:"
                f"{source}:{location_type}:{band}:{danger_band}:{noise_band}"
            ).encode("utf-8")
        ).hexdigest()
        selected = best_scenes[int(digest[:8], 16) % len(best_scenes)]
        headline = selected["headline"].replace("{location}", location_name)
        details = [
            line.replace("{location}", location_name)
            for line in selected["details"]
        ][:3]
    else:
        doing = _doing_label(pending)
        headline = f"An encounter interrupts you while you are {doing} at {location_name}."

    return {
        "headline": headline,
        "details": details,
        "where": {"name": location_name, "type": location_type},
        "doing": _doing_label(pending),
        "timeLabel": f"Day {pending.get('day', 1)}, {band}",
        "dangerLabel": danger_label,
        "noiseLabel": noise_label,
    }


def _build_interrupt_prompt(state: dict[str, Any], slot: int) -> dict[str, Any] | None:
    if not INTERRUPTS_ENABLED:
        return None
    paused = state.get("pausedRun")
    if not isinstance(paused, dict):
        return None
    player_id = f"player_{slot}"
    pending = [
        item
        for item in paused.get("pendingEncounters", [])
        if isinstance(item, dict) and item.get("playerId") == player_id
    ]
    if not pending:
        return None
    world = state.get("world_state", {})
    first_pending = pending[0]
    available_by_item = [
        {
            option["id"]: option
            for option in get_available_tactical_options(item, world)
        }
        for item in pending
    ]
    shared_ids = set(available_by_item[0])
    for available_ids in available_by_item[1:]:
        shared_ids.intersection_update(available_ids)
    previews = {
        item["id"]: item
        for item in preview_tactical_options(first_pending, world)
    }
    options = []
    for option_id, option in available_by_item[0].items():
        if option_id not in shared_ids:
            continue
        costs = option.get("costs", {})
        requirements = option.get("requirements", {})
        preview = previews.get(option["id"], {"effect": "neutral", "reasons": []})
        options.append({
            "id": option["id"],
            "label": option["label"],
            "costs": costs,
            "requirements": requirements,
            "costLabels": _option_cost_labels(costs),
            "requirementLabels": _option_requirement_labels(requirements),
            "preview": preview,
        })
    scene = _build_encounter_scene(state, first_pending)
    choices = state.get("interruptChoices", {})
    chosen_option = choices.get(str(slot)) if isinstance(choices, dict) else None
    return {
        "runId": paused.get("runId"),
        "version": int(paused.get("version", 1)),
        "day": int(paused.get("day", 1)),
        "slot": paused.get("slot"),
        "scene": scene,
        "sceneSummary": scene["headline"],
        "deadline": state.get("interruptDeadline"),
        "options": options,
        "alreadyChosen": isinstance(chosen_option, str),
        "optionId": chosen_option if isinstance(chosen_option, str) else None,
    }


CLIENT_ROOM_STATE_KEYS = {
    "chat",
    "interactions",
    "meta",
    "occupied",
    "pendingDecisions",
    "roundNumber",
    "strategicPeriodDays",
    "strategicPeriodOutcome",
}

CLIENT_WORLD_STATE_KEYS = {
    "activeEvents",
    "cityLayout",
    "currentDay",
    "currentSeason",
    "currentTime",
    "currentYear",
    "dayOfYear",
    "farms",
    "geography",
    "herds",
    "internalEvents",
    "locations",
    "players",
    "resources",
    "seed",
    "weather",
    "worldHistory",
}

PRIVATE_PLAYER_FIELDS = {
    "currentPolicy",
    "entities",
    "facts",
    "health",
    "hunger",
    "inventory",
    "log",
    "loyalty",
    "pendingDecisions",
    "pendingEvents",
    "philosophy",
    "plan",
    "planText",
    "recap",
    "resentment",
    "stamina",
    "statusEffects",
    "stress",
    "storySummary",
    "threads",
    "thirst",
    "trust",
    "trustRelationships",
}

PUBLIC_HISTORY_OPENING = (
    "The city has collapsed into a fractured survival zone."
)


def _client_player_stub(slot: int, alive: bool = True) -> dict[str, Any]:
    return {
        "facts": {"name": f"Survivor {slot}"},
        "status": "alive" if alive else "dead",
    }


def _history_ids(known_world: dict[str, Any], key: str) -> set[str]:
    records = known_world.get(key, [])
    if not isinstance(records, list):
        return set()
    return {
        str(item["id"])
        for item in records
        if isinstance(item, dict) and item.get("id") is not None
    }


def _event_player_ids(event: dict[str, Any]) -> set[str]:
    values = [event.get("playerId"), event.get("actorId")]
    actor_ids = event.get("actorIds")
    if isinstance(actor_ids, list):
        values.extend(actor_ids)
    return {str(value) for value in values if value is not None}


def _filter_world_history(
    history: Any,
    player_id: str | None,
    known_world: dict[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(history, list):
        return []
    known_ids = (
        _history_ids(known_world, "locations")
        | _history_ids(known_world, "settlements")
        | _history_ids(known_world, "factions")
    )
    visible = []
    for event in history:
        if not isinstance(event, dict):
            continue
        visibility = event.get("visibility", "internal")
        if (
            visibility == "public"
            or (
                visibility == "internal"
                and event.get("description") == PUBLIC_HISTORY_OPENING
            )
        ):
            visible.append(copy.deepcopy(event))
            continue
        if visibility == "private" and player_id is not None:
            attributed_players = _event_player_ids(event)
            if player_id in attributed_players:
                visible.append(copy.deepcopy(event))
            continue
        if visibility == "known":
            referenced_ids = {
                str(event[key])
                for key in ("locationId", "settlementId", "factionId")
                if event.get(key) is not None
            }
            if referenced_ids & known_ids:
                visible.append(copy.deepcopy(event))
    retained = visible[-50:]
    retained_ids = {
        str(event.get("eventId"))
        for event in retained
        if event.get("eventId") is not None
    }
    for event in retained:
        for relation in ("causes", "effects"):
            links = event.get(relation)
            if isinstance(links, list):
                event[relation] = [
                    link for link in links if str(link) in retained_ids
                ]
    return retained


def _redact_client_events(
    events: Any,
    player_id: str | None,
) -> list[dict[str, Any]]:
    if not isinstance(events, list):
        return []

    def redact(value: Any, *, is_owner: bool = False) -> Any:
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key in PRIVATE_PLAYER_FIELDS and not is_owner:
                    continue
                result[key] = redact(item, is_owner=is_owner)
            return result
        if isinstance(value, list):
            return [redact(item, is_owner=is_owner) for item in value]
        return copy.deepcopy(value)

    safe_events = []
    for event in events:
        if not isinstance(event, dict):
            continue
        actors = _event_player_ids(event)
        if actors and (player_id is None or not actors.issubset({player_id})):
            continue
        safe = redact(event, is_owner=bool(actors) and player_id in actors)
        safe.pop("characterId", None)
        safe.pop("cohortCharacterId", None)
        safe_events.append(safe)
    return safe_events


def build_client_state(state: dict, recipient_slot: int | None) -> dict:
    source_state = state if isinstance(state, dict) else {}
    player_id = (
        f"player_{recipient_slot}"
        if recipient_slot in VALID_PLAYERS
        else None
    )
    client_state = {
        key: copy.deepcopy(source_state[key])
        for key in CLIENT_ROOM_STATE_KEYS
        if key in source_state
    }
    if not isinstance(client_state.get("chat"), list):
        client_state["chat"] = []
    if not isinstance(client_state.get("interactions"), list):
        client_state["interactions"] = []
    client_state.setdefault("occupied", {str(slot): False for slot in VALID_PLAYERS})
    client_state.setdefault("roundNumber", 1)
    client_state.setdefault("strategicPeriodDays", STRATEGIC_PERIOD_DAYS)
    client_state["pendingDecisions"] = (
        {
            str(recipient_slot): copy.deepcopy(
                source_state.get("pendingDecisions", {}).get(str(recipient_slot))
            )
        }
        if player_id is not None
        and isinstance(source_state.get("pendingDecisions"), dict)
        and str(recipient_slot) in source_state["pendingDecisions"]
        else {}
    )
    client_state["interactions"] = [
        copy.deepcopy(item)
        for item in client_state["interactions"]
        if (
            isinstance(item, dict)
            and player_id is not None
            and str(item.get("actor")) == str(recipient_slot)
        )
    ]
    paused = source_state.get("pausedRun")
    if isinstance(paused, dict):
        server_time = datetime.now(timezone.utc).isoformat()
        client_state["worldPause"] = {
            "runId": paused.get("runId"),
            "version": int(paused.get("version", 1)),
            "day": int(paused.get("day", 1)),
            "slot": paused.get("slot"),
            "whoIsDeciding": sorted(_interrupted_slots(paused)),
            "deadline": source_state.get("interruptDeadline"),
            "serverTime": server_time,
        }
    else:
        client_state.pop("worldPause", None)
    world_source = source_state.get("world_state")
    world_source = world_source if isinstance(world_source, dict) else {}
    world = {
        key: copy.deepcopy(world_source[key])
        for key in CLIENT_WORLD_STATE_KEYS
        if key in world_source
    }
    for slot in VALID_PLAYERS:
        slot_key = str(slot)
        source_players = source_state.get("players")
        source_players = source_players if isinstance(source_players, dict) else {}
        raw_player = source_players.get(slot_key, {})
        raw_player = raw_player if isinstance(raw_player, dict) else {}
        source_world_players = world_source.get("players")
        source_world_players = (
            source_world_players
            if isinstance(source_world_players, list)
            else []
        )
        world_player = next(
            (
                item for item in source_world_players
                if isinstance(item, dict) and item.get("id") == f"player_{slot}"
            ),
            {},
        )
        if player_id == f"player_{slot}":
            own_player = copy.deepcopy(raw_player)
            facts = own_player.get("facts")
            if not isinstance(facts, dict):
                facts = {}
            own_player["facts"] = facts
            facts.setdefault("name", raw_player.get("displayName") or f"Survivor {slot}")
            facts.setdefault("location", "Unknown shelter")
            facts.setdefault("population", 1)
            facts.setdefault("survivalScore", 0)
            facts.setdefault("ethicsScore", 0)
            facts.setdefault("spawnLocationId", None)
            facts.setdefault("nearbyLocationIds", [])
            facts.setdefault("knownNearbyLocations", [])
            own_player.setdefault("threads", [])
            own_player.setdefault("log", [])
            own_player.setdefault("pendingEvents", [])
            own_player.setdefault("entities", {"companions": [], "possessions": []})
            own_player.setdefault("statusEffects", [])
            client_state.setdefault("players", {})[slot_key] = own_player
        else:
            client_state.setdefault("players", {})[slot_key] = _client_player_stub(
                slot,
                bool(world_player.get("alive", True)),
            )

    farms = world.get("farms")
    for farm in farms if isinstance(farms, list) else []:
        if isinstance(farm, dict):
            farm.pop("yield_credit", None)
    herds = world.get("herds")
    for herd in herds if isinstance(herds, list) else []:
        if isinstance(herd, dict):
            herd.pop("food_credit", None)
    city_layout = world.get("cityLayout")
    districts = city_layout.get("districts") if isinstance(city_layout, dict) else None
    if isinstance(districts, list):
        for district in districts:
            if isinstance(district, dict):
                district.pop("wild_recovery_credit", None)
    information_layer = InformationLayer()
    known_world = (
        information_layer.get_player_known_world(world_source, player_id=player_id)
        if player_id is not None
        else {"locations": [], "factions": [], "settlements": [], "rumors": [], "npcs": []}
    )
    known_settlement_ids = _history_ids(known_world, "settlements")
    safe_locations = []
    safe_locations_by_id: dict[str, dict[str, Any]] = {}
    visible_locations = (
        information_layer.get_visible_state(world_source, player_id=player_id)
        if player_id is not None
        else {}
    )
    known_location_ids = _history_ids(known_world, "locations")
    locations = world.get("locations")
    for raw_location in locations if isinstance(locations, list) else []:
        if not isinstance(raw_location, dict):
            continue
        location = raw_location
        location_id = str(location.get("id", ""))
        scoped = visible_locations.get(location.get("id"), {})
        location["knownInformation"] = copy.deepcopy(
            scoped.get("knownInformation", [])
        )
        location["visibleState"] = copy.deepcopy(
            scoped.get("visibleState", {"status": "unknown"})
        )
        location["discovered"] = location_id in known_location_ids
        safe_locations.append(location)
        safe_locations_by_id[location_id] = location
    world["locations"] = safe_locations
    known_world["locations"] = [
        copy.deepcopy(safe_locations_by_id[str(location.get("id"))])
        for location in known_world.get("locations", [])
        if isinstance(location, dict)
        and str(location.get("id")) in safe_locations_by_id
    ]
    world["worldHistory"] = _filter_world_history(
        world_source.get("worldHistory", []),
        player_id,
        known_world,
    )
    world["activeEvents"] = _redact_client_events(
        world_source.get("activeEvents", []),
        player_id,
    )
    world["internalEvents"] = [
        event
        for event in _redact_client_events(
            world_source.get("internalEvents", []),
            player_id,
        )
        if (
            event.get("type") != "settlement_unrest_event"
            or str(event.get("settlementId", "")) in known_settlement_ids
        )
    ]
    world["discoveredInformation"] = []
    world["rumors"] = copy.deepcopy(known_world.get("rumors", []))
    world["factions"] = copy.deepcopy(known_world.get("factions", []))
    world["settlements"] = copy.deepcopy(known_world.get("settlements", []))
    world["npcs"] = copy.deepcopy(known_world.get("npcs", []))
    world_players = []
    world_player_records = world_source.get("players")
    world_player_records = world_player_records if isinstance(world_player_records, list) else []
    for slot in VALID_PLAYERS:
        player_key = f"player_{slot}"
        player = next(
            (
                item for item in world_player_records
                if isinstance(item, dict) and item.get("id") == player_key
            ),
            None,
        )
        if player is None:
            if player_id != player_key:
                continue
            player = {
                "id": player_key,
                "name": f"Survivor {slot}",
                "location": "Unknown shelter",
                "alive": True,
                "statusEffects": [],
                "entities": {"companions": [], "possessions": []},
                "trustRelationships": {},
            }
        if player_id == player_key:
            world_players.append(copy.deepcopy(player))
        elif player_id is None:
            world_players.append({
                "id": player_key,
                "name": f"Survivor {slot}",
                "alive": player.get("alive", True),
            })
        else:
            world_players.append({
                "id": player_key,
                "name": player.get("name"),
                "location": player.get("location"),
                "alive": player.get("alive", True),
                "currentActivity": player.get("currentActivity", "observing"),
            })
    world["players"] = world_players
    world.pop("foodEconomyVersion", None)
    world.pop("relationships", None)
    world["playerKnownWorld"] = known_world
    client_state["world_state"] = world
    pending_interrupt = (
        _build_interrupt_prompt(source_state, recipient_slot)
        if player_id is not None and recipient_slot is not None
        else None
    )
    if pending_interrupt is not None:
        client_state["pendingInterrupt"] = pending_interrupt
    else:
        client_state.pop("pendingInterrupt", None)
    return client_state


async def broadcast_state(room_code: str, state: dict) -> None:
    await manager.broadcast_state(room_code, state, build_client_state)


def _callsign_for_player(room_seed: int, slot: int) -> str:
    digest = hashlib.sha256(f"callsign:{room_seed}:{slot}".encode("utf-8")).hexdigest()
    return SURVIVOR_CALLSIGNS[int(digest[:8], 16) % len(SURVIVOR_CALLSIGNS)]


_relationship_system = RelationshipSystem()

# Coarse mapping from a structured action's type to the relationship-engine
# event vocabulary (mission_risk / save / order / betray) so direct
# player-to-player interactions actually move trust/loyalty/fear/resentment.
_RELATIONSHIP_EVENT_BY_ACTION = {
    "attack": "betray",
    "send_mission": "mission_risk",
    "communicate": "save",
    "negotiate": "save",
    "trade": "save",
    "recruit": "save",
}

MENTION_RE = re.compile(r"player\s*#?\s*(\d+)", re.IGNORECASE)


def check_unknown_mention(text: str) -> str | None:
    """Non-blocking heads-up only — see game_data SHARED_RULES point 8.
    Mentioning an existing player never redirects the message; only a
    genuinely nonexistent number (4+) gets a note appended."""
    m = MENTION_RE.search(text)
    if not m:
        return None
    num = int(m.group(1))
    if num in VALID_PLAYERS:
        return None
    return f'There\'s no profile for "{m.group(0)}" in this world — only Player 1, 2, and 3 exist.'


def _resolved_target_slot(action: StructuredAction, explicit_target_slot: int | None) -> int | None:
    if explicit_target_slot in VALID_PLAYERS:
        return explicit_target_slot
    target_entity = action.parameters.get("targetEntity")
    if not isinstance(target_entity, dict):
        return None
    match = re.fullmatch(r"player_(\d+)", str(target_entity.get("owner")))
    if not match:
        return None
    target_slot = int(match.group(1))
    return target_slot if target_slot in VALID_PLAYERS else None


def _log_reply_parse_failure(raw_text: str, room_code: str | None, reason: str) -> None:
    append_debug_log(json.dumps({
        "event": "narration_payload_parse_failure",
        "room": room_code or "unknown",
        "reason": reason,
        "preview": raw_text[:300],
    }, ensure_ascii=False, separators=(",", ":")))


def parse_reply(raw_text: str, *, room_code: str | None = None):
    opening = re.search(r"```(?:json)?[ \t]*(?:\r?\n)?", raw_text, re.IGNORECASE)
    if opening:
        closing = re.search(
            r"(?m)^[ \t]*```[ \t]*$",
            raw_text[opening.end():],
        )
        narrative = raw_text[: opening.start()].strip()
        if closing is None:
            _log_reply_parse_failure(raw_text, room_code, "unclosed_fence")
            return narrative, None
        closing_start = opening.end() + closing.start()
        body = raw_text[opening.end():closing_start].strip()
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            _log_reply_parse_failure(raw_text, room_code, "invalid_fenced_json")
            return narrative, None
        return narrative, payload

    block_start = re.search(r"(?m)^[ \t]*\{", raw_text)
    if block_start is None:
        state_keys = (
            "actionId",
            "actionType",
            "actor",
            "facts_delta",
            "parameters",
            "storySummary",
            "target",
            "threads",
        )
        key_pattern = re.compile(
            r'\{\s*"(?:' + "|".join(re.escape(key) for key in state_keys) + r')"\s*:',
            re.IGNORECASE,
        )
        block_start = key_pattern.search(raw_text)
    if block_start:
        start = raw_text.find("{", block_start.start(), block_start.end())
        narrative = raw_text[:start].strip()
        try:
            payload, end = json.JSONDecoder().raw_decode(raw_text, start)
        except json.JSONDecodeError:
            _log_reply_parse_failure(raw_text, room_code, "unclosed_or_invalid_json")
            return narrative, None
        trailing = raw_text[end:].strip()
        if not trailing:
            return narrative, payload
        if narrative and isinstance(payload, dict):
            return narrative, payload

    return raw_text.strip(), None


# Numeric facts are true deltas (increments) per the SHARED_RULES schema —
# the AI is told to send 0 / 0.0 for anything unchanged, which only makes
# sense if these values get ADDED to the current fact, not used to replace
# it outright.
_SCORE_KEYS = {"survivalScore", "ethicsScore"}
_NARRATION_FACT_KEYS = {"survivalScore", "ethicsScore"}
_ENGINE_OWNED_FACT_KEYS = {"day", "population"}
_logged_unknown_fact_keys: set[str] = set()


def merge_state(room_state: dict, player_num: int, payload: dict | None):
    if not payload:
        return
    st = room_state["players"][str(player_num)]
    facts_delta = payload.get("facts_delta")
    if isinstance(facts_delta, dict):
        for key, value in facts_delta.items():
            if key in _ENGINE_OWNED_FACT_KEYS:
                continue
            if key not in _NARRATION_FACT_KEYS:
                key_name = (
                    "".join(character if character.isprintable() else " " for character in key)
                    if isinstance(key, str)
                    else type(key).__name__
                )
                key_name = " ".join(key_name.split())[:100]
                if key_name not in _logged_unknown_fact_keys:
                    _logged_unknown_fact_keys.add(key_name)
                    append_debug_log(json.dumps({
                        "event": "ignored_narration_fact_key",
                        "key": key_name,
                    }, separators=(",", ":"), ensure_ascii=False))
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                current = st["facts"].get(key, 0)
                updated = current + value
                if key in _SCORE_KEYS:
                    updated = max(0.0, min(10.0, updated))
                st["facts"][key] = updated
    threads = payload.get("threads")
    if isinstance(threads, list):
        world = room_state.get("world_state", {})
        faction_ids = {
            str(item.get("id"))
            for item in world.get("factions", [])
            if isinstance(item, dict) and item.get("id") is not None
        } if isinstance(world, dict) else set()
        settlement_ids = {
            str(item.get("id"))
            for item in world.get("settlements", [])
            if isinstance(item, dict) and item.get("id") is not None
        } if isinstance(world, dict) else set()
        npc_ids = set(world.get("npcs", {})) if isinstance(world, dict) and isinstance(world.get("npcs"), dict) else set()
        thread_list = st.setdefault("threads", [])
        if not isinstance(thread_list, list):
            thread_list = []
            st["threads"] = thread_list
        for update in threads:
            if not isinstance(update, dict) or not isinstance(update.get("id"), str):
                continue
            clean_update = copy.deepcopy(update)
            if "npcIds" in clean_update:
                values = clean_update["npcIds"]
                clean_update["npcIds"] = (
                    [item for item in values if isinstance(item, str) and item in npc_ids]
                    if isinstance(values, list)
                    else []
                )
            if "factionIds" in clean_update:
                values = clean_update["factionIds"]
                clean_update["factionIds"] = (
                    [item for item in values if isinstance(item, str) and item in faction_ids]
                    if isinstance(values, list)
                    else []
                )
            if "settlementId" in clean_update:
                settlement_id = clean_update["settlementId"]
                if not isinstance(settlement_id, str) or settlement_id not in settlement_ids:
                    clean_update.pop("settlementId")
            existing = next((t for t in thread_list if isinstance(t, dict) and t.get("id") == clean_update["id"]), None)
            if existing:
                existing.update(clean_update)
            else:
                thread_list.append(clean_update)
        st["threads"] = thread_list[-load_world_content().faction_rules.retention.player_threads:]
    characters_delta = payload.get("characters_delta")
    if isinstance(characters_delta, list):
        entities = st.setdefault("entities", {})
        if not isinstance(entities, dict):
            entities = {}
            st["entities"] = entities
        known_characters = entities.setdefault("knownCharacters", [])
        if not isinstance(known_characters, list):
            known_characters = []
            entities["knownCharacters"] = known_characters
        world = room_state.get("world_state", {})
        world_npcs = world.get("npcs", {}) if isinstance(world, dict) else {}
        for update in characters_delta:
            if not isinstance(update, dict):
                continue
            npc_id = update.get("npcId")
            if npc_id is not None:
                if not isinstance(npc_id, str) or not isinstance(world_npcs, dict) or npc_id not in world_npcs:
                    continue
                existing = next(
                    (
                        entry for entry in known_characters
                        if isinstance(entry, dict) and entry.get("npcId") == npc_id
                    ),
                    None,
                )
                reference = {
                    "npcId": npc_id,
                    "knownFacts": copy.deepcopy(
                        existing.get("knownFacts", {})
                        if isinstance(existing, dict)
                        and isinstance(existing.get("knownFacts"), dict)
                        else {}
                    ),
                    "relationship": copy.deepcopy(
                        existing.get("relationship", {})
                        if isinstance(existing, dict)
                        and isinstance(existing.get("relationship"), dict)
                        else {}
                    ),
                }
                known_facts = update.get("knownFacts")
                relationship = update.get("relationship")
                if isinstance(known_facts, dict):
                    reference["knownFacts"] = copy.deepcopy(known_facts)
                if isinstance(relationship, dict):
                    reference["relationship"] = copy.deepcopy(relationship)
                room_index = next(
                    (
                        index for index, entry in enumerate(known_characters)
                        if isinstance(entry, dict) and entry.get("npcId") == npc_id
                    ),
                    None,
                )
                if room_index is None:
                    known_characters.append(reference)
                else:
                    known_characters[room_index] = reference
                world_players = world.get("players", []) if isinstance(world, dict) else []
                world_player = next(
                    (
                        item for item in world_players
                        if isinstance(item, dict) and item.get("id") == f"player_{player_num}"
                    ),
                    None,
                )
                if isinstance(world_player, dict):
                    world_entities = world_player.setdefault("entities", {})
                    if not isinstance(world_entities, dict):
                        world_entities = {}
                        world_player["entities"] = world_entities
                    world_known_characters = world_entities.setdefault("knownCharacters", [])
                    if not isinstance(world_known_characters, list):
                        world_known_characters = []
                        world_entities["knownCharacters"] = world_known_characters
                    world_index = next(
                        (
                            index for index, entry in enumerate(world_known_characters)
                            if isinstance(entry, dict) and entry.get("npcId") == npc_id
                        ),
                        None,
                    )
                    if world_index is None:
                        world_known_characters.append(copy.deepcopy(reference))
                    else:
                        world_known_characters[world_index] = copy.deepcopy(reference)
                continue
            existing = next((entry for entry in known_characters if entry.get("id") == update.get("id")), None)
            if existing:
                existing.update(update)
            else:
                known_characters.append(update)
    recap_line = payload.get("recap_line")
    if recap_line:
        st["recap"].append(recap_line)
        st["recap"] = st["recap"][-10:]


def _normalize_location_ids(world_state: dict[str, Any], player_id: str = "player_1") -> str:
    visible_locations = InformationLayer().get_visible_state(world_state, player_id=player_id)
    location_ids = [
        item.get("id")
        for item in world_state.get("locations", [])
        if item.get("id")
        and (
            item.get("discovered") is True
            or visible_locations.get(item.get("id"), {}).get("knownInformation")
        )
    ]
    return ", ".join(location_ids) if location_ids else "(none)"


def _membership_actions_enabled(world_state: Any) -> bool:
    if not isinstance(world_state, dict):
        return False
    version = world_state.get("foodEconomyVersion")
    return type(version) is int and version >= 1


def _build_ai_action_parse_prompt(player_num: int, actor_id: str, room_state: dict, user_text: str, interaction_target: int | None = None) -> str:
    st = room_state["players"][str(player_num)]
    known_locations = _normalize_location_ids(room_state.get("world_state", {}), player_id=actor_id)
    open_threads = [t for t in st.get("threads", []) if t.get("status") != "resolved"]
    thread_block = "\n".join(
        f"- [{t['status']}] {t['id']}: {t['summary']}" for t in open_threads
    ) if open_threads else "(none currently open)"
    interaction_context = ""
    if interaction_target is not None:
        interaction_context = f"\nThe player is attempting to interact with Player {interaction_target}. Treat that as a meaningful social event."
    entity_lines = []
    for player in room_state.get("world_state", {}).get("players", []):
        if not isinstance(player, dict):
            continue
        entities = player.get("entities", {})
        if not isinstance(entities, dict):
            continue
        for entity_type in ("companions", "knownCharacters", "possessions"):
            names = [
                item.get("name") if isinstance(item, dict) else item
                for item in entities.get(entity_type, [])
            ]
            names = [name for name in names if isinstance(name, str)]
            if names:
                entity_lines.append(f"- {player.get('id')}: {entity_type}: {', '.join(names)}")
    entity_block = "\n".join(entity_lines) if entity_lines else "(none currently tracked)"
    status_effects = room_state["players"].get(str(player_num), {}).get("statusEffects", [])
    status_effects_block = "\n".join(
        f"- {effect.get('name', 'status effect')} (expires day {effect.get('expiresDay', '?')}; penalty: {effect.get('mechanicalEffect', {})})"
        for effect in status_effects
        if isinstance(effect, dict)
    ) if status_effects else "(none)"
    pending_events = room_state["players"].get(str(player_num), {}).get("pendingEvents", [])
    pending_events_block = "\n".join(
        f"- From Player {event.get('from')}: {event.get('summary')}"
        for event in pending_events
        if isinstance(event, dict) and event.get("summary")
    ) if pending_events else "(none)"

    world_state = room_state.get("world_state", {})
    membership_actions_enabled = _membership_actions_enabled(world_state)
    action_types = get_prompt_action_types(include_policy_only=True)
    membership_parameter_fields = ""
    membership_prompt_context = ""
    membership_instruction = ""
    action_scope_instruction = (
        "Tactical actions are internal simulation details and must not be "
        "returned as the player's action type."
    )
    target_instruction = "Use only the available location ids for the target."
    if membership_actions_enabled:
        action_types += "|join_settlement|leave_settlement"
        membership_parameter_fields = (
            ',\n        "offeredItems": [],\n        "roleTags": []'
        )
        known_world = InformationLayer().get_player_known_world(
            world_state,
            player_id=actor_id,
        )
        known_settlements = [
            {"id": item.get("id"), "name": item.get("name")}
            for item in known_world.get("settlements", [])
            if isinstance(item, dict)
            and item.get("id")
            and item.get("discoveryLevel") in {"met", "known"}
        ]
        membership_prompt_context = (
            f"Available known settlements: {known_settlements}.\n"
        )
        membership_instruction = (
            "For an explicit request to join or leave a known settlement, "
            "use join_settlement or leave_settlement directly; include optional "
            "offered item names in parameters.offeredItems. The engine decides "
            "acceptance; do not narrate or assume the result. Membership payloads "
            "do not need a policy or planFeatures.\n"
        )
        action_scope_instruction = (
            "Tactical actions are internal simulation details except the "
            "explicit join_settlement and leave_settlement requests described below."
        )
        target_instruction = (
            "For membership actions, target a known settlement by its listed id "
            "or name; otherwise use only the available location ids."
        )
    stance_options = "; ".join(
        f"{option.id}: {option.label}"
        for option in load_tactical_options().options
        if option.status == "live"
    )
    return f"""You are a structured-action parser for a zombie survival sandbox.
The current player is Player {player_num}.
Strategic cadence: one policy decision normally covers {STRATEGIC_PERIOD_DAYS} days (three weeks). Choose one policy category and state its concrete focus. {action_scope_instruction}
{membership_instruction}Player facts: day {st['facts'].get('day')}, location {st['facts'].get('location')}, population {st['facts'].get('population')}, survivalScore {st['facts'].get('survivalScore')}, ethicsScore {st['facts'].get('ethicsScore')}.
Available location ids: {known_locations}.
{membership_prompt_context}Tracked player entities:
{entity_block}
Active status effects:
{status_effects_block}
Pending events for this player:
{pending_events_block}
{render_world_rules()}
Open threads:\n{thread_block}.{interaction_context}

Player input:
{user_text}

Return exactly one fenced JSON code block and nothing else. The block must contain only valid JSON conforming to this schema:
```json
{{
  "actionId": "string",
    "actionType": "{action_types}",
  "actor": "{actor_id}",
  "target": "string",
    "feasibility": "grounded|partial|impossible",
    "strippedClaim": "optional; the impossible part, only when feasibility is partial",
    "groundedAction": {{
        "actionType": "policy category",
        "target": "string",
        "policy": {{ "focus": "grounded action only", "commitmentDays": {STRATEGIC_PERIOD_DAYS} }},
        "planFeatures": {{ "timing": "unspecified", "approach": "unspecified" }},
        "timeCost": 1,
        "resourceCost": {{}}
    }},
    "parameters": {{
        "targetEntity": null{membership_parameter_fields}
    }},
    "timeCost": 1,
    "resourceCost": {{ }},
    "policy": {{ "focus": "string", "commitmentDays": {STRATEGIC_PERIOD_DAYS}, "pivotalTiming": "immediate|culmination" }},
    "planFeatures": {{
    "targetLocationIds": [],
    "peopleMentioned": [],
    "itemsPlanned": [],
    "timing": "unspecified",
    "approach": "unspecified",
    "countermeasures": [],
    "hasFallback": false
  }},
  "encounterStance": {{ "options": [], "reason": "one short line" }}
}}
```
Optional encounterStance: Choose the options in priority order that best fit how the plan is written. Valid option ids and labels: {stance_options}.
Include `targetEntity` only when the action specifically names another player's companion or possession; otherwise omit it entirely or leave it `null`. Never emit an empty placeholder object for an action without an entity claim.
Use `policy.focus` to state the concrete priority or stance and `policy.commitmentDays` for the intended commitment length. Use `policy.pivotalTiming` as `immediate` when the focus describes an action happening right away, such as attacking or traveling immediately. Use `culmination` when the focus describes building toward an outcome over the commitment, such as gathering resources before founding a settlement. When ambiguous, use `culmination`. {target_instruction}
Use feasibility `grounded` for wholly plausible requests and `impossible` when the requested effect itself is impossible. Use `partial` only when the request contains both a plausible action and an impossible claim. For `partial`, `groundedAction` is REQUIRED and must contain only the plausible action, with a policy focus that excludes the impossible claim; set `strippedClaim` to that excluded claim. If no meaningful grounded action remains, use `impossible`.
For planFeatures: Facts only. List only what the player's text explicitly says; Do NOT judge or score the plan. Use [] / false / "unspecified" when something is not stated. targetLocationIds must come from the available location ids.
Do not include any explanation, narrative, or text before or after the fenced JSON block."""


def _resolve_payload_feasibility(
    payload: Any,
    player_text: str | None = None,
) -> str:
    if not isinstance(payload, dict):
        return "grounded"
    value = str(payload.get("feasibility", "grounded")).strip().casefold()
    if value in {"grounded", "partial", "impossible"}:
        return value
    evidence = " ".join(
        str(item)
        for item in (player_text, payload.get("strippedClaim"))
        if item
    )
    return "impossible" if load_world_rules().matches_impossible_claim(evidence) else "grounded"


def _sanitize_stripped_claim(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = "".join(
        character if character.isprintable() else " "
        for character in value
    )
    cleaned = " ".join(cleaned.replace("```", "").split())
    return cleaned[:MAX_STRIPPED_CLAIM_LENGTH].strip()


def _validate_encounter_stance(value: Any) -> dict[str, Any]:
    empty_stance = {"options": [], "reason": ""}
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("options"), list)
        or not isinstance(value.get("reason"), str)
    ):
        return empty_stance

    valid_ids = {
        option.id
        for option in load_tactical_options().options
        if option.status == "live"
    }
    options = []
    for candidate in value["options"]:
        if not isinstance(candidate, str):
            continue
        option_id = candidate.strip()
        if option_id in valid_ids and option_id not in options:
            options.append(option_id)
        if len(options) == 3:
            break
    reason = " ".join(value["reason"].replace("\r", " ").replace("\n", " ").split())
    return {"options": options, "reason": reason[:160].strip()}


def _impossible_action(payload: dict[str, Any]) -> StructuredAction:
    return StructuredAction(
        actionId=str(payload.get("actionId", "impossible-claim")),
        actionType="failed_attempt",
        actor=str(payload.get("actor", "")),
        target=str(payload.get("target", "")),
        parameters={
            "physicallyImpossible": True,
            "claimedActionType": str(payload.get("actionType", "unknown")),
        },
        timeCost=max(0, int(payload.get("timeCost", 1))),
    )


def _build_action_from_payload(
    payload: Any,
    *,
    player_text: str | None = None,
    allow_membership_actions: bool = False,
    expected_actor_id: str | None = None,
) -> tuple[StructuredAction | None, str | None]:
    if not isinstance(payload, dict):
        return None, "AI parse returned invalid JSON payload."
    try:
        feasibility = _resolve_payload_feasibility(payload, player_text)
        if feasibility == "impossible":
            return _impossible_action(payload), None
        if feasibility == "partial":
            grounded = payload.get("groundedAction")
            if not isinstance(grounded, dict):
                return _impossible_action(payload), None
            action_type_value = grounded.get("actionType")
            target_value = grounded.get("target")
            grounded_policy = grounded.get("policy")
            if (
                not isinstance(action_type_value, str)
                or action_type_value.strip().casefold() not in POLICY_ACTION_TYPES
                or not isinstance(target_value, str)
                or not target_value.strip()
                or not isinstance(grounded_policy, dict)
                or not isinstance(grounded_policy.get("focus"), str)
                or not grounded_policy["focus"].strip()
            ):
                return _impossible_action(payload), None
            action_payload = {
                **payload,
                "actionType": action_type_value,
                "target": target_value,
                "policy": grounded_policy,
                "parameters": grounded.get("parameters", {}),
                "planFeatures": grounded.get(
                    "planFeatures",
                    payload.get("planFeatures"),
                ),
                "timeCost": grounded.get("timeCost", payload.get("timeCost", 1)),
                "resourceCost": grounded.get(
                    "resourceCost",
                    payload.get("resourceCost", {}),
                ),
            }
        else:
            action_payload = payload

        action_type = str(action_payload["actionType"]).strip().casefold()
        membership_action_types = {"join_settlement", "leave_settlement"}
        if action_type in membership_action_types:
            if not allow_membership_actions:
                return None, "Player-facing actions must use a strategic policy category."
            target = action_payload.get("target")
            actor = action_payload.get("actor")
            action_id = action_payload.get("actionId")
            if not isinstance(target, str) or not isinstance(actor, str) or not isinstance(action_id, str):
                return None, "Membership actions require string actionId, actor, and target fields."
            if expected_actor_id is not None and actor != expected_actor_id:
                return None, "Membership action actor must match the current player."
            definition = get_live_actions().get(action_type)
            if definition is None:
                return None, f"Membership action {action_type!r} is not registered as live."
            raw_parameters = action_payload.get("parameters", {})
            if not isinstance(raw_parameters, dict):
                raw_parameters = {}
            parameters: dict[str, Any] = {}
            if action_type == "join_settlement":
                offered = raw_parameters.get(
                    "offeredItems",
                    raw_parameters.get("offered_items", []),
                )
                role_tags = raw_parameters.get(
                    "roleTags",
                    raw_parameters.get("role_tags", []),
                )
                if not isinstance(offered, list) or any(
                    not isinstance(item, str) or not item.strip()
                    for item in offered
                ):
                    return None, "offeredItems must be a list of non-empty item names."
                if not isinstance(role_tags, list) or any(
                    not isinstance(tag, str) or not tag.strip()
                    for tag in role_tags
                ):
                    return None, "roleTags must be a list of non-empty strings."
                parameters = {
                    "offeredItems": [item.strip() for item in offered],
                    "roleTags": [tag.strip() for tag in role_tags],
                }
            return (
                StructuredAction(
                    actionId=action_id,
                    actionType=action_type,
                    actor=actor,
                    target=target,
                    parameters=parameters,
                    timeCost=definition.time_cost,
                    resourceCost={},
                ),
                None,
            )
        if action_type not in POLICY_ACTION_TYPES:
            return None, "Player-facing actions must use a strategic policy category."
        parameters = action_payload.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {}
        parameters = {
            key: value
            for key, value in parameters.items()
            if key not in {
                "seed",
                "planQuality",
                "planFeatures",
                "physicallyImpossible",
                "strippedClaim",
                "claimedActionType",
            }
        }
        raw_policy = action_payload.get("policy")
        if not isinstance(raw_policy, dict):
            raw_policy = parameters.get("policy")
        policy = dict(raw_policy) if isinstance(raw_policy, dict) else {}
        policy.pop("planFeatures", None)
        policy.pop("strippedClaim", None)
        policy.pop("_partialFeasibility", None)
        policy.pop("encounterStance", None)
        if feasibility == "partial":
            stripped_claim = _sanitize_stripped_claim(payload.get("strippedClaim"))
            policy["_partialFeasibility"] = True
            if stripped_claim:
                policy["strippedClaim"] = stripped_claim
        plan_features = PlanFeatures.from_untrusted(action_payload.get("planFeatures"))
        if plan_features is not None:
            policy["planFeatures"] = plan_features.to_dict()
        encounter_stance = _validate_encounter_stance(
            payload.get("encounterStance")
        )
        if encounter_stance["options"] or encounter_stance["reason"]:
            if not INTERRUPTS_ENABLED:
                policy["encounterStance"] = copy.deepcopy(encounter_stance)
            parameters["encounterStance"] = copy.deepcopy(encounter_stance)
        if policy or plan_features is not None:
            parameters["policy"] = policy
        return (
            StructuredAction(
                actionId=str(payload["actionId"]),
                actionType=action_type,
                actor=str(payload["actor"]),
                target=str(action_payload["target"]),
                parameters=parameters,
                timeCost=int(action_payload.get("timeCost", 1)),
                resourceCost={k: int(v) for k, v in (action_payload.get("resourceCost") or {}).items()},
            ),
            None,
        )
    except Exception as exc:
        return None, f"AI parse failed to build action: {exc}"


def _extract_json_object(raw_text: str) -> Any:
    if not raw_text:
        return None

    fenced_blocks = re.findall(r"```(?:json|JSON)?\s*([\s\S]*?)```", raw_text)
    for block in fenced_blocks:
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue

    starts = [pos for pos, char in enumerate(raw_text) if char == "{"]
    for start in starts:
        stack = 0
        in_string = False
        escape = False
        for index, char in enumerate(raw_text[start:], start):
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                stack += 1
            elif char == "}":
                stack -= 1
                if stack == 0:
                    candidate = raw_text[start:index + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    return None


def _parse_json_payload(raw_text: str, *, room_code: str | None = None) -> Any:
    narrative, payload = parse_reply(raw_text, room_code=room_code)
    if payload is not None:
        return payload
    if narrative != raw_text.strip():
        return None
    payload = _extract_json_object(raw_text)
    if payload is not None:
        return payload
    try:
        return json.loads(raw_text.strip())
    except json.JSONDecodeError:
        pass

    try:
        return ast.literal_eval(raw_text.strip())
    except Exception:
        pass

    try:
        cleaned = raw_text.strip()
        cleaned = re.sub(r"```(?:json|JSON)?", "", cleaned)
        cleaned = cleaned.replace("\n", " ").replace("'", '"')
        return json.loads(cleaned)
    except Exception:
        return None


async def _parse_action_with_llm(
        player_num: int,
        actor_id: str,
        room_state: dict[str, Any],
        user_text: str,
        interaction_target: int | None = None,
        room_code: str | None = None,
) -> tuple[StructuredAction | None, str | None, str | None, str, str | None]:
        prompt = _build_ai_action_parse_prompt(
            player_num,
            actor_id,
            room_state,
            user_text,
            interaction_target=interaction_target,
        )
        try:
            call_options = {"purpose": "parse"}
            if room_code is not None:
                call_options["room_code"] = room_code
            raw_response = await call_narrator(prompt, "", **call_options)
        except NarratorError as error:
            return (
                None,
                str(error),
                None,
                "grounded",
                None,
            )
        payload = _parse_json_payload(raw_response, room_code=room_code)
        feasibility = _resolve_payload_feasibility(payload, user_text)
        action, parse_error = _build_action_from_payload(
            payload,
            player_text=user_text,
            allow_membership_actions=_membership_actions_enabled(
                room_state.get("world_state")
            ),
            expected_actor_id=actor_id,
        )
        if feasibility == "partial" and action is not None and action.actionType == "failed_attempt":
            feasibility = "impossible"
        return action, parse_error, raw_response, feasibility, None


def _narration_world_events(events: Any) -> list[dict[str, Any]]:
    if not isinstance(events, list):
        return []
    from characters_content import load_characters_content

    maximum = load_characters_content().projection.narration_max_length
    result = []
    for event in events:
        if not isinstance(event, dict):
            continue
        projected = {
            key: value
            for key, value in event.items()
            if key not in {
                "characterId",
                "cohortCharacterId",
                "characterName",
                "characterRole",
                "cohortCharacterName",
                "cohortCharacterRole",
            }
        }
        references = []
        for name_key, role_key in (
            ("characterName", "characterRole"),
            ("cohortCharacterName", "cohortCharacterRole"),
        ):
            name = event.get(name_key)
            role = event.get(role_key)
            if isinstance(name, str) and isinstance(role, str):
                references.append(f"{role} {name}")
        included = []
        for reference in references:
            candidate = "; ".join([*included, reference])
            if len(candidate) > maximum:
                break
            included.append(reference)
        if included:
            projected["namedCharacters"] = "; ".join(included)
        result.append(projected)
    return result


def _unrest_event_narration_line(event: dict[str, Any]) -> str | None:
    from characters_content import load_characters_content

    label = event.get("label")
    if not isinstance(label, str):
        return None
    maximum = load_characters_content().projection.narration_max_length
    prefix = f"{label}: "
    references = []
    for name_key, role_key in (
        ("characterName", "characterRole"),
        ("cohortCharacterName", "cohortCharacterRole"),
    ):
        name = event.get(name_key)
        role = event.get(role_key)
        if isinstance(name, str) and isinstance(role, str):
            references.append(f"{role} {name}")
    included = []
    for reference in references:
        candidate = prefix + "; ".join([*included, reference])
        if len(candidate) > maximum:
            break
        included.append(reference)
    if not included:
        return None
    return prefix + "; ".join(included)


def _build_ai_narration_prompt(
    player_num: int,
    room_state: dict,
    action: StructuredAction,
    result: Any,
    user_text: str,
    interaction_target: int | None = None,
    *,
    resolved_context: str | None = None,
) -> str:
    base_prompt = build_system_prompt(player_num, room_state, interaction_target=interaction_target)
    actor_id = f"player_{player_num}"
    known_world = InformationLayer().get_player_known_world(
        room_state.get("world_state", {}),
        player_id=actor_id,
    )
    faction_lines = [
        f"- {item.get('name', item['id'])} [{item['id']}] ({item['discoveryLevel']})"
        for item in known_world["factions"]
        if isinstance(item, dict) and item.get("id") and item.get("discoveryLevel")
    ]
    settlement_lines = []
    for item in known_world["settlements"]:
        if not isinstance(item, dict) or not item.get("id") or not item.get("discoveryLevel"):
            continue
        details = [str(item["discoveryLevel"])]
        if isinstance(item.get("status"), str):
            details.append(f"status: {item['status']}")
        settlement_lines.append(
            f"- {item.get('name', item['id'])} [{item['id']}] ({'; '.join(details)})"
        )
        if isinstance(item.get("cohortSummaryLine"), str):
            settlement_lines.append(f"  {item['cohortSummaryLine']}")
        if isinstance(item.get("cohortGrievanceSummaryLine"), str):
            settlement_lines.append(f"  {item['cohortGrievanceSummaryLine']}")
        if isinstance(item.get("characterSummaryLine"), str):
            settlement_lines.append(f"  {item['characterSummaryLine']}")
        unrest_events = item.get("unrestEvents", [])
        if isinstance(unrest_events, list):
            settlement_lines.extend(
                f"  {_unrest_event_narration_line(event)}"
                for event in unrest_events
                if isinstance(event, dict)
                and _unrest_event_narration_line(event) is not None
            )
    npc_lines = [
        f"- {item['name']} [{item['id']}] (role: {item['role']}; status: {item['status']})"
        for item in known_world["npcs"]
    ]
    world_knowledge_block = "\n".join([
        "WORLD STATE YOU KNOW",
        "Factions:",
        *(faction_lines or ["(none discovered)"]),
        "Settlements:",
        *(settlement_lines or ["(none discovered)"]),
        "World NPCs you have met:",
        *(npc_lines or ["(none)"]),
        "Reuse these entity ids exactly. Do not contradict a listed status. Never kill, move, or re-stat a world NPC; only simulation engine events can change a world NPC.",
    ])
    action_parameters = {k: v for k, v in action.parameters.items() if v}
    action_parameters.pop("encounterStance", None)
    action_policy = action_parameters.get("policy")
    stripped_claim = ""
    is_partial = False
    if isinstance(action_policy, dict):
        action_policy = dict(action_policy)
        action_policy.pop("encounterStance", None)
        is_partial = action_policy.pop("_partialFeasibility", False) is True
        stripped_claim = _sanitize_stripped_claim(action_policy.pop("strippedClaim", ""))
        if action_policy:
            action_parameters["policy"] = action_policy
        else:
            action_parameters.pop("policy", None)
    action_params_text = "" if not action_parameters else f"Parameters: {action_parameters}\n"
    result_lines = [
        f"timeConsumed: {result.timeConsumed}",
        f"resourceChanges: {result.resourceChanges}",
        f"playerStatusChanges: {result.playerStatusChanges}",
        f"locationChanges: {result.locationChanges}",
        f"encounterOccurred: {result.encounterOccurred}",
        f"encounterDetails: {result.encounterDetails}",
        f"rejected: {result.rejected}",
        f"rejectionReason: {result.rejectionReason}",
        f"physicallyImpossible: {result.physicallyImpossible}",
        f"impossibleReason: {result.impossibleReason}",
        f"outcomeTier: {getattr(result, 'outcomeTier', 'success')}",
        f"socialOutcome: {getattr(result, 'socialOutcome', {})}",
        f"informationDiscovered: {result.informationDiscovered}",
        f"worldEventsTriggered: {_narration_world_events(result.worldEventsTriggered)}",
    ]
    plan_reasons = getattr(result, "planReasons", [])
    if plan_reasons:
        result_lines.append(
            "planFactors: "
            + "; ".join(
                f"{reason['effect']}: {reason['explanation']}"
                for reason in plan_reasons
            )
        )
    encounter_outcome = getattr(result, "encounterOutcome", None)
    if isinstance(encounter_outcome, dict):
        outcome_reasons = encounter_outcome.get("reasons", [])
        result_lines.append(
            f"encounterOutcome: {encounter_outcome.get('outcome', 'resolved')}"
        )
        tactical_option = encounter_outcome.get("tacticalOption")
        if isinstance(tactical_option, dict) and isinstance(tactical_option.get("id"), str):
            result_lines.append(
                f"chosenTacticalOption: {tactical_option['id']}"
            )
        if outcome_reasons:
            result_lines.append(
                "encounterFactors: "
                + "; ".join(
                    f"{reason['effect']}: {reason['explanation']}"
                    for reason in outcome_reasons
                )
            )
    result_summary = "\n".join(result_lines)
    prompt_lines = []
    if is_partial:
        claim_text = stripped_claim or "the claimed effect"
        prompt_lines.append(
            f"PARTIAL FEASIBILITY: The claimed effect was NOT possible: {claim_text}. "
            "Nothing supernatural happens. Narrate only the grounded action and its "
            "simulation outcome; do not narrate or apply the stripped claim."
        )
    if result.physicallyImpossible:
        prompt_lines.append(
            "THIS ACTION WAS REJECTED AS PHYSICALLY IMPOSSIBLE. You MUST narrate it "
            "failing to produce the claimed effect — the character attempts it and "
            "nothing supernatural happens. Do NOT narrate the claimed effect as "
            "succeeding, regardless of what the player wrote."
        )
    else:
        prompt_lines.append(
            f"This action's outcome tier is {getattr(result, 'outcomeTier', 'success')}. "
            "Narrate a believable outcome at that tier: critical_success = clear win, "
            "success = solid success, partial_success = mixed result with notable trade-offs, "
            "failure = clear setback, critical_failure = severe loss or collapse."
        )
        prompt_lines.append(
            "When planFactors are present, let the story reflect why the plan helped "
            "or hurt without quoting numbers."
        )
        if isinstance(encounter_outcome, dict):
            prompt_lines.append(
                "The encounterOutcome and encounterFactors are settled by the simulation. "
                "Narrate that outcome and why the factors helped or hurt without quoting numbers."
            )
            if isinstance(encounter_outcome.get("tacticalOption"), dict):
                prompt_lines.append(
                    "The listed chosenTacticalOption is the player's selected response; "
                    "reflect it in the scene without changing its engine-resolved effects."
                )
        if action.actionType in SimulationEngine.POLICY_ACTIONS:
            policy = action.parameters.get("policy", {})
            commitment_days = policy.get("commitmentDays", STRATEGIC_PERIOD_DAYS) if isinstance(policy, dict) else STRATEGIC_PERIOD_DAYS
            prompt_lines.append(
                f"This is a strategic policy commitment covering {commitment_days} days. "
                "Write at period scale: summarize the consequential developments and trade-offs "
                "across the commitment, not a single day's scene. The Outcome beat must state "
                "the period-level result and its concrete cost or benefit."
            )
            prior_period = room_state.get("strategicPeriodOutcome", {})
            if prior_period:
                prompt_lines.append(
                    "Prior strategic-period result and accumulated developments are settled context: "
                    f"{ {k: prior_period[k] for k in ('periodDays', 'daysResolved') if k in prior_period} }. Do not contradict them."
                )
                daily_outcomes = prior_period.get("dailyOutcomes", [])
                period_encounters = [
                    item
                    for item in daily_outcomes
                    if isinstance(item, dict)
                    and isinstance(item.get("encounterOutcome"), dict)
                ] if isinstance(daily_outcomes, list) else []
                if period_encounters:
                    encounter_lines = []
                    for item in period_encounters:
                        settled = item["encounterOutcome"]
                        reasons = settled.get("reasons", [])
                        reason_text = "; ".join(
                            f"{'helps' if reason.get('effect') == 'helps' else 'hurts'}: "
                            f"{reason.get('explanation')}"
                            for reason in reasons
                            if isinstance(reason, dict) and reason.get("explanation")
                        )
                        encounter_lines.append(
                            f"day {item.get('day')}: {settled.get('outcome')}"
                            + (f" ({reason_text})" if reason_text else "")
                        )
                    result_lines.append("encounterOutcomes: " + " | ".join(encounter_lines))
                    result_summary = "\n".join(result_lines)
                    prompt_lines.append(
                        "These encounter outcomes and factors are settled; let the story "
                        "reflect their consequences without quoting numbers."
                    )
        social_outcome = getattr(result, 'socialOutcome', None) or {}
        if social_outcome.get("reaction"):
            prompt_lines.append(
                "This social interaction has already been resolved by the simulation: "
                f"target={social_outcome.get('targetId')}, reaction={social_outcome.get('reaction')}, "
                f"threshold={social_outcome.get('threshold')}, roll={social_outcome.get('roll')}. "
                "Narrate the settled reaction, do not re-decide it."
            )
    prompt_block = "\n".join(prompt_lines)
    resolved_context_block = (
        "\nSETTLED ROUND RESULTS (engine facts; narrate these outcomes without changing them):\n"
        + resolved_context[:1200]
        if resolved_context
        else ""
    )

    return f"""{base_prompt}

{world_knowledge_block}

PLAYER INPUT:
{user_text}

STRUCTURED ACTION:
actionId: {action.actionId}\nactionType: {action.actionType}\nactor: {action.actor}\ntarget: {action.target}\n{action_params_text}timeCost: {action.timeCost}\nresourceCost: {action.resourceCost}

SIMULATION RESULT:
{result_summary}

{prompt_block}

{resolved_context_block}

Write the narrative first, then output exactly one fenced json block in the schema already described in the system prompt. Do not invent additional state changes beyond what the simulation result describes."""


# ---------------------------------------------------------------------------
# REST: creating / checking rooms
# ---------------------------------------------------------------------------

@app.post("/api/rooms")
def api_create_room():
    code, state = create_room()
    return {"code": code, "state": build_client_state(state, None)}


class SaveRoomRequest(BaseModel):
    state: dict
    saved_by_slot: int | None = None


@app.post("/api/rooms/{code}/save", include_in_schema=False)
async def api_save_room(code: str, payload: SaveRoomRequest):
    room_code = code.upper()
    if not room_exists(room_code):
        raise HTTPException(404, "Room not found")

    state = normalize_room_state(payload.state)
    state.setdefault("meta", {})
    state["meta"].update({
        "saved": True,
        "save_count": int(state.get("meta", {}).get("save_count", 0)) + 1,
        "saved_by_slot": payload.saved_by_slot,
        "saved_at": state.get("meta", {}).get("saved_at") or "saved",
    })
    await save_room(room_code, state)
    return {
        "code": room_code,
        "saved": True,
        "state": build_client_state(state, None),
    }


@app.get("/api/rooms/{code}/load", include_in_schema=False)
def api_load_room(code: str):
    room_code = code.upper()
    state = get_room(room_code)
    if state is None:
        raise HTTPException(404, "Room not found")
    return {
        "code": room_code,
        "saved": bool(state.get("meta", {}).get("saved", False)),
        "state": build_client_state(state, None),
    }


# ---------------------------------------------------------------------------
# WebSocket: live gameplay + chat
# ---------------------------------------------------------------------------

@app.websocket("/ws/{room_code}")
async def room_ws(websocket: WebSocket, room_code: str):
    room_code = room_code.upper()
    if not room_exists(room_code):
        await websocket.close(code=4404)
        return

    await manager.connect(room_code, websocket)
    try:
        state = get_room(room_code)
        await websocket.send_json({"type": "state", "state": build_client_state(state, manager.slot_for(room_code, websocket))})

        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")

            if mtype == "claim_slot":
                await handle_claim_slot(room_code, websocket, msg)
            elif mtype == "chat":
                await handle_chat(room_code, websocket, msg)
            elif mtype == "decision":
                await handle_decision(room_code, websocket, msg)
            elif mtype == "interrupt_choice":
                await handle_interrupt_choice(room_code, websocket, msg)
            else:
                await websocket.send_json({"type": "error", "message": f"Unknown message type: {mtype}"})

    except WebSocketDisconnect:
        pass
    finally:
        slot = manager.slot_for(room_code, websocket)
        manager.disconnect(room_code, websocket)
        if slot is not None:
            # Free the slot so a reconnect (or someone else) can take it.
            async with get_room_lock(room_code):
                state = get_room(room_code)
                if state:
                    state["occupied"][str(slot)] = False
                    state.setdefault("pendingDecisions", {}).pop(str(slot), None)
                    await save_room(room_code, state)
                    await broadcast_state(room_code, state)


def _round_stats_snapshot(state: dict[str, Any], slot: int) -> dict[str, Any]:
    world = state.get("world_state", {})
    player = next(
                    (
                        candidate
                        for candidate in world.get("players", [])
                        if isinstance(candidate, dict)
                        and candidate.get("id") == f"player_{slot}"
                    ),
                    {},
    ) if isinstance(world, dict) else {}
    inventory = player.get("inventory", [])
    if isinstance(inventory, dict):
                    inventory_counts = {
                        str(name): int(count)
                        for name, count in inventory.items()
                        if isinstance(count, int) and not isinstance(count, bool)
                    }
    elif isinstance(inventory, list):
                    inventory_counts: dict[str, int] = {}
                    for item in inventory:
                        if isinstance(item, str):
                            inventory_counts[item] = inventory_counts.get(item, 0) + 1
                        elif isinstance(item, dict) and isinstance(item.get("name"), str):
                            name = item["name"]
                            inventory_counts[name] = inventory_counts.get(name, 0) + 1
    else:
                    inventory_counts = {}
    resources = world.get("resources", {}) if isinstance(world, dict) else {}
    return {
                    "health": player.get("health"),
                    "stress": player.get("stress"),
                    "inventory": inventory_counts,
                    "resources": copy.deepcopy(resources) if isinstance(resources, dict) else {},
    }


def _round_stat_change_lines(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    lines = []
    for stat in ("health", "stress"):
                    if before.get(stat) != after.get(stat):
                        lines.append(f"{stat.capitalize()}: {before.get(stat)} to {after.get(stat)}.")
    for field_name, label in (("resources", "Resources"), ("inventory", "Inventory")):
                    old_values = before.get(field_name, {})
                    new_values = after.get(field_name, {})
                    changes = []
                    for name in sorted(set(old_values) | set(new_values)):
                        old_value = old_values.get(name, 0)
                        new_value = new_values.get(name, 0)
                        if old_value != new_value:
                            changes.append(f"{name} {old_value} to {new_value}")
                    if changes:
                        lines.append(f"{label}: {', '.join(changes)}.")
    return lines


def _round_encounter_line(
    record: dict[str, Any],
    stance: dict[str, Any],
    tick: WorldTick,
) -> str:
    labels = {
        option.id: option.label
        for option in load_tactical_options().options
        if option.status == "live"
    }
    options = stance.get("options", [])
    planned = " > ".join(labels.get(option_id, option_id) for option_id in options)
    if not planned:
        planned = labels.get(get_default_tactical_option_id(), "Hold")
    outcome_record = record.get("encounterOutcome")
    outcome_record = outcome_record if isinstance(outcome_record, dict) else {}
    outcome = outcome_record.get("outcome", "skipped")
    chosen = record.get("chosenOption")
    if not isinstance(chosen, str):
        tactic = outcome_record.get("tacticalOption")
        chosen = tactic.get("id") if isinstance(tactic, dict) else None
    used = labels.get(chosen, chosen or labels.get("hold", "Hold"))
    slot_name = record.get("timeSlot")
    if not isinstance(slot_name, str):
        slot_name = tick.slot_name_for_time(str(record.get("time", "00:00")))
    day = record.get("day", "?")
    reason = stance.get("reason", "")
    reason_text = f"; reason: {reason}" if reason else ""
    return (
        f"Encounter, day {day} {slot_name}: planned {planned}{reason_text}; "
        f"used {used}; outcome {outcome}."
    )


def _round_entry_id(room_code: str, round_number: int, slot: int) -> str:
    digest = hashlib.sha256(
        f"{room_code}:{round_number}:{slot}".encode("utf-8")
    ).hexdigest()
    return f"round-{round_number}-player-{slot}-{digest[:12]}"


async def _prepare_round_plan(
    room_code: str,
    slot: int,
    decision: dict[str, Any],
    snapshot: dict[str, Any],
) -> dict[str, Any] | None:
    slot_key = str(slot)
    player_snapshot = snapshot.get("players", {}).get(slot_key)
    if not isinstance(player_snapshot, dict):
        return None
    text_value = decision.get("text", "wait and observe")
    text = text_value.strip() if isinstance(text_value, str) else ""
    if not text:
        return None
    player_text_value = decision.get("original_text", text)
    player_text = player_text_value if isinstance(player_text_value, str) else text
    target_slot = decision.get("target")
    websocket = manager.connection_for_slot(room_code, slot)
    if target_slot is not None and target_slot not in VALID_PLAYERS:
        if websocket is not None:
            await websocket.send_json({"type": "error", "message": "Invalid target player."})
        return None
    if target_slot == slot:
        if websocket is not None:
            await websocket.send_json({"type": "error", "message": "You cannot interact with yourself."})
        return None

    snapshot_world = WorldState.from_room_state(snapshot)
    actor_id = f"player_{slot}"
    parse_error = None
    raw_parse_response = None
    exception_raw_response = None
    parse_feasibility = "grounded"
    stage_timings = {"parse": 0.0, "engine": 0.0, "narration": 0.0, "summary": 0.0}
    request_counts: dict[str, int] = {}
    with track_request_counts() as tracked_counts:
        parse_started = time.perf_counter()
        if text.casefold() == "wait and observe":
            action = StructuredAction(
                actionId=f"wait-and-observe-{slot}-{snapshot.get('roundNumber', 1)}",
                actionType="resource_policy",
                actor=actor_id,
                target="settlement",
                parameters={
                    "policy": {
                        "focus": "conservation and observation",
                        "commitmentDays": STRATEGIC_PERIOD_DAYS,
                        "startDay": snapshot_world.currentDay,
                        "encounterStance": {"options": [], "reason": ""},
                    },
                    "encounterStance": {"options": [], "reason": ""},
                },
            )
        else:
            (
                action,
                parse_error,
                raw_parse_response,
                parse_feasibility,
                exception_raw_response,
            ) = await _parse_action_with_llm(
                slot,
                actor_id,
                snapshot,
                text,
                interaction_target=target_slot,
                room_code=room_code,
            )
        stage_timings["parse"] = round(
            (time.perf_counter() - parse_started) * 1000,
            3,
        )

        fallback_used = False
        fallback_reason = None
        if action is None:
            stance = {"options": [], "reason": ""}
            action = StructuredAction(
                actionId=f"policy-fallback-{slot}-{snapshot.get('roundNumber', 1)}",
                actionType="resource_policy",
                actor=actor_id,
                target="settlement",
                parameters={
                    "policy": {
                        "focus": text,
                        "commitmentDays": STRATEGIC_PERIOD_DAYS,
                        "startDay": snapshot_world.currentDay,
                        "encounterStance": copy.deepcopy(stance),
                    },
                    "encounterStance": stance,
                },
            )
            fallback_used = True
            fallback_reason = parse_error or "AI parse did not produce a usable action."

        action.parameters.setdefault(
            "encounterStance",
            {"options": [], "reason": ""},
        )
        action_policy = action.parameters.get("policy")
        if isinstance(action_policy, dict) and not INTERRUPTS_ENABLED:
            action_policy["encounterStance"] = copy.deepcopy(
                action.parameters["encounterStance"]
            )
        if exception_raw_response:
            append_debug_log(json.dumps({
                        "event": "player_command_parse_error",
                        "room": room_code,
                        "slot": slot,
                        "provider_response": exception_raw_response,
                    }, ensure_ascii=False, separators=(",", ":")))
        _log_player_command_parse(
            room_code,
            slot,
            player_text,
            raw_parse_response,
            action,
            fallback_used,
            fallback_reason,
            feasibility=parse_feasibility,
        )

        next_turn = int(player_snapshot.get("turnCount", 0)) + 1
        summary_text = None
        summary_started = time.perf_counter()
        if next_turn % 10 == 0 and player_snapshot.get("recap"):
            summary_prompt = build_story_summary_prompt(
                slot,
                player_snapshot.get("storySummary", ""),
                player_snapshot["recap"][:-6] or player_snapshot["recap"],
            )
            try:
                candidate_summary = await call_narrator(
                    summary_prompt,
                    "",
                    purpose="summary",
                    room_code=room_code,
                )
                if candidate_summary:
                    summary_text = candidate_summary.strip()
            except NarratorError as exc:
                append_debug_log(json.dumps({
                            "event": "story_summary_error",
                            "room": room_code,
                            "slot": slot,
                            "kind": exc.kind,
                            "status_code": exc.status_code,
                        }, separators=(",", ":")))
        stage_timings["summary"] = round(
            (time.perf_counter() - summary_started) * 1000,
            3,
        )
        request_counts = dict(tracked_counts)

    return {
        "slot": slot,
        "text": text,
        "player_text": player_text,
        "target_slot": target_slot,
        "action": action,
        "summary_text": summary_text,
        "fallback_used": fallback_used,
        "exception_raw_response": exception_raw_response,
        "parse_feasibility": parse_feasibility,
        "stage_timings": stage_timings,
        "request_counts": request_counts,
        "stats_before": _round_stats_snapshot(snapshot, slot),
        "stance": copy.deepcopy(action.parameters.get(
                "encounterStance",
                {"options": [], "reason": ""},
            )),
    }


def _advance_noninteractive_period_locked(
    room_code: str,
    state: dict[str, Any],
    world_state: WorldState,
    stances: Mapping[str, list[str]],
) -> tuple[WorldTick, WorldState]:
    commitment_days = max(
        [
            int(player.get("currentPolicy", {}).get(
                    "commitmentDays",
                    STRATEGIC_PERIOD_DAYS,
                ))
            for player in world_state.players
            if isinstance(player, dict)
            and isinstance(player.get("currentPolicy"), dict)
        ]
        or [STRATEGIC_PERIOD_DAYS]
    )
    tick = WorldTick(seed=_seed_from_code(room_code), rules="current")
    queue = WorldEventQueue()
    updated_world = tick.advance_period(
        world_state,
        queue,
        hours=24 * commitment_days,
        room_state=state,
        stances=stances,
    )
    _save_period_progress(state, updated_world, tick, queue)
    state.pop("pausedRun", None)
    state.pop("interruptChoices", None)
    state.pop("interruptDeadline", None)
    _paused_rooms.discard(room_code)
    return tick, updated_world


def _log_resolved_encounter(
    room_code: str,
    player_slot: int,
    time_slot: str,
    record: dict[str, Any],
    stance: dict[str, Any],
) -> None:
    outcome_record = record.get("encounterOutcome")
    outcome_record = outcome_record if isinstance(outcome_record, dict) else {}
    append_debug_log(json.dumps({
                "event": "round_encounter_resolved",
                "room": room_code,
                "player_slot": player_slot,
                "day": record.get("day"),
                "slot": time_slot,
                "stance": copy.deepcopy(stance),
                "option_used": record.get("chosenOption"),
                "outcome": outcome_record.get("outcome", "skipped"),
            }, separators=(",", ":"), ensure_ascii=False))


async def _resolve_noninteractive_round(
    room_code: str,
    plans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    engine_started = time.perf_counter()
    async with get_room_lock(room_code):
        state = get_room(room_code)
        if state is None:
            return []
        round_number = int(state.get("roundNumber", 1))
        for plan in plans:
            slot = plan["slot"]
            action = plan["action"]
            slot_key = str(slot)
            player_state = state["players"][slot_key]
            player_state.setdefault("pendingEvents", [])
            player_state["pendingEvents"] = []
            player_state.setdefault("log", []).append({
                    "role": "player",
                    "text": plan["text"],
                })
            current_turn = int(player_state.get("turnCount", 0)) + 1
            player_state["turnCount"] = current_turn
            summary_text = plan["summary_text"]
            if summary_text:
                state["worldEra"] = summary_text
                if current_turn > int(player_state.get("storySummaryTurn", 0)):
                    player_state["storySummary"] = summary_text
                    player_state["storySummaryTurn"] = current_turn

            target_slot = plan["target_slot"]
            if target_slot is not None:
                state.setdefault("interactions", []).append({
                        "actor": slot,
                        "target": target_slot,
                        "text": plan["text"],
                    })
                state["interactions"] = state["interactions"][-20:]
                player_state["log"].append({
                        "role": "system",
                        "text": f"You attempt to interact with Player {target_slot}.",
                    })
            unknown_note = check_unknown_mention(plan["text"])
            if unknown_note:
                player_state["log"].append({"role": "system", "text": unknown_note})
            if plan["exception_raw_response"]:
                player_state["log"].append({
                        "role": "system",
                        "text": "The action parser was unavailable this turn. A fallback action was applied.",
                    })
            elif plan["fallback_used"]:
                player_state["log"].append({
                        "role": "system",
                        "text": "The action parser could not interpret that request. A fallback action was applied.",
                    })

            world_state = WorldState.from_room_state(state)
            before_world = copy.deepcopy(world_state)
            action_stance = plan["stance"]
            engine = SimulationEngine(seed=_seed_from_code(room_code))
            result = _apply_live_action(
                engine,
                world_state,
                action,
            )
            engine.apply_rest_recovery(result, action.actor)
            apply_action_yield(world_state, result, action)
            direct_encounters = []
            if result.encounterOccurred:
                direct_tick = WorldTick(
                    seed=_seed_from_code(room_code),
                    rules="current",
                )
                direct_tick.resolve_encounter_after_action(
                    world_state,
                    result,
                    action,
                    seed=_seed_from_code(room_code),
                    stance=action_stance.get("options", []),
                )
                outcome = getattr(result, "encounterOutcome", None)
                if isinstance(outcome, dict):
                    direct_encounters.append({
                            "playerId": action.actor,
                            "day": before_world.currentDay,
                            "time": before_world.currentTime,
                            "timeSlot": direct_tick.slot_name_for_time(
                                before_world.currentTime
                            ),
                            "chosenOption": (
                                outcome.get("tacticalOption", {}).get("id")
                                if isinstance(outcome.get("tacticalOption"), dict)
                                else get_default_tactical_option_id()
                            ),
                            "encounterOutcome": copy.deepcopy(outcome),
                        })

            if target_slot is not None:
                relationship_event = _RELATIONSHIP_EVENT_BY_ACTION.get(
                    action.actionType,
                    "order",
                )
                relationship = _relationship_system.apply_event(
                    result.updatedWorldState,
                    action.actor,
                    f"player_{target_slot}",
                    relationship_event,
                    severity=max(1, int(result.encounterProbability * 3)),
                )
                if relationship:
                    player_state["log"].append({
                            "role": "system",
                            "text": (
                                f"Player {target_slot}'s trust in you shifts to "
                                f"{relationship.get('trust', 0.5):.2f} "
                                f"(loyalty {relationship.get('loyalty', 0.5):.2f}, "
                                f"resentment {relationship.get('resentment', 0.0):.2f})."
                            ),
                        })

            resolved_target_slot = _resolved_target_slot(action, target_slot)
            if resolved_target_slot is not None and not result.rejected:
                target_player = state["players"].get(str(resolved_target_slot))
                if target_player is not None:
                    target_player.setdefault("pendingEvents", []).append({
                            "from": slot,
                            "summary": (
                                f"Player {slot} acts regarding you and says: {plan['text']}"
                            ),
                        })
                    target_player["pendingEvents"] = target_player["pendingEvents"][-20:]
            state["world_state"] = result.updatedWorldState
            plan.update({
                    "before_world": before_world,
                    "result": result,
                    "direct_encounters": direct_encounters,
                })

        world_state = WorldState.from_room_state(state)
        stances = _stances_from_world(world_state)
        for plan in plans:
            player_id = f"player_{plan['slot']}"
            stance = plan["stance"]
            stances[player_id] = list(stance.get("options", []))
            player = next(
                (
                    candidate for candidate in world_state.players
                    if isinstance(candidate, dict)
                    and candidate.get("id") == player_id
                ),
                None,
            )
            if isinstance(player, dict) and isinstance(player.get("currentPolicy"), dict):
                player["currentPolicy"]["encounterStance"] = copy.deepcopy(stance)
        tick, world_state = _advance_noninteractive_period_locked(
            room_code,
            state,
            world_state,
            stances,
        )
        period_encounters = tick.last_resolved_encounters
        encounter_records_by_slot: dict[int, list[dict[str, Any]]] = {}
        plan_by_slot = {plan["slot"]: plan for plan in plans}
        for record in period_encounters:
            match = re.fullmatch(r"player_(\d+)", str(record.get("playerId", "")))
            if match is None:
                continue
            player_slot = int(match.group(1))
            plan = plan_by_slot.get(player_slot)
            if plan is None:
                continue
            outcome = record.get("encounterOutcome", {})
            outcome_slot = outcome.get("slot", {}) if isinstance(outcome, dict) else {}
            time_slot = (
                outcome_slot.get("name")
                if isinstance(outcome_slot, dict)
                else tick.slot_name_for_time(str(record.get("time", "00:00")))
            )
            record["timeSlot"] = time_slot
            encounter_records_by_slot.setdefault(player_slot, []).append(record)
            _log_resolved_encounter(
                room_code,
                player_slot,
                str(time_slot),
                record,
                plan["stance"],
            )

        state_after_period = copy.deepcopy(state)
        completed_plans = []
        for plan in plans:
            slot = plan["slot"]
            result = plan.get("result")
            if result is None:
                continue
            player_state = state["players"][str(slot)]
            own_encounters = [
                *plan.get("direct_encounters", []),
                *encounter_records_by_slot.get(slot, []),
            ]
            for record in plan.get("direct_encounters", []):
                _log_resolved_encounter(
                    room_code,
                    slot,
                    str(record.get("timeSlot", "unknown")),
                    record,
                    plan["stance"],
                )
            encounter_lines = [
                _round_encounter_line(record, plan["stance"], tick)
                for record in own_encounters
            ]
            player_known_info = {
                "location": player_state.get("facts", {}).get("location"),
                "knownNearbyLocations": player_state.get("facts", {}).get(
                    "knownNearbyLocations",
                    [],
                ),
                "recap": player_state.get("recap", []),
                "relationships": world_state.relationships,
            }
            action_text = narrate_simulation_result(
                plan["before_world"].to_dict(),
                plan["action"],
                result,
                player_known_info,
            )
            stats_after = _round_stats_snapshot(state, slot)
            stat_lines = _round_stat_change_lines(plan["stats_before"], stats_after)
            period_outcome = tick.last_period_outcome
            period_line = (
                f"Period outcome: {period_outcome.get('outcomeTier')} after "
                f"{period_outcome.get('daysResolved')} days."
                if period_outcome
                else ""
            )
            entry_lines = [
                action_text,
                period_line,
                *encounter_lines,
                *stat_lines,
            ]
            deterministic_text = " ".join(line for line in entry_lines if line)
            entry = {
                "entryId": _round_entry_id(room_code, round_number, slot),
                "role": "narrator",
                "text": deterministic_text,
                "narrating": True,
                "fallback": True,
                "rejected": result.rejected,
                "rejectionReason": result.rejectionReason,
                "physicallyImpossible": result.physicallyImpossible,
            }
            player_state.setdefault("log", []).append(entry)
            plan["entry_id"] = entry["entryId"]
            plan["encounter_lines"] = encounter_lines
            plan["deterministic_text"] = deterministic_text
            plan["stats_after"] = stats_after
            plan["after_state"] = copy.deepcopy(state_after_period)
            plan["engine_ms"] = round((time.perf_counter() - engine_started) * 1000, 3)
            plan["stage_timings"]["engine"] = plan["engine_ms"]
            plan["resolved_context"] = "\n".join([
                    f"Action outcome: {action_text}",
                    *(encounter_lines or ["No encounters were resolved for this player."]),
                    *(stat_lines or ["No health, stress, inventory, or resource changes."]),
                    period_line,
                ]).strip()
            completed_plans.append(plan)

        await save_room(room_code, state)
    return completed_plans


def _append_round_turn_usage(
    room_code: str,
    plan: dict[str, Any],
    narration_counts: dict[str, int],
) -> None:
    request_counts = dict(plan.get("request_counts", {}))
    for purpose, count in narration_counts.items():
        request_counts[purpose] = request_counts.get(purpose, 0) + count
    timings = dict(plan.get("stage_timings", {}))
    append_debug_log(json.dumps({
                "event": "player_turn_llm_usage",
                "room": room_code,
                "slot": plan["slot"],
                "duration_ms": round(sum(timings.values()), 3),
                "stage_timings_ms": timings,
                "requests_by_purpose": {
                    purpose: request_counts.get(purpose, 0)
                    for purpose in ("parse", "narration", "summary")
                },
                "requests_total": sum(request_counts.values()),
            }, separators=(",", ":"), ensure_ascii=False))


async def _narrate_round_entry(
    room_code: str,
    plan: dict[str, Any],
) -> None:
    slot = plan["slot"]
    narration_started = time.perf_counter()
    narration_counts: dict[str, int] = {}
    narrative = None
    narration_payload = None
    narration_error = None
    try:
        prompt = _build_ai_narration_prompt(
            slot,
            plan["after_state"],
            plan["action"],
            plan["result"],
            plan["text"],
            interaction_target=plan["target_slot"],
            resolved_context=plan["resolved_context"],
        )
        with track_request_counts() as tracked_counts:
            try:
                raw_narrative = await call_narrator(
                    prompt,
                    "",
                    purpose="narration",
                    room_code=room_code,
                )
                narrative, narration_payload = parse_reply(
                    raw_narrative,
                    room_code=room_code,
                )
            except NarratorError as exc:
                narration_error = exc
            narration_counts = dict(tracked_counts)
        if not narrative:
            narration_payload = None
            if narration_error is None:
                narration_error = NarratorError(
                    "empty",
                    "narration",
                    "Gemini",
                    GEMINI_MODEL,
                )
    finally:
        plan["stage_timings"]["narration"] = round(
            (time.perf_counter() - narration_started) * 1000,
            3,
        )

    if narration_error is not None:
        append_debug_log(json.dumps({
                    "event": "narration_error",
                    "room": room_code,
                    "slot": slot,
                    "kind": narration_error.kind,
                    "status_code": narration_error.status_code,
                    "finish_reason": narration_error.finish_reason,
                }, separators=(",", ":")))

    async with get_room_lock(room_code):
        state = get_room(room_code)
        if state is None:
            _append_round_turn_usage(room_code, plan, narration_counts)
            return
        player_state = state.get("players", {}).get(str(slot))
        if not isinstance(player_state, dict):
            _append_round_turn_usage(room_code, plan, narration_counts)
            return
        entry = next(
            (
                item for item in player_state.get("log", [])
                if isinstance(item, dict)
                and item.get("entryId") == plan["entry_id"]
            ),
            None,
        )
        if entry is None:
            _append_round_turn_usage(room_code, plan, narration_counts)
            return
        entry["narrating"] = False
        entry["fallback"] = not bool(narrative)
        if narrative:
            entry["text"] = narrative
            merge_state(state, slot, narration_payload)
        else:
            player_state.setdefault("log", []).append({
                    "role": "system",
                    "text": "The narrator was unavailable this turn. Your action was applied; see your stats and the period summary.",
                })
        await save_room(room_code, state)
        owner_state = build_client_state(state, slot)
        updated_entry = copy.deepcopy(entry)

    websocket = manager.connection_for_slot(room_code, slot)
    if websocket is not None:
        await _send_player_entry_update(room_code, slot, updated_entry)
        await websocket.send_json({"type": "state", "state": owner_state})
    _append_round_turn_usage(room_code, plan, narration_counts)


async def _run_noninteractive_round(
    room_code: str,
    decisions: dict[int, dict[str, Any]],
) -> None:
    snapshot = get_room(room_code)
    if snapshot is None:
        return
    snapshot = copy.deepcopy(snapshot)
    plans = []
    for slot in sorted(decisions):
        plan = await _prepare_round_plan(
            room_code,
            slot,
            decisions[slot],
            snapshot,
        )
        if plan is not None:
            plans.append(plan)

    completed_plans = await _resolve_noninteractive_round(room_code, plans)
    await _complete_round(room_code, True)
    for plan in completed_plans:
        task = asyncio.create_task(_narrate_round_entry(room_code, plan))
        _round_narration_tasks.add(task)
        task.add_done_callback(_round_narration_tasks.discard)


async def handle_claim_slot(room_code: str, websocket: WebSocket, msg: dict):
    slot = msg.get("slot")
    if slot not in VALID_PLAYERS:
        await websocket.send_json({"type": "error", "message": "Invalid player slot."})
        return

    async with get_room_lock(room_code):
        state = get_room(room_code)
        if state["occupied"].get(str(slot)):
            await websocket.send_json({"type": "error", "message": f"Player {slot} is already taken."})
            return
        world_state = WorldState.from_room_state(state)
        callsign = _callsign_for_player(world_state.seed, slot)
        state["players"][str(slot)].setdefault("facts", {})["name"] = callsign
        world_player = next(
            (player for player in world_state.players if player.get("id") == f"player_{slot}"),
            None,
        )
        if world_player is not None:
            world_player["name"] = callsign
        state["world_state"] = world_state.to_dict()
        state["occupied"][str(slot)] = True
        await save_room(room_code, state)
        manager.claim_slot(room_code, websocket, slot)
        await broadcast_state(room_code, state)
        await websocket.send_json({"type": "slot_claimed", "slot": slot})
        prompt = _build_interrupt_prompt(state, slot)
        if prompt is not None:
            await websocket.send_json({
                "type": "decision_prompt",
                **prompt,
            })


async def handle_chat(room_code: str, websocket: WebSocket, msg: dict):
    slot = manager.slot_for(room_code, websocket)
    text = (msg.get("text") or "").strip()
    if slot is None:
        await websocket.send_json({"type": "error", "message": "Claim a player slot before chatting."})
        return
    if not text:
        return

    async with get_room_lock(room_code):
        state = get_room(room_code)
        entry = {"slot": slot, "text": text}
        state["chat"].append(entry)
        state["chat"] = state["chat"][-200:]  # cap history, this is a chat log not a database
        await save_room(room_code, state)
        await manager.broadcast(room_code, {"type": "chat", "entry": entry})
        await broadcast_state(room_code, state)


async def _maybe_start_round(room_code: str) -> None:
    state_to_broadcast = None
    async with get_room_lock(room_code):
        if room_code in _round_processing or room_code in _resume_in_progress:
            return
        state = get_room(room_code)
        if state is None or isinstance(state.get("pausedRun"), dict):
            return
        claimed_slots = manager.claimed_slots(room_code)
        pending = state.get("pendingDecisions", {})
        if not claimed_slots or not claimed_slots.issubset({int(slot) for slot in pending}):
            return
        _round_processing.add(room_code)
        timeout_task = _round_timeout_tasks.pop(room_code, None)
        if timeout_task is not None and timeout_task is not asyncio.current_task():
            timeout_task.cancel()
        decisions = {slot: pending[str(slot)] for slot in claimed_slots}
        state["pendingDecisions"] = {}
        await save_room(room_code, state)
        state_to_broadcast = copy.deepcopy(state)

    if state_to_broadcast is not None:
        await broadcast_state(room_code, state_to_broadcast)
    asyncio.create_task(_run_round(room_code, decisions))


async def _round_timeout(room_code: str, round_number: int) -> None:
    await asyncio.sleep(ROUND_TIMEOUT_SECONDS)
    async with get_room_lock(room_code):
        if room_code in _round_processing:
            return
        state = get_room(room_code)
        if state is None or int(state.get("roundNumber", 1)) != round_number:
            return
        pending = state.setdefault("pendingDecisions", {})
        for slot in manager.claimed_slots(room_code):
            pending.setdefault(str(slot), {
                "text": "wait and observe",
                "target": None,
                "round": round_number,
            })
        await save_room(room_code, state)
        state_to_broadcast = copy.deepcopy(state)
    await broadcast_state(room_code, state_to_broadcast)
    await _maybe_start_round(room_code)


async def _run_round(room_code: str, decisions: dict[int, str]) -> None:
    try:
        if INTERRUPTS_ENABLED:
            for slot in sorted(decisions):
                websocket = manager.connection_for_slot(room_code, slot)
                if websocket is not None:
                    await _process_decision(
                        room_code,
                        websocket,
                        {
                            "type": "decision",
                            "slot": slot,
                            "text": decisions[slot].get("text", "wait and observe"),
                            "original_text": decisions[slot].get(
                                "original_text",
                                decisions[slot].get("text", "wait and observe"),
                            ),
                            "target_slot": decisions[slot].get("target"),
                            "defer_period_tick": True,
                        },
                    )

            if await _advance_policy_period(room_code):
                await _complete_round(room_code)
        else:
            await _run_noninteractive_round(room_code, decisions)
    finally:
        _round_processing.discard(room_code)
        await _maybe_start_round(room_code)


def _interrupted_slots(paused: dict[str, Any]) -> set[int]:
    slots = set()
    for item in paused.get("pendingEncounters", []):
        if not isinstance(item, dict):
            continue
        match = re.fullmatch(r"player_(\d+)", str(item.get("playerId", "")))
        if match:
            slots.add(int(match.group(1)))
    return slots


def _new_interrupt_deadline() -> str:
    return (
        datetime.now(timezone.utc) + timedelta(seconds=INTERRUPT_TIMEOUT_SECONDS)
    ).isoformat()


def _save_period_progress(
    state: dict[str, Any],
    world_state: WorldState,
    tick: WorldTick,
    queue: WorldEventQueue,
) -> None:
    state["world_state"] = world_state.to_dict()
    world_context = state.setdefault("worldContext", [])
    while queue.has_pending_events():
        event = queue.next_event()
        if event:
            world_context.append({"day": event["day"], "summary": event["summary"]})
    state["worldContext"] = world_context[-8:]

    period_event = tick.last_period_outcome
    if period_event:
        state["strategicPeriodOutcome"] = copy.deepcopy(period_event)
        for player in state["players"].values():
            player.setdefault("log", []).append({
                "role": "system",
                "text": (
                    f"[Strategic period] Outcome: {period_event['outcomeTier']} "
                    f"after {period_event['daysResolved']} days."
                ),
            })


def _stances_from_world(world_state: WorldState) -> dict[str, list[str]]:
    stances: dict[str, list[str]] = {}
    for player in world_state.players:
        if not isinstance(player, dict) or not isinstance(player.get("id"), str):
            continue
        policy = player.get("currentPolicy")
        raw_stance = policy.get("encounterStance") if isinstance(policy, dict) else None
        options = raw_stance.get("options") if isinstance(raw_stance, dict) else None
        stances[player["id"]] = (
            [option_id for option_id in options if isinstance(option_id, str)]
            if isinstance(options, list)
            else []
        )
    return stances


def _schedule_interrupt_timeout(room_code: str, paused: dict[str, Any], deadline: str) -> None:
    existing = _interrupt_timeout_tasks.pop(room_code, None)
    if existing is not None and existing is not asyncio.current_task():
        existing.cancel()
    _interrupt_timeout_tasks[room_code] = asyncio.create_task(
        _interrupt_timeout(
            room_code,
            str(paused["runId"]),
            int(paused["version"]),
            deadline,
        )
    )


def _interrupt_seconds_until(deadline: str) -> float:
    parsed = datetime.fromisoformat(deadline)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())


async def _interrupt_timeout(
    room_code: str,
    run_id: str,
    version: int,
    deadline: str,
) -> None:
    if not INTERRUPTS_ENABLED:
        return
    try:
        delay = _interrupt_seconds_until(deadline)
        await asyncio.sleep(delay)
        await _resume_paused_period(
            room_code,
            run_id,
            version,
            timed_out=True,
        )
    finally:
        if _interrupt_timeout_tasks.get(room_code) is asyncio.current_task():
            _interrupt_timeout_tasks.pop(room_code, None)


async def _announce_awaiting_paused_runs() -> None:
    if not INTERRUPTS_ENABLED:
        return
    for room_code in sorted(_paused_rooms):
        async with get_room_lock(room_code):
            state = get_room(room_code)
            paused = state.get("pausedRun") if isinstance(state, dict) else None
            awaiting = (
                isinstance(paused, dict)
                and paused.get("announcementState")
                in {"awaiting_announce", "announcing"}
            )
        if awaiting:
            await _announce_paused_run(room_code, state)


async def _announce_paused_run(room_code: str, _state: dict[str, Any]) -> None:
    if not INTERRUPTS_ENABLED:
        return
    if room_code in _pause_announcements_in_progress:
        return
    async with get_room_lock(room_code):
        state = get_room(room_code)
        paused = state.get("pausedRun") if isinstance(state, dict) else None
        if not isinstance(paused, dict):
            return
        if paused.get("announcementState") == "announced":
            return
        _pause_announcements_in_progress.add(room_code)
        paused["announcementState"] = "announcing"
        state.pop("interruptDeadline", None)
        await save_room(room_code, state)
        announce_time = datetime.now(timezone.utc)
        server_time = announce_time.isoformat()
        deadline = (
            announce_time + timedelta(seconds=INTERRUPT_TIMEOUT_SECONDS)
        ).isoformat()
        state["interruptDeadline"] = deadline
        announced_state = copy.deepcopy(state)
        announced_pause = copy.deepcopy(paused)

    try:
        await manager.broadcast(room_code, {
            "type": "world_paused",
            "runId": announced_pause.get("runId"),
            "version": int(announced_pause.get("version", 1)),
            "day": announced_pause.get("day"),
            "slot": announced_pause.get("slot"),
            "whoIsDeciding": sorted(_interrupted_slots(announced_pause)),
            "deadline": deadline,
            "serverTime": server_time,
        })
        for slot in sorted(_interrupted_slots(announced_pause)):
            websocket = manager.connection_for_slot(room_code, slot)
            prompt = _build_interrupt_prompt(announced_state, slot)
            if websocket is not None and prompt is not None:
                await websocket.send_json({"type": "decision_prompt", **prompt})
        await broadcast_state(room_code, announced_state)

        async with get_room_lock(room_code):
            current = get_room(room_code)
            current_pause = (
                current.get("pausedRun")
                if isinstance(current, dict)
                else None
            )
            if (
                not isinstance(current_pause, dict)
                or current_pause.get("runId") != announced_pause.get("runId")
                or current_pause.get("version") != announced_pause.get("version")
            ):
                return
            current_pause["announcementState"] = "announced"
            await save_room(room_code, current)
            _schedule_interrupt_timeout(room_code, current_pause, deadline)
    except Exception:
        async with get_room_lock(room_code):
            current = get_room(room_code)
            current_pause = (
                current.get("pausedRun")
                if isinstance(current, dict)
                else None
            )
            if (
                isinstance(current_pause, dict)
                and current_pause.get("runId") == announced_pause.get("runId")
                and current_pause.get("version") == announced_pause.get("version")
            ):
                current_pause["announcementState"] = "awaiting_announce"
                current.pop("interruptDeadline", None)
                await save_room(room_code, current)
        raise
    finally:
        _pause_announcements_in_progress.discard(room_code)


async def _complete_round(
    room_code: str,
    state_before_complete: bool = False,
) -> None:
    async with get_room_lock(room_code):
        state = get_room(room_code)
        if state is None:
            return
        state["roundNumber"] = int(state.get("roundNumber", 1)) + 1
        await save_room(room_code, state)
        round_complete = {
            "type": "round_complete",
            "roundNumber": state["roundNumber"],
        }
        if state_before_complete:
            await broadcast_state(room_code, state)
            await manager.broadcast(room_code, round_complete)
        else:
            await manager.broadcast(room_code, round_complete)
            await broadcast_state(room_code, state)


async def _advance_policy_period(
    room_code: str,
    stances: Mapping[str, list[str]] | None = None,
) -> bool:
    paused_state = None
    async with get_room_lock(room_code):
        state = get_room(room_code)
        if state is None:
            return True
        world_state = WorldState.from_room_state(state)
        commitment_days = max(
            [
                int(player.get("currentPolicy", {}).get("commitmentDays", STRATEGIC_PERIOD_DAYS))
                for player in world_state.players
                if isinstance(player, dict) and isinstance(player.get("currentPolicy"), dict)
            ]
            or [STRATEGIC_PERIOD_DAYS]
        )
        tick = WorldTick(seed=_seed_from_code(room_code), rules="current")
        queue = WorldEventQueue()
        if INTERRUPTS_ENABLED:
            world_state, paused = tick.advance_period_until_interrupt(
                world_state,
                queue,
                hours=24 * commitment_days,
                room_state=state,
            )
        else:
            world_state = tick.advance_period(
                world_state,
                queue,
                hours=24 * commitment_days,
                room_state=state,
                stances=stances if stances is not None else _stances_from_world(world_state),
            )
            paused = None
        _save_period_progress(state, world_state, tick, queue)
        if paused is not None:
            paused.queued_events.clear()
            paused_state = paused.to_dict()
            paused_state["announcementState"] = "awaiting_announce"
            state["pausedRun"] = paused_state
            _paused_rooms.add(room_code)
            state["interruptChoices"] = {}
            state.pop("interruptDeadline", None)
        else:
            state.pop("pausedRun", None)
            _paused_rooms.discard(room_code)
            state.pop("interruptChoices", None)
            state.pop("interruptDeadline", None)
        await save_room(room_code, state)
        if paused is not None:
            paused_state = copy.deepcopy(state)

    if paused_state is not None:
        await _announce_paused_run(room_code, paused_state)
        return False
    return True


async def handle_interrupt_choice(
    room_code: str,
    websocket: WebSocket,
    msg: dict[str, Any],
) -> None:
    if not INTERRUPTS_ENABLED:
        await websocket.send_json({
            "type": "error",
            "message": "Interrupt decisions are disabled.",
        })
        return
    slot = manager.slot_for(room_code, websocket)
    if slot is None:
        await websocket.send_json({
            "type": "error",
            "message": "Claim a player slot before choosing an interrupt option.",
        })
        return
    run_id = msg.get("runId")
    version = msg.get("version")
    option_id = msg.get("optionId")
    should_resume = False
    chosen_prompt = None
    async with get_room_lock(room_code):
        state = get_room(room_code)
        paused = state.get("pausedRun") if isinstance(state, dict) else None
        if not isinstance(paused, dict):
            return
        if run_id != paused.get("runId") or version != paused.get("version"):
            return
        if slot not in _interrupted_slots(paused):
            await websocket.send_json({
                "type": "error",
                "message": "You are not deciding in this paused run.",
            })
            return
        choices = state.get("interruptChoices")
        if not isinstance(choices, dict):
            choices = {}
            state["interruptChoices"] = choices
        slot_key = str(slot)
        if slot_key in choices:
            return
        player_pending = [
            item
            for item in paused.get("pendingEncounters", [])
            if isinstance(item, dict) and item.get("playerId") == f"player_{slot}"
        ]
        world = state.get("world_state", {})
        available_by_pending = [
            {
                item["id"]
                for item in get_available_tactical_options(pending, world)
            }
            for pending in player_pending
        ]
        if (
            not isinstance(option_id, str)
            or not available_by_pending
            or any(option_id not in available for available in available_by_pending)
        ):
            await websocket.send_json({
                "type": "error",
                "message": (
                    "That interrupt option is invalid or unavailable. "
                    "Your previous choice or the default is unchanged."
                ),
            })
            return
        choices[slot_key] = option_id
        chosen_prompt = _build_interrupt_prompt(state, slot)
        should_resume = _interrupted_slots(paused).issubset(
            {int(key) for key in choices}
        )
        await save_room(room_code, state)
    if chosen_prompt is not None:
        await websocket.send_json({"type": "decision_prompt", **chosen_prompt})
    if should_resume:
        asyncio.create_task(
            _resume_paused_period(
                room_code,
                str(run_id),
                int(version),
                timed_out=False,
            )
        )


def _stat_change_sentences(changes: Any) -> list[str]:
    if not isinstance(changes, dict):
        return []
    labels = {
        "health": "health",
        "stamina": "stamina",
        "stress": "stress",
        "hunger": "hunger",
    }
    sentences = []
    for key, label in labels.items():
        value = changes.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value:
            continue
        amount = abs(int(value))
        if key == "stress":
            verb = "rose" if value > 0 else "fell"
            sentences.append(f"Your {label} {verb} by {amount}.")
        else:
            verb = "gained" if value > 0 else "lost"
            sentences.append(f"You {verb} {amount} {label}.")
    return sentences


def _fallback_encounter_entry(
    pending: dict[str, Any],
    record: dict[str, Any],
    state: dict[str, Any],
    *,
    entry_id: str,
) -> dict[str, Any]:
    content = _load_encounter_scenes()
    encounter = record.get("encounterOutcome", {})
    outcome_name = encounter.get("outcome", "close_call")
    if outcome_name not in content["outcome_templates"]:
        outcome_name = "close_call"
    choice = record.get("chosenOption", get_default_tactical_option_id())
    if not isinstance(choice, str) or choice not in content["choice_templates"]:
        choice = get_default_tactical_option_id()
    choice_status = record.get("choiceStatus", "chosen")
    lines = []
    if choice_status == "defaulted":
        lines.append("You didn't choose in time, so you held your ground.")
    else:
        lines.append(content["choice_templates"][choice])
    lines.append(content["outcome_templates"][outcome_name])
    effects = encounter.get("effects", {})
    lines.extend(_stat_change_sentences(effects.get("player_changes", {})))
    reasons = encounter.get("reasons", [])
    details = []
    if isinstance(reasons, list):
        for reason in reasons:
            if not isinstance(reason, dict):
                continue
            category = reason.get("type")
            text = reason.get("text")
            if isinstance(text, str) and text:
                details.append(
                    f"{category}: {text}" if isinstance(category, str) else text
                )
    modifiers = encounter.get("modifiers", [])
    if isinstance(modifiers, list):
        details.extend(
            str(item.get("id"))
            for item in modifiers
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        )
    scene = _build_encounter_scene(state, pending)
    return {
        "entryId": entry_id,
        "role": "narrator",
        "text": " ".join(lines),
        "details": details,
        "defaulted": choice_status == "defaulted",
        "choiceStatus": choice_status,
        "scene": scene,
        "outcome": outcome_name,
        "optionId": choice,
    }


def _encounter_key(item: dict[str, Any]) -> tuple[Any, Any, int, bool]:
    return (
        item.get("playerId"),
        item.get("actionId"),
        int(item.get("day", 0)),
        bool(item.get("isAmbient", False)),
    )


def _entry_id(
    room_code: str,
    run_id: str,
    version: int,
    slot: int,
    pending: dict[str, Any],
) -> str:
    stable_key = (
        f"{room_code}:{run_id}:{version}:{slot}:"
        f"{pending.get('actionId', '')}:{pending.get('day', 0)}:"
        f"{int(bool(pending.get('isAmbient', False)))}"
    )
    return "encounter_" + hashlib.sha256(stable_key.encode("utf-8")).hexdigest()[:20]


def _build_compact_encounter_prompt(
    state: dict[str, Any],
    slot: int,
    entries: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
    context_lines: list[str],
) -> tuple[str, int]:
    payload_entries = []
    for pending, record, fallback_entry in entries:
        scene = fallback_entry["scene"]
        outcome = record.get("encounterOutcome", {})
        effects = outcome.get("effects", {}) if isinstance(outcome, dict) else {}
        payload_entries.append({
            "entryId": fallback_entry["entryId"],
            "scene": {
                "headline": scene["headline"][:160],
                "details": [line[:100] for line in scene["details"][:3]],
                "where": scene["where"],
                "doing": scene["doing"][:100],
                "timeLabel": scene["timeLabel"],
                "dangerLabel": scene["dangerLabel"],
                "noiseLabel": scene["noiseLabel"],
            },
            "outcome": fallback_entry["outcome"],
            "option": fallback_entry["optionId"],
            "choiceStatus": fallback_entry["choiceStatus"],
            "statChanges": effects.get("player_changes", {}),
        })
    prompt_payload = {
        "recentContext": [line[:160] for line in context_lines[:2]],
        "encounters": payload_entries,
    }

    def render() -> tuple[str, int]:
        value = (
            "Write one brief, grounded narration for each encounter. Return only JSON "
            "in the form {\"entries\":[{\"entryId\":\"...\",\"text\":\"...\"}]}; "
            "include every supplied entryId exactly once. Use only supplied facts. "
            "Do not invent injuries, causes, or hidden information. Keep each text to "
            "one or two short sentences.\n"
            + json.dumps(prompt_payload, ensure_ascii=True, separators=(",", ":"))
        )
        return value, math.ceil(len(value.encode("utf-8")) / 4)

    prompt, estimate = render()
    if estimate > INTERRUPT_NARRATION_PROMPT_TOKEN_LIMIT:
        prompt_payload["recentContext"] = []
        prompt, estimate = render()
    if estimate > INTERRUPT_NARRATION_PROMPT_TOKEN_LIMIT:
        for item in payload_entries:
            item["scene"]["details"] = []
        prompt, estimate = render()
    if estimate > INTERRUPT_NARRATION_PROMPT_TOKEN_LIMIT:
        for item in payload_entries:
            scene = item["scene"]
            scene["headline"] = scene["headline"][:80]
            scene["where"]["name"] = scene["where"]["name"][:40]
            scene["where"]["type"] = scene["where"]["type"][:24]
            scene["doing"] = scene["doing"][:40]
            scene["timeLabel"] = scene["timeLabel"][:24]
            scene["dangerLabel"] = scene["dangerLabel"][:20]
            scene["noiseLabel"] = scene["noiseLabel"][:20]
        prompt, estimate = render()
    return prompt, estimate


def _append_interrupt_flow_log(record: dict[str, Any]) -> None:
    path = LOG_DIR / "interrupt_flow.log"
    timestamp = datetime.now(timezone.utc).isoformat()
    room_code = record.get("room", "unknown")
    line = json.dumps(
        {
            "timestamp": timestamp,
            "room": room_code,
            **record,
        },
        ensure_ascii=True,
        separators=(",", ":"),
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


async def _send_player_entry_update(
    room_code: str,
    slot: int,
    entry: dict[str, Any],
) -> None:
    websocket = manager.connection_for_slot(room_code, slot)
    if websocket is not None:
        await websocket.send_json({
            "type": "log_entry_updated",
            "slot": slot,
            "entryId": entry["entryId"],
            "entry": copy.deepcopy(entry),
        })


def _queue_resolved_encounters(
    room_code: str,
    before_state: dict[str, Any] | None,
    after_state: dict[str, Any] | None,
    pending_encounters: list[dict[str, Any]],
    records: list[dict[str, Any]],
    timing: dict[str, Any],
) -> None:
    if not INTERRUPTS_ENABLED:
        return
    if not isinstance(before_state, dict) or not isinstance(after_state, dict):
        return
    valid_records = [
        record for record in records
        if (
            isinstance(record, dict)
            and isinstance(record.get("encounterOutcome"), dict)
            and record.get("entryId")
        )
    ]
    if not valid_records:
        _append_interrupt_flow_log({
            **timing,
            "narration_duration_ms": 0,
            "prompt_size_estimate_tokens": 0,
            "finish_reason": None,
            "thinking_token_count": None,
            "fallback_used": False,
            "narration_skipped": True,
        })
        return
    queue = _interrupt_narration_queues.get(room_code)
    if queue is None:
        queue = asyncio.Queue(maxsize=INTERRUPT_NARRATION_BACKLOG_LIMIT)
        _interrupt_narration_queues[room_code] = queue
    if queue.full():
        _append_interrupt_flow_log({
            **timing,
            "narration_duration_ms": 0,
            "prompt_size_estimate_tokens": 0,
            "finish_reason": "backlog_cap",
            "thinking_token_count": None,
            "fallback_used": True,
            "narration_skipped": True,
        })
        return
    queue.put_nowait({
        "before_state": before_state,
        "after_state": after_state,
        "pending_encounters": pending_encounters,
        "records": valid_records,
        "timing": timing,
    })
    task = _interrupt_narration_tasks.get(room_code)
    if task is None or task.done():
        _interrupt_narration_tasks[room_code] = asyncio.create_task(
            _drain_interrupt_narration_queue(room_code, queue)
        )


async def _drain_interrupt_narration_queue(
    room_code: str,
    queue: asyncio.Queue,
) -> None:
    try:
        while not queue.empty():
            batch = await queue.get()
            try:
                await _narrate_resolved_encounters(
                    room_code,
                    batch["before_state"],
                    batch["after_state"],
                    batch["pending_encounters"],
                    batch["records"],
                    batch["timing"],
                )
            except Exception:
                logger.exception(
                    "Encounter narration worker failed for room %s",
                    room_code,
                )
            finally:
                queue.task_done()
    finally:
        if _interrupt_narration_tasks.get(room_code) is asyncio.current_task():
            _interrupt_narration_tasks.pop(room_code, None)
        if queue.empty():
            _interrupt_narration_queues.pop(room_code, None)
        else:
            _interrupt_narration_tasks[room_code] = asyncio.create_task(
                _drain_interrupt_narration_queue(room_code, queue)
            )


async def _narrate_resolved_encounters(
    room_code: str,
    before_state: dict[str, Any] | None,
    after_state: dict[str, Any] | None,
    pending_encounters: list[dict[str, Any]],
    records: list[dict[str, Any]],
    timing: dict[str, Any] | None = None,
) -> None:
    if not INTERRUPTS_ENABLED:
        return
    if not isinstance(before_state, dict) or not isinstance(after_state, dict):
        return
    started = time.perf_counter()
    pending_by_key = {
        _encounter_key(item): item
        for item in pending_encounters
        if isinstance(item, dict)
    }
    entries_by_slot: dict[int, list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]] = {}
    after_players = after_state.get("players", {})
    before_players = before_state.get("players", {})
    for record in records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("encounterOutcome"), dict)
        ):
            continue
        pending = pending_by_key.get(_encounter_key(record))
        if pending is None:
            continue
        match = re.fullmatch(r"player_(\d+)", str(pending.get("playerId", "")))
        if not match:
            continue
        slot = int(match.group(1))
        player_state = after_players.get(str(slot)) if isinstance(after_players, dict) else None
        if not isinstance(player_state, dict):
            continue
        log_entries = player_state.get("log", [])
        fallback_entry = next(
            (
                entry for entry in log_entries
                if isinstance(entry, dict)
                and entry.get("entryId") == record.get("entryId")
            ),
            None,
        ) if isinstance(log_entries, list) else None
        if fallback_entry is None:
            continue
        entries_by_slot.setdefault(slot, []).append(
            (pending, record, fallback_entry)
        )

    narration_records = []
    for slot in sorted(entries_by_slot):
        player_entries = entries_by_slot[slot]
        before_player = (
            before_players.get(str(slot), {})
            if isinstance(before_players, dict)
            else {}
        )
        recent_log = before_player.get("log", []) if isinstance(before_player, dict) else []
        context_lines = [
            str(entry.get("text", ""))[:160]
            for entry in recent_log[-2:]
            if isinstance(entry, dict) and isinstance(entry.get("text"), str)
        ] if isinstance(recent_log, list) else []
        prompt, prompt_tokens = _build_compact_encounter_prompt(
            after_state,
            slot,
            player_entries,
            context_lines,
        )
        raw_narrative = None
        call_status = None
        error_text = None
        deadline = (
            asyncio.get_running_loop().time()
            + INTERRUPT_NARRATION_TIMEOUT_SECONDS
        )
        remaining = deadline - asyncio.get_running_loop().time()
        try:
            if remaining <= 0:
                raise asyncio.TimeoutError
            raw_narrative = await asyncio.wait_for(
                call_narrator(
                    prompt,
                    "",
                    purpose="narration",
                    room_code=room_code,
                ),
                timeout=remaining,
            )
            call_status = "returned"
        except asyncio.TimeoutError:
            call_status = "timeout"
            error_text = "narration exceeded the 20-second wall-clock limit"
        except NarratorError as error:
            call_status = error.kind
            error_text = str(error)

        updates: dict[str, str] = {}
        if raw_narrative:
            narrative_text, payload = parse_reply(raw_narrative, room_code=room_code)
            response_payload = payload
            if response_payload is None:
                try:
                    response_payload = json.loads(narrative_text)
                except json.JSONDecodeError:
                    response_payload = None
            generated_entries = (
                response_payload.get("entries")
                if isinstance(response_payload, dict)
                else None
            )
            if isinstance(generated_entries, list):
                expected_ids = {
                    item[2]["entryId"] for item in player_entries
                }
                for generated in generated_entries:
                    if not isinstance(generated, dict):
                        continue
                    entry_id = generated.get("entryId")
                    text = generated.get("text")
                    if (
                        entry_id in expected_ids
                        and isinstance(text, str)
                        and text.strip()
                    ):
                        updates[entry_id] = text.strip()
            if set(updates) != {
                item[2]["entryId"] for item in player_entries
            }:
                updates = {}
                call_status = "invalid_response"
                error_text = "narrator did not return one text for every entryId"

        if error_text:
            logger.warning(
                "Interrupt narration %s for room=%s slot=%s: %s",
                call_status,
                room_code,
                slot,
                error_text,
            )
        current_entries = {}
        if updates:
            async with get_room_lock(room_code):
                current = get_room(room_code)
                player_state = (
                    current.get("players", {}).get(str(slot))
                    if isinstance(current, dict)
                    else None
                )
                current_log = (
                    player_state.get("log")
                    if isinstance(player_state, dict)
                    else None
                )
                if isinstance(current_log, list):
                    for entry in current_log:
                        if (
                            isinstance(entry, dict)
                            and entry.get("entryId") in updates
                        ):
                            entry["text"] = updates[entry["entryId"]]
                    current_entries = {
                        entry.get("entryId"): copy.deepcopy(entry)
                        for entry in current_log
                        if isinstance(entry, dict)
                        and entry.get("entryId") in updates
                    }
                    if current_entries:
                        await save_room(room_code, current)
            for entry_id, entry in current_entries.items():
                await _send_player_entry_update(room_code, slot, entry)

        updates_applied = len(current_entries) == len(player_entries)
        narration_records.append({
            "slot": slot,
            "prompt_size_estimate_tokens": prompt_tokens,
            "finish_reason": None,
            "call_status": call_status,
            "thinking_token_count": None,
            "fallback_used": not updates_applied,
            "entries": len(player_entries),
        })

    _append_interrupt_flow_log({
        **(timing or {}),
        "narration_duration_ms": round(
            (time.perf_counter() - started) * 1000,
            3,
        ),
        "prompt_size_estimate_tokens": sum(
            item["prompt_size_estimate_tokens"]
            for item in narration_records
        ),
        "finish_reason": None,
        "call_status": [item["call_status"] for item in narration_records],
        "thinking_token_count": None,
        "fallback_used": any(item["fallback_used"] for item in narration_records),
        "narrations": narration_records,
    })


async def _resume_paused_period(
    room_code: str,
    run_id: str,
    version: int,
    *,
    timed_out: bool,
) -> None:
    if not INTERRUPTS_ENABLED:
        return
    resume_started = time.perf_counter()
    next_paused_state = None
    before_state = None
    after_state = None
    resolved_pending: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    narration_timing = None
    narration_batch = None
    resolved_at = None
    owns_resume_guard = False
    owns_round_processing = False
    try:
        while True:
            retry = False
            async with get_room_lock(room_code):
                state = get_room(room_code)
                paused_data = state.get("pausedRun") if isinstance(state, dict) else None
                if (
                    not isinstance(paused_data, dict)
                    or paused_data.get("runId") != run_id
                    or paused_data.get("version") != version
                ):
                    return
                if room_code in _resume_in_progress:
                    retry = True
                else:
                    _resume_in_progress.add(room_code)
                    owns_resume_guard = True
                    if room_code not in _round_processing:
                        _round_processing.add(room_code)
                        owns_round_processing = True
                    timeout_task = _interrupt_timeout_tasks.pop(room_code, None)
                    if timeout_task is not None and timeout_task is not asyncio.current_task():
                        timeout_task.cancel()

                    before_state = copy.deepcopy(state)
                    resolved_pending = copy.deepcopy(paused_data.get("pendingEncounters", []))
                    submitted_choices = state.get("interruptChoices", {})
                    if not isinstance(submitted_choices, dict):
                        submitted_choices = {}
                    choices = {
                        f"player_{slot}": option_id
                        for slot, option_id in submitted_choices.items()
                    }
                    if timed_out:
                        for slot in _interrupted_slots(paused_data) - {
                            int(key) for key in submitted_choices
                        }:
                            choices[f"player_{slot}"] = get_default_tactical_option_id()
                    tick = WorldTick(seed=_seed_from_code(room_code), rules="current")
                    queue = WorldEventQueue()
                    world_state, paused = tick.resume_period(
                        WorldState.from_room_state(state),
                        queue,
                        PausedRun.from_dict(paused_data),
                        choices,
                        room_state=state,
                    )
                    _save_period_progress(state, world_state, tick, queue)
                    if paused is not None:
                        paused.queued_events.clear()
                    records = copy.deepcopy(
                        getattr(tick, "last_resolved_encounters", tick.last_policy_day_outcomes)
                    )
                    pending_by_key = {
                        _encounter_key(item): item
                        for item in resolved_pending
                        if isinstance(item, dict)
                    }
                    for record in records:
                        if not isinstance(record, dict):
                            continue
                        pending = pending_by_key.get(_encounter_key(record))
                        if pending is None:
                            continue
                        match = re.fullmatch(
                            r"player_(\d+)",
                            str(pending.get("playerId", "")),
                        )
                        if not match:
                            continue
                        slot = int(match.group(1))
                        defaulted = (
                            timed_out
                            and str(slot) not in submitted_choices
                        )
                        record["choiceStatus"] = (
                            "defaulted" if defaulted else "chosen"
                        )
                        record["choiceDefaulted"] = defaulted
                        record["chosenOption"] = record.get(
                            "chosenOption",
                            choices.get(str(pending["playerId"]), get_default_tactical_option_id()),
                        )
                        record["entryId"] = _entry_id(
                            room_code,
                            run_id,
                            version,
                            slot,
                            pending,
                        )
                        outcome = record.get("encounterOutcome")
                        if (
                            not isinstance(outcome, dict)
                            or outcome.get("skipped") is True
                        ):
                            continue
                        player_state = state.get("players", {}).get(str(slot))
                        if not isinstance(player_state, dict):
                            continue
                        entry = _fallback_encounter_entry(
                            pending,
                            record,
                            state,
                            entry_id=record["entryId"],
                        )
                        player_state.setdefault("log", []).append(entry)
                    if paused is not None:
                        next_paused_state = paused.to_dict()
                        next_paused_state["announcementState"] = "awaiting_announce"
                        state["pausedRun"] = next_paused_state
                        _paused_rooms.add(room_code)
                        state["interruptChoices"] = {}
                        state.pop("interruptDeadline", None)
                    else:
                        state.pop("pausedRun", None)
                        _paused_rooms.discard(room_code)
                        state.pop("interruptChoices", None)
                        state.pop("interruptDeadline", None)
                    await save_room(room_code, state)
                    after_state = copy.deepcopy(state)
                    resolved_at = time.perf_counter()

            if retry:
                await asyncio.sleep(RESUME_RETRY_DELAY_SECONDS)
                continue
            break

        if next_paused_state is not None:
            await _announce_paused_run(room_code, after_state)
            broadcast_at = time.perf_counter()
        else:
            await manager.broadcast(room_code, {
                "type": "world_resumed",
                "runId": run_id,
                "version": version,
            })
            broadcast_at = time.perf_counter()
            await _complete_round(room_code)
        narration_timing = {
            "room": room_code,
            "run_id": run_id,
            "version": version,
            "time_to_resolve_ms": round(
                ((resolved_at or time.perf_counter()) - resume_started) * 1000,
                3,
            ),
            "time_to_broadcast_ms": round(
                (broadcast_at - (resolved_at or broadcast_at)) * 1000,
                3,
            ),
            "broadcast_type": (
                "world_paused" if next_paused_state is not None else "world_resumed"
            ),
        }
        narration_batch = (
            before_state,
            after_state,
            resolved_pending,
            records,
            narration_timing,
        )
    except Exception as error:
        logger.exception(
            "Failed to resume paused run for room %s (runId=%s, version=%s): %s",
            room_code,
            run_id,
            version,
            error,
        )
        raise
    finally:
        if owns_resume_guard:
            _resume_in_progress.discard(room_code)
            if owns_round_processing:
                _round_processing.discard(room_code)
            await _maybe_start_round(room_code)
    if narration_batch is not None:
        _queue_resolved_encounters(
            room_code,
            narration_batch[0],
            narration_batch[1],
            narration_batch[2],
            narration_batch[3],
            narration_batch[4],
        )


async def handle_decision(room_code: str, websocket: WebSocket, msg: dict):
    slot = manager.slot_for(room_code, websocket)
    player_text = msg.get("text") or ""
    text = player_text.strip()
    requested_slot = msg.get("slot")
    if slot is None:
        await websocket.send_json({"type": "error", "message": "Claim a player slot before playing."})
        return
    if requested_slot != slot:
        await websocket.send_json({"type": "error", "message": "You can only act as your own player."})
        return
    if not text:
        return

    target_slot = msg.get("target_slot")
    if target_slot is not None:
        if target_slot not in VALID_PLAYERS:
            await websocket.send_json({"type": "error", "message": "Invalid target player."})
            return
        if target_slot == slot:
            await websocket.send_json({"type": "error", "message": "You cannot interact with yourself."})
            return

    should_start = False
    submitted_slots: list[int] = []
    waiting_on: list[int] = []
    state_to_broadcast = None
    async with get_room_lock(room_code):
        state = get_room(room_code)
        if state is None:
            return
        if isinstance(state.get("pausedRun"), dict):
            await websocket.send_json({
                "type": "error",
                "message": "The world is paused while interrupted players choose.",
            })
            return
        pending = state.setdefault("pendingDecisions", {})
        if str(slot) in pending:
            await websocket.send_json({"type": "error", "message": "You already submitted this round."})
            return
        pending[str(slot)] = {
            "text": text,
            "original_text": player_text,
            "target": target_slot,
            "round": int(state.get("roundNumber", 1)),
        }
        claimed_slots = manager.claimed_slots(room_code)
        waiting_on = sorted(claimed_slots - {int(item) for item in pending})
        submitted_slots = sorted(
            int(item)
            for item in pending
            if str(item).isdigit()
        )
        should_start = bool(claimed_slots) and not waiting_on and room_code not in _round_processing
        if should_start:
            _round_processing.add(room_code)
            timeout_task = _round_timeout_tasks.pop(room_code, None)
            if timeout_task is not None:
                timeout_task.cancel()
            decisions = {item: pending[str(item)] for item in claimed_slots}
            state["pendingDecisions"] = {}
        await save_room(room_code, state)
        state_to_broadcast = copy.deepcopy(state)

    await broadcast_state(room_code, state_to_broadcast)
    await manager.broadcast(room_code, {
        "type": "round_status",
        "roundNumber": state_to_broadcast.get("roundNumber", 1),
        "waitingOn": waiting_on,
        "submitted": submitted_slots,
    })
    if should_start:
        asyncio.create_task(_run_round(room_code, decisions))
    elif room_code not in _round_timeout_tasks and room_code not in _round_processing:
        round_number = int(state.get("roundNumber", 1))
        _round_timeout_tasks[room_code] = asyncio.create_task(_round_timeout(room_code, round_number))


async def _process_decision(room_code: str, websocket: WebSocket, msg: dict):
    stage_timings: dict[str, float] = {
        "parse": 0.0,
        "engine": 0.0,
        "narration": 0.0,
        "summary": 0.0,
    }
    turn_started = time.perf_counter()
    slot = manager.slot_for(room_code, websocket)
    with track_request_counts() as request_counts:
        try:
            return await _process_decision_turn(
                room_code,
                websocket,
                msg,
                stage_timings,
            )
        finally:
            append_debug_log(json.dumps({
                "event": "player_turn_llm_usage",
                "room": room_code,
                "slot": slot,
                "duration_ms": round(
                    (time.perf_counter() - turn_started) * 1000,
                    3,
                ),
                "stage_timings_ms": stage_timings,
                "requests_by_purpose": {
                    purpose: request_counts.get(purpose, 0)
                    for purpose in ("parse", "narration", "summary")
                },
                "requests_total": sum(request_counts.values()),
            }, separators=(",", ":"), ensure_ascii=False))


async def _process_decision_turn(
    room_code: str,
    websocket: WebSocket,
    msg: dict,
    stage_timings: dict[str, float],
):
    slot = manager.slot_for(room_code, websocket)
    text = (msg.get("text") or "").strip()
    player_text = msg.get("original_text", msg.get("text") or "")
    requested_slot = msg.get("slot")

    if slot is None:
        await websocket.send_json({"type": "error", "message": "Claim a player slot before playing."})
        return
    if requested_slot != slot:
        await websocket.send_json({"type": "error", "message": "You can only act as your own player."})
        return
    if not text:
        return

    target_slot = msg.get("target_slot")
    if target_slot is not None:
        if target_slot not in VALID_PLAYERS:
            await websocket.send_json({"type": "error", "message": "Invalid target player."})
            return
        if target_slot == slot:
            await websocket.send_json({"type": "error", "message": "You cannot interact with yourself."})
            return

    snapshot = get_room(room_code)
    if snapshot is None:
        return

    actor_id = f"player_{slot}"
    snapshot_world = WorldState.from_room_state(snapshot)
    snapshot_player = snapshot["players"][str(slot)]
    action = None
    parse_error = None
    raw_parse_response = None
    exception_raw_response = None
    parse_feasibility = "grounded"
    parse_started = time.perf_counter()
    if text.casefold() == "wait and observe":
        action = StructuredAction(
            actionId=f"wait-and-observe-{slot}-{snapshot.get('roundNumber', 1)}",
            actionType="resource_policy",
            actor=actor_id,
            target="settlement",
            parameters={
                "policy": {
                    "focus": "conservation and observation",
                    "commitmentDays": STRATEGIC_PERIOD_DAYS,
                    "startDay": snapshot_world.currentDay,
                },
            },
        )
    else:
        (
            action,
            parse_error,
            raw_parse_response,
            parse_feasibility,
            exception_raw_response,
        ) = await _parse_action_with_llm(
            slot,
            actor_id,
            snapshot,
            text,
            interaction_target=target_slot,
            room_code=room_code,
        )
    stage_timings["parse"] = round(
        (time.perf_counter() - parse_started) * 1000,
        3,
    )

    fallback_used = False
    fallback_reason = None
    if action is None:
        action = StructuredAction(
            actionId=f"policy-fallback-{slot}-{snapshot.get('roundNumber', 1)}",
            actionType="resource_policy",
            actor=actor_id,
            target="settlement",
            parameters={
                "policy": {
                    "focus": text,
                    "commitmentDays": STRATEGIC_PERIOD_DAYS,
                    "startDay": snapshot_world.currentDay,
                },
            },
        )
        fallback_used = True
        fallback_reason = parse_error or "AI parse did not produce a usable action."

    if exception_raw_response:
        append_debug_log(json.dumps({
            "event": "player_command_parse_error",
            "room": room_code,
            "slot": slot,
            "provider_response": exception_raw_response,
        }, ensure_ascii=False, separators=(",", ":")))
    _log_player_command_parse(
        room_code,
        slot,
        player_text,
        raw_parse_response,
        action,
        fallback_used,
        fallback_reason,
        feasibility=parse_feasibility,
    )

    summary_text = None
    next_turn = int(snapshot_player.get("turnCount", 0)) + 1
    summary_started = time.perf_counter()
    if next_turn % 10 == 0 and snapshot_player.get("recap"):
        summary_prompt = build_story_summary_prompt(
            slot,
            snapshot_player.get("storySummary", ""),
            snapshot_player["recap"][:-6] or snapshot_player["recap"],
        )
        try:
            candidate_summary = await call_narrator(
                summary_prompt,
                "",
                purpose="summary",
                room_code=room_code,
            )
            if candidate_summary:
                summary_text = candidate_summary.strip()
        except NarratorError as exc:
            append_debug_log(json.dumps({
                "event": "story_summary_error",
                "room": room_code,
                "slot": slot,
                "kind": exc.kind,
                "status_code": exc.status_code,
            }, separators=(",", ":")))
    stage_timings["summary"] = round(
        (time.perf_counter() - summary_started) * 1000,
        3,
    )

    narration_room_state = snapshot
    if summary_text:
        narration_room_state = json.loads(json.dumps(snapshot))
        narration_room_state["players"][str(slot)]["storySummary"] = summary_text
        narration_room_state["worldEra"] = summary_text

    engine_started = time.perf_counter()
    preview_engine = SimulationEngine(seed=_seed_from_code(room_code))
    preview_result = _apply_live_action(preview_engine, snapshot_world, action)
    preview_engine.apply_rest_recovery(preview_result, action.actor)
    apply_action_yield(snapshot_world, preview_result, action)
    preview_tick = WorldTick(seed=_seed_from_code(room_code), rules="current")
    if preview_result.encounterOccurred:
        preview_tick.resolve_encounter_after_action(
            snapshot_world,
            preview_result,
            action,
            seed=_seed_from_code(room_code),
        )
    period_preview = None
    if action.actionType in SimulationEngine.POLICY_ACTIONS:
        policy = action.parameters.get("policy", {})
        commitment_days = max(
            1,
            int(policy.get("commitmentDays", STRATEGIC_PERIOD_DAYS))
            if isinstance(policy, dict)
            else STRATEGIC_PERIOD_DAYS,
        )
        preview_world = WorldState.from_dict(preview_result.updatedWorldState)
        period_preview = preview_tick.advance(
            preview_world,
            WorldEventQueue(),
            hours=24 * commitment_days,
        )
        narration_room_state = copy.deepcopy(narration_room_state)
        narration_room_state["strategicPeriodOutcome"] = copy.deepcopy(preview_tick.last_period_outcome)
        narration_room_state["worldContext"] = [
            *narration_room_state.get("worldContext", [])[-5:],
            *[
                {"day": event.get("day"), "summary": event.get("summary")}
                for event in period_preview.activeEvents[-4:]
                if event.get("type") in {"faction_action", "food_shortage", "tick"}
            ],
        ]
    stage_timings["engine"] = round(
        (time.perf_counter() - engine_started) * 1000,
        3,
    )
    ai_narration_prompt = _build_ai_narration_prompt(
        slot, narration_room_state, action, preview_result, text, interaction_target=target_slot
    )

    narrative = None
    narration_payload = None
    narration_error = None
    narration_started = time.perf_counter()
    try:
        raw_narrative = await call_narrator(
            ai_narration_prompt,
            "",
            purpose="narration",
            room_code=room_code,
        )
        narrative, narration_payload = parse_reply(
            raw_narrative,
            room_code=room_code,
        )
    except NarratorError as exc:
        narrative = None
        narration_payload = None
        narration_error = exc
    stage_timings["narration"] = round(
        (time.perf_counter() - narration_started) * 1000,
        3,
    )

    if narration_error is not None and not narrative:
        append_debug_log(json.dumps({
            "event": "narration_error",
            "room": room_code,
            "slot": slot,
            "kind": narration_error.kind,
            "status_code": narration_error.status_code,
            "finish_reason": narration_error.finish_reason,
        }, separators=(",", ":")))
    narration_fallback_used = not bool(narrative)

    async with get_room_lock(room_code):
        state = get_room(room_code)
        if state is None:
            return
        if summary_text:
            state["worldEra"] = summary_text
        player_state = state["players"][str(slot)]
        player_state.setdefault("pendingEvents", [])
        player_state["pendingEvents"] = []
        player_state["log"].append({"role": "player", "text": text})
        current_turn = int(player_state.get("turnCount", 0)) + 1
        player_state["turnCount"] = current_turn
        if summary_text and current_turn == next_turn and current_turn > int(player_state.get("storySummaryTurn", 0)):
            player_state["storySummary"] = summary_text
            player_state["storySummaryTurn"] = current_turn

        if target_slot is not None:
            state.setdefault("interactions", [])
            state["interactions"].append({"actor": slot, "target": target_slot, "text": text})
            state["interactions"] = state["interactions"][-20:]
            player_state["log"].append({
                "role": "system",
                "text": f"You attempt to interact with Player {target_slot}.",
            })

        unknown_note = check_unknown_mention(text)
        if unknown_note:
            player_state["log"].append({"role": "system", "text": unknown_note})
        if exception_raw_response:
            player_state["log"].append({
                "role": "system",
                "text": "The action parser was unavailable this turn. A fallback action was applied.",
            })
        elif fallback_used:
            player_state["log"].append({
                "role": "system",
                "text": "The action parser could not interpret that request. A fallback action was applied.",
            })

        actual_engine_started = time.perf_counter()
        world_state = WorldState.from_room_state(state)
        previous_day = world_state.currentDay
        engine = SimulationEngine(seed=_seed_from_code(room_code))
        result = _apply_live_action(engine, world_state, action)
        engine.apply_rest_recovery(result, action.actor)
        apply_action_yield(world_state, result, action)
        if result.encounterOccurred:
            WorldTick(
                seed=_seed_from_code(room_code),
                rules="current",
            ).resolve_encounter_after_action(
                world_state,
                result,
                action,
                seed=_seed_from_code(room_code),
            )

        if not narrative:
            player_known_info = {
                "location": player_state["facts"].get("location"),
                "knownNearbyLocations": player_state["facts"].get("knownNearbyLocations", []),
                "recap": player_state.get("recap", []),
                "relationships": world_state.relationships,
            }
            narrative = narrate_simulation_result(world_state.to_dict(), action, result, player_known_info)
            player_state["log"].append({
                "role": "system",
                "text": "The narrator was unavailable this turn. Your action was applied; see your stats and the period summary.",
            })

        player_state["log"].append({
            "role": "narrator",
            "text": narrative,
            "rejected": result.rejected,
            "rejectionReason": result.rejectionReason,
            "physicallyImpossible": result.physicallyImpossible,
            "fallback": narration_fallback_used,
        })
        merge_state(state, slot, narration_payload)

        if target_slot is not None:
            relationship_event = _RELATIONSHIP_EVENT_BY_ACTION.get(action.actionType, "order")
            relationship = _relationship_system.apply_event(
                result.updatedWorldState,
                actor_id,
                f"player_{target_slot}",
                relationship_event,
                severity=max(1, int(result.encounterProbability * 3)),
            )
            if relationship:
                player_state["log"].append({
                    "role": "system",
                    "text": (
                        f"Player {target_slot}'s trust in you shifts to "
                        f"{relationship.get('trust', 0.5):.2f} "
                        f"(loyalty {relationship.get('loyalty', 0.5):.2f}, "
                        f"resentment {relationship.get('resentment', 0.0):.2f})."
                    ),
                })

        state["world_state"] = result.updatedWorldState
        resolved_target_slot = _resolved_target_slot(action, target_slot)
        if resolved_target_slot is not None and not result.rejected:
            target_player = state["players"].get(str(resolved_target_slot))
            if target_player is not None:
                target_player.setdefault("pendingEvents", []).append({
                    "from": slot,
                    "summary": f"Player {slot} acts regarding you and says: {text}",
                })
                target_player["pendingEvents"] = target_player["pendingEvents"][-20:]
        new_day = state["world_state"].get("currentDay", 1)
        policy_days = 0
        if action.actionType in SimulationEngine.POLICY_ACTIONS:
            policy = action.parameters.get("policy", {})
            if isinstance(policy, dict):
                policy_days = max(1, int(policy.get("commitmentDays", STRATEGIC_PERIOD_DAYS)))
        if (new_day > previous_day or policy_days) and not msg.get("defer_period_tick"):
            days_passed = policy_days or (new_day - previous_day)
            tick = WorldTick(seed=_seed_from_code(room_code), rules="current")
            queue = WorldEventQueue()
            ticked_world = WorldState.from_dict(state["world_state"])
            ticked_world = tick.advance(ticked_world, queue, hours=24 * days_passed, room_state=state)
            state["world_state"] = ticked_world.to_dict()

            world_context = state.setdefault("worldContext", [])
            while queue.has_pending_events():
                event = queue.next_event()
                if event:
                    world_context.append({"day": event["day"], "summary": event["summary"]})
            state["worldContext"] = world_context[-8:]

            notable_events = [
                event for event in ticked_world.activeEvents[-6:]
                if event.get("type") in {"food_shortage", "faction_action"}
            ]
            for room_player in state["players"].values():
                for event in notable_events:
                    room_player["log"].append({"role": "system", "text": f"[World] {event.get('summary')}"})

        stage_timings["engine"] = round(
            stage_timings["engine"]
            + (time.perf_counter() - actual_engine_started) * 1000,
            3,
        )
        await save_room(room_code, state)
        await broadcast_state(room_code, state)

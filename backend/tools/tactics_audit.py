from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import NormalDist
from typing import Any

import tools.harness as harness
from encounter_resolution import (
    apply_pending_encounter,
    get_ambient_plan_quality_factor,
    get_available_tactical_options,
    get_default_tactical_option_id,
    preview_tactical_options,
    resolve_pending_encounter,
)
from probability_config import PLAN_MODIFIER_CAP
from tactical_options import TacticalOption, load_tactical_options
from tactical_bot_scoring import tactical_option_score_adjustment
from world_state import WorldState
from world_tick import PendingEncounter, WorldTick


BACKEND_DIR = Path(__file__).resolve().parents[1]
ENCOUNTER_CONTENT_PATH = BACKEND_DIR / "content" / "encounter_outcomes.json"
PLAN_BOTS = ("careful", "careful_planned", "careful_sloppy")
AUDIT_BOTS = (*PLAN_BOTS, "best_response")
MONTE_CARLO_ENCOUNTERS = 20_000
AUDIT_GRID_AXES = (
    (20, 60, 100),
    (10, 50, 100),
    (0, 50, 90),
    (0, 3, 5),
    (0, 2, 4),
    (3, 9, 14, 19, 22),
    (-0.5, 0.0, 0.3, 0.7),
    (0, 2),
)
WORDING_FLAGS = {
    "stay_hidden",
    "ambush",
    "take_cover",
    "escape",
    "steady_breath",
}


def _read_encounter_content() -> dict[str, Any]:
    with ENCOUNTER_CONTENT_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sign_effect(value: float) -> str:
    if value > 0:
        return "hurts"
    if value < 0:
        return "helps"
    return "neutral"


def _print_sign_audit(
    encounter_content: dict[str, Any],
    tactical_content: Any,
) -> None:
    print("SIGN / WORDING AUDIT")
    print("Effect follows resolved delta: positive=hurts, negative=helps.")
    rows: list[tuple[str, str, str, str]] = []
    for modifier in encounter_content["modifiers"]:
        value = float(modifier.get("delta", modifier.get("per_unit", 0.0)))
        effect = _sign_effect(value)
        if modifier.get("input") == "plan_quality":
            effect = f"{effect} as plan_quality rises"
        elif "per_unit" in modifier:
            effect = f"{effect} as {modifier['input']} rises"
        rows.append((
            modifier["id"],
            f"delta={modifier['delta']}" if "delta" in modifier
            else f"per_unit={modifier['per_unit']}",
            effect,
            modifier["explanation"],
        ))
    for option in tactical_content.options:
        for modifier in option.modifiers:
            value = float(modifier.delta or modifier.per_unit or 0.0)
            effect = _sign_effect(value)
            if modifier.input == "plan_quality":
                effect = f"{effect} as plan_quality rises"
            elif modifier.per_unit is not None:
                effect = f"{effect} as {modifier.input} rises"
            if modifier.condition is not None:
                effect += f" when {modifier.input} {modifier.condition} {modifier.threshold:g}"
            rows.append((
                f"{option.id}.{modifier.id}",
                f"delta={modifier.delta}" if modifier.delta is not None
                else f"per_unit={modifier.per_unit}",
                effect,
                modifier.explanation,
            ))
    for identifier, value, effect, explanation in rows:
        flag = " FLAG" if identifier.rsplit(".", 1)[-1] in WORDING_FLAGS else ""
        print(f"{identifier}\t{value}\t{effect}{flag}\t{explanation}")


def _scenario(
    *,
    health: int,
    stamina: int,
    hunger: int,
    noise: int,
    danger: int,
    hour: int,
    plan_quality: float,
    companions: int,
    action_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    location_id = "audit_location"
    world = {
        "currentDay": 1,
        "currentTime": f"{hour:02d}:00",
        "players": [{
            "id": "player_1",
            "health": health,
            "stamina": stamina,
            "hunger": hunger,
            "stress": 0,
            "thirst": 50,
            "location": location_id,
            "inventory": [],
            "entities": {
                "companions": [
                    {"id": f"companion_{index}"}
                    for index in range(companions)
                ],
            },
            "statusEffects": [],
        }],
        "locations": [{
            "id": location_id,
            "dangerLevel": danger,
            "noise": noise,
            "flags": {"fortified": True},
        }],
        "resources": {
            "food": 1,
            "ammunition": 1,
            "building_materials": 1,
            "water": 1,
        },
        "discoveredInformation": [],
    }
    pending = {
        "playerId": "player_1",
        "actionId": action_id,
        "actionType": "search",
        "target": location_id,
        "parameters": {},
        "day": 1,
        "time": f"{hour:02d}:00",
        "seed": 1,
        "planQuality": plan_quality,
    }
    return pending, world


def _expected_stress_cost(
    option: TacticalOption,
    probabilities: dict[str, float],
) -> float:
    return sum(
        sum(probabilities.get(name, 0.0) for name in follow_up.on_outcome)
        * max(0.0, float(effect.amount or 0.0))
        for follow_up in option.follow_up_effects
        for effect in follow_up.effects
        if (
            effect.type == "change_stat"
            and effect.target == "actor"
            and effect.stat == "stress"
        )
    )


def _encounter_context(
    world: dict[str, Any],
    player_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    player = next(
        (
            candidate
            for candidate in world.get("players", [])
            if candidate.get("id") == player_id
        ),
        {},
    )
    location_id = player.get("location")
    location = next(
        (
            candidate
            for candidate in world.get("locations", [])
            if candidate.get("id") == location_id
        ),
        {},
    )
    return player, location


def _best_response_score(
    option: TacticalOption,
    probabilities: dict[str, float],
    *,
    player_stats: dict[str, Any] | None = None,
    location_stats: dict[str, Any] | None = None,
) -> tuple[float, int, int, int, str]:
    severity = (
        probabilities.get("close_call", 0.0)
        + 2.0 * probabilities.get("hurt", 0.0)
        + 3.0 * probabilities.get("serious", 0.0)
    )
    severity += _expected_stress_cost(option, probabilities) * 0.001
    severity += tactical_option_score_adjustment(
        option,
        probabilities,
        player_stats=player_stats,
        location_stats=location_stats,
    )
    return (
        severity,
        option.costs.stamina,
        option.costs.noise,
        len(option.costs.items),
        option.id,
    )


def _audit_grid(
    tactical_content: Any,
) -> dict[str, Any]:
    dimensions = product(*AUDIT_GRID_AXES)
    options = [
        option for option in tactical_content.options
        if option.status == "live"
    ]
    deltas: dict[str, list[float]] = defaultdict(list)
    injury_rates: dict[str, list[float]] = defaultdict(list)
    effects: dict[str, Counter[str]] = defaultdict(Counter)
    available_counts: Counter[str] = Counter()
    beats_hold: Counter[str] = Counter()
    best_choice_counts: Counter[str] = Counter()
    situation_count = 0

    for index, values in enumerate(dimensions):
        health, stamina, hunger, noise, danger, hour, quality, companions = values
        pending, world = _scenario(
            health=health,
            stamina=stamina,
            hunger=hunger,
            noise=noise,
            danger=danger,
            hour=hour,
            plan_quality=quality,
            companions=companions,
            action_id=f"tactics-audit-{index}",
        )
        player_stats, location_stats = _encounter_context(
            world,
            str(pending["playerId"]),
        )
        situation_count += 1
        available = get_available_tactical_options(pending, world)
        available_ids = {item["id"] for item in available}
        for option_id in available_ids:
            available_counts[option_id] += 1

        previews = {
            item["id"]: item["effect"]
            for item in preview_tactical_options(pending, world)
        }
        scores: dict[str, tuple[float, int, int, int, str]] = {}
        for option in options:
            outcome, reason = resolve_pending_encounter(
                pending,
                world,
                chosen_option=option.id,
            )
            if reason is not None or outcome is None:
                raise RuntimeError(
                    f"Grid option {option.id!r} unexpectedly unavailable: {reason}"
                )
            delta = sum(
                float(item["delta"])
                for item in outcome.modifiers
                if item["source"] == f"tactic:{option.id}"
            )
            deltas[option.id].append(delta)
            injury_rates[option.id].append(
                outcome.probabilities.get("hurt", 0.0)
                + outcome.probabilities.get("serious", 0.0)
            )
            effects[option.id][previews[option.id]] += 1
            scores[option.id] = _best_response_score(
                option,
                outcome.probabilities,
                player_stats=player_stats,
                location_stats=location_stats,
            )

        hold_score = scores["hold"]
        best_choice = min(scores, key=scores.__getitem__)
        best_choice_counts[best_choice] += 1
        for option_id, score in scores.items():
            if option_id != "hold" and option_id in available_ids and score < hold_score:
                beats_hold[option_id] += 1

    print(
        "\nGRID AUDIT"
        "\nGrid size: "
        f"{situation_count:,} situations; requirements assumed supplied "
        "(food, ammunition, building materials, fortified location)."
    )
    print(
        "option\tmin\tmedian\tmax\thelps\tneutral\thurts\tavailable\t"
        "beats-hold\tbest-response-choice\tinjury-range\tcosts"
    )
    for option in options:
        values = sorted(deltas[option.id])
        counts = effects[option.id]
        total = len(values)
        costs = option.costs
        item_cost = ",".join(costs.items) or "-"
        print(
            f"{option.id}\t{min(values):+.4f}\t"
            f"{statistics.median(values):+.4f}\t{max(values):+.4f}\t"
            f"{100 * counts['helps'] / total:.1f}%\t"
            f"{100 * counts['neutral'] / total:.1f}%\t"
            f"{100 * counts['hurts'] / total:.1f}%\t"
            f"{100 * available_counts[option.id] / situation_count:.1f}%\t"
            f"{100 * beats_hold[option.id] / available_counts[option.id] if available_counts[option.id] else 0.0:.1f}%\t"
            f"{100 * best_choice_counts[option.id] / situation_count:.1f}%\t"
            f"{100 * min(injury_rates[option.id]):.1f}-"
            f"{100 * max(injury_rates[option.id]):.1f}%\t"
            f"stamina={costs.stamina}, items={item_cost}, noise={costs.noise}"
        )
    print("\nGrid dominance over hold using best_response's score tuple:")
    for option in options:
        if option.id != "hold":
            available_count = available_counts[option.id]
            print(
                f"{option.id}\t"
                f"{100 * beats_hold[option.id] / available_count if available_count else 0.0:.1f}% "
                f"({beats_hold[option.id]}/{available_count} available situations)"
            )
    ambush_available = available_counts["ambush"]
    print(
        "\nCONTROLLED AMBUSH SCENARIO: ammunition=1 and fortified=true; "
        f"ambush available in {ambush_available}/{situation_count} situations, "
        f"chosen {best_choice_counts['ambush']}/{ambush_available} "
        f"({100 * best_choice_counts['ambush'] / ambush_available if ambush_available else 0.0:.1f}%)."
    )
    return {
        "situations": situation_count,
        "deltas": deltas,
        "injury_rates": injury_rates,
        "preview_effects": effects,
        "available_counts": available_counts,
        "beats_hold": beats_hold,
        "best_choice_counts": best_choice_counts,
    }


def _monte_carlo_quality(
    encounters_per_condition: int = MONTE_CARLO_ENCOUNTERS,
) -> dict[tuple[str, float], dict[str, int]]:
    if encounters_per_condition <= 0:
        raise ValueError("encounters_per_condition must be positive")
    ambient_factor = get_ambient_plan_quality_factor()
    results: dict[tuple[str, float], dict[str, int]] = {}
    qualities = (0.0, 0.3, 1.0, -0.75)
    for encounter_type in ("primary", "ambient"):
        for quality in qualities:
            effective_quality = quality * ambient_factor if encounter_type == "ambient" else quality
            injuries = 0
            for seed in range(1, encounters_per_condition + 1):
                pending, world = _scenario(
                    health=100,
                    stamina=100,
                    hunger=50,
                    noise=0,
                    danger=0,
                    hour=14,
                    plan_quality=effective_quality,
                    companions=0,
                    action_id=f"{encounter_type}-quality-monte-carlo",
                )
                pending["seed"] = seed
                pending["isAmbient"] = encounter_type == "ambient"
                outcome, reason = resolve_pending_encounter(
                    pending,
                    world,
                    chosen_option="hold",
                )
                if reason is not None or outcome is None:
                    raise RuntimeError(
                        f"Monte Carlo encounter failed to resolve: {reason}"
                    )
                injuries += int(outcome.outcome in {"hurt", "serious"})
            results[(encounter_type, quality)] = {
                "injuries": injuries,
                "encounters": encounters_per_condition,
            }

    print(
        "\nD1 PLAN-QUALITY MONTE CARLO: "
        f"{encounters_per_condition:,} encounters per condition; "
        "same scenario and seed sequence within each encounter type."
    )
    print("type\tinput_quality\teffective_quality\thurt+serious")
    for encounter_type in ("primary", "ambient"):
        for quality in qualities:
            effective_quality = quality * ambient_factor if encounter_type == "ambient" else quality
            counts = results[(encounter_type, quality)]
            print(
                f"{encounter_type}\t{quality:+.2f}\t{effective_quality:+.3f}\t"
                f"{counts['injuries']}/{counts['encounters']} "
                f"({100 * counts['injuries'] / counts['encounters']:.2f}%)"
            )
    careful_injuries = (
        results[("primary", 0.0)]["injuries"]
        + results[("ambient", 0.0)]["injuries"]
    )
    planned_injuries = (
        results[("primary", 1.0)]["injuries"]
        + results[("ambient", 1.0)]["injuries"]
    )
    total_encounters = 2 * encounters_per_condition
    print(
        "Balanced planned-vs-careful difference (equal primary/ambient mix): "
        f"{100 * (planned_injuries - careful_injuries) / total_encounters:+.2f} "
        "percentage points."
    )
    return results


def _monte_carlo_option_grid(
    tactical_content: Any,
    encounters_per_option: int = MONTE_CARLO_ENCOUNTERS,
) -> dict[str, Any]:
    if encounters_per_option <= 0:
        raise ValueError("encounters_per_option must be positive")
    grid_situations = list(product(*AUDIT_GRID_AXES))
    options = [
        option for option in tactical_content.options
        if option.status == "live"
    ]
    option_by_id = {option.id: option for option in options}
    injury_counts: Counter[str] = Counter()
    availability_counts: Counter[str] = Counter()
    beats_hold_counts: Counter[str] = Counter()
    chosen_counts: Counter[str] = Counter()
    hold_injury_counts: Counter[str] = Counter()
    sample_index = 0

    while any(
        availability_counts[option.id] < encounters_per_option
        for option in options
    ):
        sample_digest = hashlib.sha256(
            f"tactics-grid-monte-carlo:{sample_index}".encode("utf-8")
        ).digest()
        sample_index_in_grid = int.from_bytes(sample_digest[:8], "big") % len(
            grid_situations
        )
        values = grid_situations[sample_index_in_grid]
        health, stamina, hunger, noise, danger, hour, quality, companions = values
        pending, world = _scenario(
            health=health,
            stamina=stamina,
            hunger=hunger,
            noise=noise,
            danger=danger,
            hour=hour,
            plan_quality=quality,
            companions=companions,
            action_id=f"tactics-grid-monte-carlo-{sample_index}",
        )
        player_stats, location_stats = _encounter_context(
            world,
            str(pending["playerId"]),
        )
        pending["seed"] = sample_index + 1
        sample_index += 1
        available_ids = {
            entry["id"]
            for entry in get_available_tactical_options(pending, world)
        }
        outcomes = {}
        scores = {}
        for option_id in available_ids:
            option_outcome, reason = resolve_pending_encounter(
                pending,
                world,
                chosen_option=option_id,
            )
            if reason is not None or option_outcome is None:
                raise RuntimeError(
                    f"Monte Carlo grid option {option_id!r} failed: {reason}"
                )
            outcomes[option_id] = option_outcome
            availability_counts[option_id] += 1
            injury_counts[option_id] += int(
                option_outcome.outcome in {"hurt", "serious"}
            )
            scores[option_id] = _best_response_score(
                option_by_id[option_id],
                option_outcome.probabilities,
                player_stats=player_stats,
                location_stats=location_stats,
            )
        hold_injury = int(outcomes["hold"].outcome in {"hurt", "serious"})
        for option_id in available_ids:
                hold_injury_counts[option_id] += hold_injury
        hold_score = scores["hold"]
        chosen_counts[min(scores, key=scores.__getitem__)] += 1
        for option_id, score in scores.items():
            if option_id != "hold" and score < hold_score:
                beats_hold_counts[option_id] += 1

    print(
        "\nD1 TACTICAL OPTION MONTE CARLO: "
        f"{encounters_per_option:,} available encounters per option, "
        f"from {sample_index:,} paired situations sampled from the audit grid; "
        "costs and expected follow-up values included in beats-hold scores."
    )
    print(
        "option\tavailable\toption injury%\thold injury%\t"
        "beats hold\tbest-response choice when available"
    )
    for option in options:
        count = availability_counts[option.id]
        print(
            f"{option.id}\t{count:,}\t"
            f"{100 * injury_counts[option.id] / count if count else 0.0:.2f}%\t"
            f"{100 * hold_injury_counts[option.id] / count if count else 0.0:.2f}%\t"
            f"{100 * beats_hold_counts[option.id] / count if count else 0.0:.1f}%\t"
            f"{100 * chosen_counts[option.id] / count if count else 0.0:.1f}%"
        )
    return {
        "encounters_per_option": encounters_per_option,
        "sampled_situations": sample_index,
        "injury_counts": injury_counts,
        "availability_counts": availability_counts,
        "beats_hold_counts": beats_hold_counts,
        "chosen_counts": chosen_counts,
        "hold_injury_counts": hold_injury_counts,
    }


def _selected_option(
    item: PendingEncounter,
    choices: dict[str, Any],
    *,
    use_bot_policy: bool,
    tick: WorldTick,
    world: dict[str, Any],
) -> str:
    supplied = choices.get(item.player_id)
    if isinstance(supplied, dict):
        supplied = supplied.get("ambient" if item.is_ambient else "primary")
    if isinstance(supplied, str):
        return supplied
    if use_bot_policy:
        return tick._choose_tactical_option_for_bot(
            item,
            WorldState.from_dict(world),
        )
    return get_default_tactical_option_id()


def _cap(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _uncapped_modifier_breakdown(
    modifiers: list[dict[str, Any]],
    plan_quality: float,
    option: TacticalOption,
    global_plan_modifier: dict[str, Any],
    modifier_cap: float,
) -> dict[str, Any]:
    source_deltas: dict[str, float] = defaultdict(float)
    for modifier in modifiers:
        source = str(modifier["source"])
        if source != "encounter_modifier_cap":
            source_deltas[source] += float(modifier["delta"])

    raw_total = sum(source_deltas.values())
    raw_plan_delta = plan_quality * float(global_plan_modifier["per_unit"])
    raw_plan_delta += sum(
        plan_quality * float(modifier.per_unit)
        for modifier in option.modifiers
        if modifier.input == "plan_quality"
        and modifier.per_unit is not None
    )
    without_plan = raw_total - raw_plan_delta
    return {
        "raw_total": raw_total,
        "plan_delta": raw_plan_delta,
        "non_plan_delta": without_plan,
        "cap_hit": abs(raw_total) >= modifier_cap - 1e-12,
        "cap_hit_without_plan": abs(without_plan) >= modifier_cap - 1e-12,
        "source_deltas": dict(source_deltas),
    }


def _capture_simulation(
    seeds: int,
    days: int,
    players: int,
) -> tuple[dict[str, Any], dict[str, Any], float, dict[str, list[float]]]:
    plan_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    uncapped_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    availability: dict[str, Counter[str]] = defaultdict(Counter)
    choices: dict[str, Counter[str]] = defaultdict(Counter)
    dominance: dict[str, Counter[str]] = defaultdict(Counter)
    cap_counts: dict[str, Counter[str]] = defaultdict(Counter)
    context_counts: Counter[str] = Counter()
    game_elapsed: dict[str, list[float]] = defaultdict(list)
    completed_games: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tactical_content = load_tactical_options()
    option_by_id = {option.id: option for option in tactical_content.options}
    encounter_content = _read_encounter_content()
    modifier_cap = min(
        PLAN_MODIFIER_CAP,
        max(0.0, float(encounter_content["modifier_cap"])),
    )
    global_plan_modifier = next(
        modifier for modifier in encounter_content["modifiers"]
        if modifier["id"] == "plan_quality"
    )
    original_resolve = WorldTick._resolve_pending_encounters

    def capture_resolve(
        tick: WorldTick,
        world: WorldState,
        pending: list[PendingEncounter],
        slot_records: list[dict[str, Any]],
        decision_choices: dict[str, Any],
        *,
        use_bot_policy: bool,
    ) -> WorldState:
        simulated_world = copy.deepcopy(world._to_dict_shallow())
        for item in sorted(pending, key=lambda encounter: encounter.player_id):
            bot = tick.tactical_option_policy or "unknown"
            pending_data = item.to_dict()
            player_stats, location_stats = _encounter_context(
                simulated_world,
                item.player_id,
            )
            available = get_available_tactical_options(pending_data, simulated_world)
            available_ids = {entry["id"] for entry in available}
            context_counts[bot] += 1
            for option_id in available_ids:
                availability[bot][option_id] += 1
            if bot == "best_response":
                hold_outcome, _ = resolve_pending_encounter(
                    pending_data,
                    simulated_world,
                    chosen_option="hold",
                )
                if hold_outcome is not None:
                    hold_score = _best_response_score(
                        option_by_id["hold"],
                        hold_outcome.probabilities,
                        player_stats=player_stats,
                        location_stats=location_stats,
                    )
                    for option_id in available_ids - {"hold"}:
                        candidate, _ = resolve_pending_encounter(
                            pending_data,
                            simulated_world,
                            chosen_option=option_id,
                        )
                        if candidate is not None and _best_response_score(
                            option_by_id[option_id],
                            candidate.probabilities,
                            player_stats=player_stats,
                            location_stats=location_stats,
                        ) < hold_score:
                            dominance[bot][option_id] += 1

            selected = _selected_option(
                item,
                decision_choices,
                use_bot_policy=use_bot_policy,
                tick=tick,
                world=simulated_world,
            )
            if selected not in available_ids:
                selected = tactical_content.default_option
            choices[bot][selected] += 1

            outcome, reason = resolve_pending_encounter(
                pending_data,
                simulated_world,
                chosen_option=selected,
            )
            if outcome is None or reason is not None:
                continue
            breakdown = _uncapped_modifier_breakdown(
                outcome.modifiers,
                item.plan_quality,
                option_by_id[selected],
                global_plan_modifier,
                modifier_cap,
            )
            cap_counts[bot]["encounters"] += 1
            cap_counts[bot]["cap_hits"] += int(breakdown["cap_hit"])
            uncapped_samples[bot].append({
                **breakdown,
                "ambient": item.is_ambient,
                "chosen": selected,
            })
            updated, apply_reason = apply_pending_encounter(
                simulated_world,
                item.player_id,
                outcome,
            )
            if apply_reason is None:
                simulated_world = updated

            if bot not in PLAN_BOTS:
                continue
            bounded_quality = max(-1.0, min(1.0, item.plan_quality))
            raw_plan_delta = breakdown["plan_delta"]
            no_plan_total = breakdown["non_plan_delta"]
            effective_plan_delta = (
                _cap(breakdown["raw_total"], modifier_cap)
                - _cap(no_plan_total, modifier_cap)
            )
            plan_samples[bot].append({
                "quality": item.plan_quality,
                "raw_delta": raw_plan_delta,
                "effective_delta": effective_plan_delta,
                "ambient": item.is_ambient,
                "injury": outcome.outcome in {"hurt", "serious"},
                "outcome": outcome.outcome,
                "available_count": len(available_ids),
            })
        return original_resolve(
            tick,
            world,
            pending,
            slot_records,
            decision_choices,
            use_bot_policy=use_bot_policy,
        )

    WorldTick._resolve_pending_encounters = capture_resolve
    started = time.perf_counter()

    def capture_completed_game(
        game: dict[str, Any],
        elapsed: float,
        *_counts: int,
    ) -> None:
        _ = _counts
        game_elapsed[game["bot"]].append(elapsed)
        completed_games[game["bot"]].append(game)

    try:
        report, _ = harness.run_play(
            games=seeds,
            days=days,
            players=[players],
            bots=list(AUDIT_BOTS),
            replan=7,
            workers=1,
            lite=True,
            lockstep=True,
            on_game_complete=capture_completed_game,
        )
    finally:
        WorldTick._resolve_pending_encounters = original_resolve
    elapsed = time.perf_counter() - started
    return report, {
        "plan_samples": plan_samples,
        "uncapped_samples": uncapped_samples,
        "availability": availability,
        "choices": choices,
        "dominance": dominance,
        "cap_counts": cap_counts,
        "context_counts": context_counts,
        "completed_games": completed_games,
    }, elapsed, game_elapsed


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _sample_size(p0: float, p1: float, power: float) -> int:
    alpha_z = NormalDist().inv_cdf(0.975)
    difference = abs(p0 - p1)
    if difference <= 0:
        return 0
    if power == 0:
        return math.ceil(
            alpha_z**2
            * (p0 * (1 - p0) + p1 * (1 - p1))
            / difference**2
        )
    beta_z = NormalDist().inv_cdf(power)
    average = (p0 + p1) / 2
    numerator = (
        alpha_z * math.sqrt(2 * average * (1 - average))
        + beta_z
        * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    ) ** 2
    return math.ceil(numerator / difference**2)


def _print_simulation_report(
    report: dict[str, Any],
    captured: dict[str, Any],
    elapsed: float,
    game_elapsed: dict[str, list[float]],
    seeds: int,
    days: int,
    players: int,
) -> None:
    print(
        f"\nLOCKSTEP SAMPLE: {seeds} seeds/variant, K={players}, "
        f"{days} days; runtime={elapsed:.1f}s"
    )
    groups = {
        group["bot"]: group
        for group in report["groups"]
    }
    samples: dict[str, list[dict[str, Any]]] = captured["plan_samples"]
    print("\nHarness pacing by bot:")
    print("bot\tgames\tdays\tworld pause%\tdawn/day/dusk/night\tmean/median gap")
    completed_games = captured["completed_games"]
    for bot in AUDIT_BOTS:
        games_for_bot = completed_games.get(bot, [])
        days_for_bot = [
            day for game in games_for_bot for day in game.get("days", [])
        ]
        day_count = len(days_for_bot)
        pause_days = sum(bool(day.get("pause")) for day in days_for_bot)
        slot_counts = Counter(
            slot
            for day in days_for_bot
            for slot in day.get("pause_slots", [])
        )
        gaps = []
        for game in games_for_bot:
            previous_pause_day = 0
            for day in game.get("days", []):
                if day.get("pause"):
                    gaps.append(int(day["day"]) - previous_pause_day)
                    previous_pause_day = int(day["day"])
        slot_rates = [
            100 * slot_counts[slot] / day_count if day_count else 0.0
            for slot in ("dawn", "day", "dusk", "night")
        ]
        slot_rate_text = "/".join(f"{rate:.2f}%" for rate in slot_rates)
        print(
            f"{bot}\t{len(games_for_bot)}\t{day_count}\t"
            f"{100 * pause_days / day_count if day_count else 0.0:.2f}%\t"
            f"{slot_rate_text}\t"
            f"{statistics.fmean(gaps) if gaps else 0.0:.2f}/"
            f"{statistics.median(gaps) if gaps else 0.0:.2f}"
        )
    print("\nNormal-play encounter cap-hit rates:")
    print("bot\tcap hits / encounters\trate")
    for bot in AUDIT_BOTS:
        counts = captured["cap_counts"].get(bot, {})
        encounters = counts.get("encounters", 0)
        cap_hits = counts.get("cap_hits", 0)
        print(
            f"{bot}\t{cap_hits}/{encounters}\t"
            f"{100 * cap_hits / encounters if encounters else 0.0:.2f}%"
        )
    print("\nUncapped modifier attribution by encounter type:")
    print(
        "bot\ttype\tn\tcap hits\tplan-needed caps\t"
        "mean total [min,max]\tmean plan\tmean non-plan"
    )
    for bot in AUDIT_BOTS:
        entries = captured["uncapped_samples"].get(bot, [])
        for is_ambient, encounter_type in ((False, "primary"), (True, "ambient")):
            group = [entry for entry in entries if entry["ambient"] is is_ambient]
            cap_entries = [entry for entry in group if entry["cap_hit"]]
            totals = [entry["raw_total"] for entry in group]
            plan_needed = sum(
                not entry["cap_hit_without_plan"] for entry in cap_entries
            )
            print(
                f"{bot}\t{encounter_type}\t{len(group)}\t"
                f"{len(cap_entries)} ({100 * len(cap_entries) / len(group) if group else 0.0:.2f}%)\t"
                f"{plan_needed}\t"
                f"{statistics.fmean(totals) if totals else 0.0:+.4f} "
                f"[{min(totals) if totals else 0.0:+.4f},"
                f"{max(totals) if totals else 0.0:+.4f}]\t"
                f"{statistics.fmean(entry['plan_delta'] for entry in group) if group else 0.0:+.4f}\t"
                f"{statistics.fmean(entry['non_plan_delta'] for entry in group) if group else 0.0:+.4f}"
            )
    print("\nMean modifier-source contribution within cap-hit encounters:")
    print("bot\ttype\tcap-hit n\tsource\tmean delta")
    for bot in AUDIT_BOTS:
        entries = captured["uncapped_samples"].get(bot, [])
        for is_ambient, encounter_type in ((False, "primary"), (True, "ambient")):
            cap_entries = [
                entry for entry in entries
                if entry["ambient"] is is_ambient and entry["cap_hit"]
            ]
            sources = sorted({
                source
                for entry in cap_entries
                for source in entry["source_deltas"]
            })
            for source in sources:
                mean_delta = statistics.fmean(
                    entry["source_deltas"].get(source, 0.0)
                    for entry in cap_entries
                )
                print(
                    f"{bot}\t{encounter_type}\t{len(cap_entries)}\t"
                    f"{source}\t{mean_delta:+.4f}"
                )
    harness._print_impact_checks(report)
    harness._print_encounter_outcomes(report)

    print("Plan-quality distribution and contribution at triggered encounters:")
    print("bot\tn\tmean\tp10\tp90\tmean raw delta\tmean effective delta\tinjury%")
    for bot in PLAN_BOTS:
        entries = samples.get(bot, [])
        if not entries:
            print(f"{bot}\t0\tno encounters")
            continue
        qualities = [entry["quality"] for entry in entries]
        injuries = sum(entry["injury"] for entry in entries)
        print(
            f"{bot}\t{len(entries)}\t{statistics.fmean(qualities):.4f}\t"
            f"{_quantile(qualities, 0.1):.4f}\t"
            f"{_quantile(qualities, 0.9):.4f}\t"
            f"{statistics.fmean(entry['raw_delta'] for entry in entries):+.4f}\t"
            f"{statistics.fmean(entry['effective_delta'] for entry in entries):+.4f}\t"
            f"{100 * injuries / len(entries):.1f}%"
        )
        primary = [entry for entry in entries if not entry["ambient"]]
        ambient = [entry for entry in entries if entry["ambient"]]
        if primary:
            print(
                f"  primary={len(primary)} mean_q="
                f"{statistics.fmean(entry['quality'] for entry in primary):.4f}"
            )
        if ambient:
            print(
                f"  ambient={len(ambient)} mean_q="
                f"{statistics.fmean(entry['quality'] for entry in ambient):.4f}"
            )

    print("\nObserved availability and choice counts in captured encounters:")
    best_response_contexts = captured["context_counts"].get("best_response", 0)
    print(
        "bot\toption\tavailable/encounters\tchosen/encounters\t"
        "chosen/available"
    )
    for bot in AUDIT_BOTS:
        total = captured["context_counts"].get(bot, 0)
        for option in load_tactical_options().options:
            available_count = captured["availability"][bot][option.id]
            chosen_count = captured["choices"][bot][option.id]
            print(
                f"{bot}\t{option.id}\t{available_count}/{total} "
                f"({100 * available_count / total if total else 0:.1f}%)\t"
                f"{chosen_count}/{total} "
                f"({100 * chosen_count / total if total else 0:.1f}%)\t"
                f"{chosen_count}/{available_count} "
                f"({100 * chosen_count / available_count if available_count else 0:.1f}%)"
            )
    print("\nObserved best-response dominance after costs:")
    for option in load_tactical_options().options:
        if option.id == "hold":
            continue
        available_count = captured["availability"]["best_response"][option.id]
        wins = captured["dominance"]["best_response"][option.id]
        print(
            f"{option.id}: {wins}/{available_count} available situations "
            f"({100 * wins / available_count if available_count else 0:.1f}%) "
            "beats hold."
        )

    careful_group = groups.get("careful", {})
    planned_group = groups.get("careful_planned", {})
    rates: dict[str, float] = {}
    for bot, group in (
        ("careful", careful_group),
        ("careful_planned", planned_group),
    ):
        encounters = int(group.get("encounters", 0))
        outcome_counts = group.get("encounter_outcome_counts", {})
        injuries = (
            outcome_counts.get("hurt", 0)
            + outcome_counts.get("serious", 0)
        )
        rates[bot] = injuries / encounters if encounters else 0.0
    if rates.get("careful") and rates.get("careful_planned"):
        print(
            "\nObserved hurt+serious: "
            f"careful={rates['careful']:.4f}, "
            f"careful_planned={rates['careful_planned']:.4f}, "
            f"difference={rates['careful_planned'] - rates['careful']:+.4f}"
        )
        for power in (0.0, 0.8):
            required = _sample_size(
                rates["careful"],
                max(0.0, rates["careful"] - 0.04),
                power,
            )
            print(
                f"At a 4-point target and {95}% confidence"
                f"{' with 80% power' if power else ' (power unspecified)'}: "
                f"{required} encounters per comparison arm."
            )
            for bot in PLAN_BOTS:
                observed = len(samples.get(bot, []))
                per_seed = observed / seeds if seeds else 0.0
                needed = math.ceil(required / per_seed) if per_seed else 0
                avg_seconds = (
                    statistics.fmean(game_elapsed[bot])
                    if game_elapsed.get(bot)
                    else 0.0
                )
                print(
                    f"  {bot}: {needed} seeds at {per_seed:.2f} encounters/seed; "
                    f"estimated serial runtime {needed * avg_seconds / 60:.1f} min."
                )
    print(
        f"\nBest-response contexts captured: {best_response_contexts}; "
        f"hold chosen "
        f"{captured['choices']['best_response']['hold']}/"
        f"{best_response_contexts} "
        f"({100 * captured['choices']['best_response']['hold'] / best_response_contexts if best_response_contexts else 0:.1f}%)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only audit of encounter modifiers and tactical options."
    )
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--players", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--skip-simulation", action="store_true")
    args = parser.parse_args()
    if args.seeds <= 0 or args.days <= 0:
        parser.error("--seeds and --days must be positive")

    encounter_content = _read_encounter_content()
    tactical_content = load_tactical_options()
    global_plan_modifier = next(
        modifier for modifier in encounter_content["modifiers"]
        if modifier["id"] == "plan_quality"
    )
    _print_sign_audit(encounter_content, tactical_content)
    _audit_grid(tactical_content)
    _monte_carlo_quality()
    _monte_carlo_option_grid(tactical_content)
    print(
        f"\nCAPS: content modifier_cap={encounter_content['modifier_cap']:.3f}; "
        f"PLAN_MODIFIER_CAP={PLAN_MODIFIER_CAP:.3f}; "
        f"effective combined cap="
        f"{min(PLAN_MODIFIER_CAP, float(encounter_content['modifier_cap'])):.3f}."
    )
    base = encounter_content["base_probabilities"]
    base_injury = float(base["hurt"]) + float(base["serious"])
    cap = min(
        PLAN_MODIFIER_CAP,
        float(encounter_content["modifier_cap"]),
    )
    print(
        f"MECHANIC LIMITS: plan_quality range [-1, 1]; global weight "
        f"{global_plan_modifier['per_unit']:+.3f}/quality. "
        "Tactical plan-quality weights: "
        + ", ".join(
            f"{option.id}={modifier.per_unit:+.3f}"
            for option in tactical_content.options
            for modifier in option.modifiers
            if modifier.input == "plan_quality"
            and modifier.per_unit is not None
        )
    )
    print(
        f"Base hurt+serious={100 * base_injury:.1f}%; theoretical reachable "
        f"range under the +/-{cap:.2f} close_call-to-hurt cap is "
        f"{100 * (base_injury - min(cap, float(base['hurt']))):.1f}-"
        f"{100 * (base_injury + min(cap, float(base['close_call']))):.1f}%."
    )
    if args.skip_simulation:
        return
    report, captured, elapsed, game_elapsed = _capture_simulation(
        args.seeds,
        args.days,
        args.players,
    )
    _print_simulation_report(
        report,
        captured,
        elapsed,
        game_elapsed,
        args.seeds,
        args.days,
        args.players,
    )


if __name__ == "__main__":
    main()

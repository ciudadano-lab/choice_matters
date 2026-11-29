import copy
import itertools

import pytest
from pydantic import ValidationError

from information_layer import InformationLayer
from probability_engine import run_chain
from simulation_engine import SimulationEngine, StructuredAction
from encounter_resolution import (
    apply_pending_encounter,
    get_available_tactical_options,
    get_default_tactical_option_id,
    preview_tactical_options,
    resolve_pending_encounter,
)
from tactical_options import TacticalOption, TacticalOptionsContent, load_tactical_options
from world_state import WorldState
from world_tick import PendingEncounter, WorldTick


def _world():
    return {
        "currentDay": 4,
        "currentTime": "22:00",
        "players": [{
            "id": "player_1",
            "health": 100,
            "stamina": 100,
            "hunger": 50,
            "stress": 10,
            "location": "school",
            "inventory": [],
            "statusEffects": [],
        }],
        "locations": [{
            "id": "school",
            "name": "School",
            "dangerLevel": 0,
            "flags": {},
            "noise": 2,
        }],
        "resources": {
            "food": 3,
            "water": 2,
            "building_materials": 2,
        },
        "discoveredInformation": [],
    }


def _pending():
    return {
        "playerId": "player_1",
        "actionId": "tactical-option-test",
        "actionType": "search",
        "target": "school",
        "parameters": {},
        "day": 4,
        "time": "22:00",
        "seed": 42,
        "planQuality": 0.0,
    }


def _available_ids(world=None):
    return {
        option["id"]
        for option in get_available_tactical_options(_pending(), world or _world())
    }


def _expected_tactical_value(option, outcome, world):
    probabilities = outcome.probabilities
    value = -probabilities["hurt"] - 2 * probabilities["serious"]
    value -= option.costs.stamina * 0.001
    value -= len(option.costs.items) * 0.02
    value -= option.costs.noise * 0.004
    hunger = world["players"][0].get("hunger", 0)
    for follow_up in option.follow_up_effects:
        chance = sum(probabilities[name] for name in follow_up.on_outcome)
        for effect in follow_up.effects:
            amount = effect.amount or 0
            if effect.type == "change_location_stat" and effect.stat == "dangerLevel":
                value -= chance * amount * 0.04
            elif effect.type == "change_location_stat" and effect.stat == "noise":
                value -= chance * amount * 0.004
            elif effect.type == "change_stat" and effect.stat == "health":
                value += chance * amount * 0.01
            elif effect.type == "change_stat" and effect.stat == "hunger":
                value += chance * min(max(hunger, 0), max(-amount, 0)) * 0.002
            elif effect.type == "change_stat" and effect.stat == "stress":
                value -= chance * max(amount, 0) * 0.001
            elif effect.type == "change_resource" and effect.resource == "food":
                value += chance * amount * 0.015
            elif effect.type == "discover_information":
                value += chance * 0.02
            elif effect.type == "set_flag" and effect.flag == "fortified":
                value += chance * 0.015
    return value


def test_tactical_options_content_is_valid_and_default_is_available():
    content = load_tactical_options()

    assert isinstance(content, TacticalOptionsContent)
    assert {option.id for option in content.options if option.status == "live"} == {
        "investigate",
        "hide",
        "ambush",
        "barricade",
        "flee",
        "fight",
        "eat",
        "hold",
    }
    assert get_default_tactical_option_id() == "hold"
    assert "hold" in _available_ids()


def test_available_options_follow_item_stat_and_flag_requirements():
    world = _world()
    options = _available_ids(world)
    assert {"hide", "fight", "barricade", "eat", "hold"}.issubset(options)
    assert "ambush" not in options

    world["players"][0]["stamina"] = 4
    world["resources"]["building_materials"] = 0
    world["resources"]["food"] = 0
    assert _available_ids(world) == {"hold"}

    world["players"][0]["stamina"] = 100
    world["resources"]["ammunition"] = 2
    world["locations"][0]["flags"]["fortified"] = 1
    assert "ambush" in _available_ids(world)
    world["locations"][0]["flags"].pop("fortified")
    assert "ambush" not in _available_ids(world)


def test_tactical_effect_vocabulary_rejects_unknown_effect_types():
    with pytest.raises(ValidationError):
        TacticalOption.model_validate({
            "id": "invalid",
            "label": "Invalid",
            "description": "Invalid option",
            "requirements": {},
            "costs": {},
            "follow_up_effects": [{
                "on_outcome": ["evaded"],
                "effects": [{"type": "unknown_effect"}],
            }],
            "status": "live",
        })
    with pytest.raises(ValidationError):
        TacticalOption.model_validate({
            "id": "invalid",
            "label": "Invalid",
            "description": "Invalid outcome",
            "requirements": {},
            "costs": {},
            "follow_up_effects": [{
                "on_outcome": ["impossible"],
                "effects": [{"type": "change_stat", "target": "actor", "stat": "health", "amount": -1}],
            }],
            "status": "live",
        })


def test_tactical_modifier_is_logged_and_shifts_odds_safely():
    world = _world()
    world["locations"][0]["noise"] = 0
    baseline, reason = resolve_pending_encounter(_pending(), world)
    hidden, hidden_reason = resolve_pending_encounter(
        _pending(),
        world,
        chosen_option="hide",
    )
    repeated, _ = resolve_pending_encounter(
        _pending(),
        world,
        chosen_option="hide",
    )

    assert reason is None
    assert hidden_reason is None
    assert hidden is not None and baseline is not None
    assert hidden == repeated
    assert hidden.probabilities["hurt"] < baseline.probabilities["hurt"]
    assert any(
        modifier["source"] == "tactic:hide"
        for modifier in hidden.modifiers
    )


def test_invalid_or_unavailable_tactical_option_is_rejected():
    world = _world()
    world["players"][0]["stamina"] = 4

    with pytest.raises(ValueError, match="requirements are not met"):
        resolve_pending_encounter(_pending(), world, chosen_option="fight")
    with pytest.raises(ValueError, match="Unknown or unavailable"):
        resolve_pending_encounter(_pending(), world, chosen_option="teleport")


def test_default_and_no_option_preserve_legacy_encounter_outcome():
    world = _world()
    no_option, _ = resolve_pending_encounter(_pending(), world)
    explicit_none, _ = resolve_pending_encounter(
        _pending(),
        world,
        chosen_option=None,
    )
    default, _ = resolve_pending_encounter(
        _pending(),
        world,
        chosen_option=get_default_tactical_option_id(),
    )

    assert no_option == explicit_none == default
    assert no_option is not None
    assert "tacticalOption" not in no_option.to_dict()

def test_legacy_encounter_resolver_accepts_and_applies_a_tactical_option():
    world = _world()
    seed = next(
        candidate
        for candidate in range(1000)
        if SimulationEngine(seed=candidate).apply(
            world,
            StructuredAction(
                actionId="direct-tactical-option",
                actionType="search",
                actor="player_1",
                target="school",
                parameters={"seed": candidate},
            ),
            rules="current",
        ).encounterOccurred
    )
    action = StructuredAction(
        actionId="direct-tactical-option",
        actionType="search",
        actor="player_1",
        target="school",
        parameters={"seed": seed},
    )
    result = SimulationEngine(seed=seed).apply(world, action, rules="current")

    resolved = WorldTick(seed=seed).resolve_encounter_after_action(
        world,
        result,
        action,
        seed=seed,
        chosen_option="hide",
    )

    assert resolved.encounterOutcome["tacticalOption"]["id"] == "hide"
    assert any(
        modifier["source"] == "tactic:hide"
        for modifier in resolved.encounterOutcome["modifiers"]
    )
    assert resolved.updatedWorldState["players"][0]["stamina"] <= 98


def test_barricade_costs_resources_and_adds_temporary_fortification():
    world = _world()
    outcome, reason = resolve_pending_encounter(
        _pending(),
        world,
        chosen_option="barricade",
    )
    assert reason is None and outcome is not None

    updated, apply_reason = apply_pending_encounter(
        copy.deepcopy(world),
        "player_1",
        outcome,
    )

    assert apply_reason is None
    assert updated["resources"]["building_materials"] == 1
    location = updated["locations"][0]
    assert location["flags"]["fortified"] == 1
    assert location["flagExpiries"]["fortified"] == 6
    assert location["noise"] == 3
    assert updated["players"][0]["stamina"] <= 97


def test_flee_stress_cost_applies_for_every_outcome_and_affects_later_chance():
    flee = next(
        option for option in load_tactical_options().options
        if option.id == "flee"
    )
    stress_cost = next(
        follow_up
        for follow_up in flee.follow_up_effects
        if any(effect.stat == "stress" for effect in follow_up.effects)
    )
    assert set(stress_cost.on_outcome) == {
        "evaded",
        "close_call",
        "hurt",
        "serious",
    }

    world = _world()
    world["players"][0]["stress"] = 30
    action = StructuredAction(
        actionId="flee-stress-test",
        actionType="search",
        actor="player_1",
        target="school",
        parameters={},
    )
    before_chance = next(
        step.chance
        for step in run_chain(world, action, seed=7).steps
        if step.kind == "encounter"
    )
    outcome, reason = resolve_pending_encounter(
        _pending(),
        world,
        chosen_option="flee",
    )
    assert reason is None and outcome is not None
    assert any(
        effect["type"] == "change_stat"
        and effect["stat"] == "stress"
        and effect["amount"] == 20
        for effect in outcome.tactic_effects
    )
    updated, apply_reason = apply_pending_encounter(
        world,
        "player_1",
        outcome,
    )
    assert apply_reason is None
    assert updated["players"][0]["stress"] == 50
    after_chance = next(
        step.chance
        for step in run_chain(updated, action, seed=7).steps
        if step.kind == "encounter"
    )
    assert after_chance > before_chance


def test_hide_reduces_noise_and_investigate_records_player_scoped_information():
    world = _world()
    world["players"].append({
        "id": "player_2",
        "health": 100,
        "stamina": 100,
        "location": "school",
        "inventory": [],
    })
    hidden, _ = resolve_pending_encounter(
        _pending(),
        world,
        chosen_option="hide",
    )
    assert hidden is not None
    hidden_world, reason = apply_pending_encounter(
        copy.deepcopy(world),
        "player_1",
        hidden,
    )
    assert reason is None
    assert hidden_world["locations"][0]["noise"] == 1

    investigated, _ = resolve_pending_encounter(
        _pending(),
        world,
        chosen_option="investigate",
    )
    assert investigated is not None
    informed_world, reason = apply_pending_encounter(
        copy.deepcopy(world),
        "player_1",
        investigated,
    )
    assert reason is None
    assert informed_world["discoveredInformation"][0]["player_id"] == "player_1"
    layer = InformationLayer()
    assert layer.get_visible_state(
        informed_world,
        player_id="player_1",
    )["school"]["knownInformation"]
    assert layer.get_visible_state(
        informed_world,
        player_id="player_2",
    )["school"]["knownInformation"] == []


def test_eat_consumes_food_and_reduces_hunger():
    world = _world()
    outcome, reason = resolve_pending_encounter(
        _pending(),
        world,
        chosen_option="eat",
    )
    assert reason is None and outcome is not None

    updated, apply_reason = apply_pending_encounter(
        copy.deepcopy(world),
        "player_1",
        outcome,
    )

    assert apply_reason is None
    assert updated["resources"]["food"] == 2
    assert updated["players"][0]["hunger"] == 40


def test_harness_bots_use_simple_deterministic_tactical_policies():
    world = _world()
    pending = PendingEncounter.from_dict({
        **_pending(),
        "encounterStep": "encounter",
        "stepIndex": 0,
        "rollLog": [],
        "isAmbient": False,
        "outcomeTier": "success",
        "recordIndex": 0,
    })

    for policy in ("careful", "careful_planned", "careful_sloppy"):
        assert WorldTick(
            seed=42,
            tactical_option_policy=policy,
        )._choose_tactical_option_for_bot(
            pending,
            WorldState.from_dict(world),
        ) == "hide"
    assert WorldTick(seed=42, tactical_option_policy="aggressive")._choose_tactical_option_for_bot(
        pending,
        WorldState.from_dict(world),
    ) == "fight"
    best_response = WorldTick(seed=42, tactical_option_policy="best_response")
    selected = best_response._choose_tactical_option_for_bot(
        pending,
        WorldState.from_dict(world),
    )
    assert selected in {
        option["id"]
        for option in get_available_tactical_options(pending.to_dict(), world)
    }
    assert selected == best_response._choose_tactical_option_for_bot(
        pending,
        WorldState.from_dict(world),
    )


def test_unavailable_choice_falls_back_after_another_player_spends_last_food():
    world = _world()
    second_player = copy.deepcopy(world["players"][0])
    second_player["id"] = "player_2"
    world["players"].append(second_player)
    world["resources"]["food"] = 1
    pending = [
        PendingEncounter(
            player_id=f"player_{index}",
            action_id=f"eat-{index}",
            action_type="search",
            target="school",
            parameters={},
            day=4,
            time="22:00",
            seed=42,
            plan_quality=0.0,
            encounter_step="encounter",
            step_index=0,
            roll_log=[],
            is_ambient=False,
            outcome_tier="success",
            record_index=index - 1,
        )
        for index in (1, 2)
    ]
    records = [
        {"playerId": item.player_id, "injuries": 0}
        for item in pending
    ]

    WorldTick(seed=42)._resolve_pending_encounters(
        WorldState.from_dict(world),
        pending,
        records,
        {"player_1": "eat", "player_2": "eat"},
        use_bot_policy=False,
    )

    assert records[0]["chosenOption"] == "eat"
    assert records[1]["chosenOption"] == "hold"
    assert records[1]["chosenOptionFallback"] == "requirements_not_met"


def test_unknown_choice_falls_back_and_records_why():
    pending = PendingEncounter.from_dict({
        **_pending(),
        "encounterStep": "encounter",
        "stepIndex": 0,
        "rollLog": [],
        "isAmbient": False,
        "outcomeTier": "success",
        "recordIndex": 0,
    })
    records = [{"playerId": pending.player_id, "injuries": 0}]

    WorldTick(seed=42)._resolve_pending_encounters(
        WorldState.from_dict(_world()),
        [pending],
        records,
        {"player_1": "teleport"},
        use_bot_policy=False,
    )

    assert records[0]["chosenOption"] == "hold"
    assert records[0]["chosenOptionFallback"] == "unknown_or_unavailable_option"


@pytest.mark.parametrize("option_id", ["fight", "ambush"])
def test_fight_and_ambush_effects_depend_on_outcome(option_id):
    world = _world()
    world["locations"][0]["dangerLevel"] = 3
    world["locations"][0]["flags"]["fortified"] = 1
    world["resources"]["ammunition"] = 2

    outcomes = {}
    for desired in ("evaded", "hurt"):
        for seed in range(1000):
            pending = {**_pending(), "seed": seed}
            result, reason = resolve_pending_encounter(
                pending,
                world,
                chosen_option=option_id,
            )
            assert reason is None and result is not None
            if result.outcome == desired:
                outcomes[desired] = result
                break
    assert set(outcomes) == {"evaded", "hurt"}

    evaded_world, reason = apply_pending_encounter(
        copy.deepcopy(world),
        "player_1",
        outcomes["evaded"],
    )
    assert reason is None
    assert evaded_world["locations"][0]["dangerLevel"] == 2
    if option_id == "ambush":
        assert evaded_world["resources"]["food"] == world["resources"]["food"] + 1

    hurt_outcome = outcomes["hurt"]
    hurt_world, reason = apply_pending_encounter(
        copy.deepcopy(world),
        "player_1",
        hurt_outcome,
    )
    assert reason is None
    assert hurt_world["players"][0]["health"] == (
        100 + hurt_outcome.player_changes["health"] - 5
    )


def test_flee_only_adds_extra_noise_when_hurt():
    world = _world()
    world["locations"][0]["noise"] = 0
    outcome = None
    for seed in range(1000):
        candidate, reason = resolve_pending_encounter(
            {**_pending(), "seed": seed},
            world,
            chosen_option="flee",
        )
        assert reason is None and candidate is not None
        if candidate.outcome == "hurt":
            outcome = candidate
            break
    assert outcome is not None

    updated, reason = apply_pending_encounter(
        copy.deepcopy(world),
        "player_1",
        outcome,
    )

    assert reason is None
    assert updated["locations"][0]["noise"] == 2
    assert updated["players"][0]["stamina"] <= 92


def test_tactical_options_have_situational_tradeoffs_against_hold():
    content = load_tactical_options()
    option_by_id = {option.id: option for option in content.options}
    best_counts = {option.id: 0 for option in content.options}
    beats_hold = {option.id: False for option in content.options if option.id != "hold"}
    loses_to_hold = {option.id: False for option in content.options if option.id != "hold"}

    for (
        quality,
        danger,
        noise,
        companions,
        health,
        hunger,
        hour,
        fortified,
        supplies,
    ) in itertools.product(
        (-1.0, 1.0),
        (0, 3, 5),
        (0, 5),
        (0, 3),
        (30, 100),
        (10, 100),
        (12, 22),
        (False, True),
        (False, True),
    ):
        world = _world()
        world["currentTime"] = f"{hour:02}:00"
        world["players"][0]["health"] = health
        world["players"][0]["hunger"] = hunger
        world["players"][0]["entities"] = {
            "companions": [{"id": f"companion-{index}"} for index in range(companions)]
        }
        world["players"][0]["stamina"] = 100 if supplies else 0
        world["locations"][0]["dangerLevel"] = danger
        world["locations"][0]["noise"] = noise
        world["locations"][0]["flags"]["fortified"] = fortified
        world["resources"].update({
            "food": int(supplies),
            "ammunition": int(supplies),
            "building_materials": int(supplies),
        })
        pending = {**_pending(), "planQuality": quality, "time": world["currentTime"]}
        available = {
            item["id"]
            for item in get_available_tactical_options(pending, world)
        }
        scores = {}
        for option_id in available:
            outcome, reason = resolve_pending_encounter(
                pending,
                world,
                chosen_option=option_id,
            )
            assert reason is None and outcome is not None
            scores[option_id] = _expected_tactical_value(
                option_by_id[option_id],
                outcome,
                world,
            )
        best_option = max(scores, key=scores.get)
        best_counts[best_option] += 1
        for option_id in scores.keys() - {"hold"}:
            beats_hold[option_id] |= scores[option_id] > scores["hold"]
            loses_to_hold[option_id] |= scores[option_id] < scores["hold"]

    assert all(best_counts[option_id] > 0 for option_id in best_counts)
    assert all(beats_hold.values())
    assert all(loses_to_hold.values())


def test_preview_matches_resolution_modifiers_and_is_player_scoped():
    world = _world()
    world["players"][0]["entities"] = {
        "companions": [{"id": "companion-1"}],
    }
    world["locations"][0]["dangerLevel"] = 3
    world["locations"][0]["noise"] = 4
    previews = preview_tactical_options(_pending(), world)
    preview_by_id = {item["id"]: item for item in previews}
    content = load_tactical_options()

    for option in content.options:
        if option.id not in preview_by_id:
            continue
        outcome, reason = resolve_pending_encounter(
            _pending(),
            world,
            chosen_option=option.id,
        )
        assert reason is None and outcome is not None
        modifier_total = sum(
            item["delta"]
            for item in outcome.modifiers
            if item["source"] == f"tactic:{option.id}"
        )
        if modifier_total <= content.preview_thresholds["helps_at_or_below"]:
            expected_effect = "helps"
        elif modifier_total >= content.preview_thresholds["hurts_at_or_above"]:
            expected_effect = "hurts"
        else:
            expected_effect = "neutral"
        assert preview_by_id[option.id]["effect"] == expected_effect
        assert len(preview_by_id[option.id]["reasons"]) <= 2
        assert all(isinstance(reason, str) for reason in preview_by_id[option.id]["reasons"])

    world["players"].append({
        "id": "player_2",
        "health": 1,
        "stamina": 0,
        "hunger": 100,
        "location": "other-location",
        "inventory": ["private-item"],
    })
    assert preview_tactical_options(_pending(), world) == previews
    assert "private-item" not in repr(previews)

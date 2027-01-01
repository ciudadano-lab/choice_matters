import copy
import json

from game_data import build_system_prompt, fresh_room_state
import main
from main import (
    _build_action_from_payload,
    _build_ai_action_parse_prompt,
    _log_player_command_parse,
    _parse_json_payload,
    _resolved_target_slot,
    parse_reply,
)


def test_phase_a_prompt_exposes_policy_taxonomy_and_strategic_cadence():
    room_state = fresh_room_state(seed=404)

    prompt = _build_ai_action_parse_prompt(1, "player_1", room_state, "Set priorities for the settlement")

    assert "resource_policy|diplomatic_stance|infrastructure_investment|population_policy|personal_development" in prompt
    assert "21 days (three weeks)" in prompt
    assert '"policy"' in prompt
    assert '"planFeatures"' in prompt
    assert "Facts only" in prompt
    assert "Do NOT judge or score the plan" in prompt
    assert "targetLocationIds must come from the available location ids" in prompt
    assert '"pivotalTiming": "immediate|culmination"' in prompt
    assert "When ambiguous, use `culmination`" in prompt
    assert "travel|search|gather" not in prompt
    assert '"feasibility": "grounded|partial|impossible"' in prompt
    assert "groundedAction" in prompt
    assert "Instant mind-reading or telepathy" in prompt
    assert "Choose the options in priority order that best fit how the plan is written." in prompt
    assert "investigate: Investigate" in prompt


def test_phase_a_policy_payload_is_preserved_in_action_parameters():
    action, error = _build_action_from_payload({
        "actionId": "policy-1",
        "actionType": "resource_policy",
        "actor": "player_1",
        "target": "settlement",
        "parameters": {"focus": "food production"},
        "policy": {"focus": "food production", "commitmentDays": 21},
        "timeCost": 21,
        "resourceCost": {},
    })

    assert error is None
    assert action.actionType == "resource_policy"
    assert action.parameters["policy"]["commitmentDays"] == 21


def test_encounter_stance_is_validated_and_stored_with_the_action():
    reason = " first line\nsecond line " + ("x" * 170)
    stance = main._validate_encounter_stance({
        "options": [
            "unknown",
            " hide ",
            "hide",
            "fight",
            "eat",
            "hold",
        ],
        "reason": reason,
    })
    assert stance["options"] == ["hide", "fight", "eat"]
    assert "\n" not in stance["reason"]
    assert len(stance["reason"]) == 160
    assert main._validate_encounter_stance(None) == {"options": [], "reason": ""}
    assert main._validate_encounter_stance({
        "options": "hide",
        "reason": "invalid options",
    }) == {"options": [], "reason": ""}

    action, error = _build_action_from_payload({
        "actionId": "policy-with-stance",
        "actionType": "resource_policy",
        "actor": "player_1",
        "target": "settlement",
        "policy": {"focus": "prepare and hide"},
        "planFeatures": {"approach": "quiet"},
        "encounterStance": {
            "options": ["hide", "unknown", "hide", "hold"],
            "reason": "Stay quiet.",
        },
    })

    assert error is None
    assert action.parameters["encounterStance"] == {
        "options": ["hide", "hold"],
        "reason": "Stay quiet.",
    }
    assert action.parameters["policy"]["encounterStance"] == {
        "options": ["hide", "hold"],
        "reason": "Stay quiet.",
    }


def test_merge_state_only_accepts_narration_score_deltas(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "LOG_DIR", tmp_path)
    monkeypatch.setattr(main, "_logged_unknown_fact_keys", set())
    state = fresh_room_state(seed=414)
    facts = state["players"]["1"]["facts"]
    original_day = facts["day"]
    original_population = facts["population"]

    for _ in range(2):
        main.merge_state(state, 1, {
            "facts_delta": {
                "day": 80,
                "population": -50,
                "survivalScore": 12,
                "ethicsScore": -15,
                "inventedFact": "must not be stored",
            },
        })

    assert facts["day"] == original_day
    assert facts["population"] == original_population
    assert facts["survivalScore"] == 10
    assert facts["ethicsScore"] == 0
    assert "inventedFact" not in facts
    log_lines = (tmp_path / "decision_errors.log").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(log_lines) == 1
    assert json.loads(log_lines[0].split(" ", 2)[-1]) == {
        "event": "ignored_narration_fact_key",
        "key": "inventedFact",
    }


def test_policy_action_type_is_normalized_before_validation():
    action, error = _build_action_from_payload({
        "actionId": "policy-normalized",
        "actionType": " Diplomatic_Stance ",
        "actor": "player_1",
        "target": "settlement",
        "policy": {"focus": "alliance", "commitmentDays": 21},
        "timeCost": 21,
        "resourceCost": {},
    })

    assert error is None
    assert action.actionType == "diplomatic_stance"


def test_membership_actions_are_offered_only_for_current_rules():
    room_state = fresh_room_state(seed=404)
    prompt = _build_ai_action_parse_prompt(
        1,
        "player_1",
        room_state,
        "Join Cedar Settlement and offer two canned food items",
    )
    assert "join_settlement|leave_settlement" in prompt
    assert "parameters.offeredItems" in prompt
    assert "The engine decides acceptance" in prompt

    legacy_room = copy.deepcopy(room_state)
    legacy_room["world_state"]["foodEconomyVersion"] = 0
    legacy_prompt = _build_ai_action_parse_prompt(
        1,
        "player_1",
        legacy_room,
        "Join Cedar Settlement",
    )
    assert "join_settlement" not in legacy_prompt
    assert "leave_settlement" not in legacy_prompt


def test_membership_payload_is_current_only_and_bound_to_the_acting_player():
    payload = {
        "actionId": "join-cedar",
        "actionType": "join_settlement",
        "actor": "player_1",
        "target": "settlement_cedar",
        "parameters": {
            "offeredItems": [" canned food "],
            "roleTags": ["farmer"],
            "ignored": "not passed through",
        },
        "timeCost": 1,
        "resourceCost": {},
    }

    legacy_action, legacy_error = _build_action_from_payload(payload)
    assert legacy_action is None
    assert legacy_error == "Player-facing actions must use a strategic policy category."

    action, error = _build_action_from_payload(
        payload,
        allow_membership_actions=True,
        expected_actor_id="player_1",
    )
    assert error is None
    assert action is not None
    assert action.actionType == "join_settlement"
    assert action.actor == "player_1"
    assert action.parameters == {
        "offeredItems": ["canned food"],
        "roleTags": ["farmer"],
    }

    mismatched, mismatch_error = _build_action_from_payload(
        {**payload, "actor": "player_2"},
        allow_membership_actions=True,
        expected_actor_id="player_1",
    )
    assert mismatched is None
    assert mismatch_error == "Membership action actor must match the current player."


def test_policy_narration_prompt_uses_strategic_period_context():
    room_state = fresh_room_state(seed=404)
    room_state["strategicPeriodOutcome"] = {
        "periodDays": 21,
        "daysResolved": 21,
        "outcomeTier": "success",
        "dailyOutcomes": [{"actionType": "gather", "outcomeTier": "success"}],
    }
    from simulation_engine import SimulationResult, StructuredAction

    action = StructuredAction(
        "policy-2",
        "resource_policy",
        "player_1",
        "settlement",
        parameters={"policy": {"focus": "scavenging", "commitmentDays": 21}},
    )
    result = SimulationResult(
        actionId="policy-2", actionType="resource_policy", timeConsumed=0,
        resourceChanges={}, playerStatusChanges=[], locationChanges=[],
        encounterProbability=0.0, encounterOccurred=False, encounterDetails={},
        factionRelationshipChanges=[], informationDiscovered=[], worldEventsTriggered=[],
        updatedWorldState=room_state["world_state"],
    )
    from main import _build_ai_narration_prompt

    prompt = _build_ai_narration_prompt(1, room_state, action, result, "Set a scavenging policy")

    assert "strategic policy commitment covering 21 days" in prompt
    assert "Prior strategic-period result" in prompt


def test_narration_prompt_explains_plan_reasons_without_numbers():
    room_state = fresh_room_state(seed=404)
    from simulation_engine import SimulationResult, StructuredAction

    action = StructuredAction(
        "policy-plan-reasons",
        "resource_policy",
        "player_1",
        "settlement",
        parameters={"policy": {"focus": "scouting", "commitmentDays": 21}},
    )
    result = SimulationResult(
        actionId="policy-plan-reasons", actionType="resource_policy", timeConsumed=0,
        resourceChanges={}, playerStatusChanges=[], locationChanges=[],
        encounterProbability=0.0, encounterOccurred=False, encounterDetails={},
        factionRelationshipChanges=[], informationDiscovered=[], worldEventsTriggered=[],
        updatedWorldState=room_state["world_state"],
        planReasons=[{
            "factor": "known_target_locations",
            "effect": "helps",
            "explanation": "You planned around places you actually know.",
        }],
    )

    from main import _build_ai_narration_prompt

    prompt = _build_ai_narration_prompt(1, room_state, action, result, "Plan the scouting")

    assert "planFactors: helps: You planned around places you actually know." in prompt
    assert "reflect why the plan helped or hurt without quoting numbers" in prompt


def test_player_command_parse_log_is_one_json_line_with_complete_details(monkeypatch):
    from simulation_engine import StructuredAction

    log_lines = []
    monkeypatch.setattr(main, "append_debug_log", log_lines.append)
    action = StructuredAction(
        "fallback-1",
        "resource_policy",
        "player_1",
        "settlement",
        parameters={"policy": {"focus": "barricade the door"}},
    )

    _log_player_command_parse(
        "ABCD",
        1,
        "  barricade the door\nplease  ",
        '{"invalid":\n"json"}',
        action,
        True,
        "AI parse returned invalid JSON payload.",
        feasibility="partial",
    )

    assert len(log_lines) == 1
    record = json.loads(log_lines[0])
    assert record["player_text"] == "  barricade the door\nplease  "
    assert record["raw_llm_output"] is None
    assert record["action_used"]["actionType"] == "resource_policy"
    assert record["action_used"]["parameters"]["policy"]["focus"] == "barricade the door"
    assert record["fallback_used"] is True
    assert record["fallback_reason"] == "AI parse returned invalid JSON payload."
    assert record["feasibility"] == "partial"


def test_stubbed_partial_parse_runs_only_the_grounded_policy_and_informs_narrator(monkeypatch):
    import asyncio

    from main import _apply_live_action, _build_ai_narration_prompt, _parse_action_with_llm
    from simulation_engine import SimulationEngine, SimulationResult
    from world_state import WorldState

    room = fresh_room_state(seed=414)
    world = WorldState.from_dict(room["world_state"])
    payload = {
        "actionId": "partial-meditation",
        "actionType": "personal_development",
        "actor": "player_1",
        "target": "settlement",
        "feasibility": "partial",
        "strippedClaim": "gain mind powers\n```bad```",
        "groundedAction": {
            "actionType": "personal_development",
            "target": "settlement",
            "policy": {
                "focus": "rest and recover",
                "commitmentDays": 21,
                "pivotalTiming": "immediate",
            },
            "timeCost": 1,
            "resourceCost": {},
        },
    }
    raw_response = f"```json\n{json.dumps(payload)}\n```"
    captured_prompts = []

    async def stub_narrator(prompt, _user_text, *, purpose):
        assert purpose == "parse"
        assert _user_text == ""
        captured_prompts.append(prompt)
        return raw_response

    monkeypatch.setattr(main, "call_narrator", stub_narrator)
    action, error, raw, feasibility, exception_raw = asyncio.run(
        _parse_action_with_llm(
            1,
            "player_1",
            room,
            "Meditate to calm down and gain mind powers.",
        )
    )

    assert error is None
    assert raw == raw_response
    assert exception_raw is None
    assert feasibility == "partial"
    assert action is not None
    assert action.actionType == "personal_development"
    assert action.parameters["policy"]["focus"] == "rest and recover"
    assert action.parameters["policy"]["strippedClaim"] == "gain mind powers bad"
    assert len(action.parameters["policy"]["strippedClaim"]) <= 240
    assert "groundedAction" in captured_prompts[0]
    assert "WORLD PHYSICS:" in captured_prompts[0]

    result = _apply_live_action(SimulationEngine(seed=414), world, action)
    clean_action = copy.deepcopy(action)
    clean_policy = clean_action.parameters["policy"]
    clean_policy.pop("strippedClaim")
    clean_policy.pop("_partialFeasibility")
    clean_result = _apply_live_action(
        SimulationEngine(seed=414),
        world,
        clean_action,
    )
    assert result.encounterProbability == clean_result.encounterProbability
    assert result.rollLog == clean_result.rollLog
    assert result.updatedWorldState == clean_result.updatedWorldState
    result_world = WorldState.from_dict(result.updatedWorldState)
    stored_policy = result_world.players[0]["currentPolicy"]
    assert "strippedClaim" not in stored_policy
    assert "_partialFeasibility" not in stored_policy

    narration_result = SimulationResult(
        actionId=action.actionId,
        actionType=action.actionType,
        timeConsumed=0,
        resourceChanges={},
        playerStatusChanges=[],
        locationChanges=[],
        encounterProbability=0.0,
        encounterOccurred=False,
        encounterDetails={},
        factionRelationshipChanges=[],
        informationDiscovered=[],
        worldEventsTriggered=[],
        updatedWorldState=result.updatedWorldState,
    )
    narration_prompt = _build_ai_narration_prompt(
        1,
        room,
        action,
        narration_result,
        "Meditate to calm down.",
    )
    assert "claimed effect was NOT possible" in narration_prompt
    assert "Nothing supernatural happens" in narration_prompt
    assert "gain mind powers" in narration_prompt
    assert "strippedClaim" not in narration_prompt.split("STRUCTURED ACTION:", 1)[1].split(
        "SIMULATION RESULT:", 1
    )[0]


def test_partial_without_usable_grounded_action_becomes_impossible():
    action, error = _build_action_from_payload({
        "actionId": "partial-without-action",
        "actionType": "personal_development",
        "actor": "player_1",
        "target": "settlement",
        "feasibility": "partial",
        "strippedClaim": "gain superpowers",
    })

    assert error is None
    assert action is not None
    assert action.actionType == "failed_attempt"
    assert action.parameters["physicallyImpossible"] is True


def test_unknown_feasibility_uses_world_rules_to_choose_safe_fallback():
    payload = {
        "actionId": "unknown-feasibility",
        "actionType": "personal_development",
        "actor": "player_1",
        "target": "settlement",
        "policy": {"focus": "meditate"},
        "feasibility": "maybe",
    }
    impossible, error = _build_action_from_payload(
        payload,
        player_text="Pray to cure the infection.",
    )
    grounded, grounded_error = _build_action_from_payload(
        payload,
        player_text="Wrap a car in scrap armour.",
    )

    assert error is None
    assert impossible is not None and impossible.actionType == "failed_attempt"
    assert grounded_error is None
    assert grounded is not None and grounded.actionType == "personal_development"


def test_system_prompt_includes_compressed_story_summary():
    room_state = fresh_room_state(seed=404)
    room_state["players"]["1"]["storySummary"] = "The shelter formed an uneasy alliance with the school."

    prompt = build_system_prompt(1, room_state)

    assert "STORY SO FAR (compressed older history):" in prompt
    assert "The shelter formed an uneasy alliance with the school." in prompt


def test_action_prompt_includes_pending_events_for_current_player():
    room_state = fresh_room_state(seed=404)
    room_state["players"]["2"]["pendingEvents"] = [{
        "from": 1,
        "summary": "Player 1 approaches you and says: We need to talk.",
    }]

    prompt = _build_ai_action_parse_prompt(2, "player_2", room_state, "I listen")

    assert "Pending events for this player:" in prompt
    assert "Player 1 approaches you and says: We need to talk." in prompt


def test_system_prompt_requires_explicit_outcome_and_evaluative_fields():
    room_state = fresh_room_state(seed=404)

    prompt = build_system_prompt(1, room_state)

    assert "two explicit beats" in prompt
    assert "Outcome" in prompt
    assert '"strengths": ["..."]' in prompt
    assert '"weaknesses": ["..."]' in prompt
    assert "status: \"open\"" in prompt
    assert "delayed consequence" in prompt
    assert '"characters_delta":' in prompt
    assert "new named NPC" in prompt


def test_system_prompt_includes_recent_world_developments():
    room_state = fresh_room_state(seed=404)
    room_state["worldContext"] = [
        {"day": 4, "summary": "Scavengers seized the old rail yard."},
        {"day": 5, "summary": "The clinic is now ringed by patrols."},
    ]

    prompt = build_system_prompt(1, room_state)

    assert "RECENT WORLD DEVELOPMENTS:" in prompt
    assert "Scavengers seized the old rail yard." in prompt
    assert "The clinic is now ringed by patrols." in prompt


def test_current_prompt_includes_only_the_acting_players_membership_summary():
    room_state = fresh_room_state(seed=414)
    world = room_state["world_state"]
    settlement = world["settlements"][0]
    settlement_id = settlement["id"]
    world["players"][0]["memberships"] = {
        settlement_id: {
            "id": "membership_player_1",
            "standing": 83,
            "status": "member",
        }
    }
    world["players"][1]["memberships"] = {
        settlement_id: {
            "id": "membership_player_2",
            "standing": 12,
            "status": "member",
        }
    }

    player_one_prompt = build_system_prompt(1, room_state)
    player_two_prompt = build_system_prompt(2, room_state)

    assert (
        f"Settlement membership: {settlement['name']} (standing 83/100)."
        in player_one_prompt
    )
    assert "standing 12/100" not in player_one_prompt
    assert (
        f"Settlement membership: {settlement['name']} (standing 12/100)."
        in player_two_prompt
    )
    assert player_one_prompt.count("Settlement membership:") == 1

    world["foodEconomyVersion"] = 0
    legacy_prompt = build_system_prompt(1, room_state)
    assert "Settlement membership:" not in legacy_prompt


def test_system_prompt_biases_toward_synthesis_across_accumulated_context():
    room_state = fresh_room_state(seed=404)
    room_state["players"]["1"]["entities"]["knownCharacters"] = [{
        "id": "npc_arvind_rao",
        "name": "Dr. Arvind Rao",
        "traits": ["resourceful"],
        "status": "companion",
        "lastSeenDay": 1,
    }]
    room_state["worldContext"] = [{"day": 2, "summary": "The river bridge was sabotaged."}]
    room_state["worldEra"] = "The city is under curfew and rumors of a crackdown circulate."

    prompt = build_system_prompt(1, room_state)

    assert "synthesis" in prompt.lower()
    assert "intersection" in prompt.lower()
    assert "knownCharacters" in prompt
    assert "worldContext" in prompt
    assert "worldEra" in prompt
    assert "fallback" in prompt.lower()


def test_resolved_target_slot_uses_explicit_target_or_entity_owner():
    from simulation_engine import StructuredAction

    explicit_action = StructuredAction("a", "communicate", "player_1", "camp")
    entity_action = StructuredAction(
        "b", "attack", "player_1", "player_2",
        parameters={"targetEntity": {"owner": "player_2", "type": "companion", "name": "Buddy"}},
    )

    assert _resolved_target_slot(explicit_action, 3) == 3
    assert _resolved_target_slot(entity_action, None) == 2


def test_narrator_world_block_is_player_scoped_and_uses_discovery_projection():
    from main import _build_ai_narration_prompt
    from simulation_engine import SimulationResult, StructuredAction
    from world_state import WorldState

    room = fresh_room_state(seed=404)
    world = WorldState.from_dict(room["world_state"])
    faction_ids = {item["id"] for item in world.factions}
    settlement_ids = [item["id"] for item in world.settlements]
    npc_ids = sorted(world.npcs)
    assert {"faction_survivors", "faction_watch"}.issubset(faction_ids)
    assert len(settlement_ids) >= 2 and len(npc_ids) >= 2

    world.playerKnownWorld["players"]["player_1"]["factions"] = {
        "faction_survivors": "known",
    }
    world.playerKnownWorld["players"]["player_1"]["settlements"] = {
        settlement_ids[0]: "met",
    }
    world.playerKnownWorld["players"]["player_2"]["factions"] = {
        "faction_watch": "known",
    }
    world.playerKnownWorld["players"]["player_2"]["settlements"] = {
        settlement_ids[1]: "known",
    }
    world.players[0]["entities"]["knownCharacters"] = [{
        "npcId": npc_ids[0],
        "knownFacts": {},
        "relationship": {},
    }]
    world.players[1]["entities"]["knownCharacters"] = [{
        "npcId": npc_ids[1],
        "knownFacts": {},
        "relationship": {},
    }]
    room["world_state"] = world.to_dict()

    action = StructuredAction("world-knowledge", "rest", "player_1", "camp")
    result = SimulationResult(
        actionId=action.actionId,
        actionType=action.actionType,
        timeConsumed=0,
        resourceChanges={},
        playerStatusChanges=[],
        locationChanges=[],
        encounterProbability=0.0,
        encounterOccurred=False,
        encounterDetails={},
        factionRelationshipChanges=[],
        informationDiscovered=[],
        worldEventsTriggered=[],
        updatedWorldState=room["world_state"],
    )

    def world_block(player_num: int) -> str:
        prompt = _build_ai_narration_prompt(
            player_num,
            room,
            action,
            result,
            "Wait and observe.",
        )
        return prompt.split("WORLD STATE YOU KNOW\n", 1)[1].split(
            "\nPLAYER INPUT:", 1
        )[0]

    player_one = world_block(1)
    player_two = world_block(2)
    assert "Local Survivors" in player_one
    assert "Local Survivors" not in player_two
    assert "Northside Watch" in player_two
    assert "Northside Watch" not in player_one
    assert world.settlements[0]["name"] in player_one
    assert world.settlements[1]["name"] in player_two
    assert world.npcs[npc_ids[0]]["name"] in player_one
    assert world.npcs[npc_ids[1]]["name"] in player_two
    assert "goals" not in player_one.lower() + player_two.lower()
    assert "population" not in player_one.lower() + player_two.lower()
    assert "strength" not in player_one.lower() + player_two.lower()
    assert not any(character.isdigit() for character in player_one + player_two)


def test_narration_context_has_a_capped_cohort_summary_for_known_settlements():
    from cohorts_content import load_cohorts_content
    from simulation_engine import SimulationResult, StructuredAction
    from world_state import WorldState

    room = fresh_room_state(seed=908)
    world = WorldState.from_dict(room["world_state"])
    settlement = world.settlements[0]
    world.playerKnownWorld["players"]["player_1"]["settlements"][
        settlement["id"]
    ] = "known"
    world.cohorts = [
        {
            "id": f"cohort_{index}",
            "settlement_id": settlement["id"],
            "name": "A very long group name " * 3,
            "tags": [f"tag_{tag}" for tag in range(8)],
            "count": 10 - index,
            "morale": 70,
            "grievances": (
                [{"kind": "food_shortage", "since_day": 1, "severity": 3}]
                if index == 0
                else []
            ),
            "demands": (
                [{
                    "kind": "food_shortage",
                    "resource": "food",
                    "amount": 10,
                    "since_day": 1,
                }]
                if index == 0
                else []
            ),
        }
        for index in range(5)
    ]
    world.characters = [{
        "id": "character_prompt_private_id",
        "name": "Mara Voss",
        "settlement_id": settlement["id"],
        "cohort_id": None,
        "role": "leader",
        "tags": [],
        "traits": ["calm", "pragmatic", "resourceful"],
        "outsider_openness": 60,
        "status": "active",
        "created_day": 1,
        "departed_day": None,
        "ordinal": 1,
    }]
    room["world_state"] = world.to_dict()
    action = StructuredAction("cohort-prompt", "rest", "player_1", "camp")
    result = SimulationResult(
        actionId=action.actionId,
        actionType=action.actionType,
        timeConsumed=0,
        resourceChanges={},
        playerStatusChanges=[],
        locationChanges=[],
        encounterProbability=0.0,
        encounterOccurred=False,
        encounterDetails={},
        factionRelationshipChanges=[],
        informationDiscovered=[],
        worldEventsTriggered=[],
        updatedWorldState=room["world_state"],
    )

    prompt = main._build_ai_narration_prompt(
        1,
        room,
        action,
        result,
        "Rest and listen.",
    )
    world_block = prompt.split("WORLD STATE YOU KNOW\n", 1)[1].split(
        "\nPLAYER INPUT:", 1
    )[0]
    cohort_line = next(
        line for line in world_block.splitlines() if "Cohorts:" in line
    )
    summary_text = cohort_line[cohort_line.index("Cohorts:"):]
    grievance_line = next(
        line for line in world_block.splitlines()
        if "Food shortage" in line
    )
    character_line = next(
        line for line in world_block.splitlines()
        if "Characters:" in line
    )

    assert len(summary_text) <= load_cohorts_content().projection.narration_max_length
    assert "\n" not in cohort_line
    assert "severity 3" in grievance_line
    assert "since_day" not in world_block
    assert "amount" not in world_block
    assert "Leader: Mara Voss" in character_line
    assert "character_prompt_private_id" not in world_block


def test_narration_event_projection_includes_only_compact_character_references():
    from main import _narration_world_events

    projected = _narration_world_events([{
        "type": "settlement_unrest_event",
        "characterId": "character_secret",
        "characterName": "Mara Voss",
        "characterRole": "Leader",
        "cohortCharacterId": "character_cohort_secret",
        "cohortCharacterName": "Tomas Reed",
        "cohortCharacterRole": "Cohort representative",
    }])

    assert projected == [{
        "type": "settlement_unrest_event",
        "namedCharacters": "Leader Mara Voss; Cohort representative Tomas Reed",
    }]


def test_unrest_event_narration_line_keeps_character_names_whole_at_cap():
    from characters_content import load_characters_content
    from main import _unrest_event_narration_line

    line = _unrest_event_narration_line({
        "label": "Riot",
        "characterName": "Mara Voss",
        "characterRole": "Leader",
        "cohortCharacterName": "Tomas " + "Reed " * 40,
        "cohortCharacterRole": "Cohort representative",
    })

    assert line == "Riot: Leader Mara Voss"
    assert len(line) <= load_characters_content().projection.narration_max_length


def test_merge_state_validates_thread_links_and_keeps_old_threads_unchanged():
    from main import merge_state

    old_thread = {"id": "legacy_thread", "status": "open", "summary": "Old thread"}
    room = {
        "players": {
            "1": {
                "facts": {},
                "threads": [copy.deepcopy(old_thread)],
                "entities": {"knownCharacters": []},
            },
        },
        "world_state": {
            "players": [{"id": "player_1", "entities": {"knownCharacters": []}}],
            "npcs": {"npc_known": {"id": "npc_known", "status": "alive"}},
            "factions": [{"id": "faction_known"}],
            "settlements": [{"id": "settlement_known"}],
        },
    }

    merge_state(room, 1, {
        "threads": [{
            "id": "validated_thread",
            "status": "open",
            "summary": "Known entities only",
            "npcIds": ["npc_known", "npc_missing"],
            "factionIds": ["faction_known", "faction_missing"],
            "settlementId": "settlement_missing",
        }],
    })

    assert room["players"]["1"]["threads"][0] == old_thread
    validated = room["players"]["1"]["threads"][1]
    assert validated["npcIds"] == ["npc_known"]
    assert validated["factionIds"] == ["faction_known"]
    assert "settlementId" not in validated


def test_characters_delta_updates_only_player_npc_reference_and_not_dead_npc():
    from main import merge_state
    from world_state import normalize_room_state

    dead_npc = {
        "id": "npc_dead",
        "name": "Mara",
        "role": "leader",
        "status": "dead",
        "loyalty": 10,
        "location": "school",
    }
    room = {
        "players": {
            "1": {
                "facts": {},
                "threads": [],
                "entities": {"knownCharacters": []},
            },
        },
        "world_state": {
            "players": [{"id": "player_1", "entities": {"knownCharacters": []}}],
            "npcs": {"npc_dead": copy.deepcopy(dead_npc)},
        },
    }

    merge_state(room, 1, {
        "characters_delta": [
            {
                "npcId": "npc_dead",
                "knownFacts": {"met_at": "the clinic"},
                "relationship": {"trust": 0.7},
                "status": "alive",
                "health": 100,
                "location": "safehouse",
            },
            {"npcId": "npc_unknown", "knownFacts": {"invented": True}},
            {"id": "legacy_survivor", "name": "Legacy Survivor", "status": "encountered"},
        ],
    })

    expected_reference = {
        "npcId": "npc_dead",
        "knownFacts": {"met_at": "the clinic"},
        "relationship": {"trust": 0.7},
    }
    assert room["players"]["1"]["entities"]["knownCharacters"][0] == expected_reference
    assert len(room["players"]["1"]["entities"]["knownCharacters"]) == 2
    assert room["world_state"]["players"][0]["entities"]["knownCharacters"] == [expected_reference]
    assert room["world_state"]["npcs"]["npc_dead"] == dead_npc
    assert room["players"]["1"]["entities"]["knownCharacters"][1]["id"] == "legacy_survivor"

    legacy_room = fresh_room_state(seed=405)
    legacy_thread = {"id": "legacy", "status": "dormant", "summary": "Loaded unchanged"}
    legacy_room["players"]["1"]["threads"] = [legacy_thread]
    normalized = normalize_room_state(legacy_room)
    assert normalized["players"]["1"]["threads"] == [legacy_thread]


def test_action_payload_marks_impossible_claim_as_failed_attempt():
    action, error = _build_action_from_payload({
        "actionId": "magic-1",
        "actionType": "communicate",
        "actor": "player_1",
        "target": "self",
        "feasibility": "impossible",
        "timeCost": 2,
        "resourceCost": {"food": 99},
    })

    assert error is None
    assert action.actionType == "failed_attempt"
    assert action.parameters["physicallyImpossible"] is True
    assert action.resourceCost == {}


def test_parse_reply_handles_fenced_json_without_language_tag():
    text = "Here is the action\n```\n{\"actionId\": \"test\", \"actionType\": \"travel\", \"actor\": \"player_1\", \"target\": \"safehouse\", \"parameters\": {}, \"timeCost\": 1, \"resourceCost\": {}, \"risks\": [], \"prerequisites\": []}\n```"

    narrative, payload = parse_reply(text)

    assert narrative == "Here is the action"
    assert payload is not None
    assert payload["actionId"] == "test"
    assert payload["actionType"] == "travel"


def test_parse_reply_strips_unclosed_and_invalid_json_blocks(monkeypatch):
    log_lines = []
    monkeypatch.setattr(main, "append_debug_log", log_lines.append)

    unclosed = "The action proceeds.\n```json\n{\"facts_delta\": {\"day\": 2}"
    narrative, payload = main.parse_reply(unclosed, room_code="REPLY")
    assert narrative == "The action proceeds."
    assert payload is None

    malformed = (
        "The action proceeds.\n"
        "```json\n{\"facts_delta\": invalid}\n```"
    )
    narrative, payload = main.parse_reply(malformed, room_code="REPLY")
    assert narrative == "The action proceeds."
    assert payload is None
    assert "facts_delta" not in narrative

    events = [json.loads(line) for line in log_lines]
    assert len(events) == 2
    assert all(event["room"] == "REPLY" for event in events)
    assert all(len(event["preview"]) <= 300 for event in events)


def test_parse_reply_never_returns_unclosed_unfenced_json(monkeypatch):
    monkeypatch.setattr(main, "append_debug_log", lambda _line: None)
    raw = "A short story.\n{\"facts_delta\": {\"day\": 8}"

    narrative, payload = main.parse_reply(raw, room_code="REPLY")

    assert narrative == "A short story."
    assert payload is None

    narrative, payload = main.parse_reply(
        'A short story. {"facts_delta": {"day":',
        room_code="REPLY",
    )
    assert narrative == "A short story."
    assert payload is None


def test_parse_json_payload_handles_uppercase_json_fence_and_prose():
    text = "I will do that.\n```JSON\n{\"actionId\": \"test\", \"actionType\": \"search\", \"actor\": \"player_1\", \"target\": \"warehouse\", \"parameters\": {}, \"timeCost\": 1, \"resourceCost\": {}, \"risks\": [], \"prerequisites\": []}\n```\nThanks!"

    payload = _parse_json_payload(text)

    assert payload is not None
    assert payload["actionType"] == "search"
    assert payload["target"] == "warehouse"

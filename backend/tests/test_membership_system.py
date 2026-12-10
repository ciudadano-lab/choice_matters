import copy

from cohorts_content import load_cohorts_content
from factor_library import get_library
from membership_content import load_membership_content
from membership_system import (
    active_memberships,
    adjust_standing,
    create_membership,
    members_for_settlement,
    resolve_settlement_id,
    settlement_pressure_delta,
    settlement_outsider_openness,
    stable_membership_id,
)
from probability_engine import run_chain
from simulation_engine import SimulationEngine, StructuredAction
from world_state import WorldState


def _state(*, openness=50, inventory=None, day=1):
    return {
        "seed": 31,
        "currentDay": day,
        "currentTime": "08:00",
        "foodEconomyVersion": 1,
        "players": [
            {
                "id": "player_1",
                "location": "school",
                "stamina": 90,
                "health": 100,
                "stress": 0,
                "inventory": list(inventory or []),
            },
            {
                "id": "player_2",
                "location": "school",
                "stamina": 90,
                "health": 100,
                "stress": 0,
                "inventory": [],
            },
        ],
        "locations": [{"id": "school", "name": "School"}],
        "settlements": [{
            "id": "settlement_school",
            "name": "School Camp",
            "location_id": "school",
            "population": 20,
            "unrest": 10,
            "stores": {
                "food": 0,
                "water": 20,
                "building_materials": 10,
                "medical_supplies": 5,
            },
        }],
        "cohorts": [{
            "id": "cohort_workers",
            "settlement_id": "settlement_school",
            "name": "General workers",
            "tags": ["workers"],
            "count": 20,
            "morale": 50,
            "loyalty": 50,
            "outsider_openness": openness,
        }],
        "playerKnownWorld": {
            "players": {
                "player_1": {
                    "settlements": {
                        "settlement_school": "known",
                    },
                },
            },
        },
        "resources": {},
    }


def _action(
    action_id="join-1",
    *,
    target="settlement_school",
    offered=None,
    role_tags=None,
):
    parameters = {}
    if offered is not None:
        parameters["offeredItems"] = list(offered)
    if role_tags is not None:
        parameters["roleTags"] = list(role_tags)
    return StructuredAction(
        actionId=action_id,
        actionType="join_settlement",
        actor="player_1",
        target=target,
        parameters=parameters,
        timeCost=1,
    )


def _seed_for_outcome(state, action, accepted):
    for seed in range(1000):
        chain = run_chain(state, action, seed, rules="current")
        if chain.steps and chain.steps[0].triggered is accepted:
            return seed
    raise AssertionError(f"No seed found for join outcome accepted={accepted}")


def _apply_with_outcome(state, action, accepted):
    seed = _seed_for_outcome(state, action, accepted)
    return SimulationEngine(seed=seed).apply(
        copy.deepcopy(state),
        action,
        rules="current",
    )


def test_membership_ids_and_member_queries_are_stable_and_sorted():
    assert stable_membership_id("player_1", "settlement_a") == (
        stable_membership_id("player_1", "settlement_a")
    )
    players = [
        {
            "id": "player_2",
            "memberships": {
                "settlement_a": {"status": "member", "standing": 51},
            },
        },
        {
            "id": "player_1",
            "memberships": {
                "settlement_a": {"status": "member", "standing": 72},
                "settlement_b": {"status": "left", "standing": 88},
                "settlement_c": {"rejected_until_day": 9},
            },
        },
    ]

    members = members_for_settlement(players, "settlement_a")

    assert [member["player_id"] for member in members] == ["player_1", "player_2"]
    assert [settlement_id for settlement_id, _ in active_memberships(players[1])] == [
        "settlement_a"
    ]


def test_outsider_openness_falls_back_without_rewriting_old_cohorts_and_weights_counts():
    state = _state()
    state["cohorts"] = [
        {
            "id": "legacy_miners",
            "settlement_id": "settlement_school",
            "name": "Miners",
            "tags": ["mining", "mechanical", "tunnelling"],
            "count": 3,
        },
        {
            "id": "custom",
            "settlement_id": "settlement_school",
            "name": "Newcomers",
            "tags": ["brand_new_tag"],
            "count": 1,
            "outsider_openness": 100,
        },
    ]
    old_record = copy.deepcopy(state["cohorts"][0])

    assert settlement_outsider_openness(state, "settlement_school") == 51
    assert state["cohorts"][0] == old_record

    state["cohorts"] = [{
        "id": "legacy_miners",
        "settlement_id": "settlement_school",
        "name": "Miners",
        "tags": ["mining", "mechanical", "tunnelling"],
        "count": 4,
    }]
    assert settlement_outsider_openness(state, "settlement_school") == 35
    assert load_cohorts_content().defaults.outsider_openness == 50


def test_join_chance_uses_count_weighted_cohort_openness_and_matching_offers():
    action = _action(offered=["food"])
    open_state = _state(openness=100, inventory=["food"])
    closed_state = _state(openness=0, inventory=["food"])

    open_step = run_chain(open_state, action, 12, rules="current").steps[0]
    closed_step = run_chain(closed_state, action, 12, rules="current").steps[0]

    assert open_step.name == "join_acceptance"
    assert open_step.chance > closed_step.chance
    assert any(
        item["source"] == "offered_needed_items"
        for item in open_step.modifiers
    )


def test_join_chance_rewards_offers_matching_open_cohort_demands():
    state_without_demand = _state(inventory=["food"])
    state_with_demand = copy.deepcopy(state_without_demand)
    state_with_demand["cohorts"][0]["demands"] = [{
        "kind": "food_shortage",
        "resource": "food",
        "amount": 10,
        "since_day": 1,
    }]
    action = _action(offered=["food"])

    without_demand = run_chain(
        state_without_demand,
        action,
        12,
        rules="current",
    ).steps[0]
    with_demand = run_chain(
        state_with_demand,
        action,
        12,
        rules="current",
    ).steps[0]

    demand_modifier = next(
        item
        for item in with_demand.modifiers
        if item["source"] == "cohort_demand_fit"
    )
    demand_factor = next(
        factor
        for factor in get_library().factors
        if factor.id == "cohort_demand_fit"
    )
    assert with_demand.chance > without_demand.chance
    assert demand_modifier["delta"] == demand_factor.cap

    state_with_demand["cohorts"][0]["demands"][0]["resource"] = "water"
    state_with_demand["cohorts"][0]["demands"][0]["status"] = "open"
    unmatched = run_chain(
        state_with_demand,
        action,
        12,
        rules="current",
    ).steps[0]
    assert unmatched.chance == without_demand.chance
    assert not any(
        item["source"] == "cohort_demand_fit"
        for item in unmatched.modifiers
    )

    state_with_demand["cohorts"][0]["demands"][0]["resource"] = "food"
    state_with_demand["cohorts"][0]["demands"][0]["status"] = "fulfilled"
    fulfilled = run_chain(
        state_with_demand,
        action,
        12,
        rules="current",
    ).steps[0]
    assert fulfilled.chance == without_demand.chance


def test_join_rejects_unknown_settlement_without_state_change():
    state = _state(openness=100)
    state["playerKnownWorld"]["players"]["player_1"]["settlements"] = {}
    before = copy.deepcopy(state)

    result = SimulationEngine(seed=12).apply(
        state,
        _action(),
        rules="current",
    )

    assert result.rejected is True
    assert result.rejectionReason == "You must know the settlement before joining it."
    assert result.updatedWorldState == before
    assert state == before
    assert result.rollLog == []
    assert result.updatedWorldState.get("characters", []) == []


def test_join_rejects_abandoned_settlement_without_state_change():
    state = _state(openness=100)
    state["settlements"][0]["status"] = "abandoned"
    before = copy.deepcopy(state)

    result = SimulationEngine(seed=12).apply(
        state,
        _action(),
        rules="current",
    )

    assert result.rejected is True
    assert result.rejectionReason == "An abandoned settlement cannot accept new members."
    assert result.updatedWorldState == before
    assert state == before
    assert result.rollLog == []
    assert result.updatedWorldState.get("characters", []) == []


def test_settlement_pressure_reduces_join_chance_for_starving_and_full_settlements():
    comfortable = _state(openness=50)
    comfortable["settlements"][0]["stores"]["food"] = 10000
    starving = copy.deepcopy(comfortable)
    starving["settlements"][0]["stores"]["food"] = 0
    full = copy.deepcopy(comfortable)
    full["settlements"][0]["population"] = 235
    tier_one = copy.deepcopy(comfortable)
    tier_one["settlements"][0]["population"] = 29

    comfortable_step = run_chain(
        comfortable,
        _action(),
        41,
        rules="current",
    ).steps[0]
    starving_step = run_chain(
        starving,
        _action(),
        41,
        rules="current",
    ).steps[0]
    full_step = run_chain(
        full,
        _action(),
        41,
        rules="current",
    ).steps[0]
    tier_one_step = run_chain(
        tier_one,
        _action(),
        41,
        rules="current",
    ).steps[0]

    assert comfortable_step.chance > starving_step.chance
    assert comfortable_step.chance > full_step.chance
    assert next(
        item for item in starving_step.modifiers
        if item["source"] == "settlement_pressure"
    )["delta"] < next(
        item for item in comfortable_step.modifiers
        if item["source"] == "settlement_pressure"
    )["delta"]
    assert next(
        item for item in full_step.modifiers
        if item["source"] == "settlement_pressure"
    )["delta"] < next(
        item for item in comfortable_step.modifiers
        if item["source"] == "settlement_pressure"
    )["delta"]
    assert next(
        item for item in tier_one_step.modifiers
        if item["source"] == "settlement_pressure"
    )["delta"] == next(
        item for item in comfortable_step.modifiers
        if item["source"] == "settlement_pressure"
    )["delta"]
    assert settlement_pressure_delta(
        tier_one,
        _action(),
    ) == settlement_pressure_delta(
        comfortable,
        _action(),
    )


def test_declared_role_match_only_bonuses_tags_present_in_cohorts():
    state = _state(openness=50)
    state["cohorts"][0]["tags"] = ["workers", "farming"]
    no_tags = run_chain(state, _action(), 41, rules="current").steps[0]
    unmatched = run_chain(
        state,
        _action(role_tags=["healing"]),
        41,
        rules="current",
    ).steps[0]
    matched = run_chain(
        state,
        _action(role_tags=["Farming"]),
        41,
        rules="current",
    ).steps[0]

    assert unmatched.chance == no_tags.chance
    assert matched.chance > no_tags.chance
    assert not any(
        item["source"] == "declared_role_match"
        for item in unmatched.modifiers
    )
    role_match_delta = next(
        item for item in matched.modifiers
        if item["source"] == "declared_role_match"
    )["delta"]
    role_match_factor = next(
        factor
        for factor in get_library().factors
        if factor.id == "declared_role_match"
    )
    assert role_match_delta == role_match_factor.cap


def test_day_one_join_initializes_cohorts_before_assigning_membership():
    state = _state(openness=50)
    state["cohorts"] = []
    action = _action()
    result = _apply_with_outcome(state, action, accepted=True)

    assert result.updatedWorldState["currentDay"] == 1
    settlement = result.updatedWorldState["settlements"][0]
    membership = result.updatedWorldState["players"][0]["memberships"][
        "settlement_school"
    ]
    settlement_cohorts = [
        cohort for cohort in result.updatedWorldState["cohorts"]
        if cohort["settlement_id"] == "settlement_school"
    ]
    assert settlement_cohorts
    assert membership["cohort_id"] in {
        cohort["id"] for cohort in settlement_cohorts
    }
    assert sum(cohort["count"] for cohort in settlement_cohorts) == settlement["population"]


def test_remembered_standing_is_a_named_capped_factor_and_absent_for_newcomers():
    state = _state()
    player = state["players"][0]
    state["players"][0]["memberships"] = {
        "settlement_school": {
            "id": stable_membership_id("player_1", "settlement_school"),
            "status": "left",
            "standing": 100,
        }
    }
    action = _action()
    standing_step = run_chain(state, action, 17, rules="current").steps[0]
    remembered = next(
        item
        for item in standing_step.modifiers
        if item["source"] == "remembered_standing"
    )

    assert remembered["delta"] == 0.15

    state["players"][0]["memberships"]["settlement_school"]["standing"] = 0
    low_step = run_chain(state, action, 17, rules="current").steps[0]
    low_factor = next(
        item
        for item in low_step.modifiers
        if item["source"] == "remembered_standing"
    )
    assert low_factor["delta"] == -0.15

    state["players"][0].pop("memberships")
    new_member_step = run_chain(state, action, 17, rules="current").steps[0]
    assert not any(
        item["source"] == "remembered_standing"
        for item in new_member_step.modifiers
    )
    assert load_membership_content().founder_standing > (
        load_membership_content().joiner_standing
    )
    assert player is state["players"][0]


def test_join_success_consumes_and_credits_offerings_and_grants_joiner_standing():
    state = _state(openness=100, inventory=["FOOD"])
    action = _action(offered=["food"])

    result = _apply_with_outcome(state, action, accepted=True)

    assert result.outcomeTier == "success"
    player = result.updatedWorldState["players"][0]
    membership = player["memberships"]["settlement_school"]
    assert membership["id"] == stable_membership_id(
        "player_1",
        "settlement_school",
    )
    assert membership["standing"] == load_membership_content().joiner_standing
    assert membership["status"] == "member"
    assert membership["left_day"] is None
    assert player["inventory"] == []
    assert result.updatedWorldState["settlements"][0]["stores"]["food"] == 5
    gatekeeper_event = result.worldEventsTriggered[0]
    gatekeeper = next(
        character
        for character in result.updatedWorldState["characters"]
        if character["id"] == gatekeeper_event["characterId"]
    )
    assert gatekeeper_event["characterName"] == gatekeeper["name"]
    assert gatekeeper_event["characterRole"] == "Gatekeeper"


def test_rejected_join_returns_items_preserves_other_standing_and_records_only_cooldown():
    state = _state(openness=0, inventory=["food"])
    state["players"][0]["memberships"] = {
        "settlement_past": {
            "id": stable_membership_id("player_1", "settlement_past"),
            "status": "left",
            "standing": 73,
            "left_day": 1,
        }
    }
    action = _action(action_id="join-rejected", offered=["food"])

    first = _apply_with_outcome(state, action, accepted=False)
    second = SimulationEngine(
        seed=_seed_for_outcome(state, action, accepted=False)
    ).apply(copy.deepcopy(state), action, rules="current")

    player = first.updatedWorldState["players"][0]
    memberships = player["memberships"]
    assert first.outcomeTier == "failure"
    assert player["inventory"] == ["food"]
    assert first.updatedWorldState["settlements"][0]["stores"]["food"] == 0
    assert memberships["settlement_past"]["standing"] == 73
    assert memberships["settlement_school"] == {
        "rejected_until_day": 1 + load_membership_content().join_cooldown_days
    }
    assert "offered items (food) were returned" in (
        first.informationDiscovered[0]["content"]
    )
    assert first.updatedWorldState == second.updatedWorldState
    assert first.rollLog == second.rollLog
    assert first.updatedWorldState["settlements"][0]["attention_by_player"][
        "player_1"
    ] == load_membership_content().rejected_attention_delta
    rejected_event = first.worldEventsTriggered[0]
    assert rejected_event["outcome"] == "rejected"
    assert any(
        character["id"] == rejected_event["characterId"]
        and character["name"] == rejected_event["characterName"]
        for character in first.updatedWorldState["characters"]
    )

    cooled_down = SimulationEngine(seed=1).apply(
        first.updatedWorldState,
        action,
        rules="current",
    )
    assert cooled_down.rejected is True
    assert cooled_down.rollLog == []
    assert "consider another request" in cooled_down.rejectionReason

    after_cooldown_state = copy.deepcopy(first.updatedWorldState)
    after_cooldown_state["currentDay"] += load_membership_content().join_cooldown_days
    retry = SimulationEngine(seed=1).apply(
        after_cooldown_state,
        action,
        rules="current",
    )
    assert not retry.rejected
    assert retry.rollLog


def test_rolled_rejection_initializes_cohort_for_gatekeeper_but_pre_roll_rejection_does_not():
    state = _state(openness=0)
    state["cohorts"] = []
    action = _action(action_id="join-rejected-first-day")
    result = _apply_with_outcome(state, action, accepted=False)

    assert result.rejected is False
    gatekeeper_event = result.worldEventsTriggered[0]
    assert gatekeeper_event["outcome"] == "rejected"
    assert gatekeeper_event["characterName"]
    assert result.updatedWorldState["cohorts"]
    assert any(
        character["id"] == gatekeeper_event["characterId"]
        for character in result.updatedWorldState["characters"]
    )

    state["playerKnownWorld"]["players"]["player_1"]["settlements"] = {}
    pre_roll_rejection = SimulationEngine(seed=12).apply(
        state,
        action,
        rules="current",
    )
    assert pre_roll_rejection.rejected is True
    assert pre_roll_rejection.updatedWorldState.get("characters", []) == []


def test_leave_freezes_standing_and_rejoin_reuses_membership_with_joiner_grant():
    state = _state(openness=100)
    player = state["players"][0]
    prior = create_membership(
        player,
        "settlement_school",
        day=1,
        standing=91,
        role_tags=["farming"],
        cohort_id="cohort_workers",
    )
    prior_id = prior["id"]
    leave = StructuredAction(
        actionId="leave-current",
        actionType="leave_settlement",
        actor="player_1",
        target="current",
        parameters={},
        timeCost=1,
    )

    left = SimulationEngine(seed=7).apply(state, leave, rules="current")
    left_player = left.updatedWorldState["players"][0]
    left_entry = left_player["memberships"]["settlement_school"]
    assert left_entry["status"] == "left"
    assert left_entry["standing"] == 91
    assert left_entry["left_day"] == 1
    assert adjust_standing(left_player, "settlement_school", 5) is None
    assert left_entry["standing"] == 91

    rejoin = _action(action_id="rejoin", offered=[])
    rejoined = _apply_with_outcome(
        left.updatedWorldState,
        rejoin,
        accepted=True,
    )
    rejoined_entry = rejoined.updatedWorldState["players"][0]["memberships"][
        "settlement_school"
    ]
    assert rejoined_entry["id"] == prior_id
    assert rejoined_entry["status"] == "member"
    assert rejoined_entry["standing"] == load_membership_content().joiner_standing
    assert rejoined_entry["joined_day"] == 1
    assert rejoined_entry["left_day"] is None


def test_leave_with_malformed_membership_map_is_rejected_without_exception():
    state = _state()
    state["players"][0]["memberships"] = "invalid"
    leave = StructuredAction(
        actionId="leave-malformed-memberships",
        actionType="leave_settlement",
        actor="player_1",
        target="settlement_school",
        parameters={},
        timeCost=1,
    )

    result = SimulationEngine(seed=5).apply(state, leave, rules="current")

    assert result.rejected is True
    assert result.rejectionReason == "You are not an active member of the targeted settlement."


def test_adjust_standing_clamps_and_only_updates_active_members():
    player = {"id": "player_1"}
    create_membership(
        player,
        "settlement_school",
        day=1,
        standing=95,
    )

    assert adjust_standing(player, "settlement_school", 20) == 100
    assert adjust_standing(player, "settlement_school", -200) == 0


def test_legacy_and_old_room_load_do_not_invent_membership_keys():
    state = _state()
    state["foodEconomyVersion"] = 0
    legacy = SimulationEngine(seed=5).apply(
        state,
        _action(),
        rules="legacy",
    )

    assert legacy.rejected is True
    assert "memberships" not in legacy.updatedWorldState["players"][0]
    assert legacy.updatedWorldState.get("characters", []) == []

    old_room = WorldState.from_dict({
        "players": [{"id": "player_1"}],
        "settlements": [],
    })
    assert "memberships" not in old_room.to_dict()["players"][0]
    assert resolve_settlement_id(state, "School Camp") == "settlement_school"

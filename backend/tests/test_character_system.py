from character_system import (
    character_projection_summary,
    character_summary_line,
    ensure_character,
    role_reference,
    update_character_lifecycle,
)
from characters_content import load_characters_content
from settlement_tick import SettlementTick
from world_state import WorldState, generate_initial_world_state


def _world(seed=29):
    return {
        "seed": seed,
        "cohorts": [
            {
                "id": "cohort_a",
                "settlement_id": "settlement_a",
                "name": "General workers",
                "tags": ["workers"],
                "count": 12,
                "morale": 60,
                "outsider_openness": 55,
            },
            {
                "id": "cohort_b",
                "settlement_id": "settlement_a",
                "name": "Farmers",
                "tags": ["farmers", "farming"],
                "count": 8,
                "morale": 70,
                "outsider_openness": 65,
            },
        ],
        "characters": [],
    }


def _settlement(settlement_id="settlement_a", *, population=20, status="stable"):
    return {
        "id": settlement_id,
        "name": settlement_id,
        "population": population,
        "tier": 1,
        "status": status,
    }


def test_ensure_character_is_idempotent_and_deterministic_between_worlds():
    first_world = _world()
    second_world = _world()
    settlement = _settlement()
    cohort = first_world["cohorts"][1]

    first = ensure_character(
        first_world,
        settlement,
        role_reference("cohort_representative"),
        cohort,
        day=6,
    )
    repeated = ensure_character(
        first_world,
        settlement,
        role_reference("cohort_representative"),
        cohort,
        day=8,
    )
    second = ensure_character(
        second_world,
        settlement,
        role_reference("cohort_representative"),
        second_world["cohorts"][1],
        day=6,
    )

    assert first is repeated
    assert first == second
    assert len(first["traits"]) == 2
    assert first["tags"] == ["farmers", "farming"]
    assert first["outsider_openness"] != cohort["outsider_openness"]


def test_character_caps_and_departed_slot_reuse(monkeypatch):
    import character_system

    content = load_characters_content()
    monkeypatch.setattr(
        character_system,
        "load_characters_content",
        lambda: content.model_copy(update={
            "caps": content.caps.model_copy(update={"max_active_total": 10}),
        }),
    )
    world = _world()
    settlement = _settlement()
    leader = ensure_character(
        world,
        settlement,
        role_reference("settlement_leader"),
        day=1,
    )
    representative = ensure_character(
        world,
        settlement,
        role_reference("cohort_representative"),
        world["cohorts"][0],
        day=1,
    )
    gatekeeper = ensure_character(
        world,
        settlement,
        role_reference("join_gatekeeper"),
        day=1,
    )
    blocked = ensure_character(
        world,
        settlement,
        "foreman",
        world["cohorts"][0],
        day=1,
    )

    assert leader is not None
    assert representative is not None
    assert gatekeeper is not None
    assert blocked is None
    assert len(world["characters"]) == 3

    world["cohorts"][0]["count"] = 0
    update_character_lifecycle(world, settlement, day=2)
    assert representative["status"] == "departed"
    assert representative["departed_day"] == 2
    replacement = ensure_character(
        world,
        settlement,
        role_reference("cohort_representative"),
        world["cohorts"][1],
        day=3,
    )
    assert replacement is not None
    assert replacement["id"] != representative["id"]

    settlement["status"] = "abandoned"
    update_character_lifecycle(world, settlement, day=4)
    assert all(
        character["status"] == "departed"
        for character in world["characters"]
    )
    assert all(character["departed_day"] == 4 for character in (
        leader,
        gatekeeper,
        replacement,
    ))


def test_world_wide_cap_and_name_collision_are_deterministic(monkeypatch):
    import character_system

    content = load_characters_content()
    monkeypatch.setattr(
        character_system,
        "load_characters_content",
        lambda: content.model_copy(update={
            "caps": content.caps.model_copy(update={"max_active_total": 1}),
        }),
    )
    world = _world()
    first = ensure_character(
        world,
        _settlement(),
        role_reference("settlement_leader"),
        day=1,
    )
    second = ensure_character(
        world,
        _settlement("settlement_b"),
        role_reference("settlement_leader"),
        day=1,
    )
    assert first is not None
    assert second is None
    assert len(world["characters"]) == 1

    monkeypatch.setattr(
        character_system,
        "load_characters_content",
        lambda: content,
    )
    monkeypatch.setattr(
        character_system,
        "_name_candidate",
        lambda _character_id, attempt: (
            "Forced Collision" if attempt == 0 else f"Unique Name {attempt}"
        ),
    )
    collision_world = _world()
    first = ensure_character(
        collision_world,
        _settlement(),
        role_reference("settlement_leader"),
        day=1,
    )
    second = ensure_character(
        collision_world,
        _settlement("settlement_b"),
        role_reference("settlement_leader"),
        day=1,
    )
    assert first["name"] == "Forced Collision"
    assert second["name"] == "Unique Name 1"
    assert first["name"] != second["name"]


def test_projection_contains_only_compact_character_fields_and_honors_cap():
    world = _world()
    settlement = _settlement()
    settlement["tier"] = 4
    settlement["population"] = 250
    ensure_character(world, settlement, "leader", day=1)
    ensure_character(world, settlement, "gatekeeper", day=1)
    ensure_character(world, settlement, "foreman", world["cohorts"][0], day=1)
    ensure_character(
        world,
        settlement,
        "representative",
        world["cohorts"][0],
        day=1,
    )
    ensure_character(
        world,
        settlement,
        "representative",
        world["cohorts"][1],
        day=1,
    )

    summary = character_projection_summary(world["characters"], "settlement_a")

    assert len(world["characters"]) == 5
    assert len(summary) == (
        load_characters_content().projection.max_characters_per_settlement
    )
    assert summary
    assert all(set(character) == {"name", "role", "traits"} for character in summary)
    line = character_summary_line(summary)
    assert line is not None
    assert len(line) <= load_characters_content().projection.narration_max_length
    assert "character_" not in line


def test_character_summary_line_truncates_only_at_entry_boundaries(monkeypatch):
    import character_system

    content = load_characters_content()
    monkeypatch.setattr(
        character_system,
        "load_characters_content",
        lambda: content.model_copy(update={
            "projection": content.projection.model_copy(
                update={"narration_max_length": 60}
            ),
        }),
    )
    summary = [
        {"name": "Mara Voss", "role": "Leader", "traits": ["calm", "pragmatic"]},
        {"name": "Tomas Reed", "role": "Cohort representative", "traits": ["cautious"]},
    ]
    line = character_summary_line(summary)

    assert line is not None
    assert len(line) <= 140
    assert line == "Characters: Leader: Mara Voss (calm, pragmatic)"


def test_old_room_runs_current_tick_without_inventing_characters():
    world = WorldState.from_dict({
        "seed": 29,
        "currentDay": 1,
        "locations": [{"id": "location_a", "type": "school"}],
        "settlements": [{
            **_settlement(),
            "location_id": "location_a",
            "stores": {
                "food": 100,
                "water": 100,
                "building_materials": 5,
                "medical_supplies": 2,
            },
        }],
    })

    SettlementTick(29, rules="current").advance_days(world, 1)

    assert world.characters == []
    assert world.cohorts


def test_three_seed_long_run_preserves_population_and_character_caps():
    content = load_characters_content()
    expected_outcomes = {
        1: {
            "Beacon Post": (30, "strained"),
            "Ironworks Exchange": (100, "stable"),
            "Westwood Haven": (150, "stable"),
        },
        2: {
            "Beacon Post": (130, "stable"),
            "Ironworks Exchange": (190, "stable"),
            "Westwood Haven": (170, "stable"),
        },
        3: {
            "Beacon Post": (150, "stable"),
            "Ironworks Exchange": (10, "stable"),
            "Westwood Haven": (179, "strained"),
        },
    }

    for seed, expected in expected_outcomes.items():
        world = generate_initial_world_state([], seed, rules="current")
        tick = SettlementTick(seed, rules="current")
        settlement_cap = content.caps.max_active_per_settlement_by_tier
        for day in range(2, 1002):
            tick.advance_days(world, 1, first_day=day)
            for settlement in world.settlements:
                settlement_cohorts = [
                    cohort for cohort in world.cohorts
                    if cohort.get("settlement_id") == settlement.get("id")
                ]
                assert sum(cohort["count"] for cohort in settlement_cohorts) == (
                    settlement["population"]
                )
                active_settlement_characters = [
                    character for character in world.characters
                    if character.get("settlement_id") == settlement.get("id")
                    and character.get("status") == "active"
                ]
                assert len(active_settlement_characters) <= settlement_cap[
                    str(settlement["tier"])
                ]
            assert sum(
                character.get("status") == "active"
                for character in world.characters
            ) <= content.caps.max_active_total

        assert {
            settlement["name"]: (
                settlement["population"],
                settlement["status"],
            )
            for settlement in world.settlements
        } == expected

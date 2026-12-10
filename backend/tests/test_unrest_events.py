import copy

import pytest

from cohort_system import stable_cohort_id
from settlement_tick import SettlementTick
from unrest_events_content import UnrestEventsContent, load_unrest_events_content
from world_state import WorldState


def _world(seed=5, *, population=10, unrest=100, grievance="food_shortage"):
    settlement_id = "settlement_test"
    cohort = {
        "id": stable_cohort_id(settlement_id, "Farmers", ["farmers", "farming"]),
        "settlement_id": settlement_id,
        "name": "Farmers",
        "tags": ["farmers", "farming"],
        "count": population,
        "morale": 35,
        "loyalty": 30,
        "grievances": [{
            "kind": grievance,
            "since_day": 1,
            "severity": 3,
        }],
        "demands": [],
    }
    return WorldState.from_dict({
        "seed": seed,
        "currentDay": 1,
        "locations": [{"id": "location_test", "type": "farm"}],
        "settlements": [{
            "id": settlement_id,
            "name": "Test settlement",
            "location_id": "location_test",
            "population": population,
            "status": "strained",
            "morale": 30,
            "unrest": unrest,
            "defense": 20,
            "stores": {
                "food": 0,
                "water": 10,
                "building_materials": 2,
                "medical_supplies": 1,
            },
        }],
        "cohorts": [cohort],
        "internalEvents": [],
    })


def _only_event(tick, event_id):
    content = load_unrest_events_content()
    event = next(event for event in content.events if event.id == event_id)
    tick.unrest_events = content.model_copy(update={"events": (event,)})


def test_unrest_event_content_has_required_events_and_is_deterministic():
    content = load_unrest_events_content()
    assert {event.id for event in content.events} == {
        "work_slowdown",
        "protest",
        "strike",
        "riot",
        "departures",
    }
    for event_id in ("riot", "departures"):
        event = next(event for event in content.events if event.id == event_id)
        assert event.trigger.maximum_population is None

    chosen_seed = None
    for seed in range(1, 100):
        trial = _world(seed=seed)
        trial_tick = SettlementTick(seed, rules="current")
        _only_event(trial_tick, "riot")
        result = trial_tick._apply_unrest_event(
            trial,
            trial.settlements[0],
            trial.cohorts,
            day=7,
        )
        if result is not None:
            chosen_seed = seed
            break
    assert chosen_seed is not None

    first_world = _world(seed=chosen_seed)
    second_world = _world(seed=chosen_seed)
    first_tick = SettlementTick(chosen_seed, rules="current")
    second_tick = SettlementTick(chosen_seed, rules="current")
    _only_event(first_tick, "riot")
    _only_event(second_tick, "riot")
    first_event = first_tick._apply_unrest_event(
        first_world,
        first_world.settlements[0],
        first_world.cohorts,
        day=7,
    )
    second_event = second_tick._apply_unrest_event(
        second_world,
        second_world.settlements[0],
        second_world.cohorts,
        day=7,
    )

    assert first_event is not None
    assert first_event == second_event
    assert first_world.to_dict() == second_world.to_dict()
    assert first_world.settlements[0]["unrest"] < 100
    assert first_world.cohorts[0]["grievances"][0]["severity"] == 2
    assert len(first_world.internalEvents) == 1
    assert first_event["characterName"] == first_world.characters[0]["name"]
    assert first_event["cohortCharacterName"] == first_world.characters[1]["name"]


def test_unrest_event_still_fires_when_character_caps_block_creation(monkeypatch):
    import character_system

    content = character_system.load_characters_content()
    monkeypatch.setattr(
        character_system,
        "load_characters_content",
        lambda: content.model_copy(update={
            "caps": content.caps.model_copy(update={"max_active_total": 1}),
        }),
    )
    world = _world()
    world.characters = [{
        "id": "character_existing",
        "name": "Already Active",
        "settlement_id": "other_settlement",
        "cohort_id": None,
        "role": "leader",
        "tags": [],
        "traits": ["calm", "pragmatic", "resourceful"],
        "outsider_openness": 50,
        "status": "active",
        "created_day": 1,
        "departed_day": None,
        "ordinal": 1,
    }]
    tick = SettlementTick(5, rules="current")
    _only_event(tick, "riot")
    monkeypatch.setattr(tick, "_hash_fraction", lambda _namespace: 0.0)

    result = tick._apply_unrest_event(
        world,
        world.settlements[0],
        world.cohorts,
        day=7,
    )

    assert result is not None
    assert result["eventId"] == "riot"
    assert "characterName" not in result
    assert "cohortCharacterName" not in result
    assert len(world.internalEvents) == 1


def test_large_settlement_can_riot_and_have_departures(monkeypatch):
    world = _world(population=120)
    tick = SettlementTick(5, rules="current")
    _only_event(tick, "riot")
    monkeypatch.setattr(tick, "_hash_fraction", lambda _namespace: 0.0)
    riot = tick._apply_unrest_event(
        world,
        world.settlements[0],
        world.cohorts,
        day=7,
    )

    assert riot is not None
    assert riot["eventId"] == "riot"
    assert world.settlements[0]["population"] == 120

    world = _world(population=120)
    tick = SettlementTick(5, rules="current")
    _only_event(tick, "departures")
    monkeypatch.setattr(tick, "_hash_fraction", lambda _namespace: 0.0)
    result = tick._apply_unrest_event(
        world,
        world.settlements[0],
        world.cohorts,
        day=7,
    )

    assert result is not None
    assert result["eventId"] == "departures"
    assert result["populationLoss"] == 2
    assert world.settlements[0]["population"] == 118
    assert sum(cohort["count"] for cohort in world.cohorts) == 118
    assert world.settlements[0]["unrest"] == 85
    assert len(world.internalEvents) == 1


@pytest.mark.parametrize(
    ("population", "expected_loss"),
    [(1, 0), (10, 1), (120, 2), (1000, 10)],
)
def test_departures_use_percentage_with_content_minimum_and_maximum(
    population,
    expected_loss,
    monkeypatch,
):
    world = _world(population=population)
    tick = SettlementTick(5, rules="current")
    _only_event(tick, "departures")
    monkeypatch.setattr(tick, "_hash_fraction", lambda _namespace: 0.0)

    result = tick._apply_unrest_event(
        world,
        world.settlements[0],
        world.cohorts,
        day=7,
    )

    assert result is not None
    assert result["populationLoss"] == expected_loss
    assert world.settlements[0]["population"] == population - expected_loss
    assert sum(cohort["count"] for cohort in world.cohorts) == (
        population - expected_loss
    )


def test_old_emigration_count_content_remains_valid_and_supported():
    content = load_unrest_events_content()
    departures = next(event for event in content.events if event.id == "departures")
    old_event = departures.model_dump(mode="json", exclude_none=True)
    old_event["effects"] = {
        "unrest_delta": -15,
        "emigration_count": 1,
        "affected_cohort_morale_delta": -2,
    }
    old_content = UnrestEventsContent.model_validate({"events": [old_event]})
    tick = SettlementTick(5, rules="current")
    tick.unrest_events = old_content
    world = _world(population=10)
    tick._hash_fraction = lambda _namespace: 0.0

    result = tick._apply_unrest_event(
        world,
        world.settlements[0],
        world.cohorts,
        day=7,
    )

    assert result is not None
    assert result["populationLoss"] == 1
    assert world.settlements[0]["population"] == 9


def test_only_one_unrest_event_fires_per_weekly_check(monkeypatch):
    world = _world(population=120)
    tick = SettlementTick(5, rules="current")
    monkeypatch.setattr(tick, "_hash_fraction", lambda _namespace: 0.0)

    result = tick._apply_unrest_event(
        world,
        world.settlements[0],
        world.cohorts,
        day=7,
    )

    assert result is not None
    assert len(world.internalEvents) == 1


def test_maximum_population_remains_an_optional_trigger_field():
    event = next(
        item
        for item in load_unrest_events_content().events
        if item.id == "riot"
    )
    event_data = event.model_dump(mode="json", exclude_none=True)
    event_data["trigger"]["maximum_population"] = 20

    validated = UnrestEventsContent.model_validate({"events": [event_data]})

    assert validated.events[0].trigger.maximum_population == 20


def test_event_cooldown_and_farm_modifier_expiry(monkeypatch):
    world = _world(grievance="poor_farm_coverage")
    settlement = world.settlements[0]
    tick = SettlementTick(5, rules="current")
    _only_event(tick, "work_slowdown")
    monkeypatch.setattr(tick, "_hash_fraction", lambda _namespace: 0.0)

    first = tick._apply_unrest_event(
        world,
        settlement,
        world.cohorts,
        day=7,
    )
    assert first is not None
    assert first["eventId"] == "work_slowdown"
    assert tick._farm_output_multiplier_percent(settlement, day=8) == 75
    assert tick._farm_output_multiplier_percent(settlement, day=21) == 75

    import settlement_tick

    world.farms = [{
        "id": "test_farm",
        "location_id": "location_test",
        "crop": "rye",
        "size": 1,
        "status": "growing",
        "planted_day": 1,
    }]
    monkeypatch.setattr(
        settlement_tick,
        "farm_daily_harvest",
        lambda *_args, **_kwargs: 100,
    )
    assert tick._harvest_farms(
        world,
        settlement,
        world.locations[0],
        day=8,
    ) == 75

    tick._prune_farm_output_modifiers(settlement, day=22)
    assert "farm_output_modifiers" not in settlement
    assert tick._farm_output_multiplier_percent(settlement, day=22) == 100
    assert tick._apply_unrest_event(
        world,
        settlement,
        world.cohorts,
        day=41,
    ) is None
    assert tick._apply_unrest_event(
        world,
        settlement,
        world.cohorts,
        day=42,
    ) is not None


def test_failed_event_conditions_do_not_apply_blanket_unrest_decay():
    world = _world(unrest=94)
    tick = SettlementTick(5, rules="current")
    _only_event(tick, "riot")
    settlement = world.settlements[0]
    before = copy.deepcopy(world.to_dict())

    result = tick._apply_unrest_event(
        world,
        settlement,
        world.cohorts,
        day=7,
    )

    assert result is None
    assert world.to_dict() == before


def test_abandoned_settlements_do_not_trigger_unrest_events():
    world = _world()
    settlement = world.settlements[0]
    settlement["status"] = "abandoned"
    tick = SettlementTick(5, rules="current")
    _only_event(tick, "departures")

    assert tick._apply_unrest_event(
        world,
        settlement,
        world.cohorts,
        day=7,
    ) is None
    assert world.settlements[0]["population"] == 10
    assert world.internalEvents == []


def test_legacy_tick_does_not_load_or_apply_unrest_events():
    world = _world()
    settlement = world.settlements[0]
    tick = SettlementTick(5, rules="legacy")

    assert tick.unrest_events is None
    changes = tick._apply_weekly_changes(
        world,
        settlement,
        day=7,
        supplied=False,
        settlement_cohorts=world.cohorts,
    )
    assert "unrestEvent" not in changes
    assert world.internalEvents == []

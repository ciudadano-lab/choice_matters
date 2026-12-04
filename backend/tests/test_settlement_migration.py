import copy

from settlement_tick import SettlementTick
from world_content import SettlementTierRule, load_world_content
from world_state import WorldState, settlement_tier


def _migration_world(
    *,
    population: int = 6,
    status: str = "stable",
    food: int = 60,
    water: int = 60,
) -> WorldState:
    return WorldState.from_dict({
        "currentDay": 1,
        "locations": [{"id": "school", "type": "school"}],
        "settlements": [{
            "id": "settlement_test",
            "location_id": "school",
            "population": population,
            "status": status,
            "stores": {
                "food": food,
                "water": water,
                "building_materials": 1,
                "medical_supplies": 0,
            },
            "founded_day": 1,
        }],
    })


def test_settlement_tiers_follow_loaded_content():
    content = load_world_content().settlements.model_copy(update={
        "tiers": (
            SettlementTierRule(tier=1, max_population=5),
            SettlementTierRule(tier=2, max_population=20),
            SettlementTierRule(tier=3, max_population=None),
        ),
    })

    assert [settlement_tier(population, content) for population in (5, 6, 20, 21)] == [
        1,
        2,
        2,
        3,
    ]


def test_current_migration_is_deterministic_and_keeps_fractional_group_credit():
    original = _migration_world().settlements[0]
    first = copy.deepcopy(original)
    second = copy.deepcopy(original)

    first_arrivals = SettlementTick(42, rules="current")._migration_arrivals(
        first,
        day=7,
        capacity=250,
    )
    second_arrivals = SettlementTick(42, rules="current")._migration_arrivals(
        second,
        day=7,
        capacity=250,
    )

    assert first_arrivals == second_arrivals
    assert first["migration_group_credit"] == second["migration_group_credit"]
    assert original["migration_group_credit"] is None


def test_current_migration_stops_when_starving_or_food_and_water_are_low():
    tick = SettlementTick(11, rules="current")
    starving = _migration_world(status="starving").settlements[0]
    undersupplied = _migration_world(food=5, water=60).settlements[0]

    assert tick._migration_arrivals(starving, day=7, capacity=250) == 0
    assert tick._migration_arrivals(undersupplied, day=7, capacity=250) == 0


def test_current_population_cap_and_legacy_weekly_growth_are_preserved():
    current_world = _migration_world(population=260)
    current_tick = SettlementTick(3, rules="current")
    current_tick._apply_weekly_changes(
        current_world,
        current_world.settlements[0],
        day=7,
        supplied=True,
    )
    assert current_world.settlements[0]["population"] == 250

    legacy_world = _migration_world(population=24)
    legacy_tick = SettlementTick(3)
    legacy_tick._apply_weekly_changes(
        legacy_world,
        legacy_world.settlements[0],
        day=7,
        supplied=True,
    )
    assert legacy_world.settlements[0]["population"] == 25

    over_cap_legacy_world = _migration_world(population=205)
    legacy_tick._apply_weekly_changes(
        over_cap_legacy_world,
        over_cap_legacy_world.settlements[0],
        day=7,
        supplied=True,
    )
    assert over_cap_legacy_world.settlements[0]["population"] == 200

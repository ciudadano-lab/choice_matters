import copy

from settlement_tick import SettlementTick
from crops_content import load_crops_content
from world_content import SettlementTierRule, load_world_content
from world_state import WorldState, settlement_tier


def _migration_world(
    *,
    population: int = 6,
    status: str = "stable",
    food: int = 60,
    water: int = 60,
    food_economy_version: int = 0,
) -> WorldState:
    return WorldState.from_dict({
        "currentDay": 1,
        "foodEconomyVersion": food_economy_version,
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


def test_new_food_security_migration_scales_by_days_of_food_but_old_saves_keep_old_formula():
    content = load_world_content()
    migration = content.settlements.defaults.weekly.migration.model_copy(
        update={"growth_rate": 0.2},
    )
    weekly = content.settlements.defaults.weekly.model_copy(
        update={"migration": migration},
    )
    defaults = content.settlements.defaults.model_copy(update={"weekly": weekly})
    settlements = content.settlements.model_copy(update={"defaults": defaults})
    content = content.model_copy(update={"settlements": settlements})
    tick = SettlementTick(42, content, rules="current")

    barely_fed = _migration_world(
        population=80,
        food=8,
        food_economy_version=1,
    ).settlements[0]
    secure = _migration_world(
        population=80,
        food=112,
        food_economy_version=1,
    ).settlements[0]
    old_save = _migration_world(population=80, food=6).settlements[0]

    low_arrivals = tick._migration_arrivals(
        barely_fed,
        day=7,
        capacity=250,
        food_economy_version=1,
    )
    secure_arrivals = tick._migration_arrivals(
        secure,
        day=7,
        capacity=250,
        food_economy_version=1,
    )
    old_arrivals = tick._migration_arrivals(
        old_save,
        day=7,
        capacity=250,
    )

    assert secure_arrivals > low_arrivals
    assert old_arrivals == secure_arrivals
    assert tick._migration_arrivals(
        _migration_world(
            population=80,
            food=0,
            food_economy_version=1,
        ).settlements[0],
        day=7,
        capacity=250,
        food_economy_version=1,
    ) == 0


def test_new_current_worlds_have_no_free_food_but_legacy_and_old_saves_keep_it():
    new_world = _migration_world(
        population=20,
        food=60,
        food_economy_version=1,
    )
    new_tick = SettlementTick(3, rules="current")
    new_stats = new_tick._tick_settlement(
        new_world,
        new_world.settlements[0],
        day=2,
    )
    assert new_stats["production"]["food"] == 0
    assert new_stats["production"]["water"] == 2

    legacy_world = _migration_world(
        population=20,
        food=60,
        food_economy_version=1,
    )
    legacy_stats = SettlementTick(3, rules="legacy")._tick_settlement(
        legacy_world,
        legacy_world.settlements[0],
        day=2,
    )
    assert legacy_stats["production"]["food"] == 2

    old_save_payload = _migration_world(
        population=20,
        food=60,
        food_economy_version=1,
    ).to_dict()
    old_save_payload.pop("foodEconomyVersion")
    old_save = WorldState.from_dict(old_save_payload)
    assert old_save.foodEconomyVersion == 0
    old_stats = SettlementTick(3, rules="current")._tick_settlement(
        old_save,
        old_save.settlements[0],
        day=2,
    )
    assert old_stats["production"]["food"] == 2


def test_current_settlement_without_food_assets_starves_and_shrinks():
    world = _migration_world(
        population=20,
        food=80,
        food_economy_version=1,
    )
    SettlementTick(3, rules="current").advance_days(
        world,
        180,
        first_day=2,
    )

    settlement = world.settlements[0]
    assert settlement["stores"]["food"] == 0
    assert settlement["population"] < 20
    assert settlement["status"] in {"starving", "collapsing", "abandoned"}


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


def _npc_farm_world(*, food=10, building_materials=5, farm_count=5):
    return WorldState.from_dict({
        "currentDay": 1,
        "foodEconomyVersion": 1,
        "locations": [{
            "id": "school",
            "environment": {
                "soil": 0.6,
                "water_access": 0.8,
                "cold": 0.3,
            },
        }],
        "settlements": [{
            "id": "settlement_school",
            "location_id": "school",
            "population": 110,
            "status": "stable",
            "stores": {
                "food": food,
                "water": 60,
                "building_materials": building_materials,
                "medical_supplies": 0,
            },
            "founded_day": 1,
        }],
        "farms": [
            {
                "id": f"existing_farm_{index}",
                "location_id": "school",
                "crop": "barley",
                "size": 1,
                "quality": 0.82,
                "status": "growing",
                "planted_day": 1,
            }
            for index in range(farm_count)
        ],
    })


def test_current_npc_farms_are_deterministic_pay_cost_and_obey_tier_cap():
    tier_cap = load_crops_content().farms.max_farms_for_tier(3)
    first_world = _npc_farm_world(farm_count=tier_cap - 1)
    repeated_world = _npc_farm_world(farm_count=tier_cap - 1)
    world_content = load_world_content()
    npc_farming = world_content.settlements.defaults.npc_farming.model_copy(
        update={"weekly_chance": 1.0},
    )
    defaults = world_content.settlements.defaults.model_copy(
        update={"npc_farming": npc_farming},
    )
    settlements = world_content.settlements.model_copy(update={"defaults": defaults})
    tuned_content = world_content.model_copy(update={"settlements": settlements})
    tick = SettlementTick(42, tuned_content, rules="current")
    repeated_tick = SettlementTick(42, tuned_content, rules="current")

    first_ids = tick._establish_npc_farms(
        first_world,
        first_world.settlements[0],
        day=7,
    )
    repeated_ids = repeated_tick._establish_npc_farms(
        repeated_world,
        repeated_world.settlements[0],
        day=7,
    )

    assert first_ids and first_ids == repeated_ids
    assert first_world.farms[-1] == repeated_world.farms[-1]
    assert first_world.farms[-1]["size"] == 1
    assert first_world.farms[-1]["crop"] in {"barley", "beans", "rice"}
    assert first_world.settlements[0]["stores"]["food"] == 8
    assert first_world.settlements[0]["stores"]["building_materials"] == 4
    assert len(first_world.farms) == tier_cap
    assert tick._establish_npc_farms(
        first_world,
        first_world.settlements[0],
        day=14,
    ) == []


def test_npc_farming_requires_funds_and_is_disabled_for_old_saves():
    no_funds = _npc_farm_world(food=1, building_materials=0)
    tick = SettlementTick(42, rules="current")

    assert tick._establish_npc_farms(
        no_funds,
        no_funds.settlements[0],
        day=7,
    ) == []
    assert len(no_funds.farms) == 5

    old_save = _npc_farm_world()
    old_save.foodEconomyVersion = 0
    SettlementTick(42, rules="current").advance_days(
        old_save,
        7,
        first_day=2,
    )
    assert len(old_save.farms) == 5

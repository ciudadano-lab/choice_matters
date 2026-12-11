import copy

from cohort_system import initialize_settlement_cohorts
from character_system import ensure_character, get_settlement_leader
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


def test_independent_settlement_ticks_without_affecting_faction_population():
    world = _migration_world(population=18, food=100, water=100)
    world.factions = [{
        "id": "faction_survivors",
        "population": 50,
        "roaming_population": 50,
    }]
    world.settlements[0]["faction_id"] = None

    SettlementTick(42, rules="current").advance_days(
        world,
        30,
        first_day=2,
    )

    assert world.settlements[0]["faction_id"] is None
    assert world.factions[0]["population"] == 50


def test_current_leader_replacement_uses_named_characters_and_preserves_old_save_fields():
    world = _migration_world()
    settlement = world.settlements[0]
    initialize_settlement_cohorts(world, settlement, world.cohorts)
    assert SettlementTick(42, rules="current")._check_leader(
        world,
        settlement,
    ) is None

    first_leader = ensure_character(
        world,
        settlement,
        "leader",
        day=1,
    )
    assert first_leader is not None
    first_leader["status"] = "departed"
    change = SettlementTick(42, rules="current")._check_leader(
        world,
        settlement,
    )
    replacement = get_settlement_leader(world, settlement)

    assert change == {
        "previous": first_leader["id"],
        "replacement": replacement["id"] if replacement else None,
        "reason": "current_leader_unavailable",
    }
    assert replacement is not None
    assert replacement["id"] != first_leader["id"]
    assert "leader_npc_id" not in settlement

    legacy = _migration_world()
    legacy.settlements[0]["faction_id"] = "faction_survivors"
    legacy.settlements[0]["leader_npc_id"] = "npc_legacy_leader"
    legacy.npcs = {
        "npc_legacy_leader": {
            "id": "npc_legacy_leader",
            "faction_id": "faction_survivors",
            "status": "alive",
        },
    }
    restored = WorldState.from_dict(legacy.to_dict())
    assert restored.settlements[0]["faction_id"] == "faction_survivors"
    assert restored.settlements[0]["leader_npc_id"] == "npc_legacy_leader"
    assert SettlementTick(42, rules="legacy")._check_leader(
        restored,
        restored.settlements[0],
    ) is None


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
    assert sum(
        cohort["count"]
        for cohort in world.cohorts
        if cohort["settlement_id"] == settlement["id"]
    ) == settlement["population"]


def test_current_food_storage_caps_scale_by_tier_while_legacy_uses_old_cap():
    tick = SettlementTick(3, rules="current")
    for population, expected_cap in (
        (20, 300),
        (50, 900),
        (110, 1600),
        (220, 2200),
    ):
        world = _migration_world(
            population=population,
            food=5000,
            food_economy_version=1,
        )
        settlement = world.settlements[0]
        tick._tick_settlement(world, settlement, day=2)
        assert settlement["stores"]["food"] == expected_cap

    legacy_world = _migration_world(population=110, food=2000)
    SettlementTick(3, rules="legacy")._tick_settlement(
        legacy_world,
        legacy_world.settlements[0],
        day=2,
    )
    assert legacy_world.settlements[0]["stores"]["food"] == 80


def test_current_migration_requires_expected_farm_food_to_cover_need():
    world = _npc_farm_world(food=200, farm_count=1)
    tick = SettlementTick(42, rules="current")
    settlement = world.settlements[0]
    expected_food = tick._expected_farm_food_per_day(
        world,
        settlement,
        day=28,
    )

    assert 0 < expected_food < 11
    assert tick._migration_arrivals(
        settlement,
        day=28,
        capacity=250,
        food_economy_version=1,
        expected_farm_food_per_day=expected_food,
    ) == 0


def test_current_migration_does_not_arrive_above_farm_supported_population():
    world = _npc_farm_world(
        food=200,
        farm_count=12,
        population=62,
    )
    world_content = load_world_content()
    migration = world_content.settlements.defaults.weekly.migration.model_copy(
        update={"growth_rate": 10.0},
    )
    weekly = world_content.settlements.defaults.weekly.model_copy(
        update={"migration": migration},
    )
    defaults = world_content.settlements.defaults.model_copy(update={"weekly": weekly})
    settlements = world_content.settlements.model_copy(update={"defaults": defaults})
    tick = SettlementTick(
        42,
        world_content.model_copy(update={"settlements": settlements}),
        rules="current",
    )
    settlement = world.settlements[0]
    expected_food = tick._expected_farm_food_per_day(
        world,
        settlement,
        day=28,
    )
    supported_population = (
        int(expected_food)
        * tick.rules.daily.population_unit
    )

    arrivals = tick._migration_arrivals(
        settlement,
        day=28,
        capacity=250,
        food_economy_version=1,
        expected_farm_food_per_day=expected_food,
    )

    assert arrivals > 0
    assert settlement["population"] + arrivals <= supported_population


def test_current_starvation_progresses_gradually_and_normalizes_old_rooms():
    world = _migration_world(
        population=150,
        food=0,
        food_economy_version=1,
    )
    settlement = world.settlements[0]
    assert settlement["zero_food_store_days"] == 0
    assert settlement["starvation_death_credit"] == 0.0
    assert settlement["starvation_emigration_credit"] == 0.0

    tick = SettlementTick(3, rules="current")
    tick.advance_days(world, 2, first_day=2)
    assert settlement["population"] == 150
    assert settlement["status"] == "strained"
    assert settlement["zero_food_store_days"] == 2

    tick.advance_days(world, 28, first_day=4)
    assert settlement["population"] < 150
    assert settlement["status"] == "collapsing"
    assert settlement["status"] != "abandoned"
    assert settlement["zero_food_store_days"] == 30

    restored = WorldState.from_dict(world.to_dict()).settlements[0]
    assert restored["zero_food_store_days"] == 30
    assert restored["starvation_death_credit"] == settlement["starvation_death_credit"]
    assert restored["starvation_emigration_credit"] == settlement["starvation_emigration_credit"]


def test_current_starvation_credits_survive_brief_food_trickles():
    world = _migration_world(
        population=10,
        food=1,
        food_economy_version=1,
    )
    settlement = world.settlements[0]
    settlement["starvation_death_credit"] = 0.98
    settlement["starvation_emigration_credit"] = 0.97
    tick = SettlementTick(3, rules="current")

    tick._advance_current_survival(
        settlement,
        pressure=True,
        supplied=False,
    )

    assert settlement["population"] == 10
    assert settlement["zero_food_store_days"] == 0
    assert settlement["starvation_death_credit"] == 0.98
    assert settlement["starvation_emigration_credit"] == 0.97

    settlement["stores"]["food"] = 0
    tick._advance_current_survival(
        settlement,
        pressure=True,
        supplied=False,
    )

    assert settlement["population"] == 8
    assert settlement["starvation_death_credit"] == 0.0
    assert settlement["starvation_emigration_credit"] == 0.0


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
    assert sum(
        cohort["count"]
        for cohort in current_world.cohorts
        if cohort["settlement_id"] == current_world.settlements[0]["id"]
    ) == 250

    legacy_world = _migration_world(population=24)
    legacy_tick = SettlementTick(3)
    legacy_tick._apply_weekly_changes(
        legacy_world,
        legacy_world.settlements[0],
        day=7,
        supplied=True,
    )
    assert legacy_world.settlements[0]["population"] == 25
    assert legacy_world.cohorts == []

    over_cap_legacy_world = _migration_world(population=205)
    legacy_tick._apply_weekly_changes(
        over_cap_legacy_world,
        over_cap_legacy_world.settlements[0],
        day=7,
        supplied=True,
    )
    assert over_cap_legacy_world.settlements[0]["population"] == 200
    assert over_cap_legacy_world.cohorts == []


def test_old_rooms_defer_cohort_creation_until_the_next_current_settlement_tick():
    current_world = _migration_world(population=20, food_economy_version=1)
    legacy_world = _migration_world(population=20, food_economy_version=1)
    old_current = WorldState.from_dict(current_world.to_dict())
    old_legacy = WorldState.from_dict(legacy_world.to_dict())

    assert old_current.cohorts == []
    assert old_legacy.cohorts == []

    SettlementTick(3, rules="current").advance_days(
        old_current,
        1,
        first_day=2,
    )
    SettlementTick(3, rules="legacy").advance_days(
        old_legacy,
        1,
        first_day=2,
    )

    assert old_current.cohorts
    assert sum(
        cohort["count"]
        for cohort in old_current.cohorts
        if cohort["settlement_id"] == old_current.settlements[0]["id"]
    ) == old_current.settlements[0]["population"]
    assert old_legacy.cohorts == []


def test_cohort_population_invariant_over_400_days_for_three_seeds():
    for seed in (3, 11, 42):
        world = _migration_world(
            population=80,
            food=120,
            water=120,
            food_economy_version=1,
        )
        tick = SettlementTick(seed, rules="current")

        for day in range(2, 402):
            tick.advance_days(world, 1, first_day=day)
            for settlement in world.settlements:
                cohort_total = sum(
                    cohort["count"]
                    for cohort in world.cohorts
                    if cohort["settlement_id"] == settlement["id"]
                )
                assert cohort_total == settlement["population"], (
                    f"seed {seed}, day {day}: cohort total {cohort_total} "
                    f"did not match population {settlement['population']}"
                )


def test_current_migration_arrivals_join_the_largest_fitting_farm_cohort():
    world = _npc_farm_world(
        food=200,
        farm_count=12,
        population=62,
    )
    content = load_world_content()
    migration = content.settlements.defaults.weekly.migration.model_copy(
        update={"growth_rate": 10.0},
    )
    weekly = content.settlements.defaults.weekly.model_copy(
        update={"migration": migration},
    )
    defaults = content.settlements.defaults.model_copy(update={"weekly": weekly})
    settlements = content.settlements.model_copy(update={"defaults": defaults})
    tick = SettlementTick(
        42,
        content.model_copy(update={"settlements": settlements}),
        rules="current",
    )
    settlement = world.settlements[0]
    initialize_settlement_cohorts(world, settlement, world.cohorts)
    farming_counts_before = {
        cohort["id"]: cohort["count"]
        for cohort in world.cohorts
        if cohort["settlement_id"] == settlement["id"]
        and any(tag in ("farmers", "farming") for tag in cohort["tags"])
    }
    tick._apply_weekly_changes(
        world,
        settlement,
        day=28,
        supplied=True,
    )

    farming_cohorts = [
        cohort
        for cohort in world.cohorts
        if cohort["settlement_id"] == settlement["id"]
        and any(tag in ("farmers", "farming") for tag in cohort["tags"])
    ]
    arrivals = settlement["population"] - 62
    farming_gains = {
        cohort["name"]: cohort["count"] - farming_counts_before.get(cohort["id"], 0)
        for cohort in farming_cohorts
    }

    assert settlement["population"] > 62
    assert sum(farming_gains.values()) == arrivals
    assert farming_gains["Farmers"] == max(farming_gains.values())
    assert sum(
        cohort["count"]
        for cohort in world.cohorts
        if cohort["settlement_id"] == settlement["id"]
    ) == settlement["population"]


def _npc_farm_world(
    *,
    food=10,
    building_materials=5,
    farm_count=5,
    population=110,
):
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
            "population": population,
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
    assert first_world.farms[-1]["crop"] == "rye"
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

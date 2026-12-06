import copy

from animals_content import load_animals_content
from animals_system import (
    district_wildlife_limits,
    harvest_wildlife,
    herd_capacity,
    herd_daily_food,
    normalize_district_wildlife,
    recover_district_wildlife,
)
from intent_parser import IntentParser
from plan_features import PlanFeatures
from probability_engine import evaluate_probability_step
from simulation_engine import SimulationEngine, StructuredAction
from settlement_tick import SettlementTick
from world_state import WorldState


def _world(*, environment=None, food=40, herds=None, population=10):
    profile = environment or {
        "soil": 0.6,
        "water_access": 0.8,
        "cold": 0.3,
        "contamination": 0.1,
        "riverDistance": 1.0,
    }
    return WorldState.from_dict({
        "seed": 321,
        "currentDay": 1,
        "currentTime": "08:00",
        "weather": "clear",
        "players": [{"id": "player_1", "location": "school"}],
        "locations": [{
            "id": "school",
            "name": "School",
            "type": "school",
            "district": "district_test",
            "coordinates": {"x": 4, "y": 5},
            "environment": profile,
        }],
        "cityLayout": {
            "districts": [{
                "id": "district_test",
                "name": "Test District",
                "wild_population": 20,
                "wild_recovery_credit": 0.0,
            }],
        },
        "settlements": [{
            "id": "settlement_school",
            "name": "School Settlement",
            "location_id": "school",
            "population": population,
            "stores": {
                "food": food,
                "water": 60,
                "building_materials": 10,
                "medical_supplies": 5,
            },
            "status": "stable",
            "founded_day": 1,
        }],
        "herds": copy.deepcopy(herds or []),
    })


def _action(action_type, action_id, target="school", **parameters):
    return StructuredAction(
        actionId=action_id,
        actionType=action_type,
        actor="player_1",
        target=target,
        parameters=parameters,
    )


def test_herd_capacity_and_environment_limits_are_data_driven():
    content = load_animals_content()
    goat = content.species_by_id("goat")
    chicken = content.species_by_id("chicken")
    assert goat is not None and chicken is not None
    assert herd_capacity(goat, {"soil": 0.6, "water_access": 0.8, "cold": 0.3}) == (12, None)

    action = _action("establish_herd", "too-many-goats", species="goat", count=13)
    rejected = SimulationEngine(seed=1).apply(_world(), action, rules="current")
    assert rejected.rejected
    assert "capacity" in rejected.rejectionReason

    poor_soil = _world(environment={
        "soil": 0.2,
        "water_access": 0.8,
        "cold": 0.3,
        "contamination": 0.1,
    })
    poor_soil.locations[0]["environment"] = {
        "soil": 0.2,
        "water_access": 0.8,
        "cold": 0.3,
        "contamination": 0.1,
    }
    rejected = SimulationEngine(seed=1).apply(
        poor_soil,
        _action("establish_herd", "chickens-poor-soil", species="chicken"),
        rules="current",
    )
    assert rejected.rejected
    assert "soil" in rejected.rejectionReason


def test_herd_establishment_deducts_data_cost_and_enforces_tier_limit():
    world = _world(food=20)
    action = _action("establish_herd", "first-goats", species="goat", count=2)
    result = SimulationEngine(seed=1).apply(world, action, rules="current")
    assert not result.rejected
    settlement = result.updatedWorldState["settlements"][0]
    assert settlement["stores"]["food"] == 16
    assert settlement["stores"]["building_materials"] == 8

    second = SimulationEngine(seed=1).apply(
        result.updatedWorldState,
        _action("establish_herd", "second-goats", species="goat", count=1),
        rules="current",
    )
    assert not second.rejected
    over_limit = SimulationEngine(seed=1).apply(
        second.updatedWorldState,
        _action("establish_herd", "third-goats", species="goat", count=1),
        rules="current",
    )
    assert over_limit.rejected
    assert "tier 1" in over_limit.rejectionReason

    poor_settlement = _world(food=1)
    rejected = SimulationEngine(seed=1).apply(
        poor_settlement,
        _action("establish_herd", "unaffordable-goats", species="goat", count=2),
        rules="current",
    )
    assert rejected.rejected
    assert "Cannot afford" in rejected.rejectionReason
    assert rejected.updatedWorldState["herds"] == []


def test_herd_establishment_breeding_and_food_are_deterministic():
    action = _action("establish_herd", "goats", species="goat", count=3)
    engine = SimulationEngine(seed=41)
    first = engine.apply(_world(), action, rules="current")
    second = engine.apply(_world(), action, rules="current")
    assert not first.rejected
    assert first.updatedWorldState["herds"] == second.updatedWorldState["herds"]

    first_world = WorldState.from_dict(first.updatedWorldState)
    second_world = WorldState.from_dict(second.updatedWorldState)
    first_tick = SettlementTick(41, rules="current")
    second_tick = SettlementTick(41, rules="current")
    first_tick.advance_days(first_world, 90, first_day=2)
    second_tick.advance_days(second_world, 90, first_day=2)
    assert first_world.herds == second_world.herds
    assert first_world.herds[0]["count"] <= herd_capacity(
        load_animals_content().species_by_id("goat"),
        first_world.locations[0]["environment"],
    )[0]
    assert first_world.settlements[0]["stores"]["food"] == second_world.settlements[0]["stores"]["food"]


def test_small_herd_accumulates_fractional_food_deterministically_and_saves_credit():
    animals = load_animals_content()
    goat = animals.species_by_id("goat")
    assert goat is not None
    no_breeding_content = animals.model_copy(update={
        "species": tuple(
            species.model_copy(update={"breeding_chance_per_day": 0.0})
            if species.id == "goat"
            else species
            for species in animals.species
        ),
    })
    initial_herd = {
        "id": "herd_slow_goat",
        "species": "goat",
        "count": 1,
        "location_id": "school",
        "health": 1.0,
    }
    location = {
        "id": "school",
        "environment": {"soil": 0.6, "water_access": 0.8, "cold": 0.3},
    }
    settlement = {"stores": {"food": 20}}

    def produce_days():
        herd = copy.deepcopy(initial_herd)
        total_food = sum(
            herd_daily_food(
                herd,
                location,
                settlement,
                day=day,
                seed=11,
                content=no_breeding_content,
            )
            for day in range(1, 31)
        )
        return total_food, herd

    first_food, first_herd = produce_days()
    second_food, second_herd = produce_days()
    assert first_food > 0
    assert first_food == second_food
    assert first_herd == second_herd

    saved = WorldState.from_dict({"herds": [first_herd]})
    loaded = WorldState.from_dict(saved.to_dict())
    old_save = WorldState.from_dict({
        "herds": [{key: value for key, value in initial_herd.items()}],
    })
    assert loaded.herds[0]["food_credit"] == first_herd["food_credit"]
    assert old_save.herds[0]["food_credit"] == 0.0


def test_breeding_respects_shared_species_capacity_across_herds():
    content = load_animals_content()
    goat = content.species_by_id("goat")
    assert goat is not None
    breeding_content = content.model_copy(update={
        "species": (
            goat.model_copy(update={
                "breeding_chance_per_day": 1.0,
                "offspring_minimum": 1,
                "offspring_maximum": 1,
            }),
            *(
                species
                for species in content.species
                if species.id != "goat"
            ),
        ),
    })
    world = _world()
    location = world.locations[0]
    location["environment"] = {
        "soil": 0.6,
        "water_access": 0.8,
        "cold": 0.3,
    }
    settlement = world.settlements[0]
    herds = [
        {"id": "herd-a", "species": "goat", "count": 5, "health": 1.0, "food_credit": 0.0},
        {"id": "herd-b", "species": "goat", "count": 6, "health": 1.0, "food_credit": 0.0},
    ]

    total = sum(herd["count"] for herd in herds)
    for herd in herds:
        herd_daily_food(
            herd,
            location,
            settlement,
            day=2,
            seed=13,
            herd_population=total,
            content=breeding_content,
        )
        total = sum(item["count"] for item in herds)

    assert total == 12


def test_starving_herd_loses_health_and_eventually_dies():
    world = _world(
        food=0,
        herds=[{
            "id": "herd_starving",
            "species": "goat",
            "count": 2,
            "location_id": "school",
            "health": 0.04,
        }],
    )
    SettlementTick(3, rules="current").advance_days(world, 1, first_day=2)
    assert world.herds[0]["count"] == 0
    assert world.herds[0]["health"] == 0.0


def test_hunt_depletes_wildlife_deterministically_and_recovery_is_bounded():
    action = _action("hunt", "hunt-test", districtId="district_test")
    world = _world()
    successful_seed = next(
        seed
        for seed in range(200)
        if evaluate_probability_step(
            world.to_dict(),
            action,
            seed,
            name="hunt_success",
            kind="hunt",
            base=load_animals_content().hunting.success_base,
            rules="current",
        ).triggered
    )
    first = SimulationEngine(seed=successful_seed).apply(world, action, rules="current")
    second = SimulationEngine(seed=successful_seed).apply(_world(), action, rules="current")
    assert not first.rejected
    assert first.updatedWorldState["cityLayout"]["districts"] == (
        second.updatedWorldState["cityLayout"]["districts"]
    )
    district = first.updatedWorldState["cityLayout"]["districts"][0]
    assert district["wild_population"] < 20
    assert first.resourceChanges["food"] > 0

    recovered = copy.deepcopy(district)
    recovered["wild_population"] = 0
    recovered["wild_recovery_credit"] = 0.0
    layout = {"districts": [recovered]}
    recover_district_wildlife(layout)
    assert 0 <= recovered["wild_population"] <= load_animals_content().wildlife.population_capacity
    assert recovered["wild_population"] == 0

    for _ in range(500):
        recover_district_wildlife(layout)
    assert recovered["wild_population"] == recovered["wild_population_capacity"]


def test_hunt_success_chance_uses_factor_library_plan_and_district_factors():
    world = _world()
    world.cityLayout["districts"][0]["dangerLevel"] = 2
    action = _action(
        "hunt",
        "prepared-hunt",
        "district_test",
        districtId="district_test",
        planFeatures={
            "itemsPlanned": ["bow"],
            "countermeasures": ["quiet approach", "escape route"],
        },
    )
    world.players[0]["inventory"] = ["bow"]
    result = SimulationEngine(seed=21).apply(world, action, rules="current")
    step = next(item for item in result.rollLog if item["name"] == "hunt_success")

    assert step["base"] == load_animals_content().hunting.success_base
    assert step["chance"] == 0.66
    assert {item["source"] for item in step["modifiers"]} >= {
        "hunting_owned_tools",
        "hunting_countermeasures",
    }
    assert {item["source"] for item in step["counters"]} >= {
        "hunting_district_danger",
    }
    assert step["roll"] is not None

    unprepared = evaluate_probability_step(
        world.to_dict(),
        _action("hunt", "unprepared-hunt", "district_test", districtId="district_test"),
        21,
        name="hunt_success",
        kind="hunt",
        base=load_animals_content().hunting.success_base,
        rules="current",
    )
    assert unprepared.chance == 0.54
    assert step["chance"] > unprepared.chance
    missing_tools = evaluate_probability_step(
        world.to_dict(),
        _action(
            "hunt",
            "missing-tools-hunt",
            "district_test",
            districtId="district_test",
            planFeatures={"itemsPlanned": ["rifle"]},
        ),
        21,
        name="hunt_success",
        kind="hunt",
        base=load_animals_content().hunting.success_base,
        plan_features=PlanFeatures(itemsPlanned=["rifle"]),
        rules="current",
    )
    assert missing_tools.chance < unprepared.chance


def test_failed_hunt_yields_no_food_and_uses_stress_and_injury_effects():
    world = _world()
    action = _action("hunt", "risky-hunt", districtId="district_test")
    base = load_animals_content().hunting.success_base
    failed_seed = next(
        seed
        for seed in range(200)
        if not evaluate_probability_step(
            world.to_dict(),
            action,
            seed,
            name="hunt_success",
            kind="hunt",
            base=base,
            rules="current",
        ).triggered
    )

    result = SimulationEngine(seed=failed_seed).apply(
        world,
        action,
        rules="current",
    )

    assert result.resourceChanges == {}
    assert result.outcomeTier == "failure"
    assert result.updatedWorldState["players"][0]["stress"] >= (
        load_animals_content().hunting.failure_stress
    )
    assert result.updatedWorldState["players"][0]["statusEffects"]
    assert any(
        event["type"] == "wildlife_hunt_failed"
        for event in result.worldEventsTriggered
    )


def test_successful_hunt_yield_varies_deterministically_with_hash_seed():
    results = []
    for seed in range(20):
        district = {"id": "district_test", "wild_population": 100}
        hunted, food = harvest_wildlife(
            district,
            seed=seed,
            action_id=f"hunt-{seed}",
            day=1,
        )
        results.append((hunted, food))

    assert len(set(results)) > 1
    assert all(1 <= hunted <= 3 and food == hunted * 3 for hunted, food in results)


def test_wildlife_limits_scale_by_district_role_and_environment_and_preserve_old_counts():
    fertile_environment = {
        "soil": 0.9,
        "water_access": 0.9,
        "cold": 0.1,
        "contamination": 0.1,
    }
    wilderness = {
        "id": "wild",
        "role": "wilderness",
        "environment": fertile_environment,
    }
    commercial = {
        "id": "shops",
        "role": "commercial",
        "environment": fertile_environment,
    }
    poor_wilderness = {
        "id": "poor_wild",
        "role": "wilderness",
        "environment": {
            "soil": 0.0,
            "water_access": 0.0,
            "cold": 1.0,
            "contamination": 1.0,
        },
    }
    wilderness_limits = district_wildlife_limits(wilderness)
    commercial_limits = district_wildlife_limits(commercial)
    poor_limits = district_wildlife_limits(poor_wilderness)
    assert wilderness_limits[0] > commercial_limits[0]
    assert wilderness_limits[0] > poor_limits[0]

    old_core = {
        "id": "old_core",
        "role": "core",
        "environment": fertile_environment,
        "wild_population": 18,
    }
    normalize_district_wildlife(
        {"districts": [old_core]},
        seed=17,
    )
    assert old_core["wild_population"] == 18
    assert old_core["wild_population_capacity"] >= 18


def test_current_tick_recovers_district_wildlife_each_day():
    world = _world()
    district = world.cityLayout["districts"][0]
    district["wild_population"] = 0
    district["wild_recovery_credit"] = 0.0

    SettlementTick(12, rules="current").advance_days(world, 10, first_day=2)

    assert district["wild_population"] == 1
    assert 0.0 <= district["wild_recovery_credit"] < 1.0


def test_slaughter_yields_food_and_updates_herd():
    established = SimulationEngine(seed=6).apply(
        _world(),
        _action("establish_herd", "herd-for-meat", species="goat", count=3),
        rules="current",
    )
    herd_id = established.updatedWorldState["herds"][0]["id"]
    slaughter = SimulationEngine(seed=6).apply(
        established.updatedWorldState,
        _action("slaughter", "slaughter-two", herdId=herd_id, count=2),
        rules="current",
    )
    assert not slaughter.rejected
    assert slaughter.resourceChanges["food"] == 16
    assert slaughter.updatedWorldState["herds"][0]["count"] == 1


def test_rule_based_parser_exposes_herd_hunt_and_slaughter_actions():
    parser = IntentParser()
    world = _world()

    establish = parser.parse(
        "Establish a herd of 4 goats at the school",
        actor="player_1",
        world_state=world,
    )
    hunt = parser.parse(
        "Hunt in Test District",
        actor="player_1",
        world_state=world,
    )
    slaughter = parser.parse(
        "Slaughter 2 goats at the school",
        actor="player_1",
        world_state=world,
    )

    assert establish.actions[0].actionType == "establish_herd"
    assert establish.actions[0].parameters["species"] == "goat"
    assert establish.actions[0].parameters["count"] == 4
    assert hunt.actions[0].actionType == "hunt"
    assert hunt.actions[0].target == "district_test"
    assert slaughter.actions[0].actionType == "slaughter"
    assert slaughter.actions[0].parameters["species"] == "goat"
    assert slaughter.actions[0].parameters["count"] == 2


def test_old_world_normalizes_animal_state_and_legacy_does_not_run_it():
    old_state = {
        "seed": 19,
        "locations": [{
            "id": "school",
            "name": "School",
            "type": "school",
            "district": "district_test",
            "coordinates": {"x": 4, "y": 5},
            "environment": {
                "soil": 0.6,
                "water_access": 0.8,
                "cold": 0.3,
                "contamination": 0.1,
            },
        }],
        "cityLayout": {"districts": [{"id": "district_test"}]},
    }
    first = WorldState.from_dict(old_state)
    second = WorldState.from_dict(old_state)
    assert first.herds == []
    assert first.cityLayout["districts"] == second.cityLayout["districts"]
    assert "wild_population" in first.cityLayout["districts"][0]

    legacy = _world(herds=[{
        "id": "legacy-herd",
        "species": "goat",
        "count": 3,
        "location_id": "school",
        "health": 1.0,
        "food_credit": 0.4,
    }])
    before_herds = copy.deepcopy(legacy.herds)
    before_wildlife = copy.deepcopy(legacy.cityLayout["districts"])
    result = SimulationEngine(seed=2).apply(
        legacy,
        _action("establish_herd", "legacy-command", species="goat"),
        rules="legacy",
    )
    assert result.rejected
    SettlementTick(2, rules="legacy").advance_days(legacy, 2, first_day=2)
    assert legacy.herds == before_herds
    assert legacy.cityLayout["districts"] == before_wildlife


def test_internal_animal_credits_are_hidden_from_client_state():
    from main import build_client_state

    world = _world(herds=[{
        "id": "herd_public",
        "species": "goat",
        "count": 3,
        "location_id": "school",
        "health": 0.8,
        "food_credit": 0.45,
    }])
    world.foodEconomyVersion = 1
    world.cityLayout["districts"][0]["wild_recovery_credit"] = 0.25
    client_world = build_client_state(
        {"players": {"1": {}}, "world_state": world.to_dict()},
        1,
    )["world_state"]

    assert client_world["herds"][0] == {
        "id": "herd_public",
        "species": "goat",
        "count": 3,
        "location_id": "school",
        "health": 0.8,
    }
    assert "wild_recovery_credit" not in client_world["cityLayout"]["districts"][0]
    assert "wild_population" in client_world["cityLayout"]["districts"][0]
    assert "wild_population_capacity" in client_world["cityLayout"]["districts"][0]
    assert "foodEconomyVersion" not in client_world

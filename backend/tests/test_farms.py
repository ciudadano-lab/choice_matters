import copy

import settlement_tick as settlement_tick_module
from factor_library import get_library
from crops_content import CropsContent, load_crops_content
from plan_features import PlanFeatures
from simulation_engine import SimulationEngine, StructuredAction
from world_content import load_world_content
from world_state import WorldState
from settlement_tick import SettlementTick


def _world(
    *,
    environment=None,
    food=20,
    farms=None,
    day=1,
    location_name="School",
):
    return WorldState.from_dict({
        "currentDay": day,
        "currentTime": "08:00",
        "weather": "clear",
        "players": [{"id": "player_1", "location": "school"}],
        "locations": [{
            "id": "school",
            "name": location_name,
            "type": "school",
            "coordinates": {"x": 4, "y": 5},
            "environment": environment or {
                "soil": 0.6,
                "water_access": 0.8,
                "cold": 0.3,
                "contamination": 0.1,
                "riverDistance": 1,
            },
        }],
        "settlements": [{
            "id": "settlement_school",
            "name": "School Settlement",
            "location_id": "school",
            "population": 6,
            "stores": {
                "food": food,
                "water": 60,
                "building_materials": 10,
                "medical_supplies": 5,
            },
            "status": "stable",
            "founded_day": 1,
        }],
        "farms": copy.deepcopy(farms or []),
    })


def _plant_action(
    *,
    action_id="plant-barley",
    crop="barley",
    size="small",
    plan_features=None,
):
    parameters = {"crop": crop, "size": size}
    if plan_features is not None:
        parameters["planFeatures"] = plan_features
    return StructuredAction(
        actionId=action_id,
        actionType="establish_farm",
        actor="player_1",
        target="school",
        parameters=parameters,
    )


def _plant(world, *, seed=31, action=None):
    result = SimulationEngine(seed=seed).apply(
        world,
        action or _plant_action(),
        rules="current",
    )
    assert not result.rejected, result.rejectionReason
    return result.updatedWorldState


def test_unsuitable_crop_is_rejected_before_roll_with_clear_reason():
    world = _world(environment={
        "soil": 0.7,
        "water_access": 0.2,
        "cold": 0.9,
        "contamination": 0.05,
        "riverDistance": None,
    }, location_name="Mountain Ridge")

    result = SimulationEngine(seed=5).apply(
        world,
        _plant_action(crop="rice"),
        rules="current",
    )

    assert result.rejected is True
    assert "water_access" in result.rejectionReason
    assert result.rollLog == []
    assert result.updatedWorldState["farms"] == []


def test_farm_yield_is_deterministic_and_plan_features_improve_quality():
    plain_world = _plant(_world(), seed=71, action=_plant_action(action_id="plain"))
    planned_features = PlanFeatures(
        hasFallback=True,
        countermeasures=["irrigation"],
        itemsPlanned=["seeds"],
    ).to_dict()
    planned_world = _plant(
        _world(),
        seed=71,
        action=_plant_action(
            action_id="planned",
            plan_features=planned_features,
        ),
    )
    plain_farm = plain_world["farms"][0]
    planned_farm = planned_world["farms"][0]
    assert planned_farm["quality"] > plain_farm["quality"]
    assert plain_farm["id"] == _plant(
        _world(),
        seed=71,
        action=_plant_action(action_id="plain"),
    )["farms"][0]["id"]

    first_world = WorldState.from_dict(plain_world)
    second_world = WorldState.from_dict(plain_world)
    first_tick = SettlementTick(71, rules="current")
    second_tick = SettlementTick(71, rules="current")
    first_tick.advance_days(first_world, 4, first_day=2)
    second_tick.advance_days(second_world, 4, first_day=2)

    assert first_world.to_dict()["farms"] == second_world.to_dict()["farms"]
    assert first_world.settlements[0]["stores"]["food"] == (
        second_world.settlements[0]["stores"]["food"]
    )


def test_farm_harvest_responds_to_environment_and_season():
    location = {
        "id": "school",
        "environment": {
            "soil": 0.625,
            "water_access": 0.575,
            "cold": 0.4,
        },
    }
    state = {
        "currentDay": 1,
        "weather": "clear",
        "locations": [location],
        "players": [],
    }
    farm = {
        "id": "farm_season_fit",
        "location_id": "school",
        "crop": "barley",
        "size": 3,
        "quality": 0.55,
        "status": "growing",
        "planted_day": 1,
    }
    spring_harvest = settlement_tick_module.farm_daily_harvest(
        copy.deepcopy(farm),
        location,
        state,
        day=2,
        seed=31,
    )
    summer_harvest = settlement_tick_module.farm_daily_harvest(
        copy.deepcopy(farm),
        location,
        state,
        day=91,
        seed=31,
    )
    edge_location = {
        **location,
        "environment": {
            "soil": 0.25,
            "water_access": 0.15,
            "cold": 0.8,
        },
    }
    edge_harvest = settlement_tick_module.farm_daily_harvest(
        copy.deepcopy(farm),
        edge_location,
        {**state, "locations": [edge_location]},
        day=2,
        seed=31,
    )

    assert spring_harvest != summer_harvest
    assert spring_harvest > edge_harvest


def test_yield_factors_are_data_driven_and_multiply():
    crop_data = load_crops_content().model_dump(mode="json")
    barley = next(crop for crop in crop_data["crops"] if crop["id"] == "barley")
    barley["yield_factors"].append({
        "id": "extra_quality_multiplier",
        "source": "quality",
        "multiplier": 0.5,
    })
    tuned_content = CropsContent.model_validate(crop_data)
    farm = {
        "id": "farm_factor_test",
        "location_id": "school",
        "crop": "barley",
        "size": 3,
        "quality": 0.82,
        "status": "growing",
        "planted_day": 1,
    }
    location = {
        "id": "school",
        "environment": {"soil": 0.625, "water_access": 0.575, "cold": 0.4},
    }
    state = {"currentDay": 1, "weather": "clear", "locations": [location], "players": []}

    baseline = settlement_tick_module.farm_daily_harvest(
        copy.deepcopy(farm),
        location,
        state,
        day=2,
        seed=31,
    )
    tuned = settlement_tick_module.farm_daily_harvest(
        copy.deepcopy(farm),
        location,
        state,
        day=2,
        seed=31,
        content=tuned_content,
    )

    assert baseline == 2
    assert tuned == 1


def test_daily_harvest_respects_food_cap_and_daily_change_clamp():
    farm_records = [
        {
            "id": f"farm_{index:02d}",
            "location_id": "school",
            "crop": "barley",
            "size": 3,
            "quality": 1.0,
            "status": "growing",
            "planted_day": 1,
        }
        for index in range(6)
    ]
    capped_world = _world(food=79, farms=farm_records)
    SettlementTick(7, rules="current").advance_days(
        capped_world,
        1,
        first_day=2,
    )
    assert capped_world.settlements[0]["stores"]["food"] == 80

    clamped_world = _world(food=20, farms=farm_records)
    SettlementTick(7, rules="current").advance_days(
        clamped_world,
        1,
        first_day=2,
    )
    food_change = clamped_world.settlements[0]["stores"]["food"] - 20
    assert food_change == (
        load_world_content().settlements.defaults.daily.max_store_change
    )


def test_factor_library_applies_drought_failure_deterministically():
    location = {
        "id": "school",
        "type": "school",
        "environment": {
            "soil": 0.6,
            "water_access": 0.2,
            "cold": 0.4,
            "contamination": 0.1,
        },
    }
    state = {
        "currentDay": 1,
        "currentTime": "08:00",
        "weather": "clear",
        "players": [],
        "locations": [location],
        "settlements": [{
            "id": "settlement_school",
            "location_id": "school",
            "population": 6,
            "stores": {"food": 20, "water": 20},
            "status": "stable",
            "founded_day": 1,
        }],
        "farms": [{
            "id": "farm_drought_test",
            "location_id": "school",
            "crop": "barley",
            "size": 1,
            "quality": 0.8,
            "status": "growing",
            "planted_day": 1,
        }],
    }
    factor = next(
        factor for factor in get_library().factors
        if factor.id == "farm_drought"
    )
    assert factor.applies_to.step_kinds == ("farm",)

    world = WorldState.from_dict(state)
    SettlementTick(0, rules="current").advance_days(
        world,
        1,
        first_day=2,
    )

    assert world.farms[0]["status"] == "failed"


def test_factor_library_applies_frost_failure_in_winter():
    location = {
        "id": "school",
        "type": "school",
        "environment": {
            "soil": 0.6,
            "water_access": 0.8,
            "cold": 0.8,
            "contamination": 0.1,
        },
    }
    farm = {
        "id": "farm_frost_test",
        "location_id": "school",
        "crop": "barley",
        "size": 1,
        "quality": 0.8,
        "status": "growing",
        "planted_day": 1,
    }
    state = {
        "currentDay": 270,
        "currentTime": "08:00",
        "weather": "clear",
        "players": [],
        "locations": [location],
        "settlements": [{
            "id": "settlement_school",
            "location_id": "school",
            "population": 6,
            "stores": {"food": 20, "water": 20},
            "status": "stable",
            "founded_day": 1,
        }],
        "farms": [farm],
    }
    world = WorldState.from_dict(state)
    SettlementTick(11, rules="current").advance_days(
        world,
        1,
        first_day=271,
    )

    assert world.farms[0]["status"] == "failed"


def test_harvest_visits_farms_in_stable_id_order(monkeypatch):
    world = _world(farms=[
        {
            "id": farm_id,
            "location_id": "school",
            "crop": "barley",
            "size": 1,
            "quality": 0.8,
            "status": "growing",
            "planted_day": 1,
        }
        for farm_id in ("farm_z", "farm_a", "farm_m")
    ])
    visited = []

    def fake_harvest(farm, *_args, **_kwargs):
        visited.append(farm["id"])
        return 1

    monkeypatch.setattr(
        settlement_tick_module,
        "farm_daily_harvest",
        fake_harvest,
    )
    tick = SettlementTick(2, rules="current")
    result = tick._harvest_farms(
        world,
        world.settlements[0],
        world.locations[0],
        2,
    )

    assert result == 3
    assert visited == ["farm_a", "farm_m", "farm_z"]


def test_multiple_farms_can_share_a_location_with_stable_distinct_ids():
    world = _world()
    first = _plant(world, seed=17, action=_plant_action(action_id="farm-action-1"))
    second = _plant(
        WorldState.from_dict(first),
        seed=17,
        action=_plant_action(action_id="farm-action-2", crop="beans"),
    )

    assert len(second["farms"]) == 2
    assert len({farm["id"] for farm in second["farms"]}) == 2
    assert {farm["location_id"] for farm in second["farms"]} == {"school"}


def test_legacy_tick_does_not_harvest_or_change_farms():
    farm_records = [{
        "id": "farm_legacy",
        "location_id": "school",
        "crop": "barley",
        "size": 2,
        "quality": 0.8,
        "status": "growing",
        "planted_day": 1,
    }]
    world = _world(food=20, farms=farm_records)
    before_farms = copy.deepcopy(world.farms)
    before_food = world.settlements[0]["stores"]["food"]

    SettlementTick(12).advance_days(world, 1, first_day=2)

    assert world.farms == before_farms
    assert world.settlements[0]["stores"]["food"] == before_food


def test_farm_establishment_is_rejected_under_legacy_rules():
    result = SimulationEngine(seed=12).apply(
        _world(),
        _plant_action(),
        rules="legacy",
    )

    assert result.rejected is True
    assert result.rejectionReason == "Farms require current world rules."
    assert result.rollLog == []
    assert result.updatedWorldState["farms"] == []

import copy
import math

import settlement_tick as settlement_tick_module
from factor_library import get_library
from crops_content import CropsContent, load_crops_content
from farm_system import crop_fit, crop_fertility_multiplier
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
    def harvest_period(farm_record, target_location, days):
        return sum(
            settlement_tick_module.farm_daily_harvest(
                farm_record,
                target_location,
                {**state, "locations": [target_location]},
                day=day,
                seed=31,
            )
            for day in days
        )

    spring_harvest = harvest_period(copy.deepcopy(farm), location, range(22, 91))
    summer_harvest = harvest_period(copy.deepcopy(farm), location, range(112, 181))
    edge_location = {
        **location,
        "environment": {
            "soil": 0.10,
            "water_access": 0.0,
            "cold": 1.0,
        },
    }
    edge_harvest = harvest_period(copy.deepcopy(farm), edge_location, range(22, 91))

    assert spring_harvest != summer_harvest
    assert spring_harvest > edge_harvest


def test_marginal_environment_uses_possible_ranges_and_reduces_fit():
    crop = load_crops_content().crop_by_id("barley")
    assert crop is not None
    comfortable = {"soil": 0.6, "water_access": 0.6, "cold": 0.4}
    marginal = {"soil": 0.05, "water_access": 0.6, "cold": 0.4}
    unsuitable = {"soil": 0.04, "water_access": 0.6, "cold": 0.4}

    comfortable_result = crop_fit(crop, comfortable, "spring")
    marginal_result = crop_fit(crop, marginal, "spring")
    unsuitable_result = crop_fit(crop, unsuitable, "spring")

    assert comfortable_result == (True, 1.0, None)
    assert marginal_result[0] is True
    assert round(marginal_result[1], 6) == 0.15
    assert unsuitable_result[0] is False
    assert "soil" in unsuitable_result[2]


def test_size_one_barley_produces_food_over_winter_deterministically():
    location = {
        "id": "school",
        "environment": {"soil": 0.6, "water_access": 0.8, "cold": 0.3},
    }
    state = {"currentDay": 270, "weather": "clear", "locations": [location], "players": []}
    farm = {
        "id": "farm_winter_credit",
        "location_id": "school",
        "crop": "barley",
        "size": 1,
        "quality": 0.82,
        "status": "growing",
        "planted_day": 1,
        "yield_credit": 0.0,
    }

    def harvest_winter(farm_record):
        total = 0
        for day in range(271, 361):
            total += settlement_tick_module.farm_daily_harvest(
                farm_record,
                location,
                state,
                day=day,
                seed=20261205,
            )
        return total, farm_record

    first_total, first_farm = harvest_winter(copy.deepcopy(farm))
    repeated_total, repeated_farm = harvest_winter(copy.deepcopy(farm))

    assert first_total > 0
    assert first_total == repeated_total
    assert first_farm == repeated_farm
    assert 0.0 <= first_farm["yield_credit"] < 1.0


def test_marginal_fit_farm_produces_food_over_ninety_days_deterministically():
    location = {
        "id": "school",
        "environment": {"soil": 0.127, "water_access": 0.8, "cold": 0.3},
    }
    state = {"currentDay": 1, "weather": "clear", "locations": [location], "players": []}
    farm = {
        "id": "farm_marginal_credit",
        "location_id": "school",
        "crop": "barley",
        "size": 1,
        "quality": 0.82,
        "status": "growing",
        "planted_day": 1,
        "yield_credit": 0.0,
    }

    def harvest_spring(farm_record):
        total = 0
        for day in range(1, 91):
            total += settlement_tick_module.farm_daily_harvest(
                farm_record,
                location,
                state,
                day=day,
                seed=20261205,
            )
        return total, farm_record

    first_total, first_farm = harvest_spring(copy.deepcopy(farm))
    repeated_total, repeated_farm = harvest_spring(copy.deepcopy(farm))

    assert round(crop_fit(
        load_crops_content().crop_by_id("barley"),
        location["environment"],
        "spring",
    )[1], 3) == 0.477
    assert first_total > 0
    assert first_total == repeated_total
    assert first_farm == repeated_farm


def test_yield_credit_survives_save_load_and_old_farms_default_to_zero():
    saved_farm = {
        "id": "farm_saved_credit",
        "location_id": "school",
        "crop": "barley",
        "size": 1,
        "quality": 0.82,
        "status": "growing",
        "planted_day": 1,
        "yield_credit": 0.625,
    }
    saved_world = WorldState.from_dict({"farms": [saved_farm]})
    loaded_world = WorldState.from_dict(saved_world.to_dict())
    old_world = WorldState.from_dict({
        "farms": [{key: value for key, value in saved_farm.items() if key != "yield_credit"}],
    })

    assert loaded_world.farms[0]["yield_credit"] == 0.625
    assert old_world.farms[0]["yield_credit"] == 0.0


def test_yield_credit_is_hidden_from_client_farm_projection():
    from main import build_client_state

    world = _world(farms=[{
        "id": "farm_internal_credit",
        "location_id": "school",
        "crop": "barley",
        "size": 1,
        "quality": 0.82,
        "status": "growing",
        "planted_day": 1,
        "yield_credit": 0.625,
    }])
    client_world = build_client_state(
        {"players": {"1": {}}, "world_state": world.to_dict()},
        1,
    )["world_state"]

    assert world.farms[0]["yield_credit"] == 0.625
    assert "yield_credit" not in client_world["farms"][0]


def test_yield_credit_is_kept_while_farm_is_failed_or_dormant():
    location = {
        "id": "school",
        "environment": {"soil": 0.6, "water_access": 0.8, "cold": 0.3},
    }
    state = {"currentDay": 100, "weather": "clear", "locations": [location], "players": []}
    farm = {
        "id": "farm_inactive_credit",
        "location_id": "school",
        "crop": "barley",
        "size": 1,
        "quality": 0.82,
        "status": "failed",
        "planted_day": 1,
        "failed_day": 99,
        "yield_credit": 0.625,
    }
    failed_harvest = settlement_tick_module.farm_daily_harvest(
        farm,
        location,
        state,
        day=100,
        seed=4,
    )
    location["environment"] = {"soil": 0.04, "water_access": 0.8, "cold": 0.3}
    farm["status"] = "growing"
    dormant_harvest = settlement_tick_module.farm_daily_harvest(
        farm,
        location,
        state,
        day=101,
        seed=4,
    )

    assert failed_harvest == dormant_harvest == 0
    assert farm["yield_credit"] == 0.625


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
        day=22,
        seed=31,
    )
    tuned = settlement_tick_module.farm_daily_harvest(
        copy.deepcopy(farm),
        location,
        state,
        day=22,
        seed=31,
        content=tuned_content,
    )

    assert baseline == 3
    assert tuned == 1


def test_fertility_scales_yield_independently_of_environment_fit():
    crops = load_crops_content()
    crop = crops.crop_by_id("barley")
    assert crop is not None
    environments = [
        {"soil": soil, "water_access": 0.5, "cold": 0.3}
        for soil in (0.32, 0.5, 1.0)
    ]
    fits = [
        crop_fit(crop, environment, "spring", crops)
        for environment in environments
    ]
    fertility = [
        crop_fertility_multiplier(crop, environment)
        for environment in environments
    ]

    assert [fit[0] for fit in fits] == [True, True, True]
    assert [fit[1] for fit in fits] == [1.0, 1.0, 1.0]
    assert all(
        math.isclose(actual, expected)
        for actual, expected in zip(fertility, (1.0, 1.15, 1.8))
    )

    farm = {
        "id": "fertility_test",
        "location_id": "school",
        "crop": "barley",
        "size": 1,
        "quality": 1.0,
        "status": "growing",
        "planted_day": 1,
    }

    def harvest_total(environment):
        location = {"id": "school", "environment": environment}
        state = {
            "currentDay": 1,
            "weather": "clear",
            "locations": [location],
            "players": [],
        }
        local_farm = copy.deepcopy(farm)
        return sum(
            settlement_tick_module.farm_daily_harvest(
                local_farm,
                location,
                state,
                day=day,
                seed=18,
                content=crops,
            )
            for day in range(22, 101)
        )

    assert harvest_total(environments[2]) > harvest_total(environments[0])


def test_fertility_does_not_change_legacy_settlement_harvests():
    farm = {
        "id": "legacy_farm",
        "location_id": "school",
        "crop": "barley",
        "size": 3,
        "quality": 1.0,
        "status": "growing",
        "planted_day": 1,
        "yield_credit": 0.0,
    }
    with_farm = _world(food=20, farms=[farm])
    without_farm = _world(food=20)

    SettlementTick(18, rules="legacy").advance_days(
        with_farm,
        1,
        first_day=22,
    )
    SettlementTick(18, rules="legacy").advance_days(
        without_farm,
        1,
        first_day=22,
    )

    assert with_farm.settlements[0]["stores"] == without_farm.settlements[0]["stores"]
    assert with_farm.farms[0]["yield_credit"] == 0.0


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
    capped_world = _world(food=299, farms=farm_records)
    SettlementTick(7, rules="current").advance_days(
        capped_world,
        1,
        first_day=22,
    )
    assert capped_world.settlements[0]["stores"]["food"] == 300

    clamped_world = _world(food=20, farms=farm_records)
    SettlementTick(7, rules="current").advance_days(
        clamped_world,
        1,
        first_day=22,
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
        first_day=31,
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
    SettlementTick(38, rules="current").advance_days(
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


def test_farm_cap_scales_with_settlement_tier():
    content = load_crops_content()
    for population, tier in ((6, 1), (50, 2), (120, 3), (220, 4)):
        expected_cap = content.farms.max_farms_for_tier(tier)
        state = _world().to_dict()
        state["settlements"][0]["population"] = population
        state["farms"] = [
            {"id": f"existing-{index}", "location_id": "school"}
            for index in range(expected_cap)
        ]
        engine = SimulationEngine(seed=17)

        rejected = engine.apply(
            state,
            _plant_action(action_id=f"cap-{population}-over"),
            rules="current",
        )
        assert rejected.rejected is True
        assert f"at most {expected_cap} farms" in rejected.rejectionReason
        assert rejected.rollLog == []


def test_planting_cost_is_deducted_by_size_and_unaffordable_farm_is_rejected():
    world = _world(food=20)
    before_food = world.settlements[0]["stores"]["food"]
    before_materials = world.settlements[0]["stores"]["building_materials"]
    planted = _plant(world, action=_plant_action(size="medium"))
    settlement = planted["settlements"][0]

    assert settlement["stores"]["food"] == before_food - 4
    assert settlement["stores"]["building_materials"] == before_materials - 2

    poor_world = _world(food=20)
    poor_world.settlements[0]["stores"]["building_materials"] = 2
    before_stores = copy.deepcopy(poor_world.settlements[0]["stores"])
    result = SimulationEngine(seed=31).apply(
        poor_world,
        _plant_action(action_id="unaffordable", size="large"),
        rules="current",
    )

    assert result.rejected is True
    assert "Cannot afford farm planting cost" in result.rejectionReason
    assert "building_materials (need 3, have 2)" in result.rejectionReason
    assert result.rollLog == []
    assert result.updatedWorldState["settlements"][0]["stores"] == before_stores


def test_growth_delay_and_failed_farm_recovery_are_deterministic():
    crop_data = load_crops_content().model_dump(mode="json")
    crop_data["farms"]["recovery_days"] = 3
    barley = next(crop for crop in crop_data["crops"] if crop["id"] == "barley")
    barley["daily_failure_chance"] = 0.0
    tuned_content = CropsContent.model_validate(crop_data)
    crop = tuned_content.crop_by_id("barley")
    assert crop is not None
    farm = {
        "id": "farm_growth_delay",
        "location_id": "school",
        "crop": "barley",
        "size": 1,
        "quality": 0.82,
        "status": "growing",
        "planted_day": 10,
        "yield_credit": 0.25,
    }
    location = {
        "id": "school",
        "environment": {"soil": 0.6, "water_access": 0.8, "cold": 0.3},
    }
    state = {"currentDay": 10, "weather": "clear", "locations": [location], "players": []}

    immature_harvest = settlement_tick_module.farm_daily_harvest(
        copy.deepcopy(farm),
        location,
        state,
        day=10 + crop.growth_days - 1,
        seed=31,
        content=tuned_content,
    )
    ready_farm = copy.deepcopy(farm)
    first_harvest = settlement_tick_module.farm_daily_harvest(
        ready_farm,
        location,
        state,
        day=10 + crop.growth_days,
        seed=31,
        content=tuned_content,
    )
    repeat_harvest = settlement_tick_module.farm_daily_harvest(
        copy.deepcopy(farm),
        location,
        state,
        day=10 + crop.growth_days,
        seed=31,
        content=tuned_content,
    )

    failed_farm = {
        **farm,
        "id": "farm_recovery",
        "status": "failed",
        "failed_day": 40,
    }
    during_recovery = settlement_tick_module.farm_daily_harvest(
        failed_farm,
        location,
        state,
        day=43,
        seed=31,
        content=tuned_content,
    )
    after_recovery = settlement_tick_module.farm_daily_harvest(
        failed_farm,
        location,
        state,
        day=44,
        seed=31,
        content=tuned_content,
    )

    assert immature_harvest == 0
    assert first_harvest == repeat_harvest > 0
    assert during_recovery == 0
    assert after_recovery > 0
    assert failed_farm["status"] == "growing"
    assert "failed_day" not in failed_farm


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

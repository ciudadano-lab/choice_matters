import pytest
from pydantic import ValidationError

from cohort_dynamics import update_cohort_morale
from cohort_dynamics_content import (
    CohortDynamicsContent,
    _validate_driver_tags,
    load_cohort_dynamics_content,
)
from settlement_tick import SettlementTick
from world_state import WorldState


def _metrics(**updates):
    metrics = {
        "food_security_days": 0,
        "population_capacity_percent": 50,
        "unrest": 0,
        "medical_supplies": 0,
        "defense": 100,
        "farm_coverage_percent": 0,
        "building_materials": 0,
        "days_since_last_event": 10,
    }
    metrics.update(updates)
    return metrics


def _cohort(cohort_id, tags, morale=50):
    return {
        "id": cohort_id,
        "settlement_id": "settlement_test",
        "name": cohort_id,
        "tags": tags,
        "count": 10,
        "morale": morale,
    }


def _morale_world():
    return WorldState.from_dict({
        "currentDay": 1,
        "foodEconomyVersion": 1,
        "locations": [{"id": "location_test", "type": "school"}],
        "settlements": [{
            "id": "settlement_test",
            "location_id": "location_test",
            "population": 20,
            "status": "stable",
            "defense": 100,
            "unrest": 0,
            "stores": {
                "food": 0,
                "water": 60,
                "building_materials": 0,
                "medical_supplies": 0,
            },
            "founded_day": 1,
        }],
        "cohorts": [
            _cohort("farmers", ["farmers", "farming"]),
            _cohort("guards", ["security"]),
        ],
    })


def test_morale_responds_to_cohort_drivers_and_recovers_with_integer_steps():
    farmers = _cohort("farmers", ["farmers", "farming"])
    guards = _cohort("guards", ["security"])

    update_cohort_morale([farmers, guards], _metrics())

    assert farmers["morale"] == 48
    assert guards["morale"] == 52
    assert type(farmers["morale"]) is int
    assert type(guards["morale"]) is int

    recovery_metrics = _metrics(
        food_security_days=30,
        farm_coverage_percent=150,
        building_materials=20,
        medical_supplies=20,
    )
    for _ in range(5):
        update_cohort_morale([farmers, guards], recovery_metrics)

    assert farmers["morale"] > 48
    assert guards["morale"] > 52


def test_morale_values_are_clamped_to_zero_and_one_hundred():
    below_zero = _cohort("below_zero", [], morale=-5)
    above_hundred = _cohort("above_hundred", [], morale=105)

    update_cohort_morale([below_zero, above_hundred], _metrics())

    assert 0 <= below_zero["morale"] <= 100
    assert 0 <= above_hundred["morale"] <= 100


def test_current_tick_updates_cohort_morale_but_legacy_tick_does_not():
    current_world = _morale_world()
    legacy_world = _morale_world()

    SettlementTick(7, rules="current").advance_days(
        current_world,
        1,
        first_day=2,
    )
    SettlementTick(7, rules="legacy").advance_days(
        legacy_world,
        1,
        first_day=2,
    )

    current_morale = {
        cohort["id"]: cohort["morale"]
        for cohort in current_world.cohorts
    }
    assert current_morale["farmers"] < current_morale["guards"]
    assert all(
        cohort["morale"] == 50
        for cohort in legacy_world.cohorts
    )


def test_dynamics_content_rejects_unknown_metric():
    content = load_cohort_dynamics_content()
    payload = content.model_dump()
    payload["drivers"][0]["metric"] = "unknown_settlement_stat"

    with pytest.raises(ValidationError):
        CohortDynamicsContent.model_validate(payload)


def test_dynamics_content_rejects_unknown_cohort_tags():
    content = load_cohort_dynamics_content()
    invalid_driver = content.drivers[0].model_copy(
        update={"tags": ("unknown_cohort_tag",)}
    )
    invalid_content = content.model_copy(update={
        "drivers": (invalid_driver, *content.drivers[1:]),
    })

    with pytest.raises(ValueError, match="unknown cohort tags"):
        _validate_driver_tags(invalid_content)

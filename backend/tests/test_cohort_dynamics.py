import pytest
from pydantic import ValidationError

from cohort_dynamics import (
    cohort_driver_targets,
    cohort_unrest_delta,
    update_cohort_mood,
)
from cohort_dynamics_content import (
    CohortDynamicsContent,
    _validate_driver_tags,
    load_cohort_dynamics_content,
)
from cohort_dynamics import update_cohort_grievances
from cohort_system import cohort_grievance_summary_line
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

    update_cohort_mood([farmers, guards], _metrics())

    assert farmers["morale"] == 48
    assert guards["morale"] == 52
    assert farmers["loyalty"] == 49
    assert guards["loyalty"] == 51
    assert type(farmers["morale"]) is int
    assert type(guards["morale"]) is int

    recovery_metrics = _metrics(
        food_security_days=30,
        farm_coverage_percent=150,
        building_materials=20,
        medical_supplies=20,
    )
    for _ in range(5):
        update_cohort_mood([farmers, guards], recovery_metrics)

    assert farmers["morale"] > 48
    assert guards["morale"] > 52
    assert farmers["loyalty"] > 49
    assert guards["loyalty"] > 51


def test_morale_values_are_clamped_to_zero_and_one_hundred():
    below_zero = _cohort("below_zero", [], morale=-5)
    above_hundred = _cohort("above_hundred", [], morale=105)

    update_cohort_mood([below_zero, above_hundred], _metrics())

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


def test_cohort_unrest_pressure_is_population_weighted_capped_and_reversible():
    distressed_large = _cohort("distressed_large", [], morale=0)
    distressed_large.update({
        "count": 90,
        "loyalty": 0,
        "grievances": [
            {"kind": "food_shortage", "since_day": 1, "severity": 1},
            {"kind": "neglect", "since_day": 1, "severity": 1},
            {"kind": "unsafe_conditions", "since_day": 1, "severity": 1},
        ],
    })
    contented_small = _cohort("contented_small", [], morale=100)
    contented_small.update({"count": 10, "loyalty": 100})
    assert cohort_unrest_delta([distressed_large, contented_small]) == (
        load_cohort_dynamics_content().unrest_pressure.weekly_delta_cap
    )

    distressed_small = {
        **distressed_large,
        "id": "distressed_small",
        "count": 10,
    }
    contented_large = {
        **contented_small,
        "id": "contented_large",
        "count": 90,
    }
    assert cohort_unrest_delta([distressed_small, contented_large]) == 0
    assert cohort_unrest_delta([contented_large]) == -1


def test_weekly_cohort_unrest_pressure_applies_only_under_current_rules():
    current_world = _morale_world()
    current_settlement = current_world.settlements[0]
    current_settlement["status"] = "collapsing"
    current_settlement["unrest"] = 50
    for cohort in current_world.cohorts:
        cohort.update({
            "morale": 0,
            "loyalty": 0,
            "grievances": [
                {"kind": "food_shortage", "since_day": 1, "severity": 1},
                {"kind": "neglect", "since_day": 1, "severity": 1},
                {"kind": "unsafe_conditions", "since_day": 1, "severity": 1},
            ],
        })

    current_changes = SettlementTick(
        7,
        rules="current",
        npc_farming_enabled=False,
    )._apply_weekly_changes(
        current_world,
        current_settlement,
        day=7,
        supplied=True,
        settlement_cohorts=current_world.cohorts,
    )

    assert current_changes["cohortUnrest"]["delta"] > 0
    assert current_settlement["unrest"] > 50

    legacy_world = _morale_world()
    legacy_settlement = legacy_world.settlements[0]
    legacy_settlement["status"] = "collapsing"
    legacy_settlement["unrest"] = 50
    legacy_changes = SettlementTick(7, rules="legacy")._apply_weekly_changes(
        legacy_world,
        legacy_settlement,
        day=7,
        supplied=True,
        settlement_cohorts=legacy_world.cohorts,
    )
    assert "cohortUnrest" not in legacy_changes
    assert legacy_settlement["unrest"] == 50


@pytest.mark.parametrize(
    ("population", "expected_capacity_percent", "expects_overcrowding"),
    [
        (92, 36, False),
        (235, 94, True),
        (29, 11, False),
    ],
)
def test_overcrowding_uses_migration_population_cap(
    population,
    expected_capacity_percent,
    expects_overcrowding,
):
    world = _morale_world()
    settlement = world.settlements[0]
    settlement["population"] = population
    tick = SettlementTick(7, rules="current")
    metrics = tick._cohort_morale_metrics(
        world,
        settlement,
        day=1,
        farm_food=0,
    )

    assert metrics["population_capacity_percent"] == expected_capacity_percent

    content = load_cohort_dynamics_content()
    cohort = _cohort("capacity_test", [])
    cohort["morale"] = content.grievances.low_morale_threshold - 1
    for day in range(1, content.grievances.days_before_grievance + 1):
        driver_targets = cohort_driver_targets(cohort, metrics, content)
        update_cohort_grievances(
            [cohort],
            {"capacity_test": driver_targets},
            day=day,
            content=content,
        )

    has_overcrowding = any(
        grievance.get("kind") == "overcrowding"
        for grievance in cohort.get("grievances", [])
    )
    assert has_overcrowding is expects_overcrowding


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


def test_grievances_and_demands_open_after_persistent_low_morale_and_resolve():
    content = load_cohort_dynamics_content()
    farmer = _cohort("farmer", ["farmers", "farming"])
    poor_conditions = _metrics()
    created_day = None

    for day in range(1, 40):
        driver_targets = update_cohort_mood(
            [farmer],
            poor_conditions,
            content=content,
        )
        update_cohort_grievances(
            [farmer],
            driver_targets,
            day=day,
            content=content,
        )
        if farmer.get("grievances"):
            created_day = day
            break

    assert created_day is not None
    assert farmer["morale_driver_days"]["food_shortage"] >= (
        content.grievances.days_before_grievance
    )
    food_grievance = next(
        grievance
        for grievance in farmer["grievances"]
        if grievance["kind"] == "food_shortage"
    )
    assert food_grievance == {
        "kind": "food_shortage",
        "since_day": created_day,
        "severity": 1,
    }
    food_demand = next(
        demand
        for demand in farmer["demands"]
        if demand["kind"] == "food_shortage"
    )
    assert food_demand == {
        "kind": "food_shortage",
        "resource": "food",
        "amount": 10,
        "since_day": created_day,
    }

    last_severity_day = created_day + content.grievances.severity_thresholds[-1].days - 1
    for day in range(created_day + 1, last_severity_day + 1):
        driver_targets = update_cohort_mood(
            [farmer],
            poor_conditions,
            content=content,
        )
        update_cohort_grievances(
            [farmer],
            driver_targets,
            day=day,
            content=content,
        )
    assert food_grievance["severity"] == 3

    recovered_conditions = _metrics(
        food_security_days=30,
        farm_coverage_percent=150,
    )
    for day in range(
        last_severity_day + 1,
        last_severity_day + content.grievances.days_to_resolve + 1,
    ):
        driver_targets = update_cohort_mood(
            [farmer],
            recovered_conditions,
            content=content,
        )
        update_cohort_grievances(
            [farmer],
            driver_targets,
            day=day,
            content=content,
        )

    assert not any(
        grievance["kind"] in {"food_shortage", "poor_farm_coverage"}
        for grievance in farmer["grievances"]
    )
    assert not any(
        demand["kind"] in {"food_shortage", "poor_farm_coverage"}
        for demand in farmer["demands"]
    )


def test_grievance_and_demand_counts_respect_content_caps():
    content = load_cohort_dynamics_content()
    cohort = _cohort(
        "multi_role",
        ["farmers", "farming", "security", "medical", "construction"],
    )
    for day in range(1, 30):
        driver_targets = update_cohort_mood(
            [cohort],
            _metrics(defense=0),
            content=content,
        )
        update_cohort_grievances(
            [cohort],
            driver_targets,
            day=day,
            content=content,
        )

    assert len(cohort["grievances"]) == content.grievances.max_grievances_per_cohort
    assert len(cohort["demands"]) == content.grievances.max_demands_per_cohort


def test_grievance_summary_selects_biggest_affected_cohort_and_is_capped(monkeypatch):
    import cohort_system

    content = load_cohort_dynamics_content()
    big_cohort = {
        "id": "big",
        "settlement_id": "settlement_test",
        "name": "Large cohort",
        "count": 20,
        "grievances": [
            {"kind": "food_shortage", "since_day": 1, "severity": 1},
            {"kind": "poor_farm_coverage", "since_day": 1, "severity": 3},
        ],
    }
    small_cohort = {
        "id": "small",
        "settlement_id": "settlement_test",
        "name": "Small cohort",
        "count": 10,
        "grievances": [
            {"kind": "unsafe_conditions", "since_day": 1, "severity": 3},
        ],
    }

    line = cohort_grievance_summary_line(
        [big_cohort, small_cohort],
        "settlement_test",
    )
    assert line == "Large cohort: Poor farm coverage (severity 3)."

    long_kind = content.grievances.kinds[0].model_copy(
        update={"label": "Long grievance " * 20}
    )
    long_rules = content.grievances.model_copy(update={
        "kinds": (long_kind, *content.grievances.kinds[1:]),
    })
    monkeypatch.setattr(
        cohort_system,
        "load_cohort_dynamics_content",
        lambda: content.model_copy(update={"grievances": long_rules}),
    )
    capped_line = cohort_system.cohort_grievance_summary_line(
        [{
            **big_cohort,
            "grievances": [
                {"kind": "food_shortage", "since_day": 1, "severity": 2}
            ],
        }],
        "settlement_test",
    )
    assert capped_line is not None
    assert len(capped_line) == long_rules.summary_max_length
    assert capped_line.endswith("...")

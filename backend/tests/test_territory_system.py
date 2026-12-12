import settlement_tick as settlement_tick_module
from settlement_tick import SettlementTick
from territory_content import load_territory_content
from territory_system import (
    initialize_settlement_radii,
    settlement_military_strength,
    target_influence_radius,
    update_settlement_radii,
)
from world_state import WorldState, generate_initial_world_state


def test_security_cohort_strength_uses_content_weights_and_ignores_other_groups():
    settlement = {"id": "settlement_test", "tier": 3}
    cohorts = [
        {
            "settlement_id": "settlement_test",
            "count": 2,
            "tags": ["security"],
            "role": "guards",
            "specialization": "perimeter_security",
        },
        {
            "settlement_id": "settlement_test",
            "count": 2,
            "tags": ["security"],
            "role": "guards",
            "specialization": "patrol_operations",
        },
        {
            "settlement_id": "settlement_test",
            "count": 2,
            "tags": ["security"],
            "role": "guards",
            "specialization": "reconnaissance",
        },
        {
            "settlement_id": "settlement_test",
            "count": 100,
            "tags": ["labor"],
            "role": "workers",
            "specialization": "farming",
        },
    ]

    assert settlement_military_strength(settlement, cohorts) == 2
    assert target_influence_radius(settlement, cohorts) == 2.7


def test_influence_radius_growth_shrink_and_cap_are_weekly_bounded():
    content = load_territory_content()
    settlement = {"id": "settlement_test", "tier": 4}
    guards = [{
        "settlement_id": "settlement_test",
        "count": 100,
        "tags": ["security"],
        "role": "guards",
        "specialization": "perimeter_security",
    }]
    initialize_settlement_radii(settlement, content)

    initial = settlement["influence_radius"]
    update_settlement_radii(settlement, guards, content)

    assert settlement["home_radius"] == 1.25
    assert settlement["influence_radius"] - initial == 0.5
    for _ in range(20):
        update_settlement_radii(settlement, guards, content)
    assert settlement["influence_radius"] == 6.25

    before_shrink = settlement["influence_radius"]
    update_settlement_radii(settlement, [], content)
    assert before_shrink - settlement["influence_radius"] == 0.5
    assert settlement["home_radius"] == 1.25


def test_current_world_generation_initializes_radii_but_legacy_does_not():
    current = generate_initial_world_state([], seed=812, rules="current")
    legacy = generate_initial_world_state([], seed=812, rules="legacy")

    assert current.settlements
    assert all(
        "home_radius" in settlement and "influence_radius" in settlement
        for settlement in current.settlements
    )
    assert all(
        "home_radius" not in settlement and "influence_radius" not in settlement
        for settlement in legacy.settlements
    )


def test_territory_recalculation_is_current_rule_and_weekly_only(monkeypatch):
    world = WorldState.from_dict({
        "currentDay": 1,
        "foodEconomyVersion": 1,
        "locations": [{"id": "school", "type": "school"}],
        "settlements": [{
            "id": "settlement_test",
            "location_id": "school",
            "population": 6,
            "status": "stable",
            "stores": {
                "food": 60,
                "water": 60,
                "building_materials": 1,
                "medical_supplies": 0,
            },
            "founded_day": 1,
        }],
    })
    settlement = world.settlements[0]
    initialize_settlement_radii(settlement)
    calls = []
    original_update = settlement_tick_module.update_settlement_radii

    def track_update(*args, **kwargs):
        calls.append(args[0]["id"])
        return original_update(*args, **kwargs)

    monkeypatch.setattr(
        settlement_tick_module,
        "update_settlement_radii",
        track_update,
    )
    tick = SettlementTick(812, rules="current")
    tick.advance_days(world, 5, first_day=2)
    assert calls == []

    tick.advance_days(world, 1, first_day=7)
    assert calls == ["settlement_test"]

    legacy_world = WorldState.from_dict({
        "currentDay": 1,
        "locations": [{"id": "school", "type": "school"}],
        "settlements": [{
            "id": "settlement_legacy",
            "location_id": "school",
            "population": 6,
            "status": "stable",
        }],
    })
    SettlementTick(812, rules="legacy").advance_days(
        legacy_world,
        1,
        first_day=7,
    )
    assert "home_radius" not in legacy_world.settlements[0]
    assert "influence_radius" not in legacy_world.settlements[0]


from cohort_system import (
    cohort_projection_summary,
    cohort_summary_line,
    initialize_settlement_cohorts,
    reconcile_settlement_cohorts,
    stable_cohort_id,
)
from cohorts_content import load_cohort_tags_content, load_cohorts_content
from world_state import WorldState


def _world(location_type, district_role, *, farms=None):
    return {
        "seed": 23,
        "locations": [{
            "id": "location_test",
            "type": location_type,
            "district": "district_test",
        }],
        "cityLayout": {
            "districts": [{
                "id": "district_test",
                "role": district_role,
            }],
        },
        "farms": farms or [],
        "herds": [],
    }


def _settlement(population):
    return {
        "id": "settlement_test",
        "location_id": "location_test",
        "population": population,
    }


def test_cohort_content_describes_known_tags_and_keeps_templates_open():
    known_tags = load_cohort_tags_content()
    cohorts = load_cohorts_content()

    assert {tag.id for tag in known_tags.tags}
    assert all(tag.meaning.strip() for tag in known_tags.tags)
    assert {template.id for template in cohorts.templates} >= {
        "general_workers",
        "children_and_elders",
        "miners",
        "teachers",
        "students",
    }
    assert any(template.required_asset_collection == "farms" for template in cohorts.templates)


def test_initial_cohorts_are_template_driven_deterministic_and_balanced():
    settlement_a = _settlement(37)
    settlement_b = _settlement(37)
    cohorts_a = []
    cohorts_b = []
    world = _world("mine", "industrial")

    initialize_settlement_cohorts(world, settlement_a, cohorts_a)
    initialize_settlement_cohorts(world, settlement_b, cohorts_b)

    assert cohorts_a == cohorts_b
    assert sum(cohort["count"] for cohort in cohorts_a) == 37
    miners = next(cohort for cohort in cohorts_a if cohort["name"] == "Miners")
    assert {"mechanical", "tunnelling"}.issubset(miners["tags"])
    assert all(
        set(cohort) >= {
            "id",
            "settlement_id",
            "name",
            "tags",
            "count",
            "morale",
            "loyalty",
            "grievances",
            "demands",
        }
        for cohort in cohorts_a
    )
    assert stable_cohort_id("settlement_test", "Miners", miners["tags"]) == miners["id"]


def test_small_settlements_include_baseline_groups_when_population_allows():
    settlement = _settlement(2)
    cohorts = []

    initialize_settlement_cohorts(_world("mine", "industrial"), settlement, cohorts)

    assert {cohort["name"] for cohort in cohorts} == {
        "General workers",
        "Children and elders",
    }
    assert sum(cohort["count"] for cohort in cohorts) == 2


def test_school_cohorts_match_district_or_location_templates():
    settlement = _settlement(50)
    cohorts = []

    initialize_settlement_cohorts(_world("office", "education"), settlement, cohorts)

    names = {cohort["name"] for cohort in cohorts}
    assert {"Teachers", "Students"}.issubset(names)


def test_farm_templates_require_assets_and_unknown_tags_survive_reconciliation():
    settlement = _settlement(20)
    cohorts = []
    world = _world("school", "education")
    initialize_settlement_cohorts(world, settlement, cohorts)
    assert "Farmers" not in {cohort["name"] for cohort in cohorts}

    custom = {
        "id": stable_cohort_id(
            settlement["id"],
            "Uncatalogued residents",
            ["new_tag_from_event"],
        ),
        "settlement_id": settlement["id"],
        "name": "Uncatalogued residents",
        "tags": ["new_tag_from_event"],
        "count": 20,
        "morale": 51,
        "loyalty": 49,
        "grievances": [{"text": "A short concern", "severity": 2}],
        "demands": ["Fair access to tools"],
    }
    cohorts[:] = [custom]
    settlement["population"] = 17

    reconcile_settlement_cohorts(settlement, cohorts)

    assert cohorts == [{**custom, "count": 17}]


def test_unknown_cohort_tags_survive_world_state_round_trip():
    cohort = {
        "id": "cohort_custom",
        "settlement_id": "settlement_test",
        "name": "Uncatalogued residents",
        "tags": ["tag_from_a_future_event"],
        "count": 4,
        "morale": 60,
        "loyalty": 45,
        "grievances": [{"text": "A concise grievance", "severity": 3}],
        "demands": ["Keep the well clean"],
    }

    world = WorldState.from_dict({"cohorts": [cohort]})

    assert world.to_dict()["cohorts"] == [cohort]


def test_reconciliation_is_proportional_deterministic_and_drops_empty_cohorts():
    settlement = _settlement(7)
    records = [
        {
            "id": f"cohort_{index}",
            "settlement_id": settlement["id"],
            "name": f"Group {index}",
            "tags": [f"tag_{index}"],
            "count": 1,
        }
        for index in range(3)
    ]
    first = [dict(record) for record in records]
    second = [dict(record) for record in records]
    settlement["population"] = 2

    reconcile_settlement_cohorts(settlement, first)
    reconcile_settlement_cohorts(settlement, second)

    assert first == second
    assert sum(cohort["count"] for cohort in first) == 2
    assert all(cohort["count"] > 0 for cohort in first)


def test_migration_arrivals_join_largest_fitting_cohort_with_hash_ties():
    settlement = _settlement(10)
    records = [
        {
            "id": "farmers_a",
            "settlement_id": settlement["id"],
            "name": "Farmers",
            "tags": ["farming"],
            "count": 5,
        },
        {
            "id": "farmers_b",
            "settlement_id": settlement["id"],
            "name": "Farm workers",
            "tags": ["farming"],
            "count": 5,
        },
        {
            "id": "workers",
            "settlement_id": settlement["id"],
            "name": "Workers",
            "tags": ["workers"],
            "count": 0,
        },
    ]
    settlement["population"] = 14
    kwargs = {
        "arrivals": 4,
        "preferred_tags": ("farming",),
        "arrival_key": "day-7",
        "seed": 19,
    }

    first = [dict(record) for record in records]
    second = [dict(record) for record in records]
    reconcile_settlement_cohorts(settlement, first, **kwargs)
    reconcile_settlement_cohorts(settlement, second, **kwargs)
    result = {cohort["id"]: cohort["count"] for cohort in first}

    assert first == second
    assert result["farmers_a"] + result["farmers_b"] == 14
    assert result.get("workers", 0) == 0
    assert sum(result.values()) == settlement["population"]


def test_projection_limits_cohort_count_tags_and_narration_line_length():
    config = load_cohorts_content().projection
    cohorts = [
        {
            "id": f"cohort_{index}",
            "settlement_id": "settlement_test",
            "name": "A very long cohort name " * 4,
            "tags": [f"unknown_{tag}" for tag in range(8)],
            "count": 20 - index,
            "morale": index * 10,
        }
        for index in range(5)
    ]

    summary = cohort_projection_summary(cohorts, "settlement_test")

    assert summary is not None
    assert len(summary["topCohorts"]) == config.top_cohorts
    assert all(
        len(cohort["tags"]) == config.tags_per_cohort
        for cohort in summary["topCohorts"]
    )
    assert 0 <= summary["overallMorale"] <= 100
    line = cohort_summary_line(summary)
    assert len(line) <= config.narration_max_length
    assert "\n" not in line

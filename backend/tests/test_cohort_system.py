import json
from pathlib import Path

import pytest

from cohort_system import (
    cohort_projection_summary,
    cohort_summary_line,
    initialize_settlement_cohorts,
    reconcile_settlement_cohorts,
    reevaluate_settlement_cohort_templates,
    stable_cohort_id,
)
from cohorts_content import (
    CohortMetric,
    CohortTemplate,
    CohortsContent,
    _validate_metrics,
    _validate_templates,
    load_cohort_tags_content,
    load_cohorts_content,
)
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
    assert cohorts.reevaluate_interval_days == 7
    assert cohorts.defaults.outsider_openness == 50
    assert all(0 <= template.outsider_openness <= 100 for template in cohorts.templates)


def test_cohort_metrics_require_unique_ids_and_known_tags():
    known_tags = frozenset(tag.id for tag in load_cohort_tags_content().tags)
    metric = CohortMetric(
        id="guard_share",
        tags=("security",),
        measure="share",
    )
    _validate_metrics((metric,), known_tags)

    with pytest.raises(ValueError, match="metric ids must be unique"):
        _validate_metrics((metric, metric), known_tags)
    with pytest.raises(ValueError, match="unknown tags: unknown_role"):
        _validate_metrics(
            (
                CohortMetric(
                    id="unknown_metric",
                    tags=("unknown_role",),
                    measure="count",
                ),
            ),
            known_tags,
        )


def test_cohort_template_rejects_out_of_range_outsider_openness():
    path = Path(__file__).resolve().parents[1] / "content" / "cohorts.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["templates"][0]["outsider_openness"] = 101

    with pytest.raises(ValueError):
        CohortsContent.model_validate(content)


def test_legacy_templates_default_role_without_changing_generated_cohort_ids():
    templates = load_cohorts_content().templates
    original_templates = {
        "general_workers": ("General workers", ("workers",)),
        "children_and_elders": (
            "Children and elders",
            ("children", "elders"),
        ),
        "miners": ("Miners", ("mining", "mechanical", "tunnelling")),
        "teachers": ("Teachers", ("education", "teaching")),
        "students": ("Students", ("students", "education")),
        "farmers": ("Farmers", ("farmers", "farming")),
    }
    worlds = (
        _world("school", "residential"),
        _world("underground_tunnel", "residential"),
        _world(
            "school",
            "residential",
            farms=[{"id": "farm_test", "location_id": "location_test"}],
        ),
    )
    generated_ids = {}
    for world in worlds:
        cohorts = []
        initialize_settlement_cohorts(world, _settlement(80), cohorts)
        generated_ids.update({
            cohort["name"]: cohort["id"]
            for cohort in cohorts
        })

    templates_by_id = {template.id: template for template in templates}
    for template_id, (name, tags) in original_templates.items():
        assert templates_by_id[template_id].name == name
        assert templates_by_id[template_id].tags == tags
        assert generated_ids[name] == stable_cohort_id(
            "settlement_test",
            name,
            list(tags),
        )

    template_without_role = CohortTemplate.model_validate({
        "id": "test_default_role",
        "name": "Test group",
        "tags": ["test"],
        "weight": 1,
        "outsider_openness": 50,
    })
    assert template_without_role.role == template_without_role.id
    assert "role" not in template_without_role.model_fields_set


def test_cohort_template_specialization_with_zero_minimum_needs_allocation(monkeypatch):
    import cohort_system

    content = load_cohorts_content()
    specialized = CohortTemplate.model_validate({
        "id": "woodworkers",
        "name": "Woodworkers",
        "role": "craft workers",
        "specialization": "woodworking",
        "description": "Build and repair wooden tools.",
        "tags": ["crafting"],
        "weight": 1,
        "minimum_count": 0,
        "outsider_openness": 50,
    })
    monkeypatch.setattr(
        cohort_system,
        "load_cohorts_content",
        lambda: content.model_copy(update={"templates": (specialized,)}),
    )

    empty_settlement = _settlement(0)
    empty_cohorts = []
    initialize_settlement_cohorts(_world("school", "residential"), empty_settlement, empty_cohorts)
    assert empty_cohorts == []

    populated_settlement = _settlement(1)
    populated_cohorts = []
    initialize_settlement_cohorts(
        _world("school", "residential"),
        populated_settlement,
        populated_cohorts,
    )
    assert len(populated_cohorts) == 1
    assert populated_cohorts[0]["role"] == "craft workers"
    assert populated_cohorts[0]["specialization"] == "woodworking"
    assert "description" not in populated_cohorts[0]
    assert populated_cohorts[0]["count"] == 1


def test_cohort_template_ids_names_and_selectors_are_validated():
    templates = load_cohorts_content().templates
    with pytest.raises(ValueError, match="ids must be unique"):
        _validate_templates(templates + (templates[0],))

    duplicate_name = templates[1].model_copy(update={"name": templates[0].name})
    with pytest.raises(ValueError, match="names must be unique"):
        _validate_templates((templates[0], duplicate_name, *templates[2:]))

    unknown_location = templates[0].model_copy(
        update={"location_types": ("not_a_world_location",)}
    )
    with pytest.raises(ValueError, match="unknown location types"):
        _validate_templates((unknown_location, *templates[1:]))

    unknown_role = templates[0].model_copy(
        update={"district_roles": ("not_a_world_role",)}
    )
    with pytest.raises(ValueError, match="unknown district roles"):
        _validate_templates((unknown_role, *templates[1:]))


def test_initial_cohorts_are_template_driven_deterministic_and_balanced():
    settlement_a = _settlement(37)
    settlement_b = _settlement(37)
    cohorts_a = []
    cohorts_b = []
    world = _world("underground_tunnel", "residential")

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

    initialize_settlement_cohorts(
        _world("underground_tunnel", "residential"),
        settlement,
        cohorts,
    )

    assert {cohort["name"] for cohort in cohorts} == {
        "General workers",
        "Children and elders",
    }
    assert sum(cohort["count"] for cohort in cohorts) == 2


def test_school_cohorts_match_school_location_templates():
    settlement = _settlement(50)
    cohorts = []

    initialize_settlement_cohorts(_world("school", "residential"), settlement, cohorts)

    names = {cohort["name"] for cohort in cohorts}
    assert {"Teachers", "Students"}.issubset(names)


def test_farm_templates_require_assets_and_unknown_tags_survive_reconciliation():
    settlement = _settlement(20)
    cohorts = []
    world = _world("school", "residential")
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


def test_characters_default_empty_and_round_trip_without_changing_records():
    legacy_world = WorldState.from_dict({})
    old_room_world = WorldState.from_dict({"cohorts": []})
    character = {
        "id": "character_stable_id",
        "name": "Mara Voss",
        "settlement_id": "settlement_test",
        "cohort_id": None,
        "role": "leader",
        "tags": [],
        "traits": ["calm", "pragmatic"],
        "outsider_openness": 55,
        "status": "active",
        "created_day": 4,
        "departed_day": None,
    }

    assert legacy_world.characters == []
    assert old_room_world.characters == []

    world = WorldState.from_dict({"characters": [character]})

    assert world.characters == [character]
    assert world.to_dict()["characters"] == [character]
    assert world._to_dict_shallow()["characters"] == [character]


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


def test_migration_arrivals_split_proportionally_across_matching_cohorts():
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
    assert result["farmers_a"] == result["farmers_b"] == 7
    assert result.get("workers", 0) == 0
    assert sum(result.values()) == settlement["population"]


def test_migration_arrivals_fall_back_to_all_cohorts_without_a_tag_match():
    settlement = _settlement(10)
    records = [
        {
            "id": "workers_a",
            "settlement_id": settlement["id"],
            "name": "Workers A",
            "tags": ["workers"],
            "count": 5,
        },
        {
            "id": "workers_b",
            "settlement_id": settlement["id"],
            "name": "Workers B",
            "tags": ["workers"],
            "count": 5,
        },
    ]
    settlement["population"] = 13

    reconcile_settlement_cohorts(
        settlement,
        records,
        arrivals=3,
        preferred_tags=("farming",),
        arrival_key="week-4",
        seed=19,
    )

    assert sorted(cohort["count"] for cohort in records) == [6, 7]
    assert sum(cohort["count"] for cohort in records) == 13


def test_weekly_template_reevaluation_adds_matching_cohorts_without_shrinking_donors_to_zero():
    settlement = _settlement(10)
    world = _world(
        "school",
        "residential",
        farms=[{"id": "farm_test", "location_id": "location_test"}],
    )
    cohorts = [
        {
            "id": "workers",
            "settlement_id": settlement["id"],
            "name": "General workers",
            "tags": ["workers"],
            "count": 7,
            "morale": 50,
            "loyalty": 50,
        },
        {
            "id": "families",
            "settlement_id": settlement["id"],
            "name": "Children and elders",
            "tags": ["children", "elders"],
            "count": 3,
            "morale": 50,
            "loyalty": 50,
        },
    ]
    original_total = sum(cohort["count"] for cohort in cohorts)

    created = reevaluate_settlement_cohort_templates(
        world,
        settlement,
        cohorts,
        day=7,
    )

    assert {"Farmers", "Teachers", "Students"} <= {
        cohort["name"] for cohort in created
    }
    assert all(cohort["count"] >= 1 for cohort in cohorts)
    assert sum(cohort["count"] for cohort in cohorts) == original_total
    farmers = next(cohort for cohort in cohorts if cohort["name"] == "Farmers")
    assert farmers["outsider_openness"] == next(
        template.outsider_openness
        for template in load_cohorts_content().templates
        if template.name == "Farmers"
    )

    world["farms"] = []
    reevaluate_settlement_cohort_templates(
        world,
        settlement,
        cohorts,
        day=14,
    )
    assert farmers in cohorts
    assert sum(cohort["count"] for cohort in cohorts) == original_total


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

import copy

import pytest
from pydantic import ValidationError

from world_content import (
    FactionSeed,
    FactionStanceRules,
    SettlementSeed,
    WorldContent,
    load_world_content,
)
from world_state import WorldState, generate_initial_world_state, normalize_settlement_record


def test_world_content_is_strict_and_references_are_valid():
    content = load_world_content()

    assert len(content.factions.factions) == 3
    assert len(content.settlements.settlements) == 3
    assert len(content.npcs.npcs) == 8
    assert content.faction_rules.faction_disposition_scale_factor == 5
    assert content.faction_rules.max_effect_change == 5
    assert content.faction_rules.max_player_attention == 100
    assert content.faction_rules.attention_decay_per_day == 1
    assert content.faction_rules.surface_faction_events_to_active_events is True
    assert content.faction_rules.decisions.weighted_draw_k == 2
    assert content.faction_rules.max_factions == 8
    independent_seed = SettlementSeed.model_validate({
        "id": "independent",
        "name": "Independent",
        "location_type": "school",
        "population": 4,
        "morale": 50,
        "unrest": 0,
        "defense": 20,
        "stores": {},
        "status": "stable",
        "founded_day": 1,
    })
    assert independent_seed.faction_id is None

    content_data = content.model_dump()
    content_data["settlements"]["settlements"][0]["faction_id"] = None
    WorldContent.model_validate(content_data)
    content_data["settlements"]["settlements"][0]["faction_id"] = "faction_missing"
    with pytest.raises(ValidationError, match="references an unknown faction"):
        WorldContent.model_validate(content_data)

    with pytest.raises(ValidationError):
        FactionSeed.model_validate({
            "id": "faction_extra",
            "name": "Unexpected",
            "legacy_ideology": "survival",
            "ideology_tags": [],
            "goals": [],
            "strength": 1,
            "roaming_population": 0,
            "military_strength": 1,
            "resources": {},
            "territory_types": [],
            "initial_dispositions": {},
            "initial_stances": {},
            "player_disposition": 0,
            "leader_npc_id": "npc_missing",
            "council_seats": 0,
            "unexpected": True,
        })


def test_faction_stance_threshold_content_must_be_ordered():
    rules = load_world_content().faction_rules.stances.model_dump()

    with pytest.raises(ValidationError, match="thresholds must descend"):
        FactionStanceRules.model_validate({
            **rules,
            "friendly_min": rules["allied_min"],
        })


def test_new_world_seeding_is_deterministic_and_references_are_resolved():
    first = generate_initial_world_state([], seed=38).to_dict()
    second = generate_initial_world_state([], seed=38).to_dict()

    assert first == second
    assert len(first["factions"]) == 3
    assert len(first["settlements"]) == 3
    assert len(first["npcs"]) == 8
    assert set(first["npcs"]) == {
        npc["id"] for npc in first["npcs"].values()
    }
    location_ids = {location["id"] for location in first["locations"]}
    faction_ids = {faction["id"] for faction in first["factions"]}
    settled_locations = {
        settlement["location_id"]: settlement["id"]
        for settlement in first["settlements"]
    }
    for location in first["locations"]:
        settlement_id = settled_locations.get(location["id"])
        assert location["isSettled"] is (settlement_id is not None)
        assert location["settlementId"] == settlement_id
    for settlement in first["settlements"]:
        assert settlement["location_id"] in location_ids
        assert settlement["location"] == settlement["location_id"]
        assert settlement["tier"] == 1
        assert settlement["faction_id"] in faction_ids
        assert settlement["leader_npc_id"] in first["npcs"]
    current = generate_initial_world_state([], seed=38, rules="current").to_dict()
    assert all(
        "leader_npc_id" not in settlement
        for settlement in current["settlements"]
    )
    assert all(
        isinstance(settlement["faction_id"], str)
        for settlement in current["settlements"]
    )
    for faction in first["factions"]:
        assert set(faction["player_dispositions"]) == {
            player["id"] for player in first["players"]
        }
        assert set(faction["relationships"]) == faction_ids - {faction["id"]}


def test_current_worlds_start_with_fitting_food_assets_without_moving_locations():
    from animals_content import load_animals_content
    from animals_system import herd_capacity
    from crops_content import load_crops_content
    from environment_content import load_environment_content
    from farm_system import best_season_resilient_crop, crop_fit
    from game_data import fresh_room_state

    content = load_world_content().settlements.defaults
    crops = load_crops_content()
    animals = load_animals_content()
    legacy = generate_initial_world_state([], seed=1)
    generated = {
        1: WorldState.from_dict(
            fresh_room_state(seed=1)["world_state"],
        ),
        2: generate_initial_world_state([], seed=2, rules="current"),
        3: generate_initial_world_state([], seed=3, rules="current"),
    }
    repeat = generate_initial_world_state([], seed=3, rules="current")
    assert repeat.farms == generated[3].farms
    assert repeat.herds == generated[3].herds

    legacy_coordinates = {
        location["id"]: location["coordinates"]
        for location in legacy.locations
    }
    assert generated[1].foodEconomyVersion == 1
    assert {
        location["id"]: location["coordinates"]
        for location in generated[1].locations
    } == legacy_coordinates

    for world in generated.values():
        assert world.foodEconomyVersion == 1
        assert len(world.farms) == len(world.settlements) * content.starting_assets.farms_per_settlement
        assert len(world.herds) == len(world.settlements)
        locations = {location["id"]: location for location in world.locations}
        for settlement in world.settlements:
            location_id = settlement["location_id"]
            location = locations[location_id]
            assert settlement["stores"]["food"] == content.starting_assets.food_stores
            best_crop = best_season_resilient_crop(
                content.starting_assets.farm_crop_candidates,
                location["environment"],
                world.currentSeason,
                crops,
            )
            assert best_crop is not None
            farms = [
                farm for farm in world.farms
                if farm["location_id"] == location_id
            ]
            herds = [
                herd for herd in world.herds
                if herd["location_id"] == location_id
            ]
            assert len(farms) == content.starting_assets.farms_per_settlement
            assert any(
                crop is not None
                and "winter" in crop.allowed_environment.seasons
                and crop.season_yield_multipliers.get("winter", 0.0) > 0.0
                for farm in farms
                for crop in [crops.crop_by_id(farm["crop"])]
            )
            assert len(herds) == 1
            for farm in farms:
                crop = crops.crop_by_id(farm["crop"])
                assert crop is not None
                assert crop.id == best_crop[0].id
                expected_size = (
                    content.starting_assets.marginal_farm_size
                    if best_crop[1] < content.starting_assets.marginal_fit_threshold
                    else content.starting_assets.farm_size
                )
                assert farm["size"] == expected_size
                assert crop.base_yield_per_size * max(
                    crop.season_yield_multipliers.values()
                ) <= 1.5
                assert crop_fit(
                    crop,
                    location["environment"],
                    world.currentSeason,
                    crops,
                )[0]
            herd = herds[0]
            species = animals.species_by_id(herd["species"])
            assert species is not None
            capacity, reason = herd_capacity(species, location["environment"])
            assert reason is None
            assert 0 < herd["count"] <= capacity

    ironworks = next(
        settlement for settlement in generated[2].settlements
        if settlement["id"] == "settlement_ironworks"
    )
    low_soil_ironworks = next(
        location for location in generated[2].locations
        if location["id"] == ironworks["location_id"]
    )
    environment = low_soil_ironworks["environment"]
    river_soil_delta = next(
        (
            override.soil_delta
            for override in load_environment_content().river_distance_overrides
            if environment["riverDistance"] <= override.maximum_distance_cells
        ),
        0.0,
    )
    assert environment["soil"] - river_soil_delta < 0.1
    assert any(
        herd["location_id"] == low_soil_ironworks["id"]
        and herd["species"] == "goat"
        for herd in generated[2].herds
    )


def test_starter_crop_candidates_are_ordinary_crops_and_data_has_no_free_grain():
    from crops_content import load_crops_content

    crops = load_crops_content()
    candidate_ids = load_world_content().settlements.defaults.starting_assets.farm_crop_candidates

    assert candidate_ids == ("rye", "barley", "beans", "rice")
    assert crops.crop_by_id("staple_grain") is None
    assert all(
        crop.base_yield_per_size
        * max(crop.season_yield_multipliers.values())
        <= 1.5
        for crop in crops.crops
    )


def test_legacy_room_loads_and_normalizes_settlements_without_converting_npcs():
    old_npc = {
        "id": "npc_player_only",
        "name": "Legacy Character",
        "traits": ["resourceful"],
    }
    old_settlement = {
        "id": "old_settlement",
        "name": "Old School",
        "location": "school",
        "coordinates": {"x": 2, "y": 3},
        "population": 42,
        "tier": 99,
        "foundedDay": 4,
        "founderId": "player_1",
    }
    raw = {
        "locations": [{"id": "school", "name": "Old School"}],
        "players": [{
            "id": "player_1",
            "entities": {"knownCharacters": [copy.deepcopy(old_npc)]},
        }],
        "settlements": [copy.deepcopy(old_settlement)],
    }
    original = copy.deepcopy(raw)

    world = WorldState.from_dict(raw)

    assert raw == original
    assert world.npcs == {}
    assert world.foodEconomyVersion == 0
    assert world.farms == []
    assert world.herds == []
    assert world.players[0]["entities"]["knownCharacters"] == [old_npc]
    normalized = world.settlements[0]
    assert normalized["location_id"] == normalized["location"] == "school"
    assert normalized["coordinates"] == {"x": 2, "y": 3}
    assert normalized["founderId"] == "player_1"
    assert normalized["founded_day"] == normalized["foundedDay"] == 4
    assert normalized["tier"] == 2
    assert normalized["stores"]["food"] == 0
    assert normalized["status"] == "stable"
    assert "food" in normalized["needs"]
    school = next(location for location in world.locations if location["id"] == "school")
    assert school["isSettled"] is True
    assert school["settlementId"] == "old_settlement"
    assert world.to_dict()["agreements"] == []


def test_optional_phase_extensions_load_and_round_trip():
    raw = {
        "locations": [{"id": "loc_1", "deposits": {"water": 4}}],
        "factions": [{"id": "faction_1", "pools": {"influence": 3}}],
        "settlements": [{
            "id": "settlement_1",
            "location_id": "loc_1",
            "population": 3,
            "facilities": ["clinic"],
        }],
        "agreements": [{"id": "agreement_1", "status": "proposed"}],
    }

    world = WorldState.from_dict(raw).to_dict()

    assert world["locations"][0]["deposits"] == {"water": 4}
    assert world["factions"][0]["pools"] == {"influence": 3}
    assert world["settlements"][0]["facilities"] == ["clinic"]
    assert world["agreements"] == raw["agreements"]


def test_settlement_normalizer_keeps_legacy_aliases_and_derives_tier():
    legacy = {
        "id": "legacy",
        "location": "loc_school",
        "coordinates": {"x": 1, "y": 2},
        "population": 31,
        "foundedDay": 3,
        "founderId": "player_1",
    }

    normalized = normalize_settlement_record(legacy)

    assert normalized["location_id"] == normalized["location"] == "loc_school"
    assert normalized["tier"] == 2
    assert normalized["founderId"] == "player_1"
    assert normalized["founded_day"] == normalized["foundedDay"] == 3
    assert normalized["faction_id"] is None
    assert "leader_npc_id" not in normalized


def test_world_normalization_marks_settlements_with_missing_locations():
    world = generate_initial_world_state([], 137, rules="current")
    raw = world.to_dict()
    orphan = raw["settlements"][0]
    orphan_location_id = orphan["location_id"]
    orphan_coordinates = copy.deepcopy(orphan["coordinates"])
    raw["locations"] = [
        location
        for location in raw["locations"]
        if location["id"] != orphan_location_id
    ]

    normalized = WorldState.from_dict(raw)

    normalized_orphan = next(
        item for item in normalized.settlements if item["id"] == orphan["id"]
    )
    valid_settlement = next(
        item
        for item in normalized.settlements
        if item["id"] != normalized_orphan["id"]
    )
    assert normalized_orphan["location_missing"] is True
    assert normalized_orphan["location_id"] == orphan_location_id
    assert normalized_orphan["location"] == orphan_location_id
    assert normalized_orphan["coordinates"] == orphan_coordinates
    assert valid_settlement["location_missing"] is False

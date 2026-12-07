import copy

import road_network as road_routes
import world_state as world_state_module
from environment_profiles import (
    apply_environment_profiles,
    environment_profile_for_coordinates,
)
from game_data import fresh_room_state
from simulation_engine import StructuredAction, SimulationEngine
from world_state import LOCATION_RESOURCE_PROFILES, WorldState, _assign_coordinates, _make_location, _generate_districts, generate_initial_world_state, materialize_poi, settlement_tier


def _location_ids_are_connected(network, location_ids):
    neighbors = {location_id: set() for location_id in location_ids}
    for link in network["links"]:
        neighbors[link["from"]].add(link["to"])
        neighbors[link["to"]].add(link["from"])
    reached = set()
    pending = [min(location_ids)]
    while pending:
        location_id = pending.pop()
        if location_id in reached:
            continue
        reached.add(location_id)
        pending.extend(neighbors[location_id] - reached)
    return reached == location_ids


def test_generate_initial_world_state_has_three_layers():
    world = generate_initial_world_state([], seed=11)

    assert world.geography
    assert any(feature["type"] == "river" for feature in world.geography)
    assert any(feature["type"] == "highway" for feature in world.geography)

    assert world.locations
    assert any(location["category"] == "Residential" for location in world.locations)
    assert any(location["category"] == "Commercial" for location in world.locations)
    assert any(location["category"] == "Infrastructure" for location in world.locations)

    assert world.poiTemplates
    assert any(template["name"] == "The Red Door" for template in world.poiTemplates)


def test_raw_cell_environment_matches_the_location_environment_formula():
    district = {
        "id": "district_test",
        "role": "default",
        "environment": {
            "soil": 0.45,
            "water_access": 0.6,
            "cold": 0.35,
            "contamination": 0.2,
        },
    }
    coordinates = {"x": 5, "y": 5}
    rivers = [{"type": "river", "cells": [[4, 5], [4, 6]]}]
    location = {
        "id": "location_test",
        "district": district["id"],
        "type": "school",
        "coordinates": copy.deepcopy(coordinates),
    }

    apply_environment_profiles(
        [district],
        [location],
        rivers,
        seed=17,
    )
    raw_cell_environment = environment_profile_for_coordinates(
        coordinates,
        district,
        "school",
        rivers,
    )

    assert location["environment"] == raw_cell_environment


def test_from_dict_skips_current_river_environment_and_road_generation(monkeypatch):
    world = generate_initial_world_state([], seed=11)
    state = world.to_dict()
    original_state = copy.deepcopy(state)

    def unexpected_regeneration(*args, **kwargs):
        raise AssertionError("Current generated geography should not be regenerated.")

    monkeypatch.setattr(
        world_state_module,
        "generate_river_features",
        unexpected_regeneration,
    )
    monkeypatch.setattr(
        world_state_module,
        "apply_environment_profiles",
        unexpected_regeneration,
    )
    monkeypatch.setattr(
        world_state_module,
        "generate_road_network",
        unexpected_regeneration,
    )

    restored = WorldState.from_dict(state)

    restored_state = restored.to_dict()
    assert restored_state["geography"] == state["geography"]
    assert restored_state["locations"] == state["locations"]
    assert restored_state["cityLayout"] == state["cityLayout"]
    assert state == original_state


def test_old_environment_profiles_are_rederived_without_moving_locations():
    world = generate_initial_world_state([], seed=11)
    state = world.to_dict()
    state["cityLayout"].pop("environmentProfileVersion")
    location = next(
        item
        for item in state["locations"]
        if item.get("environment", {}).get("riverDistance") == 1
        and item.get("type") not in {"paved_lot", "apartment", "industrial"}
    )
    location["environment"]["soil"] -= 0.2
    expected_coordinates = copy.deepcopy(
        {item["id"]: item.get("coordinates") for item in state["locations"]}
    )

    restored = WorldState.from_dict(state)

    restored_locations = {item["id"]: item for item in restored.locations}
    assert {
        location_id: item.get("coordinates")
        for location_id, item in restored_locations.items()
    } == expected_coordinates
    assert restored_locations[location["id"]]["environment"]["soil"] > location[
        "environment"
    ]["soil"]
    assert (
        restored.cityLayout["environmentProfileVersion"]
        == world_state_module.ENVIRONMENT_PROFILE_VERSION
    )


def test_river_soil_bonus_skips_built_over_locations():
    districts = [{
        "id": "district_1",
        "role": "default",
        "environment": {
            "soil": 0.6,
            "water_access": 0.4,
            "cold": 0.3,
            "contamination": 0.2,
        },
    }]
    location_types = ("farm", "apartment", "paved_lot", "industrial", "workshop")
    locations = [
        {
            "id": location_type,
            "type": location_type,
            "district": "district_1",
            "coordinates": {"x": 1, "y": 0},
        }
        for location_type in location_types
    ]

    world_state_module.apply_environment_profiles(
        districts,
        locations,
        [{"cells": [[1, 1]]}],
        seed=11,
    )
    profiles = {item["type"]: item["environment"] for item in locations}

    assert profiles["farm"]["soil"] == 1.0
    assert abs(profiles["apartment"]["soil"] - 0.4) < 1e-12
    assert profiles["paved_lot"]["soil"] == 0.0
    assert profiles["industrial"]["soil"] == 0.6
    assert abs(profiles["workshop"]["soil"] - 0.5) < 1e-12
    assert all(profile["water_access"] == 0.75 for profile in profiles.values())


def test_materialize_poi_adds_a_discovered_location():
    world = generate_initial_world_state([], seed=11)

    poi = materialize_poi(world, "poi_the_red_door")

    assert poi is not None
    assert poi["name"] == "The Red Door"
    assert poi["discovered"] is True
    assert poi["visibleState"]["status"] == "known"
    assert any(location["id"] == poi["id"] for location in world.locations)
    assert poi["connections"]
    assert poi["id"] in world.cityLayout["roadNetwork"]["access"]
    river_cells = {
        tuple(cell)
        for feature in world.geography
        if feature.get("type") == "river"
        for cell in feature.get("cells", [])
    }
    x, y = poi["coordinates"]["x"], poi["coordinates"]["y"]
    assert (x, y) not in river_cells
    assert y == 0 or (x, y - 1) not in river_cells


def test_generate_initial_world_state_includes_city_layout_and_procedural_traits():
    world = generate_initial_world_state([], seed=11)

    assert world.cityLayout["cityName"]
    assert world.cityLayout["districts"]
    assert world.cityLayout["roads"]
    assert world.cityLayout["roadNetwork"]["version"] == 3
    assert world.cityLayout["roadNetwork"]["subdiv"] == 4
    assert any(location.get("history") for location in world.locations)
    assert any(location.get("factionControl") is not None for location in world.locations)


def test_generated_river_is_seeded_clear_of_locations_and_has_required_waypoints():
    world = generate_initial_world_state([], seed=11)
    river = next(
        feature
        for feature in world.geography
        if feature.get("id") == "river_main"
    )
    river_cells = {tuple(cell) for cell in river["cells"]}

    assert river == next(
        feature
        for feature in generate_initial_world_state([], seed=11).geography
        if feature.get("id") == "river_main"
    )
    assert all(
        (location["coordinates"]["x"], location["coordinates"]["y"])
        not in river_cells
        for location in world.locations
    )
    assert all(
        (location["coordinates"]["x"], location["coordinates"]["y"] - 1)
        not in river_cells
        for location in world.locations
        if location["coordinates"]["y"] > 0
    )
    assert all(
        any(
            abs(location["coordinates"]["x"] - cell_x)
            + abs(location["coordinates"]["y"] - cell_y)
            == 1
            for cell_x, cell_y in river_cells
        )
        for location in world.locations
        if location["type"] in {"ferry_landing", "marina", "fishing_coop", "workshop"}
    )

    road_network = world.cityLayout["roadNetwork"]
    subdiv = road_network["subdiv"]
    bridge_nodes = [
        node for node in road_network["nodes"] if node.get("bridge") is True
    ]
    assert bridge_nodes
    for node in road_network["nodes"]:
        cells = road_routes._node_cells(
            (node["i"], node["j"]),
            world.cityLayout["gridSize"],
            subdiv,
        )
        assert bool(cells & river_cells) == (node.get("bridge") is True)
    assert road_network["bridges"]
    assert river["bridges"]
    recorded_bridge_cells = {
        (bridge["x"], bridge["y"])
        for feature in world.geography
        if feature.get("type") == "river"
        for bridge in feature.get("bridges", [])
    }
    for node in bridge_nodes:
        node_cells = road_routes._node_cells(
            (node["i"], node["j"]),
            world.cityLayout["gridSize"],
            subdiv,
        )
        assert node_cells & river_cells <= recorded_bridge_cells
    location_ids = {location["id"] for location in world.locations}
    adjacent = {location_id: set() for location_id in location_ids}
    for link in road_network["links"]:
        adjacent[link["from"]].add(link["to"])
        adjacent[link["to"]].add(link["from"])
    reached = set()
    pending = [min(location_ids)]
    while pending:
        location_id = pending.pop()
        if location_id in reached:
            continue
        reached.add(location_id)
        pending.extend(adjacent[location_id] - reached)
    assert reached == location_ids


def test_generated_worlds_are_robust_and_river_roads_cross_cleanly_for_200_seeds():
    for seed in range(1, 201):
        world = generate_initial_world_state([], seed=seed)
        river_cells = {
            tuple(cell)
            for feature in world.geography
            if feature.get("type") == "river"
            for cell in feature.get("cells", [])
        }
        location_cells = {
            (
                location["coordinates"]["x"],
                location["coordinates"]["y"],
            )
            for location in world.locations
        }
        assert not river_cells & location_cells, f"seed {seed} overlaps a location"

        network = world.cityLayout["roadNetwork"]
        location_ids = {location["id"] for location in world.locations}
        assert _location_ids_are_connected(network, location_ids), (
            f"seed {seed} has disconnected locations"
        )

        if seed > 40:
            continue

        grid_size = world.cityLayout["gridSize"]
        subdiv = network["subdiv"]
        for node in network["nodes"]:
            node_cells = road_routes._node_cells(
                (node["i"], node["j"]),
                grid_size,
                subdiv,
            )
            assert bool(node_cells & river_cells) == (node.get("bridge") is True), (
                f"seed {seed} has an incorrectly flagged bridge node {node}"
            )

        river_tangents = road_routes._river_tangents(
            [
                [tuple(cell) for cell in path]
                for path in network["riverPaths"]
            ],
            river_cells,
        )
        for link in network["links"]:
            crossing_direction = None
            crossed_cells = set()
            for start, end in zip(link["path"], link["path"][1:]):
                start_node = (start[0], start[1])
                end_node = (end[0], end[1])
                edge_cells = road_routes._edge_cells(
                    start_node,
                    end_node,
                    grid_size,
                    subdiv,
                ) & river_cells
                if not edge_cells:
                    crossing_direction = None
                    crossed_cells.clear()
                    continue

                direction = road_routes.DIRECTION_INDEX[
                    (end_node[0] - start_node[0], end_node[1] - start_node[1])
                ]
                if crossing_direction is None:
                    if direction not in road_routes._perpendicular_directions(
                        edge_cells,
                        river_tangents,
                    ):
                        continue
                    crossing_direction = direction
                else:
                    assert direction == crossing_direction, (
                        f"seed {seed} turns while crossing the river"
                    )

                crossed_cells.update(edge_cells)
                assert len(crossed_cells) <= 2, (
                    f"seed {seed} crosses more than two consecutive river cells"
                )


def test_old_world_normalization_migrates_river_without_moving_locations():
    from world_state import WorldState

    world = generate_initial_world_state([], seed=23)
    old_state = world.to_dict()
    before_coordinates = {
        location["id"]: copy.deepcopy(location["coordinates"])
        for location in old_state["locations"]
    }
    old_state["geography"] = [
        {
            "type": "river",
            "name": "Ashen River",
            "path": [{"x": 1, "y": 0}, {"x": 1, "y": 9}],
        }
        if feature.get("type") == "river"
        else feature
        for feature in old_state["geography"]
    ]
    old_state["cityLayout"]["roadNetwork"]["version"] = 2

    migrated = WorldState.from_dict(old_state)

    assert {
        location["id"]: location["coordinates"]
        for location in migrated.locations
    } == before_coordinates
    assert any(feature.get("id") == "river_main" for feature in migrated.geography)
    assert migrated.cityLayout["roadNetwork"]["version"] == 3
    assert all(
        isinstance(feature.get("cells"), list)
        for feature in migrated.geography
        if feature.get("type") == "river"
    )


def test_district_and_location_environment_profiles_are_normalized():
    world = generate_initial_world_state([], seed=51)
    expected_stats = {"soil", "water_access", "cold", "contamination"}

    assert world.cityLayout["districts"]
    assert all(
        expected_stats <= set(district["environment"])
        for district in world.cityLayout["districts"]
    )
    assert all(
        expected_stats <= set(location["environment"])
        and "riverDistance" in location["environment"]
        for location in world.locations
    )


def test_calendar_properties_follow_current_day_after_advancing():
    world = generate_initial_world_state([], seed=8)
    world.currentDay = 91

    state = world.to_dict()

    assert state["currentSeason"] == "summer"
    assert state["dayOfYear"] == 91
    assert state["currentYear"] == 1


def test_world_state_separates_actual_player_and_rumored_layers():
    world = generate_initial_world_state([], seed=21)

    assert world.actualWorld["locations"]
    assert world.playerKnownWorld["locations"]
    assert world.rumoredWorld["rumors"]
    assert len(world.actualWorld["locations"]) >= len(world.playerKnownWorld["locations"])


def test_simulation_engine_registers_validated_discovery():
    world = generate_initial_world_state([], seed=7)
    world.proposedDiscoveries = [{
        "id": "proposal_search_1",
        "templateId": "poi_the_bunker",
        "source": "search",
        "confidence": 0.95,
        "kind": "poi",
    }]

    result = SimulationEngine(seed=7).apply(
        world,
        StructuredAction(
            actionId="action_search_1",
            actionType="search",
            actor="player_1",
            target="location_central_hospital_1",
        ),
    )

    assert len(result.updatedWorldState["locations"]) > len(world.locations)
    assert any(item.get("source") == "search" for item in result.updatedWorldState.get("proposedDiscoveries", []))


def test_fresh_room_state_assigns_unique_seeded_spawns_and_local_knowledge():
    room_state = fresh_room_state(seed=404)

    spawn_ids = {
        slot: room_state["players"][slot]["facts"].get("spawnLocationId")
        for slot in ["1", "2", "3"]
    }
    assert len(set(spawn_ids.values())) == 3
    assert all(room_state["players"][slot]["facts"].get("location") for slot in ["1", "2", "3"])
    assert all(room_state["players"][slot]["facts"].get("knownNearbyLocations") for slot in ["1", "2", "3"])


def test_fresh_room_state_changes_spawn_assignments_between_room_seeds():
    first_room = fresh_room_state(seed=404)
    second_room = fresh_room_state(seed=405)

    first_assignments = {
        slot: first_room["players"][slot]["facts"].get("spawnLocationId")
        for slot in ["1", "2", "3"]
    }
    second_assignments = {
        slot: second_room["players"][slot]["facts"].get("spawnLocationId")
        for slot in ["1", "2", "3"]
    }

    assert first_assignments != second_assignments


def test_world_players_start_with_empty_entity_ledgers():
    world = generate_initial_world_state([], seed=11)

    assert all(player["entities"] == {"companions": [], "possessions": []} for player in world.players)


def test_location_resources_follow_type_profiles_deterministically():
    district = {"id": "district_test"}
    hospital = _make_location("Test Hospital", "Infrastructure", "hospital", district, 404, 1, discovered=True, visibility="known")
    same_hospital = _make_location("Test Hospital", "Infrastructure", "hospital", district, 404, 1, discovered=True, visibility="known")

    assert set(hospital["resources"]) == set(LOCATION_RESOURCE_PROFILES["hospital"])
    assert hospital["resourcesMax"] == hospital["resources"]
    assert hospital["resources"] == same_hospital["resources"]
    assert 2 <= hospital["resources"]["medical_supplies"] <= 6


def test_secret_cache_gets_one_seeded_wildcard_resource():
    cache = _make_location("Test Cache", "Discoverable", "secret_cache", {"id": "district_test"}, 404, 1, discovered=False, visibility="unknown")

    assert len(cache["resources"]) == 1
    assert 3 <= next(iter(cache["resources"].values())) <= 8


def test_unknown_location_type_uses_defensive_food_fallback():
    location = _make_location("Future Site", "Test", "future_type", {"id": "district_test"}, 404, 1, discovered=True, visibility="known")

    assert set(location["resources"]) == {"food"}
    assert 0 <= location["resources"]["food"] <= 2


def test_settlement_tier_thresholds_have_no_upper_population_cap():
    assert settlement_tier(1) == 1
    assert settlement_tier(30) == 1
    assert settlement_tier(31) == 2
    assert settlement_tier(100) == 2
    assert settlement_tier(101) == 3
    assert settlement_tier(200) == 3
    assert settlement_tier(201) == 4
    assert settlement_tier(500) == 4
    assert settlement_tier(10000) == 4


def test_coordinate_assignment_relaxes_spacing_without_collisions():
    districts = [{"id": "district_test", "area": {"x": 0, "y": 0, "width": 8, "height": 8}}]
    location_ids = [f"location_{index}" for index in range(5)]
    assigned = _assign_coordinates({"district_test": location_ids}, districts, seed=404)

    assert len(set(assigned.values())) == len(location_ids)
    distances = [
        ((assigned[left][0] - assigned[right][0]) ** 2 + (assigned[left][1] - assigned[right][1]) ** 2) ** 0.5
        for index, left in enumerate(location_ids)
        for right in location_ids[index + 1:]
    ]
    assert min(distances) >= 1.41


def test_same_role_locations_balance_across_duplicate_role_districts():
    districts = _generate_districts(404)
    duplicate_role = next(
        role for role in {district["role"] for district in districts}
        if sum(district["role"] == role for district in districts) > 1
    )
    role_districts = [district for district in districts if district["role"] == duplicate_role]
    locations = generate_initial_world_state([], seed=404).locations
    assigned = [location for location in locations if location["district"] in {district["id"] for district in role_districts}]

    if assigned:
        counts = {district["id"]: 0 for district in role_districts}
        for location in assigned:
            counts[location["district"]] += 1
        assert max(counts.values()) - min(counts.values()) <= 1

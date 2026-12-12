from world_state import WorldState, generate_initial_world_state, materialize_poi, materialize_emergent_location
from information_layer import InformationLayer


def test_met_settlement_projection_includes_server_computed_tier():
    world = WorldState.from_dict({
        "players": [{"id": "player_1"}],
        "locations": [{"id": "school", "name": "School"}],
        "settlements": [{
            "id": "settlement_school",
            "location_id": "school",
            "population": 101,
        }],
    })
    layer = InformationLayer()
    layer.discover_settlement(
        world,
        player_id="player_1",
        settlement_id="settlement_school",
        level="met",
    )

    projected = layer.get_player_known_world(
        world,
        player_id="player_1",
    )["settlements"][0]

    assert projected["tier"] == 3
    assert "population" in projected


def test_territory_radii_are_projected_only_for_known_settlements():
    world = WorldState.from_dict({
        "players": [{"id": "player_1"}],
        "locations": [
            {"id": "known_site", "name": "Known Site"},
            {"id": "met_site", "name": "Met Site"},
        ],
        "settlements": [
            {
                "id": "known_settlement",
                "location_id": "known_site",
                "population": 30,
                "home_radius": 0.75,
                "influence_radius": 2.25,
            },
            {
                "id": "met_settlement",
                "location_id": "met_site",
                "population": 30,
                "home_radius": 0.75,
                "influence_radius": 2.25,
            },
        ],
    })
    layer = InformationLayer()
    layer.discover_settlement(
        world,
        player_id="player_1",
        settlement_id="known_settlement",
        level="known",
    )
    layer.discover_settlement(
        world,
        player_id="player_1",
        settlement_id="met_settlement",
        level="met",
    )

    projected = {
        item["id"]: item
        for item in layer.get_player_known_world(
            world,
            player_id="player_1",
        )["settlements"]
    }

    assert projected["known_settlement"]["home_radius"] == 0.75
    assert projected["known_settlement"]["influence_radius"] == 2.25
    assert "home_radius" not in projected["met_settlement"]
    assert "influence_radius" not in projected["met_settlement"]


def test_only_well_known_settlements_receive_capped_cohort_summaries():
    world = WorldState.from_dict({
        "players": [{"id": "player_1"}],
        "locations": [
            {"id": "school", "name": "School"},
            {"id": "mine", "name": "Mine"},
        ],
        "settlements": [
            {"id": "school_settlement", "location_id": "school", "population": 30},
            {"id": "mine_settlement", "location_id": "mine", "population": 25},
            {"id": "unseen_settlement", "location_id": "mine", "population": 20},
        ],
        "cohorts": [
            {
                "id": f"school_cohort_{index}",
                "settlement_id": "school_settlement",
                "name": f"Group {index}",
                "tags": [f"unknown_{tag}" for tag in range(8)],
                "count": 10 - index,
                "morale": 60,
            }
            for index in range(5)
        ],
    })
    layer = InformationLayer()
    layer.discover_settlement(
        world,
        player_id="player_1",
        settlement_id="school_settlement",
        level="known",
    )
    layer.discover_settlement(
        world,
        player_id="player_1",
        settlement_id="mine_settlement",
        level="met",
    )

    projected = layer.get_player_known_world(
        world,
        player_id="player_1",
    )["settlements"]
    by_id = {item["id"]: item for item in projected}

    assert "cohortSummary" in by_id["school_settlement"]
    assert "cohorts" not in by_id["school_settlement"]
    assert len(by_id["school_settlement"]["cohortSummary"]["topCohorts"]) == 3
    assert all(
        len(cohort["tags"]) == 3
        for cohort in by_id["school_settlement"]["cohortSummary"]["topCohorts"]
    )
    assert "cohortSummary" not in by_id["mine_settlement"]
    assert "unseen_settlement" not in by_id


def test_character_summaries_are_known_only_and_full_list_is_removed_from_client():
    from main import build_client_state

    world = WorldState.from_dict({
        "players": [{"id": "player_1"}, {"id": "player_2"}],
        "locations": [{"id": "school", "name": "School"}],
        "settlements": [
            {"id": "school_settlement", "location_id": "school", "population": 30},
            {"id": "hidden_settlement", "location_id": "school", "population": 20},
        ],
    })
    world.characters = [
        {
            "id": "character_known",
            "name": "Mara Voss",
            "settlement_id": "school_settlement",
            "cohort_id": None,
            "role": "leader",
            "tags": [],
            "traits": ["calm", "pragmatic", "resourceful"],
            "outsider_openness": 60,
            "status": "active",
            "created_day": 1,
            "departed_day": None,
            "ordinal": 1,
        },
        {
            "id": "character_hidden",
            "name": "Tomas Reed",
            "settlement_id": "hidden_settlement",
            "cohort_id": None,
            "role": "leader",
            "tags": [],
            "traits": ["cautious", "suspicious", "stubborn"],
            "outsider_openness": 40,
            "status": "active",
            "created_day": 1,
            "departed_day": None,
            "ordinal": 1,
        },
    ]
    layer = InformationLayer()
    layer.discover_settlement(
        world,
        player_id="player_1",
        settlement_id="school_settlement",
        level="known",
    )
    room = {
        "players": {"1": {}, "2": {}},
        "world_state": world.to_dict(),
    }

    first_client = build_client_state(room, 1)["world_state"]
    second_client = build_client_state(room, 2)["world_state"]
    known_summary = first_client["settlements"][0]["characterSummary"]

    assert "characters" not in first_client
    assert "characters" not in second_client
    assert known_summary == [{
        "name": "Mara Voss",
        "role": "Leader",
        "traits": ["calm", "pragmatic", "resourceful"],
    }]
    assert "Tomas Reed" not in str(first_client)
    assert second_client["settlements"] == []


def test_information_layer_reveals_only_credible_information():
    world_state = WorldState.from_dict(
        {
            "currentDay": 1,
            "currentTime": "08:00",
            "players": [
                {
                    "id": "player_1",
                    "name": "Player 1",
                    "health": 100,
                    "stamina": 90,
                    "hunger": 40,
                    "stress": 20,
                    "location": "school",
                    "skills": ["survival"],
                    "inventory": [],
                    "alive": True,
                    "trustRelationships": {},
                    "loyalty": 0.5,
                    "fear": 0.2,
                    "resentment": 0.0,
                    "currentActivity": "observing",
                }
            ],
            "locations": [
                {
                    "id": "hospital",
                    "name": "Hospital",
                    "type": "building",
                    "coordinates": {"x": 10, "y": 2},
                    "discovered": True,
                    "actualState": {"zombies": 27, "hostileFactionMembers": 12},
                    "visibleState": {"status": "unknown"},
                    "zombiePopulation": 0,
                    "resources": {},
                    "controllingFaction": None,
                    "securityLevel": 3,
                    "dangerLevel": 4,
                }
            ],
            "factions": [],
            "resources": {"water": 3, "food": 2, "medical_supplies": 1},
            "activeEvents": [],
            "discoveredInformation": [],
            "rumors": [],
            "worldHistory": [],
            "relationships": [],
        }
    )

    layer = InformationLayer()
    report = {
        "source": "survivor_report",
        "reliability": 0.35,
        "timestamp": 1,
        "confidence": 0.3,
        "content": "The hospital is abandoned.",
    }
    layer.apply_information(world_state, report, target_location="hospital")
    visible = layer.get_visible_state(world_state, player_id="player_1")

    assert visible["hospital"]["knownInformation"]
    assert visible["hospital"]["knownInformation"][-1]["content"] == "The hospital is abandoned."
    assert visible["hospital"]["visibleState"]["status"] == "unknown"


def test_information_layer_can_reveal_truth_with_sufficient_evidence():
    world_state = WorldState.from_dict(
        {
            "currentDay": 1,
            "currentTime": "08:00",
            "players": [
                {
                    "id": "player_1",
                    "name": "Player 1",
                    "health": 100,
                    "stamina": 90,
                    "hunger": 40,
                    "stress": 20,
                    "location": "school",
                    "skills": ["survival"],
                    "inventory": [],
                    "alive": True,
                    "trustRelationships": {},
                    "loyalty": 0.5,
                    "fear": 0.2,
                    "resentment": 0.0,
                    "currentActivity": "observing",
                }
            ],
            "locations": [
                {
                    "id": "hospital",
                    "name": "Hospital",
                    "type": "building",
                    "coordinates": {"x": 10, "y": 2},
                    "discovered": True,
                    "actualState": {"zombies": 27, "hostileFactionMembers": 12},
                    "visibleState": {"status": "unknown"},
                    "zombiePopulation": 0,
                    "resources": {},
                    "controllingFaction": None,
                    "securityLevel": 3,
                    "dangerLevel": 4,
                }
            ],
            "factions": [],
            "resources": {"water": 3, "food": 2, "medical_supplies": 1},
            "activeEvents": [],
            "discoveredInformation": [],
            "rumors": [],
            "worldHistory": [],
            "relationships": [],
        }
    )

    layer = InformationLayer()
    layer.apply_information(world_state, {"source": "radio_report", "reliability": 0.75, "timestamp": 1, "confidence": 0.8, "content": "Movement detected around the hospital."}, target_location="hospital")
    layer.apply_information(world_state, {"source": "direct_observation", "reliability": 0.95, "timestamp": 2, "confidence": 0.9, "content": "The hospital has active movement and light on the upper floor."}, target_location="hospital")
    visible = layer.get_visible_state(world_state, player_id="player_1")

    assert visible["hospital"]["visibleState"]["status"] == "hostile_activity"
    assert visible["hospital"]["visibleState"]["zombies"] == 27


def test_world_state_tracks_known_discoverable_and_emergent_locations():
    world_state = generate_initial_world_state([], seed=11)

    known_locations = [location for location in world_state.locations if location.get("locationKind") == "known"]
    assert known_locations

    discoverable = materialize_poi(world_state, "poi_the_red_door")
    assert discoverable is not None
    assert discoverable["locationKind"] == "discoverable"

    emergent = materialize_emergent_location(world_state, "emergent_1")
    assert emergent is not None
    assert emergent["locationKind"] == "emergent"


def test_information_layer_progresses_map_reveal_state():
    world_state = generate_initial_world_state([], seed=11)
    world_state.currentDay = 1
    layer = InformationLayer()

    initial_view = layer.get_map_reveal_state(world_state, player_id="player_1")
    assert initial_view["statusText"] == "Your neighborhood."
    assert initial_view["revealedRoads"] is False

    layer.apply_information(
        world_state,
        {"source": "document", "reliability": 0.9, "timestamp": 5, "confidence": 0.8, "content": "An old road map reveals the major roads around the district."},
        target_location="location_central_hospital_1",
    )
    road_view = layer.get_map_reveal_state(world_state, player_id="player_1")
    assert road_view["revealedRoads"] is True

    layer.apply_information(
        world_state,
        {"source": "survivor_report", "reliability": 0.8, "timestamp": 20, "confidence": 0.8, "content": "The hospital is somewhere north of the school."},
        target_location="location_central_hospital_1",
    )
    final_view = layer.get_map_reveal_state(world_state, player_id="player_1")
    assert final_view["revealedApproximateLocations"] is True


def test_information_layer_resolves_name_in_id_keyed_location_mapping():
    state = {
        "currentDay": 1,
        "locations": {
            "location_clinic": {
                "name": "Clinic",
                "knownInformation": [],
                "visibleState": {"status": "unknown"},
            },
        },
    }

    InformationLayer().apply_information(
        state,
        {
            "source": "direct_observation",
            "reliability": 0.8,
            "timestamp": 1,
            "confidence": 0.8,
            "content": "The clinic is occupied.",
        },
        target_location="cLiNiC",
    )

    assert state["locations"]["location_clinic"]["knownInformation"][0]["content"] == (
        "The clinic is occupied."
    )


def test_player_scoped_discoveries_and_location_reports_do_not_leak():
    world = WorldState.from_dict({
        "players": [
            {"id": "player_1", "location": "school"},
            {"id": "player_2", "location": "school"},
        ],
        "locations": [{
            "id": "school",
            "name": "School",
            "discovered": True,
            "knownInformation": [],
            "visibleState": {"status": "unknown"},
        }],
        "factions": [{
            "id": "faction_hidden",
            "name": "Hidden Faction",
            "goals": ["secret_goal"],
            "resources": {"food": 99},
            "player_dispositions": {"player_2": -80},
            "ideology_tags": ["security"],
            "leader_npc_id": "npc_leader",
            "territory": ["school"],
            "strength": 4,
            "militaryStrength": 3,
            "stances": {"faction_other": "hostile"},
        }],
        "settlements": [{
            "id": "hidden_settlement",
            "name": "Hidden Camp",
            "location_id": "school",
            "location": "school",
            "faction_id": "faction_hidden",
            "status": "stable",
            "population": 12,
            "morale": 70,
            "unrest": 5,
            "defense": 20,
            "stores": {"food": 15},
            "attention_by_player": {"player_2": 50},
        }],
    })
    layer = InformationLayer()
    layer.apply_information(
        world,
        {
            "player_id": "player_2",
            "source": "direct_observation",
            "reliability": 0.9,
            "confidence": 0.9,
            "timestamp": 1,
            "content": "The camp is occupied.",
        },
        target_location="school",
    )
    layer.discover_faction(
        world,
        player_id="player_2",
        faction_id="faction_hidden",
        level="known",
    )
    layer.discover_settlement(
        world,
        player_id="player_2",
        settlement_id="hidden_settlement",
        level="known",
    )
    world.refresh_layers()

    player_a_visible = layer.get_visible_state(world, player_id="player_1")
    player_b_visible = layer.get_visible_state(world, player_id="player_2")
    player_a_world = layer.get_player_known_world(world, player_id="player_1")
    player_b_world = layer.get_player_known_world(world, player_id="player_2")

    assert player_a_visible["school"]["knownInformation"] == []
    assert player_a_visible["school"]["visibleState"] == {"status": "unknown"}
    assert player_b_visible["school"]["knownInformation"][0]["content"] == (
        "The camp is occupied."
    )
    assert player_a_world["factions"] == []
    assert player_a_world["settlements"] == []
    assert player_b_world["factions"][0]["discoveryLevel"] == "known"
    assert "goals" not in player_b_world["factions"][0]
    assert "resources" not in player_b_world["factions"][0]
    assert "player_dispositions" not in player_b_world["factions"][0]
    assert "attention_by_player" not in player_b_world["settlements"][0]


def test_known_independent_settlement_projects_its_named_leader():
    world = WorldState.from_dict({
        "players": [{"id": "player_1", "location": "school"}],
        "locations": [{"id": "school", "name": "School"}],
        "settlements": [{
            "id": "independent_settlement",
            "name": "Independent Camp",
            "location_id": "school",
            "faction_id": None,
            "population": 10,
        }],
        "characters": [{
            "id": "character_leader",
            "settlement_id": "independent_settlement",
            "role": "leader",
            "name": "Rae",
            "status": "active",
            "traits": [],
        }],
    })
    layer = InformationLayer()
    layer.discover_settlement(
        world,
        player_id="player_1",
        settlement_id="independent_settlement",
        level="known",
    )

    settlement = layer.get_player_known_world(
        world,
        player_id="player_1",
    )["settlements"][0]

    assert settlement["faction_id"] is None
    assert settlement["characterSummary"] == [{
        "name": "Rae",
        "role": "Leader",
        "traits": [],
    }]


def test_discovery_levels_are_monotonic_and_control_visible_fields():
    world = WorldState.from_dict({
        "players": [{"id": "player_1"}],
        "factions": [{
            "id": "faction_known",
            "name": "Known Group",
            "goals": ["hidden"],
            "ideology_tags": ["cooperation"],
            "leader_npc_id": "npc_leader",
            "territory": ["school"],
            "strength": 3,
            "resources": {"food": 100},
        }],
        "settlements": [],
    })
    layer = InformationLayer()

    layer.discover_faction(
        world,
        player_id="player_1",
        faction_id="faction_known",
        level="met",
    )
    layer.discover_faction(
        world,
        player_id="player_1",
        faction_id="faction_known",
        level="heard_of",
    )
    met_view = layer.get_player_known_world(world, player_id="player_1")
    assert met_view["factions"][0]["discoveryLevel"] == "met"
    assert "ideology_tags" in met_view["factions"][0]
    assert "territory" not in met_view["factions"][0]
    assert "goals" not in met_view["factions"][0]

    layer.discover_faction(
        world,
        player_id="player_1",
        faction_id="faction_known",
        level="known",
    )
    known_view = layer.get_player_known_world(world, player_id="player_1")
    assert known_view["factions"][0]["discoveryLevel"] == "known"
    assert "territory" in known_view["factions"][0]


def test_client_state_projects_only_recipient_discoveries():
    from main import build_client_state

    world = WorldState.from_dict({
        "players": [
            {"id": "player_1", "location": "school"},
            {"id": "player_2", "location": "school"},
        ],
        "locations": [{"id": "school", "name": "School", "discovered": True}],
        "factions": [{
            "id": "faction_hidden",
            "name": "Hidden Faction",
            "goals": ["secret"],
            "resources": {"food": 10},
        }],
        "settlements": [{
            "id": "hidden_settlement",
            "name": "Hidden Settlement",
            "location_id": "school",
            "faction_id": "faction_hidden",
            "population": 10,
            "morale": 50,
            "stores": {"food": 10},
        }],
    })
    layer = InformationLayer()
    layer.discover_faction(
        world,
        player_id="player_2",
        faction_id="faction_hidden",
        level="met",
    )
    layer.discover_settlement(
        world,
        player_id="player_2",
        settlement_id="hidden_settlement",
        level="met",
    )
    room = {
        "players": {"1": {}, "2": {}},
        "world_state": world.to_dict(),
    }

    visible_to_a = build_client_state(room, 1)["world_state"]
    visible_to_b = build_client_state(room, 2)["world_state"]

    assert visible_to_a["factions"] == []
    assert visible_to_a["settlements"] == []
    assert visible_to_b["factions"][0]["id"] == "faction_hidden"
    assert visible_to_b["settlements"][0]["id"] == "hidden_settlement"
    assert "goals" not in visible_to_b["factions"][0]
    assert "resources" not in visible_to_b["factions"][0]


def test_client_state_exposes_only_known_settlement_cohort_summaries():
    from main import build_client_state

    world = WorldState.from_dict({
        "players": [
            {"id": "player_1", "location": "school"},
            {"id": "player_2", "location": "school"},
        ],
        "locations": [{"id": "school", "name": "School", "discovered": True}],
        "settlements": [
            {
                "id": "known_settlement",
                "location_id": "school",
                "population": 10,
            },
            {
                "id": "hidden_settlement",
                "location_id": "school",
                "population": 8,
            },
        ],
        "cohorts": [
            {
                "id": "known_cohort",
                "settlement_id": "known_settlement",
                "name": "Farmers",
                "tags": ["farming", "unknown_custom_tag"],
                "count": 10,
                "morale": 65,
                "grievances": [{
                    "kind": "food_shortage",
                    "since_day": 4,
                    "severity": 2,
                }],
                "demands": [{
                    "kind": "food_shortage",
                    "resource": "food",
                    "amount": 10,
                    "since_day": 4,
                }],
            },
            {
                "id": "hidden_cohort",
                "settlement_id": "hidden_settlement",
                "name": "Hidden group",
                "tags": ["secret_tag"],
                "count": 8,
                "morale": 10,
            },
        ],
    })
    InformationLayer().discover_settlement(
        world,
        player_id="player_1",
        settlement_id="known_settlement",
        level="known",
    )
    room = {
        "players": {"1": {}, "2": {}},
        "world_state": world.to_dict(),
    }

    known_client = build_client_state(room, 1)["world_state"]
    unknown_client = build_client_state(room, 2)["world_state"]
    known_summary = known_client["settlements"][0]["cohortSummary"]
    known_settlement = known_client["settlements"][0]

    assert "cohorts" not in known_client
    assert "cohorts" not in unknown_client
    assert known_summary["topCohorts"] == [{
        "name": "Farmers",
        "count": 10,
        "tags": ["farming", "unknown_custom_tag"],
    }]
    assert known_summary["overallMorale"] == 65
    assert known_settlement["cohortGrievanceSummaryLine"] == (
        "Farmers: Food shortage (severity 2)."
    )
    assert "grievances" not in known_settlement
    assert "demands" not in known_settlement
    assert unknown_client["settlements"] == []


def test_unrest_events_are_projected_only_for_known_settlements():
    from main import build_client_state

    world = WorldState.from_dict({
        "players": [
            {"id": "player_1", "location": "school"},
            {"id": "player_2", "location": "school"},
        ],
        "locations": [{"id": "school", "name": "School", "discovered": True}],
        "settlements": [
            {"id": "known_settlement", "location_id": "school", "population": 10},
            {"id": "hidden_settlement", "location_id": "school", "population": 8},
        ],
        "internalEvents": [
            {
                "type": "settlement_unrest_event",
                "day": 10,
                "settlementId": "known_settlement",
                "eventId": "riot",
                "label": "Riot",
                "summary": "Tension was vented.",
                "characterId": "character_private",
                "characterName": "Mara Voss",
                "characterRole": "Leader",
            },
            {
                "type": "settlement_unrest_event",
                "day": 11,
                "settlementId": "hidden_settlement",
                "eventId": "departures",
                "label": "Departures",
                "summary": "Residents left.",
            },
        ],
    })
    InformationLayer().discover_settlement(
        world,
        player_id="player_1",
        settlement_id="known_settlement",
        level="known",
    )
    room = {
        "players": {"1": {}, "2": {}},
        "world_state": world.to_dict(),
    }

    known_state = build_client_state(room, 1)["world_state"]
    hidden_state = build_client_state(room, 2)["world_state"]

    assert known_state["settlements"][0]["unrestEvents"] == [{
        "eventId": "riot",
        "day": 10,
        "label": "Riot",
        "summary": "Tension was vented.",
        "characterName": "Mara Voss",
        "characterRole": "Leader",
    }]
    assert "character_private" not in str(known_state)
    assert "characters" not in known_state
    assert [
        event["eventId"]
        for event in known_state["internalEvents"]
        if event.get("type") == "settlement_unrest_event"
    ] == ["riot"]
    assert not any(
        event.get("type") == "settlement_unrest_event"
        for event in hidden_state["internalEvents"]
    )


def test_fresh_client_state_includes_players_faction_and_nearest_settlement():
    from main import build_client_state

    world = generate_initial_world_state(
        [{"id": "player_1", "name": "Player 1", "location": "Unknown Shelter"}],
        seed=17,
    )
    client_world = build_client_state(
        {"players": {"1": {}}, "world_state": world.to_dict()},
        1,
    )["world_state"]

    assert any(item["id"] == "faction_survivors" for item in client_world["factions"])
    player_discoveries = world.playerKnownWorld["players"]["player_1"]["settlements"]
    nearest_settlement = min(
        world.settlements,
        key=lambda item: (
            0 if item["location_id"] == world.players[0]["spawnLocationId"] else
            (
                (item["coordinates"]["x"] - world.players[0]["spawnCoordinates"]["x"]) ** 2
                + (item["coordinates"]["y"] - world.players[0]["spawnCoordinates"]["y"]) ** 2
            ),
            item["id"],
        ),
    )
    assert player_discoveries[nearest_settlement["id"]] == "met"
    assert any(item["id"] == nearest_settlement["id"] for item in client_world["settlements"])


def test_live_founding_discovery_projects_map_fields_to_founder():
    from main import _apply_live_action, build_client_state
    from simulation_engine import SimulationEngine, StructuredAction

    world = generate_initial_world_state(
        [{"id": "player_1", "name": "Player 1", "location": "Unknown Shelter"}],
        seed=29,
    )
    occupied = {item["location_id"] for item in world.settlements}
    target = next(item for item in world.locations if item["id"] not in occupied)
    action = StructuredAction(
        actionId="player-founded-settlement",
        actionType="establish_settlement",
        actor="player_1",
        target=target["id"],
        parameters={},
        timeCost=3,
    )

    result = _apply_live_action(SimulationEngine(seed=29), world, action)
    client_world = build_client_state(
        {"players": {"1": {}}, "world_state": result.updatedWorldState},
        1,
    )["world_state"]
    founded = next(
        item for item in client_world["settlements"]
        if item["id"] == "player-founded-settlement"
    )

    assert founded["discoveryLevel"] == "known"
    assert founded["location"] == target["id"]
    assert founded["tier"] == 1
    assert founded["coordinates"] == target["coordinates"]


def test_interactions_and_reports_record_monotonic_entity_discoveries():
    world = WorldState.from_dict({
        "players": [{"id": "player_1", "location": "camp"}],
        "locations": [{"id": "camp", "name": "Camp"}],
        "factions": [{"id": "faction_test", "name": "Test Faction"}],
        "settlements": [{
            "id": "settlement_test",
            "name": "Test Settlement",
            "location_id": "camp",
            "faction_id": "faction_test",
            "population": 10,
        }],
    })
    layer = InformationLayer()

    layer.record_action_discoveries(
        world,
        action_type="communicate",
        actor_id="player_1",
        target="faction_test",
        outcome_tier="partial_success",
    )
    assert world.playerKnownWorld["players"]["player_1"]["factions"]["faction_test"] == "met"
    layer.record_action_discoveries(
        world,
        action_type="communicate",
        actor_id="player_1",
        target="faction_test",
        outcome_tier="failure",
    )
    assert world.playerKnownWorld["players"]["player_1"]["factions"]["faction_test"] == "known"

    for source in ("rumor", "radio_report", "survivor_report"):
        layer.apply_information(
            world,
            {
                "player_id": "player_1",
                "source": source,
                "factionIds": ["faction_test"],
                "settlementIds": ["settlement_test"],
                "content": "A report mentions Test Settlement.",
            },
            target_location="not-a-location",
        )
    assert world.playerKnownWorld["players"]["player_1"]["settlements"]["settlement_test"] == "heard_of"
    layer.discover_settlement(
        world,
        player_id="player_1",
        settlement_id="settlement_test",
        level="met",
    )
    assert world.playerKnownWorld["players"]["player_1"]["settlements"]["settlement_test"] == "met"


def test_location_actions_progress_settlement_discovery():
    world = WorldState.from_dict({
        "players": [{"id": "player_1", "location": "camp"}],
        "locations": [{"id": "camp", "name": "Camp"}],
        "factions": [],
        "settlements": [{
            "id": "settlement_test",
            "name": "Test Settlement",
            "location_id": "camp",
            "population": 10,
        }],
    })
    layer = InformationLayer()

    layer.record_action_discoveries(
        world,
        action_type="search",
        actor_id="player_1",
        target="camp",
    )
    assert world.playerKnownWorld["players"]["player_1"]["settlements"]["settlement_test"] == "met"
    layer.record_action_discoveries(
        world,
        action_type="rest",
        actor_id="player_1",
        target="camp",
    )
    assert world.playerKnownWorld["players"]["player_1"]["settlements"]["settlement_test"] == "known"


def test_client_state_never_exposes_another_players_memberships():
    from main import build_client_state

    room = {
        "players": {
            "1": {"facts": {"name": "One"}},
            "2": {"facts": {"name": "Two"}},
        },
        "world_state": {
            "players": [
                {
                    "id": "player_1",
                    "memberships": {
                        "settlement_private": {
                            "standing": 92,
                            "status": "member",
                        }
                    },
                },
                {
                    "id": "player_2",
                    "memberships": {
                        "settlement_other": {
                            "standing": 51,
                            "status": "member",
                        }
                    },
                },
            ],
            "locations": [],
            "settlements": [],
            "factions": [],
        },
    }

    player_two_state = build_client_state(room, 2)
    projected_players = player_two_state["world_state"]["players"]
    player_one = next(item for item in projected_players if item["id"] == "player_1")
    player_two = next(item for item in projected_players if item["id"] == "player_2")

    assert "memberships" not in player_one
    assert player_two["memberships"]["settlement_other"]["standing"] == 51
    assert "memberships" not in player_two_state["players"]["1"]

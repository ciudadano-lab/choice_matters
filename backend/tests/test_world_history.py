from world_state import WorldState, append_world_history_event, normalize_world_history


def test_append_world_history_event_creates_linked_graph_nodes():
    world_state = WorldState.from_dict({"currentDay": 15, "currentTime": "08:00", "worldHistory": []})

    first = append_world_history_event(world_state, {
        "type": "player_decision",
        "description": "A survivor chose to fortify the shelter.",
        "day": 15,
        "timestamp": 15,
    })
    second = append_world_history_event(world_state, {
        "type": "faction_conflict",
        "description": "The Wardens attacked the eastern settlement.",
        "day": 100,
        "timestamp": 100,
        "causes": [first["eventId"]],
    })

    assert first["eventId"] in second["causes"]
    assert second["eventId"] in first["effects"]
    assert second["description"].startswith("The Wardens")


def test_normalize_world_history_converts_legacy_entries_to_structured_events():
    history = [{"day": 1, "summary": "The outbreak begins."}]
    normalized = normalize_world_history(history)

    assert len(normalized) == 1
    assert normalized[0]["type"] == "world_event"
    assert normalized[0]["description"] == "The outbreak begins."
    assert normalized[0]["eventId"].startswith("event_")


def test_world_history_visibility_metadata_survives_normalization_and_append():
    legacy = normalize_world_history([{
        "day": 3,
        "summary": "A private decision resolved.",
        "visibility": "private",
        "playerId": "player_2",
    }])
    assert legacy[0]["visibility"] == "private"
    assert legacy[0]["playerId"] == "player_2"

    world_state = WorldState.from_dict({"worldHistory": []})
    event = append_world_history_event(world_state, {
        "type": "faction_action",
        "description": "A faction acted.",
        "visibility": "known",
        "factionId": "faction_wardens",
    })
    assert event["visibility"] == "known"
    assert event["factionId"] == "faction_wardens"


def test_world_opening_history_entry_is_tagged_public():
    from game_data import fresh_room_state

    room = fresh_room_state(seed=41)
    opening = room["world_state"]["worldHistory"][0]
    assert opening["visibility"] == "public"

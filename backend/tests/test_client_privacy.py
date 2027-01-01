import asyncio
import copy
import json
from types import SimpleNamespace

import main
from game_data import fresh_room_state


PRIVATE_SENTINELS = {
    "plan": "P2_PRIVATE_PLAN_SENTINEL",
    "health": "P2_PRIVATE_HEALTH_SENTINEL",
    "stress": "P2_PRIVATE_STRESS_SENTINEL",
    "inventory": "P2_PRIVATE_INVENTORY_SENTINEL",
    "recap": "P2_PRIVATE_RECAP_SENTINEL",
    "story": "P2_PRIVATE_STORY_SENTINEL",
    "trust": "P2_PRIVATE_TRUST_SENTINEL",
    "pending": "P2_PRIVATE_PENDING_SENTINEL",
}
PLAYER_ONE_SENTINELS = {
    key: value.replace("P2", "P1")
    for key, value in PRIVATE_SENTINELS.items()
}


class FakeWebSocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, payload):
        self.messages.append(copy.deepcopy(payload))


class FakeConnectionManager:
    def __init__(self):
        self.connections = []

    def connect(self, websocket, slot=None):
        self.connections.append({"ws": websocket, "slot": slot})

    def disconnect(self, websocket):
        self.connections = [
            item for item in self.connections if item["ws"] is not websocket
        ]

    def slot_for(self, _room_code, websocket):
        return next(
            (item["slot"] for item in self.connections if item["ws"] is websocket),
            None,
        )

    def claim_slot(self, _room_code, websocket, slot):
        for item in self.connections:
            if item["ws"] is websocket:
                item["slot"] = slot
                return

    def claimed_slots(self, _room_code):
        return {
            item["slot"]
            for item in self.connections
            if item["slot"] is not None
        }

    def connection_for_slot(self, _room_code, slot):
        return next(
            (
                item["ws"]
                for item in self.connections
                if item["slot"] == slot
            ),
            None,
        )

    async def broadcast(self, _room_code, message):
        for item in list(self.connections):
            await item["ws"].send_json(message)

    async def broadcast_state(self, _room_code, state, state_builder):
        for item in list(self.connections):
            await item["ws"].send_json({
                "type": "state",
                "state": state_builder(state, item["slot"]),
            })


def _plant_player_sentinels(room, slot, sentinels):
    other_slot = 2 if slot == 1 else 1
    player = room["players"][str(slot)]
    player["planText"] = sentinels["plan"]
    player["recap"] = [sentinels["recap"]]
    player["storySummary"] = sentinels["story"]
    player["threads"] = [{"summary": sentinels["plan"]}]
    player["entities"]["possessions"] = [sentinels["inventory"]]
    player["pendingEvents"] = [{"summary": sentinels["plan"]}]
    room.setdefault("pendingDecisions", {})[str(slot)] = {
        "text": sentinels["pending"],
        "target": other_slot,
    }
    room.setdefault("interactions", []).append({
        "actor": slot,
        "target": other_slot,
        "text": sentinels["plan"],
    })
    room["worldEra"] = " ".join(
        [room.get("worldEra", ""), sentinels["story"]]
    )
    room.setdefault("worldContext", []).append({"summary": sentinels["plan"]})

    world = room["world_state"]
    world_player = next(
        player for player in world["players"]
        if player["id"] == f"player_{slot}"
    )
    world_player.update({
        "health": sentinels["health"],
        "stress": sentinels["stress"],
        "stamina": sentinels["stress"],
        "inventory": [sentinels["inventory"]],
        "trustRelationships": {
            f"player_{other_slot}": sentinels["trust"]
        },
        "currentPolicy": {"focus": sentinels["plan"]},
        "storySummary": sentinels["story"],
    })
    world.setdefault("relationships", []).append({
        "source": f"player_{slot}",
        "target": f"player_{other_slot}",
        "trust": sentinels["trust"],
    })
    world["activeEvents"].append({
        "type": "player_action",
        "playerId": f"player_{slot}",
        "planText": sentinels["plan"],
    })
    world["internalEvents"].append({
        "type": "private_player_event",
        "playerId": f"player_{slot}",
        "details": sentinels["recap"],
    })
    world["worldHistory"].append({
        "type": "player_decision",
        "description": sentinels["plan"],
        "visibility": "private",
        "playerId": f"player_{slot}",
    })
    world["actualWorld"][f"private_player_{slot}"] = sentinels["health"]
    location = world["locations"][0]
    location.setdefault("knownInformation", []).append({
        "playerId": f"player_{slot}",
        "content": sentinels["story"],
        "source": "direct_observation",
        "reliability": 1.0,
        "confidence": 1.0,
        "timestamp": 1,
    })
    world["playerKnownWorld"].setdefault("players", {}).setdefault(
        f"player_{slot}", {}
    )["privateMarker"] = sentinels["trust"]


def _all_text(value):
    if isinstance(value, dict):
        return " ".join(
            [str(key) for key in value]
            + [_all_text(item) for item in value.values()]
        )
    if isinstance(value, list):
        return " ".join(_all_text(item) for item in value)
    return str(value)


def test_client_state_filters_private_player_data_and_unclaimed_view():
    room = fresh_room_state(seed=919)
    _plant_player_sentinels(room, 2, PRIVATE_SENTINELS)

    player_one = main.build_client_state(room, 1)
    player_two = main.build_client_state(room, 2)
    unclaimed = main.build_client_state(room, None)

    for sentinel in PRIVATE_SENTINELS.values():
        assert sentinel not in _all_text(player_one)
        assert sentinel not in _all_text(unclaimed)
    assert player_one["pendingDecisions"] == {}
    assert player_two["pendingDecisions"] == {
        "2": {"text": PRIVATE_SENTINELS["pending"], "target": 1}
    }
    assert PRIVATE_SENTINELS["trust"] not in _all_text(
        player_one["world_state"]["playerKnownWorld"]
    )
    assert player_one["players"]["2"] == {
        "facts": {"name": "Survivor 2"},
        "status": "alive",
    }
    assert "player_1" not in _all_text(unclaimed["world_state"]["playerKnownWorld"])
    assert all(
        "location" not in player
        and "currentActivity" not in player
        for player in unclaimed["world_state"]["players"]
    )
    assert "worldEra" not in unclaimed
    assert "worldContext" not in unclaimed
    assert player_two["players"]["2"]["storySummary"] == PRIVATE_SENTINELS["story"]


def test_world_history_visibility_is_fail_closed_and_caps_after_filtering():
    known = {
        "locations": [{"id": "known-location"}],
        "settlements": [{"id": "known-settlement"}],
        "factions": [{"id": "known-faction"}],
    }
    events = [
        {"eventId": "open", "description": main.PUBLIC_HISTORY_OPENING},
        {"eventId": "public", "visibility": "public"},
        {"eventId": "private-self", "visibility": "private", "playerId": "player_1"},
        {"eventId": "private-other", "visibility": "private", "playerId": "player_2"},
        {"eventId": "known-location", "visibility": "known", "locationId": "known-location"},
        {"eventId": "known-settlement", "visibility": "known", "settlementId": "known-settlement"},
        {"eventId": "known-faction", "visibility": "known", "factionId": "known-faction"},
        {"eventId": "known-unknown", "visibility": "known", "factionId": "unknown"},
        {"eventId": "internal", "visibility": "internal"},
        {"eventId": "missing"},
    ]

    visible = main._filter_world_history(events, "player_1", known)
    assert [item["eventId"] for item in visible] == [
        "open",
        "public",
        "private-self",
        "known-location",
        "known-settlement",
        "known-faction",
    ]
    assert main._filter_world_history(events, None, known) == [
        events[0],
        events[1],
        events[4],
        events[5],
        events[6],
    ]

    many_events = [
        {"eventId": f"public-{index}", "visibility": "public"}
        for index in range(60)
    ] + [
        {"eventId": f"internal-{index}", "visibility": "internal"}
        for index in range(60)
    ]
    capped = main._filter_world_history(many_events, "player_1", known)
    assert len(capped) == 50
    assert capped[0]["eventId"] == "public-10"
    assert capped[-1]["eventId"] == "public-59"


def test_owner_projection_has_required_defaults_and_allowlists_top_level_keys():
    room = {
        "players": {},
        "world_state": {},
        "pendingDecisions": {"1": {"text": "own"}, "2": {"text": "private"}},
        "unknownPrivateExtension": "SHOULD_NOT_PASS",
    }

    projected = main.build_client_state(room, 1)

    assert projected["players"]["1"]["facts"]["location"] == "Unknown shelter"
    assert projected["players"]["1"]["threads"] == []
    assert projected["players"]["1"]["log"] == []
    assert projected["pendingDecisions"] == {"1": {"text": "own"}}
    assert "unknownPrivateExtension" not in projected


def test_room_message_flow_keeps_canaries_private_and_refreshes_filtered_state(monkeypatch):
    room = fresh_room_state(seed=921)
    _plant_player_sentinels(room, 1, PLAYER_ONE_SENTINELS)
    _plant_player_sentinels(room, 2, PRIVATE_SENTINELS)
    manager = FakeConnectionManager()
    player_one_socket = FakeWebSocket()
    player_two_socket = FakeWebSocket()
    unclaimed_socket = FakeWebSocket()
    manager.connect(player_one_socket)
    manager.connect(player_two_socket)
    manager.connect(unclaimed_socket)
    monkeypatch.setattr(main, "manager", manager)
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "_round_timeout_tasks", {})
    monkeypatch.setattr(main, "_round_processing", set())

    async def no_op_round(_room_code, _decisions):
        return None

    monkeypatch.setattr(main, "_run_round", no_op_round)

    async def run_flow():
        for websocket in (player_one_socket, player_two_socket, unclaimed_socket):
            await websocket.send_json({
                "type": "state",
                "state": main.build_client_state(room, None),
            })

        await main.handle_claim_slot("CANARY", player_one_socket, {"slot": 1})
        await main.handle_claim_slot("CANARY", player_two_socket, {"slot": 2})

        player_two_private_view = main.build_client_state(room, 2)
        assert PRIVATE_SENTINELS["pending"] in _all_text(player_two_private_view)

        room["pendingDecisions"] = {}
        await main.handle_decision(
            "CANARY",
            player_one_socket,
            {"slot": 1, "text": "Player one plan"},
        )
        await main.handle_decision(
            "CANARY",
            player_two_socket,
            {"slot": 2, "text": PRIVATE_SENTINELS["plan"]},
        )
        await asyncio.sleep(0)
        main._round_processing.discard("CANARY")
        await main._complete_round("CANARY")
        await main.handle_chat(
            "CANARY",
            player_two_socket,
            {"text": "Public chat message"},
        )

        late_socket = FakeWebSocket()
        manager.connect(late_socket)
        await late_socket.send_json({
            "type": "state",
            "state": main.build_client_state(room, None),
        })

        old_socket = player_one_socket
        manager.disconnect(old_socket)
        room["occupied"]["1"] = False
        await main.save_room("CANARY", room)
        await main.broadcast_state("CANARY", room)
        reconnected_socket = FakeWebSocket()
        manager.connect(reconnected_socket)
        await reconnected_socket.send_json({
            "type": "state",
            "state": main.build_client_state(room, None),
        })
        await main.handle_claim_slot(
            "CANARY",
            reconnected_socket,
            {"slot": 1},
        )

        return late_socket, reconnected_socket

    late_socket, reconnected_socket = asyncio.run(run_flow())

    for websocket in (player_one_socket, reconnected_socket):
        for message in websocket.messages:
            for sentinel in PRIVATE_SENTINELS.values():
                assert sentinel not in _all_text(message)
    for message in player_two_socket.messages:
            for sentinel in PLAYER_ONE_SENTINELS.values():
                assert sentinel not in _all_text(message)
    for websocket in (unclaimed_socket, late_socket):
            for message in websocket.messages:
                for sentinel in PRIVATE_SENTINELS.values():
                    assert sentinel not in _all_text(message)
                for sentinel in PLAYER_ONE_SENTINELS.values():
                    assert sentinel not in _all_text(message)

    round_statuses = [
        message
        for message in player_one_socket.messages
        if message.get("type") == "round_status"
    ]
    assert round_statuses
    assert set(round_statuses[-1]) == {
        "type", "roundNumber", "waitingOn", "submitted"
    }
    round_complete = next(
        message for message in player_one_socket.messages
        if message.get("type") == "round_complete"
    )
    assert "state" not in round_complete
    assert player_two_socket.messages
    assert any(
        PRIVATE_SENTINELS["story"] in _all_text(message)
        for message in player_two_socket.messages
        if message.get("type") == "state"
    )
    assert any(
        PLAYER_ONE_SENTINELS["story"] in _all_text(message)
        for message in player_one_socket.messages
        if message.get("type") == "state"
    )


def test_simultaneous_claims_for_one_slot_are_serialized(monkeypatch):
    room = fresh_room_state(seed=927)
    manager = FakeConnectionManager()
    contender_one = FakeWebSocket()
    contender_two = FakeWebSocket()
    manager.connect(contender_one)
    manager.connect(contender_two)
    monkeypatch.setattr(main, "manager", manager)
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "broadcast_state", lambda *_args: asyncio.sleep(0))

    async def run():
        await asyncio.gather(
            main.handle_claim_slot("RACE", contender_one, {"slot": 3}),
            main.handle_claim_slot("RACE", contender_two, {"slot": 3}),
        )

    asyncio.run(run())
    messages = contender_one.messages + contender_two.messages
    assert sum(item.get("type") == "slot_claimed" for item in messages) == 1
    assert sum(item.get("type") == "error" for item in messages) == 1
    assert room["occupied"]["3"] is True


def test_parse_provider_response_is_server_logged_not_sent_or_added_to_player_log(monkeypatch):
    room = fresh_room_state(seed=929)
    room["occupied"]["1"] = True
    manager = FakeConnectionManager()
    socket = FakeWebSocket()
    manager.connect(socket, 1)
    monkeypatch.setattr(main, "manager", manager)
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "_seed_from_code", lambda _code: 929)
    monkeypatch.setattr(main, "_parse_action_with_llm", lambda *_args, **_kwargs: asyncio.sleep(
        0,
        result=(None, "provider parse failed", None, "grounded", None),
    ))
    logged = []
    monkeypatch.setattr(main, "append_debug_log", logged.append)
    monkeypatch.setattr(main, "_log_player_command_parse", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(main, "_build_ai_narration_prompt", lambda *_args, **_kwargs: "compact prompt")

    async def narrator_error(*_args, **_kwargs):
        raise main.NarratorError(
            "blocked",
            "narration",
            "Gemini",
            "test-model",
            status_code=200,
            finish_reason="SAFETY",
        )

    monkeypatch.setattr(main, "call_narrator", narrator_error)
    monkeypatch.setattr(
        main,
        "narrate_simulation_result",
        lambda *_args: "A deterministic safe narration.",
    )
    monkeypatch.setattr(main, "merge_state", lambda *_args: None)
    monkeypatch.setattr(main, "apply_action_yield", lambda *_args: None)

    class FakeEngine:
        POLICY_ACTIONS = main.SimulationEngine.POLICY_ACTIONS

        def __init__(self, *_args, **_kwargs):
            pass

        def apply_rest_recovery(self, *_args):
            pass

    class FakeTick:
        def __init__(self, *_args, **_kwargs):
            self.last_period_outcome = {}

        def advance(self, world, *_args, **_kwargs):
            return world

    result = SimpleNamespace(
        updatedWorldState=copy.deepcopy(room["world_state"]),
        encounterOccurred=False,
        rejected=False,
        rejectionReason=None,
        physicallyImpossible=False,
        resourceChanges={},
        outcomeTier="success",
        worldEventsTriggered=[],
    )
    monkeypatch.setattr(main, "SimulationEngine", FakeEngine)
    monkeypatch.setattr(main, "WorldTick", FakeTick)
    monkeypatch.setattr(main, "_apply_live_action", lambda *_args: result)

    asyncio.run(main._process_decision(
        "PARSE",
        socket,
        {"slot": 1, "text": "do something"},
    ))

    assert "RAW_PROVIDER_SENTINEL" not in "\n".join(logged)
    assert "RAW_NARRATOR_EXCEPTION_SENTINEL" not in "\n".join(logged)
    assert "RAW_PROVIDER_SENTINEL" not in _all_text(room["players"]["1"]["log"])
    assert "RAW_NARRATOR_EXCEPTION_SENTINEL" not in _all_text(room["players"]["1"]["log"])
    assert "RAW_PROVIDER_SENTINEL" not in _all_text(socket.messages)
    assert "RAW_NARRATOR_EXCEPTION_SENTINEL" not in _all_text(socket.messages)
    neutral = [
        entry["text"]
        for entry in room["players"]["1"]["log"]
        if entry.get("role") == "system"
    ]
    assert any("fallback action was applied" in line for line in neutral)
    assert any(
        line
        == "The narrator was unavailable this turn. Your action was applied; see your stats and the period summary."
        for line in neutral
    )
    assert all("try" not in line.casefold() for line in neutral)
    assert all("again" not in line.casefold() for line in neutral)
    narrator_entries = [
        entry
        for entry in room["players"]["1"]["log"]
        if entry.get("role") == "narrator"
    ]
    assert narrator_entries[-1]["fallback"] is True
    assert "Fallback mode" not in _all_text(room["players"]["1"]["log"])
    assert "Fallback mode" not in _all_text(socket.messages)


def test_interrupt_flow_log_is_written_to_file_and_stdout(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(main, "LOG_DIR", tmp_path)

    main._append_interrupt_flow_log({
        "room": "LOGROOM",
        "run_id": "run-test",
        "prompt_size_estimate_tokens": 15,
    })

    output = capsys.readouterr().out
    stored = (tmp_path / "interrupt_flow.log").read_text(encoding="utf-8")
    assert '"room":"LOGROOM"' in output
    assert '"room":"LOGROOM"' in stored
    assert '"prompt_size_estimate_tokens":15' in output


def test_decision_error_log_is_written_to_file_and_stdout(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(main, "LOG_DIR", tmp_path)

    main.append_debug_log(json.dumps({
        "event": "parse_failure",
        "room": "LOGROOM",
        "provider_response": "RAW_PROVIDER_RESPONSE",
    }))

    output = capsys.readouterr().out
    stored = (tmp_path / "decision_errors.log").read_text(encoding="utf-8")
    assert "room=LOGROOM" in output
    assert "room=LOGROOM" in stored
    assert "RAW_PROVIDER_RESPONSE" in output
    assert "RAW_PROVIDER_RESPONSE" in stored
    assert "prompt" not in output.casefold()


def test_http_room_responses_use_neutral_filtered_state(monkeypatch):
    room = fresh_room_state(seed=933)
    _plant_player_sentinels(room, 2, PRIVATE_SENTINELS)
    monkeypatch.setattr(main, "get_room", lambda _code: room)

    response = main.api_get_room("CANARY")

    assert PRIVATE_SENTINELS["plan"] not in _all_text(response)
    assert PRIVATE_SENTINELS["health"] not in _all_text(response)
    assert "player_1" not in _all_text(
        response["state"]["world_state"]["playerKnownWorld"]
    )


def test_save_response_cannot_use_untrusted_slot_to_select_private_view(monkeypatch):
    room = fresh_room_state(seed=935)
    _plant_player_sentinels(room, 2, PRIVATE_SENTINELS)
    monkeypatch.setattr(main, "room_exists", lambda _code: True)
    monkeypatch.setattr(main, "save_room", lambda *_args: asyncio.sleep(0))

    response = asyncio.run(main.api_save_room(
        "CANARY",
        main.SaveRoomRequest(state=room, saved_by_slot=2),
    ))

    assert PRIVATE_SENTINELS["plan"] not in _all_text(response)
    assert "player_2" not in _all_text(
        response["state"]["world_state"]["playerKnownWorld"]
    )

import asyncio
import copy
import json
from datetime import datetime, timedelta

import main
import pytest
from game_data import fresh_room_state
from world_tick import PausedRun, PendingEncounter, WorldEvent, WorldEventQueue


@pytest.fixture(autouse=True)
def enable_interactive_interrupts(monkeypatch):
    monkeypatch.setattr(main, "INTERRUPTS_ENABLED", True)


class FakeWebSocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, payload):
        self.messages.append(copy.deepcopy(payload))


def _pending(room, slot=1):
    world = room["world_state"]
    location = world["players"][slot - 1]["location"]
    return PendingEncounter(
        player_id=f"player_{slot}",
        action_id=f"interrupt-{slot}",
        action_type="search",
        target=location,
        parameters={},
        day=world["currentDay"],
        time="05:00",
        seed=world["seed"],
        plan_quality=0.0,
        encounter_step="encounter",
        step_index=0,
        roll_log=[{"name": "encounter", "kind": "encounter", "triggered": True}],
        is_ambient=False,
        outcome_tier="success",
        record_index=slot - 1,
    )


def _paused(room, slots=(1,), *, run_id="run-1", version=1):
    pending = [_pending(room, slot) for slot in slots]
    return PausedRun(
        run_id=run_id,
        day=room["world_state"]["currentDay"],
        slot="dawn",
        resume_cursor="day",
        pending_encounters=pending,
        period_days=1,
        remaining_days=1,
        days_resolved=0,
        decisions_collected={},
        version=version,
        per_day_results=[],
        current_day_results=[],
        current_slot_results=[
            {
                "day": item.day,
                "slot": "dawn",
                "slotTime": item.time,
                "playerId": item.player_id,
                "actionId": item.action_id,
                "actionType": item.action_type,
                "outcomeTier": "success",
                "rollLog": item.roll_log,
                "interruptStep": item.encounter_step,
                "encounterOccurred": True,
                "encounterOutcome": None,
                "injuries": 0,
            }
            for item in pending
        ],
        period_summary_inputs=[],
        queued_events=[],
        prior_active_events=[],
        prior_internal_events=[],
        daily_state_hashes=[],
        seed=room["world_state"]["seed"],
    )


def _room(slots=(1,)):
    room = fresh_room_state(seed=1729)
    paused = _paused(room, slots)
    room["pausedRun"] = paused.to_dict()
    room["interruptChoices"] = {}
    room["interruptDeadline"] = "2030-01-01T00:01:00+00:00"
    room["world_state"]["players"][0]["location"] = room["world_state"]["locations"][0]["id"]
    return room


def test_prompt_is_player_scoped_and_reconnect_state_contains_own_prompt():
    room = _room()
    room["players"]["2"]["log"].append({"role": "system", "text": "PRIVATE_PLAYER_TWO"})
    prompt = main._build_interrupt_prompt(room, 1)

    assert prompt is not None
    assert prompt["runId"] == "run-1"
    assert prompt["version"] == 1
    assert prompt["sceneSummary"] == prompt["scene"]["headline"]
    assert prompt["scene"]["where"]["name"]
    assert prompt["scene"]["where"]["type"]
    assert len(prompt["scene"]["details"]) <= 3
    assert prompt["options"]
    assert all("preview" in option for option in prompt["options"])
    assert prompt["alreadyChosen"] is False
    assert prompt["optionId"] is None
    assert "PRIVATE_PLAYER_TWO" not in repr(prompt)
    client_one = main.build_client_state(room, 1)
    client_two = main.build_client_state(room, 2)
    assert client_one["pendingInterrupt"]["runId"] == "run-1"
    for field in ("runId", "version", "day", "slot", "whoIsDeciding", "deadline"):
        assert client_one["worldPause"][field] == client_two["worldPause"][field]
    assert client_one["worldPause"]["whoIsDeciding"] == [1]
    assert client_one["worldPause"]["serverTime"]
    assert "pendingInterrupt" in client_one
    assert "pendingInterrupt" not in client_two
    assert set(client_two["worldPause"]) == {
        "runId", "version", "day", "slot", "whoIsDeciding", "deadline", "serverTime"
    }
    assert "pausedRun" not in client_one
    assert "pausedRun" not in client_two
    assert "interruptChoices" not in client_one
    assert "interruptChoices" not in client_two


def test_prompt_reconnect_includes_locked_choice(monkeypatch):
    room = _room()
    room["interruptChoices"] = {"1": "hide"}
    prompt = main._build_interrupt_prompt(room, 1)

    assert prompt is not None
    assert prompt["alreadyChosen"] is True
    assert prompt["optionId"] == "hide"
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    assert main.build_client_state(room, 1)["pendingInterrupt"] == prompt


def test_invalid_and_stale_interrupt_choices_leave_defaults_unchanged(monkeypatch):
    room = _room()
    socket = FakeWebSocket()
    monkeypatch.setattr(main.manager, "slot_for", lambda _room, _socket: 1)
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", lambda _code, _state: asyncio.sleep(0))

    async def run():
        await main.handle_interrupt_choice(
            "TEST1",
            socket,
            {"runId": "run-1", "version": 1, "optionId": "teleport"},
        )
        assert room["interruptChoices"] == {}
        assert socket.messages[-1]["type"] == "error"
        assert "unchanged" in socket.messages[-1]["message"]

        await main.handle_interrupt_choice(
            "TEST1",
            socket,
            {"runId": "run-1", "version": 99, "optionId": "hold"},
        )
    asyncio.run(run())
    assert room["interruptChoices"] == {}


def test_fake_websocket_pause_choose_resume_duplicate_and_multi_player(monkeypatch):
    room = _room(slots=(1, 2))
    sockets = {1: FakeWebSocket(), 2: FakeWebSocket()}
    broadcasts = []
    resume_choices = []

    class FakeTick:
        def __init__(self, seed, rules="legacy"):
            self.seed = seed
            self.rules = rules
            self.last_period_outcome = {}
            self.last_policy_day_outcomes = []

        def advance_period_until_interrupt(self, world, queue, **_kwargs):
            return world, _paused(room, slots=(1, 2))

        def resume_period(self, world, _queue, _paused_run, choices, **_kwargs):
            resume_choices.append(copy.deepcopy(choices))
            return world, None

    async def fake_save(_code, _state):
        return None

    async def fake_broadcast(_code, payload):
        broadcasts.append(copy.deepcopy(payload))

    async def fake_narrate(*_args):
        return None

    async def fake_maybe_start(_code):
        return None

    monkeypatch.setattr(main, "WorldTick", FakeTick)
    monkeypatch.setattr(main, "_seed_from_code", lambda _code: room["world_state"]["seed"])
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", fake_save)
    monkeypatch.setattr(main, "_schedule_interrupt_timeout", lambda *_args: None)
    monkeypatch.setattr(main, "_narrate_resolved_encounters", fake_narrate)
    monkeypatch.setattr(main, "_maybe_start_round", fake_maybe_start)
    monkeypatch.setattr(main.manager, "broadcast", fake_broadcast)
    monkeypatch.setattr(
        main.manager,
        "connection_for_slot",
        lambda _code, slot: sockets.get(slot),
    )
    monkeypatch.setattr(
        main.manager,
        "slot_for",
        lambda _code, socket: 1 if socket is sockets[1] else 2,
    )

    async def run():
        completed = await main._advance_policy_period("TEST1")
        assert completed is False
        assert room["pausedRun"]["runId"] == "run-1"
        assert broadcasts[0]["type"] == "world_paused"
        assert broadcasts[0]["whoIsDeciding"] == [1, 2]
        assert broadcasts[0]["serverTime"]
        assert any(message["type"] == "decision_prompt" for message in sockets[1].messages)
        assert any(message["type"] == "decision_prompt" for message in sockets[2].messages)

        await main.handle_interrupt_choice(
            "TEST1",
            sockets[1],
            {"runId": "run-1", "version": 1, "optionId": "hold"},
        )
        await asyncio.sleep(0)
        assert room["interruptChoices"] == {"1": "hold"}
        assert resume_choices == []

        await main.handle_interrupt_choice(
            "TEST1",
            sockets[1],
            {"runId": "run-1", "version": 1, "optionId": "hide"},
        )
        assert room["interruptChoices"] == {"1": "hold"}

        await main.handle_interrupt_choice(
            "TEST1",
            sockets[2],
            {"runId": "stale-run", "version": 1, "optionId": "hold"},
        )
        assert room["interruptChoices"] == {"1": "hold"}

        await main.handle_interrupt_choice(
            "TEST1",
            sockets[2],
            {"runId": "run-1", "version": 1, "optionId": "hold"},
        )
        await asyncio.sleep(0.05)
    asyncio.run(run())

    assert resume_choices == [{"player_1": "hold", "player_2": "hold"}]
    assert "pausedRun" not in room
    assert room["roundNumber"] == 2
    assert "worldPause" not in main.build_client_state(room, 1)
    assert any(message["type"] == "round_complete" for message in broadcasts)


def test_timeout_resume_supplies_default_for_disconnected_player(monkeypatch):
    room = _room()
    observed_choices = []

    class FakeTick:
        def __init__(self, seed, rules="legacy"):
            self.rules = rules
            self.last_period_outcome = {}
            self.last_policy_day_outcomes = []

        def resume_period(self, world, _queue, _paused_run, choices, **_kwargs):
            observed_choices.append(copy.deepcopy(choices))
            return world, None

    async def no_op(*_args):
        return None

    monkeypatch.setattr(main, "WorldTick", FakeTick)
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", no_op)
    monkeypatch.setattr(main, "_seed_from_code", lambda _code: room["world_state"]["seed"])
    monkeypatch.setattr(main, "_narrate_resolved_encounters", no_op)
    monkeypatch.setattr(main, "_complete_round", no_op)
    monkeypatch.setattr(main, "_maybe_start_round", no_op)

    asyncio.run(main._resume_paused_period("TEST1", "run-1", 1, timed_out=True))

    assert observed_choices == [{"player_1": "hold"}]
    assert "pausedRun" not in room


def test_last_choice_resumes_during_existing_round_processing(monkeypatch):
    room = _room(slots=(1, 2))
    sockets = {1: FakeWebSocket(), 2: FakeWebSocket()}
    room["interruptChoices"] = {"1": "hold"}
    resumed = []

    class FakeTick:
        def __init__(self, seed, rules="legacy"):
            self.seed = seed
            self.rules = rules
            self.last_period_outcome = {}
            self.last_policy_day_outcomes = []

        def resume_period(self, world, _queue, _paused_run, choices, **_kwargs):
            resumed.append(copy.deepcopy(choices))
            return world, None

    async def no_op(*_args):
        return None

    monkeypatch.setattr(main, "WorldTick", FakeTick)
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", no_op)
    monkeypatch.setattr(main, "_seed_from_code", lambda _code: room["world_state"]["seed"])
    monkeypatch.setattr(main, "_narrate_resolved_encounters", no_op)
    monkeypatch.setattr(main, "_complete_round", no_op)
    monkeypatch.setattr(main, "_maybe_start_round", no_op)
    monkeypatch.setattr(main.manager, "slot_for", lambda _code, socket: 2)
    main._round_processing.add("RACE1")

    async def run():
        timer = asyncio.create_task(asyncio.sleep(60))
        main._interrupt_timeout_tasks["RACE1"] = timer
        try:
            await main.handle_interrupt_choice(
                "RACE1",
                sockets[2],
                {"runId": "run-1", "version": 1, "optionId": "hold"},
            )
            assert not timer.cancelled()
            assert sockets[2].messages[-1]["alreadyChosen"] is True
            assert sockets[2].messages[-1]["optionId"] == "hold"
            await asyncio.sleep(0.05)
            assert resumed == [{"player_1": "hold", "player_2": "hold"}]
            assert timer.cancelled()
            assert "RACE1" not in main._resume_in_progress
            assert "RACE1" in main._round_processing
        finally:
            timer.cancel()
            main._interrupt_timeout_tasks.pop("RACE1", None)
            main._round_processing.discard("RACE1")

    asyncio.run(run())


def test_pause_resume_does_not_duplicate_drained_world_events(monkeypatch):
    room = _room()
    event = WorldEvent(day=1, summary="A faction changes course.", event_type="faction")

    class FakeTick:
        def __init__(self, seed, rules="legacy"):
            self.seed = seed
            self.rules = rules
            self.last_period_outcome = {}
            self.last_policy_day_outcomes = []

        def advance_period_until_interrupt(self, world, queue, **_kwargs):
            queue.add(copy.deepcopy(event))
            paused = _paused(room)
            paused.queued_events = queue.to_list()
            return world, paused

        def resume_period(self, world, queue, paused_run, _choices, **_kwargs):
            queue.replace_events(paused_run.queued_events)
            return world, None

    async def no_op(*_args):
        return None

    monkeypatch.setattr(main, "WorldTick", FakeTick)
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", no_op)
    monkeypatch.setattr(main, "_seed_from_code", lambda _code: room["world_state"]["seed"])
    monkeypatch.setattr(main, "_schedule_interrupt_timeout", lambda *_args: None)
    monkeypatch.setattr(main, "_announce_paused_run", no_op)
    monkeypatch.setattr(main, "_narrate_resolved_encounters", no_op)
    monkeypatch.setattr(main, "_complete_round", no_op)
    monkeypatch.setattr(main, "_maybe_start_round", no_op)

    straight_room = _room()
    straight_queue = WorldEventQueue()
    straight_queue.add(copy.deepcopy(event))
    main._save_period_progress(
        straight_room,
        main.WorldState.from_room_state(straight_room),
        FakeTick(1729),
        straight_queue,
    )

    async def run():
        assert await main._advance_policy_period("EVENT1") is False
        assert room["pausedRun"]["queuedEvents"] == []
        await main._resume_paused_period("EVENT1", "run-1", 1, timed_out=True)

    asyncio.run(run())

    assert room["worldContext"] == straight_room["worldContext"]
    assert room["worldContext"] == [{
        "day": 1,
        "summary": "A faction changes course.",
    }]


def test_startup_recovery_reschedules_saved_paused_run(monkeypatch):
    room = _room()
    scheduled = []
    saved = []
    monkeypatch.setattr(main, "list_rooms", lambda: [("TEST1", room)])
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(
        main,
        "_schedule_interrupt_timeout",
        lambda code, paused, deadline: scheduled.append((code, paused, deadline)),
    )

    async def fake_save(code, state):
        saved.append((code, copy.deepcopy(state)))

    monkeypatch.setattr(main, "save_room", fake_save)

    asyncio.run(main.recover_paused_period_timers())

    assert scheduled == [("TEST1", room["pausedRun"], room["interruptDeadline"])]
    assert not saved


def test_timer_recovery_reschedules_paused_run_without_live_timer(monkeypatch):
    room = _room()
    scheduled = []
    monkeypatch.setattr(main, "list_rooms", lambda: [("TEST2", room)])
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(
        main,
        "_schedule_interrupt_timeout",
        lambda code, paused, deadline: scheduled.append((code, paused, deadline)),
    )
    main._interrupt_timeout_tasks.pop("TEST2", None)

    asyncio.run(main.recover_paused_period_timers())

    assert scheduled == [("TEST2", room["pausedRun"], room["interruptDeadline"])]


def test_awaiting_announce_is_skipped_by_timer_recovery_then_announced_on_restart(monkeypatch):
    room = _room()
    room["pausedRun"]["announcementState"] = "awaiting_announce"
    room.pop("interruptDeadline", None)
    broadcasts = []
    scheduled = []
    socket = FakeWebSocket()
    monkeypatch.setattr(main, "list_rooms", lambda: [("RESTART", room)])
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main.manager, "connection_for_slot", lambda _code, _slot: socket)
    monkeypatch.setattr(
        main.manager,
        "broadcast",
        lambda _code, payload: _capture(broadcasts, payload),
    )
    monkeypatch.setattr(main, "broadcast_state", lambda *_args: asyncio.sleep(0))
    def schedule(code, paused, deadline):
        scheduled.append((code, paused, deadline))
        main._interrupt_timeout_tasks[code] = asyncio.create_task(asyncio.sleep(60))

    monkeypatch.setattr(main, "_schedule_interrupt_timeout", schedule)
    main._interrupt_timeout_tasks.pop("RESTART", None)
    main._paused_rooms.clear()
    main._pause_announcements_in_progress.clear()

    asyncio.run(main.recover_paused_period_timers())

    assert [item["type"] for item in broadcasts] == ["world_paused"]
    assert any(item["type"] == "decision_prompt" for item in socket.messages)
    assert room["pausedRun"]["announcementState"] == "announced"
    assert len(scheduled) == 1
    assert scheduled[0][2] == room["interruptDeadline"]
    main._interrupt_timeout_tasks["RESTART"].cancel()
    main._interrupt_timeout_tasks.pop("RESTART", None)


def _capture(target, payload):
    target.append(copy.deepcopy(payload))
    return asyncio.sleep(0)


def test_announcement_sets_full_deadline_and_schedules_after_prompt(monkeypatch):
    room = _room()
    room["pausedRun"]["announcementState"] = "awaiting_announce"
    room.pop("interruptDeadline", None)
    events = []
    socket = FakeWebSocket()
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main.manager, "connection_for_slot", lambda _code, _slot: socket)

    async def broadcast(_code, payload):
        events.append(payload["type"])
        if payload["type"] == "world_paused":
            events.append(payload)

    async def broadcast_state(*_args):
        events.append("state")

    def schedule(_code, _paused, _deadline):
        events.append("timer_scheduled")

    monkeypatch.setattr(main.manager, "broadcast", broadcast)
    monkeypatch.setattr(main, "broadcast_state", broadcast_state)
    monkeypatch.setattr(main, "_schedule_interrupt_timeout", schedule)
    main._pause_announcements_in_progress.clear()

    asyncio.run(main._announce_paused_run("ANNOUNCE", room))

    announced = next(item for item in events if isinstance(item, dict))
    server_time = datetime.fromisoformat(announced["serverTime"])
    deadline = datetime.fromisoformat(announced["deadline"])
    assert deadline >= server_time + timedelta(
        seconds=main.INTERRUPT_TIMEOUT_SECONDS
    )
    assert events.index("world_paused") < events.index("timer_scheduled")
    assert socket.messages[-1]["type"] == "decision_prompt"
    assert events.index("timer_scheduled") > events.index("state")


def _resolved_record(pending, *, outcome="hurt", choice="hold"):
    return {
        "playerId": pending["playerId"],
        "actionId": pending["actionId"],
        "actionType": pending["actionType"],
        "day": pending["day"],
        "time": pending["time"],
        "isAmbient": pending["isAmbient"],
        "outcomeTier": "success",
        "chosenOption": choice,
        "encounterOutcome": {
            "outcome": outcome,
            "reasons": [{"type": "factor", "text": "hurts: hidden factor text"}],
            "modifiers": [{"id": "test_modifier"}],
            "effects": {
                "player_changes": {"health": -10},
                "resource_changes": {},
            },
        },
    }


def test_defaulted_choice_has_honest_fallback_and_private_resolution_status(monkeypatch):
    room = _room()
    pending = room["pausedRun"]["pendingEncounters"][0]
    record = _resolved_record(pending)

    class FakeTick:
        def __init__(self, *_args, **_kwargs):
            self.last_period_outcome = {}
            self.last_policy_day_outcomes = []
            self.last_resolved_encounters = []

        def resume_period(self, world, *_args, **_kwargs):
            self.last_resolved_encounters = [copy.deepcopy(record)]
            return world, None

    monkeypatch.setattr(main, "WorldTick", FakeTick)
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "_seed_from_code", lambda _code: 1729)
    monkeypatch.setattr(main, "_complete_round", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "_maybe_start_round", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "_queue_resolved_encounters", lambda *_args: None)
    monkeypatch.setattr(
        main.manager,
        "broadcast",
        lambda *_args: asyncio.sleep(0),
    )

    asyncio.run(
        main._resume_paused_period(
            "DEFAULTED",
            "run-1",
            1,
            timed_out=True,
        )
    )

    entry = room["players"]["1"]["log"][-1]
    assert entry["defaulted"] is True
    assert entry["choiceStatus"] == "defaulted"
    assert entry["text"].startswith(
        "You didn't choose in time, so you held your ground."
    )
    assert "You chose to hold" not in entry["text"]
    assert "hurts:" not in entry["text"]
    assert "helps:" not in entry["text"]
    assert entry["text"] != "You take a break to rest and recover."
    assert "hurts: hidden factor text" in " ".join(entry["details"])


def test_scene_uses_only_visible_state_and_has_safe_location_fallback():
    room = _room()
    pending = room["pausedRun"]["pendingEncounters"][0]
    pending["target"] = room["world_state"]["locations"][0]["id"]
    location = next(
        item
        for item in room["world_state"]["locations"]
        if item["id"] == pending["target"]
    )
    location["name"] = "Visible Clinic"
    location["type"] = "clinic"
    location["visibleState"] = {"status": "unknown"}
    location["actualState"] = {"zombies": 917, "secret": "HIDDEN_SECRET"}
    location["dangerLevel"] = 99
    location["zombiePopulation"] = 917
    location["knownInformation"] = [{
        "playerId": "player_2",
        "source": "direct_observation",
        "reliability": 1.0,
        "confidence": 1.0,
        "content": "Another player saw hostile activity.",
    }]

    scene = main._build_encounter_scene(room, pending)

    assert scene["where"] == {"name": "Visible Clinic", "type": "clinic"}
    assert scene["dangerLabel"] == "Not observed"
    assert scene["noiseLabel"] == "Not observed"
    assert "917" not in repr(scene)
    assert "HIDDEN_SECRET" not in repr(scene)


def test_compact_encounter_prompt_keeps_multiple_scenes_under_target_size():
    room = _room()
    pending = room["pausedRun"]["pendingEncounters"][0]
    entries = []
    for index in range(3):
        item = copy.deepcopy(pending)
        item["actionId"] = f"action-{index}"
        record = _resolved_record(item, outcome="close_call")
        entry = main._fallback_encounter_entry(
            item,
            record,
            room,
            entry_id=f"entry-{index}",
        )
        entries.append((item, record, entry))

    prompt, token_estimate = main._build_compact_encounter_prompt(
        room,
        1,
        entries,
        ["recent line one", "recent line two", "ignored third line"],
    )

    assert token_estimate <= 1500
    parsed = json.loads(prompt.split("\n", maxsplit=1)[1])
    assert len(parsed["encounters"]) == 3
    assert parsed["recentContext"] == ["recent line one", "recent line two"]


def test_narrator_sleeps_five_seconds_without_delaying_world_resumed(monkeypatch):
    room = _room()
    pending = room["pausedRun"]["pendingEncounters"][0]
    record = _resolved_record(pending, outcome="close_call")
    broadcasts = []
    narrator_started = asyncio.Event()
    narrator_finished = asyncio.Event()

    class FakeTick:
        def __init__(self, *_args, **_kwargs):
            self.last_period_outcome = {}
            self.last_policy_day_outcomes = []
            self.last_resolved_encounters = []

        def resume_period(self, world, *_args, **_kwargs):
            self.last_resolved_encounters = [copy.deepcopy(record)]
            return world, _paused(room, run_id="run-2", version=2)

    async def fake_narrator(*_args, **_kwargs):
        narrator_started.set()
        await asyncio.sleep(5)
        narrator_finished.set()
        return json.dumps({
            "entries": [{
                "entryId": room["players"]["1"]["log"][-1]["entryId"],
                "text": "You avoided the immediate danger.",
            }]
        })

    async def fake_broadcast(_code, payload):
        broadcasts.append(payload["type"])
        if payload["type"] == "world_paused":
            broadcasts.append(copy.deepcopy(payload))

    async def fake_save(*_args):
        return None

    monkeypatch.setattr(main, "WorldTick", FakeTick)
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(main, "save_room", fake_save)
    monkeypatch.setattr(main, "_seed_from_code", lambda _code: 1729)
    monkeypatch.setattr(main, "_complete_round", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "_maybe_start_round", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main.manager, "broadcast", fake_broadcast)
    monkeypatch.setattr(main, "broadcast_state", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main.manager, "connection_for_slot", lambda *_code: None)
    monkeypatch.setattr(main, "_schedule_interrupt_timeout", lambda *_args: None)
    monkeypatch.setattr(main, "call_narrator", fake_narrator)
    monkeypatch.setattr(main, "_append_interrupt_flow_log", lambda *_args: None)
    monkeypatch.setattr(main, "append_debug_log", lambda *_args: None)

    async def run():
        await asyncio.wait_for(
            main._resume_paused_period(
                "SLOW",
                "run-1",
                1,
                timed_out=True,
            ),
            timeout=1,
        )
        assert "world_paused" in broadcasts
        announced = next(item for item in broadcasts if isinstance(item, dict))
        server_time = datetime.fromisoformat(announced["serverTime"])
        deadline = datetime.fromisoformat(announced["deadline"])
        assert deadline >= server_time + timedelta(
            seconds=main.INTERRUPT_TIMEOUT_SECONDS
        )
        assert narrator_finished.is_set() is False
        await narrator_started.wait()
        assert "SLOW" not in main._resume_in_progress
        assert "SLOW" not in main._round_processing
        assert not main.get_room_lock("SLOW").locked()
        await main._interrupt_narration_tasks["SLOW"]
        assert narrator_finished.is_set()

    asyncio.run(run())


def _narration_fixture(room, count=1):
    before = copy.deepcopy(room)
    after = copy.deepcopy(room)
    pending = []
    records = []
    for index in range(count):
        item = copy.deepcopy(room["pausedRun"]["pendingEncounters"][0])
        item["actionId"] = f"narration-action-{index}"
        record = _resolved_record(item, outcome="close_call")
        record["entryId"] = f"entry-{index}"
        record["choiceStatus"] = "chosen"
        fallback = main._fallback_encounter_entry(
            item,
            record,
            after,
            entry_id=record["entryId"],
        )
        after["players"]["1"]["log"].append(fallback)
        pending.append(item)
        records.append(record)
    return before, after, pending, records


def test_one_compact_narration_call_updates_all_player_entries_in_place(monkeypatch):
    room = _room()
    before, after, pending, records = _narration_fixture(room, count=2)
    saved = []
    calls = []
    socket = FakeWebSocket()
    main.manager.rooms["NARRATE"] = [{"ws": socket, "slot": 1}]
    monkeypatch.setattr(main, "get_room", lambda _code: after)

    async def fake_narrator(prompt, *_args, **_kwargs):
        calls.append(prompt)
        payload = json.loads(prompt.split("\n", maxsplit=1)[1])
        return json.dumps({
            "entries": [
                {"entryId": item["entryId"], "text": f"AI story {index + 1}."}
                for index, item in enumerate(payload["encounters"])
            ]
        })

    async def fake_save(_code, state):
        saved.append(copy.deepcopy(state))

    monkeypatch.setattr(main, "call_narrator", fake_narrator)
    monkeypatch.setattr(main, "save_room", fake_save)
    monkeypatch.setattr(main, "_append_interrupt_flow_log", lambda *_args: None)

    asyncio.run(
        main._narrate_resolved_encounters(
            "NARRATE",
            before,
            after,
            pending,
            records,
        )
    )

    assert len(calls) == 1
    assert len(json.loads(calls[0].split("\n", maxsplit=1)[1])["encounters"]) == 2
    assert [entry["text"] for entry in after["players"]["1"]["log"][-2:]] == [
        "AI story 1.",
        "AI story 2.",
    ]
    assert len(saved) == 1
    assert [item["type"] for item in socket.messages] == [
        "log_entry_updated",
        "log_entry_updated",
    ]
    assert [item["entryId"] for item in socket.messages] == ["entry-0", "entry-1"]
    main.manager.rooms.pop("NARRATE", None)


def test_failed_narration_keeps_fallback_entry_unchanged(monkeypatch):
    room = _room()
    before, after, pending, records = _narration_fixture(room)
    fallback = copy.deepcopy(after["players"]["1"]["log"][-1])
    calls = []
    monkeypatch.setattr(main, "get_room", lambda _code: after)
    monkeypatch.setattr(main, "save_room", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "_append_interrupt_flow_log", lambda *_args: None)
    monkeypatch.setattr(main, "append_debug_log", lambda *_args: None)

    async def fail(*_args, **_kwargs):
        calls.append(True)
        raise main.NarratorError(
            "server",
            "narration",
            "Gemini",
            "test-model",
            status_code=503,
        )

    monkeypatch.setattr(main, "call_narrator", fail)

    asyncio.run(
        main._narrate_resolved_encounters(
            "FAILED",
            before,
            after,
            pending,
            records,
        )
    )

    assert len(calls) == 1
    assert after["players"]["1"]["log"][-1] == fallback


def test_narration_finishing_after_room_removal_does_not_write(monkeypatch):
    room = _room()
    before, after, pending, records = _narration_fixture(room)
    fallback = copy.deepcopy(after["players"]["1"]["log"][-1])
    updates = []
    monkeypatch.setattr(main, "get_room", lambda _code: None)
    monkeypatch.setattr(main, "save_room", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "_send_player_entry_update", lambda *_args: _capture(updates, _args))
    monkeypatch.setattr(main, "_append_interrupt_flow_log", lambda *_args: None)

    async def narrator(*_args, **_kwargs):
        await asyncio.sleep(0.01)
        return json.dumps({
            "entries": [{"entryId": "entry-0", "text": "Late narration."}]
        })

    monkeypatch.setattr(main, "call_narrator", narrator)
    asyncio.run(
        main._narrate_resolved_encounters(
            "REMOVED",
            before,
            after,
            pending,
            records,
        )
    )

    assert after["players"]["1"]["log"][-1] == fallback
    assert updates == []


def test_narration_finishing_after_player_slot_removal_does_not_write(monkeypatch):
    room = _room()
    before, after, pending, records = _narration_fixture(room)
    fallback = copy.deepcopy(after["players"]["1"]["log"][-1])
    current = copy.deepcopy(after)
    current["players"].pop("1")
    saved = []
    monkeypatch.setattr(main, "get_room", lambda _code: current)
    monkeypatch.setattr(main, "save_room", lambda *_args: _capture(saved, True))
    monkeypatch.setattr(main, "_append_interrupt_flow_log", lambda *_args: None)

    async def narrator(*_args, **_kwargs):
        return json.dumps({
            "entries": [{"entryId": "entry-0", "text": "Late narration."}]
        })

    monkeypatch.setattr(main, "call_narrator", narrator)
    asyncio.run(
        main._narrate_resolved_encounters(
            "MISSING_SLOT",
            before,
            after,
            pending,
            records,
        )
    )
    assert after["players"]["1"]["log"][-1] == fallback
    assert saved == []


def test_room_narration_queue_preserves_order_and_caps_backlog(monkeypatch):
    main._interrupt_narration_queues.pop("QUEUE", None)
    main._interrupt_narration_tasks.pop("QUEUE", None)
    started = asyncio.Event()
    release = asyncio.Event()
    order = []
    logged = []

    async def fake_narrate(_room, _before, _after, _pending, records, timing):
        order.append(timing["run_id"])
        if timing["run_id"] == "first":
            started.set()
            await release.wait()

    async def run():
        monkeypatch.setattr(main, "_narrate_resolved_encounters", fake_narrate)
        monkeypatch.setattr(main, "_append_interrupt_flow_log", lambda item: logged.append(item))
        for run_id in ["first", "queued-0", "queued-1", "queued-2", "queued-3", "queued-4", "dropped"]:
            main._queue_resolved_encounters(
                "QUEUE",
                {},
                {},
                [],
                [{
                    "entryId": run_id,
                    "encounterOutcome": {"outcome": "evaded"},
                }],
                {"run_id": run_id},
            )
            if run_id == "first":
                await started.wait()
        queue = main._interrupt_narration_queues["QUEUE"]
        assert queue.qsize() == main.INTERRUPT_NARRATION_BACKLOG_LIMIT
        assert any(item.get("finish_reason") == "backlog_cap" for item in logged)
        release.set()
        await main._interrupt_narration_tasks["QUEUE"]
        assert order == [
            "first", "queued-0", "queued-1", "queued-2", "queued-3", "queued-4"
        ]
        assert "QUEUE" not in main._interrupt_narration_queues

    asyncio.run(run())


def test_tracked_timer_recovery_does_not_scan_all_rooms(monkeypatch):
    room = _room()
    scheduled = []
    monkeypatch.setattr(main, "_paused_rooms", {"TEST3"})
    monkeypatch.setattr(
        main,
        "list_rooms",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected full room scan")),
    )
    monkeypatch.setattr(main, "get_room", lambda _code: room)
    monkeypatch.setattr(
        main,
        "_schedule_interrupt_timeout",
        lambda code, paused, deadline: scheduled.append((code, paused, deadline)),
    )

    asyncio.run(main._recover_tracked_paused_room_timers())

    assert scheduled == [("TEST3", room["pausedRun"], room["interruptDeadline"])]

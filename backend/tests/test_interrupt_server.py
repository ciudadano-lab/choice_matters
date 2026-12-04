import asyncio
import copy

import main
from game_data import fresh_room_state
from world_tick import PausedRun, PendingEncounter, WorldEvent, WorldEventQueue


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
    assert prompt["sceneSummary"].startswith("An encounter interrupted your")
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

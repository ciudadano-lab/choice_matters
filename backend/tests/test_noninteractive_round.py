import asyncio
import copy
import json

import llm_client
import main
from game_data import fresh_room_state


def test_default_round_runs_parse_resolve_publish_then_narrate(monkeypatch):
    events = []
    monkeypatch.setattr(main, "INTERRUPTS_ENABLED", False)
    monkeypatch.setattr(main, "get_room", lambda _room_code: {"players": {}})
    monkeypatch.setattr(main, "_round_narration_tasks", set())

    async def prepare(_room_code, slot, _decision, _snapshot):
        events.append(("parse", slot))
        return {"slot": slot}

    async def resolve(_room_code, plans):
        events.append(("resolve", tuple(plan["slot"] for plan in plans)))
        return plans

    async def complete(_room_code, state_before_complete=False):
        assert state_before_complete is True
        events.append(("publish",))

    async def narrate(_room_code, plan):
        events.append(("narrate", plan["slot"]))

    async def maybe_start(_room_code):
        return None

    async def exercise():
        await main._run_round("ROUND", {1: {"text": "first"}, 2: {"text": "second"}})
        tasks = list(main._round_narration_tasks)
        if tasks:
            await asyncio.gather(*tasks)

    monkeypatch.setattr(main, "_prepare_round_plan", prepare)
    monkeypatch.setattr(main, "_resolve_noninteractive_round", resolve)
    monkeypatch.setattr(main, "_complete_round", complete)
    monkeypatch.setattr(main, "_narrate_round_entry", narrate)
    monkeypatch.setattr(main, "_maybe_start_round", maybe_start)

    asyncio.run(exercise())

    assert events == [
        ("parse", 1),
        ("parse", 2),
        ("resolve", (1, 2)),
        ("publish",),
        ("narrate", 1),
        ("narrate", 2),
    ]


def test_round_plan_makes_one_parse_and_one_eligible_summary_request(monkeypatch):
    state = fresh_room_state(seed=731)
    player = state["players"]["1"]
    player["turnCount"] = 9
    player["recap"] = ["A supply run ended safely."]
    calls = []

    async def fake_narrator(_prompt, _user_text, *, purpose, **_kwargs):
        calls.append(purpose)
        llm_client._record_request(purpose)
        if purpose == "parse":
            return (
                "```json\n"
                + json.dumps({
                    "actionId": "round-plan",
                    "actionType": "resource_policy",
                    "actor": "player_1",
                    "target": "settlement",
                    "policy": {
                        "focus": "search carefully for supplies",
                        "commitmentDays": 21,
                    },
                    "planFeatures": {"timing": "unspecified"},
                    "encounterStance": {"options": [], "reason": ""},
                })
                + "\n```"
            )
        return "The group kept the route open."

    monkeypatch.setattr(main, "call_narrator", fake_narrator)
    monkeypatch.setattr(main, "_log_player_command_parse", lambda *_args, **_kwargs: None)

    plan = asyncio.run(
        main._prepare_round_plan(
            "ROUND",
            1,
            {"text": "Search carefully for supplies."},
            copy.deepcopy(state),
        )
    )

    assert plan is not None
    assert calls == ["parse", "summary"]
    assert plan["request_counts"] == {"parse": 1, "summary": 1}


def _narration_plan():
    return {
        "slot": 1,
        "after_state": {},
        "action": object(),
        "result": object(),
        "text": "Keep the entrance secure.",
        "target_slot": None,
        "resolved_context": "The entrance remains secure.",
        "entry_id": "stable-round-entry",
        "stage_timings": {"parse": 1.0, "engine": 2.0, "narration": 0.0, "summary": 0.0},
        "request_counts": {"parse": 1},
    }


def test_round_narration_updates_the_existing_entry_and_logs_requests(monkeypatch):
    state = fresh_room_state(seed=732)
    entry = {
        "entryId": "stable-round-entry",
        "role": "narrator",
        "text": "Deterministic engine summary.",
        "narrating": True,
        "fallback": True,
    }
    state["players"]["1"]["log"].append(entry)
    updates = []
    debug_lines = []

    class Socket:
        async def send_json(self, _payload):
            return None

    async def fake_narrator(_prompt, _user_text, *, purpose, **_kwargs):
        assert purpose == "narration"
        llm_client._record_request(purpose)
        return 'The entrance holds.\n```json\n{"facts_delta":{"survivalScore":2}}\n```'

    async def fake_save(_room_code, _state):
        return None

    async def capture_update(_room_code, _slot, updated_entry):
        updates.append(copy.deepcopy(updated_entry))

    monkeypatch.setattr(main, "get_room", lambda _room_code: state)
    monkeypatch.setattr(main, "save_room", fake_save)
    monkeypatch.setattr(main, "_build_ai_narration_prompt", lambda *_args, **_kwargs: "prompt")
    monkeypatch.setattr(main, "call_narrator", fake_narrator)
    monkeypatch.setattr(main, "_send_player_entry_update", capture_update)
    monkeypatch.setattr(main, "append_debug_log", debug_lines.append)
    monkeypatch.setattr(main.manager, "connection_for_slot", lambda *_args: Socket())

    asyncio.run(main._narrate_round_entry("ROUND", _narration_plan()))

    final_entry = state["players"]["1"]["log"][-1]
    assert final_entry["entryId"] == "stable-round-entry"
    assert final_entry["text"] == "The entrance holds."
    assert final_entry["narrating"] is False
    assert final_entry["fallback"] is False
    assert updates[0]["entryId"] == "stable-round-entry"
    usage = json.loads(debug_lines[-1])
    assert usage["requests_by_purpose"] == {
        "parse": 1,
        "narration": 1,
        "summary": 0,
    }
    assert usage["requests_total"] == 2


def test_round_narration_failure_preserves_fallback_and_shows_neutral_message(monkeypatch):
    state = fresh_room_state(seed=733)
    deterministic_text = "The engine applied the planned action."
    state["players"]["1"]["log"].append({
        "entryId": "stable-round-entry",
        "role": "narrator",
        "text": deterministic_text,
        "narrating": True,
        "fallback": True,
    })

    async def fail_narrator(*_args, **_kwargs):
        raise main.NarratorError("server", "narration", "Gemini", "test-model")

    async def fake_save(_room_code, _state):
        return None

    monkeypatch.setattr(main, "get_room", lambda _room_code: state)
    monkeypatch.setattr(main, "save_room", fake_save)
    monkeypatch.setattr(main, "_build_ai_narration_prompt", lambda *_args, **_kwargs: "prompt")
    monkeypatch.setattr(main, "call_narrator", fail_narrator)
    monkeypatch.setattr(main, "_send_player_entry_update", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(main, "append_debug_log", lambda *_args: None)

    asyncio.run(main._narrate_round_entry("ROUND", _narration_plan()))

    player_log = state["players"]["1"]["log"]
    assert player_log[-2]["text"] == deterministic_text
    assert player_log[-2]["fallback"] is True
    assert player_log[-1]["text"] == (
        "The narrator was unavailable this turn. Your action was applied; "
        "see your stats and the period summary."
    )

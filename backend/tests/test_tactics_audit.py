import contextlib
import io
import math

from tactical_options import load_tactical_options
from tools.tactics_audit import (
    _monte_carlo_option_grid,
    _monte_carlo_quality,
    _uncapped_modifier_breakdown,
)


def test_quality_monte_carlo_uses_paired_deterministic_conditions():
    with contextlib.redirect_stdout(io.StringIO()):
        first = _monte_carlo_quality(encounters_per_condition=256)
        second = _monte_carlo_quality(encounters_per_condition=256)

    assert first == second
    assert len(first) == 8
    assert all(
        values["encounters"] == 256
        for values in first.values()
    )
    for encounter_type in ("primary", "ambient"):
        assert (
            first[(encounter_type, 1.0)]["injuries"]
            < first[(encounter_type, 0.0)]["injuries"]
        )


def test_option_monte_carlo_pairs_each_option_with_hold():
    with contextlib.redirect_stdout(io.StringIO()):
        result = _monte_carlo_option_grid(
            load_tactical_options(),
            encounters_per_option=64,
        )
        repeated_result = _monte_carlo_option_grid(
            load_tactical_options(),
            encounters_per_option=64,
        )

    assert result == repeated_result
    assert result["encounters_per_option"] == 64
    assert set(result["availability_counts"].values()) == {64}
    assert sum(result["chosen_counts"].values()) == 64


def test_uncapped_modifier_breakdown_separates_plan_and_cap_cause():
    options = {
        option.id: option
        for option in load_tactical_options().options
    }
    global_plan_modifier = {"per_unit": -0.06}
    modifiers = [
        {"source": "plan_quality", "delta": 0.06},
        {"source": "tactic:fight", "delta": 0.025},
        {"source": "location_noise", "delta": 0.05},
        {"source": "encounter_modifier_cap", "delta": -0.015},
    ]

    result = _uncapped_modifier_breakdown(
        modifiers,
        plan_quality=-1.0,
        option=options["fight"],
        global_plan_modifier=global_plan_modifier,
        modifier_cap=0.12,
    )

    assert math.isclose(result["raw_total"], 0.135)
    assert math.isclose(result["plan_delta"], 0.085)
    assert math.isclose(result["non_plan_delta"], 0.05)
    assert result["cap_hit"] is True
    assert result["cap_hit_without_plan"] is False
    assert all(
        math.isclose(result["source_deltas"][source], expected)
        for source, expected in {
            "plan_quality": 0.06,
            "tactic:fight": 0.025,
            "location_noise": 0.05,
        }.items()
    )

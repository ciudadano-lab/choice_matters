import contextlib
import io

from tactical_options import load_tactical_options
from tools.tactics_audit import (
    _monte_carlo_option_grid,
    _monte_carlo_quality,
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

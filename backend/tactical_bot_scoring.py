from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tactical_options import TacticalOption


BOT_SCORING_WEIGHTS = {
    # Each stamina point consumes a share of expected severity.
    "stamina_cost_per_point": 0.00533923438906804,
    # Noise raises later encounter risk.
    "noise_cost_per_point": 0.0030440719244139063,
    # Consumed items have a meaningful opportunity cost.
    "item_cost_per_item": 0.04140394850486495,
    # Returned supplies have future survival value.
    "resource_restoration_per_unit": 0.08004677123131985,
    # Stat recovery is more limited than supplies.
    "actor_stat_restoration_per_unit": 0.00005949743340558228,
    # Follow-up health damage adds expected severity.
    "health_loss_per_point": 0.0019434032942784452,
    # Danger reduction lowers future encounter severity.
    "danger_change_per_level": 0.015052416678369847,
    # Noise reduction lowers future encounter risk.
    "noise_change_per_point": 0.0004448580359962147,
    # Discovery has a modest future-risk value.
    "information_discovery": 0.004307208570104698,
    # Temporary fortification has limited defensive value.
    "fortification_follow_up": 0.0006954460632340758,
}


def tactical_option_score_adjustment(
    option: TacticalOption,
    probabilities: Mapping[str, float],
    *,
    player_stats: Mapping[str, Any] | None = None,
    location_stats: Mapping[str, Any] | None = None,
) -> float:
    weights = BOT_SCORING_WEIGHTS
    costs = option.costs
    player_stats = player_stats or {}
    location_stats = location_stats or {}
    score = (
        costs.stamina * weights["stamina_cost_per_point"]
        + costs.noise * weights["noise_cost_per_point"]
        + len(costs.items) * weights["item_cost_per_item"]
    )

    for follow_up in option.follow_up_effects:
        chance = sum(probabilities.get(name, 0.0) for name in follow_up.on_outcome)
        for effect in follow_up.effects:
            amount = float(effect.amount or 0.0)
            if effect.type == "change_resource":
                score -= chance * amount * weights["resource_restoration_per_unit"]
            elif effect.type == "change_stat" and effect.target == "actor":
                if effect.stat in {"health", "stamina"}:
                    if amount < 0:
                        score += chance * -amount * weights["health_loss_per_point"]
                    else:
                        score -= chance * amount * weights["actor_stat_restoration_per_unit"]
                elif effect.stat in {"hunger", "thirst"}:
                    if amount < 0:
                        amount = max(
                            amount,
                            -max(0.0, float(player_stats.get(effect.stat, 0.0))),
                        )
                    score += chance * amount * weights["actor_stat_restoration_per_unit"]
                elif effect.stat == "stress" and amount < 0:
                    score += chance * amount * weights["actor_stat_restoration_per_unit"]
            elif effect.type == "change_location_stat":
                if effect.stat == "dangerLevel":
                    if amount < 0:
                        amount = max(
                            amount,
                            -max(0.0, float(location_stats.get(effect.stat, 0.0))),
                        )
                    score += chance * amount * weights["danger_change_per_level"]
                elif effect.stat == "noise":
                    if amount < 0:
                        amount = max(
                            amount,
                            -max(0.0, float(location_stats.get(effect.stat, 0.0))),
                        )
                    score += chance * amount * weights["noise_change_per_point"]
            elif effect.type == "discover_information":
                score -= chance * weights["information_discovery"]
            elif (
                effect.type == "set_flag"
                and effect.target == "location"
                and effect.flag == "fortified"
                and effect.value
                and not (location_stats.get("flags") or {}).get("fortified")
            ):
                score -= chance * weights["fortification_follow_up"]

    return score

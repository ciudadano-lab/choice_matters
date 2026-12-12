from __future__ import annotations

import math
from typing import Any

from territory_content import (
    MilitaryStrengthRules,
    TerritoryContent,
    TerritoryTier,
    load_territory_content,
)


def _tier_rule(tier: Any, content: TerritoryContent) -> TerritoryTier:
    if isinstance(tier, bool) or not isinstance(tier, int):
        tier = 1
    for rule in content.tiers:
        if rule.tier == tier:
            return rule
    return content.tiers[-1]


def _valid_radius(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and value >= 0
    )


def initialize_settlement_radii(
    settlement: dict[str, Any],
    content: TerritoryContent | None = None,
) -> None:
    territory = content or load_territory_content()
    tier = _tier_rule(settlement.get("tier"), territory)
    if not _valid_radius(settlement.get("home_radius")):
        settlement["home_radius"] = tier.home_radius
    if not _valid_radius(settlement.get("influence_radius")):
        settlement["influence_radius"] = tier.influence_base


def settlement_military_strength(
    settlement: dict[str, Any],
    cohorts: list[dict[str, Any]],
    rules: MilitaryStrengthRules | None = None,
) -> int:
    strength_rules = rules or load_territory_content().military_strength
    settlement_id = settlement.get("id")
    if not isinstance(settlement_id, str) or not settlement_id:
        return 0

    weighted_people = 0.0
    security_tag = strength_rules.security_tag.casefold()
    for cohort in cohorts:
        if not isinstance(cohort, dict) or cohort.get("settlement_id") != settlement_id:
            continue
        tags = cohort.get("tags", [])
        normalized_tags = set()
        if isinstance(tags, list):
            normalized_tags = {
                tag.casefold()
                for tag in tags
                if isinstance(tag, str)
            }
        role = cohort.get("role")
        specialization = cohort.get("specialization")
        normalized_role = role.casefold() if isinstance(role, str) else ""
        normalized_specialization = (
            specialization.casefold()
            if isinstance(specialization, str)
            else ""
        )
        if (
            security_tag not in normalized_tags
            and normalized_role not in strength_rules.role_weights
        ):
            continue
        raw_count = cohort.get("count", 0)
        if isinstance(raw_count, bool) or not isinstance(raw_count, (int, float)):
            continue
        if not math.isfinite(float(raw_count)) or raw_count <= 0:
            continue
        role_weight = strength_rules.role_weights.get(
            normalized_role,
            strength_rules.default_role_weight,
        )
        specialization_weight = strength_rules.specialization_weights.get(
            normalized_specialization,
            strength_rules.default_specialization_weight,
        )
        weighted_people += raw_count * role_weight * specialization_weight

    raw_strength = weighted_people / strength_rules.weighted_people_per_strength
    rounded_strength = math.floor(raw_strength + 0.5)
    return min(strength_rules.strength_cap, max(0, rounded_strength))


def target_influence_radius(
    settlement: dict[str, Any],
    cohorts: list[dict[str, Any]],
    content: TerritoryContent | None = None,
) -> float:
    territory = content or load_territory_content()
    tier = _tier_rule(settlement.get("tier"), territory)
    strength = settlement_military_strength(
        settlement,
        cohorts,
        territory.military_strength,
    )
    return min(
        tier.influence_cap,
        tier.influence_base + strength * tier.influence_per_strength,
    )


def update_settlement_radii(
    settlement: dict[str, Any],
    cohorts: list[dict[str, Any]],
    content: TerritoryContent | None = None,
) -> None:
    territory = content or load_territory_content()
    tier = _tier_rule(settlement.get("tier"), territory)
    initialize_settlement_radii(settlement, territory)

    current = min(
        tier.influence_cap,
        max(0.0, float(settlement["influence_radius"])),
    )
    target = target_influence_radius(settlement, cohorts, territory)
    if target > current:
        updated = min(target, current + tier.max_weekly_growth)
    else:
        updated = max(target, current - tier.max_weekly_shrink)

    settlement["home_radius"] = tier.home_radius
    settlement["influence_radius"] = updated

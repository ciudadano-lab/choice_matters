from __future__ import annotations

import hashlib
import json
from typing import Any

from cohorts_content import CohortTemplate, load_cohorts_content


def stable_cohort_id(settlement_id: str, name: str, tags: list[str]) -> str:
    normalized_name = " ".join(name.casefold().split())
    normalized_tags = sorted(set(tag.casefold() for tag in tags))
    digest = hashlib.sha256(
        json.dumps(
            [settlement_id, normalized_name, normalized_tags],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return f"cohort_{digest[:20]}"


def _world_value(world_state: Any, key: str, default: Any) -> Any:
    if isinstance(world_state, dict):
        return world_state.get(key, default)
    return getattr(world_state, key, default)


def _settlement_cohorts(
    cohorts: list[dict[str, Any]],
    settlement_id: str,
) -> list[dict[str, Any]]:
    return [
        cohort
        for cohort in cohorts
        if isinstance(cohort, dict)
        and str(cohort.get("settlement_id", "")) == settlement_id
    ]


def _largest_remainder(
    target: int,
    weighted_items: list[tuple[str, int, Any]],
    *,
    tie_key: str,
) -> dict[str, int]:
    if not weighted_items:
        return {}
    positive = [(item_id, max(0, weight), item) for item_id, weight, item in weighted_items]
    total_weight = sum(weight for _, weight, _ in positive)
    if total_weight <= 0:
        positive = [(item_id, 1, item) for item_id, _, item in positive]
        total_weight = len(positive)

    allocations: dict[str, int] = {}
    remainders: list[tuple[int, str]] = []
    allocated = 0
    for item_id, weight, _ in positive:
        numerator = target * weight
        count, remainder = divmod(numerator, total_weight)
        allocations[item_id] = count
        allocated += count
        remainders.append((remainder, item_id))

    remainder_order = sorted(
        remainders,
        key=lambda item: (
            -item[0],
            hashlib.sha256(f"{tie_key}:{item[1]}".encode("utf-8")).hexdigest(),
            item[1],
        ),
    )
    for _, item_id in remainder_order[: target - allocated]:
        allocations[item_id] += 1
    return allocations


def _matches_template(
    world_state: Any,
    settlement: dict[str, Any],
    template: CohortTemplate,
) -> bool:
    location_id = settlement.get("location_id", settlement.get("location"))
    locations = _world_value(world_state, "locations", [])
    location = next(
        (
            item for item in locations
            if isinstance(item, dict) and item.get("id") == location_id
        ),
        None,
    ) if isinstance(locations, list) else None
    location_type = (
        str(location.get("type", "")).casefold()
        if isinstance(location, dict)
        else ""
    )
    district_id = location.get("district") if isinstance(location, dict) else None
    layout = _world_value(world_state, "cityLayout", {})
    districts = layout.get("districts", []) if isinstance(layout, dict) else []
    district = next(
        (
            item for item in districts
            if isinstance(item, dict) and item.get("id") == district_id
        ),
        None,
    ) if isinstance(districts, list) else None
    district_role = (
        str(district.get("role", "")).casefold()
        if isinstance(district, dict)
        else ""
    )

    has_location_matchers = bool(template.location_types or template.district_roles)
    if has_location_matchers and not (
        location_type in template.location_types
        or district_role in template.district_roles
    ):
        return False

    if template.required_asset_collection is not None:
        assets = _world_value(world_state, template.required_asset_collection, [])
        if not isinstance(assets, list) or not any(
            isinstance(asset, dict) and asset.get("location_id") == location_id
            for asset in assets
        ):
            return False
    return True


def initialize_settlement_cohorts(
    world_state: Any,
    settlement: dict[str, Any],
    cohorts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    settlement_id = str(settlement.get("id", ""))
    existing = _settlement_cohorts(cohorts, settlement_id)
    if existing:
        reconcile_settlement_cohorts(settlement, cohorts)
        return existing

    content = load_cohorts_content()
    templates = [
        template
        for template in content.templates
        if _matches_template(world_state, settlement, template)
    ]
    if not templates:
        raise ValueError(
            "Cohort content must provide at least one template matching every settlement."
        )
    weights = [
        (template.id, template.weight, template)
        for template in templates
    ]
    population = max(0, _integer(settlement.get("population"), 0))
    minimums: dict[str, int] = {}
    population_remaining = population
    for template in templates:
        minimum = min(template.minimum_count, population_remaining)
        minimums[template.id] = minimum
        population_remaining -= minimum
    additional_allocations = _largest_remainder(
        population_remaining,
        weights,
        tie_key=f"initial:{settlement_id}",
    )
    allocations = {
        template.id: minimums[template.id]
        + additional_allocations.get(template.id, 0)
        for template in templates
    }
    records: list[dict[str, Any]] = []
    for template in templates:
        record = {
            "id": stable_cohort_id(
                settlement_id,
                template.name,
                list(template.tags),
            ),
            "settlement_id": settlement_id,
            "name": template.name,
            "tags": list(template.tags),
            "count": allocations[template.id],
            "morale": content.defaults.morale,
            "loyalty": content.defaults.loyalty,
            "grievances": [],
            "demands": [],
        }
        if record["count"] > 0:
            cohorts.append(record)
            records.append(record)
    reconcile_settlement_cohorts(settlement, cohorts)
    return records


def reconcile_settlement_cohorts(
    settlement: dict[str, Any],
    cohorts: list[dict[str, Any]],
    *,
    arrivals: int = 0,
    preferred_tags: tuple[str, ...] = (),
    arrival_key: str = "",
    seed: int = 0,
) -> None:
    settlement_id = str(settlement.get("id", ""))
    records = _settlement_cohorts(cohorts, settlement_id)
    if not records:
        return

    target = max(0, _integer(settlement.get("population"), 0))
    arrival_count = max(0, min(target, _integer(arrivals, 0)))
    base_target = target - arrival_count
    current_weights = [
        (str(cohort.get("id", "")), max(0, _integer(cohort.get("count"), 0)), cohort)
        for cohort in records
    ]
    base_counts = _largest_remainder(
        base_target,
        current_weights,
        tie_key=f"reconcile:{settlement_id}:{base_target}",
    )

    for cohort in records:
        cohort["count"] = base_counts.get(str(cohort.get("id", "")), 0)
    if arrival_count:
        matching = [
            cohort
            for cohort in records
            if preferred_tags
            and isinstance(cohort.get("tags"), list)
            and any(tag in preferred_tags for tag in cohort["tags"])
        ]
        candidates = matching or records
        largest_count = max(_integer(cohort.get("count"), 0) for cohort in candidates)
        tied = sorted(
            (
                cohort for cohort in candidates
                if _integer(cohort.get("count"), 0) == largest_count
            ),
            key=lambda cohort: str(cohort.get("id", "")),
        )
        tie_digest = hashlib.sha256(
            f"{seed}:{settlement_id}:migration:{arrival_key}".encode("utf-8")
        ).digest()
        selected = tied[int.from_bytes(tie_digest[:8], "big") % len(tied)]
        selected["count"] = _integer(selected.get("count"), 0) + arrival_count

    cohorts[:] = [
        cohort
        for cohort in cohorts
        if not (
            isinstance(cohort, dict)
            and str(cohort.get("settlement_id", "")) == settlement_id
            and _integer(cohort.get("count"), 0) <= 0
        )
    ]


def migration_preferred_tags(world_state: Any, settlement: dict[str, Any]) -> tuple[str, ...]:
    content = load_cohorts_content()
    settlement_location = settlement.get(
        "location_id",
        settlement.get("location"),
    )
    selected: list[str] = []
    for preference in content.migration.asset_preferences:
        assets = _world_value(world_state, preference.asset_collection, [])
        if not isinstance(assets, list):
            continue
        if any(
            isinstance(asset, dict)
            and asset.get("location_id") == settlement_location
            for asset in assets
        ):
            selected.extend(preference.tags)
            break
    return tuple(dict.fromkeys(selected))


def cohort_projection_summary(
    cohorts: Any,
    settlement_id: str,
) -> dict[str, Any] | None:
    if not isinstance(cohorts, list):
        return None
    content = load_cohorts_content()
    settlement_cohorts = _settlement_cohorts(cohorts, settlement_id)
    if not settlement_cohorts:
        return None
    ranked = sorted(
        settlement_cohorts,
        key=lambda cohort: (
            -max(0, _integer(cohort.get("count"), 0)),
            str(cohort.get("id", "")),
        ),
    )[: content.projection.top_cohorts]
    summary_cohorts = []
    for cohort in ranked:
        tags = cohort.get("tags", [])
        if not isinstance(tags, list):
            tags = []
        summary_cohorts.append({
            "name": str(cohort.get("name", "Residents")),
            "count": max(0, _integer(cohort.get("count"), 0)),
            "tags": [tag for tag in tags if isinstance(tag, str)][
                : content.projection.tags_per_cohort
            ],
        })
    total_count = sum(max(0, _integer(cohort.get("count"), 0)) for cohort in settlement_cohorts)
    if total_count:
        overall_morale = round(
            sum(
                max(0, _integer(cohort.get("count"), 0))
                * _bounded_stat(cohort.get("morale"))
                for cohort in settlement_cohorts
            )
            / total_count
        )
    else:
        overall_morale = round(
            sum(_bounded_stat(cohort.get("morale")) for cohort in settlement_cohorts)
            / len(settlement_cohorts)
        )
    return {
        "topCohorts": summary_cohorts,
        "overallMorale": overall_morale,
    }


def cohort_summary_line(summary: dict[str, Any]) -> str:
    top = summary.get("topCohorts", [])
    entries = []
    for cohort in top:
        if not isinstance(cohort, dict):
            continue
        name = str(cohort.get("name", "Residents"))
        tags = cohort.get("tags", [])
        tags_text = ", ".join(tag for tag in tags if isinstance(tag, str))
        entries.append(f"{name} ({tags_text})" if tags_text else name)
    morale = _bounded_stat(summary.get("overallMorale"))
    normalized_entries = [
        " ".join(entry.split())
        for entry in entries
    ]
    text = (
        f"Cohorts: {'; '.join(normalized_entries)}. "
        f"Overall morale: {morale}/100."
    )
    maximum = load_cohorts_content().projection.narration_max_length
    if len(text) > maximum:
        return text[: max(0, maximum - 3)].rstrip() + "..."
    return text


def _integer(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _bounded_stat(value: Any) -> int:
    return max(0, min(100, _integer(value, 0)))

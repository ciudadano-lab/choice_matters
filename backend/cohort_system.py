from __future__ import annotations

import hashlib
import json
from typing import Any

from cohort_dynamics_content import load_cohort_dynamics_content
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


def settlement_cohort_metric(
    world_state: Any,
    action: Any,
    metric_id: str,
) -> int | float | None:
    metric = next(
        (item for item in load_cohorts_content().metrics if item.id == metric_id),
        None,
    )
    if metric is None:
        raise ValueError(f"Unknown cohort metric: {metric_id}")

    from membership_system import resolve_settlement_id

    settlement_id = resolve_settlement_id(
        world_state,
        getattr(action, "target", None),
    )
    if settlement_id is None:
        return None

    settlements = _world_value(world_state, "settlements", [])
    if isinstance(settlements, dict):
        settlement_records = [
            {"id": item_id, **item}
            for item_id, item in settlements.items()
            if isinstance(item, dict)
        ]
    elif isinstance(settlements, list):
        settlement_records = [
            item for item in settlements if isinstance(item, dict)
        ]
    else:
        return None
    settlement = next(
        (
            item
            for item in settlement_records
            if str(item.get("id", "")) == settlement_id
        ),
        None,
    )
    if settlement is None:
        return None

    cohorts = _world_value(world_state, "cohorts", [])
    if not isinstance(cohorts, list):
        return 0
    matching = []
    metric_tags = metric.tags
    for cohort in cohorts:
        if (
            not isinstance(cohort, dict)
            or str(cohort.get("settlement_id", "")) != settlement_id
        ):
            continue
        tags = cohort.get("tags", [])
        if not isinstance(tags, list) or not any(
            isinstance(tag, str) and tag.casefold() in metric_tags
            for tag in tags
        ):
            continue
        count = _nonnegative_integer(cohort.get("count", 0))
        if count:
            matching.append((count, _bounded_morale(cohort.get("morale", 0))))

    matching_population = sum(count for count, _ in matching)
    if metric.measure == "count":
        return matching_population
    if metric.measure == "share":
        population = _nonnegative_integer(settlement.get("population", 0))
        return matching_population / population if population else 0.0
    if not matching_population:
        return 0.0
    return sum(count * morale for count, morale in matching) / matching_population


def _nonnegative_integer(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _bounded_morale(value: Any) -> int:
    return min(100, _nonnegative_integer(value))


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
    *,
    settlement_cohorts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    settlement_id = str(settlement.get("id", ""))
    existing = (
        settlement_cohorts
        if settlement_cohorts is not None
        else _settlement_cohorts(cohorts, settlement_id)
    )
    if existing:
        reconcile_settlement_cohorts(
            settlement,
            cohorts,
            cohort_records=existing,
        )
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
        record = _cohort_record(
            settlement_id,
            template,
            allocations[template.id],
            morale=content.defaults.morale,
            loyalty=content.defaults.loyalty,
        )
        if record["count"] > 0:
            cohorts.append(record)
            records.append(record)
    reconcile_settlement_cohorts(
        settlement,
        cohorts,
        cohort_records=records,
    )
    return records


def reevaluate_settlement_cohort_templates(
    world_state: Any,
    settlement: dict[str, Any],
    cohorts: list[dict[str, Any]],
    *,
    day: int,
    settlement_cohorts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    content = load_cohorts_content()
    if day % content.reevaluate_interval_days != 0:
        return []

    settlement_id = str(settlement.get("id", ""))
    existing = (
        settlement_cohorts
        if settlement_cohorts is not None
        else _settlement_cohorts(cohorts, settlement_id)
    )
    identities = {
        (
            " ".join(str(cohort.get("name", "")).casefold().split()),
            tuple(sorted(
                tag.casefold()
                for tag in cohort.get("tags", [])
                if isinstance(tag, str)
            )),
        )
        for cohort in existing
    }
    created: list[dict[str, Any]] = []
    for template in content.templates:
        identity = (
            " ".join(template.name.casefold().split()),
            tuple(sorted(tag.casefold() for tag in template.tags)),
        )
        if identity in identities or not _matches_template(
            world_state,
            settlement,
            template,
        ):
            continue

        donor_weights = [
            (
                str(cohort.get("id", "")),
                max(0, _integer(cohort.get("count"), 0) - 1),
                cohort,
            )
            for cohort in existing
        ]
        available = sum(weight for _, weight, _ in donor_weights)
        cohort_size = min(template.minimum_count, available)
        if cohort_size <= 0:
            continue
        transfers = _largest_remainder(
            cohort_size,
            donor_weights,
            tie_key=f"template:{settlement_id}:{template.id}:{day}",
        )
        for cohort in existing:
            cohort["count"] = (
                _integer(cohort.get("count"), 0)
                - transfers.get(str(cohort.get("id", "")), 0)
            )
        record = _cohort_record(
            settlement_id,
            template,
            cohort_size,
            morale=content.defaults.morale,
            loyalty=content.defaults.loyalty,
        )
        cohorts.append(record)
        existing.append(record)
        created.append(record)
        identities.add(identity)

    return created


def _cohort_record(
    settlement_id: str,
    template: CohortTemplate,
    count: int,
    *,
    morale: int,
    loyalty: int,
) -> dict[str, Any]:
    record = {
        "id": stable_cohort_id(
            settlement_id,
            template.name,
            list(template.tags),
        ),
        "settlement_id": settlement_id,
        "name": template.name,
        "tags": list(template.tags),
        "count": count,
        "morale": morale,
        "loyalty": loyalty,
        "outsider_openness": template.outsider_openness,
        "grievances": [],
        "demands": [],
    }
    if "role" in template.model_fields_set:
        record["role"] = template.role
    if "specialization" in template.model_fields_set:
        record["specialization"] = template.specialization
    return record


def reconcile_settlement_cohorts(
    settlement: dict[str, Any],
    cohorts: list[dict[str, Any]],
    *,
    cohort_records: list[dict[str, Any]] | None = None,
    arrivals: int = 0,
    preferred_tags: tuple[str, ...] = (),
    arrival_key: str = "",
    seed: int = 0,
) -> None:
    settlement_id = str(settlement.get("id", ""))
    records = (
        cohort_records
        if cohort_records is not None
        else _settlement_cohorts(cohorts, settlement_id)
    )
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
        arrival_allocations = _largest_remainder(
            arrival_count,
            [
                (
                    str(cohort.get("id", "")),
                    max(0, _integer(cohort.get("count"), 0)),
                    cohort,
                )
                for cohort in candidates
            ],
            tie_key=f"{seed}:{settlement_id}:migration:{arrival_key}",
        )
        for cohort in candidates:
            cohort["count"] = (
                _integer(cohort.get("count"), 0)
                + arrival_allocations.get(str(cohort.get("id", "")), 0)
            )

    empty_records = [
        cohort
        for cohort in records
        if _integer(cohort.get("count"), 0) <= 0
    ]
    if not empty_records:
        return
    empty_record_ids = {id(cohort) for cohort in empty_records}
    cohorts[:] = [
        cohort
        for cohort in cohorts
        if id(cohort) not in empty_record_ids
    ]
    records[:] = [
        cohort
        for cohort in records
        if id(cohort) not in empty_record_ids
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


def cohort_grievance_summary_line(
    cohorts: Any,
    settlement_id: str,
) -> str | None:
    if not isinstance(cohorts, list):
        return None
    content = load_cohort_dynamics_content()
    labels = {
        kind.id: kind.label
        for kind in content.grievances.kinds
    }
    candidates: list[tuple[int, str, str, int, str]] = []
    for cohort in cohorts:
        if (
            not isinstance(cohort, dict)
            or str(cohort.get("settlement_id", "")) != settlement_id
        ):
            continue
        count = max(0, _integer(cohort.get("count"), 0))
        if count <= 0:
            continue
        grievance_records = cohort.get("grievances", [])
        if not isinstance(grievance_records, list):
            continue
        open_grievances = [
            grievance
            for grievance in grievance_records
            if isinstance(grievance, dict)
            and isinstance(grievance.get("kind"), str)
            and grievance["kind"] in labels
        ]
        if not open_grievances:
            continue
        grievance = sorted(
            open_grievances,
            key=lambda item: (
                -max(1, min(3, _integer(item.get("severity"), 1))),
                str(item["kind"]),
            ),
        )[0]
        cohort_id = str(cohort.get("id", ""))
        cohort_name = " ".join(
            str(cohort.get("name", "Residents")).split()
        )
        severity = max(1, min(3, _integer(grievance.get("severity"), 1)))
        candidates.append((
            -count,
            cohort_id,
            cohort_name,
            severity,
            labels[str(grievance["kind"])],
        ))
    if not candidates:
        return None

    _, _, cohort_name, severity, label = min(candidates)
    text = f"{cohort_name}: {label} (severity {severity})."
    maximum = content.grievances.summary_max_length
    if len(text) > maximum:
        return text[: maximum - 3].rstrip() + "..."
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

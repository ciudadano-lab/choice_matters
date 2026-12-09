from __future__ import annotations

from typing import Any

from cohort_dynamics_content import (
    CohortDynamicsContent,
    MoraleDriver,
    GrievanceKind,
    load_cohort_dynamics_content,
)


def update_cohort_mood(
    cohorts: list[dict[str, Any]],
    metrics: dict[str, int],
    *,
    content: CohortDynamicsContent | None = None,
) -> dict[str, dict[str, int]]:
    dynamics = content or load_cohort_dynamics_content()
    drivers = sorted(dynamics.drivers, key=lambda driver: driver.id)
    targets_by_cohort: dict[str, dict[str, int]] = {}
    for cohort in sorted(cohorts, key=lambda item: str(item.get("id", ""))):
        if cohort.get("count", 1) == 0:
            continue
        cohort_id = cohort.get("id")
        if not isinstance(cohort_id, str) or not cohort_id:
            raise ValueError("Cohort is missing a valid id.")
        driver_targets = cohort_driver_targets(cohort, metrics, dynamics)
        weighted_target = dynamics.base_target * dynamics.base_weight
        total_weight = dynamics.base_weight
        for driver in drivers:
            target = driver_targets.get(driver.id)
            if target is None:
                continue
            weighted_target += target * driver.weight
            total_weight += driver.weight

        target = (weighted_target + total_weight // 2) // total_weight
        current_morale = _move_toward(
            _cohort_stat(cohort, "morale", dynamics.base_target),
            target,
            dynamics.daily_morale_step,
        )
        cohort["morale"] = current_morale
        cohort["loyalty"] = _move_toward(
            _cohort_stat(cohort, "loyalty", dynamics.base_target),
            current_morale,
            dynamics.daily_loyalty_step,
        )
        targets_by_cohort[cohort_id] = driver_targets
    return targets_by_cohort


def cohort_unrest_delta(
    cohorts: list[dict[str, Any]],
    *,
    content: CohortDynamicsContent | None = None,
) -> int:
    dynamics = content or load_cohort_dynamics_content()
    rules = dynamics.unrest_pressure
    population = 0
    weighted_pressure = 0
    weighted_morale = 0
    weighted_loyalty = 0
    grievance_count = 0

    for cohort in sorted(cohorts, key=lambda item: str(item.get("id", ""))):
        count = cohort.get("count", 1)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(
                f"Cohort {cohort.get('id', '<unknown>')!r} has invalid count."
            )
        if count == 0:
            continue
        morale = _cohort_stat(cohort, "morale", dynamics.base_target)
        loyalty = _cohort_stat(cohort, "loyalty", dynamics.base_target)
        grievances = _cohort_list(cohort, "grievances")
        grievance_count += len(grievances)
        pressure = (
            max(0, rules.morale_threshold - morale) * rules.morale_weight
            + max(0, rules.loyalty_threshold - loyalty) * rules.loyalty_weight
            + len(grievances) * rules.grievance_weight
        )
        population += count
        weighted_pressure += count * pressure
        weighted_morale += count * morale
        weighted_loyalty += count * loyalty

    if population == 0:
        return 0

    average_pressure = weighted_pressure // population
    if average_pressure:
        return min(
            rules.weekly_delta_cap,
            average_pressure // rules.pressure_divisor,
        )

    average_morale = weighted_morale // population
    average_loyalty = weighted_loyalty // population
    if (
        grievance_count == 0
        and average_morale >= rules.contented_morale_threshold
        and average_loyalty >= rules.contented_loyalty_threshold
    ):
        return -rules.contented_weekly_relief
    return 0


def cohort_driver_targets(
    cohort: dict[str, Any],
    metrics: dict[str, int],
    content: CohortDynamicsContent,
) -> dict[str, int]:
    tags = cohort.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError(
            f"Cohort {cohort.get('id', '<unknown>')!r} has invalid tags."
        )
    cohort_tags = tuple(tag.casefold() for tag in tags)
    targets: dict[str, int] = {}
    for driver in sorted(content.drivers, key=lambda item: item.id):
        if driver.tags and not any(
            tag in cohort_tags
            for tag in driver.tags
        ):
            continue
        metric_value = metrics.get(driver.metric)
        if isinstance(metric_value, bool) or not isinstance(metric_value, int):
            raise ValueError(
                f"Missing or invalid morale metric {driver.metric!r}."
            )
        targets[driver.id] = _driver_target(driver, metric_value)
    return targets


def update_cohort_grievances(
    cohorts: list[dict[str, Any]],
    driver_targets_by_cohort: dict[str, dict[str, int]],
    *,
    day: int,
    content: CohortDynamicsContent | None = None,
) -> None:
    if isinstance(day, bool) or not isinstance(day, int) or day < 1:
        raise ValueError(f"Invalid cohort dynamics day: {day!r}")
    dynamics = content or load_cohort_dynamics_content()
    rules = dynamics.grievances
    kinds = sorted(rules.kinds, key=lambda kind: kind.id)
    for cohort in sorted(cohorts, key=lambda item: str(item.get("id", ""))):
        if cohort.get("count", 1) == 0:
            continue
        cohort_id = cohort.get("id")
        if not isinstance(cohort_id, str) or not cohort_id:
            raise ValueError("Cohort is missing a valid id.")
        morale = _cohort_stat(cohort, "morale", dynamics.base_target)
        driver_targets = driver_targets_by_cohort.get(cohort_id, {})
        grievances = _cohort_list(cohort, "grievances")
        demands = _cohort_list(cohort, "demands")
        low_days = _counter_map(cohort, "morale_driver_days")
        recovery_days = _counter_map(cohort, "grievance_recovery_days")
        grievances_changed = False
        demands_changed = False

        for kind in kinds:
            grievance = next(
                (
                    item
                    for item in grievances
                    if isinstance(item, dict) and item.get("kind") == kind.id
                ),
                None,
            )
            driver_target = driver_targets.get(kind.driver)
            low_condition = (
                morale < rules.low_morale_threshold
                and driver_target is not None
                and driver_target <= rules.driver_target_trigger_max
            )
            if low_condition:
                streak = _counter_value(low_days.get(kind.id), kind.id)
                low_days[kind.id] = streak + 1
            else:
                low_days.pop(kind.id, None)

            if (
                grievance is None
                and low_condition
                and low_days[kind.id] >= rules.days_before_grievance
                and len(grievances) < rules.max_grievances_per_cohort
            ):
                grievance = {
                    "kind": kind.id,
                    "since_day": day,
                    "severity": 1,
                }
                grievances.append(grievance)
                grievances_changed = True
                if (
                    kind.demand is not None
                    and len(demands) < rules.max_demands_per_cohort
                    and not any(
                        isinstance(demand, dict)
                        and demand.get("kind") == kind.id
                        for demand in demands
                    )
                ):
                    demands.append({
                        "kind": kind.id,
                        "resource": kind.demand.resource,
                        "amount": kind.demand.amount,
                        "since_day": day,
                    })
                    demands_changed = True

            if grievance is None:
                recovery_days.pop(kind.id, None)
                continue

            since_day = _counter_value(
                grievance.get("since_day"),
                f"{kind.id}.since_day",
            )
            duration = max(1, day - since_day + 1)
            severity = 1
            for threshold in rules.severity_thresholds:
                if duration < threshold.days:
                    break
                severity = threshold.severity
            if grievance.get("severity") != severity:
                grievance["severity"] = severity
                grievances_changed = True

            recovered = (
                driver_target is None
                or driver_target >= rules.driver_target_recovery_min
            )
            if recovered:
                recovery_days[kind.id] = (
                    _counter_value(recovery_days.get(kind.id), kind.id) + 1
                )
            else:
                recovery_days.pop(kind.id, None)
            if recovery_days.get(kind.id, 0) >= rules.days_to_resolve:
                grievances.remove(grievance)
                demands[:] = [
                    demand
                    for demand in demands
                    if not (
                        isinstance(demand, dict)
                        and demand.get("kind") == kind.id
                    )
                ]
                recovery_days.pop(kind.id, None)
                low_days.pop(kind.id, None)
                grievances_changed = True
                demands_changed = True

        if grievances_changed:
            cohort["grievances"] = grievances
        if demands_changed:
            cohort["demands"] = demands
        _store_counter_map(cohort, "morale_driver_days", low_days)
        _store_counter_map(cohort, "grievance_recovery_days", recovery_days)


def _cohort_stat(cohort: dict[str, Any], key: str, default: int) -> int:
    value = cohort.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Cohort {cohort.get('id', '<unknown>')!r} has invalid {key}."
        )
    return max(0, min(100, value))


def _cohort_list(cohort: dict[str, Any], key: str) -> list[Any]:
    value = cohort.get(key, [])
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(
            f"Cohort {cohort.get('id', '<unknown>')!r} has invalid {key}."
        )
    return list(value)


def _counter_map(cohort: dict[str, Any], key: str) -> dict[str, Any]:
    value = cohort.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(
            f"Cohort {cohort.get('id', '<unknown>')!r} has invalid {key}."
        )
    return dict(value)


def _counter_value(value: Any, label: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid cohort counter {label!r}: {value!r}")
    return value


def _store_counter_map(
    cohort: dict[str, Any],
    key: str,
    values: dict[str, Any],
) -> None:
    if values:
        cohort[key] = values
    else:
        cohort.pop(key, None)


def _move_toward(current: int, target: int, step: int) -> int:
    distance = abs(target - current)
    change = min(step, distance)
    if target > current:
        return current + change
    return current - change


def _driver_target(driver: MoraleDriver, metric_value: int) -> int:
    if driver.direction == "higher_is_better":
        target = driver.thresholds[0].target
        for threshold in driver.thresholds:
            if metric_value < threshold.value:
                break
            target = threshold.target
        return target

    for threshold in driver.thresholds:
        if metric_value <= threshold.value:
            return threshold.target
    return driver.thresholds[-1].target

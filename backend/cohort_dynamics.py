from __future__ import annotations

from typing import Any

from cohort_dynamics_content import (
    CohortDynamicsContent,
    MoraleDriver,
    load_cohort_dynamics_content,
)


def update_cohort_morale(
    cohorts: list[dict[str, Any]],
    metrics: dict[str, int],
    *,
    content: CohortDynamicsContent | None = None,
) -> None:
    dynamics = content or load_cohort_dynamics_content()
    drivers = sorted(dynamics.drivers, key=lambda driver: driver.id)
    for cohort in sorted(cohorts, key=lambda item: str(item.get("id", ""))):
        if cohort.get("count", 1) == 0:
            continue
        tags = cohort.get("tags", [])
        if not isinstance(tags, list) or not all(
            isinstance(tag, str) for tag in tags
        ):
            raise ValueError(
                f"Cohort {cohort.get('id', '<unknown>')!r} has invalid tags."
            )
        cohort_tags = tuple(tag.casefold() for tag in tags)
        weighted_target = dynamics.base_target * dynamics.base_weight
        total_weight = dynamics.base_weight
        for driver in drivers:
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
            weighted_target += (
                _driver_target(driver, metric_value) * driver.weight
            )
            total_weight += driver.weight

        target = (weighted_target + total_weight // 2) // total_weight
        current_value = cohort.get("morale", dynamics.base_target)
        if isinstance(current_value, bool) or not isinstance(current_value, int):
            raise ValueError(
                f"Cohort {cohort.get('id', '<unknown>')!r} has invalid morale."
            )
        current = max(0, min(100, current_value))
        step = min(dynamics.daily_morale_step, abs(target - current))
        if target > current:
            cohort["morale"] = current + step
        else:
            cohort["morale"] = current - step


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

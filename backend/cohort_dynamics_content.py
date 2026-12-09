from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from cohorts_content import load_cohort_tags_content


CONTENT_PATH = Path(__file__).resolve().parent / "content" / "cohort_dynamics.json"


class CohortDynamicsModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MoraleThreshold(CohortDynamicsModel):
    value: StrictInt = Field(gt=0)
    target: StrictInt = Field(ge=0, le=100)


class GrievanceDemand(CohortDynamicsModel):
    resource: Literal[
        "food",
        "water",
        "building_materials",
        "medical_supplies",
    ] | None
    amount: StrictInt | None = Field(default=None, gt=0)


class GrievanceKind(CohortDynamicsModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)
    driver: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    demand: GrievanceDemand | None = None


class SeverityThreshold(CohortDynamicsModel):
    days: StrictInt = Field(gt=0)
    severity: StrictInt = Field(ge=2, le=3)


class CohortUnrestPressureRules(CohortDynamicsModel):
    morale_threshold: StrictInt = Field(ge=0, le=100)
    loyalty_threshold: StrictInt = Field(ge=0, le=100)
    morale_weight: StrictInt = Field(ge=0)
    loyalty_weight: StrictInt = Field(ge=0)
    grievance_weight: StrictInt = Field(ge=0)
    pressure_divisor: StrictInt = Field(gt=0)
    weekly_delta_cap: StrictInt = Field(gt=0)
    contented_morale_threshold: StrictInt = Field(ge=0, le=100)
    contented_loyalty_threshold: StrictInt = Field(ge=0, le=100)
    contented_weekly_relief: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def validate_pressure_rules(self) -> CohortUnrestPressureRules:
        if not (
            self.morale_weight
            or self.loyalty_weight
            or self.grievance_weight
        ):
            raise ValueError("Cohort unrest pressure needs a non-zero weight.")
        if self.contented_morale_threshold < self.morale_threshold:
            raise ValueError(
                "Contented morale threshold must not be below its pressure threshold."
            )
        if self.contented_loyalty_threshold < self.loyalty_threshold:
            raise ValueError(
                "Contented loyalty threshold must not be below its pressure threshold."
            )
        if self.contented_weekly_relief >= self.weekly_delta_cap:
            raise ValueError(
                "Contented weekly relief must be smaller than the weekly delta cap."
            )
        return self


class GrievanceRules(CohortDynamicsModel):
    low_morale_threshold: StrictInt = Field(ge=0, le=100)
    days_before_grievance: StrictInt = Field(gt=0)
    driver_target_trigger_max: StrictInt = Field(ge=0, le=100)
    driver_target_recovery_min: StrictInt = Field(ge=0, le=100)
    days_to_resolve: StrictInt = Field(gt=0)
    max_grievances_per_cohort: StrictInt = Field(gt=0)
    max_demands_per_cohort: StrictInt = Field(gt=0)
    severity_thresholds: tuple[SeverityThreshold, ...] = ()
    summary_max_length: StrictInt = Field(ge=3)
    kinds: tuple[GrievanceKind, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rules(self) -> GrievanceRules:
        kind_ids = [kind.id for kind in self.kinds]
        if len(kind_ids) != len(set(kind_ids)):
            raise ValueError("Grievance kind ids must be unique.")
        days = [threshold.days for threshold in self.severity_thresholds]
        severities = [
            threshold.severity
            for threshold in self.severity_thresholds
        ]
        if days != sorted(set(days)):
            raise ValueError("Grievance severity days must increase.")
        if severities != sorted(set(severities)):
            raise ValueError("Grievance severity levels must increase.")
        if self.driver_target_recovery_min < self.driver_target_trigger_max:
            raise ValueError(
                "Driver recovery target must not be below its trigger target."
            )
        return self


class MoraleDriver(CohortDynamicsModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    metric: Literal[
        "food_security_days",
        "population_capacity_percent",
        "unrest",
        "medical_supplies",
        "defense",
        "farm_coverage_percent",
        "building_materials",
        "days_since_last_event",
    ]
    tags: tuple[str, ...] = ()
    direction: Literal["higher_is_better", "lower_is_better"]
    weight: StrictInt = Field(gt=0)
    thresholds: tuple[MoraleThreshold, ...] = Field(min_length=1)

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(value.strip().casefold() for value in values)
        if any(not value for value in normalized):
            raise ValueError("Morale driver tags must not be empty.")
        if len(set(normalized)) != len(normalized):
            raise ValueError("Morale driver tags must be unique.")
        return normalized

    @model_validator(mode="after")
    def validate_threshold_order(self) -> MoraleDriver:
        values = [threshold.value for threshold in self.thresholds]
        if values != sorted(set(values)):
            raise ValueError("Morale driver threshold values must increase.")
        targets = [threshold.target for threshold in self.thresholds]
        if self.direction == "higher_is_better":
            if targets != sorted(targets):
                raise ValueError(
                    "Higher-is-better morale targets must not decrease."
                )
        elif targets != sorted(targets, reverse=True):
            raise ValueError(
                "Lower-is-better morale targets must not increase."
            )
        return self


class CohortDynamicsContent(CohortDynamicsModel):
    base_target: StrictInt = Field(ge=0, le=100)
    base_weight: StrictInt = Field(gt=0)
    daily_morale_step: StrictInt = Field(gt=0)
    daily_loyalty_step: StrictInt = Field(gt=0)
    drivers: tuple[MoraleDriver, ...] = Field(min_length=1)
    unrest_pressure: CohortUnrestPressureRules
    grievances: GrievanceRules

    @model_validator(mode="after")
    def validate_ids_and_references(self) -> CohortDynamicsContent:
        ids = [driver.id for driver in self.drivers]
        if len(ids) != len(set(ids)):
            raise ValueError("Morale driver ids must be unique.")
        if self.daily_loyalty_step >= self.daily_morale_step:
            raise ValueError(
                "Daily loyalty step must be slower than daily morale step."
            )
        driver_ids = set(ids)
        unknown_drivers = sorted({
            kind.driver
            for kind in self.grievances.kinds
            if kind.driver not in driver_ids
        })
        if unknown_drivers:
            raise ValueError(
                "Grievance kinds reference unknown morale drivers: "
                f"{', '.join(unknown_drivers)}."
            )
        return self


def _read_json() -> object:
    try:
        return json.loads(CONTENT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Unable to load cohort dynamics content: {exc}"
        ) from exc


def _validate_driver_tags(content: CohortDynamicsContent) -> None:
    known_tags = {
        tag.id
        for tag in load_cohort_tags_content().tags
    }
    for driver in content.drivers:
        unknown_tags = sorted(set(driver.tags) - known_tags)
        if unknown_tags:
            raise ValueError(
                f"Morale driver {driver.id} uses unknown cohort tags: "
                f"{', '.join(unknown_tags)}."
            )


@lru_cache(maxsize=1)
def load_cohort_dynamics_content() -> CohortDynamicsContent:
    try:
        content = CohortDynamicsContent.model_validate(_read_json())
    except ValidationError as exc:
        raise ValueError(f"Invalid cohort_dynamics.json: {exc}") from exc

    _validate_driver_tags(content)
    return content

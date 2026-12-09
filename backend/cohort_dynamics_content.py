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
    drivers: tuple[MoraleDriver, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_driver_ids(self) -> CohortDynamicsContent:
        ids = [driver.id for driver in self.drivers]
        if len(ids) != len(set(ids)):
            raise ValueError("Morale driver ids must be unique.")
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

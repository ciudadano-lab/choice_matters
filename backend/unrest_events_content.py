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
    model_validator,
)

from cohort_dynamics_content import load_cohort_dynamics_content
from cohorts_content import load_cohort_tags_content


CONTENT_PATH = Path(__file__).resolve().parent / "content" / "unrest_events.json"
SettlementResource = Literal[
    "food",
    "water",
    "building_materials",
    "medical_supplies",
]


class UnrestEventModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class UnrestEventTrigger(UnrestEventModel):
    minimum_unrest: StrictInt = Field(ge=0, le=100)
    grievance_kind: str | None = None
    minimum_affected_population_share: float = Field(ge=0.0, le=1.0)
    maximum_population: StrictInt | None = Field(default=None, gt=0)
    required_cohort_tag: str | None = None


class UnrestEventEffects(UnrestEventModel):
    unrest_delta: StrictInt = 0
    morale_delta: StrictInt = 0
    defense_delta: StrictInt = 0
    resource_deltas: dict[SettlementResource, StrictInt] = Field(default_factory=dict)
    emigration_count: StrictInt = Field(default=0, ge=0)
    emigration_percent: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
    emigration_minimum: StrictInt | None = Field(default=None, ge=1)
    emigration_maximum: StrictInt | None = Field(default=None, ge=1)
    affected_cohort_morale_delta: StrictInt = 0
    grievance_severity_delta: StrictInt = 0
    farm_output_multiplier_percent: StrictInt | None = Field(
        default=None,
        ge=1,
        le=100,
    )
    farm_output_duration_days: StrictInt | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_modifier(self) -> UnrestEventEffects:
        if (self.farm_output_multiplier_percent is None) != (
            self.farm_output_duration_days is None
        ):
            raise ValueError(
                "Farm output modifiers require both multiplier and duration."
            )
        has_percentage_emigration = self.emigration_percent is not None
        has_emigration_bounds = (
            self.emigration_minimum is not None
            and self.emigration_maximum is not None
        )
        has_any_emigration_bound = (
            self.emigration_minimum is not None
            or self.emigration_maximum is not None
        )
        if (
            has_percentage_emigration != has_emigration_bounds
            or has_emigration_bounds != has_any_emigration_bound
        ):
            raise ValueError(
                "Percentage emigration requires both minimum and maximum."
            )
        if (
            has_percentage_emigration
            and self.emigration_count != 0
        ):
            raise ValueError(
                "Use either percentage emigration or emigration_count, not both."
            )
        if (
            self.emigration_minimum is not None
            and self.emigration_maximum is not None
            and self.emigration_minimum > self.emigration_maximum
        ):
            raise ValueError(
                "emigration_minimum must not exceed emigration_maximum."
            )
        return self


class UnrestEvent(UnrestEventModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    trigger: UnrestEventTrigger
    base_chance: float = Field(gt=0.0, le=1.0)
    cooldown_days: StrictInt = Field(gt=0)
    effects: UnrestEventEffects


class UnrestEventsContent(UnrestEventModel):
    events: tuple[UnrestEvent, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_event_ids(self) -> UnrestEventsContent:
        ids = [event.id for event in self.events]
        if len(ids) != len(set(ids)):
            raise ValueError("Unrest event ids must be unique.")
        return self


def _read_json() -> object:
    try:
        return json.loads(CONTENT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to load unrest events content: {exc}") from exc


def _validate_references(content: UnrestEventsContent) -> None:
    grievance_ids = {
        kind.id for kind in load_cohort_dynamics_content().grievances.kinds
    }
    known_tags = {
        tag.id for tag in load_cohort_tags_content().tags
    }
    for event in content.events:
        grievance_kind = event.trigger.grievance_kind
        if grievance_kind is not None and grievance_kind not in grievance_ids:
            raise ValueError(
                f"Unrest event {event.id} references unknown grievance "
                f"{grievance_kind!r}."
            )
        cohort_tag = event.trigger.required_cohort_tag
        if cohort_tag is not None and cohort_tag not in known_tags:
            raise ValueError(
                f"Unrest event {event.id} references unknown cohort tag "
                f"{cohort_tag!r}."
            )
        if (
            event.trigger.grievance_kind is None
            and event.trigger.minimum_affected_population_share > 0
        ):
            raise ValueError(
                f"Unrest event {event.id} needs a grievance when requiring "
                "an affected population share."
            )


@lru_cache(maxsize=1)
def load_unrest_events_content() -> UnrestEventsContent:
    try:
        content = UnrestEventsContent.model_validate(_read_json())
    except ValidationError as exc:
        raise ValueError(f"Invalid unrest_events.json: {exc}") from exc
    _validate_references(content)
    return content

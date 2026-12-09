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


CONTENT_DIR = Path(__file__).resolve().parent / "content"


class CohortContentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CohortTagDefinition(CohortContentModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    meaning: str = Field(min_length=1)


class CohortTagsContent(CohortContentModel):
    tags: tuple[CohortTagDefinition, ...]


class CohortDefaults(CohortContentModel):
    morale: StrictInt = Field(ge=0, le=100)
    loyalty: StrictInt = Field(ge=0, le=100)
    outsider_openness: StrictInt = Field(ge=0, le=100)


class CohortTemplate(CohortContentModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(min_length=1)
    role: str = Field(default="", min_length=1)
    specialization: str | None = None
    description: str = ""
    tags: tuple[str, ...] = Field(min_length=1)
    weight: StrictInt = Field(gt=0)
    minimum_count: StrictInt = Field(default=0, ge=0)
    outsider_openness: StrictInt = Field(ge=0, le=100)
    location_types: tuple[str, ...] = ()
    district_roles: tuple[str, ...] = ()
    required_asset_collection: Literal["farms", "herds"] | None = None

    @field_validator("location_types", "district_roles")
    @classmethod
    def normalize_selectors(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(value.strip().casefold() for value in values)

    @field_validator("role")
    @classmethod
    def normalize_role(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Cohort template role must not be empty.")
        return normalized

    @model_validator(mode="after")
    def default_role_to_template_id(self) -> CohortTemplate:
        if not self.role:
            object.__setattr__(self, "role", self.id)
        return self


class CohortAssetPreference(CohortContentModel):
    asset_collection: Literal["farms", "herds"]
    tags: tuple[str, ...] = Field(min_length=1)


class CohortMigrationRules(CohortContentModel):
    asset_preferences: tuple[CohortAssetPreference, ...]
    tie_break: Literal["sha256"]


class CohortProjectionRules(CohortContentModel):
    top_cohorts: StrictInt = Field(gt=0)
    tags_per_cohort: StrictInt = Field(gt=0)
    narration_max_length: StrictInt = Field(ge=3)


class CohortMetric(CohortContentModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    tags: tuple[str, ...] = Field(min_length=1)
    measure: Literal["share", "count", "average_morale"]

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(value.strip().casefold() for value in values)
        if any(not value for value in normalized):
            raise ValueError("Cohort metric tags must not be empty.")
        if len(set(normalized)) != len(normalized):
            raise ValueError("Cohort metric tags must be unique.")
        return normalized


class CohortsContent(CohortContentModel):
    defaults: CohortDefaults
    templates: tuple[CohortTemplate, ...] = Field(min_length=1)
    reevaluate_interval_days: StrictInt = Field(gt=0)
    migration: CohortMigrationRules
    projection: CohortProjectionRules
    metrics: tuple[CohortMetric, ...] = ()


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to load cohort content {path.name}: {exc}") from exc


@lru_cache(maxsize=1)
def _world_selector_values() -> tuple[frozenset[str], frozenset[str]]:
    from world_state import DEFAULT_LOCATION, _generate_districts, _generate_locations

    location_types = {
        str(location.get("type", "")).casefold()
        for location in _generate_locations(0)
        if isinstance(location, dict)
    }
    location_types.add(str(DEFAULT_LOCATION["type"]).casefold())
    district_roles = {
        str(district.get("role", "")).casefold()
        for district in _generate_districts(0)
        if isinstance(district, dict)
    }
    return frozenset(location_types), frozenset(district_roles)


def _validate_templates(templates: tuple[CohortTemplate, ...]) -> None:
    template_ids = [item.id for item in templates]
    if len(set(template_ids)) != len(template_ids):
        raise ValueError("Cohort template ids must be unique.")

    normalized_names = [
        " ".join(template.name.casefold().split())
        for template in templates
    ]
    if len(set(normalized_names)) != len(normalized_names):
        raise ValueError("Cohort template names must be unique.")

    valid_location_types, valid_district_roles = _world_selector_values()
    for template in templates:
        unknown_location_types = sorted(
            set(template.location_types) - valid_location_types
        )
        if unknown_location_types:
            raise ValueError(
                f"Cohort template {template.id} has unknown location types: "
                f"{', '.join(unknown_location_types)}."
            )
        unknown_district_roles = sorted(
            set(template.district_roles) - valid_district_roles
        )
        if unknown_district_roles:
            raise ValueError(
                f"Cohort template {template.id} has unknown district roles: "
                f"{', '.join(unknown_district_roles)}."
            )


def _validate_metrics(
    metrics: tuple[CohortMetric, ...],
    known_tag_ids: frozenset[str],
) -> None:
    metric_ids = [metric.id for metric in metrics]
    if len(set(metric_ids)) != len(metric_ids):
        raise ValueError("Cohort metric ids must be unique.")
    for metric in metrics:
        unknown_tags = sorted(set(metric.tags) - known_tag_ids)
        if unknown_tags:
            raise ValueError(
            f"Cohort metric {metric.id} has unknown tags: "
            f"{', '.join(unknown_tags)}."
            )


@lru_cache(maxsize=1)
def load_cohorts_content() -> CohortsContent:
    known_tag_ids = frozenset(
        tag.id for tag in load_cohort_tags_content().tags
    )
    try:
        content = CohortsContent.model_validate(_read_json(CONTENT_DIR / "cohorts.json"))
    except ValidationError as exc:
        raise ValueError(f"Invalid cohorts.json: {exc}") from exc
    _validate_templates(content.templates)
    _validate_metrics(content.metrics, known_tag_ids)
    return content


@lru_cache(maxsize=1)
def load_cohort_tags_content() -> CohortTagsContent:
    try:
        content = CohortTagsContent.model_validate(
            _read_json(CONTENT_DIR / "cohort_tags.json")
        )
    except ValidationError as exc:
        raise ValueError(f"Invalid cohort_tags.json: {exc}") from exc
    tag_ids = [item.id for item in content.tags]
    if len(set(tag_ids)) != len(tag_ids):
        raise ValueError("Known cohort tag ids must be unique.")
    return content

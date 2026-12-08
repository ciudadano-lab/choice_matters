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


class CohortsContent(CohortContentModel):
    defaults: CohortDefaults
    templates: tuple[CohortTemplate, ...] = Field(min_length=1)
    reevaluate_interval_days: StrictInt = Field(gt=0)
    migration: CohortMigrationRules
    projection: CohortProjectionRules


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to load cohort content {path.name}: {exc}") from exc


@lru_cache(maxsize=1)
def load_cohorts_content() -> CohortsContent:
    load_cohort_tags_content()
    try:
        content = CohortsContent.model_validate(_read_json(CONTENT_DIR / "cohorts.json"))
    except ValidationError as exc:
        raise ValueError(f"Invalid cohorts.json: {exc}") from exc
    template_ids = [item.id for item in content.templates]
    if len(set(template_ids)) != len(template_ids):
        raise ValueError("Cohort template ids must be unique.")
    identities = [
        (
            " ".join(template.name.casefold().split()),
            tuple(sorted(tag.casefold() for tag in template.tags)),
        )
        for template in content.templates
    ]
    if len(set(identities)) != len(identities):
        raise ValueError("Cohort template names and tags must define unique identities.")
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

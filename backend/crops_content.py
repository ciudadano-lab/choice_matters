from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from calendar_data import load_calendar


CONTENT_PATH = Path(__file__).resolve().parent / "content" / "crops.json"


class StrictCropModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EnvironmentRange(StrictCropModel):
    minimum: float = Field(ge=0.0, le=1.0)
    maximum: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_range(self) -> EnvironmentRange:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self


class CropEnvironment(StrictCropModel):
    soil: EnvironmentRange
    water_access: EnvironmentRange
    cold: EnvironmentRange
    seasons: tuple[str, ...] = Field(min_length=1)

    @field_validator("seasons")
    @classmethod
    def unique_seasons(cls, seasons: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(seasons)) != len(seasons):
            raise ValueError("crop seasons must be unique")
        return seasons


class CropYieldFactor(StrictCropModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    source: Literal["size", "quality", "season", "environment_fit"]
    multiplier: float = Field(ge=0.0, allow_inf_nan=False)


class CropDefinition(StrictCropModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(min_length=1)
    allowed_environment: CropEnvironment
    base_yield_per_size: float = Field(gt=0.0, allow_inf_nan=False)
    base_quality: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    daily_failure_chance: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    season_yield_multipliers: dict[str, float]
    yield_factors: tuple[CropYieldFactor, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_season_yields(self) -> CropDefinition:
        known_seasons = {season.id for season in load_calendar().seasons}
        if not set(self.allowed_environment.seasons).issubset(known_seasons):
            raise ValueError("crop references an unknown calendar season")
        if not set(self.season_yield_multipliers).issubset(known_seasons):
            raise ValueError("crop yield multipliers reference an unknown season")
        if any(
            season not in self.season_yield_multipliers
            for season in self.allowed_environment.seasons
        ):
            raise ValueError(
                "every allowed crop season must have a yield multiplier"
            )
        if any(
            not 0.0 <= multiplier or multiplier > 2.0
            for multiplier in self.season_yield_multipliers.values()
        ):
            raise ValueError("season yield multipliers must be between 0 and 2")
        factor_ids = [factor.id for factor in self.yield_factors]
        if len(set(factor_ids)) != len(factor_ids):
            raise ValueError("crop yield factor ids must be unique")
        return self


class FarmRules(StrictCropModel):
    size_levels: dict[str, StrictInt]
    minimum_size: StrictInt = Field(gt=0)
    maximum_quality: float = Field(gt=0.0, le=1.0)
    minimum_environment_fit: float = Field(ge=0.0, le=1.0)
    fallback_quality_bonus: float = Field(ge=0.0, le=1.0)
    countermeasure_quality_bonus: float = Field(ge=0.0, le=1.0)
    maximum_countermeasure_bonus: float = Field(ge=0.0, le=1.0)
    planned_tools_quality_bonus: float = Field(ge=0.0, le=1.0)
    planned_tool_terms: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_sizes(self) -> FarmRules:
        values = list(self.size_levels.values())
        if not values or min(values) < self.minimum_size:
            raise ValueError("farm size levels must meet the minimum size")
        if len(set(values)) != len(values):
            raise ValueError("farm size levels must be unique")
        if any(not label.strip() for label in self.size_levels):
            raise ValueError("farm size labels must be non-empty")
        if self.maximum_countermeasure_bonus < self.countermeasure_quality_bonus:
            raise ValueError(
                "maximum countermeasure bonus must cover at least one countermeasure"
            )
        return self

    @property
    def maximum_size(self) -> int:
        return max(self.size_levels.values())


class CropsContent(StrictCropModel):
    farms: FarmRules
    crops: tuple[CropDefinition, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_crops(self) -> CropsContent:
        ids = [crop.id for crop in self.crops]
        if len(set(ids)) != len(ids):
            raise ValueError("crop ids must be unique")
        return self

    def crop_by_id(self, crop_id: str) -> CropDefinition | None:
        key = crop_id.strip().casefold()
        return next((crop for crop in self.crops if crop.id.casefold() == key), None)

    def crop_by_name(self, name: str) -> CropDefinition | None:
        key = " ".join(name.casefold().split())
        return next(
            (
                crop for crop in self.crops
                if " ".join(crop.name.casefold().split()) == key
            ),
            None,
        )


@lru_cache(maxsize=1)
def load_crops_content() -> CropsContent:
    try:
        with CONTENT_PATH.open("r", encoding="utf-8") as handle:
            payload: Any = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{CONTENT_PATH}: invalid JSON: {exc}") from exc
    try:
        return CropsContent.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"{CONTENT_PATH}: invalid crops content: {exc}") from exc

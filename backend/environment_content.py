from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)


CONTENT_PATH = Path(__file__).resolve().parent / "content" / "environment.json"
ENVIRONMENT_STATS = ("soil", "water_access", "cold", "contamination")


class StrictEnvironmentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NumberRange(StrictEnvironmentModel):
    minimum: float = Field(ge=0.0, le=1.0)
    maximum: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_range(self) -> NumberRange:
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self


class DistrictProfileRanges(StrictEnvironmentModel):
    soil: NumberRange
    water_access: NumberRange
    cold: NumberRange
    contamination: NumberRange


class LocationTypeModifier(StrictEnvironmentModel):
    soil: float = Field(default=0.0, ge=-1.0, le=1.0)
    water_access: float = Field(default=0.0, ge=-1.0, le=1.0)
    cold: float = Field(default=0.0, ge=-1.0, le=1.0)
    contamination: float = Field(default=0.0, ge=-1.0, le=1.0)


class RiverDistanceOverride(StrictEnvironmentModel):
    maximum_distance_cells: StrictInt = Field(ge=0)
    water_access_delta: float = Field(ge=0.0, le=1.0)
    soil_delta: float = Field(default=0.0, ge=0.0, le=1.0)


class RiverGenerationRules(StrictEnvironmentModel):
    width: float = Field(gt=0.0)
    cell_jitter: float = Field(ge=0.0, lt=0.5)
    route_jitter: float = Field(ge=0.0)
    diagonal_step_cost: float = Field(gt=1.0)
    straight_run_threshold: StrictInt = Field(gt=0)
    straight_run_penalty: float = Field(ge=0.0)
    road_crossing_cost: float = Field(gt=0.0)
    required_location_types: tuple[str, ...] = Field(min_length=1)
    optional_location_types: tuple[str, ...] = ()
    tributary_enabled: StrictBool
    tributary_chance: float = Field(ge=0.0, le=1.0)
    tributary_min_length: StrictInt = Field(gt=0)
    tributary_max_length: StrictInt = Field(gt=0)

    @field_validator("required_location_types", "optional_location_types")
    @classmethod
    def normalize_location_types(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(value.strip().casefold() for value in values)
        if any(not value for value in normalized):
            raise ValueError("location types must be non-empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("location types must be unique")
        return normalized

    @model_validator(mode="after")
    def validate_tributary_length(self) -> RiverGenerationRules:
        if self.tributary_min_length > self.tributary_max_length:
            raise ValueError("tributary_min_length must not exceed tributary_max_length")
        if set(self.required_location_types) & set(self.optional_location_types):
            raise ValueError("required and optional location types must be distinct")
        return self


class EnvironmentContent(StrictEnvironmentModel):
    district_profiles: dict[str, DistrictProfileRanges]
    location_type_modifiers: dict[str, LocationTypeModifier]
    river_distance_overrides: tuple[RiverDistanceOverride, ...]
    river: RiverGenerationRules

    @field_validator("location_type_modifiers", mode="before")
    @classmethod
    def normalize_modifier_types(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        return {str(key).strip().casefold(): value for key, value in values.items()}

    @model_validator(mode="after")
    def validate_content(self) -> EnvironmentContent:
        if "default" not in self.district_profiles:
            raise ValueError("district_profiles must include a default profile")
        distances = [
            item.maximum_distance_cells
            for item in self.river_distance_overrides
        ]
        if distances != sorted(distances) or len(set(distances)) != len(distances):
            raise ValueError("river distance overrides must have unique ascending limits")
        return self


@lru_cache(maxsize=1)
def load_environment_content() -> EnvironmentContent:
    try:
        with CONTENT_PATH.open("r", encoding="utf-8") as handle:
            payload: Any = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{CONTENT_PATH}: invalid JSON: {exc}") from exc
    try:
        return EnvironmentContent.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(
            f"{CONTENT_PATH}: invalid environment content: {exc}"
        ) from exc

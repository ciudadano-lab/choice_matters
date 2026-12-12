from __future__ import annotations

import json
import math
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


CONTENT_PATH = Path(__file__).resolve().parent / "content" / "territory.json"


class TerritoryTier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier: StrictInt = Field(gt=0)
    home_radius: float = Field(ge=0, allow_inf_nan=False)
    influence_base: float = Field(ge=0, allow_inf_nan=False)
    influence_per_strength: float = Field(ge=0, allow_inf_nan=False)
    influence_cap: float = Field(gt=0, allow_inf_nan=False)
    max_weekly_growth: float = Field(ge=0, allow_inf_nan=False)
    max_weekly_shrink: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_radii(self) -> TerritoryTier:
        if self.influence_base > self.influence_cap:
            raise ValueError("influence_base must not exceed influence_cap")
        if self.home_radius > self.influence_base:
            raise ValueError("home_radius must not exceed influence_base")
        return self


class MilitaryStrengthRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    security_tag: str = Field(min_length=1)
    weighted_people_per_strength: float = Field(gt=0, allow_inf_nan=False)
    strength_cap: StrictInt = Field(ge=0)
    default_role_weight: float = Field(ge=0, allow_inf_nan=False)
    default_specialization_weight: float = Field(ge=0, allow_inf_nan=False)
    role_weights: dict[str, float]
    specialization_weights: dict[str, float]

    @model_validator(mode="after")
    def validate_weights(self) -> MilitaryStrengthRules:
        for weight_map in (self.role_weights, self.specialization_weights):
            for name, weight in weight_map.items():
                if not name.strip() or not math.isfinite(weight) or weight < 0:
                    raise ValueError(
                        "Military strength weight names must be non-empty and "
                        "weights must be finite and non-negative."
                    )
        return self


class TerritoryContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    radius_unit: Literal["cell"]
    military_strength: MilitaryStrengthRules
    tiers: tuple[TerritoryTier, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_tiers(self) -> TerritoryContent:
        tier_numbers = [rule.tier for rule in self.tiers]
        if tier_numbers != list(range(1, len(tier_numbers) + 1)):
            raise ValueError("Territory tiers must be unique and contiguous from 1.")
        return self


@lru_cache(maxsize=1)
def load_territory_content() -> TerritoryContent:
    try:
        raw = json.loads(CONTENT_PATH.read_text(encoding="utf-8"))
        return TerritoryContent.model_validate(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read territory.json: {exc}") from exc
    except ValidationError as exc:
        raise ValueError(f"Invalid territory.json: {exc}") from exc

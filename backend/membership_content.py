from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, model_validator


CONTENT_DIR = Path(__file__).resolve().parent / "content"


class MembershipContentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MembershipOffering(MembershipContentModel):
    resource: Literal["food", "water", "building_materials", "medical_supplies"]
    amount: StrictInt = Field(gt=0)


class SettlementPressureRules(MembershipContentModel):
    food_shortage_days: StrictInt = Field(ge=0)
    food_comfortable_days: StrictInt = Field(gt=0)
    population_comfortable_ratio: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    population_overcrowded_ratio: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    unrest_comfortable: StrictInt = Field(ge=0, le=100)
    unrest_severe: StrictInt = Field(ge=0, le=100)
    food_weight: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    population_weight: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    unrest_weight: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_pressure_ranges(self) -> SettlementPressureRules:
        if self.food_comfortable_days <= self.food_shortage_days:
            raise ValueError(
                "food_comfortable_days must exceed food_shortage_days"
            )
        if (
            self.population_overcrowded_ratio
            <= self.population_comfortable_ratio
        ):
            raise ValueError(
                "population_overcrowded_ratio must exceed "
                "population_comfortable_ratio"
            )
        if self.unrest_severe <= self.unrest_comfortable:
            raise ValueError("unrest_severe must exceed unrest_comfortable")
        if not math.isclose(
            self.food_weight + self.population_weight + self.unrest_weight,
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError("settlement pressure weights must sum to 1")
        return self


class MembershipContent(MembershipContentModel):
    max_memberships: StrictInt = Field(gt=0)
    join_cooldown_days: StrictInt = Field(ge=0)
    standing_min: StrictInt
    standing_max: StrictInt
    neutral_standing: StrictInt
    founder_standing: StrictInt = Field(ge=0, le=100)
    joiner_standing: StrictInt = Field(ge=0, le=100)
    rejected_attention_delta: StrictInt = Field(ge=0)
    attention_cap: StrictInt = Field(gt=0)
    offerings: dict[str, MembershipOffering]
    settlement_pressure: SettlementPressureRules

    @model_validator(mode="after")
    def validate_values(self) -> MembershipContent:
        if self.standing_min != 0 or self.standing_max != 100:
            raise ValueError("standing must use the confirmed 0-100 scale")
        if not self.standing_min <= self.neutral_standing <= self.standing_max:
            raise ValueError("neutral_standing must be within the standing scale")
        if self.founder_standing <= self.joiner_standing:
            raise ValueError("founder_standing must be greater than joiner_standing")
        normalized_items = [" ".join(item.casefold().split()) for item in self.offerings]
        if any(not item for item in normalized_items):
            raise ValueError("offering item names must be non-empty")
        if len(set(normalized_items)) != len(normalized_items):
            raise ValueError("offering item names must be unique case-insensitively")
        if self.rejected_attention_delta > self.attention_cap:
            raise ValueError("rejected_attention_delta must not exceed attention_cap")
        return self


@lru_cache(maxsize=1)
def load_membership_content() -> MembershipContent:
    path = CONTENT_DIR / "membership.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to load membership content: {exc}") from exc
    try:
        return MembershipContent.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid membership.json: {exc}") from exc

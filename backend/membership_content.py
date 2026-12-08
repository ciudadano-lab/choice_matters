from __future__ import annotations

import json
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

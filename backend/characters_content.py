from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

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

from cohorts_content import load_cohort_tags_content
from world_content import load_world_content


CONTENT_PATH = Path(__file__).resolve().parent / "content" / "characters.json"
_SNAKE_CASE = r"^[a-z][a-z0-9_]*$"


class CharacterContentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CharacterTrait(CharacterContentModel):
    id: str = Field(pattern=_SNAKE_CASE)
    meaning: str = Field(min_length=1)
    outsider_openness_delta: StrictInt = 0


class CharacterRole(CharacterContentModel):
    id: str = Field(pattern=_SNAKE_CASE)
    label: str = Field(min_length=1)
    cohort_tags: tuple[str, ...] = ()
    requires_cohort: StrictBool
    max_active_per_settlement: StrictInt = Field(gt=0)
    trait_groups: tuple[str, ...] = Field(min_length=2, max_length=3)

    @field_validator("cohort_tags")
    @classmethod
    def normalize_cohort_tags(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(value.strip().casefold() for value in values)
        if any(not value for value in normalized):
            raise ValueError("Character role cohort tags must not be empty.")
        if len(set(normalized)) != len(normalized):
            raise ValueError("Character role cohort tags must be unique.")
        return normalized

    @field_validator("trait_groups")
    @classmethod
    def normalize_trait_groups(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(value.strip().casefold() for value in values)
        if any(not value for value in normalized):
            raise ValueError("Character role trait groups must not be empty.")
        if len(set(normalized)) != len(normalized):
            raise ValueError("Character role trait groups must be unique.")
        return normalized


class CharacterNamePools(CharacterContentModel):
    minimum_pool_size: StrictInt = Field(gt=0)
    given_names: tuple[str, ...] = Field(min_length=1)
    family_names: tuple[str, ...] = Field(min_length=1)

    @field_validator("given_names", "family_names")
    @classmethod
    def validate_names(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(" ".join(value.casefold().split()) for value in values)
        if any(not value for value in normalized):
            raise ValueError("Character names must not be empty.")
        if len(set(normalized)) != len(normalized):
            raise ValueError("Character name pools must contain unique names.")
        return values

    @model_validator(mode="after")
    def validate_pool_sizes(self) -> CharacterNamePools:
        if (
            len(self.given_names) < self.minimum_pool_size
            or len(self.family_names) < self.minimum_pool_size
        ):
            raise ValueError(
                "Each character name pool must meet minimum_pool_size."
            )
        return self


class CharacterCaps(CharacterContentModel):
    max_active_per_settlement_by_tier: dict[str, StrictInt]
    max_active_total: StrictInt = Field(gt=0)

    @field_validator("max_active_per_settlement_by_tier")
    @classmethod
    def validate_tier_caps(
        cls,
        values: dict[str, StrictInt],
    ) -> dict[str, StrictInt]:
        if not values:
            raise ValueError("Character settlement tier caps must not be empty.")
        if any(not key.isdecimal() for key in values):
            raise ValueError("Character settlement tier keys must be positive integers.")
        if any(int(key) <= 0 for key in values):
            raise ValueError("Character settlement tier keys must be positive.")
        if any(value <= 0 for value in values.values()):
            raise ValueError("Character caps must be positive.")
        return values


class CharacterProjection(CharacterContentModel):
    max_characters_per_settlement: StrictInt = Field(gt=0)
    narration_max_length: StrictInt = Field(gt=0)


class CharactersContent(CharacterContentModel):
    roles: tuple[CharacterRole, ...] = Field(min_length=1)
    role_references: dict[str, str]
    name_pools: CharacterNamePools
    trait_pools: dict[str, tuple[CharacterTrait, ...]]
    caps: CharacterCaps
    projection: CharacterProjection

    @field_validator("role_references")
    @classmethod
    def validate_role_reference_names(
        cls,
        values: dict[str, str],
    ) -> dict[str, str]:
        if not values or any(
            not re.fullmatch(_SNAKE_CASE, key) or not value.strip()
            for key, value in values.items()
        ):
            raise ValueError("Character role references must be named and non-empty.")
        return values

    @field_validator("trait_pools")
    @classmethod
    def validate_trait_pools(
        cls,
        values: dict[str, tuple[CharacterTrait, ...]],
    ) -> dict[str, tuple[CharacterTrait, ...]]:
        if not values:
            raise ValueError("Character trait pools must not be empty.")
        for group, traits in values.items():
            if not re.fullmatch(_SNAKE_CASE, group) or not traits:
                raise ValueError("Character trait groups and pools must not be empty.")
            trait_ids = [trait.id for trait in traits]
            if len(set(trait_ids)) != len(trait_ids):
                raise ValueError(
                    f"Character trait ids must be unique in group {group!r}."
                )
        return values

    @model_validator(mode="after")
    def validate_role_definitions(self) -> CharactersContent:
        _validate_role_definitions(
            self.roles,
            frozenset(self.trait_pools),
            frozenset(
                tag.id for tag in load_cohort_tags_content().tags
            ),
        )
        _validate_role_references(
            tuple(self.role_references.values()),
            self.roles,
        )
        expected_tiers = {
            str(rule.tier)
            for rule in load_world_content().settlements.tiers
        }
        actual_tiers = set(self.caps.max_active_per_settlement_by_tier)
        if actual_tiers != expected_tiers:
            raise ValueError(
                "Character settlement tier caps must cover exactly the "
                "configured settlement tiers."
            )
        return self


def _validate_role_references(
    references: tuple[str, ...],
    roles: tuple[CharacterRole, ...],
) -> None:
    known_roles = {role.id for role in roles}
    unknown_roles = sorted(set(references) - known_roles)
    if unknown_roles:
        raise ValueError(
            "Unknown character role references: " + ", ".join(unknown_roles)
        )


def _validate_role_definitions(
    roles: tuple[CharacterRole, ...],
    trait_groups: frozenset[str],
    known_cohort_tags: frozenset[str],
) -> None:
    role_ids = [role.id for role in roles]
    if len(set(role_ids)) != len(role_ids):
        raise ValueError("Character role ids must be unique.")

    for role in roles:
        unknown_groups = sorted(set(role.trait_groups) - trait_groups)
        if unknown_groups:
            raise ValueError(
                f"Character role {role.id} references unknown trait groups: "
                f"{', '.join(unknown_groups)}."
            )
        unknown_tags = sorted(set(role.cohort_tags) - known_cohort_tags)
        if unknown_tags:
            raise ValueError(
                f"Character role {role.id} references unknown cohort tags: "
                f"{', '.join(unknown_tags)}."
            )


def _read_json() -> object:
    try:
        return json.loads(CONTENT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to load character content: {exc}") from exc


@lru_cache(maxsize=1)
def load_characters_content() -> CharactersContent:
    try:
        return CharactersContent.model_validate(_read_json())
    except ValidationError as exc:
        raise ValueError(f"Invalid characters.json: {exc}") from exc

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from characters_content import (
    CharacterCaps,
    CharacterNamePools,
    CharactersContent,
    _validate_role_definitions,
    _validate_role_references,
    load_characters_content,
)
from cohorts_content import load_cohort_tags_content


CONTENT_PATH = (
    Path(__file__).resolve().parents[1]
    / "content"
    / "characters.json"
)


def _raw_content():
    return json.loads(CONTENT_PATH.read_text(encoding="utf-8"))


def test_character_content_has_sufficient_name_pools_and_trait_groups():
    content = load_characters_content()

    assert len(content.name_pools.given_names) >= 80
    assert len(content.name_pools.family_names) >= 80
    assert {
        "temperament",
        "outlook",
        "skill_leaning",
    } <= set(content.trait_pools)
    assert {
        trait.id for traits in content.trait_pools.values() for trait in traits
    } >= {
        "calm",
        "hot_headed",
        "cautious",
        "trusting",
        "suspicious",
        "pragmatic",
        "resourceful",
        "stubborn",
        "charismatic",
    }
    assert {
        role.id for role in content.roles
    } >= {"leader", "representative", "foreman", "gatekeeper"}
    assert content.caps.max_active_per_settlement_by_tier == {
        "1": 3,
        "2": 5,
        "3": 8,
        "4": 12,
    }


def test_duplicate_character_role_ids_are_rejected():
    content = load_characters_content()
    duplicated_roles = (*content.roles, content.roles[0])

    with pytest.raises(ValueError, match="role ids must be unique"):
        _validate_role_definitions(
            duplicated_roles,
            frozenset(content.trait_pools),
            frozenset(tag.id for tag in load_cohort_tags_content().tags),
        )


def test_unknown_trait_group_and_role_reference_are_rejected():
    content = load_characters_content()
    invalid_role = content.roles[0].model_copy(
        update={"trait_groups": ("temperament", "unknown_group")}
    )

    with pytest.raises(ValueError, match="unknown trait groups: unknown_group"):
        _validate_role_definitions(
            (invalid_role,),
            frozenset(content.trait_pools),
            frozenset(tag.id for tag in load_cohort_tags_content().tags),
        )
    with pytest.raises(ValueError, match="Unknown character role references"):
        _validate_role_references(("unknown_role",), content.roles)

    raw = _raw_content()
    raw["role_references"]["join_gatekeeper"] = "unknown_role"
    with pytest.raises(ValidationError, match="Unknown character role references"):
        CharactersContent.model_validate(raw)

@pytest.mark.parametrize(
    "caps",
    [
        {"max_active_per_settlement_by_tier": {"1": 0}, "max_active_total": 1},
        {"max_active_per_settlement_by_tier": {"1": 1}, "max_active_total": 0},
    ],
)
def test_non_positive_character_caps_are_rejected(caps):
    with pytest.raises(ValidationError):
        CharacterCaps.model_validate(caps)


def test_too_small_character_name_pools_are_rejected():
    with pytest.raises(ValidationError):
        CharacterNamePools.model_validate({
            "minimum_pool_size": 80,
            "given_names": [f"Given {index}" for index in range(79)],
            "family_names": [f"Family {index}" for index in range(80)],
        })


def test_character_content_rejects_duplicate_role_ids_in_json():
    raw = _raw_content()
    raw["roles"].append(raw["roles"][0])

    with pytest.raises(ValidationError, match="Character role ids must be unique"):
        CharactersContent.model_validate(raw)

from __future__ import annotations

import hashlib
import json
from typing import Any

from characters_content import CharacterRole, load_characters_content
from cohorts_content import load_cohorts_content
from world_state import settlement_tier


def _value(world: Any, key: str, default: Any) -> Any:
    if isinstance(world, dict):
        return world.get(key, default)
    return getattr(world, key, default)


def _role(role_id: str) -> CharacterRole | None:
    return next(
        (role for role in load_characters_content().roles if role.id == role_id),
        None,
    )


def role_label(role_id: str) -> str:
    role = _role(role_id)
    return role.label if role is not None else role_id.replace("_", " ").title()


def role_reference(reference: str) -> str:
    return load_characters_content().role_references[reference]


def get_settlement_leader(
    world: Any,
    settlement: dict[str, Any],
) -> dict[str, Any] | None:
    settlement_id = settlement.get("id")
    if not isinstance(settlement_id, str):
        return None
    leader_role = role_reference("settlement_leader")
    characters = _value(world, "characters", [])
    if not isinstance(characters, list):
        return None
    leaders = sorted(
        (
            character
            for character in characters
            if isinstance(character, dict)
            and character.get("settlement_id") == settlement_id
            and character.get("role") == leader_role
            and character.get("status") == "active"
        ),
        key=lambda character: str(character.get("id", "")),
    )
    return leaders[0] if leaders else None


def _settlement_id(settlement: dict[str, Any]) -> str:
    settlement_id = settlement.get("id")
    if not isinstance(settlement_id, str) or not settlement_id:
        raise ValueError("A character requires a settlement with a valid id.")
    return settlement_id


def _cohort_tags_match(role: CharacterRole, cohort: dict[str, Any]) -> bool:
    if not role.cohort_tags:
        return True
    tags = cohort.get("tags", [])
    return isinstance(tags, list) and any(
        isinstance(tag, str) and tag.casefold() in role.cohort_tags
        for tag in tags
    )


def _nonnegative_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _cohort_records(
    world: Any,
    settlement_id: str,
) -> list[dict[str, Any]]:
    cohorts = _value(world, "cohorts", [])
    if not isinstance(cohorts, list):
        return []
    return sorted(
        (
            cohort
            for cohort in cohorts
            if isinstance(cohort, dict)
            and str(cohort.get("settlement_id", "")) == settlement_id
            and _nonnegative_int(cohort.get("count")) > 0
        ),
        key=lambda cohort: str(cohort.get("id", "")),
    )


def _stable_character_id(
    seed: int,
    settlement_id: str,
    role_id: str,
    ordinal: int,
) -> str:
    identity = json.dumps(
        [seed, settlement_id, role_id, ordinal],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return f"character_{digest[:24]}"


def _name_candidate(character_id: str, attempt: int) -> str:
    content = load_characters_content()
    digest = hashlib.sha256(
        f"{character_id}:{attempt}".encode("utf-8")
    ).digest()
    given_index = int.from_bytes(digest[:8], "big") % len(
        content.name_pools.given_names
    )
    family_index = int.from_bytes(digest[8:16], "big") % len(
        content.name_pools.family_names
    )
    return (
        f"{content.name_pools.given_names[given_index]} "
        f"{content.name_pools.family_names[family_index]}"
    )


def _trait_values(character_id: str, role: CharacterRole) -> tuple[list[str], int]:
    content = load_characters_content()
    traits: list[str] = []
    openness_delta = 0
    for group in role.trait_groups:
        pool = content.trait_pools[group]
        digest = hashlib.sha256(
            f"{character_id}:{group}".encode("utf-8")
        ).digest()
        selected = pool[int.from_bytes(digest[:8], "big") % len(pool)]
        traits.append(selected.id)
        openness_delta += selected.outsider_openness_delta
    return traits, openness_delta


def _base_openness(
    world: Any,
    settlement_id: str,
    cohort: dict[str, Any] | None,
) -> int:
    if cohort is not None:
        value = cohort.get("outsider_openness")
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 100:
            return value

    cohorts = _cohort_records(world, settlement_id)
    weighted = [
        (
            _nonnegative_int(item.get("count")),
            item.get("outsider_openness"),
        )
        for item in cohorts
        if isinstance(item.get("outsider_openness"), int)
        and not isinstance(item.get("outsider_openness"), bool)
        and 0 <= item["outsider_openness"] <= 100
    ]
    total = sum(count for count, _ in weighted)
    if total:
        return round(sum(count * openness for count, openness in weighted) / total)
    return load_cohorts_content().defaults.outsider_openness


def ensure_character(
    world: Any,
    settlement: dict[str, Any],
    role: str,
    cohort: dict[str, Any] | None = None,
    *,
    day: int,
) -> dict[str, Any] | None:
    """Return or create the deterministic active character for a settlement need."""
    content = load_characters_content()
    character_role = _role(role)
    if character_role is None:
        raise ValueError(f"Unknown character role: {role!r}")
    if isinstance(day, bool) or not isinstance(day, int) or day < 1:
        raise ValueError(f"Invalid character creation day: {day!r}")

    settlement_id = _settlement_id(settlement)
    cohort_was_supplied = cohort is not None
    if settlement.get("status") == "abandoned":
        update_character_lifecycle(world, settlement, day=day)
        return None

    characters = _value(world, "characters", None)
    if characters is None:
        characters = []
        if isinstance(world, dict):
            world["characters"] = characters
        else:
            world.characters = characters
    if not isinstance(characters, list):
        raise ValueError("World characters must be a list.")

    cohorts = _cohort_records(world, settlement_id)
    if cohort is not None:
        cohort_id = cohort.get("id")
        if (
            not isinstance(cohort_id, str)
            or cohort not in cohorts
            or not _cohort_tags_match(character_role, cohort)
        ):
            return None
    elif character_role.requires_cohort:
        candidates = [
            item for item in cohorts if _cohort_tags_match(character_role, item)
        ]
        if not candidates:
            return None
        cohort = candidates[0]
        cohort_id = str(cohort.get("id", ""))
    else:
        cohort_id = None

    settlement_characters: list[dict[str, Any]] = []
    active_total = 0
    active_role_total = 0
    active_names: set[str] = set()
    next_ordinal = 1
    for character in characters:
        if not isinstance(character, dict):
            continue
        if character.get("status") == "active":
            active_total += 1
            name = character.get("name")
            if isinstance(name, str):
                active_names.add(name.casefold())
        if str(character.get("settlement_id", "")) != settlement_id:
            continue
        settlement_characters.append(character)
        if (
            character.get("status") == "active"
            and character.get("role") == role
        ):
            active_role_total += 1
            if not cohort_was_supplied:
                return character
            if character.get("cohort_id") == cohort_id:
                return character
        if character.get("role") == role:
            ordinal = character.get("ordinal")
            if isinstance(ordinal, int) and not isinstance(ordinal, bool):
                next_ordinal = max(next_ordinal, ordinal + 1)

    settlement_cap = content.caps.max_active_per_settlement_by_tier.get(
        str(settlement.get("tier", settlement_tier(
            _nonnegative_int(settlement.get("population")),
        ))),
        max(content.caps.max_active_per_settlement_by_tier.values()),
    )
    if (
        active_role_total >= character_role.max_active_per_settlement
        or sum(
            1
            for item in settlement_characters
            if item.get("status") == "active"
        ) >= settlement_cap
        or active_total >= content.caps.max_active_total
    ):
        return None

    seed = _nonnegative_int(_value(world, "seed", 7), 7)
    character_id = _stable_character_id(
        seed,
        settlement_id,
        role,
        next_ordinal,
    )
    name_attempt = 0
    name = _name_candidate(character_id, name_attempt)
    while name.casefold() in active_names:
        name_attempt += 1
        name = _name_candidate(character_id, name_attempt)

    traits, openness_delta = _trait_values(character_id, character_role)
    base_openness = _base_openness(world, settlement_id, cohort)
    character = {
        "id": character_id,
        "name": name,
        "settlement_id": settlement_id,
        "cohort_id": cohort_id,
        "role": role,
        "tags": (
            [
                tag for tag in cohort.get("tags", [])
                if isinstance(tag, str)
            ]
            if cohort is not None and isinstance(cohort.get("tags", []), list)
            else []
        ),
        "traits": traits,
        "outsider_openness": max(0, min(100, base_openness + openness_delta)),
        "status": "active",
        "created_day": day,
        "departed_day": None,
        "ordinal": next_ordinal,
    }
    characters.append(character)
    return character


def update_character_lifecycle(
    world: Any,
    settlement: dict[str, Any],
    *,
    day: int,
) -> None:
    characters = _value(world, "characters", [])
    if not isinstance(characters, list):
        raise ValueError("World characters must be a list.")
    settlement_id = _settlement_id(settlement)
    cohorts_by_id = {
        str(cohort.get("id")): cohort
        for cohort in _cohort_records(world, settlement_id)
        if cohort.get("id") is not None
    }
    abandoned = settlement.get("status") == "abandoned"
    for character in sorted(
        (
            item
            for item in characters
            if isinstance(item, dict)
            and str(item.get("settlement_id", "")) == settlement_id
            and item.get("status") == "active"
        ),
        key=lambda item: str(item.get("id", "")),
    ):
        should_depart = abandoned
        if character.get("role") == role_reference("cohort_representative"):
            cohort_id = character.get("cohort_id")
            cohort = cohorts_by_id.get(str(cohort_id))
            should_depart = should_depart or cohort is None
        if should_depart:
            character["status"] = "departed"
            character["departed_day"] = day


def character_projection_summary(
    characters: Any,
    settlement_id: str,
) -> list[dict[str, Any]]:
    if not isinstance(characters, list):
        return []
    content = load_characters_content()
    active = sorted(
        (
            character
            for character in characters
            if isinstance(character, dict)
            and character.get("status") == "active"
            and character.get("settlement_id") == settlement_id
        ),
        key=lambda character: str(character.get("id", "")),
    )
    return [
        {
            "name": str(character.get("name", "")),
            "role": role_label(str(character.get("role", ""))),
            "traits": [
                trait for trait in character.get("traits", [])
                if isinstance(trait, str)
            ],
        }
        for character in active[: content.projection.max_characters_per_settlement]
    ]


def character_summary_line(summary: list[dict[str, Any]]) -> str | None:
    if not summary:
        return None
    maximum = load_characters_content().projection.narration_max_length
    entries = []
    for character in summary:
        role = str(character.get("role", ""))
        name = str(character.get("name", ""))
        traits = character.get("traits", [])
        traits_text = ", ".join(
            trait for trait in traits if isinstance(trait, str)
        )
        entry = f"{role}: {name}"
        if traits_text:
            entry += f" ({traits_text})"
        entries.append(entry)

    line = "Characters: "
    included: list[str] = []
    for entry in entries:
        candidate = line + "; ".join([*included, entry])
        if len(candidate) > maximum:
            break
        included.append(entry)
    if not included:
        return None
    return line + "; ".join(included)


def character_narration_reference(
    character: dict[str, Any] | None,
) -> str | None:
    if not isinstance(character, dict):
        return None
    name = character.get("name")
    role = character.get("role")
    if not isinstance(name, str) or not isinstance(role, str):
        return None
    return f"{role_label(role)} {name}"

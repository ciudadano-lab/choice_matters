from __future__ import annotations

import hashlib
import json
from typing import Any

from cohort_system import initialize_settlement_cohorts
from cohorts_content import load_cohorts_content
from membership_content import load_membership_content
from world_content import load_world_content
from world_state import settlement_tier


def stable_membership_id(player_id: str, settlement_id: str) -> str:
    material = json.dumps(
        [player_id, settlement_id],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"membership_{hashlib.sha256(material.encode('utf-8')).hexdigest()[:20]}"


def membership_entries(player: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    memberships = player.get("memberships")
    if not isinstance(memberships, dict):
        return []
    return [
        (settlement_id, memberships[settlement_id])
        for settlement_id in sorted(memberships, key=lambda value: str(value))
        if isinstance(settlement_id, str)
        and isinstance(memberships[settlement_id], dict)
    ]


def active_memberships(player: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (settlement_id, membership)
        for settlement_id, membership in membership_entries(player)
        if membership.get("status") == "member"
    ]


def members_for_settlement(
    players: Any,
    settlement_id: str,
) -> list[dict[str, Any]]:
    if isinstance(players, dict):
        records = [
            (str(player.get("id", player_id)), player)
            for player_id, player in players.items()
            if isinstance(player, dict)
        ]
    elif isinstance(players, list):
        records = [
            (str(player.get("id", "")), player)
            for player in players
            if isinstance(player, dict)
        ]
    else:
        return []
    members = []
    for player_id, player in sorted(records, key=lambda item: item[0]):
        memberships = player.get("memberships", {})
        membership = (
            memberships.get(settlement_id)
            if isinstance(memberships, dict)
            else None
        )
        if isinstance(membership, dict) and membership.get("status") == "member":
            members.append({"player_id": player_id, **membership})
    return members


def resolve_settlement_id(state: dict[str, Any], target: Any) -> str | None:
    if not isinstance(target, str) or not target.strip():
        return None
    lowered = " ".join(target.casefold().split())
    settlements = state.get("settlements", [])
    if isinstance(settlements, dict):
        records = [
            {"id": settlement_id, **settlement}
            for settlement_id, settlement in settlements.items()
            if isinstance(settlement, dict)
        ]
    elif isinstance(settlements, list):
        records = [item for item in settlements if isinstance(item, dict)]
    else:
        return None

    matches = set()
    locations = state.get("locations", [])
    if isinstance(locations, dict):
        location_records = [
            {"id": location_id, **location}
            for location_id, location in locations.items()
            if isinstance(location, dict)
        ]
    elif isinstance(locations, list):
        location_records = [item for item in locations if isinstance(item, dict)]
    else:
        location_records = []
    location_names = {
        str(location.get("id")): str(location.get("name", "")).casefold()
        for location in location_records
        if location.get("id") is not None
    }

    for settlement in records:
        settlement_id = settlement.get("id")
        if not isinstance(settlement_id, str):
            continue
        aliases = {
            settlement_id.casefold(),
            str(settlement.get("name", "")).casefold(),
            str(settlement.get("location_id", settlement.get("location", ""))).casefold(),
            location_names.get(
                str(settlement.get("location_id", settlement.get("location", ""))),
                "",
            ),
        }
        if lowered in {" ".join(alias.split()) for alias in aliases if alias}:
            matches.add(settlement_id)
    return next(iter(matches)) if len(matches) == 1 else None


def settlement_outsider_openness(
    state: dict[str, Any],
    settlement_id: str,
) -> int:
    cohorts = state.get("cohorts", [])
    if not isinstance(cohorts, list):
        return load_cohorts_content().defaults.outsider_openness
    content = load_cohorts_content()
    templates_by_identity = {
        (
            " ".join(template.name.casefold().split()),
            tuple(sorted(tag.casefold() for tag in template.tags)),
        ): template
        for template in content.templates
    }
    weighted_openness = 0
    total_count = 0
    for cohort in cohorts:
        if (
            not isinstance(cohort, dict)
            or str(cohort.get("settlement_id", "")) != settlement_id
        ):
            continue
        try:
            count = max(0, int(cohort.get("count", 0)))
        except (TypeError, ValueError, OverflowError):
            count = 0
        tags = cohort.get("tags", [])
        if not isinstance(tags, list):
            tags = []
        identity = (
            " ".join(str(cohort.get("name", "")).casefold().split()),
            tuple(sorted(tag.casefold() for tag in tags if isinstance(tag, str))),
        )
        openness = cohort.get("outsider_openness")
        if type(openness) is not int or not 0 <= openness <= 100:
            template = templates_by_identity.get(identity)
            openness = (
                template.outsider_openness
                if template is not None
                else content.defaults.outsider_openness
            )
        weighted_openness += count * openness
        total_count += count
    if total_count == 0:
        return content.defaults.outsider_openness
    return (weighted_openness + total_count // 2) // total_count


def settlement_needs(settlement: dict[str, Any]) -> set[str]:
    defaults = load_world_content().settlements.defaults
    stores = settlement.get("stores", {})
    if not isinstance(stores, dict):
        stores = {}
    return {
        resource
        for resource, threshold in defaults.needs_thresholds.items()
        if _integer(stores.get(resource), 0) <= threshold
    }


def offered_item_names(action: Any) -> list[str]:
    parameters = action.parameters if isinstance(action.parameters, dict) else {}
    offered = parameters.get(
        "offeredItems",
        parameters.get("offered_items", []),
    )
    if offered is None:
        return []
    if not isinstance(offered, list) or any(
        not isinstance(item, str) or not item.strip()
        for item in offered
    ):
        raise ValueError("offeredItems must be a list of non-empty item names.")
    return [item.strip() for item in offered]


def validate_offerings(
    state: dict[str, Any],
    action: Any,
    player: dict[str, Any],
    settlement: dict[str, Any],
) -> str | None:
    try:
        offered = offered_item_names(action)
    except ValueError as exc:
        return str(exc)
    if not offered:
        return None
    inventory = player.get("inventory", [])
    if not isinstance(inventory, list):
        return "The offered items are not in the player's inventory."
    available: dict[str, int] = {}
    for item in inventory:
        name = _inventory_item_name(item)
        if name is None:
            continue
        available[name] = available.get(name, 0) + _inventory_quantity(item)

    content = load_membership_content()
    contributions: dict[str, int] = {}
    for item_name in offered:
        normalized_name = _normalize_name(item_name)
        offering = _offering_for_name(normalized_name, content.offerings)
        if offering is None:
            return f"The settlement cannot assess an offer of {item_name!r}."
        if available.get(normalized_name, 0) <= 0:
            return f"You do not carry the offered item {item_name!r}."
        available[normalized_name] -= 1
        contributions[offering.resource] = (
            contributions.get(offering.resource, 0) + offering.amount
        )

    stores = settlement.get("stores", {})
    if not isinstance(stores, dict):
        return "The settlement's stores are unavailable for offerings."
    defaults = load_world_content().settlements.defaults
    tier = settlement_tier(
        _integer(settlement.get("population"), 0),
        load_world_content().settlements,
    )
    food_cap = defaults.food_store_caps_by_tier[str(tier)]
    for resource, amount in contributions.items():
        current = _integer(stores.get(resource), 0)
        cap = (
            food_cap
            if resource == "food"
            else defaults.daily.store_caps.get(resource, current + amount)
        )
        if current + amount > cap:
            return f"The settlement cannot store the full offered amount of {resource}."
    return None


def matching_offer_need_count(
    state: dict[str, Any],
    action: Any,
) -> int:
    settlement_id = resolve_settlement_id(state, action.target)
    settlement = _settlement_by_id(state, settlement_id) if settlement_id else None
    player = _player_by_id(state, str(action.actor))
    if settlement is None or player is None:
        return 0
    if validate_offerings(state, action, player, settlement) is not None:
        return 0
    needs = settlement_needs(settlement)
    content = load_membership_content()
    matching = 0
    for item_name in offered_item_names(action):
        offering = _offering_for_name(_normalize_name(item_name), content.offerings)
        if (
            offering is not None
            and offering.resource in needs
        ):
            matching += 1
    return matching


def cohort_demand_fit(
    state: dict[str, Any],
    action: Any,
) -> int | None:
    settlement_id = resolve_settlement_id(state, action.target)
    settlement = _settlement_by_id(state, settlement_id) if settlement_id else None
    player = _player_by_id(state, str(action.actor))
    if settlement is None or player is None:
        return None
    if validate_offerings(state, action, player, settlement) is not None:
        return None

    cohorts = state.get("cohorts", [])
    if not isinstance(cohorts, list):
        return None
    demanded_resources: list[str] = []
    for cohort in cohorts:
        if (
            not isinstance(cohort, dict)
            or str(cohort.get("settlement_id", "")) != settlement_id
        ):
            continue
        demands = cohort.get("demands", [])
        if not isinstance(demands, list):
            continue
        for demand in demands:
            if not isinstance(demand, dict):
                continue
            status = demand.get("status", "open")
            resource = demand.get("resource")
            if (
                isinstance(status, str)
                and status.casefold() == "open"
                and isinstance(resource, str)
                and resource not in demanded_resources
            ):
                demanded_resources.append(resource)
    if not demanded_resources:
        return None

    content = load_membership_content()
    matching = 0
    for item_name in offered_item_names(action):
        offering = _offering_for_name(_normalize_name(item_name), content.offerings)
        if offering is not None and offering.resource in demanded_resources:
            matching += 1
    return matching or None


def previous_standing_delta(
    state: dict[str, Any],
    action: Any,
) -> int | None:
    settlement_id = resolve_settlement_id(state, action.target)
    player = _player_by_id(state, str(action.actor))
    if settlement_id is None or player is None:
        return None
    membership = _membership_for(player, settlement_id)
    if not isinstance(membership, dict) or membership.get("status") != "left":
        return None
    standing = membership.get("standing")
    if type(standing) is not int or not 0 <= standing <= 100:
        return None
    return standing - 50


def outsider_openness_delta(
    state: dict[str, Any],
    action: Any,
) -> int | None:
    settlement_id = resolve_settlement_id(state, action.target)
    if settlement_id is None:
        return None
    return (
        settlement_outsider_openness(state, settlement_id)
        - load_cohorts_content().defaults.outsider_openness
    )


def settlement_pressure_delta(
    state: dict[str, Any],
    action: Any,
) -> float | None:
    settlement_id = resolve_settlement_id(state, action.target)
    settlement = _settlement_by_id(state, settlement_id)
    if settlement_id is None or settlement is None:
        return None

    content = load_world_content().settlements
    pressure = load_membership_content().settlement_pressure
    population = max(0, _integer(settlement.get("population"), 0))
    stores = settlement.get("stores", {})
    food = max(
        0,
        _integer(stores.get("food"), 0) if isinstance(stores, dict) else 0,
    )
    daily = content.defaults.daily
    population_units = (
        (population + daily.population_unit - 1) // daily.population_unit
        if population > 0
        else 0
    )
    daily_food_need = population_units * max(
        0,
        _integer(daily.consumption_per_unit.get("food"), 0),
    )
    food_days = food / daily_food_need if daily_food_need else (
        pressure.food_comfortable_days
    )
    food_score = _ascending_pressure_score(
        food_days,
        pressure.food_shortage_days,
        pressure.food_comfortable_days,
    )

    population_cap = content.defaults.weekly.population_cap
    if population_cap <= 0:
        population_score = 1.0
    else:
        population_ratio = population / population_cap
        population_score = _descending_pressure_score(
            population_ratio,
            pressure.population_comfortable_ratio,
            pressure.population_overcrowded_ratio,
        )

    unrest = max(
        0,
        min(100, _integer(settlement.get("unrest"), content.defaults.unrest)),
    )
    unrest_score = _descending_pressure_score(
        unrest,
        pressure.unrest_comfortable,
        pressure.unrest_severe,
    )
    return (
        pressure.food_weight * food_score
        + pressure.population_weight * population_score
        + pressure.unrest_weight * unrest_score
    )


def declared_role_match(
    state: dict[str, Any],
    action: Any,
) -> int | None:
    settlement_id = resolve_settlement_id(state, action.target)
    if settlement_id is None:
        return None
    parameters = action.parameters if isinstance(action.parameters, dict) else {}
    declared_tags = parameters.get(
        "roleTags",
        parameters.get("role_tags", []),
    )
    if not isinstance(declared_tags, list):
        return None
    normalized_declared = sorted({
        " ".join(tag.casefold().split())
        for tag in declared_tags
        if isinstance(tag, str) and tag.strip()
    })
    if not normalized_declared:
        return None

    cohorts = state.get("cohorts", [])
    if not isinstance(cohorts, list):
        return None
    for cohort in sorted(
        (
            item for item in cohorts
            if isinstance(item, dict)
            and str(item.get("settlement_id", "")) == settlement_id
        ),
        key=lambda item: str(item.get("id", "")),
    ):
        tags = cohort.get("tags", [])
        if not isinstance(tags, list):
            continue
        normalized_cohort = {
            " ".join(tag.casefold().split())
            for tag in tags
            if isinstance(tag, str) and tag.strip()
        }
        if any(tag in normalized_cohort for tag in normalized_declared):
            return 1
    return None


def _ensure_membership_cohort(
    state: dict[str, Any],
    settlement_id: str,
    role_tags: tuple[str, ...] | list[str],
) -> str | None:
    settlement = _settlement_by_id(state, settlement_id)
    if settlement is None:
        raise ValueError(
            f"Cannot initialize membership cohort for missing settlement {settlement_id!r}."
        )
    cohorts = state.get("cohorts")
    if cohorts is None:
        cohorts = []
        state["cohorts"] = cohorts
    if not isinstance(cohorts, list):
        raise ValueError("World cohorts must be a list.")
    if not any(
        isinstance(cohort, dict)
        and str(cohort.get("settlement_id", "")) == settlement_id
        for cohort in cohorts
    ):
        initialize_settlement_cohorts(state, settlement, cohorts)
    return _cohort_for_member(state, settlement_id, role_tags)


def _settlement_by_id(
    state: dict[str, Any],
    settlement_id: str | None,
) -> dict[str, Any] | None:
    if settlement_id is None:
        return None
    settlements = state.get("settlements", [])
    if isinstance(settlements, dict):
        settlement = settlements.get(settlement_id)
        return settlement if isinstance(settlement, dict) else None
    if isinstance(settlements, list):
        return next(
            (
                settlement
                for settlement in settlements
                if isinstance(settlement, dict)
                and settlement.get("id") == settlement_id
            ),
            None,
        )
    return None


def _ascending_pressure_score(value: float, lower: float, upper: float) -> float:
    progress = max(0.0, min(1.0, (value - lower) / (upper - lower)))
    return (2.0 * progress) - 1.0


def _descending_pressure_score(value: float, lower: float, upper: float) -> float:
    progress = max(0.0, min(1.0, (value - lower) / (upper - lower)))
    return 1.0 - (2.0 * progress)


def create_membership(
    player: dict[str, Any],
    settlement_id: str,
    *,
    day: int,
    standing: int,
    role_tags: list[str] | None = None,
    cohort_id: str | None = None,
) -> dict[str, Any]:
    memberships = player.setdefault("memberships", {})
    if not isinstance(memberships, dict):
        raise ValueError("Player memberships must be an object.")
    membership_id = stable_membership_id(
        str(player.get("id", "")),
        settlement_id,
    )
    content = load_membership_content()
    entry = {
        "id": membership_id,
        "cohort_id": cohort_id,
        "standing": max(
            content.standing_min,
            min(content.standing_max, standing),
        ),
        "role_tags": sorted({
            " ".join(tag.split())
            for tag in (role_tags or [])
            if isinstance(tag, str) and tag.strip()
        }),
        "joined_day": day,
        "status": "member",
        "left_day": None,
        "rejected_until_day": None,
    }
    memberships[settlement_id] = entry
    return entry


def grant_founder_membership(
    state: dict[str, Any],
    player: dict[str, Any],
    settlement: dict[str, Any],
    *,
    day: int,
) -> dict[str, Any] | None:
    settlement_id = str(settlement.get("id", ""))
    if not settlement_id:
        raise ValueError("Founder membership requires a settlement id.")
    if _membership_for(player, settlement_id) is not None:
        return None
    # Standing is a player-to-settlement relationship score, independent of faction disposition.
    return create_membership(
        player,
        settlement_id,
        day=day,
        standing=load_membership_content().founder_standing,
        cohort_id=_ensure_membership_cohort(state, settlement_id, ()),
    )


def grant_join_membership(
    state: dict[str, Any],
    player: dict[str, Any],
    settlement_id: str,
    *,
    day: int,
    role_tags: list[str],
) -> dict[str, Any]:
    return create_membership(
        player,
        settlement_id,
        day=day,
        standing=load_membership_content().joiner_standing,
        role_tags=role_tags,
        cohort_id=_ensure_membership_cohort(state, settlement_id, role_tags),
    )


def leave_membership(
    player: dict[str, Any],
    settlement_id: str,
    *,
    day: int,
) -> bool:
    membership = _membership_for(player, settlement_id)
    if not isinstance(membership, dict) or membership.get("status") != "member":
        return False
    membership["status"] = "left"
    membership["left_day"] = day
    return True


def adjust_standing(
    player: dict[str, Any],
    settlement_id: str,
    delta: int,
) -> int | None:
    if type(delta) is not int:
        raise ValueError("Standing adjustments must be integers.")
    membership = _membership_for(player, settlement_id)
    if not isinstance(membership, dict) or membership.get("status") != "member":
        return None
    current = _integer(membership.get("standing"), 0)
    content = load_membership_content()
    membership["standing"] = max(
        content.standing_min,
        min(content.standing_max, current + delta),
    )
    return membership["standing"]


def set_rejected_join_cooldown(
    player: dict[str, Any],
    settlement_id: str,
    *,
    current_day: int,
) -> int:
    memberships = player.setdefault("memberships", {})
    if not isinstance(memberships, dict):
        raise ValueError("Player memberships must be an object.")
    until_day = current_day + load_membership_content().join_cooldown_days
    existing = memberships.get(settlement_id)
    if isinstance(existing, dict) and existing.get("status") == "left":
        existing["rejected_until_day"] = until_day
    else:
        memberships[settlement_id] = {"rejected_until_day": until_day}
    return until_day


def consume_offered_items(player: dict[str, Any], action: Any) -> list[str]:
    offered = offered_item_names(action)
    inventory = player.get("inventory", [])
    if not isinstance(inventory, list):
        raise ValueError("The offered items are not in the player's inventory.")
    for item_name in offered:
        normalized_name = _normalize_name(item_name)
        index = next(
            (
                index
                for index, item in enumerate(inventory)
                if _inventory_item_name(item) == normalized_name
                and _inventory_quantity(item) > 0
            ),
            None,
        )
        if index is None:
            raise ValueError(f"Offered item {item_name!r} disappeared before resolution.")
        item = inventory[index]
        if isinstance(item, dict) and _inventory_quantity(item) > 1:
            item["quantity"] = _inventory_quantity(item) - 1
        else:
            inventory.pop(index)
    return offered


def credit_offered_items(
    settlement: dict[str, Any],
    offered_items: list[str],
) -> dict[str, int]:
    stores = settlement.setdefault("stores", {})
    if not isinstance(stores, dict):
        raise ValueError("Settlement stores must be an object.")
    content = load_membership_content()
    contributions: dict[str, int] = {}
    for item_name in offered_items:
        offering = _offering_for_name(_normalize_name(item_name), content.offerings)
        if offering is None:
            raise ValueError(f"Offering {item_name!r} has no configured value.")
        contributions[offering.resource] = (
            contributions.get(offering.resource, 0) + offering.amount
        )
    for resource, amount in contributions.items():
        stores[resource] = _integer(stores.get(resource), 0) + amount
    settlement["needs"] = sorted(settlement_needs(settlement))
    return contributions


def apply_rejected_attention(
    settlement: dict[str, Any],
    player_id: str,
) -> int:
    content = load_membership_content()
    attention = settlement.setdefault("attention_by_player", {})
    if not isinstance(attention, dict):
        raise ValueError("Settlement attention_by_player must be an object.")
    current = _integer(attention.get(player_id), 0)
    updated = min(content.attention_cap, current + content.rejected_attention_delta)
    attention[player_id] = updated
    return updated - current


def membership_summary(player_id: str, state: dict[str, Any]) -> str:
    player = _player_by_id(state, player_id)
    if player is None:
        return "Settlement membership: none."
    memberships = active_memberships(player)
    if not memberships:
        return "Settlement membership: none."
    settlement_id, membership = memberships[0]
    settlement = _settlement_by_id(state, settlement_id)
    settlement_name = (
        str(settlement.get("name", settlement_id))
        if settlement is not None
        else settlement_id
    )
    standing = _integer(membership.get("standing"), 0)
    return f"Settlement membership: {settlement_name} (standing {standing}/100)."


def _cohort_for_member(
    state: dict[str, Any],
    settlement_id: str,
    role_tags: tuple[str, ...] | list[str],
) -> str | None:
    cohorts = state.get("cohorts", [])
    if not isinstance(cohorts, list):
        return None
    settlement_cohorts = [
        cohort
        for cohort in cohorts
        if isinstance(cohort, dict)
        and str(cohort.get("settlement_id", "")) == settlement_id
    ]
    preferred = [
        cohort
        for cohort in settlement_cohorts
        if any(
            isinstance(tag, str)
            and tag.casefold() in {candidate.casefold() for candidate in role_tags}
            for tag in cohort.get("tags", [])
        )
    ]
    candidates = preferred or settlement_cohorts
    if not candidates:
        return None
    selected = min(
        candidates,
        key=lambda cohort: (
            -_integer(cohort.get("count"), 0),
            str(cohort.get("id", "")),
        ),
    )
    cohort_id = selected.get("id")
    return cohort_id if isinstance(cohort_id, str) else None


def _offering_for_name(name: str, offerings: Any) -> Any:
    if not isinstance(offerings, dict):
        return None
    return next(
        (
            offering
            for item_name, offering in offerings.items()
            if _normalize_name(item_name) == name
        ),
        None,
    )


def _inventory_item_name(item: Any) -> str | None:
    value = (
        item.get("name", item.get("id", item.get("itemId")))
        if isinstance(item, dict)
        else item
    )
    return _normalize_name(value) if isinstance(value, str) and value.strip() else None


def _inventory_quantity(item: Any) -> int:
    if not isinstance(item, dict):
        return 1
    quantity = item.get("quantity", 1)
    if type(quantity) is not int:
        return 0
    return max(0, quantity)


def _membership_for(player: dict[str, Any], settlement_id: str) -> Any:
    memberships = player.get("memberships")
    return memberships.get(settlement_id) if isinstance(memberships, dict) else None


def _player_by_id(state: dict[str, Any], player_id: str) -> dict[str, Any] | None:
    players = state.get("players", [])
    if isinstance(players, dict):
        player = players.get(player_id)
        return player if isinstance(player, dict) else None
    if isinstance(players, list):
        return next(
            (
                player
                for player in players
                if isinstance(player, dict) and player.get("id") == player_id
            ),
            None,
        )
    return None


def _settlement_by_id(
    state: dict[str, Any],
    settlement_id: str | None,
) -> dict[str, Any] | None:
    if settlement_id is None:
        return None
    settlements = state.get("settlements", [])
    if isinstance(settlements, dict):
        settlement = settlements.get(settlement_id)
        return settlement if isinstance(settlement, dict) else None
    if isinstance(settlements, list):
        return next(
            (
                settlement
                for settlement in settlements
                if isinstance(settlement, dict)
                and settlement.get("id") == settlement_id
            ),
            None,
        )
    return None


def _integer(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _normalize_name(value: str) -> str:
    return " ".join(value.casefold().split())

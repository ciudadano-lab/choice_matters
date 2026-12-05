from __future__ import annotations

import hashlib
import math
from typing import Any

from animals_content import AnimalSpecies, AnimalsContent, load_animals_content


def _stable_digest(seed: int, namespace: str, key: str) -> bytes:
    return hashlib.sha256(f"{seed}:{namespace}:{key}".encode("utf-8")).digest()


def stable_herd_id(seed: int, action_id: str, location_id: str, species_id: str) -> str:
    digest = hashlib.sha256(
        f"{seed}:herd:{action_id}:{location_id}:{species_id}".encode("utf-8")
    ).hexdigest()
    return f"herd_{digest[:20]}"


def herd_capacity(
    species: AnimalSpecies,
    environment: Any,
) -> tuple[int, str | None]:
    if not isinstance(environment, dict):
        return 0, "The location has no effective environment profile."
    stats: dict[str, float] = {}
    for stat in ("soil", "water_access", "cold"):
        value = environment.get(stat)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            return 0, f"The location has no valid {stat} environment value."
        stats[stat] = float(value)

    requirements = species.environment_requirements
    if stats["soil"] < requirements.minimum_soil:
        return (
            0,
            f"{species.name} requires soil of at least "
            f"{requirements.minimum_soil:.2f}; this location has {stats['soil']:.2f}.",
        )
    if stats["water_access"] < requirements.minimum_water_access:
        return (
            0,
            f"{species.name} requires water_access of at least "
            f"{requirements.minimum_water_access:.2f}; this location has "
            f"{stats['water_access']:.2f}.",
        )
    if stats["cold"] > requirements.maximum_cold:
        return (
            0,
            f"{species.name} requires cold no higher than "
            f"{requirements.maximum_cold:.2f}; this location has {stats['cold']:.2f}.",
        )

    capacity = min(
        species.maximum_count,
        math.floor(stats["soil"] * species.capacity_per_soil),
        math.floor(stats["water_access"] * species.capacity_per_water),
    )
    return max(0, capacity), None


def herd_daily_food(
    herd: dict[str, Any],
    location: dict[str, Any],
    settlement: dict[str, Any],
    *,
    day: int,
    seed: int,
    herd_population: int | None = None,
    content: AnimalsContent | None = None,
) -> int:
    animals = content or load_animals_content()
    species = animals.species_by_id(str(herd.get("species", "")))
    if species is None:
        raise ValueError(f"Herd {herd.get('id')!r} references an unknown species.")
    count = int(herd.get("count", 0))
    if count <= 0:
        return 0

    health = float(herd.get("health", 1.0))
    if not math.isfinite(health) or not 0.0 <= health <= 1.0:
        raise ValueError(f"Herd {herd.get('id')!r} has invalid health {health!r}.")
    environment = location.get("environment")
    requirements = species.environment_requirements
    pasture_and_water_ok = (
        isinstance(environment, dict)
        and isinstance(environment.get("soil"), (int, float))
        and not isinstance(environment.get("soil"), bool)
        and isinstance(environment.get("water_access"), (int, float))
        and not isinstance(environment.get("water_access"), bool)
        and float(environment["soil"]) >= requirements.minimum_soil
        and float(environment["water_access"]) >= requirements.minimum_water_access
    )
    cold = (
        float(environment.get("cold", 0.0))
        if isinstance(environment, dict)
        and isinstance(environment.get("cold"), (int, float))
        and not isinstance(environment.get("cold"), bool)
        else 1.0
    )
    stores = settlement.get("stores", {})
    food_stores = (
        int(stores.get("food", 0))
        if isinstance(stores, dict)
        else 0
    )
    rules = animals.herds
    cold_stress = cold > requirements.maximum_cold
    starving = (
        not pasture_and_water_ok
        or food_stores <= rules.starvation_food_threshold
    )
    if cold_stress:
        health -= rules.cold_health_loss_per_day
    if starving:
        health -= rules.starvation_health_loss_per_day
    if not cold_stress and not starving:
        health += rules.supported_health_gain_per_day
    health = round(max(0.0, min(1.0, health)), 6)
    herd["health"] = health
    if health <= 0.0:
        herd["count"] = 0
        herd["food_credit"] = 0.0
        return 0

    capacity, _reason = herd_capacity(species, environment)
    location_population = count if herd_population is None else herd_population
    if (
        capacity > location_population
        and pasture_and_water_ok
        and not cold_stress
        and food_stores > rules.starvation_food_threshold
        and health >= rules.breeding_health_threshold
    ):
        digest = _stable_digest(seed, "herd-breed", f"{herd.get('id')}:{day}")
        roll = int.from_bytes(digest[:8], "big") / 2**64
        if roll < species.breeding_chance_per_day:
            offspring_span = species.offspring_maximum - species.offspring_minimum + 1
            offspring = species.offspring_minimum + (
                int.from_bytes(digest[8:16], "big") % offspring_span
            )
            room = capacity - location_population
            count += min(room, offspring)
            herd["count"] = count

    food_credit = float(herd.get("food_credit", 0.0))
    if not math.isfinite(food_credit) or not 0.0 <= food_credit < 1.0:
        raise ValueError(
            f"Herd {herd.get('id')!r} has invalid food_credit {food_credit!r}."
        )
    raw_food = count * species.food_per_animal_per_day * health
    total_credit = round(math.fsum((food_credit, raw_food)), 12)
    harvested_food = math.floor(total_credit)
    herd["food_credit"] = round(total_credit - harvested_food, 12)
    return max(0, harvested_food)


def harvest_wildlife(
    district: dict[str, Any],
    *,
    seed: int,
    action_id: str,
    day: int,
    content: AnimalsContent | None = None,
) -> tuple[int, int]:
    animals = content or load_animals_content()
    population = int(district.get("wild_population", 0))
    if population <= 0:
        return 0, 0
    rules = animals.wildlife
    district_id = str(district.get("id", ""))
    digest = _stable_digest(
        seed,
        "wild-hunt",
        f"{action_id}:{district_id}:{day}",
    )
    hunt_span = rules.hunt_maximum - rules.hunt_minimum + 1
    hunted = min(
        population,
        rules.hunt_minimum + int.from_bytes(digest[:8], "big") % hunt_span,
    )
    district["wild_population"] = population - hunted
    return hunted, hunted * rules.food_per_animal


def recover_district_wildlife(
    city_layout: dict[str, Any],
    *,
    content: AnimalsContent | None = None,
) -> None:
    animals = content or load_animals_content()
    districts = city_layout.get("districts", [])
    if not isinstance(districts, list):
        raise ValueError("City layout districts must be a list.")
    rules = animals.wildlife
    for district in sorted(
        (item for item in districts if isinstance(item, dict)),
        key=lambda item: str(item.get("id", "")),
    ):
        population = int(district.get("wild_population", 0))
        capacity = int(
            district.get("wild_population_capacity", rules.population_capacity)
        )
        if population >= capacity:
            district["wild_population"] = capacity
            district["wild_recovery_credit"] = 0.0
            continue
        credit = float(district.get("wild_recovery_credit", 0.0))
        total_credit = round(math.fsum((credit, rules.recovery_per_day)), 12)
        recovered = math.floor(total_credit)
        new_population = min(
            capacity,
            population + recovered,
        )
        district["wild_population"] = new_population
        district["wild_recovery_credit"] = (
            0.0
            if new_population >= capacity
            else round(total_credit - recovered, 12)
        )


def district_wildlife_limits(
    district: dict[str, Any],
    content: AnimalsContent | None = None,
) -> tuple[int, int, int]:
    rules = (content or load_animals_content()).wildlife
    role = str(district.get("role", "default")).casefold()
    role_multiplier = rules.district_role_multipliers.get(
        role,
        rules.district_role_multipliers["default"],
    )
    environment = district.get("environment")
    environment_multiplier = 1.0
    if isinstance(environment, dict):
        stats: dict[str, float] = {}
        for stat in ("soil", "water_access", "cold", "contamination"):
            value = environment.get(stat)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                stats = {}
                break
            stats[stat] = float(value)
        if stats:
            weights = rules.environment_weights
            weight_total = math.fsum(weights.values())
            environmental_fit = math.fsum(
                weights[stat]
                * (1.0 - stats[stat] if stat in {"cold", "contamination"} else stats[stat])
                for stat in weights
            ) / weight_total
            environment_multiplier = max(
                rules.environment_multiplier_minimum,
                min(rules.environment_multiplier_maximum, environmental_fit),
            )
    scale = role_multiplier * environment_multiplier
    capacity = max(
        1,
        min(
            rules.population_capacity,
            math.floor(rules.population_capacity * scale),
        ),
    )
    initial_minimum = max(
        1,
        min(capacity, math.floor(rules.initial_population_minimum * scale)),
    )
    initial_maximum = max(
        initial_minimum,
        min(capacity, math.floor(rules.initial_population_maximum * scale)),
    )
    return capacity, initial_minimum, initial_maximum


def normalize_district_wildlife(
    city_layout: dict[str, Any],
    seed: int,
    content: AnimalsContent | None = None,
) -> bool:
    animals = content or load_animals_content()
    districts = city_layout.get("districts", [])
    if not isinstance(districts, list):
        return False
    rules = animals.wildlife
    changed = False
    for district in districts:
        if not isinstance(district, dict) or not isinstance(district.get("id"), str):
            continue
        capacity, initial_minimum, initial_maximum = district_wildlife_limits(
            district,
            animals,
        )
        if "wild_population" not in district:
            digest = _stable_digest(seed, "wildlife-initial", district["id"])
            span = initial_maximum - initial_minimum + 1
            district["wild_population"] = (
                initial_minimum
                + int.from_bytes(digest[:8], "big") % span
            )
            changed = True
        population = district["wild_population"]
        if (
            isinstance(population, bool)
            or not isinstance(population, int)
            or not 0 <= population <= rules.population_capacity
        ):
            raise ValueError(
                f"District {district['id']!r} has invalid wild_population."
            )
        if "wild_population_capacity" not in district:
            district["wild_population_capacity"] = max(
                capacity,
                population,
            )
            changed = True
        capacity_value = district["wild_population_capacity"]
        if (
            isinstance(capacity_value, bool)
            or not isinstance(capacity_value, int)
            or not population <= capacity_value <= rules.population_capacity
        ):
            raise ValueError(
                f"District {district['id']!r} has invalid wild_population_capacity."
            )
        if "wild_recovery_credit" not in district:
            district["wild_recovery_credit"] = 0.0
            changed = True
        try:
            recovery_credit = float(district["wild_recovery_credit"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"District {district['id']!r} has invalid wild_recovery_credit."
            ) from exc
        if (
            not math.isfinite(recovery_credit)
            or not 0.0 <= recovery_credit < 1.0
        ):
            raise ValueError(
                f"District {district['id']!r} has invalid wild_recovery_credit."
            )
        if district["wild_recovery_credit"] != recovery_credit:
            district["wild_recovery_credit"] = recovery_credit
            changed = True
    return changed

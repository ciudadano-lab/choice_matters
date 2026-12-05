from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, model_validator


CONTENT_PATH = Path(__file__).resolve().parent / "content" / "animals.json"


class StrictAnimalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AnimalEnvironmentRequirements(StrictAnimalModel):
    minimum_soil: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    minimum_water_access: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    maximum_cold: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class AnimalSpecies(StrictAnimalModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(min_length=1)
    environment_requirements: AnimalEnvironmentRequirements
    maximum_count: StrictInt = Field(gt=0)
    capacity_per_soil: StrictInt = Field(gt=0)
    capacity_per_water: StrictInt = Field(gt=0)
    food_per_animal_per_day: float = Field(ge=0.0, allow_inf_nan=False)
    meat_per_animal: StrictInt = Field(gt=0)
    breeding_chance_per_day: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    offspring_minimum: StrictInt = Field(gt=0)
    offspring_maximum: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def validate_offspring(self) -> AnimalSpecies:
        if self.offspring_maximum < self.offspring_minimum:
            raise ValueError("offspring maximum must be at least its minimum")
        return self


class HerdRules(StrictAnimalModel):
    default_count: StrictInt = Field(gt=0)
    starvation_food_threshold: StrictInt = Field(ge=0)
    starvation_health_loss_per_day: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    cold_health_loss_per_day: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    supported_health_gain_per_day: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    breeding_health_threshold: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class WildlifeRules(StrictAnimalModel):
    initial_population_minimum: StrictInt = Field(ge=0)
    initial_population_maximum: StrictInt = Field(ge=0)
    population_capacity: StrictInt = Field(gt=0)
    recovery_per_day: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    hunt_minimum: StrictInt = Field(gt=0)
    hunt_maximum: StrictInt = Field(gt=0)
    food_per_animal: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def validate_ranges(self) -> WildlifeRules:
        if self.initial_population_maximum < self.initial_population_minimum:
            raise ValueError("initial wildlife maximum must be at least its minimum")
        if self.initial_population_maximum > self.population_capacity:
            raise ValueError("initial wildlife population exceeds its capacity")
        if self.hunt_maximum < self.hunt_minimum:
            raise ValueError("hunt maximum must be at least its minimum")
        return self


class AnimalsContent(StrictAnimalModel):
    herds: HerdRules
    wildlife: WildlifeRules
    species: tuple[AnimalSpecies, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_species(self) -> AnimalsContent:
        ids = [species.id for species in self.species]
        if len(set(ids)) != len(ids):
            raise ValueError("animal species ids must be unique")
        return self

    def species_by_id(self, species_id: str) -> AnimalSpecies | None:
        key = species_id.strip().casefold()
        return next(
            (species for species in self.species if species.id.casefold() == key),
            None,
        )

    def species_by_name(self, species_name: str) -> AnimalSpecies | None:
        key = " ".join(species_name.casefold().split())
        return next(
            (
                species
                for species in self.species
                if " ".join(species.name.casefold().split()) == key
            ),
            None,
        )


@lru_cache(maxsize=1)
def load_animals_content() -> AnimalsContent:
    try:
        with CONTENT_PATH.open("r", encoding="utf-8") as handle:
            payload: Any = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{CONTENT_PATH}: invalid JSON: {exc}") from exc
    try:
        return AnimalsContent.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"{CONTENT_PATH}: invalid animal content: {exc}") from exc

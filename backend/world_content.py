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


BACKEND_DIR = Path(__file__).resolve().parent
CONTENT_DIR = BACKEND_DIR / "content"

SettlementStatus = Literal[
    "growing",
    "stable",
    "strained",
    "starving",
    "collapsing",
    "abandoned",
]
FactionStance = Literal["allied", "friendly", "neutral", "wary", "hostile", "war"]
NpcStatus = Literal["alive", "missing", "dead"]


class StrictContentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FactionSeed(StrictContentModel):
    id: str
    name: str
    legacy_ideology: str
    ideology_tags: tuple[str, ...]
    goals: tuple[str, ...]
    strength: StrictInt = Field(ge=0)
    roaming_population: StrictInt = Field(ge=0)
    military_strength: StrictInt = Field(ge=0)
    resources: dict[str, StrictInt]
    territory_types: tuple[str, ...]
    initial_dispositions: dict[str, StrictInt]
    initial_stances: dict[str, FactionStance]
    player_disposition: StrictInt = Field(ge=-100, le=100)
    leader_npc_id: str
    council_seats: StrictInt = Field(ge=0)


class FactionsContent(StrictContentModel):
    factions: tuple[FactionSeed, ...]


class SettlementDailyRules(StrictContentModel):
    population_unit: StrictInt = Field(gt=0)
    consumption_per_unit: dict[str, StrictInt]
    production_action: Literal["gather"]
    production_multiplier: StrictInt = Field(ge=0)
    production_divisor: StrictInt = Field(gt=0)
    max_store_change: StrictInt = Field(gt=0)
    store_caps: dict[str, StrictInt]
    max_stat_change: StrictInt = Field(gt=0)
    morale_supplied_delta: StrictInt
    morale_depleted_delta: StrictInt
    morale_target: StrictInt = Field(ge=0, le=100)
    unrest_supplied_delta: StrictInt
    unrest_depleted_delta: StrictInt


class SettlementTierRule(StrictContentModel):
    tier: StrictInt = Field(gt=0)
    max_population: StrictInt | None = Field(default=None, ge=0)


class SettlementMigrationRules(StrictContentModel):
    growth_rate: float = Field(ge=0, allow_inf_nan=False)
    group_size_min: StrictInt = Field(gt=0)
    group_size_max: StrictInt = Field(gt=0)
    food_attraction_stores: StrictInt = Field(gt=0)
    water_attraction_stores: StrictInt = Field(gt=0)
    food_security_zero_at_days: StrictInt = Field(ge=0)
    food_security_full_at_days: StrictInt = Field(gt=0)
    farm_food_coverage_minimum: float = Field(ge=0, allow_inf_nan=False)
    base_attractiveness: float = Field(ge=0, allow_inf_nan=False)
    food_attractiveness: float = Field(ge=0, allow_inf_nan=False)
    water_attractiveness: float = Field(ge=0, allow_inf_nan=False)
    status_multipliers: dict[SettlementStatus, float]

    @model_validator(mode="after")
    def validate_migration_rules(self) -> SettlementMigrationRules:
        if self.group_size_max < self.group_size_min:
            raise ValueError("Migration group size maximum must be at least its minimum.")
        if self.food_security_full_at_days <= self.food_security_zero_at_days:
            raise ValueError(
                "Full food security must require more days of food than zero security."
            )
        expected_statuses = set(SettlementStatus.__args__)
        if set(self.status_multipliers) != expected_statuses:
            raise ValueError("Migration status multipliers must cover every settlement status.")
        if any(
            not math.isfinite(value) or value < 0
            for value in self.status_multipliers.values()
        ):
            raise ValueError(
                "Migration status multipliers must be finite and non-negative."
            )
        return self


class SettlementStarvationRules(StrictContentModel):
    daily_death_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    daily_emigration_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    strained_after_days: StrictInt = Field(gt=0)
    collapsing_after_days: StrictInt = Field(gt=0)
    abandonment_after_days: StrictInt = Field(gt=0)
    minimum_population_before_abandonment: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def validate_starvation_periods(self) -> SettlementStarvationRules:
        if not (
            self.strained_after_days
            < self.collapsing_after_days
            < self.abandonment_after_days
        ):
            raise ValueError(
                "Starvation thresholds must progress from strained to collapsing "
                "to abandonment."
            )
        return self


class SettlementStartingAssets(StrictContentModel):
    food_stores: StrictInt = Field(ge=0)
    farms_per_settlement: StrictInt = Field(ge=1, le=2)
    farm_size: StrictInt = Field(gt=0)
    marginal_fit_threshold: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    marginal_farm_size: StrictInt = Field(gt=0)
    farm_quality: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    farm_crop_candidates: tuple[str, ...] = Field(min_length=1)
    herd_species_candidates: tuple[str, ...] = Field(min_length=1)
    herd_count: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def validate_candidates(self) -> SettlementStartingAssets:
        for candidates in (
            self.farm_crop_candidates,
            self.herd_species_candidates,
        ):
            if any(not candidate.strip() for candidate in candidates):
                raise ValueError("Starting asset candidates must be non-empty.")
            if len(set(candidates)) != len(candidates):
                raise ValueError("Starting asset candidates must be unique.")
        return self


class SettlementRaidRules(StrictContentModel):
    food_loss: StrictInt = Field(ge=0)
    asset_damage_chance: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class SettlementNpcFarmingRules(StrictContentModel):
    weekly_chance: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    max_new_farms_per_settlement_per_week: StrictInt = Field(ge=0)


class SettlementWeeklyRules(StrictContentModel):
    interval_days: StrictInt = Field(gt=0)
    population_growth: StrictInt = Field(ge=0)
    population_decline: StrictInt = Field(ge=0)
    population_cap: StrictInt = Field(ge=0)
    legacy_population_cap: StrictInt = Field(ge=0)
    max_population_change: StrictInt = Field(gt=0)
    roaming_population_cap: StrictInt = Field(ge=0)
    defense_supplied_delta: StrictInt
    defense_depleted_delta: StrictInt
    max_stat_change: StrictInt = Field(gt=0)
    migration: SettlementMigrationRules


class SettlementHysteresis(StrictContentModel):
    pressure_resources: tuple[str, ...]
    worsening_days: StrictInt = Field(gt=1)
    recovery_days: StrictInt = Field(gt=0)
    recovery_margin: StrictInt = Field(ge=0)


class SettlementFreeCellFoundingCost(StrictContentModel):
    food: StrictInt = Field(ge=0)
    water: StrictInt = Field(ge=0)
    building_materials: StrictInt = Field(ge=0)


class SettlementFreeCellFoundingRules(StrictContentModel):
    cost: SettlementFreeCellFoundingCost
    minimum_starting_group: StrictInt = Field(gt=0)
    maximum_starting_group: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def validate_starting_group(self) -> SettlementFreeCellFoundingRules:
        if self.maximum_starting_group < self.minimum_starting_group:
            raise ValueError(
                "The maximum starting group must be at least its minimum."
            )
        return self


class SettlementDefaults(StrictContentModel):
    morale: StrictInt = Field(ge=0, le=100)
    unrest: StrictInt = Field(ge=0, le=100)
    defense: StrictInt = Field(ge=0, le=100)
    stores: dict[str, StrictInt]
    coordinates: dict[str, StrictInt]
    status: SettlementStatus
    needs_thresholds: dict[str, StrictInt]
    legacy_grace_days: StrictInt = Field(ge=0)
    foundation_grant: dict[str, StrictInt]
    free_cell_founding: SettlementFreeCellFoundingRules
    starting_assets: SettlementStartingAssets
    npc_farming: SettlementNpcFarmingRules
    food_store_caps_by_tier: dict[str, StrictInt]
    starvation: SettlementStarvationRules
    raids: SettlementRaidRules
    daily: SettlementDailyRules
    weekly: SettlementWeeklyRules
    hysteresis: SettlementHysteresis
    max_events_per_day: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def validate_starting_food_stores(self) -> SettlementDefaults:
        if not self.food_store_caps_by_tier or any(
            not tier.isdigit() or int(tier) < 1 or cap < 0
            for tier, cap in self.food_store_caps_by_tier.items()
        ):
            raise ValueError(
                "Food store caps must map positive settlement tiers to non-negative caps."
            )
        food_cap = self.food_store_caps_by_tier.get("1")
        if food_cap is None or self.starting_assets.food_stores > food_cap:
            raise ValueError(
                "Starting food stores must not exceed the tier 1 food store cap."
            )
        return self


class SettlementSeed(StrictContentModel):
    id: str
    name: str
    location_type: str
    faction_id: str
    leader_npc_id: str
    population: StrictInt = Field(ge=0)
    morale: StrictInt = Field(ge=0, le=100)
    unrest: StrictInt = Field(ge=0, le=100)
    defense: StrictInt = Field(ge=0, le=100)
    stores: dict[str, StrictInt]
    status: SettlementStatus
    founded_day: StrictInt = Field(ge=1)


class SettlementsContent(StrictContentModel):
    defaults: SettlementDefaults
    settlements: tuple[SettlementSeed, ...]
    tiers: tuple[SettlementTierRule, ...]

    @model_validator(mode="after")
    def validate_tiers(self) -> SettlementsContent:
        if not self.tiers:
            raise ValueError("Settlement tiers must not be empty.")
        if [rule.tier for rule in self.tiers] != list(
            range(1, len(self.tiers) + 1)
        ):
            raise ValueError("Settlement tiers must be consecutive and start at 1.")
        limits = [rule.max_population for rule in self.tiers]
        if limits[-1] is not None or any(
            limit is None for limit in limits[:-1]
        ):
            raise ValueError("Only the final settlement tier may have no population limit.")
        bounded_limits = [limit for limit in limits if limit is not None]
        if any(
            previous >= current
            for previous, current in zip(bounded_limits, bounded_limits[1:])
        ):
            raise ValueError("Settlement tier population limits must increase.")
        if self.defaults.weekly.population_cap <= bounded_limits[-1]:
            raise ValueError(
                "Settlement population cap must exceed the final bounded tier."
            )
        return self


class NpcSeed(StrictContentModel):
    id: str
    name: str
    role: str
    faction_id: str
    settlement_id: str
    traits: tuple[str, ...]
    loyalty: StrictInt = Field(ge=0, le=100)
    status: NpcStatus
    arc_id: str | None = None
    arc_stage: StrictInt = Field(ge=0)


class NpcsContent(StrictContentModel):
    npcs: tuple[NpcSeed, ...]


class RetentionPolicy(StrictContentModel):
    active_events: StrictInt = Field(gt=0)
    world_history: StrictInt = Field(gt=0)
    internal_events: StrictInt = Field(gt=0)
    relationships: StrictInt = Field(gt=0)
    player_threads: StrictInt = Field(gt=0, default=25)


class SplinterRules(StrictContentModel):
    minimum_parent_population: StrictInt = Field(gt=0)
    minimum_parent_remaining_population: StrictInt = Field(gt=0)
    minimum_splinter_population: StrictInt = Field(gt=0)
    cooldown_days: StrictInt = Field(ge=0)
    max_splinters_per_parent: StrictInt = Field(gt=0)
    minimum_parent_remaining_territory: StrictInt = Field(ge=0)
    minimum_splinter_territory: StrictInt = Field(gt=0)


class FactionDecisionRules(StrictContentModel):
    interval_days: StrictInt = Field(gt=0)
    base_scores: dict[str, StrictInt]
    resource_pressure_weight: StrictInt
    military_weight: StrictInt
    population_weight: StrictInt
    player_pressure_weight: StrictInt
    settlement_need_weight: StrictInt
    weighted_draw_k: StrictInt = Field(gt=0, default=1)
    repeat_penalty: StrictInt = Field(ge=0, default=12)
    repeat_last_two_penalty: StrictInt = Field(ge=0, default=6)
    capacity_per_settlement: StrictInt = Field(gt=0, default=100)
    capacity_per_faction: StrictInt = Field(gt=0, default=300)
    recruiting_capacity_weight: StrictInt = Field(ge=0, default=30)
    hostile_disposition_weight: StrictInt = Field(ge=0, default=12)
    friendly_disposition_weight: StrictInt = Field(ge=0, default=12)
    player_hostile_threshold: StrictInt = Field(ge=1, le=100, default=30)
    player_friendly_threshold: StrictInt = Field(ge=1, le=100, default=30)
    player_hostile_action_weight: StrictInt = Field(ge=0, default=24)
    player_friendly_action_weight: StrictInt = Field(ge=0, default=20)
    attention_pressure_weight: StrictInt = Field(ge=0, default=20)
    minimum_player_decision_bonus: StrictInt = Field(ge=0, default=1)
    goal_action_bonus: StrictInt = Field(ge=0, default=10)
    goal_action_targets: dict[str, str] = Field(default_factory=dict)


class FactionStanceRules(StrictContentModel):
    monthly_interval_days: StrictInt = Field(gt=0)
    allied_min: StrictInt = Field(ge=-100, le=100)
    friendly_min: StrictInt = Field(ge=-100, le=100)
    neutral_min: StrictInt = Field(ge=-100, le=100)
    wary_min: StrictInt = Field(ge=-100, le=100)
    hostile_min: StrictInt = Field(ge=-100, le=100)
    war_max: StrictInt = Field(ge=-100, le=100)
    hysteresis_margin: StrictInt = Field(ge=0)
    war_requires_aggression_days: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def validate_threshold_order(self) -> FactionStanceRules:
        if not (
            self.allied_min
            > self.friendly_min
            > self.neutral_min
            > self.wary_min
            > self.hostile_min
            > self.war_max
        ):
            raise ValueError("Faction stance thresholds must descend from allied to war.")
        return self


DiscoveryLevel = Literal["heard_of", "met", "known"]


class DiscoveryRules(StrictContentModel):
    initial_faction_level: DiscoveryLevel = "known"
    initial_settlement_level: DiscoveryLevel = "met"
    founded_settlement_level: DiscoveryLevel = "known"
    travel_settlement_level: DiscoveryLevel = "met"
    search_settlement_level: DiscoveryLevel = "met"
    presence_settlement_level: DiscoveryLevel = "known"
    interaction_first_level: DiscoveryLevel = "met"
    interaction_repeat_level: DiscoveryLevel = "known"
    interaction_success_level: DiscoveryLevel = "known"
    interaction_repeat_count: StrictInt = Field(gt=1, default=2)
    report_level: DiscoveryLevel = "heard_of"
    report_sources: tuple[Literal["rumor", "radio_report", "survivor_report"], ...] = (
        "rumor",
        "radio_report",
        "survivor_report",
    )


class WorldThreadRules(StrictContentModel):
    faction_event_summary: str
    faction_event_stakes: str
    settlement_status_summary: str
    settlement_status_stakes: str


class FactionRules(StrictContentModel):
    goal_vocabulary: tuple[str, ...]
    faction_disposition_scale_factor: StrictInt = Field(gt=0, default=5)
    max_effect_change: StrictInt = Field(gt=0, default=5)
    max_player_attention: StrictInt = Field(gt=0, default=100)
    attention_decay_per_day: StrictInt = Field(ge=0, default=1)
    max_player_disposition: StrictInt = Field(gt=0, default=100)
    surface_faction_events_to_active_events: bool = True
    retention: RetentionPolicy
    max_factions: StrictInt = Field(gt=0)
    splinter: SplinterRules
    decisions: FactionDecisionRules
    stances: FactionStanceRules
    discovery: DiscoveryRules = Field(default_factory=DiscoveryRules)
    threads: WorldThreadRules = Field(
        default_factory=lambda: WorldThreadRules(
            faction_event_summary="{name} has made a move that may affect nearby survivors.",
            faction_event_stakes="Its actions could change local safety or alliances.",
            settlement_status_summary="Conditions at {name} have shifted.",
            settlement_status_stakes="Its stability may affect safety and local support.",
        )
    )


class WorldContent(StrictContentModel):
    factions: FactionsContent
    settlements: SettlementsContent
    npcs: NpcsContent
    faction_rules: FactionRules

    @model_validator(mode="after")
    def validate_references(self) -> WorldContent:
        faction_ids = {faction.id for faction in self.factions.factions}
        settlement_ids = {
            settlement.id for settlement in self.settlements.settlements
        }
        npc_ids = {npc.id for npc in self.npcs.npcs}
        goal_ids = set(self.faction_rules.goal_vocabulary)

        if len(faction_ids) != len(self.factions.factions):
            raise ValueError("Faction ids must be unique")
        if len(settlement_ids) != len(self.settlements.settlements):
            raise ValueError("Settlement ids must be unique")
        if len(npc_ids) != len(self.npcs.npcs):
            raise ValueError("NPC ids must be unique")

        for faction in self.factions.factions:
            if faction.leader_npc_id not in npc_ids:
                raise ValueError(
                    f"{faction.id}: leader_npc_id references an unknown NPC"
                )
            if not set(faction.goals).issubset(goal_ids):
                raise ValueError(f"{faction.id}: goal is not in goal_vocabulary")
            other_ids = faction_ids - {faction.id}
            if set(faction.initial_dispositions) != other_ids:
                raise ValueError(
                    f"{faction.id}: initial_dispositions must cover every other faction"
                )
            if set(faction.initial_stances) != other_ids:
                raise ValueError(
                    f"{faction.id}: initial_stances must cover every other faction"
                )
            if any(not -100 <= score <= 100 for score in faction.initial_dispositions.values()):
                raise ValueError(f"{faction.id}: faction dispositions must be between -100 and 100")

        for settlement in self.settlements.settlements:
            if settlement.faction_id not in faction_ids:
                raise ValueError(
                    f"{settlement.id}: references an unknown faction"
                )
            if settlement.leader_npc_id not in npc_ids:
                raise ValueError(
                    f"{settlement.id}: leader_npc_id references an unknown NPC"
                )

        for npc in self.npcs.npcs:
            if npc.faction_id not in faction_ids:
                raise ValueError(f"{npc.id}: references an unknown faction")
            if npc.settlement_id not in settlement_ids:
                raise ValueError(f"{npc.id}: references an unknown settlement")

        return self


def _read_model(path: Path, model: type[BaseModel]) -> BaseModel:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    try:
        return model.model_validate(payload)
    except ValidationError as error:
        raise ValueError(f"Invalid world content in {path}: {error}") from error


@lru_cache(maxsize=4)
def _load_world_content_cached(directory: str) -> WorldContent:
    content_dir = Path(directory)
    content = WorldContent(
        factions=_read_model(content_dir / "factions.json", FactionsContent),
        settlements=_read_model(content_dir / "settlements.json", SettlementsContent),
        npcs=_read_model(content_dir / "npcs.json", NpcsContent),
        faction_rules=_read_model(content_dir / "faction_rules.json", FactionRules),
    )
    return content


def load_world_content(directory: str | Path | None = None) -> WorldContent:
    content_dir = Path(directory) if directory is not None else CONTENT_DIR
    return _load_world_content_cached(str(content_dir.resolve()))

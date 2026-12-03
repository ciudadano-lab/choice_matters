from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, model_validator


CONTENT_PATH = Path(__file__).resolve().parent / "content" / "calendar.json"


class StrictCalendarModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SeasonRecord(StrictCalendarModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    days: StrictInt = Field(gt=0)


class CalendarContent(StrictCalendarModel):
    days_per_year: StrictInt = Field(gt=0)
    seasons: tuple[SeasonRecord, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_year(self) -> CalendarContent:
        if len({season.id for season in self.seasons}) != len(self.seasons):
            raise ValueError("season ids must be unique")
        if sum(season.days for season in self.seasons) != self.days_per_year:
            raise ValueError("season lengths must sum to days_per_year")
        return self


@lru_cache(maxsize=1)
def load_calendar() -> CalendarContent:
    try:
        with CONTENT_PATH.open("r", encoding="utf-8") as handle:
            payload: Any = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{CONTENT_PATH}: invalid JSON: {exc}") from exc
    try:
        return CalendarContent.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"{CONTENT_PATH}: invalid calendar content: {exc}") from exc


def calendar_for_day(current_day: int) -> dict[str, int | str]:
    calendar = load_calendar()
    normalized_day = max(1, int(current_day))
    elapsed_days = normalized_day - 1
    year = elapsed_days // calendar.days_per_year + 1
    day_of_year = elapsed_days % calendar.days_per_year + 1
    season_start = 1
    season_id = calendar.seasons[-1].id
    for season in calendar.seasons:
        season_end = season_start + season.days
        if day_of_year < season_end:
            season_id = season.id
            break
        season_start = season_end
    return {
        "currentYear": year,
        "dayOfYear": day_of_year,
        "currentSeason": season_id,
    }


def update_calendar_fields(state: dict[str, Any]) -> None:
    try:
        current_day = int(state.get("currentDay", 1))
    except (TypeError, ValueError):
        current_day = 1
    state.update(calendar_for_day(current_day))

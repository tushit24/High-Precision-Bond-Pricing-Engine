"""Holiday calendar definitions, JSON loader, and pluggable calendar registry."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable business-day calendar defined by weekend weekdays and holiday dates."""

    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    def is_weekend(self, dt: date) -> bool:
        """Return True when dt falls on a configured weekend weekday (0=Mon..6=Sun)."""
        return dt.weekday() in self.weekend_days

    def is_holiday(self, dt: date) -> bool:
        """Return True when dt is listed as a holiday."""
        return dt in self.holidays

    def is_business_day(self, dt: date) -> bool:
        """Return True when dt is neither a weekend nor a holiday."""
        return not self.is_weekend(dt) and not self.is_holiday(dt)

    def add_business_days(self, dt: date, offset: int) -> date:
        """Shift dt by offset business days (positive forward, negative backward)."""
        if offset == 0:
            return dt
        step = 1 if offset > 0 else -1
        remaining = abs(offset)
        current = dt
        while remaining > 0:
            current += timedelta(days=step)
            if self.is_business_day(current):
                remaining -= 1
        return current


CALENDAR_REGISTRY: dict[str, HolidayCalendar] = {}


def _normalize_calendar_name(name: str) -> str:
    """Normalize calendar identifiers for lookup."""
    return " ".join(name.strip().upper().replace("_", " ").split())


def register_calendar(
    calendar_obj: HolidayCalendar,
    aliases: tuple[str, ...] = (),
) -> None:
    """Register a HolidayCalendar and optional aliases in CALENDAR_REGISTRY."""
    CALENDAR_REGISTRY[_normalize_calendar_name(calendar_obj.name)] = calendar_obj
    for alias in aliases:
        CALENDAR_REGISTRY[_normalize_calendar_name(alias)] = calendar_obj


def get_calendar(name: str) -> HolidayCalendar:
    """Fetch a registered HolidayCalendar by name."""
    key = _normalize_calendar_name(name)
    if key not in CALENDAR_REGISTRY:
        raise ValueError(f"Unknown calendar: {name!r}")
    return CALENDAR_REGISTRY[key]


def load_calendar_from_json(path: Path) -> HolidayCalendar:
    """Load a HolidayCalendar from a JSON file with name, weekend_days, and holidays."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "name" not in raw or "holidays" not in raw:
        raise ValueError(f"Invalid calendar JSON schema in {path}")
    holidays = frozenset(date.fromisoformat(str(item)) for item in raw["holidays"])
    weekend_raw = raw.get("weekend_days", [5, 6])
    weekend_days = frozenset(int(day) for day in weekend_raw)
    if not weekend_days.issubset({0, 1, 2, 3, 4, 5, 6}):
        raise ValueError("weekend_days entries must be integers in 0..6.")
    return HolidayCalendar(
        name=str(raw["name"]),
        holidays=holidays,
        weekend_days=weekend_days,
    )


def _register_builtin_calendars() -> None:
    """Register weekends-only, null, and shipped JSON sample calendars."""
    register_calendar(
        HolidayCalendar(name="WEEKEND", holidays=frozenset()),
        aliases=("WEEKENDS", "WEEKENDS ONLY", "WEEKENDS-ONLY"),
    )
    register_calendar(
        HolidayCalendar(name="NONE", holidays=frozenset(), weekend_days=frozenset()),
        aliases=("NULL", "ALL DAYS"),
    )
    india_path = Path(__file__).resolve().parents[3] / "data" / "calendars" / "india.json"
    if india_path.is_file():
        india_cal = load_calendar_from_json(india_path)
        register_calendar(india_cal, aliases=("IN", "IN MUMBAI", "RBI"))


_register_builtin_calendars()

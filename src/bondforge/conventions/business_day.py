"""Pluggable business-day roll conventions."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Protocol

from bondforge.conventions.calendars import HolidayCalendar, get_calendar


class BusinessDayFn(Protocol):
    """Protocol for business-day date adjustment rules."""

    def __call__(self, dt: date, calendar: HolidayCalendar) -> date:
        """Adjust dt according to calendar business days."""
        ...


BUSINESS_DAY_REGISTRY: dict[str, BusinessDayFn] = {}


def _normalize_bdc(name: str) -> str:
    """Normalize business-day convention identifiers."""
    return " ".join(name.strip().upper().replace("_", " ").split())


def register_business_day_convention(
    name: str,
    fn: BusinessDayFn,
    aliases: tuple[str, ...] = (),
) -> None:
    """Register a business-day convention and optional aliases."""
    BUSINESS_DAY_REGISTRY[_normalize_bdc(name)] = fn
    for alias in aliases:
        BUSINESS_DAY_REGISTRY[_normalize_bdc(alias)] = fn


def get_business_day_convention(name: str) -> BusinessDayFn:
    """Look up a registered business-day convention by name."""
    key = _normalize_bdc(name)
    if key not in BUSINESS_DAY_REGISTRY:
        raise ValueError(f"Unknown business-day convention: {name!r}")
    return BUSINESS_DAY_REGISTRY[key]


def unadjusted(dt: date, calendar: HolidayCalendar) -> date:
    """Return dt unchanged regardless of weekends or holidays."""
    del calendar
    return dt


def following(dt: date, calendar: HolidayCalendar) -> date:
    """Move forward to the first business day on or after dt."""
    current = dt
    while not calendar.is_business_day(current):
        current += timedelta(days=1)
    return current


def preceding(dt: date, calendar: HolidayCalendar) -> date:
    """Move backward to the first business day on or before dt."""
    current = dt
    while not calendar.is_business_day(current):
        current -= timedelta(days=1)
    return current


def modified_following(dt: date, calendar: HolidayCalendar) -> date:
    """Move forward unless doing so crosses into the next month; then move backward."""
    rolled = following(dt, calendar)
    if rolled.month != dt.month:
        return preceding(dt, calendar)
    return rolled


def adjust_date(
    dt: date,
    convention: str,
    calendar: str | HolidayCalendar,
) -> date:
    """Adjust dt using the named business-day convention and calendar."""
    cal = get_calendar(calendar) if isinstance(calendar, str) else calendar
    fn = get_business_day_convention(convention)
    return fn(dt, cal)


register_business_day_convention("UNADJUSTED", unadjusted, aliases=("NONE",))
register_business_day_convention("FOLLOWING", following)
register_business_day_convention("PRECEDING", preceding)
register_business_day_convention(
    "MODIFIED FOLLOWING",
    modified_following,
    aliases=("MOD FOLLOWING", "MODFOLLOWING", "MF"),
)

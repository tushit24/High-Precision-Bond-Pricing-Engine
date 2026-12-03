"""Pluggable day-count convention registry and core Actual-basis conventions."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from typing import Protocol

from bondforge.decimal_ctx import BONDFORGE_CONTEXT


class DayCountFn(Protocol):
    """Protocol for pluggable day-count fraction calculators."""

    def __call__(
        self,
        start: date,
        end: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
    ) -> Decimal:
        """Return the year fraction between start and end as a high-precision Decimal."""
        ...


DAY_COUNT_REGISTRY: dict[str, DayCountFn] = {}


def _normalize_name(name: str) -> str:
    """Normalize convention names for case- and whitespace-insensitive lookup."""
    return " ".join(name.strip().upper().replace("_", " ").split())


def register_day_count(
    name: str,
    fn: DayCountFn,
    aliases: tuple[str, ...] = (),
) -> None:
    """Register a day-count convention and optional aliases in DAY_COUNT_REGISTRY."""
    DAY_COUNT_REGISTRY[_normalize_name(name)] = fn
    for alias in aliases:
        DAY_COUNT_REGISTRY[_normalize_name(alias)] = fn


def get_day_count(name: str) -> DayCountFn:
    """Look up a registered day-count convention by name."""
    key = _normalize_name(name)
    if key not in DAY_COUNT_REGISTRY:
        raise ValueError(f"Unknown day-count convention: {name!r}")
    return DAY_COUNT_REGISTRY[key]


def day_count_fraction(
    name: str,
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> Decimal:
    """Compute the day-count year fraction using the named registered convention."""
    if end < start:
        raise ValueError(f"end date ({end}) must be on or after start date ({start}).")
    if end == start:
        return Decimal("0")
    fn = get_day_count(name)
    return fn(start, end, ref_start=ref_start, ref_end=ref_end, frequency=frequency)


def act_360(
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> Decimal:
    """ACT/360 day-count fraction.

    Formula:
        DCF = (end - start).days / 360
    """
    del ref_start, ref_end, frequency
    if end < start:
        raise ValueError(f"end date ({end}) must be on or after start date ({start}).")
    with localcontext(BONDFORGE_CONTEXT):
        return Decimal((end - start).days) / Decimal(360)


def act_365f(
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> Decimal:
    """ACT/365 Fixed day-count fraction.

    Formula:
        DCF = (end - start).days / 365
    """
    del ref_start, ref_end, frequency
    if end < start:
        raise ValueError(f"end date ({end}) must be on or after start date ({start}).")
    with localcontext(BONDFORGE_CONTEXT):
        return Decimal((end - start).days) / Decimal(365)


register_day_count("ACT/360", act_360, aliases=("ACTUAL/360",))
register_day_count(
    "ACT/365F",
    act_365f,
    aliases=("ACT/365", "ACT/365 FIXED", "ACTUAL/365F", "ACTUAL/365 FIXED"),
)

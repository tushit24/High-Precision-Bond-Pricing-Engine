"""Pluggable day-count convention registry and core Actual-basis conventions."""

from __future__ import annotations

import calendar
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


def _is_last_day_of_feb(dt: date) -> bool:
    """Return True when dt is Feb 28 (non-leap) or Feb 29 (leap)."""
    return dt.month == 2 and dt.day == calendar.monthrange(dt.year, 2)[1]


def _thirty_360_fraction(
    y1: int, m1: int, d1: int, y2: int, m2: int, d2: int
) -> Decimal:
    """Compute [360*(y2 - y1) + 30*(m2 - m1) + (d2 - d1)] / 360 in Decimal."""
    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    with localcontext(BONDFORGE_CONTEXT):
        return Decimal(days) / Decimal(360)


def thirty_360_us(
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> Decimal:
    """30/360 US (SIA / Bond Basis with Feb EOM rule) day-count fraction.

    Formula:
        Adjust d1, d2 per US 30/360:
        1) If start and end are last day of Feb -> d2 = 30.
        2) If start is last day of Feb -> d1 = 30.
        3) If d2 == 31 and d1 >= 30 -> d2 = 30.
        4) If d1 == 31 -> d1 = 30.
        DCF = [360*(y2 - y1) + 30*(m2 - m1) + (d2 - d1)] / 360
    """
    del ref_start, ref_end, frequency
    if end < start:
        raise ValueError(f"end date ({end}) must be on or after start date ({start}).")
    d1, d2 = start.day, end.day
    if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
        d2 = 30
    if _is_last_day_of_feb(start):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return _thirty_360_fraction(start.year, start.month, d1, end.year, end.month, d2)


def thirty_e_360(
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> Decimal:
    """30E/360 (Eurobond Basis, ISDA 2006 4.16(g)) day-count fraction.

    Formula:
        Set d1 = min(d1, 30) and d2 = min(d2, 30).
        DCF = [360*(y2 - y1) + 30*(m2 - m1) + (d2 - d1)] / 360
    """
    del ref_start, ref_end, frequency
    if end < start:
        raise ValueError(f"end date ({end}) must be on or after start date ({start}).")
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return _thirty_360_fraction(start.year, start.month, d1, end.year, end.month, d2)


register_day_count("ACT/360", act_360, aliases=("ACTUAL/360",))
register_day_count(
    "ACT/365F",
    act_365f,
    aliases=("ACT/365", "ACT/365 FIXED", "ACTUAL/365F", "ACTUAL/365 FIXED"),
)
register_day_count(
    "30/360 US",
    thirty_360_us,
    aliases=("30/360", "30U/360", "30/360 BOND BASIS", "BOND BASIS"),
)
register_day_count(
    "30E/360",
    thirty_e_360,
    aliases=("30/360 EURO", "EUROBOND BASIS"),
)

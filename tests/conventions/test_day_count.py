"""Tests for day-count conventions, registry extensibility, and edge cases."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from bondforge.conventions import (
    DAY_COUNT_REGISTRY,
    day_count_fraction,
    get_day_count,
    register_day_count,
)
from bondforge.decimal_ctx import BONDFORGE_CONTEXT


def _dec_ratio(num: int, den: int) -> Decimal:
    """Compute num / den using BondForge's 34-digit Decimal context."""
    with localcontext(BONDFORGE_CONTEXT):
        return Decimal(num) / Decimal(den)


def test_act_360_and_act_365f_textbook() -> None:
    """ACT/360 and ACT/365F use exact actual day counts over 360 and 365."""
    start, end = date(2024, 1, 15), date(2024, 7, 15)  # 2024 is leap -> 182 days
    assert day_count_fraction("ACT/360", start, end) == _dec_ratio(182, 360)
    assert day_count_fraction("ACT/365F", start, end) == _dec_ratio(182, 365)
    assert day_count_fraction("ACT/365F", date(2024, 1, 1), date(2025, 1, 1)) == _dec_ratio(
        366, 365
    )
    assert day_count_fraction("ACT/360", start, start) == Decimal("0")


def test_thirty_360_us_vs_30e_360_31st_day_rules() -> None:
    """30/360 US only caps d2=31 when d1>=30, whereas 30E/360 always caps 31 to 30."""
    # d1 = 29 < 30: US keeps d2 = 31, Euro caps d2 = 30
    d1, d2 = date(2025, 1, 29), date(2025, 3, 31)
    assert day_count_fraction("30/360 US", d1, d2) == _dec_ratio(62, 360)
    assert day_count_fraction("30E/360", d1, d2) == _dec_ratio(61, 360)

    # d1 = 30 >= 30: both cap d2 = 30
    assert day_count_fraction("30/360 US", date(2025, 1, 30), d2) == _dec_ratio(60, 360)
    assert day_count_fraction("30E/360", date(2025, 1, 30), d2) == _dec_ratio(60, 360)

    # d1 = 31: both cap d1 = 30 and d2 = 30
    assert day_count_fraction("30/360 US", date(2025, 1, 31), d2) == _dec_ratio(60, 360)
    assert day_count_fraction("30E/360", date(2025, 1, 31), d2) == _dec_ratio(60, 360)


def test_thirty_360_feb_eom_and_leap_year() -> None:
    """30/360 US treats Feb EOM (28/29) as 30th day; 30E/360 leaves Feb day unadjusted."""
    assert day_count_fraction("30/360 US", date(2024, 2, 29), date(2024, 3, 31)) == _dec_ratio(
        30, 360
    )
    assert day_count_fraction("30E/360", date(2024, 2, 29), date(2024, 3, 31)) == _dec_ratio(
        31, 360
    )
    assert day_count_fraction("30/360 US", date(2024, 2, 29), date(2025, 2, 28)) == Decimal(1)
    assert day_count_fraction("30E/360", date(2024, 2, 29), date(2025, 2, 28)) == _dec_ratio(
        359, 360
    )
    assert day_count_fraction("30/360 US", date(2024, 2, 29), date(2024, 8, 31)) == Decimal("0.5")
    assert day_count_fraction("30E/360", date(2024, 2, 29), date(2024, 8, 31)) == _dec_ratio(
        181, 360
    )


def test_act_act_isda_leap_and_cross_year() -> None:
    """ACT/ACT ISDA splits across calendar years with 366 for leap years."""
    assert day_count_fraction("ACT/ACT ISDA", date(2024, 1, 1), date(2025, 1, 1)) == Decimal(1)
    assert day_count_fraction("ACT/ACT ISDA", date(2023, 1, 1), date(2025, 1, 1)) == Decimal(2)
    with localcontext(BONDFORGE_CONTEXT):
        expected = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
    actual = day_count_fraction("ACT/ACT ISDA", date(2024, 7, 1), date(2025, 7, 1))
    assert abs(actual - expected) < Decimal("1e-32")


def test_act_act_icma_regular_and_stubs() -> None:
    """ACT/ACT ICMA handles regular periods, short stubs, and long stubs."""
    # Regular semi-annual period
    reg = day_count_fraction(
        "ACT/ACT ICMA",
        date(2024, 1, 15),
        date(2024, 7, 15),
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
        frequency=2,
    )
    assert reg == Decimal("0.5")

    # Short first stub (75 days inside 182-day reference half-year)
    short_stub = day_count_fraction(
        "ACT/ACT ICMA",
        date(2024, 5, 1),
        date(2024, 7, 15),
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
        frequency=2,
    )
    assert short_stub == _dec_ratio(75, 364)

    # Long first stub: 2024-11-15 to 2025-07-15 with regular semi-annual 2025-01-15..2025-07-15
    long_stub = day_count_fraction(
        "ACT/ACT ICMA",
        date(2024, 11, 15),
        date(2025, 7, 15),
        ref_start=date(2025, 1, 15),
        ref_end=date(2025, 7, 15),
        frequency=2,
    )
    with localcontext(BONDFORGE_CONTEXT):
        expected_long = Decimal(61) / Decimal(368) + Decimal("0.5")
    assert abs(long_stub - expected_long) < Decimal("1e-32")


def test_day_count_registry_and_errors() -> None:
    """Custom conventions can be plugged in; invalid inputs raise clear errors."""

    def custom_const(
        start: date,
        end: date,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
    ) -> Decimal:
        del start, end, ref_start, ref_end, frequency
        return Decimal("0.25")

    register_day_count("CUSTOM/QUARTER", custom_const)
    try:
        assert get_day_count("custom/quarter") is custom_const
        assert day_count_fraction(
            "CUSTOM/QUARTER", date(2025, 1, 1), date(2025, 4, 1)
        ) == Decimal("0.25")
    finally:
        DAY_COUNT_REGISTRY.pop("CUSTOM/QUARTER", None)

    with pytest.raises(ValueError, match="Unknown day-count"):
        day_count_fraction("NO_SUCH_CONV", date(2025, 1, 1), date(2025, 2, 1))
    with pytest.raises(ValueError, match="on or after"):
        day_count_fraction("ACT/360", date(2025, 2, 1), date(2025, 1, 1))
    with pytest.raises(ValueError, match="frequency"):
        day_count_fraction("ACT/ACT ICMA", date(2025, 1, 1), date(2025, 7, 1))


def test_decimal_34_digit_precision_boundary() -> None:
    """Reference day-count fractions maintain 34-digit Decimal precision."""
    dcf = day_count_fraction("ACT/365F", date(2025, 1, 1), date(2025, 1, 2))
    assert len(dcf.as_tuple().digits) == 34

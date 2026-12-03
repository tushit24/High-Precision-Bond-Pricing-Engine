"""Tests for backward schedule generation, stubs, EOM, and holiday adjustments."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from bondforge import TermSheet
from bondforge.schedule import generate_schedule


def _make_ts(**overrides: object) -> TermSheet:
    """Create a valid baseline TermSheet for schedule tests."""
    payload: dict[str, object] = {
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2027, 1, 15),
        "business_day_convention": "unadjusted",
        "calendar": "weekend",
        "eom": False,
    }
    payload.update(overrides)
    return TermSheet(**payload)


def test_regular_semiannual_schedule() -> None:
    """Regular 2-year semi-annual bond produces 4 unadjusted non-stub periods."""
    ts = _make_ts()
    sched = generate_schedule(ts)
    assert len(sched) == 4
    assert all(not p.is_stub for p in sched)
    assert [(p.accrual_start, p.accrual_end) for p in sched] == [
        (date(2025, 1, 15), date(2025, 7, 15)),
        (date(2025, 7, 15), date(2026, 1, 15)),
        (date(2026, 1, 15), date(2026, 7, 15)),
        (date(2026, 7, 15), date(2027, 1, 15)),
    ]
    assert sum(p.principal_repayment for p in sched) == Decimal("1000")
    assert sched[-1].principal_repayment == Decimal("1000")


def test_zero_coupon_schedule() -> None:
    """Zero-coupon bond emits a single period from issue to maturity."""
    ts = _make_ts(
        frequency=0,
        coupon_rate=0,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2026, 8, 15),  # Saturday
        business_day_convention="following",
        calendar="weekend",
    )
    sched = generate_schedule(ts)
    assert len(sched) == 1
    assert sched[0].accrual_start == date(2025, 1, 1)
    assert sched[0].accrual_end == date(2026, 8, 15)
    assert sched[0].payment_date == date(2026, 8, 17)
    assert sched[0].coupon_rate == Decimal("0")
    assert sched[0].principal_repayment == Decimal("1000")


def test_short_and_long_first_stubs() -> None:
    """Backward schedule supports implicit short first stub and explicit long first stub."""
    # Implicit short first stub: 2025-03-01 to 2025-07-15
    short_ts = _make_ts(issue_date=date(2025, 3, 1), maturity_date=date(2026, 7, 15))
    short_sched = generate_schedule(short_ts)
    assert len(short_sched) == 3
    assert short_sched[0].is_stub is True
    assert short_sched[0].accrual_start == date(2025, 3, 1)
    assert short_sched[0].accrual_end == date(2025, 7, 15)
    assert short_sched[0].ref_start == date(2025, 1, 15)
    assert short_sched[0].ref_end == date(2025, 7, 15)
    assert all(not p.is_stub for p in short_sched[1:])

    # Explicit long first stub: 2024-11-15 to 2025-07-15
    long_ts = _make_ts(
        issue_date=date(2024, 11, 15),
        first_coupon_date=date(2025, 7, 15),
        maturity_date=date(2026, 7, 15),
    )
    long_sched = generate_schedule(long_ts)
    assert len(long_sched) == 3
    assert long_sched[0].is_stub is True
    assert long_sched[0].accrual_start == date(2024, 11, 15)
    assert long_sched[0].accrual_end == date(2025, 7, 15)
    assert long_sched[0].ref_start == date(2025, 1, 15)
    assert long_sched[0].ref_end == date(2025, 7, 15)


def test_eom_rule_and_feb_29_maturity() -> None:
    """EOM snaps backward periods to month-end including Feb 28/29."""
    ts = _make_ts(
        issue_date=date(2023, 8, 31),
        maturity_date=date(2025, 2, 28),
        frequency=2,
        eom=True,
    )
    sched = generate_schedule(ts)
    assert [(p.accrual_start, p.accrual_end) for p in sched] == [
        (date(2023, 8, 31), date(2024, 2, 29)),
        (date(2024, 2, 29), date(2024, 8, 31)),
        (date(2024, 8, 31), date(2025, 2, 28)),
    ]

    # Feb 29 maturity in leap year
    leap_ts = _make_ts(
        issue_date=date(2023, 2, 28),
        maturity_date=date(2024, 2, 29),
        frequency=1,
        eom=True,
    )
    leap_sched = generate_schedule(leap_ts)
    assert len(leap_sched) == 1
    assert leap_sched[0].accrual_start == date(2023, 2, 28)
    assert leap_sched[0].accrual_end == date(2024, 2, 29)
    assert leap_sched[0].is_stub is False


def test_holiday_adjusted_payment_dates() -> None:
    """Payment dates roll per business_day_convention and India holiday calendar."""
    ts = _make_ts(
        issue_date=date(2025, 2, 15),
        maturity_date=date(2026, 8, 15),  # Saturday + Independence Day
        frequency=2,
        business_day_convention="following",
        calendar="INDIA",
    )
    sched = generate_schedule(ts)
    # 2025-08-15 is Friday Independence Day -> rolls past weekend to 2025-08-18
    assert sched[0].accrual_end == date(2025, 8, 15)
    assert sched[0].payment_date == date(2025, 8, 18)
    # 2026-02-15 is Sunday -> Monday 2026-02-16
    assert sched[1].payment_date == date(2026, 2, 16)
    # 2026-08-15 is Saturday -> Monday 2026-08-17
    assert sched[2].payment_date == date(2026, 8, 17)


def test_amortizing_schedule_exact_face_sum() -> None:
    """Amortization repayments reduce outstanding principal and sum exactly to face."""
    third = Decimal("1") / Decimal("3")
    ts = _make_ts(
        face_value=Decimal("1000"),
        frequency=1,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        amortization_schedule=[
            (date(2026, 1, 15), third),
            (date(2027, 1, 15), third),
            (date(2028, 1, 15), third),
        ],
    )
    sched = generate_schedule(ts)
    assert len(sched) == 3
    assert sched[0].outstanding_principal == Decimal("1000")
    assert sched[1].outstanding_principal < Decimal("1000")
    assert sum(p.principal_repayment for p in sched) == Decimal("1000")
    assert sched[-1].outstanding_principal == sched[-1].principal_repayment


def test_step_up_and_mid_period_events() -> None:
    """Step-up changes coupon rates on effective date; mid-period split keeps pay date."""
    ts = _make_ts(
        frequency=1,
        coupon_rate=Decimal("0.04"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        step_up_schedule=[
            (date(2026, 1, 15), Decimal("0.05")),
            (date(2027, 7, 15), Decimal("0.07")),
        ],
        amortization_schedule=[
            (date(2026, 7, 15), Decimal("0.25")),
            (date(2028, 1, 15), Decimal("0.75")),
        ],
    )
    sched = generate_schedule(ts)
    # Year 1: [2025-01-15, 2026-01-15] rate 0.04, outstanding 1000
    assert sched[0].coupon_rate == Decimal("0.04")
    assert sched[0].principal_repayment == Decimal("0")
    # Year 2 split at 2026-07-15 (amort): rate 0.05, repayment 250 on 2026-07-15
    assert sched[1].accrual_end == date(2026, 7, 15)
    assert sched[1].payment_date == date(2026, 7, 15)
    assert sched[1].coupon_rate == Decimal("0.05")
    assert sched[1].principal_repayment == Decimal("250")
    # Post-amort: outstanding 750
    assert sched[2].outstanding_principal == Decimal("750")
    # Year 3 split at 2027-07-15 (step-up only): keeps coupon payment_date 2028-01-15
    assert sched[3].accrual_end == date(2027, 7, 15)
    assert sched[3].payment_date == date(2028, 1, 15)
    assert sched[3].coupon_rate == Decimal("0.05")
    assert sched[4].accrual_start == date(2027, 7, 15)
    assert sched[4].coupon_rate == Decimal("0.07")
    assert sched[4].principal_repayment == Decimal("750")
    assert sum(p.principal_repayment for p in sched) == Decimal("1000")

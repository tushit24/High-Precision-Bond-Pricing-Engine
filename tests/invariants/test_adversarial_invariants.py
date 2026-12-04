"""Adversarial edge-case invariants for BondForge pricing, schedules, and risk."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from bondforge import TermSheet
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.elasticity import risk_metrics_from_yield
from bondforge.fast import price_batch_from_yield
from bondforge.reference import price_from_yield
from bondforge.schedule import accrued_interest, generate_schedule
from bondforge.solver import yield_from_price


def _assert_core_invariants(ts: TermSheet, settle: date, ytm: Decimal) -> None:
    """Assert schedule conservation, round-trip, bump risk, and fast parity."""
    sched = generate_schedule(ts)
    assert sum((p.principal_repayment for p in sched), Decimal("0")) == ts.face_value

    bp = price_from_yield(ts, settle, ytm, schedule=sched)
    with localcontext(BONDFORGE_CONTEXT):
        assert abs(bp.dirty_price - (bp.clean_price + bp.accrued_interest)) <= Decimal("1e-30")

    # Monotonicity in yield
    bp_higher = price_from_yield(ts, settle, ytm + Decimal("0.01"), schedule=sched)
    assert bp.dirty_price > bp_higher.dirty_price

    # Fast vs reference parity (< 1e-9)
    fast = price_batch_from_yield([ts], [settle], [float(ytm)])
    assert abs(float(bp.clean_price) - float(fast.clean_price[0])) < 1e-9
    assert abs(float(bp.dirty_price) - float(fast.dirty_price[0])) < 1e-9

    # Round-trip price -> yield -> price <= 1e-8
    solved_y = yield_from_price(ts, settle, bp.clean_price, schedule=sched)
    repriced = price_from_yield(ts, settle, solved_y, schedule=sched)
    assert abs(repriced.clean_price - bp.clean_price) <= Decimal("1e-8")

    # Risk sanity
    rm = risk_metrics_from_yield(ts, settle, ytm, schedule=sched)
    assert rm.modified_duration > Decimal("0")
    assert rm.convexity > Decimal("0")


def test_feb_29_maturity_and_eom_invariants() -> None:
    """Feb-29 leap maturity with EOM=True/False satisfies all pricing invariants."""
    for eom in (True, False):
        ts = TermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.055"),
            frequency=2,
            day_count="ACT/ACT ICMA",
            issue_date=date(2024, 2, 29),
            maturity_date=date(2028, 2, 29),
            business_day_convention="modified_following",
            calendar="weekend",
            eom=eom,
        )
        sched = generate_schedule(ts)
        assert sched[-1].accrual_end == date(2028, 2, 29)
        assert accrued_interest(ts, date(2024, 8, 31 if eom else 29), schedule=sched) == Decimal(
            "0"
        )
        _assert_core_invariants(ts, date(2025, 3, 1), Decimal("0.06"))


def test_one_day_to_maturity_invariants() -> None:
    """One-day-to-maturity bond uses final simple period and satisfies all invariants."""
    ts = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count="ACT/365F",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
    )
    settle = ts.maturity_date - timedelta(days=1)
    _assert_core_invariants(ts, settle, Decimal("0.05"))


def test_issue_date_after_first_coupon_rejected() -> None:
    """TermSheet cleanly rejects issue_date on or after first_coupon_date."""
    with pytest.raises(ValidationError, match="first_coupon_date"):
        TermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            day_count="ACT/365F",
            issue_date=date(2025, 8, 1),
            first_coupon_date=date(2025, 7, 15),
            maturity_date=date(2030, 1, 15),
        )


def test_zero_percent_coupon_negative_and_100pct_yield() -> None:
    """0% coupon bond (coupon=0, freq=2 & freq=0) works at negative and 100% yields."""
    for freq in (0, 2):
        ts = TermSheet(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0"),
            frequency=freq,  # type: ignore[arg-type]
            day_count="ACT/365F",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            business_day_convention="unadjusted",
            calendar="weekend",
        )
        settle = date(2025, 7, 15)
        assert accrued_interest(ts, settle) == Decimal("0")
        assert price_from_yield(ts, settle, Decimal("0")).clean_price == Decimal("100")
        assert price_from_yield(ts, settle, Decimal("-0.05")).clean_price > Decimal("100")
        assert price_from_yield(ts, settle, Decimal("1.00")).clean_price < Decimal("100")
        _assert_core_invariants(ts, settle, Decimal("-0.05"))
        _assert_core_invariants(ts, settle, Decimal("1.00"))


def test_50_year_bond_and_monthly_frequency_invariants() -> None:
    """50-year semiannual (100 periods) and monthly (600 periods) bonds hold invariants."""
    semi_50y = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.045"),
        frequency=2,
        day_count="30/360 US",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2075, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
    )
    assert len(generate_schedule(semi_50y)) == 100
    assert abs(
        price_from_yield(semi_50y, date(2025, 1, 15), Decimal("0.045")).clean_pct
        - Decimal("100")
    ) < Decimal("1e-28")
    _assert_core_invariants(semi_50y, date(2025, 4, 15), Decimal("0.055"))

    monthly_50y = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        frequency=12,
        day_count="ACT/ACT ICMA",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2075, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
    )
    assert len(generate_schedule(monthly_50y)) == 600
    assert abs(
        price_from_yield(monthly_50y, date(2025, 1, 15), Decimal("0.06")).clean_pct
        - Decimal("100")
    ) < Decimal("1e-28")
    _assert_core_invariants(monthly_50y, date(2025, 3, 1), Decimal("0.07"))


def test_amortizing_with_short_and_long_stubs() -> None:
    """Amortizing bonds with short and long first stubs conserve principal and round-trip."""
    short_stub_amort = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count="ACT/ACT ICMA",
        issue_date=date(2025, 3, 10),
        maturity_date=date(2027, 7, 15),
        business_day_convention="following",
        calendar="INDIA",
        amortization_schedule=[
            (date(2026, 7, 15), Decimal("1") / Decimal("3")),
            (date(2027, 1, 15), Decimal("1") / Decimal("3")),
            (date(2027, 7, 15), Decimal("1") - Decimal("2") * (Decimal("1") / Decimal("3"))),
        ],
    )
    sched_s = generate_schedule(short_stub_amort)
    assert sched_s[0].is_stub is True
    _assert_core_invariants(short_stub_amort, date(2025, 5, 1), Decimal("0.075"))

    long_stub_amort = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count="30/360 US",
        issue_date=date(2024, 11, 1),
        first_coupon_date=date(2025, 7, 15),
        maturity_date=date(2028, 7, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
        amortization_schedule=[
            (date(2026, 7, 15), Decimal("0.4")),
            (date(2028, 7, 15), Decimal("0.6")),
        ],
    )
    sched_l = generate_schedule(long_stub_amort)
    assert sched_l[0].is_stub is True
    _assert_core_invariants(long_stub_amort, date(2025, 2, 1), Decimal("0.062"))

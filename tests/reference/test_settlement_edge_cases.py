"""Tests for settlement edge cases: holidays, maturity, after-maturity, and extreme yields."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest

from bondforge import TermSheet
from bondforge.curve import ZeroCurve, price_on_curve
from bondforge.elasticity import risk_metrics_from_yield
from bondforge.reference import price_from_yield
from bondforge.schedule import generate_schedule
from bondforge.solver import ConvergenceError, yield_from_price, z_spread_from_price


def _make_india_ts(**overrides: object) -> TermSheet:
    """Create a TermSheet using the India holiday calendar."""
    payload: dict[str, object] = {
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.07"),
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
        "issue_date": date(2025, 2, 15),
        "maturity_date": date(2027, 2, 15),
        "business_day_convention": "following",
        "calendar": "INDIA",
        "eom": False,
    }
    payload.update(overrides)
    return TermSheet(**payload)


def test_settlement_on_holiday_and_between_coupon_and_payment_date() -> None:
    """Holiday settlement prices cleanly; accrued is 0 on coupon date even if pay rolled."""
    ts = _make_india_ts()
    sched = generate_schedule(ts)
    # 2025-08-15 is Independence Day (holiday) AND a coupon accrual_end; payment rolls to Aug 18
    assert sched[0].accrual_end == date(2025, 8, 15)
    assert sched[0].payment_date == date(2025, 8, 18)

    on_holiday_cpn = price_from_yield(ts, date(2025, 8, 15), Decimal("0.07"), schedule=sched)
    assert on_holiday_cpn.accrued_interest == Decimal("0")
    assert abs(on_holiday_cpn.clean_pct - Decimal("100")) < Decimal("1e-28")

    # Settling on weekend Aug 16 (between accrual_end Aug 15 and rolled payment Aug 18)
    on_sat = price_from_yield(ts, date(2025, 8, 16), Decimal("0.065"), schedule=sched)
    assert on_sat.accrued_interest > Decimal("0")
    solved_y = yield_from_price(ts, date(2025, 8, 16), on_sat.clean_price, schedule=sched)
    assert abs(solved_y - Decimal("0.065")) <= Decimal("1e-11")

    curve = ZeroCurve([(Decimal("1"), Decimal("0.06")), (Decimal("3"), Decimal("0.07"))])
    curve_px = price_on_curve(ts, date(2025, 8, 15), curve, schedule=sched)
    z = z_spread_from_price(ts, date(2025, 8, 15), curve, curve_px.clean_price, schedule=sched)
    assert abs(z) <= Decimal("1e-11")


def test_settlement_at_maturity() -> None:
    """At maturity_date, prices/risk are zero and solvers raise ConvergenceError."""
    ts = _make_india_ts()
    curve = ZeroCurve([(Decimal("1"), Decimal("0.05"))])

    bp = price_from_yield(ts, ts.maturity_date, Decimal("0.05"))
    cp = price_on_curve(ts, ts.maturity_date, curve)
    rm = risk_metrics_from_yield(ts, ts.maturity_date, Decimal("0.05"))
    assert bp.clean_price == bp.dirty_price == bp.accrued_interest == Decimal("0")
    assert cp.clean_price == cp.dirty_price == cp.accrued_interest == Decimal("0")
    assert rm.dirty_price == rm.modified_duration == rm.convexity == rm.dv01 == Decimal("0")

    with pytest.raises(ConvergenceError):
        yield_from_price(ts, ts.maturity_date, Decimal("1000"))
    with pytest.raises(ConvergenceError):
        z_spread_from_price(ts, ts.maturity_date, curve, Decimal("1000"))


def test_settlement_after_maturity_or_before_issue_raises() -> None:
    """Settlement after maturity or before issue raises ValueError across all entry points."""
    ts = _make_india_ts()
    curve = ZeroCurve([(Decimal("1"), Decimal("0.05"))])
    for bad_date in (ts.maturity_date + timedelta(days=1), ts.issue_date - timedelta(days=1)):
        with pytest.raises(ValueError, match="settlement_date"):
            price_from_yield(ts, bad_date, Decimal("0.05"))
        with pytest.raises(ValueError, match="settlement_date"):
            yield_from_price(ts, bad_date, Decimal("1000"))
        with pytest.raises(ValueError, match="settlement_date"):
            risk_metrics_from_yield(ts, bad_date, Decimal("0.05"))
        with pytest.raises(ValueError, match="settlement_date"):
            price_on_curve(ts, bad_date, curve)
        with pytest.raises(ValueError, match="settlement_date"):
            z_spread_from_price(ts, bad_date, curve, Decimal("1000"))


def test_extreme_high_negative_and_out_of_domain_yields() -> None:
    """Engine prices/solves very high (500%) and negative (-50%) yields; rejects <= -f."""
    ts = _make_india_ts()
    settle = date(2025, 5, 1)
    for ytm in (Decimal("-0.50"), Decimal("5.00")):
        priced = price_from_yield(ts, settle, ytm)
        solved = yield_from_price(ts, settle, priced.clean_price)
        assert abs(solved - ytm) <= Decimal("1e-11")

    with pytest.raises(ValueError, match="domain error"):
        price_from_yield(ts, settle, Decimal("-2.0"))

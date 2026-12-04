"""Tests for bracketed Newton-bisection YTM solver and ConvergenceError handling."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondforge import TermSheet
from bondforge.reference import price_from_yield
from bondforge.solver import ConvergenceError, yield_from_price


def _make_ts(**overrides: object) -> TermSheet:
    """Create a baseline TermSheet for YTM solver tests."""
    payload: dict[str, object] = {
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2030, 1, 15),
        "business_day_convention": "unadjusted",
        "calendar": "weekend",
        "eom": False,
    }
    payload.update(overrides)
    return TermSheet(**payload)


@pytest.mark.parametrize(
    "ytm",
    [
        Decimal("-0.35"),
        Decimal("-0.05"),
        Decimal("0"),
        Decimal("0.06"),
        Decimal("0.15"),
        Decimal("0.85"),
        Decimal("2.50"),
    ],
)
def test_round_trip_across_yield_regimes(ytm: Decimal) -> None:
    """price -> yield -> price round-trips within <= 1e-8 across negative, zero, and high YTMs."""
    ts = _make_ts()
    settle = date(2025, 4, 10)
    priced = price_from_yield(ts, settle, ytm)
    solved_y = yield_from_price(ts, settle, priced.clean_price)
    repriced = price_from_yield(ts, settle, solved_y)
    assert abs(solved_y - ytm) <= Decimal("1e-11")
    assert abs(repriced.clean_price - priced.clean_price) <= Decimal("1e-8")
    assert abs(repriced.dirty_price - priced.dirty_price) <= Decimal("1e-8")

    # Solving from dirty_price directly matches solving from clean_price
    solved_dirty = yield_from_price(ts, settle, dirty_price=priced.dirty_price)
    assert abs(solved_dirty - ytm) <= Decimal("1e-11")


def test_round_trip_zero_coupon_stub_amortizing_ex_coupon_and_final_period() -> None:
    """Solver round-trips zero-coupon, final partial period, amortizing, and ex-coupon bonds."""
    cases = [
        (
            _make_ts(frequency=0, coupon_rate=0, day_count="ACT/365F"),
            date(2026, 6, 1),
            Decimal("0.075"),
        ),
        (
            _make_ts(issue_date=date(2025, 1, 15), maturity_date=date(2025, 7, 15)),
            date(2025, 5, 1),
            Decimal("-0.02"),
        ),
        (
            _make_ts(
                issue_date=date(2024, 11, 15),
                first_coupon_date=date(2025, 7, 15),
                ex_coupon_days=7,
            ),
            date(2025, 7, 10),
            Decimal("0.0525"),
        ),
        (
            _make_ts(
                frequency=1,
                day_count="30/360 US",
                issue_date=date(2025, 1, 15),
                maturity_date=date(2028, 1, 15),
                amortization_schedule=[
                    (date(2026, 1, 15), Decimal("0.25")),
                    (date(2027, 1, 15), Decimal("0.25")),
                    (date(2028, 1, 15), Decimal("0.50")),
                ],
                step_up_schedule=[(date(2027, 1, 15), Decimal("0.08"))],
            ),
            date(2025, 9, 1),
            Decimal("0.068"),
        ),
    ]
    for ts, settle, ytm in cases:
        priced = price_from_yield(ts, settle, ytm)
        solved = yield_from_price(ts, settle, priced.clean_price)
        repriced = price_from_yield(ts, settle, solved)
        assert abs(solved - ytm) <= Decimal("1e-11")
        assert abs(repriced.clean_price - priced.clean_price) <= Decimal("1e-8")


def test_convergence_error_and_invalid_inputs() -> None:
    """Insufficient iterations or zero-sensitivity settlements raise ConvergenceError."""
    ts = _make_ts()
    priced = price_from_yield(ts, date(2025, 4, 10), Decimal("0.25"))
    with pytest.raises(ConvergenceError, match="failed to converge"):
        yield_from_price(ts, date(2025, 4, 10), priced.clean_price, max_iter=1)

    with pytest.raises(ConvergenceError, match="No future cash flows"):
        yield_from_price(ts, ts.maturity_date, Decimal("1000"))

    ts_30 = _make_ts(
        day_count="30/360 US",
        issue_date=date(2025, 1, 31),
        maturity_date=date(2025, 3, 31),
    )
    with pytest.raises(ConvergenceError, match="Zero remaining period"):
        yield_from_price(ts_30, date(2025, 3, 30), Decimal("1000"))

    with pytest.raises(ValueError, match="exactly one"):
        yield_from_price(ts, date(2025, 4, 10))
    with pytest.raises(ValueError, match="strictly positive"):
        yield_from_price(ts, date(2025, 4, 10), dirty_price=Decimal("-10"))

"""Tests for reference Decimal price_from_yield (par, monotonicity, pull-to-par)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from bondforge import TermSheet
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.reference import price_from_yield
from bondforge.schedule import generate_schedule


def _make_ts(**overrides: object) -> TermSheet:
    """Create a baseline TermSheet for reference pricing tests."""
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


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("day_count", ["ACT/ACT ICMA", "30/360 US", "30E/360"])
def test_par_bond_prices_at_100_on_coupon_dates(freq: int, day_count: str) -> None:
    """When ytm == coupon_rate on coupon dates, clean and dirty price equal 100% par."""
    ts = _make_ts(frequency=freq, day_count=day_count)
    sched = generate_schedule(ts)
    for settle in [ts.issue_date, sched[0].accrual_end, sched[2].accrual_end]:
        res = price_from_yield(ts, settle, Decimal("0.06"), schedule=sched)
        assert res.accrued_interest == Decimal("0")
        assert abs(res.clean_pct - Decimal("100")) < Decimal("1e-28")
        assert abs(res.dirty_pct - Decimal("100")) < Decimal("1e-28")


def test_par_bond_ex_coupon_in_final_period_is_100() -> None:
    """Ex-coupon bond in final period excludes upcoming coupon and uses negative AI."""
    ts = _make_ts(
        issue_date=date(2025, 1, 15),
        maturity_date=date(2025, 7, 15),
        ex_coupon_days=7,
    )
    res = price_from_yield(ts, date(2025, 7, 10), Decimal("0.06"))
    with localcontext(BONDFORGE_CONTEXT):
        w = Decimal(5) / Decimal(181)
        expected_dirty = Decimal("1000") / (Decimal("1") + w * Decimal("0.03"))
        expected_ai = -Decimal("1000") * Decimal("0.06") * (Decimal(5) / Decimal(362))
        expected_clean = expected_dirty - expected_ai
    assert res.accrued_interest == expected_ai
    assert res.dirty_price == expected_dirty
    assert res.clean_price == expected_clean
    assert abs(res.clean_pct - Decimal("100")) < Decimal("1e-4")


def test_price_strictly_monotonic_decreasing_in_yield() -> None:
    """Dirty and clean prices decrease monotonically from negative to very high yields."""
    ts = _make_ts()
    yields = [
        Decimal("-0.03"),
        Decimal("0"),
        Decimal("0.03"),
        Decimal("0.06"),
        Decimal("0.15"),
        Decimal("0.60"),
    ]
    prices = [price_from_yield(ts, date(2025, 4, 1), y) for y in yields]
    for earlier, later in zip(prices, prices[1:], strict=False):
        assert earlier.dirty_price > later.dirty_price
        assert earlier.clean_price > later.clean_price


def test_pull_to_par_premium_discount_and_zero_coupon() -> None:
    """Clean prices converge monotonically toward 100 across coupon dates to maturity."""
    prem = _make_ts(coupon_rate=Decimal("0.08"))
    disc = _make_ts(coupon_rate=Decimal("0.03"))
    sched = generate_schedule(prem)
    coupon_dates = [prem.issue_date] + [p.accrual_end for p in sched[:-1]]

    prem_clean = [price_from_yield(prem, d, Decimal("0.05")).clean_pct for d in coupon_dates]
    disc_clean = [price_from_yield(disc, d, Decimal("0.05")).clean_pct for d in coupon_dates]
    assert all(p > Decimal("100") for p in prem_clean)
    assert all(p < Decimal("100") for p in disc_clean)
    assert prem_clean == sorted(prem_clean, reverse=True)
    assert disc_clean == sorted(disc_clean)

    zcb = _make_ts(frequency=0, coupon_rate=0, day_count="ACT/365F")
    zcb_dates = [date(2025, 1, 15), date(2027, 1, 15), date(2029, 1, 15), date(2029, 12, 15)]
    zcb_clean = [price_from_yield(zcb, d, Decimal("0.05")).clean_pct for d in zcb_dates]
    assert zcb_clean == sorted(zcb_clean)
    assert zcb_clean[-1] > Decimal("99") and zcb_clean[-1] < Decimal("100")


def test_final_partial_period_and_amortizing_pricing() -> None:
    """Final partial period uses simple discounting; amortizing sums discounted flows."""
    ts = _make_ts(issue_date=date(2025, 1, 15), maturity_date=date(2025, 7, 15))
    settle = date(2025, 4, 15)  # 91 days remaining out of 181
    res = price_from_yield(ts, settle, Decimal("0.08"))
    with localcontext(BONDFORGE_CONTEXT):
        w = Decimal(91) / Decimal(181)
        expected_dirty = Decimal("1030") / (Decimal("1") + w * Decimal("0.04"))
    assert abs(res.dirty_price - expected_dirty) < Decimal("1e-28")

    amort = _make_ts(
        frequency=1,
        coupon_rate=Decimal("0.06"),
        day_count="30/360 US",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        amortization_schedule=[
            (date(2026, 1, 15), Decimal("0.4")),
            (date(2027, 1, 15), Decimal("0.6")),
        ],
    )
    # At y == coupon_rate == 6%, an amortizing bond on a coupon date also prices at par!
    amort_res = price_from_yield(amort, date(2025, 1, 15), Decimal("0.06"))
    assert abs(amort_res.clean_pct - Decimal("100")) < Decimal("1e-28")

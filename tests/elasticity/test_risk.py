"""Tests for analytical duration, convexity, and DV01 against central-difference bumps."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from bondforge import TermSheet
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.elasticity import risk_metrics_from_yield
from bondforge.reference import price_from_yield


def _make_ts(**overrides: object) -> TermSheet:
    """Create a baseline TermSheet for risk tests."""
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
    ("overrides", "settle", "ytm"),
    [
        ({}, date(2025, 4, 15), Decimal("0.05")),
        ({}, date(2025, 1, 15), Decimal("-0.02")),
        (
            {"frequency": 0, "coupon_rate": 0, "day_count": "ACT/365F"},
            date(2026, 1, 15),
            Decimal("0.07"),
        ),
        (
            {"issue_date": date(2025, 1, 15), "maturity_date": date(2025, 7, 15)},
            date(2025, 4, 15),
            Decimal("0.06"),
        ),
        (
            {
                "frequency": 1,
                "day_count": "30/360 US",
                "issue_date": date(2025, 1, 15),
                "maturity_date": date(2028, 1, 15),
                "amortization_schedule": [
                    (date(2026, 1, 15), Decimal("0.4")),
                    (date(2028, 1, 15), Decimal("0.6")),
                ],
            },
            date(2025, 6, 15),
            Decimal("0.045"),
        ),
    ],
)
def test_analytical_risk_matches_central_difference_bumps(
    overrides: dict[str, object],
    settle: date,
    ytm: Decimal,
) -> None:
    """Analytical modified duration, convexity, and DV01 match central-difference bumps."""
    ts = _make_ts(**overrides)
    metrics = risk_metrics_from_yield(ts, settle, ytm)

    h = Decimal("1e-6")
    bp = Decimal("1e-4")
    with localcontext(BONDFORGE_CONTEXT):
        p0 = price_from_yield(ts, settle, ytm).dirty_price
        p_up = price_from_yield(ts, settle, ytm + h).dirty_price
        p_dn = price_from_yield(ts, settle, ytm - h).dirty_price
        bump_mod_dur = -(p_up - p_dn) / (Decimal("2") * h * p0)
        bump_conv = (p_up - Decimal("2") * p0 + p_dn) / (h * h * p0)

        p_bp_up = price_from_yield(ts, settle, ytm + bp).dirty_price
        p_bp_dn = price_from_yield(ts, settle, ytm - bp).dirty_price
        bump_dv01 = (p_bp_dn - p_bp_up) / Decimal("2")

    assert metrics.dirty_price == p0
    assert abs(metrics.modified_duration - bump_mod_dur) < Decimal("1e-9")
    assert abs(metrics.convexity - bump_conv) < Decimal("1e-6")
    assert abs(metrics.dv01 - bump_dv01) < Decimal("1e-5")


def test_zero_coupon_macaulay_duration_equals_maturity() -> None:
    """Zero-coupon Macaulay duration equals time to maturity in years."""
    ts = _make_ts(
        frequency=0,
        coupon_rate=0,
        day_count="ACT/365F",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
    )
    metrics = risk_metrics_from_yield(ts, date(2025, 1, 1), Decimal("0.05"))
    with localcontext(BONDFORGE_CONTEXT):
        expected_years = Decimal((date(2030, 1, 1) - date(2025, 1, 1)).days) / Decimal(365)
        assert abs(metrics.macaulay_duration - expected_years) < Decimal("1e-32")
    assert metrics.macaulay_duration > metrics.modified_duration > Decimal("0")
    assert metrics.convexity > Decimal("0")


def test_risk_metrics_at_maturity_are_zero() -> None:
    """At maturity_date with no future cash flows, all risk metrics are zero."""
    ts = _make_ts()
    metrics = risk_metrics_from_yield(ts, ts.maturity_date, Decimal("0.05"))
    assert metrics.dirty_price == Decimal("0")
    assert metrics.macaulay_duration == Decimal("0")
    assert metrics.modified_duration == Decimal("0")
    assert metrics.convexity == Decimal("0")
    assert metrics.dv01 == Decimal("0")

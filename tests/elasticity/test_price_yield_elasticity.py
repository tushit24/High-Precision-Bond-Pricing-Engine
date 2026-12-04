"""Tests for analytical price-yield elasticity against central-difference bumps."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from bondforge import TermSheet
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.elasticity import price_yield_elasticity
from bondforge.reference import price_from_yield


def _make_ts(**overrides: object) -> TermSheet:
    """Create a baseline TermSheet for elasticity tests."""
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
        ({}, date(2025, 4, 15), Decimal("-0.02")),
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
    ],
)
def test_price_yield_elasticity_matches_central_bump(
    overrides: dict[str, object],
    settle: date,
    ytm: Decimal,
) -> None:
    """Analytical -ModDuration * y matches relative-yield central-difference bump."""
    ts = _make_ts(**overrides)
    res = price_yield_elasticity(ts, settle, ytm)
    h = Decimal("1e-6")
    with localcontext(BONDFORGE_CONTEXT):
        p0 = price_from_yield(ts, settle, ytm).dirty_price
        p_up = price_from_yield(ts, settle, ytm * (Decimal("1") + h)).dirty_price
        p_dn = price_from_yield(ts, settle, ytm * (Decimal("1") - h)).dirty_price
        bump_elast = (p_up - p_dn) / (Decimal("2") * h * p0)
        assert res.elasticity == -res.modified_duration * ytm
        assert abs(res.elasticity - bump_elast) < Decimal("1e-9")


def test_price_yield_elasticity_at_zero_yield_is_zero() -> None:
    """At ytm == 0, analytical price-yield elasticity equals zero."""
    ts = _make_ts()
    res = price_yield_elasticity(ts, date(2025, 4, 15), Decimal("0"))
    assert res.elasticity == Decimal("0")
    assert res.modified_duration > Decimal("0")

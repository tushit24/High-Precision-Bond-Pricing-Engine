"""Tests for ZeroCurve interpolation, curve discounting, and Z-spread solver."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from bondforge import TermSheet
from bondforge.curve import ZeroCurve, price_on_curve
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.reference import price_from_yield
from bondforge.solver import ConvergenceError, z_spread_from_price


def _make_ts(**overrides: object) -> TermSheet:
    """Create a baseline TermSheet for curve and Z-spread tests."""
    payload: dict[str, object] = {
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "business_day_convention": "unadjusted",
        "calendar": "weekend",
        "eom": False,
    }
    payload.update(overrides)
    return TermSheet(**payload)


def test_zero_curve_linear_zero_vs_log_linear_df() -> None:
    """linear_zero interpolates rates linearly; log_linear_df interpolates ln(DF) linearly."""
    pts = [(Decimal("1"), Decimal("0.04")), (Decimal("3"), Decimal("0.06"))]
    lin_curve = ZeroCurve(pts, interpolation="linear_zero", compounding="continuous")
    log_curve = ZeroCurve(pts, interpolation="log_linear_df", compounding="continuous")

    with localcontext(BONDFORGE_CONTEXT):
        # At midpoint t = 2: linear_zero gives r(2) = 0.05 -> DF = exp(-0.10)
        assert abs(lin_curve.zero_rate(Decimal("2")) - Decimal("0.05")) < Decimal("1e-30")
        assert abs(lin_curve.discount_factor(Decimal("2")) - Decimal("-0.10").exp()) < Decimal(
            "1e-30"
        )
        # log_linear_df at t = 2: ln DF(2) = 0.5*(-0.04 + -0.18) = -0.11 -> r(2) = 0.055
        assert abs(log_curve.discount_factor(Decimal("2")) - Decimal("-0.11").exp()) < Decimal(
            "1e-30"
        )
        assert abs(log_curve.zero_rate(Decimal("2")) - Decimal("0.055")) < Decimal("1e-30")

    # Extrapolation outside bounds stays flat at endpoint rates; DF(0) == 1
    assert lin_curve.discount_factor(0) == Decimal("1")
    assert lin_curve.zero_rate(Decimal("0.25")) == Decimal("0.04")
    assert log_curve.zero_rate(Decimal("10")) == Decimal("0.06")


def test_curve_pricing_and_z_spread_round_trip() -> None:
    """Priced on curve + z-spread round-trips cleanly for continuous and periodic curves."""
    ts = _make_ts()
    settle = date(2025, 4, 15)
    pts = [
        (Decimal("0.5"), Decimal("0.040")),
        (Decimal("2.0"), Decimal("0.048")),
        (Decimal("5.0"), Decimal("0.055")),
    ]
    for interp in ("linear_zero", "log_linear_df"):
        for comp in ("continuous", "semiannual"):
            curve = ZeroCurve(pts, interpolation=interp, compounding=comp)  # type: ignore[arg-type]
            for spread in (Decimal("-0.005"), Decimal("0"), Decimal("0.015"), Decimal("0.08")):
                priced = price_on_curve(ts, settle, curve, z_spread=spread)
                solved_z = z_spread_from_price(ts, settle, curve, priced.clean_price)
                assert abs(solved_z - spread) <= Decimal("1e-11")


def test_flat_curve_z_spread_matches_ytm_minus_curve_rate() -> None:
    """On a flat semiannual curve, Z-spread for a zero-coupon bond equals YTM - curve_rate."""
    zcb = _make_ts(frequency=0, coupon_rate=0, day_count="ACT/365F")
    settle = date(2025, 1, 15)
    flat_curve = ZeroCurve(
        [(Decimal("1"), Decimal("0.04")), (Decimal("5"), Decimal("0.04"))],
        compounding="semiannual",
        day_count="ACT/365F",
    )
    priced = price_from_yield(zcb, settle, Decimal("0.065"))
    solved_z = z_spread_from_price(zcb, settle, flat_curve, priced.clean_price)
    assert abs(solved_z - Decimal("0.025")) <= Decimal("1e-11")


def test_z_spread_convergence_and_validation_errors() -> None:
    """Z-spread raises ConvergenceError when max_iter insufficient or at maturity."""
    ts = _make_ts()
    curve = ZeroCurve([(Decimal("1"), Decimal("0.05"))])
    priced = price_on_curve(ts, date(2025, 4, 15), curve, z_spread=Decimal("0.20"))
    with pytest.raises(ConvergenceError):
        z_spread_from_price(ts, date(2025, 4, 15), curve, priced.clean_price, max_iter=1)
    with pytest.raises(ConvergenceError):
        z_spread_from_price(ts, ts.maturity_date, curve, Decimal("1000"))
    with pytest.raises(ValueError, match="strictly increasing"):
        ZeroCurve([(Decimal("2"), Decimal("0.04")), (Decimal("1"), Decimal("0.05"))])

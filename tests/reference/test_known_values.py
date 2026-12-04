"""Independently derived textbook known-value tests for reference pricing and accrued."""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

from bondforge import TermSheet
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.reference import price_from_yield
from bondforge.schedule import accrued_interest


def test_known_value_bullet_5y_semiannual_at_8pct() -> None:
    """Bullet bond: face=100, 10% semi-annual, 5Y left, 30/360, yield=8% -> 108.1109.

    Hand derivation:
        Semi-annual coupon C = 100 * 0.10 / 2 = 5.0
        Semi-annual yield r = 0.08 / 2 = 0.04, N = 10 periods.
        Annuity(4%, 10) = (1 - 1.04^-10) / 0.04 = 8.11089577935501...
        P = 5 * 8.11089577935501 + 100 / 1.04^10
          = 40.554478896775... + 67.556416882575...
          = 108.110895779... -> 108.1109 (4 dp).
    """
    ts = TermSheet(
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.10"),
        frequency=2,
        day_count="30/360 US",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
    )
    res = price_from_yield(ts, date(2025, 1, 15), Decimal("0.08"))
    with localcontext(BONDFORGE_CONTEXT):
        r = Decimal("0.04")
        discount_10 = Decimal("1") / (Decimal("1") + r) ** 10
        annuity = (Decimal("1") - discount_10) / r
        hand_price = Decimal("5") * annuity + Decimal("100") * discount_10

    assert res.accrued_interest == Decimal("0")
    assert abs(res.clean_price - hand_price) < Decimal("1e-30")
    assert res.clean_price.quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN) == Decimal(
        "108.1109"
    )


def test_known_value_bullet_5y_semiannual_par_at_10pct() -> None:
    """Same 10% semi-annual 5Y bond at yield 10% prices at exactly 100.

    Hand derivation:
        C = 5, r = 0.05, N = 10.
        P = 5 * (1 - 1.05^-10)/0.05 + 100 * 1.05^-10
          = 100 * (1 - 1.05^-10) + 100 * 1.05^-10 = 100 exactly.
    """
    ts = TermSheet(
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.10"),
        frequency=2,
        day_count="30/360 US",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
    )
    res = price_from_yield(ts, date(2025, 1, 15), Decimal("0.10"))
    assert res.accrued_interest == Decimal("0")
    assert res.clean_price == Decimal("100")
    assert res.dirty_price == Decimal("100")


def test_known_value_zero_coupon_3y_annual_at_6pct() -> None:
    """Zero-coupon: face=100, 3Y, annual compounding, yield=6% -> 83.9619.

    Hand derivation:
        P = 100 / 1.06^3 = 100 / 1.191016 = 83.96192830323018... -> 83.9619 (4 dp).
    """
    ts = TermSheet(
        face_value=Decimal("100"),
        coupon_rate=Decimal("0"),
        frequency=0,
        day_count="ACT/365F",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),  # 3 * 365 = 1095 days -> exact 3.0 years
        business_day_convention="unadjusted",
        calendar="weekend",
    )
    res = price_from_yield(ts, date(2025, 1, 15), Decimal("0.06"), compounding_frequency=1)
    with localcontext(BONDFORGE_CONTEXT):
        hand_price = Decimal("100") / (Decimal("1.06") ** 3)

    assert res.accrued_interest == Decimal("0")
    assert abs(res.clean_price - hand_price) < Decimal("1e-30")
    assert res.clean_price.quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN) == Decimal(
        "83.9619"
    )


def test_known_value_accrued_interest_61_days_30_360() -> None:
    """Accrued: 8% semiannual 30/360, 61 days after last coupon -> 100 * 0.04 * (61/180).

    Hand derivation:
        Last coupon 2025-01-15, settlement 2025-03-16 -> 30*(3 - 1) + (16 - 15) = 61 days.
        Semi-annual coupon = 100 * 0.08 / 2 = 4.0; period = 180 days (30/360).
        AI = 100 * (0.08 / 2) * (61 / 180) = 244 / 180 = 61 / 45 = 1.355555...
    """
    ts = TermSheet(
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count="30/360 US",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
    )
    ai = accrued_interest(ts, date(2025, 3, 16))
    with localcontext(BONDFORGE_CONTEXT):
        hand_ai = Decimal("100") * (Decimal("0.08") / Decimal("2")) * (Decimal(61) / Decimal(180))

    assert abs(ai - hand_ai) < Decimal("1e-32")
    assert ai.quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN) == Decimal("1.3556")

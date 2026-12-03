"""Tests for accrued interest and ex-coupon window calculations."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

from bondforge import TermSheet
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.schedule import (
    accrued_interest,
    generate_schedule,
    is_ex_coupon,
    settlement_date_from_trade,
)


def _make_ts(**overrides: object) -> TermSheet:
    """Create a valid baseline TermSheet for accrued interest tests."""
    payload: dict[str, object] = {
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2027, 1, 15),
        "business_day_convention": "following",
        "calendar": "INDIA",
        "eom": False,
        "ex_coupon_days": 0,
        "settlement_lag_days": 2,
    }
    payload.update(overrides)
    return TermSheet(**payload)


def test_accrued_interest_boundaries_and_zero_coupon() -> None:
    """Accrued interest is 0 on issue, coupon dates, maturity, and for zero-coupon."""
    ts = _make_ts()
    assert accrued_interest(ts, date(2025, 1, 15)) == Decimal("0")
    assert accrued_interest(ts, date(2025, 7, 15)) == Decimal("0")
    assert accrued_interest(ts, date(2027, 1, 15)) == Decimal("0")
    assert accrued_interest(ts, date(2028, 1, 15)) == Decimal("0")

    zcb = _make_ts(frequency=0, coupon_rate=0)
    assert accrued_interest(zcb, date(2025, 6, 1)) == Decimal("0")


def test_cum_coupon_and_ex_coupon_identity() -> None:
    """Cum-coupon AI - Ex-coupon AI equals full period coupon for additive conventions."""
    ts = _make_ts(day_count="ACT/ACT ICMA", ex_coupon_days=7)
    # Period [2025-01-15, 2025-07-15] -> 181 days, coupon = 30.00
    ex_start = date(2025, 7, 8)
    assert not is_ex_coupon(date(2025, 7, 15), date(2025, 7, 7), 7)
    assert is_ex_coupon(date(2025, 7, 15), ex_start, 7)

    with localcontext(BONDFORGE_CONTEXT):
        cum_ai = accrued_interest(ts, ex_start - (ex_start - date(2025, 7, 7)))
        assert cum_ai == Decimal("1000") * Decimal("0.06") * (
            Decimal(173) / Decimal(362)
        )
        ex_ai = accrued_interest(ts, ex_start)
        assert ex_ai == -Decimal("1000") * Decimal("0.06") * (Decimal(7) / Decimal(362))
        # On the day before ex-coupon vs ex-coupon day:
        # AI_cum(d) + (-AI_ex(d)) = full coupon = 30
        ts_no_ex = _make_ts(day_count="ACT/ACT ICMA", ex_coupon_days=0)
        cum_on_ex_day = accrued_interest(ts_no_ex, ex_start)
        assert cum_on_ex_day - ex_ai == Decimal("30")


def test_accrued_with_amortization_and_mid_period_step_up() -> None:
    """Accrued uses post-amortization principal and aggregates mid-period step-up cycles."""
    ts = _make_ts(
        frequency=1,
        coupon_rate=Decimal("0.04"),
        day_count="ACT/365F",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        amortization_schedule=[
            (date(2026, 1, 15), Decimal("0.5")),
            (date(2027, 1, 15), Decimal("0.5")),
        ],
        step_up_schedule=[(date(2026, 7, 15), Decimal("0.08"))],
    )
    sched = generate_schedule(ts)
    # On 2026-10-15: outstanding is 500; [2026-01-15, 2026-07-15] (181d) @ 4% +
    # [2026-07-15, 2026-10-15] (92d) @ 8%
    with localcontext(BONDFORGE_CONTEXT):
        expected = Decimal("500") * (
            Decimal("0.04") * Decimal(181) / Decimal(365)
            + Decimal("0.08") * Decimal(92) / Decimal(365)
        )
    assert accrued_interest(ts, date(2026, 10, 15), schedule=sched) == expected


def test_settlement_date_from_trade() -> None:
    """Settlement lag shifts trade date by business days under the bond calendar."""
    ts = _make_ts(calendar="INDIA", settlement_lag_days=2)
    assert settlement_date_from_trade(date(2025, 8, 14), ts) == date(2025, 8, 19)

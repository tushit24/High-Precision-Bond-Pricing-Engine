"""Cross-check BondForge reference engine against QuantLib (dev dependency)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

ql = pytest.importorskip("QuantLib")

from bondforge import TermSheet  # noqa: E402
from bondforge.elasticity import risk_metrics_from_yield  # noqa: E402
from bondforge.reference import price_from_yield  # noqa: E402
from bondforge.solver import yield_from_price  # noqa: E402


def _to_ql_date(dt: date) -> ql.Date:
    """Convert Python date to QuantLib.Date."""
    return ql.Date(dt.day, dt.month, dt.year)


def _to_ql_freq(freq: int) -> int:
    """Map integer frequency to QuantLib Frequency enum."""
    return {
        1: ql.Annual,
        2: ql.Semiannual,
        4: ql.Quarterly,
        12: ql.Monthly,
    }[freq]


def _to_ql_day_count(name: str, ql_sched: ql.Schedule | None = None) -> ql.DayCounter:
    """Map BondForge day-count name to QuantLib DayCounter."""
    if name == "ACT/360":
        return ql.Actual360()
    if name == "ACT/365F":
        return ql.Actual365Fixed()
    if name == "30/360 US":
        return ql.Thirty360(ql.Thirty360.USA)
    if name == "30E/360":
        return ql.Thirty360(ql.Thirty360.European)
    if name == "ACT/ACT ISDA":
        return ql.ActualActual(ql.ActualActual.ISDA)
    if name == "ACT/ACT ICMA":
        if ql_sched is None:
            return ql.ActualActual(ql.ActualActual.ISMA)
        return ql.ActualActual(ql.ActualActual.ISMA, ql_sched)
    raise ValueError(f"Unsupported day count in QuantLib parity helper: {name}")


def _build_ql_fixed_bond(
    ts: TermSheet,
) -> tuple[ql.FixedRateBond, ql.DayCounter, int]:
    """Construct matching QuantLib FixedRateBond from a BondForge TermSheet."""
    ql_freq = _to_ql_freq(ts.frequency)
    cal = ql.WeekendsOnly() if ts.calendar == "weekend" else ql.NullCalendar()
    bdc = {
        "unadjusted": ql.Unadjusted,
        "following": ql.Following,
        "modified_following": ql.ModifiedFollowing,
        "preceding": ql.Preceding,
    }[ts.business_day_convention]
    first_cpn = _to_ql_date(ts.first_coupon_date) if ts.first_coupon_date else ql.Date()
    ql_sched = ql.Schedule(
        _to_ql_date(ts.issue_date),
        _to_ql_date(ts.maturity_date),
        ql.Period(ql_freq),
        cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        ts.eom,
        first_cpn,
    )
    ql_dc = _to_ql_day_count(ts.day_count, ql_sched)
    ex_period = ql.Period(ts.ex_coupon_days, ql.Days) if ts.ex_coupon_days > 0 else ql.Period()
    bond = ql.FixedRateBond(
        0,
        float(ts.face_value),
        ql_sched,
        [float(ts.coupon_rate)],
        ql_dc,
        bdc,
        100.0,
        _to_ql_date(ts.issue_date),
        cal,
        ex_period,
        ql.NullCalendar(),
        ql.Unadjusted,
    )
    return bond, ql_dc, ql_freq


@pytest.mark.parametrize(
    "day_count",
    ["ACT/360", "ACT/365F", "30/360 US", "30E/360", "ACT/ACT ISDA", "ACT/ACT ICMA"],
)
@pytest.mark.parametrize("freq", [1, 2, 4])
def test_quantlib_parity_accrued_all_day_counts(day_count: str, freq: int) -> None:
    """Accrued interest matches QuantLib accruedAmount <= 1e-12 across all 6 day counts."""
    ts = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.0625"),
        frequency=freq,  # type: ignore[arg-type]
        day_count=day_count,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
        eom=False,
    )
    settle = date(2025, 4, 10)
    ql_settle = _to_ql_date(settle)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_bond, _, _ = _build_ql_fixed_bond(ts)

    ql_acc = ql_bond.accruedAmount(ql_settle)
    bf_px = price_from_yield(ts, settle, 0.054)
    bf_acc_pct = float(bf_px.accrued_interest) * 100.0 / float(ts.face_value)
    assert abs(bf_acc_pct - ql_acc) < 1e-12


@pytest.mark.parametrize("day_count", ["30/360 US", "30E/360", "ACT/ACT ICMA"])
@pytest.mark.parametrize("freq", [1, 2, 4])
def test_quantlib_parity_fixed_bonds(day_count: str, freq: int) -> None:
    """Clean/dirty/accrued, YTM, duration, and convexity match QuantLib <= 1e-6."""
    ts = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.0625"),
        frequency=freq,  # type: ignore[arg-type]
        day_count=day_count,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
        eom=False,
    )
    settle = date(2025, 4, 10)
    ytm = 0.054
    ql_settle = _to_ql_date(settle)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_bond, ql_dc, ql_freq = _build_ql_fixed_bond(ts)

    ql_clean = ql_bond.cleanPrice(ytm, ql_dc, ql.CompoundedThenSimple, ql_freq, ql_settle)
    ql_dirty = ql_bond.dirtyPrice(ytm, ql_dc, ql.CompoundedThenSimple, ql_freq, ql_settle)
    ql_acc = ql_bond.accruedAmount(ql_settle)
    ql_ytm = ql_bond.bondYield(
        ql.BondPrice(ql_clean, ql.BondPrice.Clean),
        ql_dc,
        ql.CompoundedThenSimple,
        ql_freq,
        ql_settle,
    )
    ql_mod = ql.BondFunctions.duration(
        ql_bond, ytm, ql_dc, ql.Compounded, ql_freq, ql.Duration.Modified, ql_settle
    )
    ql_mac = ql.BondFunctions.duration(
        ql_bond, ytm, ql_dc, ql.Compounded, ql_freq, ql.Duration.Macaulay, ql_settle
    )
    ql_conv = ql.BondFunctions.convexity(
        ql_bond, ytm, ql_dc, ql.Compounded, ql_freq, ql_settle
    )

    bf_px = price_from_yield(ts, settle, ytm)
    bf_ytm = yield_from_price(ts, settle, bf_px.clean_price)
    bf_risk = risk_metrics_from_yield(ts, settle, ytm)

    assert abs(float(bf_px.clean_pct) - ql_clean) < 1e-6
    assert abs(float(bf_px.dirty_pct) - ql_dirty) < 1e-6
    assert abs(float(bf_px.accrued_interest) * 100.0 / float(ts.face_value) - ql_acc) < 1e-6
    assert abs(float(bf_ytm) - ql_ytm) < 1e-6
    assert abs(float(bf_risk.modified_duration) - ql_mod) < 1e-6
    assert abs(float(bf_risk.macaulay_duration) - ql_mac) < 1e-6
    assert abs(float(bf_risk.convexity) - ql_conv) < 1e-6


def test_quantlib_parity_final_period_stub_eom_and_ex_coupon() -> None:
    """Final partial period, short stub with EOM, and ex-coupon match QuantLib <= 1e-6."""
    cases = [
        (
            TermSheet(
                face_value=Decimal("100"),
                coupon_rate=Decimal("0.06"),
                frequency=2,
                day_count="ACT/ACT ICMA",
                issue_date=date(2025, 1, 15),
                maturity_date=date(2025, 7, 15),
                business_day_convention="unadjusted",
                calendar="weekend",
            ),
            date(2025, 4, 20),
            0.075,
        ),
        (
            TermSheet(
                face_value=Decimal("100"),
                coupon_rate=Decimal("0.055"),
                frequency=2,
                day_count="ACT/ACT ICMA",
                issue_date=date(2024, 10, 15),
                first_coupon_date=date(2025, 2, 28),
                maturity_date=date(2028, 2, 29),
                business_day_convention="unadjusted",
                calendar="weekend",
                eom=True,
            ),
            date(2024, 12, 1),
            0.048,
        ),
        (
            TermSheet(
                face_value=Decimal("100"),
                coupon_rate=Decimal("0.07"),
                frequency=2,
                day_count="ACT/ACT ICMA",
                issue_date=date(2025, 1, 15),
                maturity_date=date(2027, 1, 15),
                business_day_convention="unadjusted",
                calendar="weekend",
                ex_coupon_days=7,
            ),
            date(2025, 7, 10),
            0.062,
        ),
    ]
    for ts, settle, ytm in cases:
        ql_settle = _to_ql_date(settle)
        ql.Settings.instance().evaluationDate = ql_settle
        ql_bond, ql_dc, ql_freq = _build_ql_fixed_bond(ts)
        ql_clean = ql_bond.cleanPrice(
            ytm, ql_dc, ql.CompoundedThenSimple, ql_freq, ql_settle
        )
        ql_dirty = ql_bond.dirtyPrice(
            ytm, ql_dc, ql.CompoundedThenSimple, ql_freq, ql_settle
        )
        bf_px = price_from_yield(ts, settle, ytm)
        assert abs(float(bf_px.clean_pct) - ql_clean) < 1e-6
        assert abs(float(bf_px.dirty_pct) - ql_dirty) < 1e-6


def test_quantlib_parity_zero_coupon_bond() -> None:
    """Zero-coupon pricing matches QuantLib ZeroCouponBond under semiannual compounding."""
    ts = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0"),
        frequency=0,
        day_count="ACT/365F",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
    )
    settle = date(2026, 3, 1)
    ytm = 0.058
    ql_settle = _to_ql_date(settle)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_bond = ql.ZeroCouponBond(
        0,
        ql.NullCalendar(),
        float(ts.face_value),
        _to_ql_date(ts.maturity_date),
        ql.Unadjusted,
    )
    ql_clean = ql_bond.cleanPrice(
        ytm, ql.Actual365Fixed(), ql.Compounded, ql.Semiannual, ql_settle
    )
    bf_px = price_from_yield(ts, settle, ytm)
    assert abs(float(bf_px.clean_pct) - ql_clean) < 1e-6

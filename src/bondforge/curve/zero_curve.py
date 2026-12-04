"""Zero-coupon yield curve representation, interpolation, and curve discounting."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal, localcontext
from typing import Literal

from bondforge.conventions.day_count import day_count_fraction
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.models import TermSheet
from bondforge.reference.pricer import (
    BondPrice,
    _cycle_coupon_amount,
    _group_coupon_cycles,
    validate_settlement_date,
)
from bondforge.schedule.accrued import accrued_interest, is_ex_coupon
from bondforge.schedule.generator import CouponPeriod, generate_schedule

InterpolationMethod = Literal["linear_zero", "log_linear_df"]
CompoundingMethod = Literal["continuous", "annual", "semiannual"]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_HUNDRED = Decimal("100")


def _to_dec(value: Decimal | float | int | str) -> Decimal:
    """Convert numeric input to finite Decimal."""
    dec = Decimal(str(value)) if isinstance(value, float) else Decimal(value)
    if not dec.is_finite():
        raise ValueError("Curve values must be finite.")
    return dec


class ZeroCurve:
    """Term structure of zero-coupon rates with selectable interpolation.

    Interpolation modes:
        - linear_zero: linear interpolation on zero rates r(t)
        - log_linear_df: linear interpolation on log discount factors ln(DF(t))
    Compounding modes:
        - continuous: DF(t) = exp(-r * t)
        - annual: DF(t) = (1 + r)^(-t)
        - semiannual: DF(t) = (1 + r / 2)^(-2 * t)
    """

    def __init__(
        self,
        points: Sequence[tuple[Decimal | float | int | str, Decimal | float | int | str]],
        *,
        interpolation: InterpolationMethod = "linear_zero",
        compounding: CompoundingMethod = "continuous",
        day_count: str = "ACT/365F",
    ) -> None:
        """Validate and store strictly increasing (tenor_years, zero_rate) curve nodes."""
        if not points:
            raise ValueError("ZeroCurve requires at least one (tenor, rate) point.")
        if interpolation not in ("linear_zero", "log_linear_df"):
            raise ValueError(f"Unsupported interpolation: {interpolation!r}")
        if compounding not in ("continuous", "annual", "semiannual"):
            raise ValueError(f"Unsupported compounding: {compounding!r}")
        parsed = [(_to_dec(t), _to_dec(r)) for t, r in points]
        for i, (t, _) in enumerate(parsed):
            if t < _ZERO:
                raise ValueError("Curve tenors must be non-negative.")
            if i > 0 and t <= parsed[i - 1][0]:
                raise ValueError("Curve tenors must be strictly increasing.")
        self.tenors: tuple[Decimal, ...] = tuple(t for t, _ in parsed)
        self.rates: tuple[Decimal, ...] = tuple(r for _, r in parsed)
        self.interpolation: InterpolationMethod = interpolation
        self.compounding: CompoundingMethod = compounding
        self.day_count: str = day_count

    def _df_from_rate(self, rate: Decimal, t: Decimal) -> Decimal:
        """Convert zero rate at tenor t into a discount factor."""
        if t == _ZERO:
            return _ONE
        if self.compounding == "continuous":
            return (-rate * t).exp()
        freq = _ONE if self.compounding == "annual" else _TWO
        base = _ONE + rate / freq
        if base <= _ZERO:
            raise ValueError(f"Rate {rate} makes compounding factor <= 0.")
        return base ** (-freq * t)

    def _rate_from_df(self, df: Decimal, t: Decimal) -> Decimal:
        """Recover implied zero rate at tenor t > 0 from discount factor."""
        if t == _ZERO:
            return self.rates[0]
        if self.compounding == "continuous":
            return -df.ln() / t
        freq = _ONE if self.compounding == "annual" else _TWO
        return freq * ((df ** (-_ONE / (freq * t))) - _ONE)

    def _interp_segment(self, t: Decimal) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        """Return bounding (t0, t1, r0, r1) for interior tenor t."""
        for i in range(len(self.tenors) - 1):
            t0, t1 = self.tenors[i], self.tenors[i + 1]
            if t0 <= t <= t1:
                return t0, t1, self.rates[i], self.rates[i + 1]
        raise RuntimeError("Tenor interpolation bounds unreachable.")

    def discount_factor(self, t: Decimal | float | int | str) -> Decimal:
        """Compute discount factor DF(t) at year fraction t >= 0 in Decimal(34)."""
        t_dec = _to_dec(t)
        if t_dec < _ZERO:
            raise ValueError("Discount tenor t must be non-negative.")
        if t_dec == _ZERO:
            return _ONE
        with localcontext(BONDFORGE_CONTEXT):
            if t_dec <= self.tenors[0]:
                return self._df_from_rate(self.rates[0], t_dec)
            if t_dec >= self.tenors[-1]:
                return self._df_from_rate(self.rates[-1], t_dec)
            t0, t1, r0, r1 = self._interp_segment(t_dec)
            w = (t_dec - t0) / (t1 - t0)
            if self.interpolation == "linear_zero":
                rate = r0 + w * (r1 - r0)
                return self._df_from_rate(rate, t_dec)
            ln_df0 = self._df_from_rate(r0, t0).ln()
            ln_df1 = self._df_from_rate(r1, t1).ln()
            return (ln_df0 + w * (ln_df1 - ln_df0)).exp()

    def zero_rate(self, t: Decimal | float | int | str) -> Decimal:
        """Return interpolated zero rate r(t) consistent with curve interpolation."""
        t_dec = _to_dec(t)
        if t_dec < _ZERO:
            raise ValueError("Tenor t must be non-negative.")
        with localcontext(BONDFORGE_CONTEXT):
            if t_dec <= self.tenors[0]:
                return self.rates[0]
            if t_dec >= self.tenors[-1]:
                return self.rates[-1]
            if self.interpolation == "linear_zero":
                t0, t1, r0, r1 = self._interp_segment(t_dec)
                return r0 + ((t_dec - t0) / (t1 - t0)) * (r1 - r0)
            return self._rate_from_df(self.discount_factor(t_dec), t_dec)


def curve_cash_flows(
    term_sheet: TermSheet,
    settlement_date: date,
    curve_day_count: str,
    schedule: Sequence[CouponPeriod] | None = None,
) -> list[tuple[Decimal, Decimal]]:
    """Return (time_years, cash_flow_amount) pairs for remaining cycles after settlement."""
    periods = list(schedule) if schedule is not None else generate_schedule(term_sheet)
    cycles = [c for c in _group_coupon_cycles(periods) if c[-1].accrual_end > settlement_date]
    if not cycles:
        return []
    flows: list[tuple[Decimal, Decimal]] = []
    first_end = cycles[0][-1].accrual_end
    for idx, cycle in enumerate(cycles):
        ex_first = idx == 0 and is_ex_coupon(
            first_end, settlement_date, term_sheet.ex_coupon_days
        )
        cpn = _ZERO if ex_first else _cycle_coupon_amount(term_sheet, cycle)
        prin = sum((p.principal_repayment for p in cycle), _ZERO)
        pay_dt = max(settlement_date, cycle[-1].payment_date)
        t_years = day_count_fraction(curve_day_count, settlement_date, pay_dt)
        flows.append((t_years, cpn + prin))
    return flows


def price_on_curve(
    term_sheet: TermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    *,
    z_spread: Decimal | float | int | str = _ZERO,
    schedule: Sequence[CouponPeriod] | None = None,
) -> BondPrice:
    """Price a bond by discounting remaining cash flows on a ZeroCurve plus Z-spread.

    Formula:
        - Continuous compounding: PV_i = CF_i * DF(t_i) * exp(-z * t_i)
        - Periodic compounding (f in {1, 2}): PV_i = CF_i * (1 + (r(t_i) + z)/f)^(-f * t_i)
        - Clean = Dirty - AccruedInterest
    """
    validate_settlement_date(term_sheet, settlement_date)
    z_dec = _to_dec(z_spread)
    if settlement_date == term_sheet.maturity_date:
        return BondPrice(_ZERO, _ZERO, _ZERO, _ZERO, _ZERO)
    periods = list(schedule) if schedule is not None else generate_schedule(term_sheet)
    with localcontext(BONDFORGE_CONTEXT):
        cf_pairs = curve_cash_flows(term_sheet, settlement_date, curve.day_count, periods)
        dirty = _ZERO
        for t_i, cf_i in cf_pairs:
            if curve.compounding == "continuous":
                df_i = curve.discount_factor(t_i) * (-z_dec * t_i).exp()
            else:
                df_i = curve._df_from_rate(curve.zero_rate(t_i) + z_dec, t_i)
            dirty += cf_i * df_i
        accrued = accrued_interest(term_sheet, settlement_date, schedule=periods)
        clean = dirty - accrued
        scale = _HUNDRED / term_sheet.face_value
        return BondPrice(clean, dirty, accrued, clean * scale, dirty * scale)

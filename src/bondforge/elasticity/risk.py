"""Analytical bond risk metrics (Macaulay duration, modified duration, convexity, DV01)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.models import TermSheet
from bondforge.reference.pricer import (
    DiscountedFlow,
    build_remaining_flows,
    validate_settlement_date,
)
from bondforge.schedule.generator import CouponPeriod, generate_schedule

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_BP = Decimal("1e-4")


@dataclass(frozen=True)
class RiskMetrics:
    """Analytical interest-rate sensitivity metrics at a given YTM."""

    dirty_price: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal


def _metrics_from_flows(
    flows: Sequence[DiscountedFlow],
    eff_freq: int,
    use_simple: bool,
    y_dec: Decimal,
) -> RiskMetrics:
    """Compute analytical price, durations, convexity, and DV01 from flows."""
    freq_dec = Decimal(eff_freq)
    per_rate = y_dec / freq_dec
    if use_simple:
        w = flows[0].period_exponent
        denom = _ONE + w * per_rate
        if denom <= _ZERO:
            raise ValueError("Yield makes simple discount factor non-positive.")
        t0 = w / freq_dec
        dirty = flows[0].amount / denom
        mod_dur = t0 / denom
        convexity = _TWO * t0 * t0 / (denom * denom)
        dv01 = mod_dur * dirty * _BP
        return RiskMetrics(dirty, t0, mod_dur, convexity, dv01)
    base = _ONE + per_rate
    if base <= _ZERO:
        raise ValueError("Yield makes 1 + y/f non-positive.")
    dirty = _ZERO
    weighted_t = _ZERO
    second_moment = _ZERO
    for fl in flows:
        pv = fl.amount / (base ** fl.period_exponent)
        dirty += pv
        weighted_t += (fl.period_exponent / freq_dec) * pv
        second_moment += (
            fl.period_exponent * (fl.period_exponent + _ONE) / (freq_dec * freq_dec)
        ) * pv
    mac_dur = weighted_t / dirty
    mod_dur = mac_dur / base
    convexity = second_moment / (dirty * base * base)
    dv01 = mod_dur * dirty * _BP
    return RiskMetrics(dirty, mac_dur, mod_dur, convexity, dv01)


def risk_metrics_from_yield(
    term_sheet: TermSheet,
    settlement_date: date,
    ytm: Decimal | float | int | str,
    schedule: Sequence[CouponPeriod] | None = None,
    compounding_frequency: int | None = None,
) -> RiskMetrics:
    """Compute analytical Macaulay duration, modified duration, convexity, and DV01.

    Formulas (compound, f = eff_freq, tau_i = period_exponent, t_i = tau_i / f):
        D_Mac = sum(t_i * PV_i) / P
        D_Mod = D_Mac / (1 + y/f) = -(1/P) * dP/dy
        Convexity = sum(tau_i*(tau_i + 1)*PV_i) / (f^2 * P * (1 + y/f)^2) = (1/P) * d^2P/dy^2
        DV01 = D_Mod * P * 1e-4
    Final partial period (simple discounting P = CF_0 / (1 + w*y/f), t_0 = w/f):
        D_Mac = t_0, D_Mod = t_0 / (1 + w*y/f), Convexity = 2 * t_0^2 / (1 + w*y/f)^2.
    """
    validate_settlement_date(term_sheet, settlement_date)
    y_dec = Decimal(str(ytm)) if isinstance(ytm, float) else Decimal(ytm)
    if not y_dec.is_finite():
        raise ValueError("ytm must be finite.")
    if settlement_date == term_sheet.maturity_date:
        return RiskMetrics(_ZERO, _ZERO, _ZERO, _ZERO, _ZERO)
    periods = list(schedule) if schedule is not None else generate_schedule(term_sheet)
    with localcontext(BONDFORGE_CONTEXT):
        flows, eff_freq = build_remaining_flows(
            term_sheet, settlement_date, periods, compounding_frequency
        )
        if not flows:
            return RiskMetrics(_ZERO, _ZERO, _ZERO, _ZERO, _ZERO)
        use_simple = (
            term_sheet.frequency > 0 and len(flows) == 1 and flows[0].period_exponent <= _ONE
        )
        return _metrics_from_flows(flows, eff_freq, use_simple, y_dec)

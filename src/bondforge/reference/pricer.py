"""High-precision Decimal reference pricing engine (street convention)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bondforge.conventions.day_count import day_count_fraction
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.models import TermSheet
from bondforge.schedule.accrued import accrued_interest, is_ex_coupon
from bondforge.schedule.generator import (
    CouponPeriod,
    _is_month_end,
    _shift_months,
    generate_schedule,
)

_ZERO = Decimal("0")
_ONE = Decimal("1")
_HUNDRED = Decimal("100")


@dataclass(frozen=True)
class BondPrice:
    """Reference bond pricing result in currency units and percent of par."""

    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    clean_pct: Decimal
    dirty_pct: Decimal


@dataclass(frozen=True)
class DiscountedFlow:
    """Single aggregated cash flow with its street-convention period exponent."""

    payment_date: date
    amount: Decimal
    period_exponent: Decimal


def validate_settlement_date(term_sheet: TermSheet, settlement_date: date) -> None:
    """Validate that settlement_date lies in [issue_date, maturity_date]."""
    if settlement_date < term_sheet.issue_date:
        raise ValueError(
            f"settlement_date ({settlement_date}) cannot be before "
            f"issue_date ({term_sheet.issue_date})."
        )
    if settlement_date > term_sheet.maturity_date:
        raise ValueError(
            f"settlement_date ({settlement_date}) cannot be after "
            f"maturity_date ({term_sheet.maturity_date})."
        )


def _group_coupon_cycles(
    periods: Sequence[CouponPeriod],
) -> list[list[CouponPeriod]]:
    """Group interior sub-periods sharing a cash-flow payment date without crossing coupons."""
    cycles: list[list[CouponPeriod]] = []
    for period in periods:
        if (
            cycles
            and cycles[-1][-1].accrual_end < cycles[-1][-1].ref_end
            and cycles[-1][-1].payment_date == period.payment_date
            and cycles[-1][-1].principal_repayment == _ZERO
        ):
            cycles[-1].append(period)
        else:
            cycles.append([period])
    return cycles


def _cycle_coupon_amount(
    term_sheet: TermSheet,
    cycle: Sequence[CouponPeriod],
) -> Decimal:
    """Sum coupon cash flow across sub-periods of a cash-flow cycle."""
    total = _ZERO
    for p in cycle:
        if p.coupon_rate == _ZERO:
            continue
        dcf = day_count_fraction(
            term_sheet.day_count,
            p.accrual_start,
            p.accrual_end,
            ref_start=p.ref_start,
            ref_end=p.ref_end,
            frequency=term_sheet.frequency,
        )
        total += p.outstanding_principal * p.coupon_rate * dcf
    return total


def _next_period_exponent(
    term_sheet: TermSheet,
    prev_cycle: Sequence[CouponPeriod],
    cycle: Sequence[CouponPeriod],
    cursor: Decimal,
) -> Decimal:
    """Advance period exponent by 1 for regular periods or fractional DCF for splits."""
    c_start, c_end = cycle[0].accrual_start, cycle[-1].accrual_end
    is_regular = (
        c_end == cycle[-1].ref_end
        and prev_cycle[-1].accrual_end == prev_cycle[-1].ref_end
    )
    if is_regular:
        return cursor + _ONE
    seg_dcf = day_count_fraction(
        term_sheet.day_count,
        c_start,
        c_end,
        ref_start=cycle[0].ref_start,
        ref_end=cycle[0].ref_end,
        frequency=term_sheet.frequency,
    )
    cyc_ref = day_count_fraction(
        term_sheet.day_count,
        cycle[0].ref_start,
        cycle[0].ref_end,
        ref_start=cycle[0].ref_start,
        ref_end=cycle[0].ref_end,
        frequency=term_sheet.frequency,
    )
    return cursor + (seg_dcf / cyc_ref if cyc_ref > _ZERO else _ONE)


def _build_remaining_flows_coupon(
    term_sheet: TermSheet,
    settlement_date: date,
    cycles: Sequence[list[CouponPeriod]],
) -> list[DiscountedFlow]:
    """Build future coupon/principal cash flows and period exponents for frequency > 0."""
    remaining_cycles = [c for c in cycles if c[-1].accrual_end > settlement_date]
    if not remaining_cycles:
        return []
    first = remaining_cycles[0]
    c0_end = first[-1].accrual_end
    ref_dcf = day_count_fraction(
        term_sheet.day_count,
        first[0].ref_start,
        first[0].ref_end,
        ref_start=first[0].ref_start,
        ref_end=first[0].ref_end,
        frequency=term_sheet.frequency,
    )
    rem_dcf = day_count_fraction(
        term_sheet.day_count,
        settlement_date,
        c0_end,
        ref_start=first[0].ref_start,
        ref_end=first[0].ref_end,
        frequency=term_sheet.frequency,
    )
    period_cursor = rem_dcf / ref_dcf if ref_dcf > _ZERO else _ZERO
    flows: list[DiscountedFlow] = []
    for idx, cycle in enumerate(remaining_cycles):
        ex_first = idx == 0 and is_ex_coupon(
            c0_end, settlement_date, term_sheet.ex_coupon_days
        )
        cpn = _ZERO if ex_first else _cycle_coupon_amount(term_sheet, cycle)
        prin = sum((p.principal_repayment for p in cycle), _ZERO)
        if idx > 0:
            period_cursor = _next_period_exponent(
                term_sheet, remaining_cycles[idx - 1], cycle, period_cursor
            )
        flows.append(DiscountedFlow(cycle[-1].payment_date, cpn + prin, period_cursor))
    return flows


def zero_coupon_year_fraction(
    term_sheet: TermSheet,
    settlement_date: date,
    end_date: date,
    eff_freq: int,
) -> Decimal:
    """Compute year fraction for a zero-coupon cash flow including ICMA quasi-periods."""
    ref_freq = eff_freq if (eff_freq > 0 and 12 % eff_freq == 0) else 2
    step_months = 12 // ref_freq
    apply_eom = term_sheet.eom and _is_month_end(settlement_date)
    ref_end = _shift_months(settlement_date, step_months, apply_eom)
    return day_count_fraction(
        term_sheet.day_count,
        settlement_date,
        end_date,
        ref_start=settlement_date,
        ref_end=ref_end,
        frequency=ref_freq,
    )


def build_remaining_flows(
    term_sheet: TermSheet,
    settlement_date: date,
    schedule: Sequence[CouponPeriod] | None = None,
    compounding_frequency: int | None = None,
) -> tuple[list[DiscountedFlow], int]:
    """Return (remaining DiscountedFlows, effective_compounding_frequency)."""
    periods = list(schedule) if schedule is not None else generate_schedule(term_sheet)
    cycles = _group_coupon_cycles(periods)
    with localcontext(BONDFORGE_CONTEXT):
        if term_sheet.frequency == 0:
            eff_freq = 2 if compounding_frequency is None else compounding_frequency
            if eff_freq <= 0:
                raise ValueError("compounding_frequency must be positive.")
            freq_dec = Decimal(eff_freq)
            flows: list[DiscountedFlow] = []
            for cycle in cycles:
                c_end = cycle[-1].accrual_end
                if c_end <= settlement_date:
                    continue
                prin = sum((p.principal_repayment for p in cycle), _ZERO)
                years = zero_coupon_year_fraction(term_sheet, settlement_date, c_end, eff_freq)
                flows.append(DiscountedFlow(cycle[-1].payment_date, prin, years * freq_dec))
            return flows, eff_freq
        eff_freq = term_sheet.frequency if compounding_frequency is None else compounding_frequency
        if eff_freq <= 0:
            raise ValueError("compounding_frequency must be positive.")
        return _build_remaining_flows_coupon(term_sheet, settlement_date, cycles), eff_freq


def _discount_flows(
    flows: Sequence[DiscountedFlow],
    eff_freq: int,
    use_simple: bool,
    y_dec: Decimal,
) -> Decimal:
    """Sum discounted cash flows at annual yield y_dec."""
    per_rate = y_dec / Decimal(eff_freq)
    if _ONE + per_rate <= _ZERO:
        raise ValueError(f"Yield {y_dec} makes 1 + y/f <= 0 (domain error).")
    if use_simple:
        denom = _ONE + flows[0].period_exponent * per_rate
        if denom <= _ZERO:
            raise ValueError(f"Yield {y_dec} makes simple discount factor <= 0.")
        return flows[0].amount / denom
    base = _ONE + per_rate
    return sum((fl.amount / (base ** fl.period_exponent) for fl in flows), _ZERO)


def price_from_yield(
    term_sheet: TermSheet,
    settlement_date: date,
    ytm: Decimal | float | int | str,
    schedule: Sequence[CouponPeriod] | None = None,
    compounding_frequency: int | None = None,
) -> BondPrice:
    """Price a bond from yield-to-maturity under the street convention in Decimal(34).

    Formula:
        Dirty = sum_i CF_i / (1 + y / f) ** tau_i  (or CF_0 / (1 + w*y/f) in final period)
        Clean = Dirty - AccruedInterest
    """
    validate_settlement_date(term_sheet, settlement_date)
    y_dec = Decimal(str(ytm)) if isinstance(ytm, float) else Decimal(ytm)
    if not y_dec.is_finite():
        raise ValueError("ytm must be finite.")
    if settlement_date == term_sheet.maturity_date:
        return BondPrice(_ZERO, _ZERO, _ZERO, _ZERO, _ZERO)
    periods = list(schedule) if schedule is not None else generate_schedule(term_sheet)
    with localcontext(BONDFORGE_CONTEXT):
        flows, eff_freq = build_remaining_flows(
            term_sheet, settlement_date, periods, compounding_frequency
        )
        use_simple = (
            term_sheet.frequency > 0 and len(flows) == 1 and flows[0].period_exponent <= _ONE
        )
        dirty = _discount_flows(flows, eff_freq, use_simple, y_dec)
        accrued = accrued_interest(term_sheet, settlement_date, schedule=periods)
        clean = dirty - accrued
        scale = _HUNDRED / term_sheet.face_value
        return BondPrice(clean, dirty, accrued, clean * scale, dirty * scale)

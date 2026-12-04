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
from bondforge.schedule.generator import CouponPeriod, generate_schedule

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
                years = day_count_fraction(term_sheet.day_count, settlement_date, c_end)
                flows.append(DiscountedFlow(cycle[-1].payment_date, prin, years * freq_dec))
            return flows, eff_freq
        eff_freq = term_sheet.frequency if compounding_frequency is None else compounding_frequency
        if eff_freq <= 0:
            raise ValueError("compounding_frequency must be positive.")
        return _build_remaining_flows_coupon(term_sheet, settlement_date, cycles), eff_freq


def price_from_yield(
    term_sheet: TermSheet,
    settlement_date: date,
    ytm: Decimal | float | int | str,
    schedule: Sequence[CouponPeriod] | None = None,
    compounding_frequency: int | None = None,
) -> BondPrice:
    """Price a bond from yield-to-maturity under the street convention in Decimal(34).

    Formula:
        Let y be annual YTM and f be compounding frequency (bond frequency, or 2 for
        zero-coupon). For remaining cash flows CF_i at period exponent tau_i = w + i:
        - Standard multi-period (or zero-coupon):
            Dirty = sum_i CF_i / (1 + y / f) ** tau_i
        - Final partial coupon period (frequency > 0, 1 flow remaining, 0 <= w <= 1):
            Dirty = CF_0 / (1 + w * (y / f))
        - Clean = Dirty - AccruedInterest
    """
    validate_settlement_date(term_sheet, settlement_date)
    y_dec = Decimal(str(ytm)) if isinstance(ytm, float) else Decimal(ytm)
    if not y_dec.is_finite():
        raise ValueError("ytm must be finite.")
    periods = list(schedule) if schedule is not None else generate_schedule(term_sheet)
    if settlement_date == term_sheet.maturity_date:
        return BondPrice(_ZERO, _ZERO, _ZERO, _ZERO, _ZERO)
    with localcontext(BONDFORGE_CONTEXT):
        flows, eff_freq = build_remaining_flows(
            term_sheet, settlement_date, periods, compounding_frequency
        )
        per_rate = y_dec / Decimal(eff_freq)
        if _ONE + per_rate <= _ZERO:
            raise ValueError(f"Yield {y_dec} makes 1 + y/f <= 0 (domain error).")
        use_simple = (
            term_sheet.frequency > 0 and len(flows) == 1 and flows[0].period_exponent <= _ONE
        )
        if use_simple:
            denom = _ONE + flows[0].period_exponent * per_rate
            if denom <= _ZERO:
                raise ValueError(f"Yield {y_dec} makes simple discount factor <= 0.")
            dirty = flows[0].amount / denom
        else:
            base = _ONE + per_rate
            dirty = sum((fl.amount / (base ** fl.period_exponent) for fl in flows), _ZERO)
        accrued = accrued_interest(term_sheet, settlement_date, schedule=periods)
        clean = dirty - accrued
        scale = _HUNDRED / term_sheet.face_value
        return BondPrice(
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            clean_pct=clean * scale,
            dirty_pct=dirty * scale,
        )

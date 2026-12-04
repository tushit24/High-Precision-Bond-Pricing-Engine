"""Backward bond cash-flow schedule generation with stubs and EOM handling.

Contractual principal cash amounts are quantized on the fixed PRINCIPAL_QUANTUM
grid (1e-10) with a final remainder plug so sums equal face_value exactly within
the 34-digit Decimal context.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

from bondforge.conventions.business_day import adjust_date
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.models import TermSheet

# Contractual cash amounts live on a fixed 1e-10 grid so amortized principal sums
# equal face_value exactly inside the 34-digit Decimal context (<= 22 int + 10 frac).
PRINCIPAL_QUANTUM = Decimal("1e-10")


@dataclass(frozen=True)
class CouponPeriod:
    """Single accrual/cash-flow period in a bond schedule."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    coupon_rate: Decimal
    principal_repayment: Decimal
    outstanding_principal: Decimal
    is_stub: bool = False


def _is_month_end(dt: date) -> bool:
    """Return True if dt is the last calendar day of its month."""
    return dt.day == calendar.monthrange(dt.year, dt.month)[1]


def _shift_months(dt: date, months: int, eom: bool) -> date:
    """Shift dt by integer months, snapping to month-end when eom is True."""
    total_months = (dt.year * 12 + (dt.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = calendar.monthrange(year, month)[1]
    day = last_day if eom else min(dt.day, last_day)
    return date(year, month, day)


def _backward_dates(
    anchor: date,
    stop_at: date,
    step_months: int,
    apply_eom: bool,
) -> tuple[list[date], date]:
    """Step backward from anchor by step_months while strictly greater than stop_at.

    Returns (descending_dates_ending_above_stop_at, first_date_at_or_below_stop_at).
    """
    dates: list[date] = [anchor]
    step = 1
    while True:
        candidate = _shift_months(anchor, -step * step_months, apply_eom)
        if candidate <= stop_at:
            return dates, candidate
        dates.append(candidate)
        step += 1


def _build_regular_and_stub_bounds(
    term_sheet: TermSheet,
) -> list[tuple[date, date, date, date, bool]]:
    """Build (accrual_start, accrual_end, ref_start, ref_end, is_stub) tuples."""
    if term_sheet.frequency == 0:
        return [
            (
                term_sheet.issue_date,
                term_sheet.maturity_date,
                term_sheet.issue_date,
                term_sheet.maturity_date,
                False,
            )
        ]
    step_months = 12 // term_sheet.frequency
    apply_eom = term_sheet.eom and _is_month_end(term_sheet.maturity_date)
    stop_target = (
        term_sheet.first_coupon_date
        if term_sheet.first_coupon_date is not None
        else term_sheet.issue_date
    )
    desc_dates, prev_quasi = _backward_dates(
        term_sheet.maturity_date, stop_target, step_months, apply_eom
    )
    asc_dates = list(reversed(desc_dates))
    bounds: list[tuple[date, date, date, date, bool]] = []
    if term_sheet.first_coupon_date is None:
        if prev_quasi < term_sheet.issue_date:
            bounds.append(
                (term_sheet.issue_date, asc_dates[0], prev_quasi, asc_dates[0], True)
            )
        else:
            asc_dates.insert(0, prev_quasi)
    else:
        first_cpn = term_sheet.first_coupon_date
        quasi_before_first = _shift_months(first_cpn, -step_months, apply_eom)
        is_first_stub = term_sheet.issue_date != quasi_before_first
        bounds.append(
            (term_sheet.issue_date, first_cpn, quasi_before_first, first_cpn, is_first_stub)
        )
        if first_cpn < asc_dates[0]:
            is_second_stub = prev_quasi != first_cpn
            bounds.append((first_cpn, asc_dates[0], prev_quasi, asc_dates[0], is_second_stub))
    for i in range(len(asc_dates) - 1):
        bounds.append((asc_dates[i], asc_dates[i + 1], asc_dates[i], asc_dates[i + 1], False))
    return bounds


def _split_bounds_on_events(
    bounds: list[tuple[date, date, date, date, bool]],
    amort_dates: set[date],
    step_dates: set[date],
) -> list[tuple[date, date, date, date, date, bool]]:
    """Split period bounds on interior amortization or step-up dates.

    Returns (accrual_start, accrual_end, pay_anchor, ref_start, ref_end, is_stub).
    """
    split_points = sorted(amort_dates | step_dates)
    result: list[tuple[date, date, date, date, date, bool]] = []
    for a_start, a_end, r_start, r_end, is_stub in bounds:
        interior = [d for d in split_points if a_start < d < a_end]
        if not interior:
            result.append((a_start, a_end, a_end, r_start, r_end, is_stub))
            continue
        cursor = a_start
        for pt in interior:
            pay_anchor = (
                pt
                if pt in amort_dates
                else next((d for d in interior if d >= pt and d in amort_dates), a_end)
            )
            result.append((cursor, pt, pay_anchor, r_start, r_end, is_stub))
            cursor = pt
        result.append((cursor, a_end, a_end, r_start, r_end, is_stub))
    return result


def _rate_for_period(
    accrual_start: date,
    base_rate: Decimal,
    step_up_schedule: tuple[tuple[date, Decimal], ...] | None,
) -> Decimal:
    """Return the active annual coupon rate on accrual_start."""
    active = base_rate
    if step_up_schedule is not None:
        for step_date, new_rate in step_up_schedule:
            if step_date <= accrual_start:
                active = new_rate
    return active


def _repayment_for_end(
    accrual_end: date,
    is_final: bool,
    remaining: Decimal,
    term_sheet: TermSheet,
    amort_map: dict[date, Decimal] | None,
    last_amort_date: date | None,
) -> Decimal:
    """Compute quantized principal repayment at accrual_end with a final remainder plug."""
    if amort_map is None:
        return remaining if is_final else Decimal("0")
    if accrual_end not in amort_map:
        return Decimal("0")
    if accrual_end == last_amort_date:
        return remaining
    with localcontext(BONDFORGE_CONTEXT):
        return (term_sheet.face_value * amort_map[accrual_end]).quantize(
            PRINCIPAL_QUANTUM, rounding=ROUND_HALF_EVEN
        )


def _extract_event_schedules(
    term_sheet: TermSheet,
) -> tuple[dict[date, Decimal] | None, date | None, set[date]]:
    """Extract amortization lookup, final amortization date, and step-up date set."""
    if term_sheet.amortization_schedule is None:
        amort_map = None
        last_amort_date = None
    else:
        amort_map = dict(term_sheet.amortization_schedule)
        last_amort_date = term_sheet.amortization_schedule[-1][0]
    step_dates = (
        {d for d, _ in term_sheet.step_up_schedule}
        if term_sheet.step_up_schedule is not None
        else set()
    )
    return amort_map, last_amort_date, step_dates


def generate_schedule(term_sheet: TermSheet) -> list[CouponPeriod]:
    """Generate the bond cash-flow schedule backward from maturity_date.

    Formula / Rules:
        - Zero-coupon (frequency == 0): single period [issue_date, maturity_date]
          unless split by an amortization schedule.
        - Coupon bonds: step backward from maturity_date by 12 // frequency months
          preserving EOM when eom=True and maturity_date is month-end.
        - Supports short and long first stubs, amortization schedules (summing
          exactly to face_value), step-up coupons, and adjusted payment dates.
    """
    raw_bounds = _build_regular_and_stub_bounds(term_sheet)
    amort_map, last_amort_date, step_dates = _extract_event_schedules(term_sheet)
    bounds = _split_bounds_on_events(
        raw_bounds, set(amort_map) if amort_map is not None else set(), step_dates
    )
    periods: list[CouponPeriod] = []
    remaining = term_sheet.face_value
    last_idx = len(bounds) - 1
    for idx, (a_start, a_end, p_anchor, r_start, r_end, is_stub) in enumerate(bounds):
        pay_date = adjust_date(p_anchor, term_sheet.business_day_convention, term_sheet.calendar)
        rate = _rate_for_period(a_start, term_sheet.coupon_rate, term_sheet.step_up_schedule)
        repayment = _repayment_for_end(
            a_end, idx == last_idx, remaining, term_sheet, amort_map, last_amort_date
        )
        periods.append(
            CouponPeriod(
                accrual_start=a_start,
                accrual_end=a_end,
                payment_date=pay_date,
                ref_start=r_start,
                ref_end=r_end,
                coupon_rate=rate,
                principal_repayment=repayment,
                outstanding_principal=remaining,
                is_stub=is_stub,
            )
        )
        with localcontext(BONDFORGE_CONTEXT):
            remaining -= repayment
    return periods

"""Backward bond cash-flow schedule generation with stubs and EOM handling."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bondforge.conventions.business_day import adjust_date
from bondforge.models import TermSheet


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


def generate_schedule(term_sheet: TermSheet) -> list[CouponPeriod]:
    """Generate the bond cash-flow schedule backward from maturity_date.

    Formula / Rules:
        - Zero-coupon (frequency == 0): single period [issue_date, maturity_date].
        - Coupon bonds: step backward from maturity_date by 12 // frequency months
          preserving EOM when eom=True and maturity_date is month-end.
        - Supports short and long first stubs via explicit first_coupon_date or
          implicit short stub when issue_date does not align with backward steps.
        - Payment dates are adjusted via business_day_convention and calendar.
    """
    bounds = _build_regular_and_stub_bounds(term_sheet)
    periods: list[CouponPeriod] = []
    last_idx = len(bounds) - 1
    for idx, (a_start, a_end, r_start, r_end, is_stub) in enumerate(bounds):
        pay_date = adjust_date(
            a_end,
            term_sheet.business_day_convention,
            term_sheet.calendar,
        )
        repayment = term_sheet.face_value if idx == last_idx else Decimal("0")
        periods.append(
            CouponPeriod(
                accrual_start=a_start,
                accrual_end=a_end,
                payment_date=pay_date,
                ref_start=r_start,
                ref_end=r_end,
                coupon_rate=term_sheet.coupon_rate,
                principal_repayment=repayment,
                outstanding_principal=term_sheet.face_value,
                is_stub=is_stub,
            )
        )
    return periods

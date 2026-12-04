"""Accrued interest calculation with cum-coupon and ex-coupon handling."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from decimal import Decimal, localcontext

from bondforge.conventions.calendars import get_calendar
from bondforge.conventions.day_count import day_count_fraction
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.models import TermSheet
from bondforge.schedule.generator import CouponPeriod, generate_schedule


def settlement_date_from_trade(trade_date: date, term_sheet: TermSheet) -> date:
    """Compute settlement date by adding settlement_lag_days business days."""
    cal = get_calendar(term_sheet.calendar)
    return cal.add_business_days(trade_date, term_sheet.settlement_lag_days)


def _same_coupon_cycle(prev: CouponPeriod, nxt: CouponPeriod) -> bool:
    """Return True when prev and nxt are interior splits of one coupon cycle."""
    return (
        prev.accrual_end < prev.ref_end
        and prev.payment_date == nxt.payment_date
        and prev.principal_repayment == Decimal("0")
    )


def _coupon_cycle_slice(
    schedule: Sequence[CouponPeriod],
    active_idx: int,
) -> list[CouponPeriod]:
    """Return contiguous sub-periods belonging to the same coupon cycle."""
    start_idx = active_idx
    while start_idx > 0 and _same_coupon_cycle(
        schedule[start_idx - 1], schedule[start_idx]
    ):
        start_idx -= 1
    end_idx = active_idx
    while end_idx + 1 < len(schedule) and _same_coupon_cycle(
        schedule[end_idx], schedule[end_idx + 1]
    ):
        end_idx += 1
    return list(schedule[start_idx : end_idx + 1])


def is_ex_coupon(
    cycle_end: date,
    settlement_date: date,
    ex_coupon_days: int,
) -> bool:
    """Return True if settlement_date falls inside the ex-coupon window."""
    if ex_coupon_days <= 0:
        return False
    ex_date = cycle_end - timedelta(days=ex_coupon_days)
    return settlement_date >= ex_date


def accrued_interest(
    term_sheet: TermSheet,
    settlement_date: date,
    schedule: Sequence[CouponPeriod] | None = None,
) -> Decimal:
    """Compute high-precision accrued interest at settlement_date.

    Formula:
        - Zero-coupon or outside (issue_date, maturity_date): 0.
        - Cum-coupon (settlement_date < cycle_end - ex_coupon_days):
            AI = + sum_{p in cycle, p.start < S} P_p * r_p * DCF(p.start, min(S, p.end))
        - Ex-coupon (ex_coupon_days > 0 and settlement_date >= cycle_end - ex_coupon_days):
            AI = - sum_{p in cycle, p.end > S} P_p * r_p * DCF(max(S, p.start), p.end)
    """
    if term_sheet.frequency == 0:
        return Decimal("0")
    if settlement_date <= term_sheet.issue_date or settlement_date >= term_sheet.maturity_date:
        return Decimal("0")
    periods = list(schedule) if schedule is not None else generate_schedule(term_sheet)
    active_idx = next(
        (i for i, p in enumerate(periods) if p.accrual_start <= settlement_date < p.accrual_end),
        None,
    )
    if active_idx is None:
        return Decimal("0")
    cycle = _coupon_cycle_slice(periods, active_idx)
    cycle_end = cycle[-1].accrual_end
    ex_mode = is_ex_coupon(cycle_end, settlement_date, term_sheet.ex_coupon_days)
    with localcontext(BONDFORGE_CONTEXT):
        total = Decimal("0")
        for p in cycle:
            seg_start = max(settlement_date, p.accrual_start) if ex_mode else p.accrual_start
            seg_end = p.accrual_end if ex_mode else min(settlement_date, p.accrual_end)
            if seg_end <= seg_start:
                continue
            dcf = day_count_fraction(
                term_sheet.day_count,
                seg_start,
                seg_end,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
                frequency=term_sheet.frequency,
            )
            total += p.outstanding_principal * p.coupon_rate * dcf
        return -total if ex_mode else total

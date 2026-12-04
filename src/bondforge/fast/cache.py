"""Per-TermSheet schedule and cash-flow caching for the fast NumPy pricer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from functools import lru_cache

from bondforge.conventions.day_count import day_count_fraction
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.models import TermSheet
from bondforge.reference.pricer import (
    _cycle_coupon_amount,
    _group_coupon_cycles,
    _next_period_exponent,
    validate_settlement_date,
    zero_coupon_year_fraction,
)
from bondforge.schedule.accrued import accrued_interest, is_ex_coupon
from bondforge.schedule.generator import CouponPeriod, generate_schedule

_ZERO = Decimal("0")
_ONE = Decimal("1")


@dataclass(frozen=True)
class CachedCycle:
    """Precomputed Decimal coupon and principal cash flows for one coupon cycle."""

    periods: tuple[CouponPeriod, ...]
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    coupon_amount: Decimal
    principal_repayment: Decimal
    ref_dcf: Decimal


@dataclass(frozen=True)
class CachedScheduleData:
    """Immutable cached schedule and cycle aggregates for one TermSheet."""

    term_sheet: TermSheet
    periods: tuple[CouponPeriod, ...]
    cycles: tuple[CachedCycle, ...]


@lru_cache(maxsize=8192)
def get_cached_schedule_data(term_sheet: TermSheet) -> CachedScheduleData:
    """Generate and cache schedule periods and cycle cash flows for term_sheet."""
    periods = tuple(generate_schedule(term_sheet))
    grouped = _group_coupon_cycles(periods)
    cached_cycles: list[CachedCycle] = []
    with localcontext(BONDFORGE_CONTEXT):
        for grp in grouped:
            cpn = _cycle_coupon_amount(term_sheet, grp)
            prin = sum((p.principal_repayment for p in grp), _ZERO)
            ref_dcf = (
                _ZERO
                if term_sheet.frequency == 0
                else day_count_fraction(
                    term_sheet.day_count,
                    grp[0].ref_start,
                    grp[0].ref_end,
                    ref_start=grp[0].ref_start,
                    ref_end=grp[0].ref_end,
                    frequency=term_sheet.frequency,
                )
            )
            cached_cycles.append(
                CachedCycle(
                    periods=tuple(grp),
                    accrual_start=grp[0].accrual_start,
                    accrual_end=grp[-1].accrual_end,
                    payment_date=grp[-1].payment_date,
                    ref_start=grp[0].ref_start,
                    ref_end=grp[0].ref_end,
                    coupon_amount=cpn,
                    principal_repayment=prin,
                    ref_dcf=ref_dcf,
                )
            )
    return CachedScheduleData(term_sheet=term_sheet, periods=periods, cycles=tuple(cached_cycles))


def _encode_zero_coupon_rows(
    data: CachedScheduleData,
    settlement_date: date,
    comp_freq: int | None,
) -> tuple[tuple[float, ...], tuple[float, ...], float, int, bool, bool]:
    """Encode zero-coupon flows from cached schedule data."""
    eff_freq = 2 if comp_freq is None else comp_freq
    if eff_freq <= 0:
        raise ValueError("compounding_frequency must be positive.")
    freq_dec = Decimal(eff_freq)
    amounts: list[float] = []
    exponents: list[float] = []
    with localcontext(BONDFORGE_CONTEXT):
        for cyc in data.cycles:
            if cyc.accrual_end <= settlement_date:
                continue
            years = zero_coupon_year_fraction(
                data.term_sheet, settlement_date, cyc.accrual_end, eff_freq
            )
            amounts.append(float(cyc.principal_repayment))
            exponents.append(float(years * freq_dec))
    return tuple(amounts), tuple(exponents), 0.0, eff_freq, False, False


def _encode_coupon_rows(
    data: CachedScheduleData,
    settlement_date: date,
    comp_freq: int | None,
) -> tuple[tuple[float, ...], tuple[float, ...], float, int, bool, bool]:
    """Encode coupon bond flows from cached schedule data."""
    ts = data.term_sheet
    eff_freq = ts.frequency if comp_freq is None else comp_freq
    if eff_freq <= 0:
        raise ValueError("compounding_frequency must be positive.")
    rem = [c for c in data.cycles if c.accrual_end > settlement_date]
    if not rem:
        return (), (), 0.0, eff_freq, False, True
    first = rem[0]
    with localcontext(BONDFORGE_CONTEXT):
        rem_dcf = day_count_fraction(
            ts.day_count,
            settlement_date,
            first.accrual_end,
            ref_start=first.ref_start,
            ref_end=first.ref_end,
            frequency=ts.frequency,
        )
        cursor = rem_dcf / first.ref_dcf if first.ref_dcf > _ZERO else _ZERO
        amounts: list[float] = []
        exponents: list[float] = []
        for idx, cyc in enumerate(rem):
            ex_first = idx == 0 and is_ex_coupon(
                first.accrual_end, settlement_date, ts.ex_coupon_days
            )
            cpn = _ZERO if ex_first else cyc.coupon_amount
            if idx > 0:
                cursor = _next_period_exponent(
                    ts, rem[idx - 1].periods, cyc.periods, cursor
                )
            amounts.append(float(cpn + cyc.principal_repayment))
            exponents.append(float(cursor))
        acc = float(accrued_interest(ts, settlement_date, schedule=data.periods))
    use_simple = len(amounts) == 1 and exponents[0] <= 1.0
    return tuple(amounts), tuple(exponents), acc, eff_freq, use_simple, False


@lru_cache(maxsize=65536)
def get_cached_encoded_row(
    term_sheet: TermSheet,
    settlement_date: date,
    comp_freq: int | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...], float, int, bool, bool]:
    """Return cached float64 flow vectors for (term_sheet, settlement_date, comp_freq)."""
    validate_settlement_date(term_sheet, settlement_date)
    if settlement_date == term_sheet.maturity_date:
        default_f = 2 if term_sheet.frequency == 0 else term_sheet.frequency
        eff_f = default_f if comp_freq is None else comp_freq
        if eff_f <= 0:
            raise ValueError("compounding_frequency must be positive.")
        return (), (), 0.0, eff_f, False, True
    data = get_cached_schedule_data(term_sheet)
    if term_sheet.frequency == 0:
        return _encode_zero_coupon_rows(data, settlement_date, comp_freq)
    return _encode_coupon_rows(data, settlement_date, comp_freq)


def clear_fast_caches() -> None:
    """Clear schedule and flow caches (useful for testing and cold benchmarks)."""
    get_cached_encoded_row.cache_clear()
    get_cached_schedule_data.cache_clear()


def fast_cache_info() -> dict[str, dict[str, int]]:
    """Return hit/miss/size statistics for schedule and encoded-row caches."""
    sched_info = get_cached_schedule_data.cache_info()
    row_info = get_cached_encoded_row.cache_info()
    return {
        "schedule_cache": {
            "hits": sched_info.hits,
            "misses": sched_info.misses,
            "currsize": sched_info.currsize,
        },
        "row_cache": {
            "hits": row_info.hits,
            "misses": row_info.misses,
            "currsize": row_info.currsize,
        },
    }

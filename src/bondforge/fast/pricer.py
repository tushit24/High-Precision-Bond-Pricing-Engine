"""Vectorized NumPy float64 bond pricing engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from bondforge.models import TermSheet
from bondforge.reference.pricer import build_remaining_flows, validate_settlement_date
from bondforge.schedule.accrued import accrued_interest
from bondforge.schedule.generator import CouponPeriod, generate_schedule

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BatchBondPrices:
    """Vectorized float64 pricing results for a batch of N bonds."""

    clean_price: FloatArray
    dirty_price: FloatArray
    accrued_interest: FloatArray
    clean_pct: FloatArray
    dirty_pct: FloatArray


@dataclass(frozen=True)
class PreparedBatch:
    """Pre-encoded dense cash-flow matrix for zero-allocation batch repricing."""

    amounts: FloatArray
    exponents: FloatArray
    accrued: FloatArray
    face_values: FloatArray
    eff_freqs: FloatArray
    use_simple: NDArray[np.bool_]
    is_maturity: NDArray[np.bool_]

    def price(self, ytms: Sequence[float] | FloatArray) -> BatchBondPrices:
        """Reprice the prepared batch at new yield vector ytms."""
        return price_prepared_batch(self, ytms)


def _normalize_settlements(
    settlement_dates: Sequence[date] | date,
    count: int,
) -> list[date]:
    """Broadcast a single settlement date or validate sequence length."""
    if isinstance(settlement_dates, date):
        return [settlement_dates] * count
    dates = list(settlement_dates)
    if len(dates) != count:
        raise ValueError(
            f"settlement_dates length ({len(dates)}) must match term_sheets ({count})."
        )
    return dates


def _normalize_compounding(
    compounding_frequencies: Sequence[int | None] | int | None,
    count: int,
) -> list[int | None]:
    """Broadcast an optional compounding frequency or validate sequence length."""
    if compounding_frequencies is None or isinstance(compounding_frequencies, int):
        return [compounding_frequencies] * count
    freqs = list(compounding_frequencies)
    if len(freqs) != count:
        raise ValueError(
            f"compounding_frequencies length ({len(freqs)}) must match term_sheets ({count})."
        )
    return freqs


def _encode_single_bond(
    term_sheet: TermSheet,
    settlement_date: date,
    comp_freq: int | None,
    periods: Sequence[CouponPeriod] | None = None,
) -> tuple[list[float], list[float], float, int, bool, bool]:
    """Extract float64 cash-flow vector, exponents, accrued, and flags for one bond."""
    validate_settlement_date(term_sheet, settlement_date)
    if settlement_date == term_sheet.maturity_date:
        default_f = 2 if term_sheet.frequency == 0 else term_sheet.frequency
        eff_f = default_f if comp_freq is None else comp_freq
        return [], [], 0.0, eff_f, False, True
    sched = list(periods) if periods is not None else generate_schedule(term_sheet)
    flows, eff_freq = build_remaining_flows(term_sheet, settlement_date, sched, comp_freq)
    amounts = [float(fl.amount) for fl in flows]
    exponents = [float(fl.period_exponent) for fl in flows]
    acc = float(accrued_interest(term_sheet, settlement_date, schedule=sched))
    use_simple = term_sheet.frequency > 0 and len(flows) == 1 and exponents[0] <= 1.0
    return amounts, exponents, acc, eff_freq, use_simple, False


def _pack_rows(
    rows: Sequence[tuple[list[float], list[float], float, int, bool, bool]],
    face_values: Sequence[float],
) -> PreparedBatch:
    """Pack per-bond flow vectors into padded float64 NumPy matrices."""
    n = len(rows)
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_m = np.empty((0, 1), dtype=np.float64)
        empty_b = np.empty(0, dtype=np.bool_)
        return PreparedBatch(empty_m, empty_m, empty_f, empty_f, empty_f, empty_b, empty_b)
    max_m = max(1, max(len(r[0]) for r in rows))
    amounts = np.zeros((n, max_m), dtype=np.float64)
    exponents = np.zeros((n, max_m), dtype=np.float64)
    accrued = np.empty(n, dtype=np.float64)
    eff_freqs = np.empty(n, dtype=np.float64)
    use_simple = np.empty(n, dtype=np.bool_)
    is_maturity = np.empty(n, dtype=np.bool_)
    for i, (amts, exps, acc, eff_f, simple, at_mat) in enumerate(rows):
        m = len(amts)
        if m > 0:
            amounts[i, :m] = amts
            exponents[i, :m] = exps
        accrued[i] = acc
        eff_freqs[i] = float(eff_f)
        use_simple[i] = simple
        is_maturity[i] = at_mat
    return PreparedBatch(
        amounts=amounts,
        exponents=exponents,
        accrued=accrued,
        face_values=np.asarray(face_values, dtype=np.float64),
        eff_freqs=eff_freqs,
        use_simple=use_simple,
        is_maturity=is_maturity,
    )


def prepare_batch_unpacked(
    term_sheets: Sequence[TermSheet],
    settlement_dates: Sequence[date] | date,
    compounding_frequencies: Sequence[int | None] | int | None = None,
) -> PreparedBatch:
    """Encode a batch of term sheets and settlement dates into dense NumPy arrays."""
    n = len(term_sheets)
    dates = _normalize_settlements(settlement_dates, n)
    comp_freqs = _normalize_compounding(compounding_frequencies, n)
    rows = [
        _encode_single_bond(ts, dt, cf)
        for ts, dt, cf in zip(term_sheets, dates, comp_freqs, strict=True)
    ]
    faces = [float(ts.face_value) for ts in term_sheets]
    return _pack_rows(rows, faces)


def price_prepared_batch(
    prepared: PreparedBatch,
    ytms: Sequence[float] | FloatArray,
) -> BatchBondPrices:
    """Vectorized float64 street-convention pricing on a PreparedBatch.

    Formula:
        Dirty_i = sum_k CF_{i,k} / (1 + y_i / f_i) ** tau_{i,k}
                  (or CF_{i,0} / (1 + tau_{i,0} * y_i / f_i) in final partial period)
        Clean_i = Dirty_i - Accrued_i
    """
    n = prepared.amounts.shape[0]
    y_arr = np.asarray(ytms, dtype=np.float64)
    if y_arr.ndim != 1 or y_arr.shape[0] != n:
        raise ValueError(f"ytms must be 1D of length {n}, got shape {y_arr.shape}.")
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return BatchBondPrices(empty, empty, empty, empty, empty)
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("All ytms must be finite.")
    per_rate = y_arr / prepared.eff_freqs
    bases = 1.0 + per_rate
    active = ~prepared.is_maturity
    if np.any(active & (bases <= 0.0)):
        raise ValueError("Yield makes 1 + y/f <= 0 (domain error).")
    simple_denoms = 1.0 + prepared.exponents[:, 0] * per_rate
    if np.any(prepared.use_simple & (simple_denoms <= 0.0)):
        raise ValueError("Yield makes simple discount factor <= 0.")
    safe_bases = np.where(active, bases, 1.0)
    compound_dirty = np.sum(
        prepared.amounts / np.power(safe_bases[:, None], prepared.exponents),
        axis=1,
    )
    safe_denoms = np.where(prepared.use_simple, simple_denoms, 1.0)
    simple_dirty = prepared.amounts[:, 0] / safe_denoms
    dirty = np.where(
        prepared.is_maturity,
        0.0,
        np.where(prepared.use_simple, simple_dirty, compound_dirty),
    )
    clean = dirty - prepared.accrued
    scale = 100.0 / prepared.face_values
    return BatchBondPrices(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=prepared.accrued.copy(),
        clean_pct=clean * scale,
        dirty_pct=dirty * scale,
    )


def price_batch_from_yield(
    term_sheets: Sequence[TermSheet],
    settlement_dates: Sequence[date] | date,
    ytms: Sequence[float] | FloatArray,
    *,
    compounding_frequencies: Sequence[int | None] | int | None = None,
) -> BatchBondPrices:
    """Price a batch of bonds from YTM using the vectorized NumPy float64 engine."""
    prepared = prepare_batch_unpacked(term_sheets, settlement_dates, compounding_frequencies)
    return price_prepared_batch(prepared, ytms)

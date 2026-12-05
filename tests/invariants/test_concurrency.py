"""Concurrent pricing and LRU cache contention invariant tests."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Decimal, getcontext

import numpy as np

from bondforge import TermSheet
from bondforge.fast import (
    clear_fast_caches,
    fast_cache_info,
    price_batch_from_yield,
)
from bondforge.reference import price_from_yield


def _mixed_cases() -> list[tuple[TermSheet, date, float]]:
    """Build diverse TermSheet/settlement/yield scenarios exercising all code paths."""
    return [
        (
            TermSheet(
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.065"),
                frequency=2,
                day_count="ACT/ACT ICMA",
                issue_date=date(2024, 1, 15),
                maturity_date=date(2029, 1, 15),
                business_day_convention="following",
                calendar="INDIA",
            ),
            date(2025, 4, 15),
            0.06,
        ),
        (
            TermSheet(
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0"),
                frequency=0,
                day_count="ACT/365F",
                issue_date=date(2023, 6, 1),
                maturity_date=date(2030, 6, 1),
                business_day_convention="unadjusted",
                calendar="weekend",
            ),
            date(2025, 8, 10),
            0.0725,
        ),
        (
            TermSheet(
                face_value=Decimal("5000"),
                coupon_rate=Decimal("0.055"),
                frequency=4,
                day_count="30/360 US",
                issue_date=date(2024, 2, 10),
                first_coupon_date=date(2024, 5, 31),
                maturity_date=date(2028, 2, 29),
                business_day_convention="modified_following",
                calendar="weekend",
                eom=True,
                amortization_schedule=[
                    (date(2026, 2, 28), Decimal("0.4")),
                    (date(2028, 2, 29), Decimal("0.6")),
                ],
                step_up_schedule=[(date(2026, 8, 31), Decimal("0.07"))],
                ex_coupon_days=7,
            ),
            date(2025, 11, 26),
            0.058,
        ),
        (
            TermSheet(
                face_value=Decimal("100"),
                coupon_rate=Decimal("0.048"),
                frequency=12,
                day_count="30E/360",
                issue_date=date(2025, 1, 31),
                maturity_date=date(2027, 1, 31),
                business_day_convention="preceding",
                calendar="INDIA",
                eom=True,
            ),
            date(2025, 9, 15),
            -0.015,
        ),
        (
            TermSheet(
                face_value=Decimal("2500"),
                coupon_rate=Decimal("0.08"),
                frequency=1,
                day_count="ACT/360",
                issue_date=date(2022, 3, 15),
                maturity_date=date(2032, 3, 15),
                business_day_convention="following",
                calendar="weekend",
            ),
            date(2026, 1, 12),
            0.095,
        ),
        (
            TermSheet(
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.0625"),
                frequency=2,
                day_count="ACT/ACT ISDA",
                issue_date=date(2024, 7, 1),
                maturity_date=date(2026, 7, 1),
                business_day_convention="unadjusted",
                calendar="none",
            ),
            date(2026, 3, 10),
            0.045,
        ),
    ]


def test_concurrent_reference_pricing_exact_and_context_isolated() -> None:
    """12-thread reference pricing matches single-threaded Decimal output bit-for-bit."""
    cases = _mixed_cases()
    baseline = [price_from_yield(ts, dt, y) for ts, dt, y in cases]

    work_items = [cases[i % len(cases)] + (i % len(cases),) for i in range(96)]

    def _worker(item: tuple[TermSheet, date, float, int]) -> tuple[int, object]:
        ts, dt, y, idx = item
        # Perturb thread-local default Decimal context to verify localcontext isolation.
        getcontext().prec = 6
        return idx, price_from_yield(ts, dt, y)

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_worker, work_items))

    for idx, res in results:
        expected = baseline[idx]
        assert res.clean_price == expected.clean_price  # type: ignore[attr-defined]
        assert res.dirty_price == expected.dirty_price  # type: ignore[attr-defined]
        assert res.accrued_interest == expected.accrued_interest  # type: ignore[attr-defined]


def test_concurrent_fast_batch_and_lru_cache_contention() -> None:
    """12 threads racing on cold/warm LRU caches match single-threaded and reference outputs."""
    cases = _mixed_cases()
    # Two distinct settlement dates per TermSheet exercise both schedule_cache and row_cache.
    expanded = []
    for ts, dt, y in cases:
        expanded.append((ts, dt, y))
        expanded.append((ts, dt + timedelta(days=1), y + 0.001))
    sheets = [c[0] for c in expanded] * 3
    settles = [c[1] for c in expanded] * 3
    ytms = [c[2] + 0.0005 * i for i, c in enumerate(expanded * 3)]

    clear_fast_caches()
    baseline_fast = price_batch_from_yield(sheets, settles, ytms)
    baseline_ref = [
        price_from_yield(ts, dt, y) for ts, dt, y in zip(sheets, settles, ytms, strict=True)
    ]

    clear_fast_caches()
    barrier = threading.Barrier(12)

    def _batch_worker(worker_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if worker_id < 12:
            barrier.wait(timeout=5.0)
        shift = worker_id % len(sheets)
        rot_sheets = sheets[shift:] + sheets[:shift]
        rot_settles = settles[shift:] + settles[:shift]
        rot_ytms = ytms[shift:] + ytms[:shift]
        res = price_batch_from_yield(rot_sheets, rot_settles, rot_ytms)
        inv = (len(sheets) - shift) % len(sheets)
        return (
            np.concatenate([res.clean_price[inv:], res.clean_price[:inv]]),
            np.concatenate([res.dirty_price[inv:], res.dirty_price[:inv]]),
            np.concatenate([res.accrued_interest[inv:], res.accrued_interest[:inv]]),
        )

    with ThreadPoolExecutor(max_workers=12) as pool:
        outputs = list(pool.map(_batch_worker, range(48)))

    for clean, dirty, acc in outputs:
        assert np.array_equal(clean, baseline_fast.clean_price)
        assert np.array_equal(dirty, baseline_fast.dirty_price)
        assert np.array_equal(acc, baseline_fast.accrued_interest)
        for i, ref in enumerate(baseline_ref):
            assert abs(clean[i] - float(ref.clean_price)) < 1e-9
            assert abs(dirty[i] - float(ref.dirty_price)) < 1e-9

    stats = fast_cache_info()
    assert stats["schedule_cache"]["currsize"] == len(cases)
    assert stats["schedule_cache"]["hits"] > 0
    assert stats["row_cache"]["currsize"] == len(expanded)
    assert stats["row_cache"]["hits"] > 0

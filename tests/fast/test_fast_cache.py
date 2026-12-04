"""Tests for per-TermSheet schedule caching and fast PreparedBatch repricing."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np

from bondforge import TermSheet
from bondforge.fast import (
    clear_fast_caches,
    fast_cache_info,
    prepare_batch,
    price_batch_from_yield,
)
from bondforge.reference import price_from_yield


def _make_ts(**overrides: object) -> TermSheet:
    """Create a baseline TermSheet for schedule cache tests."""
    payload: dict[str, object] = {
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2030, 1, 15),
        "business_day_convention": "unadjusted",
        "calendar": "weekend",
        "eom": False,
    }
    payload.update(overrides)
    return TermSheet(**payload)


def test_schedule_cache_hits_and_repricing() -> None:
    """Unique TermSheets are scheduled once; repricing across yields/settlements hits cache."""
    clear_fast_caches()
    ts1 = _make_ts()
    ts2 = _make_ts(coupon_rate=Decimal("0.045"), frequency=4)
    sheets = [ts1, ts1, ts2, ts1, ts2]
    settles = [
        date(2025, 4, 15),
        date(2026, 4, 15),  # different settlement, same ts1 -> schedule cache hit!
        date(2025, 4, 15),
        date(2025, 4, 15),  # exact duplicate (ts1, 2025-04-15) -> row cache hit!
        date(2025, 4, 15),  # exact duplicate (ts2, 2025-04-15) -> row cache hit!
    ]
    ytms = np.array([0.05, 0.055, 0.04, 0.07, 0.035], dtype=np.float64)

    res = price_batch_from_yield(sheets, settles, ytms)
    info = fast_cache_info()
    assert info["schedule_cache"]["misses"] == 2
    assert info["schedule_cache"]["hits"] == 1
    assert info["row_cache"]["misses"] == 3
    assert info["row_cache"]["hits"] == 2

    # PreparedBatch repricing at new yields avoids any cache calls and matches reference
    prepared = prepare_batch(sheets, settles)
    new_ytms = np.array([0.08, 0.02, -0.01, 0.12, 0.05], dtype=np.float64)
    re_res = prepared.price(new_ytms)
    for i, (ts, dt, y) in enumerate(zip(sheets, settles, new_ytms, strict=True)):
        ref = price_from_yield(ts, dt, float(y))
        assert abs(re_res.clean_price[i] - float(ref.clean_price)) < 1e-11
        assert abs(res.accrued_interest[i] - float(ref.accrued_interest)) < 1e-11

"""Tests for the vectorized NumPy float64 pricing engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondforge import TermSheet
from bondforge.fast import price_batch_from_yield
from bondforge.reference import price_from_yield


def _make_ts(**overrides: object) -> TermSheet:
    """Create a baseline TermSheet for fast pricing tests."""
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


def test_fast_batch_matches_reference_across_bond_types() -> None:
    """Vectorized NumPy batch matches Decimal reference across heterogeneous bonds."""
    sheets = [
        _make_ts(),
        _make_ts(frequency=0, coupon_rate=0, day_count="ACT/365F"),
        _make_ts(issue_date=date(2025, 1, 15), maturity_date=date(2025, 7, 15)),
        _make_ts(
            frequency=1,
            day_count="30/360 US",
            amortization_schedule=[
                (date(2027, 1, 15), Decimal("0.4")),
                (date(2030, 1, 15), Decimal("0.6")),
            ],
            step_up_schedule=[(date(2028, 1, 15), Decimal("0.08"))],
        ),
        _make_ts(ex_coupon_days=7),
        _make_ts(),  # maturity edge case
    ]
    settles = [
        date(2025, 4, 15),
        date(2026, 1, 15),
        date(2025, 5, 1),
        date(2025, 9, 1),
        date(2025, 7, 10),
        date(2030, 1, 15),
    ]
    ytms = np.array([0.055, 0.07, -0.02, 0.0625, 0.04, 0.05], dtype=np.float64)

    fast_res = price_batch_from_yield(sheets, settles, ytms)
    for i, (ts, dt, y) in enumerate(zip(sheets, settles, ytms, strict=True)):
        ref = price_from_yield(ts, dt, float(y))
        assert abs(fast_res.clean_price[i] - float(ref.clean_price)) < 1e-11
        assert abs(fast_res.dirty_price[i] - float(ref.dirty_price)) < 1e-11
        assert abs(fast_res.accrued_interest[i] - float(ref.accrued_interest)) < 1e-11


def test_fast_batch_empty_and_validation_errors() -> None:
    """Empty batches return empty arrays; mismatched lengths or invalid yields raise."""
    empty = price_batch_from_yield([], [], [])
    assert empty.clean_price.shape == (0,)

    ts = _make_ts()
    with pytest.raises(ValueError, match="length"):
        price_batch_from_yield([ts], [date(2025, 4, 15)], [0.05, 0.06])
    with pytest.raises(ValueError, match="domain error"):
        price_batch_from_yield([ts], date(2025, 4, 15), [-2.0])
    with pytest.raises(ValueError, match="finite"):
        price_batch_from_yield([ts], date(2025, 4, 15), [float("nan")])

"""Malformed-input and clean error-handling tests across all BondForge layers."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from bondforge import TermSheet
from bondforge.cli import main as cli_main
from bondforge.conventions import load_calendar_from_json
from bondforge.curve import ZeroCurve
from bondforge.elasticity import estimate_demand_elasticity
from bondforge.fast import price_batch_from_yield
from bondforge.reference import price_from_yield
from bondforge.schedule import generate_schedule
from bondforge.solver import yield_from_price


def _valid_ts(**overrides: object) -> TermSheet:
    """Construct a valid TermSheet baseline."""
    payload: dict[str, object] = {
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2030, 1, 15),
        "business_day_convention": "unadjusted",
        "calendar": "weekend",
    }
    payload.update(overrides)
    return TermSheet(**payload)


def test_malformed_term_sheet_inputs_raise_validation_error() -> None:
    """Invalid TermSheet dates, fractions, types, and extra fields raise ValidationError."""
    bad_payloads: list[dict[str, object]] = [
        {"issue_date": date(2030, 1, 15), "maturity_date": date(2025, 1, 15)},
        {"first_coupon_date": date(2024, 12, 1)},
        {"face_value": "not-a-decimal"},
        {"face_value": Decimal("1e22")},
        {"coupon_rate": "-0.01"},
        {"frequency": 3},
        {"amortization_schedule": [(date(2027, 1, 15), "0.3"), (date(2030, 1, 15), "0.3")]},
        {"amortization_schedule": "bad-schedule"},
        {"step_up_schedule": [(date(2028, 1, 15), "-0.02")]},
        {"unknown_key": 123},
    ]
    for bad in bad_payloads:
        with pytest.raises(ValidationError):
            _valid_ts(**bad)


def test_unknown_conventions_and_malformed_calendar_json(tmp_path: Path) -> None:
    """Unknown day-count/BDC/calendar and malformed JSON calendars raise ValueError."""
    bad_dc = _valid_ts(day_count="INVALID/DC")
    with pytest.raises(ValueError, match="Unknown day-count"):
        price_from_yield(bad_dc, date(2025, 4, 15), Decimal("0.05"))

    bad_cal = _valid_ts(calendar="NON_EXISTENT_CAL")
    with pytest.raises(ValueError, match="Unknown calendar"):
        generate_schedule(bad_cal)

    bad_bdc = _valid_ts(business_day_convention="weird_roll")
    with pytest.raises(ValueError, match="Unknown business-day"):
        generate_schedule(bad_bdc)

    bad_json = tmp_path / "bad_cal.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_calendar_from_json(bad_json)

    bad_days = tmp_path / "bad_days.json"
    bad_days.write_text(
        '{"name": "X", "holidays": ["2025-01-01"], "weekend_days": [9]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="weekend_days"):
        load_calendar_from_json(bad_days)


def test_malformed_pricing_solver_curve_and_batch_inputs() -> None:
    """Domain-invalid yields, settlements, curves, and batches raise ValueError."""
    ts = _valid_ts()
    with pytest.raises(ValueError, match="finite"):
        price_from_yield(ts, date(2025, 4, 15), "NaN")
    with pytest.raises(ValueError, match="domain error"):
        price_from_yield(ts, date(2025, 4, 15), Decimal("-2.0"))
    with pytest.raises(ValueError, match="settlement_date"):
        price_from_yield(ts, date(2031, 1, 1), Decimal("0.05"))
    with pytest.raises(ValueError, match="strictly positive"):
        yield_from_price(ts, date(2025, 4, 15), clean_price=Decimal("-500"))
    with pytest.raises(ValueError, match="length"):
        price_batch_from_yield([ts], [date(2025, 4, 15), date(2025, 4, 16)], [0.05])

    with pytest.raises(ValueError, match="at least one"):
        ZeroCurve([])
    with pytest.raises(ValueError, match="strictly increasing"):
        ZeroCurve([(1, 0.04), (1, 0.05)])
    with pytest.raises(ValueError, match="Unsupported interpolation"):
        ZeroCurve([(1, 0.04)], interpolation="cubic")  # type: ignore[arg-type]


def test_malformed_elasticity_and_cli_inputs(tmp_path: Path) -> None:
    """Malformed demand observations and malformed CLI JSON files fail cleanly."""
    with pytest.raises(ValueError, match="finite"):
        estimate_demand_elasticity([100.0, float("nan"), 110.0], [10.0, 9.0, 8.0])
    with pytest.raises(ValueError, match="strictly positive"):
        estimate_demand_elasticity([100.0, 105.0, 110.0], [10.0, -1.0, 8.0])

    bad_file = tmp_path / "bad_ts.json"
    bad_file.write_text('{"face_value": -10}', encoding="utf-8")
    assert cli_main(["price", str(bad_file), "--yield", "0.05"]) == 1

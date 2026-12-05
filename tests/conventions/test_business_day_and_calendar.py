"""Tests for business-day roll conventions and holiday calendars."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from bondforge.conventions import (
    adjust_date,
    get_calendar,
    load_calendar_from_json,
)


def test_weekend_calendar_and_business_day_conventions() -> None:
    """Following, Modified Following, Preceding, and Unadjusted handle weekends/month-end."""
    # 2025-05-31 is Saturday; Following crosses into June 2, Modified Following goes to May 30.
    sat_month_end = date(2025, 5, 31)
    assert adjust_date(sat_month_end, "unadjusted", "weekend") == date(2025, 5, 31)
    assert adjust_date(sat_month_end, "following", "weekend") == date(2025, 6, 2)
    assert adjust_date(sat_month_end, "preceding", "weekend") == date(2025, 5, 30)
    assert adjust_date(sat_month_end, "modified_following", "weekend") == date(2025, 5, 30)

    # Mid-month Saturday 2025-05-17 -> Following & Modified Following both go to Monday 2025-05-19
    sat_mid = date(2025, 5, 17)
    assert adjust_date(sat_mid, "following", "weekend") == date(2025, 5, 19)
    assert adjust_date(sat_mid, "modified_following", "weekend") == date(2025, 5, 19)


def test_india_sample_calendar_and_business_day_shift() -> None:
    """Shipped sample INDIA holiday calendar (JSON, user-extensible) skips configured holidays."""
    india = get_calendar("INDIA")
    assert not india.is_business_day(date(2025, 8, 15))  # Independence Day (Friday)
    assert not india.is_business_day(date(2025, 10, 2))  # Gandhi Jayanti (Thursday)
    assert india.is_business_day(date(2025, 8, 14))

    # 2025-08-15 is Friday holiday -> Following rolls past weekend to Monday 2025-08-18
    assert adjust_date(date(2025, 8, 15), "following", "INDIA") == date(2025, 8, 18)
    assert adjust_date(date(2025, 8, 15), "preceding", "INDIA") == date(2025, 8, 14)

    # T+2 settlement across Independence Day + weekend: Aug 14 + 2 biz days = Aug 19
    assert india.add_business_days(date(2025, 8, 14), 2) == date(2025, 8, 19)
    assert india.add_business_days(date(2025, 8, 19), -2) == date(2025, 8, 14)


def test_load_custom_json_calendar(tmp_path: Path) -> None:
    """Custom JSON holiday calendars load and validate cleanly."""
    cal_file = tmp_path / "custom.json"
    cal_file.write_text(
        json.dumps({"name": "TEST_CAL", "weekend_days": [5, 6], "holidays": ["2025-07-04"]}),
        encoding="utf-8",
    )
    cal = load_calendar_from_json(cal_file)
    assert cal.name == "TEST_CAL"
    assert not cal.is_business_day(date(2025, 7, 4))
    assert adjust_date(date(2025, 7, 4), "following", cal) == date(2025, 7, 7)

    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps({"name": "BAD"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid calendar JSON"):
        load_calendar_from_json(bad_file)


def test_unknown_calendar_or_convention_raises() -> None:
    """Unregistered calendar or business-day convention raises ValueError."""
    with pytest.raises(ValueError, match="Unknown calendar"):
        get_calendar("MARS")
    with pytest.raises(ValueError, match="Unknown business-day convention"):
        adjust_date(date(2025, 1, 1), "mystery", "weekend")

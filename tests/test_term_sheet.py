"""Tests for the TermSheet domain model and its validation invariants."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from bondforge import TermSheet


def _base_kwargs(**overrides: object) -> dict[str, object]:
    """Return a valid baseline fixed-rate TermSheet payload with optional overrides."""
    payload: dict[str, object] = {
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.05"),
        "frequency": 2,
        "day_count": "ACT/ACT_ICMA",
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2030, 1, 15),
        "business_day_convention": "following",
        "calendar": "TARGET",
        "eom": False,
        "ex_coupon_days": 0,
        "settlement_lag_days": 2,
    }
    payload.update(overrides)
    return payload


def test_valid_fixed_bond_and_immutability() -> None:
    """Valid term sheet parses cleanly, strips strings, and is immutable."""
    ts = TermSheet(
        **_base_kwargs(
            face_value=1000.0,
            coupon_rate="0.0625",
            day_count="  30/360_US  ",
            first_coupon_date=date(2025, 7, 15),
        )
    )
    assert ts.face_value == Decimal("1000.0")
    assert ts.coupon_rate == Decimal("0.0625")
    assert ts.day_count == "30/360_US"
    with pytest.raises(ValidationError):
        ts.coupon_rate = Decimal("0.04")  # type: ignore[misc]


def test_valid_zero_coupon_bond() -> None:
    """Zero-coupon bond is accepted when coupon_rate is 0 and no coupon extras set."""
    ts = TermSheet(**_base_kwargs(frequency=0, coupon_rate=0))
    assert ts.frequency == 0
    assert ts.coupon_rate == Decimal("0")


def test_valid_amortizing_and_step_up_bond() -> None:
    """Valid amortization (summing to 1) and step-up schedules are accepted."""
    third = Decimal("1") / Decimal("3")
    ts = TermSheet(
        **_base_kwargs(
            amortization_schedule=[
                (date(2028, 1, 15), third),
                (date(2029, 1, 15), third),
                (date(2030, 1, 15), third),
            ],
            step_up_schedule=[
                (date(2027, 1, 15), Decimal("0.06")),
                (date(2029, 1, 15), Decimal("0.07")),
            ],
            ex_coupon_days=7,
            eom=True,
        )
    )
    assert ts.amortization_schedule is not None
    assert len(ts.amortization_schedule) == 3
    assert ts.step_up_schedule is not None
    assert ts.step_up_schedule[1][1] == Decimal("0.07")


@pytest.mark.parametrize(
    "bad_face",
    [0, -100, "NaN", "Infinity", True, "not-a-num", Decimal("1e22")],
)
def test_invalid_face_value_rejected(bad_face: object) -> None:
    """Non-positive, non-finite, boolean, unparseable, or >22-int-digit face is rejected."""
    with pytest.raises(ValidationError):
        TermSheet(**_base_kwargs(face_value=bad_face))


def test_max_22_integer_digits_face_value_accepted() -> None:
    """face_value with 22 integer digits is accepted cleanly."""
    ts = TermSheet(**_base_kwargs(face_value=Decimal("9" * 22)))
    assert ts.face_value == Decimal("9" * 22)


@pytest.mark.parametrize("bad_rate", [-0.01, "NaN", "-Infinity", False])
def test_invalid_coupon_rate_rejected(bad_rate: object) -> None:
    """Negative, non-finite, or boolean coupon_rate is rejected."""
    with pytest.raises(ValidationError):
        TermSheet(**_base_kwargs(coupon_rate=bad_rate))


@pytest.mark.parametrize("bad_freq", [-1, 3, 6, 24, True, False])
def test_invalid_frequency_rejected(bad_freq: object) -> None:
    """Only literal 0, 1, 2, 4, 12 (excluding booleans) are valid frequencies."""
    with pytest.raises(ValidationError):
        TermSheet(**_base_kwargs(frequency=bad_freq))


def test_date_ordering_validation() -> None:
    """Maturity must follow issue; first_coupon_date must lie in (issue, maturity]."""
    with pytest.raises(ValidationError, match="maturity_date"):
        TermSheet(**_base_kwargs(maturity_date=date(2025, 1, 15)))
    with pytest.raises(ValidationError, match="maturity_date"):
        TermSheet(**_base_kwargs(maturity_date=date(2024, 1, 15)))
    with pytest.raises(ValidationError, match="first_coupon_date"):
        TermSheet(**_base_kwargs(first_coupon_date=date(2025, 1, 15)))
    with pytest.raises(ValidationError, match="first_coupon_date"):
        TermSheet(**_base_kwargs(first_coupon_date=date(2030, 1, 16)))


def test_zero_coupon_invariants() -> None:
    """Zero-coupon bonds forbid positive coupon, first_coupon, step_up, and ex_coupon."""
    with pytest.raises(ValidationError, match="coupon_rate == 0"):
        TermSheet(**_base_kwargs(frequency=0, coupon_rate=Decimal("0.03")))
    with pytest.raises(ValidationError, match="first_coupon_date"):
        TermSheet(
            **_base_kwargs(frequency=0, coupon_rate=0, first_coupon_date=date(2026, 1, 15))
        )
    with pytest.raises(ValidationError, match="step_up_schedule"):
        TermSheet(
            **_base_kwargs(
                frequency=0,
                coupon_rate=0,
                step_up_schedule=[(date(2026, 1, 15), Decimal("0.02"))],
            )
        )
    with pytest.raises(ValidationError, match="ex_coupon_days"):
        TermSheet(**_base_kwargs(frequency=0, coupon_rate=0, ex_coupon_days=5))


@pytest.mark.parametrize("field", ["day_count", "business_day_convention", "calendar"])
def test_blank_convention_names_rejected(field: str) -> None:
    """Whitespace-only convention or calendar identifiers are rejected."""
    with pytest.raises(ValidationError):
        TermSheet(**_base_kwargs(**{field: "   "}))


def test_ex_coupon_and_settlement_lag_bounds() -> None:
    """Negative, boolean, or oversized day lags are rejected."""
    with pytest.raises(ValidationError):
        TermSheet(**_base_kwargs(ex_coupon_days=-1))
    with pytest.raises(ValidationError):
        TermSheet(**_base_kwargs(ex_coupon_days=True))
    with pytest.raises(ValidationError, match="ex_coupon_days"):
        TermSheet(
            **_base_kwargs(
                issue_date=date(2025, 1, 1),
                maturity_date=date(2025, 1, 10),
                ex_coupon_days=9,
            )
        )
    with pytest.raises(ValidationError):
        TermSheet(**_base_kwargs(settlement_lag_days=-1))
    with pytest.raises(ValidationError):
        TermSheet(**_base_kwargs(settlement_lag_days=False))


def test_amortization_schedule_validation() -> None:
    """Amortization schedules must be non-empty, ordered, in range, and sum to 1."""
    with pytest.raises(ValidationError, match="empty"):
        TermSheet(**_base_kwargs(amortization_schedule=[]))
    with pytest.raises(ValidationError, match="pair"):
        TermSheet(**_base_kwargs(amortization_schedule=[(date(2028, 1, 15),)]))
    with pytest.raises(ValidationError, match="sum to 1"):
        TermSheet(
            **_base_kwargs(
                amortization_schedule=[
                    (date(2028, 1, 15), Decimal("0.4")),
                    (date(2030, 1, 15), Decimal("0.5")),
                ]
            )
        )
    with pytest.raises(ValidationError, match="strictly increasing"):
        TermSheet(
            **_base_kwargs(
                amortization_schedule=[
                    (date(2029, 1, 15), Decimal("0.5")),
                    (date(2029, 1, 15), Decimal("0.5")),
                ]
            )
        )
    with pytest.raises(ValidationError, match="amortization_schedule dates"):
        TermSheet(
            **_base_kwargs(
                amortization_schedule=[(date(2025, 1, 15), Decimal("1"))]
            )
        )
    with pytest.raises(ValidationError, match="amortization fraction"):
        TermSheet(
            **_base_kwargs(
                amortization_schedule=[
                    (date(2028, 1, 15), Decimal("0")),
                    (date(2030, 1, 15), Decimal("1")),
                ]
            )
        )


def test_step_up_schedule_validation() -> None:
    """Step-up schedules must be non-empty, ordered in (issue, maturity), rate >= 0."""
    with pytest.raises(ValidationError, match="empty"):
        TermSheet(**_base_kwargs(step_up_schedule=[]))
    with pytest.raises(ValidationError, match="step_up_schedule dates"):
        TermSheet(
            **_base_kwargs(step_up_schedule=[(date(2030, 1, 15), Decimal("0.06"))])
        )
    with pytest.raises(ValidationError, match="strictly increasing"):
        TermSheet(
            **_base_kwargs(
                step_up_schedule=[
                    (date(2028, 1, 15), Decimal("0.06")),
                    (date(2027, 1, 15), Decimal("0.07")),
                ]
            )
        )
    with pytest.raises(ValidationError, match="non-negative"):
        TermSheet(
            **_base_kwargs(step_up_schedule=[(date(2028, 1, 15), Decimal("-0.01"))])
        )


def test_extra_fields_forbidden() -> None:
    """Unknown fields on TermSheet are rejected."""
    with pytest.raises(ValidationError):
        TermSheet(**_base_kwargs(unknown_field="oops"))

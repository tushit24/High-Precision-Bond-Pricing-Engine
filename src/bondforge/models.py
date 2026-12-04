"""Core domain models for BondForge."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

CouponFrequency = Literal[0, 1, 2, 4, 12]

_AMORT_SUM_TOL = Decimal("1e-12")
_MAX_FACE_EXCLUSIVE = Decimal("1e22")
_ONE = Decimal("1")
_ZERO = Decimal("0")


def _reject_bool_int(value: object) -> object:
    """Reject booleans before integer validation since bool subclasses int."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid for an integer field.")
    return value


def _coerce_finite_decimal(value: object) -> Decimal:
    """Reject booleans and non-finite numbers, converting floats via str."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid for a decimal field.")
    if not isinstance(value, (Decimal, int, float, str)):
        raise ValueError(f"Invalid decimal value: {value!r}")
    try:
        dec = Decimal(str(value)) if isinstance(value, float) else Decimal(value)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid decimal value: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError("Decimal value must be finite (not NaN or Infinity).")
    return dec


def _validate_non_empty_str(value: str, field_name: str) -> str:
    """Ensure convention and calendar identifiers are non-empty."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return cleaned


def _validate_dates(
    issue_date: date,
    maturity_date: date,
    first_coupon_date: date | None,
) -> None:
    """Validate issue, first coupon, and maturity date ordering."""
    if maturity_date <= issue_date:
        raise ValueError("maturity_date must be strictly after issue_date.")
    if first_coupon_date is not None:
        if first_coupon_date <= issue_date:
            raise ValueError("first_coupon_date must be strictly after issue_date.")
        if first_coupon_date > maturity_date:
            raise ValueError("first_coupon_date must be on or before maturity_date.")


def _validate_zero_coupon(term_sheet: TermSheet) -> None:
    """Enforce invariants for zero-coupon bonds (frequency == 0)."""
    if term_sheet.frequency != 0:
        return
    if term_sheet.coupon_rate != _ZERO:
        raise ValueError("Zero-coupon bond (frequency=0) must have coupon_rate == 0.")
    if term_sheet.first_coupon_date is not None:
        raise ValueError("Zero-coupon bond (frequency=0) cannot specify first_coupon_date.")
    if term_sheet.step_up_schedule is not None:
        raise ValueError("Zero-coupon bond (frequency=0) cannot specify step_up_schedule.")
    if term_sheet.ex_coupon_days != 0:
        raise ValueError("Zero-coupon bond (frequency=0) must have ex_coupon_days == 0.")


def _validate_amortization(
    schedule: tuple[tuple[date, Decimal], ...] | None,
    issue_date: date,
    maturity_date: date,
) -> None:
    """Validate strictly increasing amortization dates in (issue, maturity] summing to 1."""
    if schedule is None:
        return
    if not schedule:
        raise ValueError("amortization_schedule, if provided, must not be empty.")
    prev_date: date | None = None
    total = _ZERO
    for amort_date, fraction in schedule:
        if amort_date <= issue_date or amort_date > maturity_date:
            raise ValueError("amortization_schedule dates must be in (issue_date, maturity_date].")
        if prev_date is not None and amort_date <= prev_date:
            raise ValueError("amortization_schedule dates must be strictly increasing.")
        if fraction <= _ZERO or fraction > _ONE:
            raise ValueError("Each amortization fraction must be in (0, 1].")
        prev_date = amort_date
        total += fraction
    if abs(total - _ONE) > _AMORT_SUM_TOL:
        raise ValueError(f"amortization_schedule fractions must sum to 1, got {total}.")


def _validate_step_up(
    schedule: tuple[tuple[date, Decimal], ...] | None,
    issue_date: date,
    maturity_date: date,
) -> None:
    """Validate strictly increasing step-up dates in (issue, maturity) with rate >= 0."""
    if schedule is None:
        return
    if not schedule:
        raise ValueError("step_up_schedule, if provided, must not be empty.")
    prev_date: date | None = None
    for step_date, rate in schedule:
        if step_date <= issue_date or step_date >= maturity_date:
            raise ValueError("step_up_schedule dates must be in (issue_date, maturity_date).")
        if prev_date is not None and step_date <= prev_date:
            raise ValueError("step_up_schedule dates must be strictly increasing.")
        if rate < _ZERO:
            raise ValueError("step_up_schedule rates must be non-negative.")
        prev_date = step_date


class TermSheet(BaseModel):
    """Immutable, strictly validated bond term sheet driving pricing and schedules.

    Every pricing calculation derives cash flows and accrual fractions solely from
    these contractual fields and pluggable convention definitions.
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True, extra="forbid")

    face_value: Decimal = Field(..., description="Redemption notional amount (> 0).")
    coupon_rate: Decimal = Field(..., description="Annualized coupon rate as decimal (>= 0).")
    frequency: CouponFrequency = Field(
        ...,
        description="Coupon payments per year: 0 (zero-coupon), 1, 2, 4, or 12.",
    )
    day_count: str = Field(..., min_length=1, description="Pluggable day-count convention name.")
    issue_date: date = Field(..., description="Bond issue / dated date.")
    first_coupon_date: date | None = Field(
        default=None,
        description="Optional explicit first coupon date for odd first period.",
    )
    maturity_date: date = Field(..., description="Final redemption maturity date.")
    business_day_convention: str = Field(
        default="following",
        min_length=1,
        description="Pluggable business-day roll convention name.",
    )
    calendar: str = Field(
        default="weekend",
        min_length=1,
        description="Pluggable holiday calendar name.",
    )
    eom: bool = Field(default=False, description="End-of-month schedule generation rule.")
    amortization_schedule: tuple[tuple[date, Decimal], ...] | None = Field(
        default=None,
        description="Optional sequence of (date, fraction of face) summing to 1.",
    )
    step_up_schedule: tuple[tuple[date, Decimal], ...] | None = Field(
        default=None,
        description="Optional sequence of (effective_date, new_annual_coupon_rate).",
    )
    ex_coupon_days: int = Field(
        default=0,
        ge=0,
        description="Number of days prior to coupon date when bond trades ex-coupon.",
    )
    settlement_lag_days: int = Field(
        default=0,
        ge=0,
        description="Standard settlement lag in business days (T+N).",
    )

    @field_validator("frequency", "ex_coupon_days", "settlement_lag_days", mode="before")
    @classmethod
    def _guard_int_not_bool(cls, value: object) -> object:
        return _reject_bool_int(value)

    @field_validator("face_value", mode="before")
    @classmethod
    def _parse_face_value(cls, value: object) -> Decimal:
        dec = _coerce_finite_decimal(value)
        if dec <= _ZERO:
            raise ValueError("face_value must be strictly positive.")
        if dec >= _MAX_FACE_EXCLUSIVE:
            raise ValueError("face_value must have at most 22 integer digits.")
        return dec

    @field_validator("coupon_rate", mode="before")
    @classmethod
    def _parse_coupon_rate(cls, value: object) -> Decimal:
        dec = _coerce_finite_decimal(value)
        if dec < _ZERO:
            raise ValueError("coupon_rate must be non-negative.")
        return dec

    @field_validator("day_count", "business_day_convention", "calendar")
    @classmethod
    def _check_non_empty_name(cls, value: str, info: ValidationInfo) -> str:
        return _validate_non_empty_str(value, str(info.field_name))

    @field_validator("amortization_schedule", "step_up_schedule", mode="before")
    @classmethod
    def _parse_schedule_decimals(
        cls, value: object
    ) -> list[tuple[object, Decimal]] | None:
        if value is None:
            return None
        if not isinstance(value, (list, tuple)):
            raise ValueError("Schedule must be a list or tuple of (date, value) pairs.")
        parsed: list[tuple[object, Decimal]] = []
        for item in value:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Each schedule entry must be a (date, value) pair.")
            parsed.append((item[0], _coerce_finite_decimal(item[1])))
        return parsed

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> TermSheet:
        _validate_dates(self.issue_date, self.maturity_date, self.first_coupon_date)
        _validate_zero_coupon(self)
        _validate_amortization(self.amortization_schedule, self.issue_date, self.maturity_date)
        _validate_step_up(self.step_up_schedule, self.issue_date, self.maturity_date)
        if self.ex_coupon_days > 0 and self.ex_coupon_days >= (
            self.maturity_date - self.issue_date
        ).days:
            raise ValueError("ex_coupon_days must be smaller than the bond life in days.")
        return self

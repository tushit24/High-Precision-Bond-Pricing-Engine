"""Pydantic request and response schemas for the BondForge FastAPI service."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bondforge.models import TermSheet

_STRICT = ConfigDict(extra="forbid")


class ErrorDetail(BaseModel):
    """Structured API error payload without internal stack traces."""

    model_config = _STRICT
    code: str
    message: str
    details: list[dict[str, object]] | None = None


class ErrorResponse(BaseModel):
    """Envelope for all structured API error responses."""

    model_config = _STRICT
    error: ErrorDetail


class HealthResponse(BaseModel):
    """Health check response payload."""

    model_config = _STRICT
    status: Literal["ok"]
    service: str
    version: str


class CurveInput(BaseModel):
    """Zero-coupon yield curve specification for curve discounting."""

    model_config = _STRICT
    points: list[tuple[Decimal, Decimal]] = Field(..., min_length=1)
    interpolation: Literal["linear_zero", "log_linear_df"] = "linear_zero"
    compounding: Literal["continuous", "annual", "semiannual"] = "continuous"
    day_count: str = "ACT/365F"


class RiskOutput(BaseModel):
    """Analytical risk and elasticity outputs serialized as exact Decimal strings."""

    model_config = _STRICT
    macaulay_duration: str
    modified_duration: str
    convexity: str
    dv01: str
    price_yield_elasticity: str


class PriceRequest(BaseModel):
    """Request payload for POST /price."""

    model_config = _STRICT
    term_sheet: TermSheet
    settlement_date: date
    ytm: Decimal | None = None
    curve: CurveInput | None = None
    z_spread: Decimal = Decimal("0")
    compounding_frequency: int | None = None
    include_risk: bool = True

    @model_validator(mode="after")
    def _check_pricing_mode(self) -> PriceRequest:
        if (self.ytm is None) == (self.curve is None):
            raise ValueError("Provide exactly one of ytm or curve.")
        return self


class PriceResponse(BaseModel):
    """Response payload for POST /price."""

    model_config = _STRICT
    clean_price: str
    dirty_price: str
    accrued_interest: str
    clean_pct: str
    dirty_pct: str
    risk: RiskOutput | None = None


class YieldRequest(BaseModel):
    """Request payload for POST /yield."""

    model_config = _STRICT
    term_sheet: TermSheet
    settlement_date: date
    clean_price: Decimal | None = None
    dirty_price: Decimal | None = None
    initial_guess: Decimal | None = None
    compounding_frequency: int | None = None

    @model_validator(mode="after")
    def _check_price_input(self) -> YieldRequest:
        if (self.clean_price is None) == (self.dirty_price is None):
            raise ValueError("Provide exactly one of clean_price or dirty_price.")
        return self


class YieldResponse(BaseModel):
    """Response payload for POST /yield."""

    model_config = _STRICT
    ytm: str
    clean_price: str
    dirty_price: str
    accrued_interest: str
    risk: RiskOutput


class BatchItem(BaseModel):
    """Single item in a vectorized batch pricing request."""

    model_config = _STRICT
    id: str | None = Field(default=None, max_length=128)
    term_sheet: TermSheet
    settlement_date: date
    ytm: float
    compounding_frequency: int | None = None

    @model_validator(mode="after")
    def _check_finite_ytm(self) -> BatchItem:
        import math

        if not math.isfinite(self.ytm):
            raise ValueError("ytm must be finite.")
        if self.compounding_frequency is not None and self.compounding_frequency <= 0:
            raise ValueError("compounding_frequency must be positive.")
        return self


MAX_BATCH_ITEMS = 10_000


class BatchRequest(BaseModel):
    """Request payload for POST /batch (envelope-level check only)."""

    model_config = _STRICT
    items: list[Any] = Field(..., min_length=1, max_length=MAX_BATCH_ITEMS)


class BatchResultItem(BaseModel):
    """Single bond pricing result from the fast vectorized engine."""

    model_config = _STRICT
    index: int
    id: str | None = None
    clean_price: float
    dirty_price: float
    accrued_interest: float
    clean_pct: float
    dirty_pct: float


class BatchRowErrorDetail(BaseModel):
    """Sanitized validation or domain error details for one batch row."""

    model_config = _STRICT
    code: str
    field: str
    message: str
    details: list[dict[str, object]] | None = None


class BatchRowError(BaseModel):
    """Per-row error envelope returned by POST /batch."""

    model_config = _STRICT
    index: int
    id: str | None = None
    error: BatchRowErrorDetail


class BatchResponse(BaseModel):
    """Response payload for POST /batch."""

    model_config = _STRICT
    count: int
    error_count: int = 0
    results: list[BatchResultItem]
    errors: list[BatchRowError] = Field(default_factory=list)


class ScheduleRequest(BaseModel):
    """Request payload for POST /schedule."""

    model_config = _STRICT
    term_sheet: TermSheet
    settlement_date: date | None = None


class SchedulePeriodOutput(BaseModel):
    """Single period cash-flow row in a generated bond schedule."""

    model_config = _STRICT
    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_rate: str
    coupon_amount: str
    principal_repayment: str
    total_cash_flow: str
    outstanding_principal: str
    is_stub: bool


class ScheduleResponse(BaseModel):
    """Response payload for POST /schedule."""

    model_config = _STRICT
    periods: list[SchedulePeriodOutput]
    total_principal: str
    accrued_interest: str | None = None


class ElasticityRequest(BaseModel):
    """Request payload for POST /elasticity (analytical price-yield or demand)."""

    model_config = _STRICT
    term_sheet: TermSheet | None = None
    settlement_date: date | None = None
    ytm: Decimal | None = None
    compounding_frequency: int | None = None
    prices: list[float] | None = None
    quantities: list[float] | None = None
    n_boot: int = Field(default=1000, ge=20, le=10000)
    seed: int = 42
    price_bounds: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _check_mode(self) -> ElasticityRequest:
        has_bond = (
            self.term_sheet is not None
            and self.settlement_date is not None
            and self.ytm is not None
        )
        has_any_bond = any(
            v is not None for v in (self.term_sheet, self.settlement_date, self.ytm)
        )
        has_demand = self.prices is not None and self.quantities is not None
        has_any_demand = self.prices is not None or self.quantities is not None
        if has_bond and not has_any_demand:
            return self
        if has_demand and not has_any_bond:
            return self
        raise ValueError(
            "Provide either (term_sheet, settlement_date, ytm) OR (prices, quantities)."
        )


class ElasticityResponse(BaseModel):
    """Response payload for POST /elasticity."""

    model_config = _STRICT
    mode: Literal["price_yield", "demand"]
    elasticity: str
    modified_duration: str | None = None
    dirty_price: str | None = None
    ytm: str | None = None
    intercept: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    r_squared: float | None = None
    classification: Literal["elastic", "inelastic", "unit_elastic"] | None = None
    revenue_maximizing_price: float | None = None
    max_predicted_revenue: float | None = None
    n_observations: int | None = None

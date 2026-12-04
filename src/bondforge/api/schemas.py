"""Pydantic request and response schemas for the BondForge FastAPI service."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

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

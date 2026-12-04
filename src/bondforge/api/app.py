"""FastAPI application with structured error handling and core pricing endpoints."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from bondforge.api.schemas import (
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    PriceRequest,
    PriceResponse,
    RiskOutput,
    YieldRequest,
    YieldResponse,
)
from bondforge.curve import ZeroCurve, price_on_curve
from bondforge.elasticity import price_yield_elasticity, risk_metrics_from_yield
from bondforge.models import TermSheet
from bondforge.reference import price_from_yield
from bondforge.schedule import generate_schedule
from bondforge.solver import ConvergenceError, yield_from_price


def _error_json(
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, object]] | None = None,
) -> JSONResponse:
    """Build a structured JSON error response with zero stack-trace leakage."""
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, details=details))
    return JSONResponse(status_code=status_code, content=body.model_dump())


def _register_exception_handlers(app: FastAPI) -> None:
    """Attach structured exception handlers to the FastAPI app."""

    @app.exception_handler(RequestValidationError)
    async def _validation_exc_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del request
        cleaned = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in exc.errors()
        ]
        return _error_json(422, "validation_error", "Request validation failed.", cleaned)

    @app.exception_handler(ConvergenceError)
    async def _convergence_exc_handler(
        request: Request, exc: ConvergenceError
    ) -> JSONResponse:
        del request
        return _error_json(422, "convergence_error", str(exc))

    @app.exception_handler(ValueError)
    async def _value_exc_handler(request: Request, exc: ValueError) -> JSONResponse:
        del request
        return _error_json(400, "invalid_input", str(exc))

    @app.exception_handler(Exception)
    async def _unhandled_exc_handler(request: Request, exc: Exception) -> JSONResponse:
        del request, exc
        return _error_json(500, "internal_error", "An unexpected internal error occurred.")


def _build_risk_output(
    term_sheet: TermSheet,
    settlement_date: date,
    ytm: Decimal,
    comp_freq: int | None,
) -> RiskOutput:
    """Compute analytical risk and price-yield elasticity outputs."""
    metrics = risk_metrics_from_yield(
        term_sheet, settlement_date, ytm, compounding_frequency=comp_freq
    )
    elast = price_yield_elasticity(
        term_sheet, settlement_date, ytm, compounding_frequency=comp_freq
    )
    return RiskOutput(
        macaulay_duration=str(metrics.macaulay_duration),
        modified_duration=str(metrics.modified_duration),
        convexity=str(metrics.convexity),
        dv01=str(metrics.dv01),
        price_yield_elasticity=str(elast.elasticity),
    )


def _handle_price(req: PriceRequest) -> PriceResponse:
    """Price a bond from YTM or ZeroCurve and return clean/dirty/accrued plus risk."""
    sched = generate_schedule(req.term_sheet)
    risk_out: RiskOutput | None = None
    if req.ytm is not None:
        bp = price_from_yield(
            req.term_sheet,
            req.settlement_date,
            req.ytm,
            schedule=sched,
            compounding_frequency=req.compounding_frequency,
        )
        if req.include_risk:
            risk_out = _build_risk_output(
                req.term_sheet, req.settlement_date, req.ytm, req.compounding_frequency
            )
    else:
        assert req.curve is not None
        curve = ZeroCurve(
            req.curve.points,
            interpolation=req.curve.interpolation,
            compounding=req.curve.compounding,
            day_count=req.curve.day_count,
        )
        bp = price_on_curve(
            req.term_sheet, req.settlement_date, curve, z_spread=req.z_spread, schedule=sched
        )
    return PriceResponse(
        clean_price=str(bp.clean_price),
        dirty_price=str(bp.dirty_price),
        accrued_interest=str(bp.accrued_interest),
        clean_pct=str(bp.clean_pct),
        dirty_pct=str(bp.dirty_pct),
        risk=risk_out,
    )


def _handle_yield(req: YieldRequest) -> YieldResponse:
    """Solve YTM from clean or dirty price and compute analytical risk metrics."""
    sched = generate_schedule(req.term_sheet)
    ytm = yield_from_price(
        req.term_sheet,
        req.settlement_date,
        clean_price=req.clean_price,
        dirty_price=req.dirty_price,
        initial_guess=req.initial_guess,
        schedule=sched,
        compounding_frequency=req.compounding_frequency,
    )
    bp = price_from_yield(
        req.term_sheet,
        req.settlement_date,
        ytm,
        schedule=sched,
        compounding_frequency=req.compounding_frequency,
    )
    risk_out = _build_risk_output(
        req.term_sheet, req.settlement_date, ytm, req.compounding_frequency
    )
    return YieldResponse(
        ytm=str(ytm),
        clean_price=str(bp.clean_price),
        dirty_price=str(bp.dirty_price),
        accrued_interest=str(bp.accrued_interest),
        risk=risk_out,
    )


def _handle_health() -> HealthResponse:
    """Return service liveness metadata."""
    return HealthResponse(status="ok", service="bondforge", version="0.1.0")


def create_app() -> FastAPI:
    """Construct and configure the BondForge FastAPI application."""
    app = FastAPI(title="BondForge", version="0.1.0")
    _register_exception_handlers(app)
    app.add_api_route("/health", _handle_health, methods=["GET"], response_model=HealthResponse)
    app.add_api_route("/price", _handle_price, methods=["POST"], response_model=PriceResponse)
    app.add_api_route("/yield", _handle_yield, methods=["POST"], response_model=YieldResponse)
    return app


app = create_app()

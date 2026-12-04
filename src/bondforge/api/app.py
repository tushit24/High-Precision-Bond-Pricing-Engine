"""FastAPI application with structured error handling and core pricing endpoints."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

from bondforge.api.schemas import (
    BatchRequest,
    BatchResponse,
    BatchResultItem,
    ElasticityRequest,
    ElasticityResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    PriceRequest,
    PriceResponse,
    RiskOutput,
    SchedulePeriodOutput,
    ScheduleRequest,
    ScheduleResponse,
    YieldRequest,
    YieldResponse,
)
from bondforge.conventions import day_count_fraction
from bondforge.curve import ZeroCurve, price_on_curve
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.elasticity import (
    estimate_demand_elasticity,
    price_yield_elasticity,
    risk_metrics_from_yield,
)
from bondforge.fast import price_batch_from_yield
from bondforge.models import TermSheet
from bondforge.reference import price_from_yield, validate_settlement_date
from bondforge.schedule import accrued_interest, generate_schedule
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


def _handle_batch(req: BatchRequest) -> BatchResponse:
    """Price a batch of bonds via the vectorized NumPy fast engine."""
    sheets = [item.term_sheet for item in req.items]
    dates = [item.settlement_date for item in req.items]
    ytms = [item.ytm for item in req.items]
    freqs = [item.compounding_frequency for item in req.items]
    res = price_batch_from_yield(sheets, dates, ytms, compounding_frequencies=freqs)
    out = [
        BatchResultItem(
            clean_price=float(res.clean_price[i]),
            dirty_price=float(res.dirty_price[i]),
            accrued_interest=float(res.accrued_interest[i]),
            clean_pct=float(res.clean_pct[i]),
            dirty_pct=float(res.dirty_pct[i]),
        )
        for i in range(len(req.items))
    ]
    return BatchResponse(count=len(out), results=out)


def _handle_schedule(req: ScheduleRequest) -> ScheduleResponse:
    """Generate contractual cash-flow schedule and optional settlement accrued."""
    ts = req.term_sheet
    periods = generate_schedule(ts)
    acc_str: str | None = None
    if req.settlement_date is not None:
        validate_settlement_date(ts, req.settlement_date)
        acc_str = str(accrued_interest(ts, req.settlement_date, schedule=periods))
    out_rows: list[SchedulePeriodOutput] = []
    with localcontext(BONDFORGE_CONTEXT):
        total_prin = Decimal("0")
        for p in periods:
            dcf = (
                Decimal("0")
                if p.coupon_rate == Decimal("0")
                else day_count_fraction(
                    ts.day_count,
                    p.accrual_start,
                    p.accrual_end,
                    ref_start=p.ref_start,
                    ref_end=p.ref_end,
                    frequency=ts.frequency,
                )
            )
            cpn_amt = p.outstanding_principal * p.coupon_rate * dcf
            total_prin += p.principal_repayment
            out_rows.append(
                SchedulePeriodOutput(
                    accrual_start=p.accrual_start,
                    accrual_end=p.accrual_end,
                    payment_date=p.payment_date,
                    coupon_rate=str(p.coupon_rate),
                    coupon_amount=str(cpn_amt),
                    principal_repayment=str(p.principal_repayment),
                    total_cash_flow=str(cpn_amt + p.principal_repayment),
                    outstanding_principal=str(p.outstanding_principal),
                    is_stub=p.is_stub,
                )
            )
    return ScheduleResponse(
        periods=out_rows,
        total_principal=str(total_prin),
        accrued_interest=acc_str,
    )


def _handle_elasticity(req: ElasticityRequest) -> ElasticityResponse:
    """Compute analytical price-yield elasticity or empirical demand elasticity."""
    if req.term_sheet is not None:
        assert req.settlement_date is not None and req.ytm is not None
        res = price_yield_elasticity(
            req.term_sheet,
            req.settlement_date,
            req.ytm,
            compounding_frequency=req.compounding_frequency,
        )
        return ElasticityResponse(
            mode="price_yield",
            elasticity=str(res.elasticity),
            modified_duration=str(res.modified_duration),
            dirty_price=str(res.dirty_price),
            ytm=str(res.ytm),
        )
    assert req.prices is not None and req.quantities is not None
    d_res = estimate_demand_elasticity(
        req.prices,
        req.quantities,
        n_boot=req.n_boot,
        seed=req.seed,
        price_bounds=req.price_bounds,
    )
    return ElasticityResponse(
        mode="demand",
        elasticity=str(d_res.elasticity),
        intercept=d_res.intercept,
        ci_low=d_res.ci_low,
        ci_high=d_res.ci_high,
        r_squared=d_res.r_squared,
        classification=d_res.classification,
        revenue_maximizing_price=d_res.revenue_maximizing_price,
        max_predicted_revenue=d_res.max_predicted_revenue,
        n_observations=d_res.n_observations,
    )


_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


def _handle_ui() -> HTMLResponse:
    """Serve the offline single-page BondForge UI."""
    return HTMLResponse(content=_STATIC_INDEX.read_text(encoding="utf-8"))


def _handle_health() -> HealthResponse:
    """Return service liveness metadata."""
    return HealthResponse(status="ok", service="bondforge", version="0.1.0")


def create_app() -> FastAPI:
    """Construct and configure the BondForge FastAPI application."""
    app = FastAPI(title="BondForge", version="0.1.0")
    _register_exception_handlers(app)
    app.add_api_route("/", _handle_ui, methods=["GET"], response_class=HTMLResponse)
    app.add_api_route("/health", _handle_health, methods=["GET"], response_model=HealthResponse)
    app.add_api_route("/price", _handle_price, methods=["POST"], response_model=PriceResponse)
    app.add_api_route("/yield", _handle_yield, methods=["POST"], response_model=YieldResponse)
    app.add_api_route("/batch", _handle_batch, methods=["POST"], response_model=BatchResponse)
    app.add_api_route(
        "/schedule", _handle_schedule, methods=["POST"], response_model=ScheduleResponse
    )
    app.add_api_route(
        "/elasticity", _handle_elasticity, methods=["POST"], response_model=ElasticityResponse
    )
    return app


app = create_app()

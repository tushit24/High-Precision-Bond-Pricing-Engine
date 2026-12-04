"""Analytical price-yield elasticity for fixed-income securities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.elasticity.risk import risk_metrics_from_yield
from bondforge.models import TermSheet
from bondforge.schedule.generator import CouponPeriod


@dataclass(frozen=True)
class PriceYieldElasticity:
    """Analytical price-yield elasticity result."""

    elasticity: Decimal
    modified_duration: Decimal
    dirty_price: Decimal
    ytm: Decimal


def price_yield_elasticity(
    term_sheet: TermSheet,
    settlement_date: date,
    ytm: Decimal | float | int | str,
    schedule: Sequence[CouponPeriod] | None = None,
    compounding_frequency: int | None = None,
) -> PriceYieldElasticity:
    """Compute analytical price-yield elasticity in Decimal(34).

    Formula:
        epsilon_{P, y} = (y / P) * (dP / dy) = -ModDuration * y
    """
    y_dec = Decimal(str(ytm)) if isinstance(ytm, float) else Decimal(ytm)
    metrics = risk_metrics_from_yield(
        term_sheet,
        settlement_date,
        y_dec,
        schedule=schedule,
        compounding_frequency=compounding_frequency,
    )
    with localcontext(BONDFORGE_CONTEXT):
        elast = -metrics.modified_duration * y_dec
        return PriceYieldElasticity(
            elasticity=elast,
            modified_duration=metrics.modified_duration,
            dirty_price=metrics.dirty_price,
            ytm=y_dec,
        )

"""Coupon and amortization schedule generation."""

from bondforge.schedule.accrued import (
    accrued_interest,
    is_ex_coupon,
    settlement_date_from_trade,
)
from bondforge.schedule.generator import (
    PRINCIPAL_QUANTUM,
    CouponPeriod,
    generate_schedule,
)

__all__ = [
    "PRINCIPAL_QUANTUM",
    "CouponPeriod",
    "accrued_interest",
    "generate_schedule",
    "is_ex_coupon",
    "settlement_date_from_trade",
]

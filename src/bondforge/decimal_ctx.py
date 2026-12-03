"""Shared high-precision Decimal arithmetic context for the reference engine."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context

BONDFORGE_CONTEXT = Context(prec=34, rounding=ROUND_HALF_EVEN)

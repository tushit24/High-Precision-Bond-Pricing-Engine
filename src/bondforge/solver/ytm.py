"""Bracketed Newton-bisection hybrid yield-to-maturity solver (Decimal prec=34)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal, localcontext

from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.models import TermSheet
from bondforge.reference.pricer import (
    DiscountedFlow,
    build_remaining_flows,
    validate_settlement_date,
)
from bondforge.schedule.accrued import accrued_interest
from bondforge.schedule.generator import CouponPeriod, generate_schedule

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_HALF = Decimal("0.5")
_DEFAULT_TOL = Decimal("1e-12")


class ConvergenceError(RuntimeError):
    """Raised when a numerical root-finding solver fails to converge within tolerances."""


def dirty_price_and_derivative(
    flows: Sequence[DiscountedFlow],
    eff_freq: int,
    use_simple: bool,
    ytm: Decimal,
) -> tuple[Decimal, Decimal]:
    """Evaluate street-convention dirty price and dP/dy at annual yield ytm.

    Formulas:
        - Compound: P = sum CF_i * (1 + y/f)^(-tau_i),
                    dP/dy = -(1/f) * sum tau_i * CF_i * (1 + y/f)^(-tau_i - 1)
        - Simple (final partial period): P = CF_0 / (1 + w * y / f),
                    dP/dy = -(w / f) * CF_0 / (1 + w * y / f)^2
    """
    freq_dec = Decimal(eff_freq)
    per_rate = ytm / freq_dec
    if use_simple:
        w = flows[0].period_exponent
        denom = _ONE + w * per_rate
        if denom <= _ZERO:
            raise ValueError("Yield makes simple discount factor non-positive.")
        price = flows[0].amount / denom
        deriv = -(w / freq_dec) * flows[0].amount / (denom * denom)
        return price, deriv
    base = _ONE + per_rate
    if base <= _ZERO:
        raise ValueError("Yield makes 1 + y/f non-positive.")
    price = _ZERO
    deriv = _ZERO
    for fl in flows:
        df = base ** (-fl.period_exponent)
        pv = fl.amount * df
        price += pv
        deriv -= (fl.period_exponent / freq_dec) * pv / base
    return price, deriv


def _find_bracket(
    flows: Sequence[DiscountedFlow],
    eff_freq: int,
    use_simple: bool,
    target_dirty: Decimal,
    y_asymptote: Decimal,
    max_expansions: int = 80,
) -> tuple[Decimal, Decimal]:
    """Expand [lo, hi] inside (y_asymptote, +inf) until P(lo) >= target >= P(hi)."""
    lo = max(Decimal("-0.05"), y_asymptote * Decimal("0.9"))
    hi = Decimal("0.15")
    for _ in range(max_expansions):
        p_lo, _ = dirty_price_and_derivative(flows, eff_freq, use_simple, lo)
        if p_lo >= target_dirty:
            break
        lo = (lo + y_asymptote) * _HALF
    else:
        raise ConvergenceError("Failed to bracket lower yield bound for target price.")
    for _ in range(max_expansions):
        p_hi, _ = dirty_price_and_derivative(flows, eff_freq, use_simple, hi)
        if p_hi <= target_dirty:
            return lo, hi
        hi = hi * _TWO + Decimal("0.1")
    raise ConvergenceError("Failed to bracket upper yield bound for target price.")


def _rtsafe_solve(
    flows: Sequence[DiscountedFlow],
    eff_freq: int,
    use_simple: bool,
    target_dirty: Decimal,
    lo: Decimal,
    hi: Decimal,
    initial_guess: Decimal,
    tol: Decimal,
    max_iter: int,
) -> Decimal:
    """Safeguarded Newton-bisection root finder on monotone decreasing P(y) - target."""
    y = initial_guess if lo < initial_guess < hi else (lo + hi) * _HALF
    prev_step = hi - lo
    price_tol = tol * max(_ONE, target_dirty)
    for _ in range(max_iter):
        price, dg = dirty_price_and_derivative(flows, eff_freq, use_simple, y)
        g = price - target_dirty
        if g == _ZERO:
            return y
        if g > _ZERO:
            lo = y
        else:
            hi = y
        newton_ok = False
        if dg != _ZERO:
            y_newton = y - g / dg
            step = abs(y_newton - y)
            if lo < y_newton < hi and abs(_TWO * g) <= abs(prev_step * dg):
                prev_step = step
                y_next = y_newton
                newton_ok = True
        if not newton_ok:
            prev_step = (hi - lo) * _HALF
            y_next = (lo + hi) * _HALF
        if abs(y_next - y) <= tol and abs(g) <= price_tol:
            return y_next
        y = y_next
    raise ConvergenceError(
        f"Yield solver failed to converge within {max_iter} iterations (bracket=[{lo}, {hi}])."
    )


def _resolve_target_dirty(
    term_sheet: TermSheet,
    settlement_date: date,
    clean_price: Decimal | float | int | str | None,
    dirty_price: Decimal | float | int | str | None,
    periods: Sequence[CouponPeriod],
) -> Decimal:
    """Resolve and validate positive target dirty price from clean or dirty input."""
    if (clean_price is None) == (dirty_price is None):
        raise ValueError("Provide exactly one of clean_price or dirty_price.")
    raw = clean_price if clean_price is not None else dirty_price
    val = Decimal(str(raw)) if isinstance(raw, float) else Decimal(raw)  # type: ignore[arg-type]
    if not val.is_finite():
        raise ValueError("Target price must be finite.")
    target = (
        val + accrued_interest(term_sheet, settlement_date, periods)
        if clean_price is not None
        else val
    )
    if target <= _ZERO:
        raise ValueError(f"Target dirty price must be strictly positive, got {target}.")
    return target


def yield_from_price(
    term_sheet: TermSheet,
    settlement_date: date,
    clean_price: Decimal | float | int | str | None = None,
    *,
    dirty_price: Decimal | float | int | str | None = None,
    initial_guess: Decimal | float | int | str | None = None,
    tol: Decimal = _DEFAULT_TOL,
    max_iter: int = 100,
    schedule: Sequence[CouponPeriod] | None = None,
    compounding_frequency: int | None = None,
) -> Decimal:
    """Solve annual street-convention YTM from clean or dirty price in Decimal(34).

    Uses guaranteed domain-aware bracket expansion followed by safeguarded
    Newton-bisection (RTSAFE) to tolerance 1e-12; raises ConvergenceError if
    non-convergent or unsolvable.
    """
    validate_settlement_date(term_sheet, settlement_date)
    if tol <= _ZERO:
        raise ValueError("tol must be strictly positive.")
    if max_iter <= 0:
        raise ValueError("max_iter must be strictly positive.")
    periods = list(schedule) if schedule is not None else generate_schedule(term_sheet)
    with localcontext(BONDFORGE_CONTEXT):
        flows, eff_freq = build_remaining_flows(
            term_sheet, settlement_date, periods, compounding_frequency
        )
        if not flows:
            raise ConvergenceError("No future cash flows remain at settlement_date.")
        target_dirty = _resolve_target_dirty(
            term_sheet, settlement_date, clean_price, dirty_price, periods
        )
        use_simple = (
            term_sheet.frequency > 0 and len(flows) == 1 and flows[0].period_exponent <= _ONE
        )
        if use_simple and flows[0].period_exponent == _ZERO:
            raise ConvergenceError("Zero remaining period exponent has no yield sensitivity.")
        y_asym = (
            -Decimal(eff_freq) / flows[0].period_exponent
            if use_simple
            else -Decimal(eff_freq)
        )
        lo, hi = _find_bracket(flows, eff_freq, use_simple, target_dirty, y_asym)
        guess = (
            term_sheet.coupon_rate
            if initial_guess is None
            else (
                Decimal(str(initial_guess))
                if isinstance(initial_guess, float)
                else Decimal(initial_guess)
            )
        )
        return _rtsafe_solve(
            flows, eff_freq, use_simple, target_dirty, lo, hi, guess, tol, max_iter
        )

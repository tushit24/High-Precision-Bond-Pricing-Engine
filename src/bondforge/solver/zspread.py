"""Bracketed Newton-bisection Z-spread solver over a ZeroCurve."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal, localcontext

from bondforge.curve.zero_curve import ZeroCurve, curve_cash_flows
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.models import TermSheet
from bondforge.reference.pricer import validate_settlement_date
from bondforge.schedule.accrued import accrued_interest
from bondforge.schedule.generator import CouponPeriod, generate_schedule
from bondforge.solver.ytm import ConvergenceError

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_HALF = Decimal("0.5")
_DEFAULT_TOL = Decimal("1e-12")


def _curve_pv_and_deriv(
    cf_pairs: Sequence[tuple[Decimal, Decimal]],
    curve: ZeroCurve,
    base_dfs_or_rates: Sequence[Decimal],
    z_spread: Decimal,
) -> tuple[Decimal, Decimal]:
    """Compute dirty PV(z) and dP/dz on a ZeroCurve."""
    pv = _ZERO
    deriv = _ZERO
    if curve.compounding == "continuous":
        for (t_i, cf_i), df0 in zip(cf_pairs, base_dfs_or_rates, strict=True):
            term = cf_i * df0 * (-z_spread * t_i).exp()
            pv += term
            deriv -= t_i * term
        return pv, deriv
    freq = _ONE if curve.compounding == "annual" else _TWO
    for (t_i, cf_i), r_i in zip(cf_pairs, base_dfs_or_rates, strict=True):
        base = _ONE + (r_i + z_spread) / freq
        if base <= _ZERO:
            raise ValueError("Z-spread makes periodic compounding base <= 0.")
        term = cf_i * (base ** (-freq * t_i))
        pv += term
        deriv -= t_i * term / base
    return pv, deriv


def _bracket_z_spread(
    cf_pairs: Sequence[tuple[Decimal, Decimal]],
    curve: ZeroCurve,
    base_vals: Sequence[Decimal],
    target_dirty: Decimal,
    z_asym: Decimal | None,
    max_expansions: int = 80,
) -> tuple[Decimal, Decimal]:
    """Expand [lo, hi] until PV(lo) >= target_dirty >= PV(hi)."""
    lo = Decimal("-0.05")
    if z_asym is not None:
        lo = max(lo, z_asym + Decimal("0.01"))
    hi = Decimal("0.10")
    for _ in range(max_expansions):
        p_lo, _ = _curve_pv_and_deriv(cf_pairs, curve, base_vals, lo)
        if p_lo >= target_dirty:
            break
        lo = (lo + z_asym) * _HALF if z_asym is not None else lo * _TWO - Decimal("0.05")
    else:
        raise ConvergenceError("Failed to bracket lower Z-spread bound.")
    for _ in range(max_expansions):
        p_hi, _ = _curve_pv_and_deriv(cf_pairs, curve, base_vals, hi)
        if p_hi <= target_dirty:
            return lo, hi
        hi = hi * _TWO + Decimal("0.05")
    raise ConvergenceError("Failed to bracket upper Z-spread bound.")


def _rtsafe_z_spread(
    cf_pairs: Sequence[tuple[Decimal, Decimal]],
    curve: ZeroCurve,
    base_vals: Sequence[Decimal],
    target_dirty: Decimal,
    lo: Decimal,
    hi: Decimal,
    tol: Decimal,
    max_iter: int,
) -> Decimal:
    """Safeguarded Newton-bisection root finder for Z-spread."""
    z = _ZERO if lo < _ZERO < hi else (lo + hi) * _HALF
    prev_step = hi - lo
    price_tol = tol * max(_ONE, target_dirty)
    for _ in range(max_iter):
        pv, dg = _curve_pv_and_deriv(cf_pairs, curve, base_vals, z)
        g = pv - target_dirty
        if g == _ZERO:
            return z
        if g > _ZERO:
            lo = z
        else:
            hi = z
        newton_ok = False
        if dg != _ZERO:
            z_newton = z - g / dg
            step = abs(z_newton - z)
            if lo < z_newton < hi and abs(_TWO * g) <= abs(prev_step * dg):
                prev_step = step
                z_next = z_newton
                newton_ok = True
        if not newton_ok:
            prev_step = (hi - lo) * _HALF
            z_next = (lo + hi) * _HALF
        if abs(z_next - z) <= tol and abs(g) <= price_tol:
            return z_next
        z = z_next
    raise ConvergenceError(
        f"Z-spread solver failed to converge within {max_iter} iterations."
    )


def z_spread_from_price(
    term_sheet: TermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    clean_price: Decimal | float | int | str | None = None,
    *,
    dirty_price: Decimal | float | int | str | None = None,
    tol: Decimal = _DEFAULT_TOL,
    max_iter: int = 100,
    schedule: Sequence[CouponPeriod] | None = None,
) -> Decimal:
    """Solve constant Z-spread over ZeroCurve matching clean or dirty price.

    Formula:
        Finds z such that price_on_curve(term_sheet, settlement_date, curve, z_spread=z)
        equals the target dirty price within tolerance 1e-12.
    """
    validate_settlement_date(term_sheet, settlement_date)
    if (clean_price is None) == (dirty_price is None):
        raise ValueError("Provide exactly one of clean_price or dirty_price.")
    if tol <= _ZERO or max_iter <= 0:
        raise ValueError("tol and max_iter must be strictly positive.")
    periods = list(schedule) if schedule is not None else generate_schedule(term_sheet)
    with localcontext(BONDFORGE_CONTEXT):
        cf_pairs = curve_cash_flows(term_sheet, settlement_date, curve.day_count, periods)
        if not cf_pairs:
            raise ConvergenceError("No future cash flows remain at settlement_date.")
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
        if curve.compounding == "continuous":
            base_vals = [curve.discount_factor(t) for t, _ in cf_pairs]
            z_asym = None
        else:
            base_vals = [curve.zero_rate(t) for t, _ in cf_pairs]
            freq = _ONE if curve.compounding == "annual" else _TWO
            z_asym = -freq - min(base_vals)
        lo, hi = _bracket_z_spread(cf_pairs, curve, base_vals, target, z_asym)
        return _rtsafe_z_spread(cf_pairs, curve, base_vals, target, lo, hi, tol, max_iter)

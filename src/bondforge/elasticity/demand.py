"""Empirical demand elasticity via Huber-robust log-log regression and bootstrap CI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ElasticityRegime = Literal["elastic", "inelastic", "unit_elastic"]


@dataclass(frozen=True)
class DemandElasticityResult:
    """Estimated demand elasticity, uncertainty bounds, fit quality, and revenue optimum."""

    elasticity: float
    intercept: float
    ci_low: float
    ci_high: float
    r_squared: float
    classification: ElasticityRegime
    revenue_maximizing_price: float
    max_predicted_revenue: float
    n_observations: int


def _fit_ols_log_log(x: FloatArray, y: FloatArray) -> tuple[float, float]:
    """Closed-form OLS fit for y = alpha + beta * x."""
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    denom = float(np.dot(dx, dx))
    if denom <= 0.0:
        raise ValueError("Prices must have strictly positive variance.")
    beta = float(np.dot(dx, y - y_mean) / denom)
    alpha = y_mean - beta * x_mean
    return alpha, beta


def _fit_huber_log_log(
    x: FloatArray,
    y: FloatArray,
    *,
    huber_k: float = 1.345,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> tuple[float, float]:
    """Fit y = alpha + beta * x using Huber-weighted IRLS regression.

    Formula:
        At each step, scale s = max(1.4826 * median(|r - median(r)|), 1e-12),
        weight w_i = 1 if |r_i| <= k*s else (k*s)/|r_i|, then solve weighted OLS.
    """
    alpha, beta = _fit_ols_log_log(x, y)
    for _ in range(max_iter):
        resid = y - (alpha + beta * x)
        med = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med)))
        scale = max(1.4826 * mad, 1e-12)
        cutoff = huber_k * scale
        abs_r = np.abs(resid)
        weights = np.where(abs_r <= cutoff, 1.0, cutoff / np.maximum(abs_r, 1e-12))
        w_sum = float(np.sum(weights))
        x_bar = float(np.dot(weights, x) / w_sum)
        y_bar = float(np.dot(weights, y) / w_sum)
        dx = x - x_bar
        denom = float(np.sum(weights * dx * dx))
        if denom <= 0.0:
            break
        new_beta = float(np.sum(weights * dx * (y - y_bar)) / denom)
        new_alpha = y_bar - new_beta * x_bar
        if max(abs(new_alpha - alpha), abs(new_beta - beta)) < tol:
            return new_alpha, new_beta
        alpha, beta = new_alpha, new_beta
    return alpha, beta


def _bootstrap_ci(
    x: FloatArray,
    y: FloatArray,
    *,
    n_boot: int,
    seed: int,
    huber_k: float,
) -> tuple[float, float]:
    """Compute seeded percentile 95% bootstrap confidence interval for slope beta."""
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    betas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb = x[idx]
        if float(np.std(xb)) <= 1e-15:
            continue
        _, b_hat = _fit_huber_log_log(xb, y[idx], huber_k=huber_k)
        betas.append(b_hat)
    if len(betas) < 20:
        raise ValueError("Bootstrap failed due to degenerate price variance.")
    low, high = np.percentile(np.asarray(betas, dtype=np.float64), [2.5, 97.5])
    return float(low), float(high)


def _classify_elasticity(beta: float) -> ElasticityRegime:
    """Classify demand elasticity as elastic (|e| > 1), inelastic (< 1), or unit."""
    mag = abs(beta)
    if abs(mag - 1.0) <= 1e-9:
        return "unit_elastic"
    return "elastic" if mag > 1.0 else "inelastic"


def _optimize_revenue(
    alpha: float,
    beta: float,
    low_p: float,
    high_p: float,
) -> tuple[float, float]:
    """Maximize revenue R(P) = P * exp(alpha) * P^beta over [low_p, high_p]."""
    if low_p <= 0.0 or high_p < low_p:
        raise ValueError("price_bounds must satisfy 0 < low_p <= high_p.")
    if abs(beta + 1.0) <= 1e-9:
        opt_p = float(np.sqrt(low_p * high_p))
    elif beta > -1.0:
        opt_p = high_p
    else:
        opt_p = low_p
    rev = opt_p * float(np.exp(alpha + beta * np.log(opt_p)))
    return opt_p, rev


def estimate_demand_elasticity(
    prices: Sequence[float] | FloatArray,
    quantities: Sequence[float] | FloatArray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    huber_k: float = 1.345,
    price_bounds: tuple[float, float] | None = None,
) -> DemandElasticityResult:
    """Estimate demand elasticity via Huber-robust log-log regression and bootstrap CI.

    Formula:
        ln(Q_i) = alpha + beta * ln(P_i) + eps_i, where beta is demand elasticity.
        Revenue R(P) = exp(alpha) * P^(1 + beta) is maximized over price_bounds.
    """
    p_arr = np.asarray(prices, dtype=np.float64)
    q_arr = np.asarray(quantities, dtype=np.float64)
    if p_arr.ndim != 1 or q_arr.ndim != 1 or p_arr.shape != q_arr.shape:
        raise ValueError("prices and quantities must be 1D arrays of identical length.")
    if p_arr.shape[0] < 3:
        raise ValueError("At least 3 (price, quantity) observations are required.")
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError("prices and quantities must be finite.")
    if np.any(p_arr <= 0.0) or np.any(q_arr <= 0.0):
        raise ValueError("prices and quantities must be strictly positive for log-log fit.")
    x, y = np.log(p_arr), np.log(q_arr)
    alpha, beta = _fit_huber_log_log(x, y, huber_k=huber_k)
    y_hat = alpha + beta * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else (1.0 if ss_res == 0.0 else 0.0)
    ci_low, ci_high = _bootstrap_ci(x, y, n_boot=n_boot, seed=seed, huber_k=huber_k)
    bounds = (
        price_bounds
        if price_bounds is not None
        else (float(np.min(p_arr)), float(np.max(p_arr)))
    )
    opt_p, max_rev = _optimize_revenue(alpha, beta, bounds[0], bounds[1])
    return DemandElasticityResult(
        elasticity=beta,
        intercept=alpha,
        ci_low=ci_low,
        ci_high=ci_high,
        r_squared=r2,
        classification=_classify_elasticity(beta),
        revenue_maximizing_price=opt_p,
        max_predicted_revenue=max_rev,
        n_observations=int(p_arr.shape[0]),
    )


def generate_synthetic_demand(
    true_elasticity: float,
    *,
    n_obs: int = 80,
    intercept: float = 10.0,
    price_range: tuple[float, float] = (80.0, 120.0),
    noise_std: float = 0.03,
    outlier_fraction: float = 0.0,
    outlier_scale: float = 1.5,
    seed: int = 42,
) -> tuple[FloatArray, FloatArray]:
    """Generate synthetic (price, quantity) observations with known log-log elasticity."""
    if n_obs < 3:
        raise ValueError("n_obs must be at least 3.")
    if price_range[0] <= 0.0 or price_range[1] <= price_range[0]:
        raise ValueError("price_range must satisfy 0 < low < high.")
    rng = np.random.default_rng(seed)
    prices = rng.uniform(price_range[0], price_range[1], size=n_obs)
    log_q = intercept + true_elasticity * np.log(prices) + rng.normal(0.0, noise_std, size=n_obs)
    if outlier_fraction > 0.0:
        n_out = max(1, int(round(outlier_fraction * n_obs)))
        out_idx = rng.choice(n_obs, size=n_out, replace=False)
        log_q[out_idx] += rng.choice([-1.0, 1.0], size=n_out) * outlier_scale
    return prices.astype(np.float64), np.exp(log_q).astype(np.float64)

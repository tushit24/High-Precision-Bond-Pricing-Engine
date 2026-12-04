"""Tests for Huber-robust demand elasticity estimation and synthetic recovery."""

from __future__ import annotations

import numpy as np
import pytest

from bondforge.elasticity import estimate_demand_elasticity, generate_synthetic_demand


@pytest.mark.parametrize(
    ("true_e", "expected_cls"),
    [
        (-1.85, "elastic"),
        (-0.45, "inelastic"),
    ],
)
def test_demand_elasticity_ci_recovers_true_parameter(
    true_e: float,
    expected_cls: str,
) -> None:
    """Seeded bootstrap 95% CI recovers known true elasticity on synthetic data."""
    prices, quantities = generate_synthetic_demand(
        true_e, n_obs=100, noise_std=0.015, seed=123
    )
    res = estimate_demand_elasticity(prices, quantities, n_boot=600, seed=123)
    assert res.ci_low <= true_e <= res.ci_high
    assert abs(res.elasticity - true_e) < 0.15
    assert res.r_squared > 0.90
    assert res.classification == expected_cls

    # Revenue-maximizing boundary aligns with elastic vs inelastic regime
    if expected_cls == "inelastic":
        assert res.revenue_maximizing_price == float(np.max(prices))
    else:
        assert res.revenue_maximizing_price == float(np.min(prices))


def test_huber_regression_resists_heavy_outliers() -> None:
    """Huber IRLS recovers true elasticity inside CI despite 10% extreme outliers."""
    true_e = -1.6
    prices, quantities = generate_synthetic_demand(
        true_e,
        n_obs=120,
        noise_std=0.02,
        outlier_fraction=0.10,
        outlier_scale=2.5,
        seed=77,
    )
    res = estimate_demand_elasticity(prices, quantities, n_boot=800, seed=77)
    assert res.ci_low <= true_e <= res.ci_high
    assert res.classification == "elastic"
    assert abs(res.elasticity - true_e) < 0.15


def test_unit_elastic_and_custom_price_bounds_and_determinism() -> None:
    """Unit-elastic exact fit, custom price bounds, and seeded determinism work."""
    prices = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    quantities = np.exp(8.0) / prices  # exact beta = -1.0
    r1 = estimate_demand_elasticity(
        prices, quantities, n_boot=200, seed=5, price_bounds=(90.0, 160.0)
    )
    r2 = estimate_demand_elasticity(
        prices, quantities, n_boot=200, seed=5, price_bounds=(90.0, 160.0)
    )
    assert r1 == r2
    assert r1.classification == "unit_elastic"
    assert abs(r1.elasticity + 1.0) < 1e-12
    assert abs(r1.revenue_maximizing_price - 120.0) < 1e-9


def test_demand_elasticity_validation_errors() -> None:
    """Invalid price/quantity inputs raise clear ValueErrors."""
    with pytest.raises(ValueError, match="At least 3"):
        estimate_demand_elasticity([100.0, 105.0], [10.0, 9.0])
    with pytest.raises(ValueError, match="strictly positive"):
        estimate_demand_elasticity([100.0, 0.0, 110.0], [10.0, 9.0, 8.0])
    with pytest.raises(ValueError, match="variance"):
        estimate_demand_elasticity([100.0, 100.0, 100.0], [10.0, 11.0, 9.0])
    with pytest.raises(ValueError, match="identical length"):
        estimate_demand_elasticity([100.0, 101.0, 102.0], [10.0, 9.0])

"""Tests for pricer.pde."""
import numpy as np
import pytest

from pricer.black_scholes import delta, gamma, price_option
from pricer.pde import (
    make_log_grid,
    operator_coefficients,
    pde_greeks_european,
    pde_price_european,
    theta_step,
)

# Grid cases: (S0, T, sigma, n_space)
CASES_GRID = [
    (100.0, 1.0, 0.20, 100),
    (110.0, 0.5, 0.30, 200),
]

# Operator cases: (dx, r, q, sigma)
CASES_OPERATOR = [
    (0.01, 0.03, 0.00, 0.20),
    (0.05, 0.03, 0.02, 0.40),
]


@pytest.mark.parametrize("S0, T, sigma, n_space", CASES_GRID)
def test_grid_size_and_spot_node(S0, T, sigma, n_space):
    """The grid has n_space + 1 points and ln S0 is exactly its middle node."""
    x = make_log_grid(S0, T, sigma, n_space)
    assert x.size == n_space + 1
    assert abs(x[n_space // 2] - np.log(S0)) < 1e-12


@pytest.mark.parametrize("S0, T, sigma, n_space", CASES_GRID)
def test_grid_bounds(S0, T, sigma, n_space):
    """The grid spans ln S0 +/- 5 sigma sqrt(T)."""
    x = make_log_grid(S0, T, sigma, n_space)
    half_width = 5 * sigma * np.sqrt(T)
    assert x[0] == pytest.approx(np.log(S0) - half_width, abs=1e-12)
    assert x[-1] == pytest.approx(np.log(S0) + half_width, abs=1e-12)


def test_grid_odd_size_raises():
    """An odd number of steps would put ln S0 between two nodes."""
    with pytest.raises(ValueError):
        make_log_grid(100.0, 1.0, 0.20, 101)


@pytest.mark.parametrize("dx, r, q, sigma", CASES_OPERATOR)
def test_operator_on_constant_is_discounting(dx, r, q, sigma):
    """a + b + c = -r: the operator applied to a constant gives -r times it."""
    a, b, c = operator_coefficients(dx, r, q, sigma)
    assert a + b + c == pytest.approx(-r, abs=1e-10)


@pytest.mark.parametrize("theta", [0.5, 1.0])
def test_theta_step_keeps_constant_when_r_is_zero(theta):
    """With r = 0 the operator kills constants, so one step leaves V = 1 unchanged."""
    a, b, c = operator_coefficients(0.01, 0.0, 0.0, 0.20)
    V_new = theta_step(np.ones(201), a, b, c, 0.005, theta, 1.0, 1.0)
    assert np.max(np.abs(V_new - 1.0)) < 1e-12


# European prices: (S0, K, T, r, q, sigma)
CASES_PRICE = [
    (100.0, 100.0, 1.0, 0.03, 0.00, 0.20),
    (110.0, 100.0, 1.0, 0.03, 0.02, 0.20),
]


@pytest.mark.parametrize("rannacher_steps", [0, 2])
@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES_PRICE)
def test_pde_price_matches_black_scholes(S0, K, T, r, q, sigma, option_type, rannacher_steps):
    """Crank-Nicolson price within 1e-3 (relative) of the closed form, M = N = 200."""
    exact = price_option(S0, K, T, r, q, sigma, option_type)
    pde = pde_price_european(S0, K, T, r, q, sigma, option_type, 200, 200, rannacher_steps)
    assert abs(pde - exact) / exact < 1e-3


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES_PRICE)
def test_pde_greeks_match_analytical(S0, K, T, r, q, sigma, option_type):
    """Delta and gamma read on the grid within 1e-3 (relative) of the closed form."""
    _, d_pde, g_pde = pde_greeks_european(S0, K, T, r, q, sigma, option_type, 200, 200)
    d_exact = delta(S0, K, T, r, q, sigma, option_type)
    g_exact = gamma(S0, K, T, r, q, sigma)
    assert abs(d_pde - d_exact) / abs(d_exact) < 1e-3
    assert abs(g_pde - g_exact) / g_exact < 1e-3


def test_pde_second_order_convergence():
    """Doubling M = N divides the error by about 4 (between 3 and 5): second order."""
    exact = price_option(100.0, 100.0, 1.0, 0.03, 0.0, 0.20, "call")
    errors = [
        abs(pde_price_european(100.0, 100.0, 1.0, 0.03, 0.0, 0.20, "call", m, m) - exact)
        for m in (100, 200, 400)
    ]
    for coarse, fine in zip(errors[:-1], errors[1:]):
        assert 3.0 < coarse / fine < 5.0


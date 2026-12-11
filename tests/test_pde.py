"""Tests for pricer.pde."""
import numpy as np
import pytest

from pricer.pde import make_log_grid, operator_coefficients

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

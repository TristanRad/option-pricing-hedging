"""Tests for pricer.monte_carlo."""
import numpy as np
import pytest

from pricer.black_scholes import price_option
from pricer.monte_carlo import mc_estimate, mc_price_european, simulate_terminal

# Brief parameters: (S0, K, T, r, q, sigma)
CASES_MC = [
    (100.0, 100.0, 1.0, 0.03, 0.0, 0.20),
    (110.0, 100.0, 1.0, 0.03, 0.02, 0.20),
]
N_PATHS = 10**5
SEED = 0


@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES_MC)
def test_simulator_discounted_mean(S0, K, T, r, q, sigma):
    """E[exp(-rT) S_T] = S0 exp(-qT) under the risk-neutral measure."""
    rng = np.random.default_rng(SEED)
    ST = simulate_terminal(S0, T, r, q, sigma, N_PATHS, rng)
    mean, se = mc_estimate(np.exp(-r * T) * ST)
    assert abs(mean - S0 * np.exp(-q * T)) < 4 * se


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES_MC)
def test_monte_carlo_matches_black_scholes(S0, K, T, r, q, sigma, option_type):
    """Plain Monte Carlo price within 4 standard errors of the closed form."""
    rng = np.random.default_rng(SEED)
    price_bs = price_option(S0, K, T, r, q, sigma, option_type)
    price_mc, se = mc_price_european(S0, K, T, r, q, sigma, option_type, N_PATHS, rng)
    assert abs(price_mc - price_bs) < 4 * se

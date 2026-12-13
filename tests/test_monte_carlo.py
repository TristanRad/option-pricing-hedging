"""Tests for pricer.monte_carlo."""
import numpy as np
import pytest

from pricer.black_scholes import price_option
from pricer.monte_carlo import (
    mc_estimate,
    mc_price_european,
    mc_price_european_antithetic,
    mc_price_european_control,
    simulate_paths,
    simulate_terminal,
    terminal_from_normals,
)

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



def test_terminal_from_normals_matches_simulator():
    """Same normals give the same S_T as simulate_terminal."""
    S0, K, T, r, q, sigma = CASES_MC[1]
    ST = simulate_terminal(S0, T, r, q, sigma, 1000, np.random.default_rng(SEED))
    Z = np.random.default_rng(SEED).standard_normal(1000)
    np.testing.assert_allclose(terminal_from_normals(S0, T, r, q, sigma, Z), ST)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES_MC)
def test_antithetic_matches_black_scholes(S0, K, T, r, q, sigma, option_type):
    """Antithetic price within 4 standard errors of the closed form."""
    rng = np.random.default_rng(SEED)
    price_bs = price_option(S0, K, T, r, q, sigma, option_type)
    price_mc, se = mc_price_european_antithetic(
        S0, K, T, r, q, sigma, option_type, N_PATHS // 2, rng
    )
    assert abs(price_mc - price_bs) < 4 * se


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES_MC)
def test_control_variate_matches_black_scholes(S0, K, T, r, q, sigma, option_type):
    """Control-variate price within 4 standard errors of the closed form."""
    rng = np.random.default_rng(SEED)
    price_bs = price_option(S0, K, T, r, q, sigma, option_type)
    price_mc, se = mc_price_european_control(S0, K, T, r, q, sigma, option_type, N_PATHS, rng)
    assert abs(price_mc - price_bs) < 4 * se


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES_MC)
def test_variance_reduction_lowers_standard_error(S0, K, T, r, q, sigma, option_type):
    """At equal number of payoff evaluations, both techniques beat plain Monte Carlo."""
    _, se_plain = mc_price_european(
        S0, K, T, r, q, sigma, option_type, N_PATHS, np.random.default_rng(SEED)
    )
    _, se_anti = mc_price_european_antithetic(
        S0, K, T, r, q, sigma, option_type, N_PATHS // 2, np.random.default_rng(SEED)
    )
    _, se_cv = mc_price_european_control(
        S0, K, T, r, q, sigma, option_type, N_PATHS, np.random.default_rng(SEED)
    )
    assert se_anti < se_plain
    assert se_cv < se_plain


def test_simulate_paths_shape_and_start():
    rng = np.random.default_rng(SEED)
    paths = simulate_paths(100.0, 1.0, 0.03, 0.0, 0.20, 12, 1000, rng)
    assert paths.shape == (1000, 13)
    assert np.all(paths[:, 0] == 100.0)
    assert np.all(paths > 0)


@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES_MC)
def test_simulate_paths_discounted_mean_at_each_date(S0, K, T, r, q, sigma):
    """E[exp(-rt) S_t] = S0 exp(-qt) at every date (the discounted price is a martingale)."""
    rng = np.random.default_rng(SEED)
    n_steps = 4
    paths = simulate_paths(S0, T, r, q, sigma, n_steps, N_PATHS, rng)
    for k in range(1, n_steps + 1):
        t = k * T / n_steps
        mean, se = mc_estimate(np.exp(-r * t) * paths[:, k])
        assert abs(mean - S0 * np.exp(-q * t)) < 4 * se


def test_simulate_paths_terminal_matches_black_scholes():
    """The last column has the law of S_T: the call priced on it matches Black-Scholes."""
    S0, K, T, r, q, sigma = CASES_MC[0]
    rng = np.random.default_rng(SEED)
    ST = simulate_paths(S0, T, r, q, sigma, 12, N_PATHS, rng)[:, -1]
    mean, se = mc_estimate(np.exp(-r * T) * np.maximum(ST - K, 0.0))
    assert abs(mean - price_option(S0, K, T, r, q, sigma, "call")) < 4 * se

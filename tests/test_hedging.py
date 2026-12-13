"""Tests for pricer.hedging."""
import numpy as np
import pytest

from pricer.black_scholes import price_option
from pricer.hedging import simulate_delta_hedge

# Brief parameters
S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.20
N_PATHS = 20_000


def _mean_se(pnl):
    return pnl.mean(), pnl.std(ddof=1) / np.sqrt(len(pnl))


@pytest.mark.parametrize("q, option_type", [(0.0, "call"), (0.02, "call"), (0.02, "put")])
def test_hedge_pnl_is_centred_when_vols_match(q, option_type):
    """Realised vol = implied vol: the hedge is fair, the mean P&L is 0."""
    pnl = simulate_delta_hedge(S0, K, T, r, q, sigma, sigma, 252, N_PATHS, np.random.default_rng(0), option_type)
    mean, se = _mean_se(pnl)
    assert abs(mean) < 4 * se


def test_hedge_error_halves_when_rebalancing_four_times_more():
    """The P&L standard deviation decreases like 1/sqrt(n_rebalance)."""
    std_50 = simulate_delta_hedge(S0, K, T, r, 0.0, sigma, sigma, 50, N_PATHS, np.random.default_rng(0)).std()
    std_200 = simulate_delta_hedge(S0, K, T, r, 0.0, sigma, sigma, 200, N_PATHS, np.random.default_rng(1)).std()
    assert 1.7 < std_50 / std_200 < 2.3


@pytest.mark.parametrize("sigma_realized", [0.15, 0.25])
def test_hedge_pnl_with_wrong_volatility(sigma_realized):
    """Selling at 20% vol and hedging a market that realises sigma_realized earns, on average,
    the price difference C(20%) - C(sigma_realized), carried to T."""
    pnl = simulate_delta_hedge(S0, K, T, r, 0.0, sigma, sigma_realized, 252, N_PATHS, np.random.default_rng(0))
    mean, se = _mean_se(pnl)
    expected = (price_option(S0, K, T, r, 0.0, sigma, "call")
                - price_option(S0, K, T, r, 0.0, sigma_realized, "call")) * np.exp(r * T)
    assert abs(mean - expected) < 4 * se


def test_hedge_pnl_does_not_depend_on_drift():
    """The hedge removes the exposure to the direction of the market: a 15% drift changes nothing."""
    pnl = simulate_delta_hedge(S0, K, T, r, 0.0, sigma, sigma, 252, N_PATHS, np.random.default_rng(0), mu=0.15)
    mean, se = _mean_se(pnl)
    assert abs(mean) < 4 * se


def test_unhedged_risk_is_much_larger():
    """Rebalancing daily cuts the P&L dispersion by an order of magnitude versus a single hedge."""
    std_1 = simulate_delta_hedge(S0, K, T, r, 0.0, sigma, sigma, 1, N_PATHS, np.random.default_rng(0)).std()
    std_252 = simulate_delta_hedge(S0, K, T, r, 0.0, sigma, sigma, 252, N_PATHS, np.random.default_rng(0)).std()
    assert std_1 > 10 * std_252

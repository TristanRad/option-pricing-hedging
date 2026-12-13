"""Discrete delta-hedging simulator for a short option position."""
import numpy as np

from pricer.black_scholes import OptionType, delta, price_option
from pricer.monte_carlo import payoff_european, simulate_paths


def simulate_delta_hedge(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma_implied: float,
    sigma_realized: float,
    n_rebalance: int,
    n_paths: int,
    rng: np.random.Generator,
    option_type: OptionType = "call",
    mu: float | None = None,
) -> np.ndarray:
    """Final P&L (at T) of a trader who sells one option and delta-hedges it at n_rebalance dates.

    At t = 0 the trader sells the option at its Black-Scholes price (volatility sigma_implied),
    buys delta shares and puts the rest in cash at rate r. At each date t_k = kT/n the cash
    earns interest, the shares earn the dividend yield q, and the position is reset to the
    new Black-Scholes delta (still computed with sigma_implied). At T the trader pays the payoff.

    The underlying follows GBM with volatility sigma_realized and drift mu (default r).

    Returns:
        Array of n_paths final P&Ls, in money at T. With continuous rebalancing and
        sigma_realized == sigma_implied, every P&L would be exactly 0.
    """
    drift = r if mu is None else mu
    dt = T / n_rebalance
    paths = simulate_paths(S0, T, drift, q, sigma_realized, n_rebalance, n_paths, rng)

    premium = price_option(S0, K, T, r, q, sigma_implied, option_type)
    shares = np.full(n_paths, delta(S0, K, T, r, q, sigma_implied, option_type))
    cash = premium - shares * S0

    for k in range(1, n_rebalance + 1):
        S = paths[:, k]
        cash = cash * np.exp(r * dt) + shares * paths[:, k - 1] * (np.exp(q * dt) - 1)
        if k < n_rebalance:
            new_shares = delta(S, K, T - k * dt, r, q, sigma_implied, option_type)
            cash -= (new_shares - shares) * S
            shares = new_shares

    S_T = paths[:, -1]
    return cash + shares * S_T - payoff_european(S_T, K, option_type)

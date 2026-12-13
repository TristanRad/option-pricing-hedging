"""Barrier and Asian option payoffs and their reference prices."""
import numpy as np
from scipy.stats import norm

from pricer.black_scholes import price_option
from pricer.monte_carlo import mc_estimate, simulate_paths

# Broadie-Glasserman-Kou constant: -zeta(1/2) / sqrt(2 pi)
BGK_BETA = 0.5826


def up_and_out_call_closed_form(
    S0: float, K: float, B: float, T: float, r: float, q: float, sigma: float
) -> float:
    """Price of a continuously monitored up-and-out call with barrier B > K (Hull, chapter 26).

    The up-and-in call has a closed form; the up-and-out call follows from
    in + out = vanilla. Returns 0 if S0 >= B (the option is already knocked out).

    Raises:
        ValueError: if B <= K (this formula covers only B > K).
    """
    if B <= K:
        raise ValueError(f"this formula requires B > K, got B={B}, K={K}")
    if S0 >= B:
        return 0.0

    sig_t = sigma * np.sqrt(T)
    lam = (r - q + sigma**2 / 2) / sigma**2
    x1 = np.log(S0 / B) / sig_t + lam * sig_t
    y = np.log(B**2 / (S0 * K)) / sig_t + lam * sig_t
    y1 = np.log(B / S0) / sig_t + lam * sig_t

    disc_spot = S0 * np.exp(-q * T)
    disc_strike = K * np.exp(-r * T)
    up_and_in = (
        disc_spot * norm.cdf(x1)
        - disc_strike * norm.cdf(x1 - sig_t)
        - disc_spot * (B / S0) ** (2 * lam) * (norm.cdf(-y) - norm.cdf(-y1))
        + disc_strike * (B / S0) ** (2 * lam - 2) * (norm.cdf(-y + sig_t) - norm.cdf(-y1 + sig_t))
    )
    vanilla = price_option(S0, K, T, r, q, sigma, "call")
    return float(vanilla - up_and_in)


def mc_price_up_and_out_call(
    S0: float,
    K: float,
    B: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    bgk: bool = False,
) -> tuple[float, float]:
    """Monte Carlo price of an up-and-out call monitored on n_steps dates: (price, standard_error).

    A path is knocked out if its price reaches the barrier on one of the simulated dates.
    Without correction this prices the *discretely* monitored option, which is worth more
    than the continuous one (crossings between dates are missed).

    With bgk=True, the barrier is shifted down to B exp(-0.5826 sigma sqrt(dt))
    (Broadie-Glasserman-Kou), so the estimate approximates the *continuously*
    monitored price given by up_and_out_call_closed_form.
    """
    if S0 >= B:
        return 0.0, 0.0
    dt = T / n_steps
    barrier = B * np.exp(-BGK_BETA * sigma * np.sqrt(dt)) if bgk else B
    paths = simulate_paths(S0, T, r, q, sigma, n_steps, n_paths, rng)
    alive = paths.max(axis=1) < barrier
    Y = np.exp(-r * T) * np.where(alive, np.maximum(paths[:, -1] - K, 0.0), 0.0)
    return mc_estimate(Y)

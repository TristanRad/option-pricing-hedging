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


def geometric_asian_call_closed_form(
    S0: float, K: float, T: float, r: float, q: float, sigma: float, n_fixings: int
) -> float:
    """Price of a call on the geometric average of n_fixings equally spaced prices (t_k = kT/n).

    ln G = (1/n) sum_k ln S_{t_k} is Gaussian under Black-Scholes, with
        mean     m = ln S0 + (r - q - sigma^2/2) * mean(t_k)
        variance v = sigma^2 / n^2 * sum_{i,j} min(t_i, t_j),
    so the price is a Black-Scholes-type formula:
        exp(-rT) [exp(m + v/2) N(d1) - K N(d2)],  d1 = (m - ln K + v) / sqrt(v),  d2 = d1 - sqrt(v).
    """
    t = T * np.arange(1, n_fixings + 1) / n_fixings
    m = np.log(S0) + (r - q - sigma**2 / 2) * t.mean()
    v = sigma**2 * np.minimum.outer(t, t).sum() / n_fixings**2
    sd = np.sqrt(v)
    d1 = (m - np.log(K) + v) / sd
    d2 = d1 - sd
    return float(np.exp(-r * T) * (np.exp(m + v / 2) * norm.cdf(d1) - K * norm.cdf(d2)))


def mc_price_asian_call(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    n_fixings: int,
    n_paths: int,
    rng: np.random.Generator,
    control: bool = False,
) -> tuple[float, float]:
    """Monte Carlo price of an arithmetic Asian call: (price, standard_error).

    Payoff: max(A - K, 0), with A the arithmetic average of the n_fixings equally spaced
    prices S_{T/n}, ..., S_T (S0 is not a fixing).

    With control=True, the geometric Asian call on the same paths is used as control
    variate (known price: geometric_asian_call_closed_form). The two averages are almost
    equal on every path, so the correlation is close to 1 and the variance drops sharply.
    """
    paths = simulate_paths(S0, T, r, q, sigma, n_fixings, n_paths, rng)
    fixings = paths[:, 1:]
    discount = np.exp(-r * T)
    Y = discount * np.maximum(fixings.mean(axis=1) - K, 0.0)
    if not control:
        return mc_estimate(Y)
    geometric = np.exp(np.log(fixings).mean(axis=1))
    X = discount * np.maximum(geometric - K, 0.0)
    X_mean = geometric_asian_call_closed_form(S0, K, T, r, q, sigma, n_fixings)
    b = np.cov(Y, X, ddof=1)[0, 1] / X.var(ddof=1)
    return mc_estimate(Y - b * (X - X_mean))

"""Monte Carlo simulation of geometric Brownian motion, estimators and variance reduction."""
import numpy as np

from pricer.black_scholes import OptionType


def simulate_terminal(
    S0: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n_paths values of S_T under the risk-neutral measure (exact GBM, no time steps).

    S_T = S0 * exp((r - q - sigma^2/2) T + sigma sqrt(T) Z),  Z ~ N(0, 1).
    """
    Z = rng.standard_normal(n_paths)
    return S0 * np.exp((r - q - sigma**2 / 2) * T + sigma * np.sqrt(T) * Z)


def payoff_european(ST: np.ndarray, K: float, option_type: OptionType) -> np.ndarray:
    """Payoff at maturity for each simulated S_T: max(S_T - K, 0) or max(K - S_T, 0)."""
    if option_type == "call":
        return np.maximum(ST - K, 0.0)
    if option_type == "put":
        return np.maximum(K - ST, 0.0)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def mc_estimate(Y: np.ndarray) -> tuple[float, float]:
    """Monte Carlo estimate from i.i.d. discounted payoffs Y.

    Returns:
        (price, standard_error), with price = mean(Y) and SE = std(Y, ddof=1) / sqrt(N).
    """
    return float(Y.mean()), float(Y.std(ddof=1) / np.sqrt(len(Y)))


def mc_price_european(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: OptionType,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Plain Monte Carlo price of a European option: (price, standard_error).

    Simulates S_T, computes the payoff, discounts it with exp(-rT), then estimates.
    """
    ST = simulate_terminal(S0, T, r, q, sigma, n_paths, rng)
    Y = np.exp(-r * T) * payoff_european(ST, K, option_type)
    return mc_estimate(Y)



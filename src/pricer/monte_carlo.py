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


def terminal_from_normals(
    S0: float, T: float, r: float, q: float, sigma: float, Z: np.ndarray
) -> np.ndarray:
    """S_T = S0 * exp((r - q - sigma^2/2) T + sigma sqrt(T) Z), for a given vector Z."""
    return S0 * np.exp((r - q - sigma**2 / 2) * T + sigma * np.sqrt(T) * Z)


def mc_price_european_antithetic(
    S0: float, K: float, T: float, r: float, q: float, sigma: float,
    option_type: OptionType, n_pairs: int, rng: np.random.Generator,
) -> tuple[float, float]:
    """Antithetic Monte Carlo price: (price, standard_error).

    For each Z, uses both Z and -Z; the estimator averages the two discounted payoffs
    of each pair. The standard error is computed on the n_pairs pair averages.
    Cost: 2 * n_pairs payoff evaluations.
    """
    Z = rng.standard_normal(n_pairs)
    discount = np.exp(-r * T)
    Y_plus = discount * payoff_european(terminal_from_normals(S0, T, r, q, sigma, Z), K, option_type)
    Y_minus = discount * payoff_european(terminal_from_normals(S0, T, r, q, sigma, -Z), K, option_type)
    return mc_estimate((Y_plus + Y_minus) / 2)


def mc_price_european_control(
    S0: float, K: float, T: float, r: float, q: float, sigma: float,
    option_type: OptionType, n_paths: int, rng: np.random.Generator,
) -> tuple[float, float]:
    """Control-variate Monte Carlo price: (price, standard_error).

    Control X = exp(-rT) S_T, with known mean S0 exp(-qT).
    Corrected payoff: Y - b (X - S0 exp(-qT)), with b = Cov(Y, X) / Var(X)
    estimated on the sample.
    """
    ST = simulate_terminal(S0, T, r, q, sigma, n_paths, rng)
    discount = np.exp(-r * T)
    Y = discount * payoff_european(ST, K, option_type)
    X = discount * ST
    b = np.cov(Y, X, ddof=1)[0, 1] / X.var(ddof=1)
    return mc_estimate(Y - b * (X - S0 * np.exp(-q * T)))


def simulate_paths(
    S0: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate full GBM paths on n_steps equal time steps (exact scheme, no loop).

    Each step multiplies the price by exp((r - q - sigma^2/2) dt + sigma sqrt(dt) Z).
    The log-increments are summed along time with np.cumsum.

    Returns:
        Array of shape (n_paths, n_steps + 1): one row per path, one column per date;
        column 0 is S0, the last column is S_T.
    """
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    increments = (r - q - sigma**2 / 2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(increments, axis=1)
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(log_paths)
    return paths

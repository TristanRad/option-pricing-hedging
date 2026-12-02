"""Closed-form Black-Scholes prices, analytical Greeks and implied volatility.

All functions share the same parameters:
    S0: spot price of the underlying.
    K: strike.
    T: time to maturity, in years.
    r: continuously compounded risk-free rate.
    q: continuous dividend yield.
    sigma: annualised volatility.
    option_type: "call" or "put".
"""
from typing import Literal

import numpy as np
from scipy.stats import norm

OptionType = Literal["call", "put"]


def _validate(T: float, sigma: float, option_type: str | None = None) -> None:
    """Raise ValueError on a non-positive maturity or volatility, or an unknown option type."""
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive")
    if option_type is not None and option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def d1(S0: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """Black-Scholes d1 = (ln(S0/K) + (r - q + sigma^2/2) T) / (sigma sqrt(T))."""
    return (np.log(S0 / K) + (r - q + sigma**2 / 2) * T) / (sigma * np.sqrt(T))


def d2(S0: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """Black-Scholes d2 = d1 - sigma sqrt(T)."""
    return d1(S0, K, T, r, q, sigma) - sigma * np.sqrt(T)


def price_option(
    S0: float, K: float, T: float, r: float, q: float, sigma: float, option_type: OptionType
) -> float:
    """European option price."""
    _validate(T, sigma, option_type)
    D1 = d1(S0, K, T, r, q, sigma)
    D2 = d2(S0, K, T, r, q, sigma)

    if option_type == "call":
        return S0 * np.exp(-q * T) * norm.cdf(D1) - K * np.exp(-r * T) * norm.cdf(D2)
    return K * np.exp(-r * T) * norm.cdf(-D2) - S0 * np.exp(-q * T) * norm.cdf(-D1)


def delta(
    S0: float, K: float, T: float, r: float, q: float, sigma: float, option_type: OptionType
) -> float:
    """dV/dS."""
    _validate(T, sigma, option_type)
    D1 = d1(S0, K, T, r, q, sigma)

    if option_type == "call":
        return np.exp(-q * T) * norm.cdf(D1)
    return -np.exp(-q * T) * norm.cdf(-D1)


def gamma(S0: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """d2V/dS2, identical for calls and puts."""
    _validate(T, sigma)
    D1 = d1(S0, K, T, r, q, sigma)
    return np.exp(-q * T) * norm.pdf(D1) / (S0 * sigma * np.sqrt(T))


def vega(S0: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """dV/dsigma per unit of sigma (divide by 100 for one vol point). Identical for calls and puts."""
    _validate(T, sigma)
    D1 = d1(S0, K, T, r, q, sigma)
    return S0 * np.exp(-q * T) * norm.pdf(D1) * np.sqrt(T)


def theta(
    S0: float, K: float, T: float, r: float, q: float, sigma: float, option_type: OptionType
) -> float:
    """dV/dt per year of calendar time (= -dV/dT). Divide by 365 for a daily theta."""
    _validate(T, sigma, option_type)
    D1 = d1(S0, K, T, r, q, sigma)
    D2 = d2(S0, K, T, r, q, sigma)
    decay = -S0 * np.exp(-q * T) * norm.pdf(D1) * sigma / (2 * np.sqrt(T))

    if option_type == "call":
        return (decay
                - r * K * np.exp(-r * T) * norm.cdf(D2)
                + q * S0 * np.exp(-q * T) * norm.cdf(D1))
    return (decay
            + r * K * np.exp(-r * T) * norm.cdf(-D2)
            - q * S0 * np.exp(-q * T) * norm.cdf(-D1))


def rho(
    S0: float, K: float, T: float, r: float, q: float, sigma: float, option_type: OptionType
) -> float:
    """dV/dr per unit of r (divide by 100 for one rate point)."""
    _validate(T, sigma, option_type)
    D2 = d2(S0, K, T, r, q, sigma)

    if option_type == "call":
        return K * T * np.exp(-r * T) * norm.cdf(D2)
    return -K * T * np.exp(-r * T) * norm.cdf(-D2)


def price_bounds(price, S0, K, T, r, q, option_type):
    bound_spot = S0 * np.exp(-q * T)     # S0 e^{-qT}
    bound_strike = K * np.exp(-r * T)    # K e^{-rT}
    if option_type == "call":
        lower = max(bound_spot - bound_strike, 0.0)
        upper = bound_spot
    elif option_type == "put":
        lower = max(bound_strike - bound_spot, 0.0)
        upper = bound_strike
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return lower, upper    


def implied_vol(
    price: float,
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: OptionType,
    sigma0: float = 0.2,
    sigma_min: float = 1e-6,
    sigma_max: float = 5.0,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Volatility sigma such that price_option(..., sigma) == price, found with Newton's method.

    Newton step: sigma <- sigma - (price(sigma) - price) / vega(sigma).
    The Black-Scholes price is strictly increasing in sigma (vega > 0), so there is
    exactly one solution as long as the price lies strictly inside the no-arbitrage bounds.
    Plain Newton can diverge when vega is tiny (deep in/out of the money), so the root is
    kept bracketed in [sigma_min, sigma_max] and a bisection step is taken whenever the
    Newton step would leave the bracket.
    """
    _validate(T, sigma_max, option_type)
    lower, upper = price_bounds(price, S0, K, T, r, q, option_type)
    if not lower < price < upper:
        raise ValueError(
            f"price {price} is outside the no-arbitrage bounds ({lower:.6f}, {upper:.6f})"
        )

    a, b = sigma_min, sigma_max
    sigma = sigma0
    for _ in range(max_iter):
        diff = price_option(S0, K, T, r, q, sigma, option_type) - price
        if abs(diff) < tol:
            return sigma

        # Price increases with sigma: shrink the bracket around the root.
        if diff > 0:
            b = sigma
        else:
            a = sigma

        v = vega(S0, K, T, r, q, sigma)
        step = sigma - diff / v if v > 0 else np.nan
        sigma = step if a < step < b else (a + b) / 2  # Newton, or bisection fallback

        if b - a < tol:
            return sigma

    raise RuntimeError(f"implied_vol did not converge in {max_iter} iterations")




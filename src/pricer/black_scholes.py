"""Closed-form Black-Scholes prices, analytical Greeks and implied volatility."""
import numpy as np
from scipy.stats import norm


## 1 - cas d'étude de base

def d1(S0, K, T, r, q, sigma):
    return (np.log(S0 / K) + (r - q + sigma**2 / 2) * T) / (sigma * np.sqrt(T))


def d2(S0, K, T, r, q, sigma):
    return d1(S0, K, T, r, q, sigma) - sigma * np.sqrt(T)


def price_option(S0, K, T, r, q, sigma, option_type):

    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma should be positive")

    D1 = d1(S0, K, T, r, q, sigma)
    D2 = d2(S0, K, T, r, q, sigma)

    if option_type == "call":
        C0 = S0 * np.exp(-q * T) * norm.cdf(D1) - K * np.exp(-r * T) * norm.cdf(D2)
        return C0

    elif option_type == "put":
        P0 = K * np.exp(-r * T) * norm.cdf(-D2) - S0 * np.exp(-q * T) * norm.cdf(-D1)
        return P0


    else:
        raise ValueError("option_type doit être 'call' ou 'put'")

def delta(S0, K, T, r, q, sigma, option_type):
    """dV/dS."""
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma should be positive")

    D1 = d1(S0, K, T, r, q, sigma)

    if option_type == "call":
        return np.exp(-q * T) * norm.cdf(D1)

    elif option_type == "put":
        return -np.exp(-q * T) * norm.cdf(-D1)

    else:
        raise ValueError("option_type doit être 'call' ou 'put'")


def gamma(S0, K, T, r, q, sigma):
    """d²V/dS², identique pour le call et le put."""
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma should be positive")

    D1 = d1(S0, K, T, r, q, sigma)
    return np.exp(-q * T) * norm.pdf(D1) / (S0 * sigma * np.sqrt(T))


def vega(S0, K, T, r, q, sigma):
    """dV/dsigma (pour sigma += 1, soit 100 points de vol), identique pour le call et le put."""
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma should be positive")

    D1 = d1(S0, K, T, r, q, sigma)
    return S0 * np.exp(-q * T) * norm.pdf(D1) * np.sqrt(T)


def theta(S0, K, T, r, q, sigma, option_type):
    """dV/dt par an (temps calendaire) = -dV/dT. En général négatif pour une option achetée."""
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma should be positive")

    D1 = d1(S0, K, T, r, q, sigma)
    D2 = d2(S0, K, T, r, q, sigma)
    decay = -S0 * np.exp(-q * T) * norm.pdf(D1) * sigma / (2 * np.sqrt(T))

    if option_type == "call":
        return (decay
                - r * K * np.exp(-r * T) * norm.cdf(D2)
                + q * S0 * np.exp(-q * T) * norm.cdf(D1))

    elif option_type == "put":
        return (decay
                + r * K * np.exp(-r * T) * norm.cdf(-D2)
                - q * S0 * np.exp(-q * T) * norm.cdf(-D1))

    else:
        raise ValueError("option_type doit être 'call' ou 'put'")


def rho(S0, K, T, r, q, sigma, option_type):
    """dV/dr (pour r += 1, soit 100 %)."""
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma should be positive")

    D2 = d2(S0, K, T, r, q, sigma)

    if option_type == "call":
        return K * T * np.exp(-r * T) * norm.cdf(D2)

    elif option_type == "put":
        return -K * T * np.exp(-r * T) * norm.cdf(-D2)

    else:
        raise ValueError("option_type doit être 'call' ou 'put'")

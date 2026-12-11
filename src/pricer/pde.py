"""Crank-Nicolson finite-difference solver for the Black-Scholes PDE in log-spot.

Equation solved, with x = ln S and tau = T - t (time to maturity):

    dV/dtau = sigma^2/2 * d2V/dx2 + mu * dV/dx - r V,   mu = r - q - sigma^2/2,
    V(0, x) = payoff(exp(x)).

See the course sheet edp.pdf for the derivation, the boundary conditions and Rannacher smoothing.
"""
from collections.abc import Callable

import numpy as np
from scipy.linalg import solve_banded

from pricer.black_scholes import OptionType

BoundaryCondition = Callable[[float], float]  # tau -> boundary value


# --- 1. Grid and operator ---------------------------------------------------


def make_log_grid(S0: float, T: float, sigma: float, n_space: int) -> np.ndarray:
    """Uniform log-spot grid x_0..x_M on [ln S0 - 5 sigma sqrt(T), ln S0 + 5 sigma sqrt(T)].

    n_space (= M) must be even so that ln S0 is exactly the middle node x_{M/2}.
    Returns an array of n_space + 1 points.
    """
    if n_space % 2 != 0:
        raise ValueError(f"n_space must be even so that ln S0 is a grid node, got {n_space}")

    x_min = np.log(S0) - 5 * sigma * np.sqrt(T)
    x_max = np.log(S0) + 5 * sigma * np.sqrt(T)
    return np.linspace(x_min, x_max, n_space + 1)


def operator_coefficients(
    dx: float, r: float, q: float, sigma: float
) -> tuple[float, float, float]:
    """Coefficients (a, b, c) of the discretised operator (A V)_j = a V_{j-1} + b V_j + c V_{j+1}.

    a = sigma^2 / (2 dx^2) - mu / (2 dx)
    b = -sigma^2 / dx^2 - r
    c = sigma^2 / (2 dx^2) + mu / (2 dx),   with mu = r - q - sigma^2 / 2.
    """

    mu = r - q - sigma**2 / 2
    a = sigma**2 / (2 * dx**2) - mu / (2 * dx)
    b = -(sigma**2) / dx**2 - r
    c = sigma**2 / (2 * dx**2) + mu / (2 * dx)
    return a, b, c


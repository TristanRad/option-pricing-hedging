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


# --- 2. Time stepping -------------------------------------------------------


def theta_step(
    V: np.ndarray,
    a: float,
    b: float,
    c: float,
    dtau: float,
    theta: float,
    bc_low_new: float,
    bc_high_new: float,
) -> np.ndarray:
    """One step of the theta-scheme, from tau to tau + dtau, on the whole grid.

        (I - theta dtau A) V_new = (I + (1 - theta) dtau A) V_old

    theta = 1/2 is Crank-Nicolson, theta = 1 is implicit Euler.
    V: option values at every node before the step (length M + 1, boundaries included).
    bc_low_new, bc_high_new: option values at the two boundaries after the step.
    Returns the option values at every node after the step (length M + 1).
    """
    n = len(V) - 2  # number of interior nodes, M - 1

    # Operator applied to the old values, at the interior nodes
    AV = a * V[:-2] + b * V[1:-1] + c * V[2:]

    # Right-hand side: everything known
    rhs = V[1:-1] + (1 - theta) * dtau * AV
    rhs[0] += theta * dtau * a * bc_low_new
    rhs[-1] += theta * dtau * c * bc_high_new

    # Left-hand side: the three diagonals of (I - theta dtau A), banded storage
    ab = np.zeros((3, n))
    ab[0, 1:] = -theta * dtau * c  # upper diagonal
    ab[1, :] = 1 - theta * dtau * b  # main diagonal
    ab[2, :-1] = -theta * dtau * a  # lower diagonal

    inside = solve_banded((1, 1), ab, rhs)
    return np.concatenate([[bc_low_new], inside, [bc_high_new]])


def solve_bs_pde(
    x: np.ndarray,
    V0: np.ndarray,
    T: float,
    r: float,
    q: float,
    sigma: float,
    n_time: int,
    lower_bc: BoundaryCondition,
    upper_bc: BoundaryCondition,
    rannacher_steps: int = 2,
) -> np.ndarray:
    """Solve the PDE from tau = 0 (payoff V0) to tau = T on the log-spot grid x.

    The first rannacher_steps Crank-Nicolson steps are each replaced by two implicit Euler
    half-steps (theta = 1, dtau / 2), which damp the oscillations created by the payoff kink;
    rannacher_steps = 0 gives plain Crank-Nicolson.
    lower_bc(tau), upper_bc(tau): boundary values at time to maturity tau.
    Returns V(T, x) on the grid.
    """
    dx = x[1] - x[0]
    dtau = T / n_time
    a, b, c = operator_coefficients(dx, r, q, sigma)

    V = V0.copy()
    tau = 0.0
    for n in range(n_time):
        if n < rannacher_steps:
            # Implicit Euler: two half-steps of dtau / 2
            for _ in range(2):
                tau += dtau / 2
                V = theta_step(V, a, b, c, dtau / 2, 1.0, lower_bc(tau), upper_bc(tau))
        else:
            # Crank-Nicolson: one full step
            tau += dtau
            V = theta_step(V, a, b, c, dtau, 0.5, lower_bc(tau), upper_bc(tau))
    return V


# --- 3. Products --------------------------------------------------------------


def _solve_european(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: OptionType,
    n_space: int,
    n_time: int,
    rannacher_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Grid x and option values V(T, x) for a European call or put.

    Boundary conditions (deep out of / in the money, the option behaves like a forward):
        call: V(x_min) = 0,  V(x_max) = S_max e^{-q tau} - K e^{-r tau}
        put:  V(x_min) = K e^{-r tau} - S_min e^{-q tau},  V(x_max) = 0
    """
    x = make_log_grid(S0, T, sigma, n_space)
    S = np.exp(x)

    if option_type == "call":
        V0 = np.maximum(S - K, 0.0)
        lower_bc = lambda tau: 0.0  # noqa: E731
        upper_bc = lambda tau: S[-1] * np.exp(-q * tau) - K * np.exp(-r * tau)  # noqa: E731
    elif option_type == "put":
        V0 = np.maximum(K - S, 0.0)
        lower_bc = lambda tau: K * np.exp(-r * tau) - S[0] * np.exp(-q * tau)  # noqa: E731
        upper_bc = lambda tau: 0.0  # noqa: E731
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    V = solve_bs_pde(x, V0, T, r, q, sigma, n_time, lower_bc, upper_bc, rannacher_steps)
    return x, V


def pde_price_european(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: OptionType,
    n_space: int,
    n_time: int,
    rannacher_steps: int = 2,
) -> float:
    """Price at S0 of a European call or put, by Crank-Nicolson with Rannacher smoothing.

    The price is read at the middle node of the grid, which is exactly ln S0.
    """
    _, V = _solve_european(S0, K, T, r, q, sigma, option_type, n_space, n_time, rannacher_steps)
    return float(V[n_space // 2])


# --- 4. Reading results on the grid ------------------------------------------


def grid_greeks(x: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Delta and gamma at every interior node, from centred differences in x = ln S.

        delta = (1/S) dV/dx,   gamma = (1/S^2) (d2V/dx2 - dV/dx),   S = exp(x).

    Returns two arrays of length M - 1 (interior nodes 1..M-1).
    """
    dx = x[1] - x[0]
    S = np.exp(x[1:-1])
    dV = (V[2:] - V[:-2]) / (2 * dx)
    d2V = (V[2:] - 2 * V[1:-1] + V[:-2]) / dx**2
    return dV / S, (d2V - dV) / S**2


def pde_greeks_european(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: OptionType,
    n_space: int,
    n_time: int,
    rannacher_steps: int = 2,
) -> tuple[float, float, float]:
    """Price, delta and gamma at S0 of a European call or put, read on the PDE grid."""
    x, V = _solve_european(S0, K, T, r, q, sigma, option_type, n_space, n_time, rannacher_steps)
    delta, gamma = grid_greeks(x, V)
    j = n_space // 2
    # grid_greeks starts at node 1, so node j is at index j - 1
    return float(V[j]), float(delta[j - 1]), float(gamma[j - 1])


def pde_price_up_and_out_call(
    S0: float,
    K: float,
    B: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    n_space: int,
    n_time: int,
    rannacher_steps: int = 2,
) -> float:
    """Up-and-out call by Crank-Nicolson: the grid stops at x = ln B, where V = 0.

    The space step is chosen so that both ln S0 and ln B are grid nodes:
    dx = ln(B / S0) / m_up, with m_up close to ln(B / S0) / (10 sigma sqrt(T) / n_space).
    The grid extends down to about ln S0 - 5 sigma sqrt(T). Both boundaries are 0:
    deep below the strike the call is worthless, and at the barrier it is knocked out.
    Returns 0 if S0 >= B.
    """
    if S0 >= B:
        return 0.0

    dx_target = 10 * sigma * np.sqrt(T) / n_space
    m_up = max(1, round(np.log(B / S0) / dx_target))  # steps from ln S0 up to ln B
    dx = np.log(B / S0) / m_up
    m_down = int(np.ceil(5 * sigma * np.sqrt(T) / dx))  # steps from ln S0 down to x_min
    x = np.log(S0) + dx * np.arange(-m_down, m_up + 1)
    j0 = m_down  # index of the node ln S0

    V0 = np.maximum(np.exp(x) - K, 0.0)
    V0[-1] = 0.0  # knocked out at the barrier
    zero = lambda tau: 0.0  # noqa: E731
    V = solve_bs_pde(x, V0, T, r, q, sigma, n_time, zero, zero, rannacher_steps)
    return float(V[j0])

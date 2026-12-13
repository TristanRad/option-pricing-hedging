"""Tests for pricer.exotics and the barrier PDE pricer."""
import numpy as np
import pytest

from pricer.black_scholes import price_option
from pricer.exotics import (
    geometric_asian_call_closed_form,
    mc_price_asian_call,
    mc_price_up_and_out_call,
    up_and_out_call_closed_form,
)
from pricer.monte_carlo import mc_estimate, simulate_paths
from pricer.pde import pde_price_european, pde_price_up_and_out_call

# Brief parameters
S0, K, B, T, r, q, sigma = 100.0, 100.0, 130.0, 1.0, 0.03, 0.0, 0.20


def test_up_and_out_reference_value():
    """Brief case: up-and-out call worth about 3.2027."""
    assert up_and_out_call_closed_form(S0, K, B, T, r, q, sigma) == pytest.approx(3.2027, abs=1e-4)


def test_up_and_out_between_zero_and_vanilla():
    """A knock-out can only remove value: 0 <= up-and-out <= vanilla."""
    vanilla = price_option(S0, K, T, r, q, sigma, "call")
    price = up_and_out_call_closed_form(S0, K, B, T, r, q, sigma)
    assert 0.0 <= price <= vanilla


def test_up_and_out_far_barrier_is_vanilla():
    """A barrier that is never reached leaves the vanilla call."""
    vanilla = price_option(S0, K, T, r, q, sigma, "call")
    assert up_and_out_call_closed_form(S0, K, 10_000.0, T, r, q, sigma) == pytest.approx(vanilla, abs=1e-8)


def test_up_and_out_already_knocked_out():
    assert up_and_out_call_closed_form(140.0, K, B, T, r, q, sigma) == 0.0


def test_up_and_out_barrier_below_strike_raises():
    with pytest.raises(ValueError):
        up_and_out_call_closed_form(S0, K, 90.0, T, r, q, sigma)


@pytest.mark.parametrize("q_div", [0.0, 0.02])
def test_barrier_pde_matches_closed_form(q_div):
    """Crank-Nicolson barrier price within 1e-3 (relative) of the closed form."""
    exact = up_and_out_call_closed_form(S0, K, B, T, r, q_div, sigma)
    pde = pde_price_up_and_out_call(S0, K, B, T, r, q_div, sigma, 400, 400)
    assert abs(pde - exact) / exact < 1e-3


def test_barrier_pde_below_vanilla_pde():
    vanilla = pde_price_european(S0, K, T, r, q, sigma, "call", 200, 200)
    assert pde_price_up_and_out_call(S0, K, B, T, r, q, sigma, 200, 200) < vanilla


N_PATHS_BARRIER = 10**5


def test_mc_barrier_discrete_is_above_continuous():
    """Monthly monitoring misses crossings between dates: the price is above the continuous one."""
    exact = up_and_out_call_closed_form(S0, K, B, T, r, q, sigma)
    price, se = mc_price_up_and_out_call(
        S0, K, B, T, r, q, sigma, 12, N_PATHS_BARRIER, np.random.default_rng(0)
    )
    assert price - exact > 4 * se


def test_mc_barrier_bgk_matches_closed_form():
    """With daily monitoring and the BGK shift, MC matches the continuous closed form."""
    exact = up_and_out_call_closed_form(S0, K, B, T, r, q, sigma)
    price, se = mc_price_up_and_out_call(
        S0, K, B, T, r, q, sigma, 250, N_PATHS_BARRIER, np.random.default_rng(0), bgk=True
    )
    assert abs(price - exact) < 4 * se


def test_mc_barrier_bgk_reduces_bias():
    """Same paths (same seed): BGK removes most of the discrete-monitoring bias."""
    exact = up_and_out_call_closed_form(S0, K, B, T, r, q, sigma)
    raw, _ = mc_price_up_and_out_call(S0, K, B, T, r, q, sigma, 50, N_PATHS_BARRIER, np.random.default_rng(0))
    bgk, _ = mc_price_up_and_out_call(
        S0, K, B, T, r, q, sigma, 50, N_PATHS_BARRIER, np.random.default_rng(0), bgk=True
    )
    assert abs(bgk - exact) < abs(raw - exact) / 5


def test_mc_barrier_far_barrier_is_vanilla():
    vanilla = price_option(S0, K, T, r, q, sigma, "call")
    price, se = mc_price_up_and_out_call(
        S0, K, 10_000.0, T, r, q, sigma, 12, N_PATHS_BARRIER, np.random.default_rng(0)
    )
    assert abs(price - vanilla) < 4 * se


def test_mc_barrier_already_knocked_out():
    assert mc_price_up_and_out_call(140.0, K, B, T, r, q, sigma, 12, 10, np.random.default_rng(0)) == (0.0, 0.0)


# ---------- Asian call, 12 monthly fixings ----------
N_FIXINGS = 12
N_PATHS_ASIAN = 10**5


def test_geometric_asian_one_fixing_is_vanilla():
    """With a single fixing at T, the geometric average is S_T: the vanilla call."""
    vanilla = price_option(S0, K, T, r, q, sigma, "call")
    assert geometric_asian_call_closed_form(S0, K, T, r, q, sigma, 1) == pytest.approx(vanilla, abs=1e-10)


@pytest.mark.parametrize("q_div", [0.0, 0.02])
def test_geometric_asian_closed_form_matches_mc(q_div):
    """The geometric closed form agrees with a direct simulation of the geometric payoff."""
    paths = simulate_paths(S0, T, r, q_div, sigma, N_FIXINGS, N_PATHS_ASIAN, np.random.default_rng(1))
    geometric = np.exp(np.log(paths[:, 1:]).mean(axis=1))
    mean, se = mc_estimate(np.exp(-r * T) * np.maximum(geometric - K, 0.0))
    exact = geometric_asian_call_closed_form(S0, K, T, r, q_div, sigma, N_FIXINGS)
    assert abs(mean - exact) < 4 * se


def test_arithmetic_asian_between_geometric_and_vanilla():
    """Arithmetic average >= geometric average (AM-GM), and averaging lowers the volatility."""
    geometric = geometric_asian_call_closed_form(S0, K, T, r, q, sigma, N_FIXINGS)
    vanilla = price_option(S0, K, T, r, q, sigma, "call")
    price, _ = mc_price_asian_call(S0, K, T, r, q, sigma, N_FIXINGS, N_PATHS_ASIAN, np.random.default_rng(0), control=True)
    assert geometric < price < vanilla


@pytest.mark.parametrize("strike", [90.0, 100.0, 110.0])
def test_asian_control_agrees_with_plain(strike):
    """Plain and control-variate estimates agree within the plain standard error."""
    plain, se_plain = mc_price_asian_call(S0, strike, T, r, q, sigma, N_FIXINGS, N_PATHS_ASIAN, np.random.default_rng(0))
    ctrl, se_ctrl = mc_price_asian_call(
        S0, strike, T, r, q, sigma, N_FIXINGS, N_PATHS_ASIAN, np.random.default_rng(2), control=True
    )
    assert abs(plain - ctrl) < 4 * np.hypot(se_plain, se_ctrl)


def test_asian_control_reduces_variance():
    """The geometric control divides the variance by far more than 100 here."""
    _, se_plain = mc_price_asian_call(S0, K, T, r, q, sigma, N_FIXINGS, N_PATHS_ASIAN, np.random.default_rng(0))
    _, se_ctrl = mc_price_asian_call(
        S0, K, T, r, q, sigma, N_FIXINGS, N_PATHS_ASIAN, np.random.default_rng(0), control=True
    )
    assert (se_plain / se_ctrl) ** 2 > 100

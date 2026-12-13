"""Tests for pricer.exotics and the barrier PDE pricer."""
import numpy as np
import pytest

from pricer.black_scholes import price_option
from pricer.exotics import mc_price_up_and_out_call, up_and_out_call_closed_form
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

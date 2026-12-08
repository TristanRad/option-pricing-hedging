"""Tests for pricer.black_scholes."""
import numpy as np
import pytest
from pricer.black_scholes import delta, gamma, implied_vol, price_option, rho, theta, vega

# Brief parameters: (S0, K, T, r, q, sigma)
CASES = [
    (100.0, 100.0, 1.0, 0.03, 0.0, 0.20),
    (110.0, 100.0, 1.0, 0.03, 0.02, 0.20),
]


@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES)
def test_put_call_parity(S0, K, T, r, q, sigma):
    call = price_option(S0, K, T, r, q, sigma, "call")
    put = price_option(S0, K, T, r, q, sigma, "put")
    assert abs((call - put) - (S0 * np.exp(-q * T) - K * np.exp(-r * T))) < 1e-10


@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES)
def test_call_bounds(S0, K, T, r, q, sigma):
    call = price_option(S0, K, T, r, q, sigma, "call")
    lower = max(S0 * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    upper = S0 * np.exp(-q * T)
    assert lower - 1e-12 <= call <= upper + 1e-12


def test_call_reference_value():
    assert price_option(100, 100, 1, 0, 0, 0.2, "call") == pytest.approx(7.9656, abs=1e-4)


def test_zero_maturity_raises():
    with pytest.raises(ValueError):
        price_option(100.0, 100.0, 0.0, 0.03, 0.0, 0.20, "call")


def test_unknown_option_type_raises():
    with pytest.raises(ValueError):
        price_option(100.0, 100.0, 1.0, 0.03, 0.0, 0.20, "digital")


# --- Analytical Greeks vs central finite differences ---

FD_RTOL = 1e-5


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES)
def test_delta_finite_difference(S0, K, T, r, q, sigma, option_type):
    h = 1e-4 * S0
    fd = (price_option(S0 + h, K, T, r, q, sigma, option_type)
          - price_option(S0 - h, K, T, r, q, sigma, option_type)) / (2 * h)
    assert delta(S0, K, T, r, q, sigma, option_type) == pytest.approx(fd, rel=FD_RTOL)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES)
def test_gamma_finite_difference(S0, K, T, r, q, sigma, option_type):
    h = 1e-3 * S0
    fd = (price_option(S0 + h, K, T, r, q, sigma, option_type)
          - 2 * price_option(S0, K, T, r, q, sigma, option_type)
          + price_option(S0 - h, K, T, r, q, sigma, option_type)) / h**2
    assert gamma(S0, K, T, r, q, sigma) == pytest.approx(fd, rel=FD_RTOL)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES)
def test_vega_finite_difference(S0, K, T, r, q, sigma, option_type):
    h = 1e-4
    fd = (price_option(S0, K, T, r, q, sigma + h, option_type)
          - price_option(S0, K, T, r, q, sigma - h, option_type)) / (2 * h)
    assert vega(S0, K, T, r, q, sigma) == pytest.approx(fd, rel=FD_RTOL)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES)
def test_theta_finite_difference(S0, K, T, r, q, sigma, option_type):
    h = 1e-4
    # theta = dV/dt = -dV/dT
    fd = -(price_option(S0, K, T + h, r, q, sigma, option_type)
           - price_option(S0, K, T - h, r, q, sigma, option_type)) / (2 * h)
    assert theta(S0, K, T, r, q, sigma, option_type) == pytest.approx(fd, rel=FD_RTOL)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q, sigma", CASES)
def test_rho_finite_difference(S0, K, T, r, q, sigma, option_type):
    h = 1e-4
    fd = (price_option(S0, K, T, r + h, q, sigma, option_type)
          - price_option(S0, K, T, r - h, q, sigma, option_type)) / (2 * h)
    assert rho(S0, K, T, r, q, sigma, option_type) == pytest.approx(fd, rel=FD_RTOL)




# --- Implied volatility ---

MARKET_CASES = [(S0, K, T, r, q) for S0, K, T, r, q, _ in CASES]


@pytest.mark.parametrize("sigma", [0.1, 0.2, 0.5])
@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0, K, T, r, q", MARKET_CASES)
def test_implied_vol_round_trip(S0, K, T, r, q, sigma, option_type):
    price = price_option(S0, K, T, r, q, sigma, option_type)            # aller : le prix calculé avec ce sigma
    sigma_back =  implied_vol(price, S0,K,T,r,q,option_type,sigma_min = 1e-6, sigma_max = 5.0)   # retour : la vol retrouvée à partir de ce prix
    assert sigma_back == pytest.approx(sigma, abs=1e-8)


def test_implied_vol_impossible_price_raises():
    with pytest.raises(ValueError):
        implied_vol(200.0, 100.0, 100.0, 1.0, 0.03, 0.0, "call") # implied_vol d'un call à 200 quand S0 = 100
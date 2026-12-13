"""Barrier and Asian option payoffs and their reference prices."""
import numpy as np
from scipy.stats import norm

from pricer.black_scholes import price_option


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

"""Black-Scholes Greeks, implied-volatility inversion, and the Poisson pin model."""
import warnings as _warnings

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

def bs_greeks(S, K, r, T, sigma, otype):
    """
    Return a dict of Black-Scholes Greeks.
    Added in v13:
      vanna = dΔ/dσ = -φ(d1)·d2/σ
        Economic meaning: change in dealer delta per 1 unit rise in implied volatility
                 -> extra stock to hedge when vol rises (Vanna hedge flow)
      vomma = dVega/dσ = Vega·d1·d2/σ
        Economic meaning: volatility convexity, the second-order effect of vega expanding during a vol spike
    """
    T = max(T, 30 / (252 * 390))
    if sigma <= 1e-6:
        return {"price": 0, "delta": 0, "gamma": 0,
                "charm": 0, "vega": 0, "vanna": 0, "vomma": 0}
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    npdf = norm.pdf(d1)

    if otype == "C":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1

    gamma = npdf / (S * sigma * sqrt_T)
    vega  = S * npdf * sqrt_T
    denom = 2 * T * sigma * sqrt_T
    charm = -npdf * (2 * r * T - d2 * sigma * sqrt_T) / denom if abs(denom) > 1e-10 else 0.0

    vanna = -npdf * d2 / sigma if sigma > 1e-6 else 0.0
    vomma = vega * d1 * d2 / sigma if abs(sigma) > 1e-6 else 0.0

    return {"price": price, "delta": delta, "gamma": gamma,
            "charm": charm, "vega": vega, "vanna": vanna, "vomma": vomma}

def calc_iv(mkt, S, K, r, T, otype, atm_iv_hint=None):
    T = max(T, 30 / (252 * 390))
    if not mkt or mkt <= 0: return None
    if mkt < 0.10: return None
    intrinsic = max(S - K, 0.0) if otype == "C" else max(K - S, 0.0)
    if mkt <= intrinsic:
        return 1e-4

    def f(sigma):
        return bs_greeks(S, K, r, T, sigma, otype)["price"] - mkt

    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            iv = brentq(f, 1e-4, 5.0, xtol=1e-6, maxiter=200)
            return iv if 0.001 < iv < 10 else None
    except (ValueError, RuntimeError):
        return atm_iv_hint if atm_iv_hint else None

# ═══════════════════════════════════════════════════════════
#  Poisson pin-crossing probability (ported from V3 in v6, reinforcing the v5 pin_dist_decay)
# ═══════════════════════════════════════════════════════════
#
#  Theory: N(crossings) ~ Poisson(lambda), P(pin) = P(N odd) = 0.5(1 - e^{-2*lambda})
#  λ = γ_rel × oi_conc × √T_frac / dist_sigma × scale
#  where gamma_rel = gamma_pin / gamma_atm (dimensionless, avoids scale issues)
#
#  Difference vs the original v5 `pin_dist_decay` (pure Gaussian distance decay):
#    - old: only looks at |P_pin - P_energy| distance -> ignores time / gamma / OI concentration
#    - new: includes sqrt(T) time decay + gamma hedging density + OI concentration
#  Returns a value in [0, 0.5]; 0.5 = extremely strong pin (lambda -> infinity)
def poisson_pin_prob(
    gamma_rel: float,           # gamma_pin / gamma_atm (dimensionless)
    oi_at_pin: float,
    total_oi: float,
    dist_to_pin_sigma: float,   # |S - K_pin| / sig_em
    T_frac: float,              # remaining time fraction (t_minutes / 390)
    scale: float = 3.0,         # V3-calibrated value; too small -> lambda ~= 0, too large -> pin all day
) -> float:
    if total_oi <= 0 or T_frac <= 0:
        return 0.0
    dist_sigma = max(abs(dist_to_pin_sigma), 0.10)
    oi_conc    = float(np.clip(oi_at_pin / total_oi, 0.0, 1.0))
    lam = scale * gamma_rel * oi_conc * float(np.sqrt(max(T_frac, 1.0 / 390))) / dist_sigma
    lam = float(np.clip(lam, 0.0, 20.0))
    return float(0.5 * (1.0 - np.exp(-2.0 * lam)))

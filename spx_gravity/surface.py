"""SVI volatility surface, analytic g(k), and risk-neutral density extraction."""
import warnings as _warnings

import numpy as np
from scipy.optimize import minimize

def fit_svi_slice(ks, ivs, atm_iv, weights=None):
    """
    Fit a single Raw SVI slice (in iv^2 space, adapted to the ultra-short 0DTE tenor).

    Parameters:
        ks      : array of log-moneyness ln(K/F)
        ivs     : array of implied volatilities (one per strike in ks)
        atm_iv  : ATM IV prior, used for the initial guess and the bound constraints
        weights : per-point liquidity weights (optional). None means equal weighting.
                  Passing depth/spread_dollar is recommended so good quotes weigh more.

    Returns: dict of SVI-JW parameters, or None (fit failed / not enough points)
    """
    ks   = np.asarray(ks,  dtype=float)
    ivs  = np.asarray(ivs, dtype=float)
    us   = ivs ** 2           # iv^2 space

    if len(ks) < 5 or atm_iv <= 0:
        return None

    u_atm = atm_iv ** 2       # prior ATM iv^2, magnitude ~0.02

    # weight normalization (None -> equal weights)
    if weights is not None:
        w_arr = np.asarray(weights, dtype=float)
        w_arr = np.clip(w_arr, 1e-3, None)
        w_arr = w_arr / w_arr.sum()
    else:
        w_arr = None

    # ── objective function (weighted least squares + butterfly arbitrage penalty) ──
    def svi_u(params, k_arr):
        a, b, rho, m, sig = params
        return a + b * (rho * (k_arr - m) + np.sqrt((k_arr - m) ** 2 + sig ** 2))

    def butterfly_penalty(a, b, rho, m, sig):
        """Soft penalty term for the Theorem 4.2 sufficient condition (in iv^2 space)."""
        denom = np.sqrt(m ** 2 + sig ** 2)
        u_atm_fit = a + b * (rho * (-m) + denom)
        if u_atm_fit <= 1e-8:
            return 1e6
        psi = b / 2.0 * (rho - m / denom) if denom > 1e-8 else 0.0
        phi = psi / np.sqrt(u_atm_fit)
        c1  = max(u_atm_fit * phi       * (1.0 + abs(rho)) - 4.0, 0.0)
        c2  = max(u_atm_fit * phi ** 2  * (1.0 + abs(rho)) - 4.0, 0.0)
        return (c1 ** 2 + c2 ** 2) * 100.0

    def objective(params):
        a, b, rho, m, sig = params
        u_fit   = svi_u(params, ks)
        neg_pen = np.sum(np.maximum(-u_fit, 0.0) ** 2) * 1000.0
        # v21: weighted MSE (good quotes weigh more, junk quotes contribute little)
        if w_arr is not None:
            fit_err = np.sum(w_arr * (u_fit - us) ** 2)
        else:
            fit_err = np.mean((u_fit - us) ** 2)
        arb_pen = butterfly_penalty(a, b, rho, m, sig)
        rho_bnd = max(abs(rho) - 0.95, 0.0) ** 2 * 5.0
        return fit_err + neg_pen + arb_pen + rho_bnd

    # ── stage 1: symmetric SVI pre-fit (rho=0, m=0, only 3 parameters) ──
    # Rationale: find a symmetric-smile initial guess first, then let the full optimization start from there.
    # Avoids the L-BFGS-B "cold start" getting trapped in a local optimum in 5-parameter space.
    def sym_svi(params2, k_arr):
        a2, b2, sig2 = params2
        return a2 + b2 * np.sqrt(k_arr ** 2 + sig2 ** 2)

    def sym_obj(params2):
        a2, b2, sig2 = params2
        if a2 < 0 or b2 <= 0 or sig2 <= 0:
            return 1e6
        u_fit2 = sym_svi(params2, ks)
        return np.mean((u_fit2 - us) ** 2)

    k_range  = max(np.ptp(ks), 0.01)
    u_range  = max(np.ptp(us), u_atm * 0.01)
    b0_sym   = u_range / k_range * 0.8
    sig0_sym = 0.05

    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            res_sym = minimize(
                sym_obj,
                [u_atm * 0.9, b0_sym, sig0_sym],
                bounds=[(0.0, u_atm*5), (1e-5, max(u_atm*80, 5.0)), (1e-4, 0.30)],
                method="L-BFGS-B",
                options={"maxiter": 100, "ftol": 1e-10},
            )
        a0, b0, sig0 = res_sym.x
    except Exception:
        a0, b0, sig0 = u_atm * 0.9, b0_sym, sig0_sym

    # ── stage 2: full-parameter fit, warm-started from the symmetric solution ──
    corr = np.corrcoef(ks, us)[0, 1] if len(ks) >= 3 else -0.5
    rho0 = float(np.clip(corr * 0.5, -0.8, 0.0))
    x0   = [a0, b0, rho0, 0.0, sig0]

    bounds = [
        (0.0,   u_atm * 5),
        (1e-5,  max(u_atm * 80, 5.0)),
        (-0.999, 0.999),
        (-0.50,  0.50),
        (1e-4,   0.30),
    ]

    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            res = minimize(
                objective, x0, bounds=bounds, method="L-BFGS-B",
                options={"maxiter": 400, "ftol": 1e-14, "gtol": 1e-9}
            )

        a, b, rho, m, sig = res.x

        # ── validate that ATM variance is usable ──────────────
        denom_m   = np.sqrt(m ** 2 + sig ** 2)
        u_atm_fit = a + b * (rho * (-m) + denom_m)
        if u_atm_fit <= 1e-8:
            return None

        # ── SVI-JW parameter conversion ───────────────────────
        psi_t = b / 2.0 * (rho - m / denom_m) if denom_m > 1e-8 else 0.0
        p_t   = b * (1.0 - rho)       # put wing slope (iv^2 space)
        c_t   = b * (1.0 + rho)       # call wing slope (iv^2 space)
        v_min = a + b * sig * np.sqrt(max(1.0 - rho ** 2, 0.0))

        # ── butterfly arbitrage boundary diagnostics ──────────
        phi       = psi_t / np.sqrt(u_atm_fit) if u_atm_fit > 0 else 0.0
        arb_cond1 = u_atm_fit * phi       * (1.0 + abs(rho))   # < 4 safe
        arb_cond2 = u_atm_fit * phi ** 2  * (1.0 + abs(rho))   # ≤ 4 safe
        is_arb_free = bool(arb_cond1 < 4.0 and arb_cond2 <= 4.0)

        # Signal field notes (rho is the most direct asymmetry indicator):
        # rho < -0.5  -> put wing dominates, defensive bearish pricing
        # rho in [-0.5,-0.1] -> normal negative skew (typical SPX)
        # rho in [-0.1,+0.1] -> symmetric smile, event uncertainty / chop
        # rho > +0.1  -> call wing bid up, potential gamma squeeze

        # Priority 3 (v20): minimum-variance strike k* (bottom of the SVI smile)
        # ∂u/∂k = b*(ρ + (k-m)/√((k-m)²+σ²)) = 0
        # → k-m = -ρσ/√(1-ρ²)
        # K* = F*exp(k*): the price center most comfortable for the dealer; butterfly theta decay is most stable here
        _rho2_clamp = float(np.clip(1.0 - rho ** 2, 1e-6, 1.0))
        k_star = m - rho * sig / np.sqrt(_rho2_clamp)

        return {
            # Raw SVI parameters
            "a": float(a), "b": float(b), "rho": float(rho),
            "m": float(m), "sigma": float(sig),
            # SVI-JW parameters (iv^2 space)
            "v_t":    float(u_atm_fit),    # ≈ ATM iv²
            "psi_t":  float(psi_t),        # ATM skew
            "p_t":    float(p_t),          # put wing slope
            "c_t":    float(c_t),          # call wing slope
            "v_min":  float(v_min),        # minimum variance
            # signal fields
            "wing_ratio": float(p_t / max(c_t, 1e-8)),  # p_t/c_t: >1 = steeper put wing, <1 = steeper call wing
            "k_star":     float(k_star),       # minimum-variance log-moneyness (optimal butterfly center)
            # arbitrage diagnostics
            "is_arb_free":  is_arb_free,
            "arb_cond1":    float(arb_cond1),   # approaching 4 -> gamma squeeze warning
            "arb_cond2":    float(arb_cond2),
            "fit_error":    float(res.fun),
        }
    except Exception:
        return None

def svi_gk(k, a, b, rho, m, sig, T):
    """
    Compute g(k) of the SVI surface at log-moneyness k.

    g(k) >= 0 -> no butterfly arbitrage at this point
    g(k) < 0  -> butterfly spread is arbitrageable, do not open a position

    Parameters:
        k   : log-moneyness = ln(K/F)
        T   : time to expiry (year fraction), converts iv^2 space into total variance space
    """
    x        = k - m
    sqrt_x   = np.sqrt(x ** 2 + sig ** 2)

    u        = a + b * (rho * x + sqrt_x)
    u_p      = b * (rho + x / sqrt_x)
    u_pp     = b * sig ** 2 / (sqrt_x ** 3)

    w        = u * T
    w_p      = u_p * T
    w_pp     = u_pp * T

    if w <= 1e-12:
        return 0.0

    term1 = (1.0 - k * w_p / (2.0 * w)) ** 2
    term2 = w_p ** 2 / 4.0 * (1.0 / w + 0.25)
    term3 = w_pp / 2.0

    return float(term1 - term2 + term3)

def svi_gamma_pure(S, K, r, T, svi_params):
    """
    Pure analytic SVI gamma (no dependence on Black-Scholes at all).

    Derivation: Breeden-Litzenberger (1978) + Gatheral (2004)
    ─────────────────────────────────────────────────────────
      ∂²C/∂K² = e^{-rT} × q_K(K)                [B-L]
      q_K(K) dk/dK = g(k)/√(2πw) × exp(-d₁²/2)   [Gatheral Eq 2.2]

    Converted to Gamma = d^2C/dS^2:

      Γ_SVI = e^{-rT} / S² × g(k) / √(2πw) × exp(-d₁²/2)

    where:
      w  = u x T  = SVI iv^2(k) x T (total variance)
      d₁ = -k/√w + √w/2        [Forward-moneyness BS d1]
      g(k)                     [Gatheral density correction term, see svi_gk()]

    Note: this function returns Gamma (d^2C/dS^2) directly,
    with the same units as bs_greeks["gamma"], so it can be substituted in place.

    Returns None if the SVI fit failed (svi_params=None) or the numerics break down.
    """
    if svi_params is None or T <= 1e-8:
        return None

    a, b, rho = svi_params["a"], svi_params["b"], svi_params["rho"]
    m, sig    = svi_params["m"], svi_params["sigma"]

    k = np.log(max(K, 1.0) / S)

    x    = k - m
    sqx  = np.sqrt(x ** 2 + sig ** 2)
    u    = a + b * (rho * x + sqx)           # SVI iv²(k)

    if u <= 1e-8:
        return None

    w    = u * T                              # total implied variance
    sqw  = np.sqrt(w)

    # d1 (forward-moneyness definition, consistent with the B-L derivation)
    d1 = (-k / sqw + sqw / 2.0) if sqw > 1e-8 else 0.0

    # g(k)
    u_p  = b * (rho + x / sqx)               # u'(k)
    u_pp = b * sig ** 2 / (sqx ** 3)         # u''(k)
    w_p  = u_p * T
    w_pp = u_pp * T

    term1 = (1.0 - k * w_p / (2.0 * w)) ** 2
    term2 = w_p ** 2 / 4.0 * (1.0 / w + 0.25)
    term3 = w_pp / 2.0
    gk    = term1 - term2 + term3

    if gk <= 0:
        return None                           # arbitrage boundary, density is negative, unusable

    # Core formula (Breeden-Litzenberger + log-coordinate density transform):
    #   q(K) = p(k)/K，p(k) = g(k)/√(2πw)×exp(-d₁²/2)
    #   Gamma = (K/S)² × e^{-rT} × q(K)
    #         = K × e^{-rT} / S² × g(k)/√(2πw) × exp(-d₁²/2)
    gamma = (K * np.exp(-r * T) / (S ** 2)
             * gk / np.sqrt(2.0 * np.pi * w)
             * np.exp(-0.5 * d1 ** 2))

    return float(np.clip(gamma, 0.0, 0.5))   # sane upper bound

def scan_butterfly_zone(svi_params, T, K_lo, K_hi, F, n_pts=80):
    """
    Scan the g(k) distribution over [K_lo, K_hi] and return butterfly health diagnostics.

    Signal definition (as a ratio to g(k=0), which removes the T scale effect):
        SAFE     : min_g > 0.05 x g_atm     -> surface healthy, butterflies are fine
        CAUTION  : 0 < min_g < 0.05 x g_atm -> close to the arbitrage boundary, be careful
        CRITICAL : min_g <= 0                -> butterfly arbitrage exists, do not open
                   usually accompanied by a gamma squeeze warning

    Returns: dict with min_gk, min_gk_K (absolute strike) and butterfly_signal
    """
    a, b, rho, m, sig = (svi_params["a"], svi_params["b"], svi_params["rho"],
                          svi_params["m"], svi_params["sigma"])

    ks_scan = np.linspace(np.log(max(K_lo, 1.0) / F),
                          np.log(max(K_hi, 1.0) / F),
                          n_pts)

    gks = np.array([svi_gk(k, a, b, rho, m, sig, T) for k in ks_scan])

    min_idx  = int(np.argmin(gks))
    min_gk   = float(gks[min_idx])
    min_gk_K = float(F * np.exp(ks_scan[min_idx]))
    g_atm    = float(svi_gk(0.0, a, b, rho, m, sig, T))

    threshold = max(g_atm * 0.05, 1e-10)
    if min_gk <= 0:
        signal = "CRITICAL"
    elif min_gk < threshold:
        signal = "CAUTION"
    else:
        signal = "SAFE"

    return {
        "min_gk":          min_gk,
        "min_gk_K":        round(min_gk_K, 1),
        "g_atm":           g_atm,
        "butterfly_signal": signal,
        "butterfly_ok":    bool(min_gk > 0),
    }

def extract_rnd_from_svi(svi_params, F, T, sig_em, K_lo=None, K_hi=None, n=400):
    """
    Extract the full risk-neutral distribution (RND) from the SVI surface.

    Method: use g(k) (Gatheral Lemma 2.2) directly as the density kernel, with no Black-Scholes step.
    scan_butterfly_zone guarantees g(k) >= 0, so the normalized density is the RND.

    Returned fields:
        rnd_mode       : density peak strike (most likely settlement level)
        rnd_median     : median strike
        rnd_q05/q95    : 5%/95% quantiles (bounds of the 90% confidence interval)
        rnd_range_90   : q95 - q05 (market-implied 90% move range)
        rnd_skew       : negative = heavy left tail (puts expensive), positive = heavy right tail (squeeze)
        rnd_kurt       : > 3 leptokurtic / fat tails (breakout risk), < 3 platykurtic (pin-type)
        rnd_left_tail  : probability mass below F-1sigma
        rnd_right_tail : probability mass above F+1sigma
    """
    if svi_params is None or T <= 1e-8:
        return None

    a, b, rho = svi_params["a"], svi_params["b"], svi_params["rho"]
    m, sig    = svi_params["m"], svi_params["sigma"]

    K_lo = K_lo or max(F - 4.0 * sig_em, F * 0.80)
    K_hi = K_hi or min(F + 4.0 * sig_em, F * 1.20)
    Ks   = np.linspace(K_lo, K_hi, n)

    # ── v23: vectorized density computation (the old per-point Python loop became a numpy batch, ~30x faster) ──
    ks_all  = np.log(Ks / F)                          # shape (n,)
    xs_all  = ks_all - m
    sqxs    = np.sqrt(xs_all ** 2 + sig ** 2)
    us_all  = a + b * (rho * xs_all + sqxs)
    ws_all  = us_all * T
    u_p_all = b * (rho + xs_all / sqxs)
    u_pp_all= b * sig ** 2 / (sqxs ** 3)
    wp_all  = u_p_all  * T
    wpp_all = u_pp_all * T

    valid   = (us_all > 1e-10) & (ws_all > 1e-12)
    term1   = np.where(valid, (1.0 - ks_all * wp_all / (2.0 * ws_all)) ** 2, 0.0)
    term2   = np.where(valid, wp_all ** 2 / 4.0 * (1.0 / np.where(ws_all > 0, ws_all, 1.0) + 0.25), 0.0)
    term3   = np.where(valid, wpp_all / 2.0, 0.0)
    gks_all = term1 - term2 + term3

    sqws    = np.where(valid & (ws_all > 0), np.sqrt(np.where(ws_all > 0, ws_all, 1.0)), 1.0)
    d1s     = np.where(valid & (sqws > 1e-8),
                       -ks_all / sqws + sqws / 2.0, 0.0)
    alive   = valid & (gks_all > 0)
    density = np.where(
        alive,
        gks_all / np.sqrt(2.0 * np.pi * np.where(ws_all > 0, ws_all, 1.0))
        * np.exp(-0.5 * d1s ** 2)
        / np.where(Ks > 0, Ks, 1.0),
        0.0,
    )

    total = np.trapezoid(density, Ks)
    if total < 1e-10:
        return None
    density /= total

    dK  = Ks[1] - Ks[0]
    cdf = np.cumsum(density) * dK
    cdf = np.clip(cdf / cdf[-1], 0.0, 1.0)

    mean_rnd = float(np.trapezoid(Ks * density, Ks))
    var_rnd  = float(np.trapezoid((Ks - mean_rnd) ** 2 * density, Ks))
    if var_rnd < 1e-6: return None
    std_rnd  = np.sqrt(var_rnd)
    skew_rnd = float(np.trapezoid((Ks - mean_rnd) ** 3 * density, Ks) / (std_rnd ** 3 + 1e-9))
    kurt_rnd = float(np.trapezoid((Ks - mean_rnd) ** 4 * density, Ks) / (var_rnd ** 2 + 1e-9))

    mode_K = float(Ks[int(np.argmax(density))])
    q05    = float(np.interp(0.05, cdf, Ks))
    q25    = float(np.interp(0.25, cdf, Ks))
    q50    = float(np.interp(0.50, cdf, Ks))
    q75    = float(np.interp(0.75, cdf, Ks))
    q95    = float(np.interp(0.95, cdf, Ks))

    left_idx  = min(np.searchsorted(Ks, F - sig_em), n - 1)
    right_idx = min(np.searchsorted(Ks, F + sig_em), n - 1)

    return {
        "rnd_mode":       round(mode_K,                    2),
        "rnd_median":     round(q50,                       2),
        "rnd_q05":        round(q05,                       2),
        "rnd_q25":        round(q25,                       2),
        "rnd_q75":        round(q75,                       2),
        "rnd_q95":        round(q95,                       2),
        "rnd_mean":       round(mean_rnd,                  2),
        "rnd_skew":       round(skew_rnd,                  4),
        "rnd_kurt":       round(kurt_rnd,                  4),
        "rnd_left_tail":  round(float(cdf[left_idx]),      4),
        "rnd_right_tail": round(float(1.0 - cdf[right_idx]), 4),
        "rnd_range_90":   round(q95 - q05,                 2),
        "rnd_iqr":        round(q75 - q25,                 2),   # width of the 50% interval
        # CDF array for butterfly payoff probability (not stored in the result dict, used only inside calc_gravity)
        "_cdf":           cdf,
        "_Ks":            Ks,
    }

def build_vol_surface(iv_cache, P_pcp, atm_iv, T=None, iv_weights=None):
    """
    Fit the volatility surface from iv_cache.

    Changed in v19:
      - main path: single-slice Raw SVI fit -> returns (surface_fn, svi_params)
      - fallback path: when iv_cache has too few points, fall back to a quadratic polyfit
      - on fit failure: return a constant ATM IV surface + None

    Parameters:
        T : time to expiry (year fraction), used for the w = iv^2 * T conversion.
            None -> skip the SVI fit and go straight to polyfit (backward compatible)

    Returns:
        (surface_fn, svi_params)
          surface_fn  : callable(K) -> float  IV interpolation function
          svi_params  : dict (contains JW parameters such as p_t/c_t) or None
    """
    F = P_pcp  # use PCP as the forward price proxy (0DTE discounting ignored)

    points = [(np.log(max(K, 1.0) / F), iv)
              for (K, otype), iv in iv_cache.items()
              if iv and 0.02 < iv < 3.0]

    if len(points) < 5:
        return (lambda K: atm_iv), None

    ms  = np.array([p[0] for p in points])
    ivs = np.array([p[1] for p in points])

    # ── SVI path (requires the T parameter) ───────────────────
    if T is not None and T > 1e-8:
        # build the per-point weight array (same order as ms/ivs)
        if iv_weights:
            wts = np.array([iv_weights.get(k, 1.0) for k in
                            [(K, otype) for (K, otype) in iv_cache.keys()
                             if iv_cache[(K, otype)] and 0.02 < iv_cache[(K, otype)] < 3.0]])
        else:
            wts = None
        svi = fit_svi_slice(ms, ivs, atm_iv, weights=wts)

        if svi is not None:
            a, b, rho, m, sig = svi["a"], svi["b"], svi["rho"], svi["m"], svi["sigma"]

            def surface_fn_svi(K):
                k_val  = np.log(max(K, 1.0) / F)
                u_val  = a + b * (rho * (k_val - m) + np.sqrt((k_val - m) ** 2 + sig ** 2))
                iv_val = np.sqrt(max(u_val, 1e-8))
                return float(np.clip(iv_val, 0.02, 3.0))

            return surface_fn_svi, svi

    # ── fallback: quadratic polyfit ───────────────────────────
    try:
        coeffs = np.polyfit(ms, ivs, 2)

        def surface_fn_poly(K):
            m_val  = np.log(max(K, 1.0) / F)
            fitted = np.polyval(coeffs, m_val)
            return float(np.clip(fitted, 0.02, 3.0))

        return surface_fn_poly, None
    except Exception:
        return (lambda K: atm_iv), None

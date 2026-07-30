"""The core gravity computation: anchor estimation, blending, and confidence."""
import numpy as np

from .config import (
    BASE_IMPACT,
    LOCK_MIN,
    OI_MIN,
    R,
    SKEW_BASELINE,
    SQUEEZE_COOLDOWN_MIN,
    SQUEEZE_DISABLE_T_MIN,
    SQUEEZE_HIST_CAP,
    SQUEEZE_MIN_MAG,
    SQUEEZE_THRESHOLD,
)
from .greeks import bs_greeks, calc_iv, poisson_pin_prob
from .structure import (
    _compute_mm_delta_zero,
    _compute_quote_magnet,
    _wall_defensibility,
    classify_market_regime,
    detect_oi_structure,
)
from .surface import (
    build_vol_surface,
    extract_rnd_from_svi,
    scan_butterfly_zone,
    svi_gamma_pure,
    svi_gk,
)

def calc_gravity(records, spot, t_minutes, last_stable=None,
                 agg_flow: float = 0.0,
                 volume_by_strike: dict = None,
                 aggr_volume_by_strike: dict = None,  # v21 Fix5: aggressive buy/sell volume
                 book=None,                            # v26: used for the quote stability magnet
                 spread_cost: float = 0.0):            # v26: what the aggressor actually paid
    """
    Core gravity computation.

    v26 upgrade (close prediction rebuilt around MM liquidity principles):
      - added P_mm_eq (zero of net dealer delta)
      - added wall_defensibility (assessment of a wall's defensive capacity)
      - added P_quote_magnet (late-session quote stability magnet)
      - added intraday GEX drift (folds today's aggressive flow back into GEX)
      - added vega-weighted total depth (replaces the raw contract count)
      - added realized intraday vol (a VRP proxy replacing the iv_momentum placeholder)
      - rewrote close_pred as an MM equilibrium formula

    v13 changes:
      1. analytic Vanna replaces the VOL_CRUSH finite difference
         vanna_hedge_flow += oi × Vanna × d_sigma × phi
         where d_sigma = skew_excess (a proxy for the day's vol change)
      2. added vomma_flow accumulation: oi x Vomma x |d_sigma| x 0.1
         converted into vomma_offset and added to net_offset
      3. build vol_surface after filling iv_cache; interpolate the surface when OTM IV is missing
      4. P_pin and net_gex_val now use liquidity-weighted GEX
      5. detect_oi_structure classifies market structure and dynamically adjusts the pin_pull / gex_pull weights

    Added in v14 (agg_flow parameter):
      6. SQUEEZE_BREAKOUT detection:
           squeeze_multiplier = agg_flow(2min) / total_book_depth
           when |multiplier| > SQUEEZE_THRESHOLD and net_gex_val < 0:
             - ignore the static P_energy anchor and price on pure momentum
             - skip historical smoothing so the old anchor cannot pull it back
             - override oi_structure with "SQUEEZE_BREAKOUT"
    """
    S = spot
    T = max(t_minutes, 15) / (365 * 24 * 60)

    if t_minutes < LOCK_MIN and last_stable:
        return {**last_stable, "t_min": round(t_minutes, 1), "locked": True}
    if not records:
        return None

    by_strike = {}
    for rec in records:
        K = rec["strike"]
        if K not in by_strike: by_strike[K] = {}
        by_strike[K][rec["otype"]] = rec

    # ── PCP ──────────────────────────────────────────────────
    pcp_results = []
    for K, pair in by_strike.items():
        if "C" not in pair or "P" not in pair: continue
        c, p = pair["C"], pair["P"]
        if c["mid"] <= 0 or p["mid"] <= 0: continue
        if c["spread"] > S * 0.02 or p["spread"] > S * 0.02: continue
        liq = min(
            c["depth"] / c["spread"] if c["spread"] > 0 else 0,
            p["depth"] / p["spread"] if p["spread"] > 0 else 0,
        )
        if liq <= 0: continue
        oi_w   = 1.0 + np.log1p(max(c["oi"], p["oi"]) / 1000) if max(c["oi"], p["oi"]) > OI_MIN else 1.0
        S_impl = c["mid"] - p["mid"] + K * np.exp(-R * T)
        dist_w = np.exp(-0.5 * ((K - S) / (S * 0.02)) ** 2)
        pcp_results.append({"K": K, "S_implied": S_impl,
                             "weight": liq * oi_w * dist_w,
                             "oi_c": c["oi"], "oi_p": p["oi"]})

    if not pcp_results: return None
    total_w = sum(r["weight"] for r in pcp_results)
    if total_w <= 0: return None
    P_pcp = sum(r["S_implied"] * r["weight"] for r in pcp_results) / total_w

    # ── ATM IV ───────────────────────────────────────────────
    atm_K    = min(by_strike.keys(), key=lambda k: abs(k - P_pcp))
    atm_pair = by_strike.get(atm_K, {})
    iv_c_atm = calc_iv(atm_pair["C"]["mid"], P_pcp, atm_K, R, T, "C") if "C" in atm_pair else None
    iv_p_atm = calc_iv(atm_pair["P"]["mid"], P_pcp, atm_K, R, T, "P") if "P" in atm_pair else None
    atm_iv   = ((iv_c_atm + iv_p_atm) / 2 if iv_c_atm and iv_p_atm
                else iv_c_atm or iv_p_atm or 0.15)

    if atm_iv is None or atm_iv <= 0:
        atm_iv = 0.15
    atm_iv       = float(np.clip(atm_iv, 0.03, 2.0))
    sig_em       = P_pcp * atm_iv * np.sqrt(T)
    _atm_iv_hint = atm_iv

    SIGMA_BOUNDARY = 1.5
    K_lo = P_pcp - SIGMA_BOUNDARY * sig_em
    K_hi = P_pcp + SIGMA_BOUNDARY * sig_em

    # ── 25Δ Skew ─────────────────────────────────────────────
    iv_cache_pre = {}
    iv_weights   = {}   # v21: liquidity weights, passed into fit_svi_slice
    call_25d_ivs, put_25d_ivs = [], []
    for K, pair in by_strike.items():
        for otype, rec in pair.items():
            if rec["mid"] <= 0: continue
            # v21: drop invalid bid/ask and excessively wide quotes (junk quotes skew the SVI fit)
            bid_v = rec.get("bid", 0.0) or 0.0
            ask_v = rec.get("ask", 0.0) or 0.0
            if bid_v <= 0 or ask_v <= 0 or ask_v <= bid_v:
                continue
            spread_pct = (ask_v - bid_v) / max(rec["mid"], 1e-6)
            if spread_pct > 0.25:     # spread wider than 25% of mid -> quote too wide, skip
                continue
            depth_v = rec.get("depth", 0.0) or 0.0
            if depth_v <= 0:
                continue
            iv = calc_iv(rec["mid"], P_pcp, K, R, T, otype, atm_iv_hint=_atm_iv_hint)
            if not iv: continue
            iv_cache_pre[(K, otype)] = iv
            # liquidity weight = depth / spread_dollar (tighter and deeper -> higher weight)
            spread_dollar = max(ask_v - bid_v, 0.01)
            iv_weights[(K, otype)] = float(np.clip(depth_v / spread_dollar, 0.01, 100.0))
            delta_abs = abs(bs_greeks(P_pcp, K, R, T, iv, otype)["delta"])
            if 0.20 <= delta_abs <= 0.30:
                (call_25d_ivs if otype == "C" else put_25d_ivs).append(iv)

    iv_call_25d   = float(np.mean(call_25d_ivs)) if call_25d_ivs else None
    iv_put_25d    = float(np.mean(put_25d_ivs))  if put_25d_ivs  else None
    skew_raw      = (iv_put_25d - iv_call_25d) if (iv_call_25d and iv_put_25d) else None
    skew_excess   = (skew_raw - SKEW_BASELINE)  if skew_raw is not None else None
    skew_signal   = "neutral"
    skew_bias_pct = 0.0
    if skew_excess is not None:
        if skew_excess < -0.02:
            skew_signal   = "bullish"
            skew_bias_pct = min(abs(skew_excess) / 0.05, 0.3)
        elif skew_excess > 0.02:
            skew_signal   = "bearish"
            skew_bias_pct = -min(abs(skew_excess) / 0.05, 0.3)

    # ── v13/v19: build the volatility surface (upgraded to SVI in v19) ──
    vol_surface, svi_params = build_vol_surface(iv_cache_pre, P_pcp, atm_iv, T,
                                                 iv_weights=iv_weights)
    vol_surface_pts = len(iv_cache_pre)

    # ── v20: Kalman filtering of SVI parameters (replaces the v19-fix3 EMA) ──
    #
    #   Scalar Kalman filter (each parameter independently):
    #     state equation:       theta_t = theta_{t-1} + w_t   w_t ~ N(0, Q)  process noise
    #     observation equation: z_t     = theta_t     + v_t   v_t ~ N(0, R)  measurement noise
    #
    #   The physical meaning of each parameter sets its Q/R ratio:
    #     a, b, sigma: slow-moving SVI shape variables, small Q (they do not swing tick to tick)
    #     rho: skew, drifts at medium speed (macro sentiment shifts)
    #     m: smile center, can move fast (forward price jumps), so Q is larger
    #
    #   Q/R = upper bound on the Kalman gain:
    #     large Q/R -> the filter trusts new observations (alpha -> 1, equivalent to no smoothing)
    #     small Q/R -> the filter trusts history (alpha -> 0, equivalent to a strong EMA)
    #
    #   Steady-state gain approximation: K_ss ~= (-R + sqrt(R^2+4QR)) / (2Q)  ->  alpha_eff = Q/(Q+P_-)
    #   Implementation: maintain P (posterior variance estimate) directly, updated once per round

    svi_raw_keys = ("a", "b", "rho", "m", "sigma")   # v20 fix: restores the definition dropped when the Kalman filter replaced the EMA

    SVI_KF_CONFIG = {
        # key: (Q=process variance, R=measurement variance)
        "a":     (1e-8, 5e-7),   # intercept: extremely slow
        "b":     (5e-7, 2e-5),   # curvature: slow
        "rho":   (5e-6, 8e-6),   # skew: medium (Q raised from 2e-6 to 5e-6 for faster response to late-session skew flips)
        "m":     (5e-5, 2e-4),   # center: fast (forward jumps)
        "sigma": (1e-7, 5e-7),   # width: extremely slow
    }

    if svi_params is not None:
        prev_svi_kf = last_stable.get("svi_kf_state") if last_stable else None

        if prev_svi_kf is not None:
            smoothed = dict(svi_params)
            kf_state_out = {}
            for key in svi_raw_keys:
                Q, R_obs = SVI_KF_CONFIG[key]
                # previous posterior: (x_prev, P_prev)
                x_prev, P_prev = prev_svi_kf.get(key, (svi_params[key], R_obs))
                # predict step: P_pred = P_prev + Q
                P_pred = P_prev + Q
                # update step: K = P_pred/(P_pred+R)
                K_gain = P_pred / (P_pred + R_obs)
                x_new  = x_prev + K_gain * (svi_params[key] - x_prev)
                P_new  = (1.0 - K_gain) * P_pred
                smoothed[key] = float(x_new)
                kf_state_out[key] = (float(x_new), float(P_new))
            # rebuild the JW quantities and surface_fn from the Kalman-smoothed parameters
            a_s, b_s, rho_s, m_s, sig_s = [smoothed[k] for k in svi_raw_keys]
            dm_s    = np.sqrt(m_s ** 2 + sig_s ** 2)
            u_atm_s = a_s + b_s * (rho_s * (-m_s) + dm_s)
            if u_atm_s > 1e-8:
                smoothed["v_t"]   = float(u_atm_s)
                smoothed["psi_t"] = float(b_s / 2.0 * (rho_s - m_s / dm_s) if dm_s > 1e-8 else 0.0)
                smoothed["p_t"]   = float(b_s * (1.0 - rho_s))
                smoothed["c_t"]   = float(b_s * (1.0 + rho_s))
                smoothed["wing_ratio"] = float(smoothed["p_t"] / max(smoothed["c_t"], 1e-8))
                _rho2c = float(np.clip(1.0 - rho_s ** 2, 1e-6, 1.0))
                smoothed["k_star"] = float(m_s - rho_s * sig_s / np.sqrt(_rho2c))
                F_svi = P_pcp
                def _make_surface_smooth(a_, b_, rho_, m_, sig_, F_):
                    def _fn(K_):
                        kv  = np.log(max(K_, 1.0) / F_)
                        uv  = a_ + b_ * (rho_ * (kv - m_) + np.sqrt((kv - m_) ** 2 + sig_ ** 2))
                        return float(np.clip(np.sqrt(max(uv, 1e-8)), 0.02, 3.0))
                    return _fn
                vol_surface = _make_surface_smooth(a_s, b_s, rho_s, m_s, sig_s, F_svi)
                svi_params  = smoothed
        else:
            # first round: use the initial observation as the posterior, P_prev = R (fully trust the observation)
            kf_state_out = {k: (svi_params[k], SVI_KF_CONFIG[k][1]) for k in svi_raw_keys}

        svi_params_smooth_out = {k: svi_params[k] for k in svi_raw_keys}
    else:
        kf_state_out       = None
        svi_params_smooth_out = None

    # ── v19: butterfly health scan (relies on the analytic SVI g(k) derivatives) ──
    butterfly_zone = None
    if svi_params is not None:
        butterfly_zone = scan_butterfly_zone(
            svi_params, T, K_lo, K_hi, F=P_pcp, n_pts=80
        )

    # ── v23: SVI numerical health check (degrade when g_atm explodes or arbitrage is deeply violated) ──
    # Symptom: on an extreme-IV open (IV>40%) or with sparse quotes, g_atm>10 and the SVI surface is distorted.
    # svi_gamma_pure then contaminates GEX / P_energy, so we must fall back to Black-Scholes.
    _svi_degenerate = False
    if butterfly_zone is not None:
        _g_atm_val = butterfly_zone.get("g_atm", 0.0) or 0.0
        _min_gk_val = butterfly_zone.get("min_gk", 0.0) or 0.0
        if _g_atm_val > 10.0 or _min_gk_val < -1.0:
            _svi_degenerate = True
    if _svi_degenerate:
        _use_svi = False   # abandon SVI Greeks entirely this round and revert to pure BS
        print(f"  [v23!] SVI numerical blow-up (g_atm={_g_atm_val:.1f} min_g={_min_gk_val:.2f}), degrading to BS Greeks")

    # v27 Fix-4: when the morning SVI fit is pathological, use a flat fallback for vol_surface too
    # Stop using the surface generated from the SVI parameters (it contaminates the P_mm_eq delta computation);
    # use the median ATM IV as a constant surface instead (loses skew information but avoids directional bias)
    # Note: this uses iv_cache_pre (the raw market IV built around line 1804),
    # because the downstream iv_cache has not been filled yet
    _early_svi_fallback = bool(_svi_degenerate and t_minutes > 360)
    if _early_svi_fallback:
        _iv_vals = [iv for iv in iv_cache_pre.values() if iv and 0.05 < iv < 1.5]
        _atm_iv_const = float(np.median(_iv_vals)) if _iv_vals else 0.20
        _atm_iv_const = max(0.08, min(_atm_iv_const, 0.80))   # clip
        def _flat_vol_surface(K, _const=_atm_iv_const):
            return _const
        vol_surface = _flat_vol_surface
        print(f"  [v27 Fix-4] pathological morning SVI -> vol_surface falls back to flat IV={_atm_iv_const:.1%}")

    # ── v21: full RND extraction (direct g(k) integration, the full distribution output suggested by the docs)
    rnd = None
    _rnd_cdf_arr = None   # internal use only, never enters the result dict
    _rnd_Ks_arr  = None
    if svi_params is not None:
        rnd = extract_rnd_from_svi(svi_params, F=P_pcp, T=T, sig_em=sig_em)
        if rnd is not None:
            _rnd_cdf_arr = rnd.pop("_cdf", None)   # pop it out so it does not pollute the result dict
            _rnd_Ks_arr  = rnd.pop("_Ks",  None)

    def _bfly_prob(K_center: float, half_w: float) -> float:
        """Compute the butterfly payoff probability P(close in [K-W, K+W]) from the RND CDF."""
        if _rnd_cdf_arr is None or _rnd_Ks_arr is None:
            return 0.0
        p_hi = float(np.interp(K_center + half_w, _rnd_Ks_arr, _rnd_cdf_arr))
        p_lo = float(np.interp(K_center - half_w, _rnd_Ks_arr, _rnd_cdf_arr))
        return float(np.clip(p_hi - p_lo, 0.0, 1.0))

    _raw_alpha = 1.0 - np.sqrt(max(t_minutes, 0) / 390.0)
    alpha      = float(np.clip(_raw_alpha, 0.15, 1.0))
    T_frac     = max(t_minutes, 1) / 390.0

    # ── core loop, full v13 / v19 SVI replacement ─────────────
    #
    #   Notes on the v19 SVI replacement
    #   ─────────────────
    #   old: iv_cache_pre (raw market IV) -> bs_greeks -> Gamma (carries quote noise)
    #   new: vol_surface(K) (SVI EMA-smoothed IV) -> bs_greeks -> Gamma x g(k) x (K/S) x exp(-rT)
    #
    #   Source of the analytic gamma correction (Gatheral 2004, Breeden-Litzenberger):
    #     d^2C/dK^2 = exp(-rT) x q_K(K)          [risk-neutral density]
    #     q_K(K)    = g(k) x q_K^BS(K, sigma_SVI) [smile curvature correction]
    #   Converted into S-space:
    #     Gamma_SVI = g(k) × (K/S) × exp(-rT) × Gamma_BS(σ_SVI)
    #
    #   Physical meaning:
    #     g(k) < 1 (typically OTM): the smile spread the density outward, true gamma is below the BS estimate
    #     g(k) > 1 (extreme skew): the density concentrates, true gamma exceeds the BS estimate
    #     g(k) -> 0: near the arbitrage boundary the density collapses - a gamma squeeze precursor
    #
    #   Degradation path: if SVI is not fitted (morning / too few points) -> original calc_iv path (no g(k) correction)
    #
    #   iv_cache_pre is kept because raw market signals such as 25-delta skew still use the raw IV

    has_real_oi      = any(r["oi"] > OI_MIN for r in records)
    iv_cache         = {}
    total_oi         = max(sum(r["oi"] for r in records if r["oi"] > OI_MIN), 1.0)

    # ── v25: put/call OI statistics (normalized across days, independent of specific strikes) ──
    # Feeds the struct_bearish / struct_bullish coefficients, replacing manual spread-structure identification
    put_oi_total  = sum(r["oi"] for r in records if r["otype"] == "P" and r["oi"] > OI_MIN)
    call_oi_total = sum(r["oi"] for r in records if r["otype"] == "C" and r["oi"] > OI_MIN)
    pc_oi_ratio   = put_oi_total / max(call_oi_total, 1.0)
    # Directional shift of the OI center of mass: negative = put-side OI x distance exceeds the call side (structural bearish pressure)
    oi_gravity_skew = sum(
        r["oi"] * (r["strike"] - S) * (1 if r["otype"] == "C" else -1)
        for r in records if r["oi"] > OI_MIN
    )

    gex_by_strike    = {}
    local_gex_by_K   = {}
    liq_gex_by_K     = {}
    charm_net_delta  = 0.0
    vanna_hedge_flow = 0.0
    vomma_flow       = 0.0
    gamma_cache      = {}   # K,otype -> Gamma (after the SVI correction), reused by the P_energy Gamma^2 weights

    svi_greeks_count = 0    # diagnostic: number of strikes where the SVI g(k) correction applied successfully

    # Unpack the SVI parameters (prefetched outside the loop to avoid dict lookups on the hot path)
    # v31-fix: the "AND not _svi_degenerate" is required. Without it, on a pathological day (g_atm blow-up)
    #   this would flip the _use_svi=False set around line 2011 back to True, svi_gamma_pure would still
    #   compute Gamma from the pathological parameters, and the whole GEX/P_pin/P_mm chain would be
    #   contaminated (_early_svi_fallback only swaps the IV in vol_surface and cannot block the gamma path).
    if svi_params is not None and not _svi_degenerate:
        _svi_a, _svi_b   = svi_params["a"], svi_params["b"]
        _svi_rho, _svi_m = svi_params["rho"], svi_params["m"]
        _svi_sig         = svi_params["sigma"]
        _use_svi         = True
    else:
        _use_svi = False

    d_sigma = float(np.clip(skew_excess, -0.15, 0.15)) if skew_excess is not None else 0.0

    for r in records:
        K     = r["strike"]
        otype = r["otype"]
        oi    = r["oi"] if r["oi"] > OI_MIN else (0 if has_real_oi else 1.0)
        if oi <= 0: continue

        cache_key = (K, otype)
        k_val     = np.log(max(K, 1.0) / P_pcp)   # log-moneyness (required by the SVI correction)

        # ── IV source: SVI first, market IV as fallback ──────
        if _use_svi:
            iv = vol_surface(K)               # SVI EMA-smoothed IV (main path)
            if iv is None or iv < 0.01:
                iv = iv_cache_pre.get(cache_key)  # SVI anomaly -> fall back to market IV
        else:
            # SVI not fitted: keep the original calc_iv path
            iv = iv_cache_pre.get(cache_key)
            if iv is None:
                iv = calc_iv(r["mid"], P_pcp, K, R, T, otype, atm_iv_hint=_atm_iv_hint)
            if iv is None:
                iv = vol_surface(K)           # constant atm_iv backstop

        if not iv:
            continue
        iv_cache[cache_key] = iv

        # ── BS Greeks (base layer; feeding SVI IV in smooths Vanna/Vomma/Charm)
        g_bs     = bs_greeks(P_pcp, K, R, T, iv, otype)
        phi_full = +1 if otype == "C" else -1

        # ── Priority 2 (v20): pure analytic SVI gamma (BS differencing fully retired) ──
        #
        #   Priority chain:
        #     (1) svi_gamma_pure()  - pure Breeden-Litzenberger, zero BS dependency
        #     (2) g(k) x (K/S) x e^{-rT} x Gamma_BS  - hybrid correction (the v19 approach)
        #     (3) g_bs["gamma"]  - raw BS (only when SVI is unavailable)
        #
        #   (1) fails when g(k) <= 0 (arbitrage boundary) or SVI is not fitted
        if _use_svi:
            gamma_pure = svi_gamma_pure(P_pcp, K, R, T, svi_params)
            if gamma_pure is not None and gamma_pure > 0:
                # (1) pure analytic path
                gamma_final = gamma_pure
                svi_greeks_count += 1
            else:
                # (2) v26 correction: g(k) <= 0 signals density collapse (arbitrage boundary)
                #    and must not be clipped away. Fall straight back to BS gamma to keep the signal clean.
                #    The hybrid correction is only used when g(k) > 0 but svi_gamma_pure fails numerically.
                _gk = svi_gk(k_val, _svi_a, _svi_b, _svi_rho, _svi_m, _svi_sig, T)
                if _gk > 0:
                    _gk_safe   = float(min(_gk, 5.0))
                    _kS_factor = float(np.clip(K / P_pcp * np.exp(-R * T), 0.5, 2.0))
                    gamma_final = g_bs["gamma"] * _gk_safe * _kS_factor
                else:
                    # g(k) <= 0: arbitrage boundary -> BS backstop (keeps the signal clean)
                    gamma_final = g_bs["gamma"]
        else:
            gamma_final = g_bs["gamma"]             # (3) pure BS backstop

        gamma_cache[cache_key] = gamma_final
        # Build the corrected Greeks dict (Vanna/Vomma/Charm keep their BS values, only Gamma is replaced)
        g = {**g_bs, "gamma": gamma_final}

        # ── Priority 1 (v20): post-breakout gamma acceleration factor ──
        #
        #   Dealer gamma hedging behaves physically differently on each side of a wall:
        #
        #   OTM call (spot < K): the dealer is long the call and sells underlying as spot rises
        #     -> negative feedback / mean reversion. phi_full = +1 already expresses this as GEX resistance.
        #
        #   ITM call (spot > K, post-breakout): the dealer is forced to chase delta (growing short delta)
        #     -> positive feedback / gamma squeeze. The GEX contribution flips from resistance to acceleration.
        #     Acceleration factor > 1: the deeper the breakout, the heavier the dealer chase (smaller K/S = deeper ITM)
        #
        #   Symmetric logic:
        #     ITM put (spot < K): the dealer is forced to chase sells -> downside acceleration
        #     OTM put (spot > K): support / mean reversion
        #
        #   Acceleration factor design: clip(S/K, 1.0, 1.5) - near the wall ~= 1, deep breakout -> 1.5
        #   Only activated on a valid breakout (|spot - K| > 0.5pt) to avoid tick-level jitter
        _itm_call = (otype == "C" and S > K + 0.5)
        _itm_put  = (otype == "P" and S < K - 0.5)
        if _itm_call:
            # spot/K > 1 -> acceleration factor (max 1.5x)
            _breakout_accel = float(np.clip(S / K, 1.0, 1.5))
        elif _itm_put:
            # K/spot > 1 -> put-side acceleration (direction stays negative via phi_full=-1)
            _breakout_accel = float(np.clip(K / S, 1.0, 1.5))
        else:
            _breakout_accel = 1.0

        gex_by_strike[K] = gex_by_strike.get(K, 0) + oi * g["gamma"] * phi_full * _breakout_accel

        if K_lo <= K <= K_hi:
            local_gex_by_K[K] = local_gex_by_K.get(K, 0) + oi * g["gamma"] * phi_full * _breakout_accel

            liq_score = float(np.clip(r["liquidity"] / 500.0, 0.2, 1.0))
            liq_gex_by_K[K] = (liq_gex_by_K.get(K, 0)
                                + oi * g["gamma"] * phi_full * liq_score * _breakout_accel)

            charm_net_delta  += -oi * g["charm"]
            vanna_hedge_flow += oi * g["vanna"] * d_sigma * phi_full
            vomma_flow       += oi * g["vomma"] * abs(d_sigma) * 0.1

    # ── v26: Intraday GEX drift ─────────────────────────────────
    #
    #   Opening OI is yesterday's news; for 0DTE the gamma created today often exceeds the opening OI by the afternoon.
    #   Folding aggr_volume_by_strike back into gex_by_strike / liq_gex_by_K
    #   lets the structure classification evolve dynamically instead of being frozen at the open.
    #
    #   Logic:
    #     aggressive buying  -> the dealer is forced short that contract -> GEX at that strike falls
    #     aggressive selling -> the dealer moves long -> GEX rises
    #   time_factor: the closer to the close, the larger the share of gamma created today (almost nil in the morning)
    #
    #   intraday_flow_by_strike is simultaneously consumed by _compute_mm_delta_zero
    intraday_flow_by_strike = {}   # (K, otype) → net_aggr_volume
    INTRADAY_W = float(np.clip(1.0 - t_minutes / 390.0, 0.0, 0.7))

    if aggr_volume_by_strike and INTRADAY_W > 0.05:
        for K_drift, vol in aggr_volume_by_strike.items():
            net_C = vol.get("C_buy",  0) - vol.get("C_sell", 0)
            net_P = vol.get("P_buy",  0) - vol.get("P_sell", 0)
            intraday_flow_by_strike[(K_drift, "C")] = net_C
            intraday_flow_by_strike[(K_drift, "P")] = net_P

            # Get gamma: prefer the cache (already SVI-corrected), otherwise skip
            g_C = gamma_cache.get((K_drift, "C"))
            g_P = gamma_cache.get((K_drift, "P"))
            g_K = g_C if g_C is not None else g_P
            if g_K is None or g_K <= 0:
                continue

            # The dealer is forced short when the aggressor buys -> negative gamma contribution
            # phi_full: C=+1, P=-1 (consistent with the GEX accumulation in the main loop)
            drift_K = -(net_C * (+1) + net_P * (-1)) * g_K * INTRADAY_W

            gex_by_strike[K_drift] = gex_by_strike.get(K_drift, 0) + drift_K
            if K_lo <= K_drift <= K_hi:
                local_gex_by_K[K_drift] = local_gex_by_K.get(K_drift, 0) + drift_K
                liq_gex_by_K[K_drift]   = liq_gex_by_K.get(K_drift,   0) + drift_K

    # ── P_gex_flip ───────────────────────────────────────────
    P_gex_flip = P_pcp
    if gex_by_strike:
        gex_ks   = sorted(gex_by_strike.keys())
        gex_vals = [gex_by_strike[k] for k in gex_ks]
        gex_cum  = np.cumsum(gex_vals)
        changes  = np.where(np.diff(np.sign(gex_cum)))[0]
        if len(changes) > 0:
            idx    = changes[np.argmin(abs(np.array(gex_ks)[changes] - P_pcp))]
            K0, K1 = gex_ks[idx], gex_ks[idx + 1]
            F0, F1 = gex_cum[idx], gex_cum[idx + 1]
            P_gex_flip = K0 + (K1 - K0) * (-F0) / (F1 - F0) if F1 != F0 else (K0 + K1) / 2

    # ── P_pin and net_gex_val (liquidity-weighted GEX) ───────
    if liq_gex_by_K:
        net_gex_val = sum(liq_gex_by_K.values())
        P_pin       = max(liq_gex_by_K, key=lambda k: abs(liq_gex_by_K[k]))
    elif local_gex_by_K:
        net_gex_val = sum(local_gex_by_K.values())
        P_pin       = max(local_gex_by_K, key=lambda k: abs(local_gex_by_K[k]))
    else:
        net_gex_val    = 0.0
        strikes_sorted = sorted(by_strike.keys(), key=lambda k: abs(k - P_pcp))
        P_pin          = strikes_sorted[0] if strikes_sorted else P_pcp
    net_gex_sign = "positive" if net_gex_val >= 0 else "negative"

    # ── P_energy ─────────────────────────────────────────────
    # v19-fix: switched to OI x Gamma^2 weighting (dealer delta-hedging urgency) instead of the old
    #   OI x IV x (iv_ratio^2), which effectively searched for the highest-IV strike rather than
    #   the strike carrying the most gamma risk.
    #
    #   Why Gamma^2?
    #   Dealer hedging cost scales with Gamma x dSpot^2, so risk accumulates quadratically.
    #   OI x Gamma captures total position size; multiplying by Gamma again amplifies the core risk nodes,
    #   letting P_energy converge on the true pain point for large option holders rather than an IV singularity.
    E_lo = P_pcp - 2.0 * sig_em
    E_hi = P_pcp + 2.0 * sig_em
    energy_candidates = {}
    for r_obj in records:
        K_e   = r_obj["strike"]
        otype_e = r_obj["otype"]
        if not (E_lo <= K_e <= E_hi):
            continue
        oi_e = r_obj["oi"] if r_obj["oi"] > OI_MIN else (0 if has_real_oi else 1.0)
        if oi_e <= 0:
            continue
        gamma_e = gamma_cache.get((K_e, otype_e))
        if gamma_e is None:
            # If gamma_cache misses (deep OTM was filtered out), try recomputing
            iv_e = iv_cache.get((K_e, otype_e))
            if not iv_e:
                continue
            gamma_e = bs_greeks(P_pcp, K_e, R, T, iv_e, otype_e)["gamma"]
        # OI x Gamma^2: amplifies weight at the gamma peak and ignores low-gamma deep-OTM contracts
        energy_candidates[K_e] = (energy_candidates.get(K_e, 0)
                                   + oi_e * (gamma_e ** 2))

    if energy_candidates:
        # v23: top-5 nodes + distance filter (within 5pt counts as the same OI cluster and is merged at its weighted center)
        all_nodes = sorted(energy_candidates.items(), key=lambda x: x[1], reverse=True)[:5]
        merged_nodes: list = []
        for K_node, w_node in all_nodes:
            merged = False
            for idx_m, (Km, wm) in enumerate(merged_nodes):
                if abs(K_node - Km) <= 5.0:
                    # Merge into the heavier node (update its center in place to the weighted mean)
                    new_K = (Km * wm + K_node * w_node) / (wm + w_node)
                    merged_nodes[idx_m] = (new_K, wm + w_node)
                    merged = True
                    break
            if not merged:
                merged_nodes.append((K_node, w_node))
        merged_nodes.sort(key=lambda x: x[1], reverse=True)
        top_nodes      = merged_nodes[:3]   # keep at most the top 3 after merging
        energy_strikes = [x[0] for x in top_nodes]
        energy_weights = [x[1] for x in top_nodes]
        P_energy       = sum(k * w for k, w in top_nodes) / sum(energy_weights)
    else:
        P_energy       = P_pcp
        energy_strikes = []
        energy_weights = []

    # ── v6: slow EMA smoothing of the energy well (Energy Smoothing) ──
    #
    #   Motivation (5/11 case): when spot hugged the 7420 / 7425 strikes, instantaneous gamma exploded and
    #   P_energy jumped from 7410 to 7430 within a single round -> close_pred jumped 20pt with it.
    #   The algorithm amplified this gamma noise as a "real signal" and chased the move unsuccessfully.
    #
    #   Approach: smooth P_energy with a slow EMA (alpha=0.30); allow a single large drift only when the new
    #   P_energy_raw stays in the same strike bucket (5pt tolerance) for >= 3 consecutive rounds.
    #   Unsettled: output = EMA(alpha=0.30), slow follow.
    #   Settled:   output = P_energy_raw, acknowledging the center of mass has moved.
    #
    #   _energy_bucket  : which 5pt strike bucket this round's raw value falls into
    #   _energy_streak  : consecutive rounds hitting that bucket (reset to zero on a break)
    P_energy_raw       = float(P_energy)
    _prev_P_energy_ema = (float(last_stable.get("P_energy_ema", P_energy_raw))
                          if last_stable else P_energy_raw)
    _prev_bucket       = (last_stable.get("energy_bucket")
                          if last_stable else None)
    _prev_streak       = int(last_stable.get("energy_streak", 0)) if last_stable else 0

    _energy_bucket_cur = round(P_energy_raw / 5.0) * 5
    if _prev_bucket is not None and abs(_energy_bucket_cur - _prev_bucket) <= 5.0:
        _energy_streak = _prev_streak + 1
    else:
        _energy_streak = 1

    _ENERGY_EMA_ALPHA  = 0.30   # slow EMA: only 30% of the new value per round
    _ENERGY_LOCK_TURNS = 3      # a single jump is allowed only after >= 3 settled rounds

    if _energy_streak >= _ENERGY_LOCK_TURNS:
        # Settled: raw has been confirmed by three or more rounds, so take it directly
        P_energy_smooth = P_energy_raw
        _energy_smooth_mode = "LOCK"
    else:
        # Not settled: slow EMA follow, the old value keeps 70% weight
        P_energy_smooth = (_ENERGY_EMA_ALPHA * P_energy_raw
                           + (1.0 - _ENERGY_EMA_ALPHA) * _prev_P_energy_ema)
        _energy_smooth_mode = f"EMA(streak={_energy_streak}/{_ENERGY_LOCK_TURNS})"

    # On a gap open, trust raw directly (the old EMA is meaningless)
    _gap_check_em = abs(P_pcp - P_energy_raw) / max(sig_em, 1.0)
    if _gap_check_em > 2.0:
        P_energy_smooth = P_energy_raw
        _energy_smooth_mode = "GAP_BYPASS"

    print(f"  [v6 Energy-EMA] raw={P_energy_raw:.1f}  smooth={P_energy_smooth:.1f}  "
          f"Δ={P_energy_smooth - P_energy_raw:+.2f}  bucket={_energy_bucket_cur}  "
          f"mode={_energy_smooth_mode}")

    # Replace P_energy with the smoothed value for all downstream logic (pin_pull / anchor / close_pred all benefit)
    P_energy = P_energy_smooth

    # ── v25: structural bias coefficient (StructBias) ─────────────
    #
    #   Design principle: normalized across days, independent of the specific strikes of the day's spreads.
    #   The put/call structure differs daily, but wing_ratio + pc_oi_ratio remain comparable.
    #
    #   struct_bearish：
    #     SVI wing ratio contribution: wing_ratio=1 (neutral)->0, wing_ratio=5 (extremely bearish)->0.5
    #     OI ratio contribution:       pc_oi=1 (balanced)->0,     pc_oi=5 (extreme put dominance)->0.5
    #     Maximum total = 1.0 (when both are at their extremes)
    #
    #   struct_bullish: the symmetric logic (call wing premium + call OI dominance)
    #
    #   struct_bias = struct_bullish - struct_bearish
    #     >  0.3 : structurally bullish (call wing dominant, latent squeeze fuel)
    #     < -0.3 : structurally bearish (put wing dominant, defensive short structure)
    #     ~=  0  : structurally neutral, gravity applies no bias
    #
    _wing_ratio_now = float(svi_params["wing_ratio"]) if svi_params else 1.0
    _wing_ratio_inv = 1.0 / max(_wing_ratio_now, 0.01)

    struct_bearish = float(np.clip(
        (max(_wing_ratio_now - 1.0, 0.0) / 4.0) * 0.5        # SVI wing ratio contribution
        + (np.log1p(pc_oi_ratio)     / np.log1p(5.0)) * 0.5, # OI ratio contribution
        0.0, 1.0
    ))
    struct_bullish = float(np.clip(
        (max(_wing_ratio_inv - 1.0, 0.0) / 4.0) * 0.5
        + (np.log1p(1.0 / max(pc_oi_ratio, 0.01)) / np.log1p(5.0)) * 0.5,
        0.0, 1.0
    ))
    struct_bias = float(np.clip(struct_bullish - struct_bearish, -1.0, 1.0))

    print(f"  [v25] wing_ratio={_wing_ratio_now:.2f}  pc_oi={pc_oi_ratio:.2f}  "
          f"struct_bearish={struct_bearish:.3f}  struct_bullish={struct_bullish:.3f}  "
          f"struct_bias={struct_bias:+.3f}")

    # ── v23: gap detection ─────────────────────────────────────
    # When the opening spot sits more than 2 sigma from P_energy, the OI structure is anchored to the
    # prior day's price center and is completely detached from today's price (a gap day). For the first
    # 3 rounds, raise the RND weight sharply and cut the OI-based GEX / pin weights, re-centering on the current PCP.
    _gap_sigma = abs(P_pcp - float(P_energy)) / max(sig_em, 1.0)
    # v24: threshold lowered from 2.0 to 1.5 (the measured 4/30 gap was 1.93 sigma and did not fire; this change covers it)
    # A normal day's opening gap is usually < 1 sigma, so 1.5 will not produce false triggers
    _is_gap_open = (_gap_sigma > 1.5 and t_minutes >= 360)  # within the first 30 min of the session
    if _is_gap_open:
        print(f"  [v24!] gap open! gap={_gap_sigma:.1f}sigma  P_energy={float(P_energy):.1f} vs spot={P_pcp:.1f}")

    # ── Dynamic impact coefficient (optimization 2: use the smoothed ATM IV^2 when SVI is available) ──
    # svi_params["v_t"] ~= ATM iv^2 (after EMA smoothing), which is more stable than the raw atm_iv
    atm_iv_for_scale = (float(np.sqrt(max(svi_params["v_t"], 1e-8)))
                        if svi_params and svi_params.get("v_t", 0) > 0
                        else atm_iv)
    DYNAMIC_SCALE = float(np.clip(BASE_IMPACT * (atm_iv_for_scale / 0.12) ** 1.5, 0.0004, 0.0030))

    charm_offset = float(np.clip(
        -(charm_net_delta / total_oi) * T * 2.0 * P_energy * DYNAMIC_SCALE, -25, 25))

    # ── Tail Skew ────────────────────────────────────────────
    tail_put_ivs, tail_call_ivs = [], []
    for K, pair in by_strike.items():
        for otype, rec in pair.items():
            if rec["mid"] <= 0: continue
            iv = iv_cache.get((K, otype)) or iv_cache_pre.get((K, otype))
            if not iv:
                iv = calc_iv(rec["mid"], P_pcp, K, R, T, otype, atm_iv_hint=_atm_iv_hint)
            if not iv: continue
            d_abs = abs(bs_greeks(P_pcp, K, R, T, iv, otype)["delta"])
            if 0.08 <= d_abs <= 0.15:
                (tail_put_ivs if otype == "P" else tail_call_ivs).append(iv)

    iv_tail_put  = float(np.mean(tail_put_ivs))  if tail_put_ivs  else atm_iv
    iv_tail_call = float(np.mean(tail_call_ivs)) if tail_call_ivs else atm_iv
    tail_skew    = iv_tail_put - iv_tail_call
    path_corr    = float(np.clip(alpha * np.sqrt(T) * tail_skew * P_energy * 0.15, -25, 25))

    # ── v13: identify the OI structure ────────────────────────
    oi_struct = detect_oi_structure(records, iv_cache, P_pcp, R, T, K_lo, K_hi, sig_em=sig_em)
    structure = oi_struct["structure"]

    # ── v26: P_mm_eq (zero of net dealer delta) ───────────────
    # Physical meaning: the point where the MM stops dynamic hedging - closer to the closing intent than the GEX flip
    # v30 Fix-10: passing t_minutes enables time-weighted amplification of intraday flow
    P_mm_eq, P_mm_eq_valid = _compute_mm_delta_zero(
        records, intraday_flow_by_strike, S, P_pcp, R, T,
        vol_surface, K_lo, K_hi, has_real_oi=has_real_oi,
        t_minutes=t_minutes,
    )
    if not P_mm_eq_valid:
        P_mm_eq = float(P_pcp)   # fall back to PCP (neutral) when data is insufficient

    # ── v26: wall defensibility (assessment of a wall's holding power) ──
    # When leaking is detected, P_pin on that side must be down-weighted in close_pred
    wall_defens = _wall_defensibility(
        oi_struct, aggr_volume_by_strike, t_minutes,
        struct_bullish=struct_bullish, struct_bearish=struct_bearish,
        spot=S,   # v26 fix: pass spot in for the direction sanity check
    )
    if wall_defens["upper_leaking"]:
        print(f"  [v26!] upper wall leaking! K={oi_struct.get('upper_wall')} "
              f"defens={wall_defens['upper_defens']:.2f}  pin side down-weighted")
    if wall_defens["lower_leaking"]:
        print(f"  [v26!] lower wall leaking! K={oi_struct.get('lower_wall')} "
              f"defens={wall_defens['lower_defens']:.2f}  pin side down-weighted")

    # ── v26: P_quote_magnet (late-session quote stability magnet) ──
    # Enabled only when t < 60 min; morning quotes are still being adjusted and carry no commitment signal
    P_quote_magnet, qm_strikes = _compute_quote_magnet(
        by_strike, book, t_minutes, sig_em, P_pcp, K_lo, K_hi,
    )
    if P_quote_magnet is not None:
        print(f"  [v26] QuoteMagnet={P_quote_magnet:.1f} "
              f"(top-{qm_strikes} stable strikes)")

    # ── v14/v17: aggressive flow normalization (v26 upgrade: vega-weighted depth + delta-weighted flow) ──
    #
    #   v26 change 1: total_effective_depth is |delta| weighted
    #     old total_book_depth = sum(depth): 1000 deep-OTM wing contracts counted the same as 1000 ATM contracts,
    #     so phantom wing liquidity heavily diluted the signal
    #     new denominator = sum(depth x |delta|): high weight at ATM, low weight in the wings
    #
    #   v26 change 2: agg_flow_dw (recomputed inside calc, leaving the callback untouched)
    #     the original impact used spot_sign = +/-1, which assumes a full delta hedge
    #     recomputed: agg_flow_dw = sum_K net_aggr_K x |delta_K| x spot_sign
    #     this is a proxy for the MM's true hedging urgency
    #     the raw agg_flow is still kept as a backup for squeeze_multiplier
    total_effective_depth = 0.0
    for r_dep in records:
        if not (K_lo <= r_dep["strike"] <= K_hi):
            continue
        K_d, otype_d = r_dep["strike"], r_dep["otype"]
        iv_d = iv_cache.get((K_d, otype_d))
        if not iv_d:
            continue
        try:
            d_d = abs(bs_greeks(P_pcp, K_d, R, T, iv_d, otype_d)["delta"])
        except Exception:
            d_d = 0.05
        total_effective_depth += r_dep.get("depth", 0.0) * max(d_d, 0.02)
    total_effective_depth = max(total_effective_depth, 1.0)

    # Legacy fields kept for diagnostics
    total_book_depth_raw = max(sum(r["depth"] for r in records), 1.0)

    # delta-weighted aggressive flow (recomputed version)
    agg_flow_dw = 0.0
    for (K_aw, otype_aw), net_v in (intraday_flow_by_strike or {}).items():
        if net_v == 0:
            continue
        iv_aw = iv_cache.get((K_aw, otype_aw))
        if not iv_aw:
            continue
        try:
            d_aw = abs(bs_greeks(P_pcp, K_aw, R, T, iv_aw, otype_aw)["delta"])
        except Exception:
            d_aw = 0.05
        spot_sign_aw = 1 if otype_aw == "C" else -1
        agg_flow_dw += net_v * d_aw * spot_sign_aw

    # squeeze_multiplier: normalized by vega-weighted depth
    # Prefer delta_weighted (cleaner signal), fall back when agg_flow is missing
    if abs(agg_flow_dw) > 1e-3:
        squeeze_multiplier = agg_flow_dw / total_effective_depth
    else:
        squeeze_multiplier = agg_flow / total_effective_depth
    _flow_z            = 0.0   # v22: initial value, updated inside the squeeze detection block (prevents forward reference)

    # spread cost normalization (diagnostic field only)
    spread_cost_per_depth = float(spread_cost) / total_effective_depth

    # ── Fusion layer v13 ─────────────────────────────────────
    liq_decay     = float(np.clip(t_minutes / 20.0, 0.0, 1.0))
    skew_weight   = max(1 - alpha * 0.5, 0.5)
    skew_pull     = float(np.clip(
        skew_bias_pct * atm_iv * P_energy * skew_weight * 0.03 * T_frac * liq_decay, -6, 6))

    delta_to_flip  = P_energy - P_gex_flip
    delta_pin      = P_pin - P_energy
    delta_flip     = P_gex_flip - P_energy
    pin_dist_decay = float(np.exp(-0.5 * (abs(delta_pin) / max(sig_em, 1.0)) ** 2))

    # ── v6: Poisson pin-crossing probability (ported from V3) ──
    #
    #   old v5: pin_dist_decay = exp(-0.5 x (delta_pin/sigma)^2)
    #     only considers the P_pin -> P_energy distance, ignoring time / gamma / OI concentration.
    #   new v6: poisson_pin_prob uses gamma_rel + oi_conc + sqrt(T_frac) + distance.
    #
    #   gamma_rel = gamma_pin / gamma_atm: dimensionless, ~1.0 near ATM, < 0.5 far OTM
    #   OI is aggregated within +/-5pt of K_pin (single strikes are too sparse)
    #
    #   Trigger condition (user specified): gamma_rel > 0.6 -> the Poisson pin is materially effective,
    #     so give it at least 50% of the pin_pull coefficient (replacing part of the pin_dist_decay contribution)
    _K_pin_raw  = float(P_pin)
    _gam_pin    = ((gamma_cache.get((_K_pin_raw, "C"), 0.0) or 0.0)
                   + (gamma_cache.get((_K_pin_raw, "P"), 0.0) or 0.0))
    _gam_atm    = ((gamma_cache.get((atm_K, "C"), 0.0) or 0.0)
                   + (gamma_cache.get((atm_K, "P"), 0.0) or 0.0))
    _gamma_rel  = float(np.clip(_gam_pin / max(_gam_atm, 1e-8), 0.0, 3.0))
    _oi_pin_agg = sum(r["oi"] for r in records
                      if abs(r["strike"] - _K_pin_raw) <= 5.0 and r["oi"] > OI_MIN)
    _dist_pin_sig = abs(S - _K_pin_raw) / max(sig_em, 1.0)
    _T_frac_pin   = max(t_minutes / 390.0, 1.0 / 390.0)
    pin_prob_poisson = poisson_pin_prob(
        gamma_rel         = _gamma_rel,
        oi_at_pin         = float(_oi_pin_agg),
        total_oi          = total_oi,
        dist_to_pin_sigma = _dist_pin_sig,
        T_frac            = _T_frac_pin,
        scale             = 3.0,
    )
    # gamma_rel > 0.6 counts as a strong pin signal
    _poisson_pin_active = (_gamma_rel > 0.6 and pin_prob_poisson > 0.15)
    print(f"  [v6 PoissonPin] K_pin={_K_pin_raw:.0f}  γ_rel={_gamma_rel:.3f}  "
          f"oi_conc={_oi_pin_agg/max(total_oi,1):.3f}  dist={_dist_pin_sig:.2f}σ  "
          f"P_poisson={pin_prob_poisson:.3f}  Gaussian={pin_dist_decay:.3f}  "
          f"active={_poisson_pin_active}")

    # ── v22: hard validity filter on P_gex_flip ───────────────────
    # When the GEX flip is farther than max(2.5 sigma, 60pt) from spot, the option chain is sparse or the data is bad.
    # P_gex_flip is then entirely invalid: force it to P_energy and zero out gex_pull.
    _max_flip_dist = max(2.5 * sig_em, 60.0)

    # ── v26 Fix A: earlier flip invalidation under PIN_DECAY ──────
    #
    #   Problem (systematic bias across the whole 4/30 backtest):
    #     the flip stayed locked at 7137 all day, held 40% of the anchor weight and kept dragging the forecast down.
    #     Because of the fixed 60pt floor, invalidation only triggers once sig_em < 24pt (late session).
    #
    #   Fix: under the PIN_DECAY regime, if spot stays on the same side of the flip for 3 consecutive rounds,
    #     the flip has become a static reference pointing the wrong way rather than a genuine GEX inversion point.
    #     The threshold then narrows to max(1.5 sigma, 30pt) so the flip invalidates earlier and the anchor returns to Energy.
    #
    #   flip_side_history: records which side of the flip spot was on each round (+1 above, -1 below)
    #     stored in last_stable for the next round; with no history on the first backtest round it never fires.
    _flip_side_now   = float(np.sign(S - P_gex_flip))   # +1 above, -1 below
    _flip_side_hist  = list(last_stable.get("flip_side_history", [])) if last_stable else []
    _flip_side_hist.append(_flip_side_now)
    _flip_side_hist  = _flip_side_hist[-5:]   # keep the last 5 rounds

    # Check for 3 consecutive same-side rounds under PIN_DECAY (vol_regime is not computed until after this line,
    # so use the proxy condition: iv_momentum < 0 plus the previous round's implied_move_used < 0.5)
    _prev_vol_regime = last_stable.get("vol_regime", "NEUTRAL") if last_stable else "NEUTRAL"
    if _prev_vol_regime == "PIN_DECAY" and len(_flip_side_hist) >= 3:
        _same_side_count = sum(
            1 for s in _flip_side_hist[-3:] if s == _flip_side_now
        )
        if _same_side_count >= 3:
            _max_flip_dist = max(1.5 * sig_em, 30.0)   # invalidate earlier
            print(f"  [v26 Fix-A] PIN_DECAY + same flip side for 3 rounds -> threshold narrowed to {_max_flip_dist:.1f}pt "
                  f"(spot-flip={S - P_gex_flip:+.1f}pt)")

    P_gex_flip_valid = abs(P_gex_flip - S) <= _max_flip_dist
    if not P_gex_flip_valid:
        P_gex_flip  = P_energy   # degrade to Energy (the safe anchor)
        delta_flip  = 0.0
        delta_to_flip = 0.0

    if net_gex_val >= 0:
        # v6: positive GEX path - when Poisson is active use max(Gaussian, 2 x Poisson) as a 50% floor
        #   pin_prob_poisson is in [0, 0.5]; multiplied by 2 it matches the scale of pin_dist_decay
        _pin_strength_pos = (max(pin_dist_decay, 2.0 * pin_prob_poisson)
                             if _poisson_pin_active else pin_dist_decay)
        pin_pull    = alpha * delta_pin  * 0.25 * _pin_strength_pos
        gex_pull    = alpha * delta_flip * 0.10 * liq_decay
        energy_pull = 0.0
    else:
        # Negative GEX path - the Poisson coefficient stays conservative (original V3 logic) but may still override the Gaussian
        _pin_strength_neg = (max(pin_dist_decay, 2.0 * pin_prob_poisson)
                             if _poisson_pin_active else pin_dist_decay)
        pin_pull    = alpha * delta_pin     * 0.05 * _pin_strength_neg
        gex_pull    = alpha * delta_to_flip * 0.35 * liq_decay
        energy_pull = 0.0

    # ── v22: pin weight decay (when spot has left the old pin and IV is rising) ──
    # Once spot deviates more than 0.6 sigma from P_pin and IV > 22%, the pin has failed and
    # the stale anchor must stop pulling price back (otherwise it becomes reverse resistance on a down day)
    if abs(S - float(P_pin)) > 0.6 * sig_em and atm_iv > 0.22:
        pin_pull *= 0.4

    # v26: default initialization (avoids UnboundLocalError in non-matching branches)
    _call_wall_magnet = False
    _put_wall_magnet  = False

    if structure == "bilateral_cage":
        pin_pull *= 1.4
        gex_pull *= 0.6
    elif structure == "call_wall_dominant":
        # ── v26 Fix D: call wall as an attractor ────────────────
        #
        #   Old logic: call_wall_dominant -> gex_pull x 0.5 (treated as a resistance ceiling)
        #   Problem (4/30 13:30-14:30):
        #     spot=7179 sat below upper_wall=7200 with skew=bullish and struct_bullish>0.10,
        #     so the market was drifting toward the call wall, but the model treated the wall as resistance
        #     and halved gex_pull. P_gravity ended up 20-30pt too low.
        #
        #   Fix: when spot < upper_wall, skew is bullish, OI is bullish and GEX is positive all hold,
        #     the call wall is a gravitational target (attractor), not a resistance ceiling.
        #     Build a positive wall_pull directly from upper_wall instead of the damped gex_pull.
        #
        #   Coefficient 0.20: double the 0.10 gex_pull coefficient of the positive-GEX path,
        #     because a wall is a deterministic structural target (unlike the flip, a probabilistic inversion point).
        _upper_wall_v = oi_struct.get("upper_wall")
        _call_wall_magnet = (
            _upper_wall_v is not None
            and S < _upper_wall_v - 2.0          # spot below the wall (not hugging it)
            and skew_signal == "bullish"          # 25-delta skew is bullish
            and struct_bullish > 0.10             # OI / wing-ratio structure is bullish
            and net_gex_val >= 0                  # positive GEX regime
        )
        if _call_wall_magnet:
            # ── v26 Fix E-1: pin_time_factor replaces alpha ─────────
            #
            #   Original problem: alpha = 0.38 at 13:30 crushed wall_pull to an irrelevant +1.5pt.
            #   alpha was designed for "the opening OI anchor decays over time", but the call wall is
            #   today's structural target - the closer to the close, the higher the pin risk and the
            #   stronger the gravity should be, i.e. the opposite direction.
            #   Fix: use pin_time_factor = 1 - t/390 (growing toward the close) instead of alpha,
            #   and raise the coefficient from 0.20 to 0.30, lifting the 13:30 wall_pull from 1.5pt to 3.7pt.
            _pin_tf = float(np.clip(1.0 - t_minutes / 390.0, 0.15, 1.0))
            _wall_pull_c = _pin_tf * (_upper_wall_v - float(P_energy)) * 0.30 * liq_decay
            gex_pull = float(np.clip(_wall_pull_c, 0.0, sig_em * 0.5))
            print(f"  [v26 Fix-D] call wall attractor: upper={_upper_wall_v}  "
                  f"pin_tf={_pin_tf:.2f}  wall_pull={gex_pull:+.2f}pt")
        else:
            if gex_pull > 0:
                gex_pull *= 0.5

    elif structure == "put_wall_dominant":
        # ── v26 Fix D (symmetric): put wall as an attractor ─────
        _lower_wall_v = oi_struct.get("lower_wall")
        _put_wall_magnet = (
            _lower_wall_v is not None
            and S > _lower_wall_v + 2.0
            and skew_signal == "bearish"
            and struct_bearish > 0.10
            and net_gex_val < 0
        )
        if _put_wall_magnet:
            _pin_tf = float(np.clip(1.0 - t_minutes / 390.0, 0.15, 1.0))
            _wall_pull_p = _pin_tf * (_lower_wall_v - float(P_energy)) * 0.30 * liq_decay
            gex_pull = float(np.clip(_wall_pull_p, -sig_em * 0.5, 0.0))
            print(f"  [v26 Fix-D] put wall attractor: lower={_lower_wall_v}  "
                  f"pin_tf={_pin_tf:.2f}  wall_pull={gex_pull:+.2f}pt")
        else:
            if gex_pull < 0:
                gex_pull *= 0.5

    else:
        # balanced / unknown / SQUEEZE_BREAKOUT: neither magnet activates
        pass

    # ── v25: structural strength modulation (StructBias amplifies gravity in the effective direction) ──
    #
    #   v26 Fix B: threshold lowered from 0.15 to 0.10
    #     Reason: across the whole 4/30 backtest struct_bullish peaked at only 0.27 with pc_oi=0.61-0.69,
    #     so the 0.15 threshold never fired and the amplification logic was dead code.
    #     At a 0.10 threshold the afternoon's struct_bullish ~= 0.25 can activate positive amplification.
    if net_gex_val < 0 and struct_bearish > 0.10:
        _struct_gex_mult = 1.0 + struct_bearish * 0.50    # at most x1.5
        _struct_skw_mult = 1.0 + struct_bearish * 0.30    # at most x1.3
        if gex_pull  < 0: gex_pull  *= _struct_gex_mult
        if skew_pull < 0: skew_pull *= _struct_skw_mult
    elif net_gex_val >= 0 and struct_bullish > 0.10:
        _struct_gex_mult = 1.0 + struct_bullish * 0.50
        _struct_skw_mult = 1.0 + struct_bullish * 0.30
        if gex_pull  > 0: gex_pull  *= _struct_gex_mult
        if skew_pull > 0: skew_pull *= _struct_skw_mult
    else:
        _struct_gex_mult = 1.0
        _struct_skw_mult = 1.0

    # ── Fix 1 (v20): GEX pull breakout correction (applies to both positive and negative GEX) ──
    #
    #   Root problem (observed in the backtest logs on a full-day positive-GEX regime):
    #     positive-GEX formula: gex_pull = alpha x (P_gex_flip - P_energy) x 0.10
    #     when P_gex_flip (7107-7140) < P_energy (7140-7165),
    #     delta_flip is negative -> gex_pull is negative and drags P_gravity down 0.5-4pt all day.
    #
    #   Physical meaning: the model believes "price is above the flip and should revert to it".
    #   But once spot has decisively cleared the GEX flip by more than 1 sigma, the reality is:
    #     positive GEX: the dealer's positive-feedback pin has migrated higher, the old flip is stale
    #     negative GEX: the dealer is forced to chase, and the flip flips from resistance to thrust
    #
    #   Fix: once spot is more than 1 sigma from P_gex_flip, decay gex_pull toward zero with distance,
    #   and beyond 2 sigma reverse it into a mild thrust (at only 50% strength).
    #
    #   Threshold design (normalized by sigma_em, so it adapts to the narrowing late-session sig_em):
    #     |dist| < 1 sigma: keep the original logic (the flip is still in its valid range)
    #     1 sigma < |dist| < 2 sigma: linear decay to zero (transition zone)
    #     |dist| > 2 sigma: reverse direction at half strength (the flip has clearly failed)

    _flip_dist = S - P_gex_flip                              # positive = spot above the flip
    _flip_dist_sigma = _flip_dist / max(sig_em, 1.0)

    # ── v21 Patch 1: sustained flip breakout -> replace the static pull with a pin ──
    #
    #   2026-05-11 backtest observation:
    #     spot 7400-7427 stayed above the flip at 7375-7395 all day (+25 to +45pt = 1.5-2.5 sigma)
    #     the v20 Fix 1 linear decay only took gex_pull from x1 to x0 (between 1 and 2 sigma)
    #     and beyond 2 sigma it became a 30% reverse thrust, far too weak.
    #     Systematic consequence: the late-session P_predict was still dragged 5-10pt low by the stale flip anchor.
    #
    #   Fix logic:
    #     (a) record the sigma-distance history in last_stable
    #     (b) when |dist_sigma| > 1.0 and the breakout persists in the same direction for 5+ rounds -> declare the flip dead,
    #         zero gex_pull entirely and inject a pin convergence pull instead (toward the spot-to-pin midpoint)
    #     (c) brief breakouts (< 5 rounds) keep the v20 Fix 1 gradual decay (so noise cannot trigger it)
    _flip_dist_hist = list(last_stable.get("flip_dist_sigma_hist", [])) if last_stable else []
    _flip_dist_hist.append(float(_flip_dist_sigma))
    _flip_dist_hist = _flip_dist_hist[-10:]

    _persist_break_up   = sum(1 for d in _flip_dist_hist[-5:] if d >  1.0) >= 5
    _persist_break_down = sum(1 for d in _flip_dist_hist[-5:] if d < -1.0) >= 5

    if _persist_break_up or _persist_break_down:
        # Sustained breakout: the flip is dead, zero gex_pull and add the pin convergence pull
        _old_gex_pull = float(gex_pull)
        gex_pull = 0.0
        # Pin convergence: alpha x (P_pin - P_energy) x 0.15 (moderate, must not dominate)
        _pin_converge = alpha * (float(P_pin) - float(P_energy)) * 0.15 * liq_decay
        # Cap: no more than sig_em x 0.4 (prevents late-session amplification)
        _pin_converge = float(np.clip(_pin_converge, -sig_em * 0.4, sig_em * 0.4))
        gex_pull += _pin_converge
        _break_n = sum(1 for d in _flip_dist_hist[-5:] if abs(d) > 1.0)
        print(f"  [v21 P1] flip persistently invalid ({_break_n}/5 rounds): "
              f"gex_pull {_old_gex_pull:+.2f}→{gex_pull:+.2f} "
              f"(pin convergence={_pin_converge:+.2f}, P_pin={float(P_pin):.0f}, P_energy={float(P_energy):.0f})")
    elif abs(_flip_dist_sigma) > 1.0:
        # Brief breakout: keep the v20 Fix 1 gradual decay
        _fade = float(np.clip(2.0 - abs(_flip_dist_sigma), 0.0, 1.0))
        if _flip_dist_sigma > 1.0:
            if gex_pull < 0:
                gex_pull = gex_pull * _fade + max(-gex_pull * 0.30, 0) * (1 - _fade)
        else:
            if gex_pull > 0:
                gex_pull = gex_pull * _fade + min(-gex_pull * 0.30, 0) * (1 - _fade)

    # ── v17: GEX trend damper ───────────────────────────────
    # When squeeze_multiplier and gex_pull point in opposite directions, suppress gex_pull with exponential decay.
    # Physical logic:
    #   - positive GEX means the dealer "should be buying to stabilize"; but if aggressive flow is strongly
    #     negative at the same time, the dealer is being hunted (short-gamma hedging) and the GEX support is an illusion.
    #   - and vice versa: negative GEX (pushing down) with strongly positive aggressive flow means a dealer short squeeze.
    # Formula:
    #   dampen = clip( exp(-|squeeze_multiplier| × 0.8), 0.05, 1.0 )
    #   not activated when |squeeze_mult| < 0.5 (choppy market, GEX is valid)
    #   at squeeze_mult = -1, dampen ~= 0.45 (mild trend, partially retained)
    #   at squeeze_mult = -5, dampen ~= 0.05 (strong one-way move, effectively zeroed)
    flow_opposes_gex = ((squeeze_multiplier < -0.5 and gex_pull > 0) or
                        (squeeze_multiplier >  0.5 and gex_pull < 0))
    if flow_opposes_gex:
        gex_flow_dampen = float(np.clip(
            np.exp(-abs(squeeze_multiplier) * 0.8), 0.05, 1.0))
        gex_pull *= gex_flow_dampen
    else:
        gex_flow_dampen = 1.0

    # ── v22: POST_SHOCK_REBALANCE: zero gex_pull after a shock ──
    # Price is re-discovering its center, the old GEX flip is dead, and no directional pull should remain
    _last_regime_now = last_stable.get("market_regime", "NEUTRAL") if last_stable else "NEUTRAL"
    # v31-fix: this round's _flow_z is not computed until the squeeze detection block below (~line 3140),
    #   so reading it here always yields the initial 0.0 -> abs(0)<1.5 is always true and the flow gate is dead code.
    #   Use the previous round's flow_z (available in last_stable), which matches the intent of "has flow calmed down after the shock".
    _prev_flow_z = float(last_stable.get("flow_z", 0.0)) if last_stable else 0.0
    if (_last_regime_now in ("SQUEEZE_DOWN", "RISK_OFF")
            and atm_iv > 0.22
            and abs(_prev_flow_z) < 1.5):
        gex_pull = 0.0   # post-shock rebuilding phase: GEX pull zeroed

    # ── v22: final hard cap on gex_pull ───────────────────────────
    # Prevents gex_pull from accumulating to tens of points through various coefficients as sig_em -> 0 late in the day.
    # The cap tightens inside 90 minutes, consistent with the growing time pressure.
    _gex_cap = min(0.35 * sig_em, 15.0) if t_minutes >= 90 else min(0.25 * sig_em, 10.0)
    gex_pull = float(np.clip(gex_pull, -_gex_cap, _gex_cap))

    charm_final  = charm_offset * liq_decay
    tail_offset  = -path_corr  * liq_decay

    vanna_offset = float(np.clip(
        (vanna_hedge_flow / total_oi) * 2.0 * P_energy * DYNAMIC_SCALE, -25, 25)) * liq_decay

    vomma_offset = float(np.clip(
        (vomma_flow / total_oi) * P_energy * DYNAMIC_SCALE, -10, 10)) * liq_decay

    net_offset = (pin_pull + gex_pull + energy_pull + skew_pull
                  + charm_final + tail_offset + vanna_offset + vomma_offset)

    # ── v21: rho directional bias (spot-vol correlation correction) ──
    # rho > +0.05: the call wing is bid up, the market prices upside gamma -> slight upward push
    # rho < -0.45: the put wing is extremely skewed, downside protection demand is intense -> slight downward push
    # Magnitude: rho x sig_em x 0.08, capped near sig_em x 0.05 (~0.5-1pt)
    # Deliberately minor - a fine correction layered on top of the main gravity components
    #
    # ── v21 Patch 5: dynamic amplification when |rho| > 0.3 persists for 5+ rounds ──
    #
    #   2026-05-11 backtest observation:
    #     rho evolved from -0.9 to +0.5 (strong call-wing pricing) and stayed there all afternoon
    #     old formula: rho_pull = 0.5 x sig_em x 0.08 = 0.04 sigma ~= 0.8pt
    #     cap sig_em x 0.05 ~= 1pt -> nowhere near enough to offset the P_mm_eq drag
    #     the market was telling you the call wing was being bid (bullish) and you only pushed 1pt: wasted information
    #
    #   Fix: rho_history tracks persistence; when |rho| >= 0.3 holds for 5+ rounds,
    #     the coefficient goes 0.08 -> 0.25 (about 3x) and the cap goes 0.05 sigma -> 0.15 sigma
    #     which lifts the magnitude from ~1pt to ~3-4pt (matching typical P&L error scale)
    rho_history = list(last_stable.get("rho_history", [])) if last_stable else []
    if svi_params:
        rho_history.append(float(svi_params["rho"]))
    rho_history = rho_history[-10:]

    if svi_params:
        _rho_now = float(svi_params["rho"])
        _rho_strong_persist = (
            len(rho_history) >= 5
            and sum(1 for r in rho_history[-5:] if abs(r) >= 0.3) >= 5
            and (np.sign(_rho_now) == np.sign(np.mean(rho_history[-5:])))   # stable in the same direction
        )
        if _rho_strong_persist:
            _rho_coef = 0.25
            _rho_cap  = sig_em * 0.15
            rho_pull = float(np.clip(_rho_now * sig_em * _rho_coef, -_rho_cap, _rho_cap))
            print(f"  [v21 P5] rho={_rho_now:+.2f} sustained 5+ rounds: rho_pull={rho_pull:+.2f}pt (coefficient 0.25)")
        else:
            rho_pull = float(np.clip(
                _rho_now * sig_em * 0.08,
                -sig_em * 0.05,
                 sig_em * 0.05,
            ))
    else:
        rho_pull = 0.0
    net_offset += rho_pull

    # ── v21: intraday RV / straddle decay (third priority in the design doc) ──
    open_price     = last_stable.get("open_price") if last_stable else None
    if open_price is None:
        open_price = P_pcp   # first round: initialize from the PCP-implied spot (exact)
    realized_move       = abs(P_pcp - open_price)
    implied_move_used   = realized_move / max(sig_em, 1.0)

    # iv_momentum = direction of the current IV relative to its recent EMA (not a full VRP)
    # > 0 -> IV rising (risk heating up, not decay)
    # < 0 -> IV falling (straddle decay, the market is pinning)
    prev_iv_ema    = last_stable.get("iv_ema") if last_stable else None
    iv_ema         = (0.25 * atm_iv + 0.75 * prev_iv_ema
                      if prev_iv_ema else atm_iv)
    iv_momentum    = atm_iv - iv_ema    # renamed to avoid confusion with a full VRP
    vrp_proxy      = iv_momentum        # field name kept for compatibility with the old print_result

    # ── v26: realized intraday vol (a true VRP replacing the iv_momentum placeholder) ──
    # Computing RV directly from the spot path is closer to "is the MM making or losing money" than iv_momentum
    # vrp_real > 0.02 -> the MM's theta collection dominates (pin tendency)
    # vrp_real < -0.01 -> realized is beating implied, the trend accelerates
    spot_history = list(last_stable.get("spot_history", [])) if last_stable else []
    spot_history.append((float(t_minutes), float(P_pcp)))
    spot_history = spot_history[-60:]   # keep 60 rounds ~= 1 hour

    if len(spot_history) >= 5:
        spot_arr = np.array([s[1] for s in spot_history], dtype=float)
        log_rets = np.diff(np.log(np.clip(spot_arr, 1.0, None)))
        # update_sec is nearly constant, so annualizing with 252x390 is a rough approximation (the true interval is set by the caller)
        rv_intraday = float(np.std(log_rets) * np.sqrt(252.0 * 390.0))
        vrp_real    = float(atm_iv - rv_intraday)
    else:
        rv_intraday = float(atm_iv)   # with too little data, assume RV ~= IV (VRP=0)
        vrp_real    = 0.0

    # vol_regime: v26 dual-signal confirmation (iv_momentum or vrp_real)
    if implied_move_used < 0.5 and (iv_momentum < 0 or vrp_real > 0.02):
        vol_regime = "PIN_DECAY"           # price static + IV decay or RV << IV -> sellers dominate
    elif implied_move_used > 1.0 and (iv_momentum > 0 or vrp_real < -0.01):
        vol_regime = "BREAKOUT_LONG_GAMMA" # large move + rising IV or RV beating IV -> genuine breakout
    else:
        vol_regime = "NEUTRAL"

    # ── Fix 4 (v20): residual feedback loop - larger buffer + looser coefficient ──
    #
    #   In the backtest logs the afternoon buffer was entirely positive (spot persistently above P_gravity),
    #   consistency 1.0 and a mean around 13pt, yet bias was only +6pt (coefficient 0.35, cap 8pt).
    #   The actual error was +20pt. Changes:
    #     coefficient 0.35 -> 0.50 (stronger correction)
    #     cap 8pt -> 15pt (matching the real error scale)
    #     buffer 8 rounds -> 15 rounds (about 15 minutes, catching longer systematic bias)
    #
    #   The damping safeguard still holds: on a choppy day consistency ~= 0 -> bias_correction ~= 0

    # ── v23: reliability check on the residual feedback ────────
    # When P_energy itself is unreliable (gap day with an unanchored OI structure, or |spot-P_energy| > 1.5 sigma),
    # the residual would stack feedback on top of a wrong anchor, so force it to zero and avoid amplifying noise.
    _energy_reliable = (_gap_sigma <= 1.5) and (not _svi_degenerate)

    residuals_buf = list(last_stable.get("residuals_buf", [])) if last_stable else []
    if last_stable and not last_stable.get("locked") and last_stable.get("P_gravity"):
        new_residual = float(S - float(last_stable.get("P_gravity", S)))
        residuals_buf.append(new_residual)
        residuals_buf = residuals_buf[-15:]   # Fix 4: extended to 15 rounds (about 15 minutes)

    if len(residuals_buf) >= 3 and _energy_reliable:
        r_arr    = np.array(residuals_buf[-8:])
        r_wts    = np.exp(np.linspace(0.0, 1.0, len(r_arr)))
        r_wts   /= r_wts.sum()
        r_mean   = float(np.dot(r_wts, r_arr))
        consistency = float(abs(np.mean(np.sign(r_arr))))
        bias_correction = float(np.clip(r_mean * consistency * 0.50, -15.0, 15.0))
    else:
        bias_correction = 0.0

    # ── v22: down-weight the residual feedback by regime ──────────
    # PIN / VOL_CRUSH: static gravity is valid, allow the full residual correction
    # NEUTRAL: direction unclear, weaken the correction to avoid amplifying noise
    # Other regimes (BREAKOUT/RISK_OFF/SQUEEZE):
    #   momentum dominates, the residual comes from a stale gravity anchor and the correction may be harmful -> zero it
    # market_regime is not yet known here (it depends on result), so use a provisional estimate
    # Note: squeeze_breakout is defined later, so use the absolute squeeze_multiplier as a proxy here
    _regime_prelim = "NEUTRAL"
    _sq_likely = abs(squeeze_multiplier) > 3.0   # temporary proxy: large flow counts as a squeeze
    if _sq_likely:
        _regime_prelim = "SQUEEZE"
    elif (atm_iv > 0.22
          and (skew_excess or 0) > 0.015
          and S < min(float(P_pin), float(P_energy)) - 0.25 * sig_em):
        _regime_prelim = "RISK_OFF"

    _residual_weights = {
        "PIN": 1.0, "VOL_CRUSH": 1.0,
        "NEUTRAL": 0.3,
    }
    _rw = _residual_weights.get(_regime_prelim, 0.0)
    bias_correction = float(np.clip(bias_correction * _rw, -8.0, 8.0))

    net_offset += bias_correction

    # ── v21: put/call volume statistics ───────────────────────────
    # Source: OrderBook.volume_by_strike (accumulated live by _handle_trade)
    # Purpose: pc_volume_ratio + volume magnet, cross-validated against P_energy / P_pin / RND mode
    _vbs = volume_by_strike or {}
    _avbs = aggr_volume_by_strike or {}
    _total_call_vol = sum(v.get("C", 0) for v in _vbs.values())
    _total_put_vol  = sum(v.get("P", 0) for v in _vbs.values())

    pc_volume_ratio    = _total_put_vol / max(_total_call_vol, 1)
    # Fix5: aggressive P/C ratio (direction of initiated buying)
    _aggr_call_buy = sum(v.get("C_buy", 0) for v in _avbs.values())
    _aggr_put_buy  = sum(v.get("P_buy",  0) for v in _avbs.values())
    aggr_pc_ratio  = _aggr_put_buy / max(_aggr_call_buy, 1)

    volume_magnet_K    = None
    call_volume_magnet = None
    put_volume_magnet  = None
    otm_call_vol       = 0
    otm_put_vol        = 0

    if _vbs:
        volume_magnet_K    = max(_vbs, key=lambda k: _vbs[k].get("C", 0) + _vbs[k].get("P", 0))
        call_volume_magnet = max(_vbs, key=lambda k: _vbs[k].get("C", 0))
        put_volume_magnet  = max(_vbs, key=lambda k: _vbs[k].get("P", 0))
        otm_call_vol = sum(v.get("C", 0) for k, v in _vbs.items() if k > S)
        otm_put_vol  = sum(v.get("P", 0) for k, v in _vbs.items() if k < S)

    # ── Soft anchor damper (v19-fix: introduces a regime bias) ──
    #
    #   Old logic: anchor = P_energy (or P_pcp + 0.3 x drift)
    #   Problem: in a bilateral_cage, P_pin is more accurate than P_energy;
    #         with a single wall, the GEX flip direction marks the real resistance wall.
    #
    #   New logic: interpolate between three anchors according to the OI structure
    #     bilateral_cage      -> pin dominates (the dealer locks the price)
    #     call/put_wall       -> lean toward the GEX flip (the wall is the directional hedging fulcrum)
    #     balanced / negative GEX -> Energy dominates (the flow center of mass is the core gravity)
    _energy_drift = abs(P_energy - P_pcp)
    _base_anchor  = (P_energy if _energy_drift <= sig_em * 0.5
                     else P_pcp + (P_energy - P_pcp) * 0.3)

    if structure == "bilateral_cage":
        # Both walls locked: the pin (gamma peak) overrides Energy (the flow center of mass)
        anchor = 0.70 * P_pin + 0.30 * _base_anchor
    elif structure in ("call_wall_dominant", "put_wall_dominant"):
        # v24: do not let a dead flip pollute the anchor (a flip locked at 7137 all day keeps dragging the forecast down)
        if P_gex_flip_valid:
            anchor = 0.60 * _base_anchor + 0.40 * P_gex_flip
        else:
            anchor = _base_anchor  # flip invalid -> pure Energy anchor
    elif net_gex_val < 0:
        # Negative GEX (dealer short gamma): Energy dominates, the flip provides directional pull
        anchor = 0.55 * _base_anchor + 0.45 * P_gex_flip
    else:
        # Positive-GEX equilibrium: revert to the original Energy anchor
        anchor = _base_anchor

    # ── Fix 3 (v20): anchor EMA smoothing ───────────────────────
    #
    #   In the backtest logs the anchor swung wildly between 7100 and 7200 (+/-50pt per round),
    #   directly because the bilateral_cage <-> call_wall structure switch changed the weighted
    #   combination every round, making P_gravity hypersensitive to structural noise.
    #
    #   Fix: apply strong EMA smoothing to the anchor (alpha=0.30).
    #     the new anchor gets 30%, the historical anchor 70%.
    #     On a 60s cycle that is roughly a 3-round (3-minute) half-life, enough to filter tick-level structure-switch noise.
    #
    #   Note: no smoothing during a squeeze_breakout, so price can respond fast to a momentum break.
    #
    #   The anchor is stored in the return dict for the next round's EMA.

    _ANCHOR_EMA_ALPHA = 0.30
    # v24: fast anchor response on a gap day (the historical anchor is based on a dead OI anchor and must not hold it back)
    if _is_gap_open or _svi_degenerate:
        _ANCHOR_EMA_ALPHA = 0.80   # 80% new value, 20% history
    # ── v26 Fix E-2: fast anchor drift when a call/put wall attractor is active ──
    #
    #   Original problem: with anchor EMA=0.30, the old anchor (7166-7175) needed 5+ rounds to
    #   climb to P_energy (7190+), during which P_gravity was held 10-15pt low by history.
    #
    #   Fix: when a wall attractor activates, raise the anchor EMA to 0.60 so it converges in about 2-3 rounds,
    #   which aligns with the direction of the Fix D wall_pull instead of cancelling it out.
    if _call_wall_magnet or _put_wall_magnet:
        _ANCHOR_EMA_ALPHA = max(_ANCHOR_EMA_ALPHA, 0.60)
    prev_anchor = last_stable.get("anchor") if last_stable else None
    if prev_anchor:
        anchor = _ANCHOR_EMA_ALPHA * anchor + (1.0 - _ANCHOR_EMA_ALPHA) * float(prev_anchor)
    anchor_out = float(anchor)

    # ── v23: SQUEEZE_BREAKOUT detection (fixes the 5/20 false signals + numerical stability) ──
    #
    #   Old v22 approach: rolling z-score (z > 2 sigma and rising IV -> trigger)
    #   Residual v22 problems (exposed live on 5/20):
    #     (1) sign inconsistency: sq_mult>0 with flow_z<0 was still flagged SQUEEZE_UP
    #        12:34/12:36 example: sq_mult=+5.5, flow_z=-2.3 -> mislabeled SQUEEZE_UP
    #     (2) low-magnitude false trigger: sq_mult of only 5.5 counted as a breakout (noise level)
    #     (3) aftershocks of the main shock: after the 11:15 main squeeze, 11:17/11:18 were still inside the
    #        history window and re-fired (one event counted three times)
    #     (4) pre-close numerical blow-up: 15:50 sq_mult=746 (vega -> 0 collapses the denominator)
    #
    #   v23 fixes:
    #     (1) squeeze_direction takes the sign of _flow_z (the trigger signal itself) rather than sq_mult
    #     (2) trigger only when |sq_mult| >= SQUEEZE_MIN_MAG and sign(flow_z) == sign(agg_flow_dw)
    #     (3) no re-trigger within SQUEEZE_COOLDOWN_MIN minutes of the previous one
    #     (4) disabled outright when t_min < SQUEEZE_DISABLE_T_MIN
    #     (5) sq_mult entering the history is clipped to +/-SQUEEZE_HIST_CAP (protects future z-scores)
    _prev_iv_ema = last_stable.get("iv_ema", atm_iv) if last_stable else atm_iv
    squeeze_history = list(last_stable.get("squeeze_history", [])) if last_stable else []
    # v23 Fix (5): the history stores the clipped value so 15:50-style extremes cannot pollute the z-score
    _sq_for_hist = float(np.clip(squeeze_multiplier, -SQUEEZE_HIST_CAP, SQUEEZE_HIST_CAP))
    squeeze_history.append(_sq_for_hist)
    squeeze_history = squeeze_history[-30:]   # keep the last 30 rounds (about 30 minutes)

    # v23: read the timestamp of the last squeeze trigger (used for the cooldown)
    _last_sq_t = last_stable.get("last_squeeze_t_min", None) if last_stable else None

    _flow_z          = 0.0
    squeeze_breakout = False
    squeeze_direction = 0   # v23: canonical direction field, +1=UP / -1=DOWN / 0=none

    # v23 Fix (4): disable squeeze detection before the close (vega -> 0 destabilizes the denominator)
    _t_gate_ok = (t_minutes >= SQUEEZE_DISABLE_T_MIN)
    # v23 Fix (3): cooldown check (suppress if less than SQUEEZE_COOLDOWN_MIN minutes have passed since the last trigger)
    _cooldown_ok = True
    if _last_sq_t is not None:
        _elapsed_since_last_sq = float(_last_sq_t) - float(t_minutes)   # t_minutes counts down, positive = elapsed
        _cooldown_ok = (_elapsed_since_last_sq >= SQUEEZE_COOLDOWN_MIN)

    if len(squeeze_history) >= 8 and _t_gate_ok and _cooldown_ok:
        sq_arr  = np.array(squeeze_history)
        sq_mean = float(np.mean(sq_arr[:-1]))   # historical mean excluding the current round
        sq_std  = float(np.std(sq_arr[:-1]))
        if sq_std > 1e-6:
            _flow_z = (squeeze_multiplier - sq_mean) / sq_std
            # v23 Fix (2): the magnitude must be genuinely significant (filters noise-level values like 5.5)
            _mag_ok = abs(squeeze_multiplier) >= SQUEEZE_MIN_MAG
            # v23 Fix (1): confirm only when flow_z and agg_flow_dw share a sign (skipped when agg_flow_dw is tiny)
            _sign_ok = True
            if abs(agg_flow_dw) > 1.0:   # a meaningful flow magnitude
                _sign_ok = (np.sign(_flow_z) == np.sign(agg_flow_dw))

            # Confirm only when IV is above its recent mean (avoids false triggers in low-volatility conditions)
            _iv_ok = (atm_iv > _prev_iv_ema)

            if _flow_z > 2.0 and _iv_ok and _mag_ok and _sign_ok:
                squeeze_breakout  = True
                squeeze_direction = +1
            elif _flow_z < -2.0 and _iv_ok and _mag_ok and _sign_ok:
                squeeze_breakout  = True
                squeeze_direction = -1
    elif len(squeeze_history) < 8 and _t_gate_ok and _cooldown_ok:
        # Fall back to the old logic when there is not enough data (the first few rounds after the open)
        effective_squeeze_threshold = SQUEEZE_THRESHOLD * float(np.clip(0.15 / atm_iv, 0.4, 1.0))
        if (abs(squeeze_multiplier) > effective_squeeze_threshold
                and abs(squeeze_multiplier) >= SQUEEZE_MIN_MAG
                and net_gex_val < 0):
            squeeze_breakout  = True
            squeeze_direction = int(np.sign(squeeze_multiplier))

    effective_squeeze_threshold = abs(_flow_z)   # field reused to carry the z-score for diagnostics

    # v23: maintain the cooldown timestamp (updated on a trigger, otherwise passed through)
    _new_last_sq_t = float(t_minutes) if squeeze_breakout else _last_sq_t

    # ── Fix 5 (v20): auto-update the anchor after a wall breakout ──
    #
    #   Backtest observation: from 11:20 the structure was call_wall_dominant with the upper wall at 7150,
    #   but spot reached 7160 by 11:50 and then held the 7155-7167 range.
    #   For more than three hours the model kept referencing 7150 as the call wall, holding the anchor too low.
    #
    #   Fix: once spot holds more than 2pt above upper_wall,
    #   search upward for the next large-OI call strike as the new wall,
    #   and shift the anchor up to the weighted center of the new wall and P_energy.
    #
    #   Symmetric logic: when spot breaks more than 2pt below lower_wall, search downward for a new wall.

    _wall_migrated = False
    _new_upper_wall = oi_struct.get("upper_wall")
    _new_lower_wall = oi_struct.get("lower_wall")

    if structure in ("call_wall_dominant", "bilateral_cage"):
        _uw = oi_struct.get("upper_wall")
        if _uw and S > _uw + 2.0:
            # spot has decisively cleared the current call wall -> look for a higher GEX peak
            _next_walls = sorted(
                [K for K, v in gex_by_strike.items() if K > S and v > 0],
            )
            if _next_walls:
                _new_upper_wall = _next_walls[0]
                # Correct the anchor: the weighted center of the new wall and the smoothed anchor
                anchor = 0.50 * _new_upper_wall + 0.50 * anchor
                _wall_migrated = True

    if structure in ("put_wall_dominant", "bilateral_cage"):
        _lw = oi_struct.get("lower_wall")
        if _lw and S < _lw - 2.0:
            _next_walls = sorted(
                [K for K, v in gex_by_strike.items() if K < S and v < 0],
                reverse=True,
            )
            if _next_walls:
                _new_lower_wall = _next_walls[0]
                anchor = 0.50 * _new_lower_wall + 0.50 * anchor
                _wall_migrated = True

    if squeeze_breakout:
        # ── v22 revision: hybrid squeeze pricing (no longer a pure momentum formula) ──
        # ── v22 revision: hybrid squeeze pricing (no longer a pure momentum formula) ──
        # Old approach: P_gravity = P_pcp + sign x |mult| x sig_em x 2.5
        # Problem: at flow_z = -7.45 the target was driven to 7079, a wild extrapolation.
        #
        # New approach: a three-way blend
        #   45% squeeze_target (the compressed momentum direction)
        #   35% rnd_mode (the SVI-implied distribution center, the most stable term)
        #   20% P_energy (the OI flow center of mass anchor)
        #
        # flow_z_capped = sign x sqrt(|flow_z|), compressing extreme values:
        #   flow_z=-7.45 → sqrt(7.45)≈2.73 → capped=-2.5
        #   flow_z=-2.5  -> sqrt(2.5)~=1.58  -> capped=-1.58 (a normal squeeze)
        # v23: direction comes from _flow_z (consistent with the squeeze trigger signal);
        #      the old version used sign(squeeze_multiplier), which gave the wrong direction when sq_mult and _flow_z disagreed
        if abs(_flow_z) > 0.1:
            direction = float(np.sign(_flow_z))
        else:
            direction = float(np.sign(squeeze_multiplier))
        _fz_price = direction * float(np.sqrt(abs(_flow_z)))
        _fz_price = float(np.clip(_fz_price, -2.5, 2.5))
        squeeze_target = P_pcp + _fz_price * sig_em * 0.45

        if rnd is not None:
            P_gravity = (0.45 * squeeze_target
                         + 0.35 * rnd["rnd_mode"]
                         + 0.20 * float(P_energy))
            _rnd_w = 0.35
        else:
            P_gravity = (0.60 * squeeze_target
                         + 0.40 * float(P_energy))
            _rnd_w = 0.0
        structure = "SQUEEZE_BREAKOUT"
    else:
        P_gravity = anchor + net_offset
        if last_stable and not last_stable.get("locked") and "P_gravity" in last_stable:
            # v23: the weight on the historical average adapts to the regime
            #   PIN / VOL_CRUSH: 50% history (stable pinning, smoothing is meaningful)
            #   NEUTRAL with directional drift: 70% new value (cuts 5-8pt of lag)
            #   gap / RISK_OFF / BREAKOUT: 95% new value (fast response, never pulled back by a stale anchor)
            _prev_regime = _last_regime_now
            if _is_gap_open or _prev_regime in ("SQUEEZE_DOWN", "RISK_OFF", "BREAKOUT", "SQUEEZE_UP"):
                _hist_w = 0.05   # almost no history
            elif _prev_regime in ("PIN", "VOL_CRUSH"):
                _hist_w = 0.50   # calm day: strong smoothing
            else:
                # NEUTRAL: scale by implied_move_used - the more price moves, the lower the history weight
                _imu = min(implied_move_used, 1.0)
                _hist_w = float(np.clip(0.50 - _imu * 0.30, 0.20, 0.50))
            P_gravity = (1.0 - _hist_w) * P_gravity + _hist_w * float(last_stable.get("P_gravity", P_gravity))
        _rnd_w = 0.0

    # ── v27: tiered RND architecture (replaces the v22 mode blend) ──
    #
    #   Core principle: OI/GEX is the cause, RND is the effect
    #     - under a PIN regime rnd_mode ~= spot -> blending gives P_gravity ~= spot -> no predictive power
    #     - at the old weight rnd_w=0.85 the Fix D/E wall_pull was completely drowned out by the RND
    #
    #   Three tiers:
    #     tier 1 (normal day): pure OI/GEX, the RND only supplies the q05-q95 physical bound
    #     tier 2 (abnormal day): the OI anchor has failed, the RND supplies a limited directional correction (<=30%)
    #     tier 3 (squeeze): keep the original three-way blend (handled above, never reaches this block)
    #
    #   Abnormal-day conditions: gap open / SVI numerical collapse / butterfly CRITICAL

    _rnd_range90     = float(rnd.get("rnd_range_90", 200.0) or 200.0) if rnd else 200.0
    _rnd_kurt_v      = float(rnd.get("rnd_kurt",    3.0)    or 3.0)   if rnd else 3.0
    _rnd_range_ratio = _rnd_range90 / max(2.0 * sig_em, 1.0)
    # _use_rnd_mean: retained as a diagnostic field only (it no longer drives the center selection, see below)
    _use_rnd_mean    = (
        rnd is not None
        and _rnd_kurt_v > 4.0
        and _rnd_range_ratio > 1.5
        and rnd.get("rnd_mean") is not None
    )
    # ── v31-fix: loss function consistency (modeling doc sections 8.3 / 8.5) ──
    #
    #   The target is a continuous closing forecast evaluated by MAE, so the optimal point estimator is the MEDIAN,
    #   not the mode (optimal under 0-1 loss / pin buckets) and not the mean (optimal under RMSE).
    #   On a skewed RND the mode/median/mean can differ by 0.3-0.5 sigma, so feeding the mode into
    #   close_pred, as the old version did, was a systematic loss-function mismatch.
    #
    #   The doc positions the mode as the "most likely settlement zone / pin magnet" (model A, strike magnet)
    #   and treats the median as an independent quantile output. The split used here:
    #     _rnd_center  -> median (feeds the continuous forecast close_pred / P_gravity correction)
    #     _rnd_bucket  -> mode   (feeds pin-bucket / magnet scoring, reported separately)
    _rnd_center = rnd["rnd_median"] if rnd else P_pcp
    _rnd_bucket = rnd["rnd_mode"]   if rnd else P_pcp

    if rnd is not None and not squeeze_breakout:
        _oi_anchor_failed = (
            _is_gap_open
            or _svi_degenerate
            or (butterfly_zone and butterfly_zone.get("butterfly_signal") == "CRITICAL")
        )

        if _oi_anchor_failed:
            # Tier 2: limited correction on an abnormal day (the OI anchor has failed, allow the RND up to 30% weight)
            _rnd_w    = 0.30
            P_gravity = (1.0 - _rnd_w) * P_gravity + _rnd_w * _rnd_center
            print(f"  [v27] abnormal-day RND correction (30%): "
                  f"{'gap' if _is_gap_open else 'SVI collapse' if _svi_degenerate else 'butterfly CRITICAL'}")
        else:
            # Tier 1: normal day, the RND does not enter P_gravity and serves only as signal monitoring
            _rnd_w = 0.0
            _rnd_divergence = P_gravity - _rnd_center
            if abs(_rnd_divergence) > sig_em * 0.5:
                _div_dir = "OI above market" if _rnd_divergence > 0 else "OI below market"
                print(f"  [v27] RND divergence {_div_dir}: "
                      f"P_gravity={P_gravity:.1f}  rnd_center={_rnd_center:.1f}  "
                      f"Δ={_rnd_divergence:+.1f}pt")

        # Safety bound (applied in all cases): clip when the OI forecast flies outside the RND q05-q95
        _safe_lo    = rnd["rnd_q05"]
        _safe_hi    = rnd["rnd_q95"]
        _pre_clip   = P_gravity
        P_gravity   = float(np.clip(P_gravity, _safe_lo, _safe_hi))
        if abs(P_gravity - _pre_clip) > 1.0:
            print(f"  [v27] safety bound triggered: {_pre_clip:.1f} -> clip[{_safe_lo:.1f},{_safe_hi:.1f}]")
    else:
        _rnd_w = 0.0

    P_gravity   = round(P_gravity, 2)
    energy_bias = round(P_gravity - P_energy, 2)

    # v27: lower/upper now use RND quantiles (a more accurate interval estimate than +/- sigma)
    _lower = round(rnd["rnd_q05"], 2) if rnd else round(P_gravity - sig_em, 2)
    _upper = round(rnd["rnd_q95"], 2) if rnd else round(P_gravity + sig_em, 2)
    # RND divergence magnitude (exported in the result dict)
    _rnd_divergence_out = round(P_gravity - float(_rnd_center), 2) if rnd else 0.0

    result = {
        # ── Core prices ───────────────────────────────────────
        "spot":            round(S, 2),
        "t_min":           round(t_minutes, 1),
        "P_pcp":           round(P_pcp, 2),
        "P_energy":        round(float(P_energy), 2),
        "P_pin":           round(float(P_pin), 2),
        "P_gex_flip":      round(float(P_gex_flip), 2),
        "P_gravity":       P_gravity,
        "lower":           _lower,
        "upper":           _upper,
        # ── Time / volatility parameters ──────────────────────
        "alpha":           round(alpha, 3),
        "K_lo":            round(K_lo, 1),
        "K_hi":            round(K_hi, 1),
        "sigma_em":        round(sig_em, 2),
        "atm_iv":          round(atm_iv, 4),
        "dynamic_scale":   round(DYNAMIC_SCALE, 5),
        # ── Skew ──────────────────────────────────────────────
        "iv_call_25d":     round(iv_call_25d, 4) if iv_call_25d else None,
        "iv_put_25d":      round(iv_put_25d, 4)  if iv_put_25d  else None,
        "skew":            round(float(skew_raw), 4)    if skew_raw    is not None else None,
        "skew_excess":     round(float(skew_excess), 4) if skew_excess is not None else None,
        "skew_signal":     skew_signal,
        "skew_pull":       round(skew_pull, 2),
        "iv_tail_put":     round(iv_tail_put, 4),
        "iv_tail_call":    round(iv_tail_call, 4),
        "tail_skew":       round(tail_skew, 4),
        "path_corr":       round(path_corr, 2),
        # ── GEX structure ─────────────────────────────────────
        "net_gex_val":     round(net_gex_val, 6),
        "gex_regime":      net_gex_sign,
        # ── v13: OI structure identification ──────────────────
        "oi_structure":    structure,
        "upper_wall":      round(oi_struct["upper_wall"], 0) if oi_struct["upper_wall"] else None,
        "lower_wall":      round(oi_struct["lower_wall"], 0) if oi_struct["lower_wall"] else None,
        "cage_width":      round(oi_struct["cage_width"], 0) if oi_struct["cage_width"] else None,
        "wall_asymmetry":  oi_struct["asymmetry"],
        # ── Greek components ──────────────────────────────────
        "charm_offset":    round(charm_final, 2),
        "charm_net_delta": round(charm_net_delta, 4),
        "vanna_offset":    round(vanna_offset, 2),
        "vomma_offset":    round(vomma_offset, 2),
        # ── net_offset decomposition ──────────────────────────
        "pin_pull":        round(pin_pull, 2),
        "energy_pull":     round(energy_pull, 2),
        "gex_pull":        round(gex_pull, 2),
        "tail_offset":     round(tail_offset, 2),
        "net_offset":      round(net_offset, 2),
        "bias_correction": round(bias_correction, 2),   # direction 1: residual feedback correction
        "residuals_buf":   residuals_buf,                # direction 1: residual buffer for the next round's EMA
        "squeeze_history": squeeze_history,              # v22: rolling z-score history
        "flow_z":          round(float(_flow_z), 3),    # v22: current flow z-score
        "squeeze_z_trigger": 2.0,                        # v22: z-score trigger threshold (fixed)
        "P_gex_flip_valid": P_gex_flip_valid,            # v22: GEX flip validity flag
        "rnd_weight":      round(_rnd_w, 3),             # v27: 0 = normal day, pure OI; 0.30 = abnormal day
        "rnd_divergence":  _rnd_divergence_out,           # v27: P_gravity - rnd_center (divergence signal)
        "energy_bias":     energy_bias,
        "liq_decay":       round(liq_decay, 3),
        "anchor":          round(anchor_out, 2),         # Fix3: EMA-smoothed anchor (carried forward)
        "wall_migrated":   _wall_migrated,               # Fix5: whether a wall migration happened this round
        # ── Metadata ──────────────────────────────────────────
        "energy_well_lo":  round(min(energy_strikes) if energy_strikes else P_energy, 0),
        "energy_well_hi":  round(max(energy_strikes) if energy_strikes else P_energy, 0),
        "valid_pairs":     len(pcp_results),
        "has_real_oi":     has_real_oi,
        "gex_strikes":     len(gex_by_strike),
        "energy_nodes":    len(energy_strikes),
        "vol_surface_pts": vol_surface_pts,
        "svi_greeks_count": svi_greeks_count,   # number of strikes where the SVI g(k) correction applied
        # ── v14: aggressive flow / squeeze state ──────────────
        "agg_flow":                    round(float(agg_flow), 2),
        "squeeze_multiplier":          round(float(squeeze_multiplier), 4),
        "squeeze_breakout":            squeeze_breakout,
        "squeeze_direction":           int(squeeze_direction),                # v23: +1/-1/0, direction taken from flow_z
        "last_squeeze_t_min":          (round(float(_new_last_sq_t), 1)       # v23: cooldown timestamp (passed through)
                                        if _new_last_sq_t is not None else None),
        "effective_squeeze_threshold": round(float(effective_squeeze_threshold), 3),  # v18
        "gex_flow_dampen":             round(float(gex_flow_dampen), 4),
        # ── v19: SVI-JW volatility structure parameters ───────
        # p_t = put wing slope, c_t = call wing slope (SVI-JW definition, iv^2 space)
        # wing_diff_norm = (c_t-p_t)/v_t = 2*b*rho/atm_iv^2 (normalized across days)
        #   < -0.1  -> put wing dominates (bearish)
        #   ~= 0    -> symmetric smile (choppy)
        #   > +0.05 -> call wing bid up (squeeze warning)
        # arb_cond1 approaching 4.0 -> butterfly arbitrage boundary -> gamma squeeze warning
        "svi_v_t":        round(svi_params["v_t"],    6) if svi_params else None,
        "svi_psi_t":      round(svi_params["psi_t"],  6) if svi_params else None,
        "svi_pt":         round(svi_params["p_t"],    6) if svi_params else None,
        "svi_ct":         round(svi_params["c_t"],    6) if svi_params else None,
        "svi_rho":        round(svi_params["rho"],    4) if svi_params else None,
        "svi_wing_ratio": round(svi_params["wing_ratio"], 3) if svi_params else None,
        "svi_k_star":     round(P_pcp * np.exp(svi_params["k_star"]), 2) if svi_params else None,
        "svi_arb_free":   svi_params["is_arb_free"]       if svi_params else None,
        "svi_arb_cond1":  round(svi_params["arb_cond1"], 3) if svi_params else None,
        # ── v19: butterfly health diagnostics (analytic g(k) scan) ──
        # min_gk is the minimum of g(k) within [K_lo, K_hi]
        # butterfly_signal: SAFE / CAUTION / CRITICAL
        # CRITICAL = butterfly arbitrage exists on the surface, i.e. a dealer gamma-hedging instability warning
        "butterfly_signal": butterfly_zone["butterfly_signal"] if butterfly_zone else None,
        "butterfly_ok":     butterfly_zone["butterfly_ok"]     if butterfly_zone else None,
        "min_gk":           round(butterfly_zone["min_gk"],    6) if butterfly_zone else None,
        "min_gk_K":         butterfly_zone["min_gk_K"]         if butterfly_zone else None,
        "g_atm":            round(butterfly_zone["g_atm"],     6) if butterfly_zone else None,
        # v19-fix3: raw SVI parameters stored in last_stable for the next round's EMA (not printed)
        "svi_params_smooth":   svi_params_smooth_out,                # raw Kalman parameters (carried forward)
        "svi_kf_state":     kf_state_out,                      # Kalman posterior state (variance P)
        # ── v21: full RND distribution ────────────────────────
        # Source: direct g(k) integration with no Black-Scholes step (second priority in the design doc)
        # rnd_range_90 = the market-implied 90% move range (q95-q05), cross-validating sig_em
        "rnd_mode":         rnd["rnd_mode"]       if rnd else None,
        "rnd_median":       rnd["rnd_median"]     if rnd else None,
        "rnd_q05":          rnd["rnd_q05"]        if rnd else None,
        "rnd_q25":          rnd["rnd_q25"]        if rnd else None,
        "rnd_q75":          rnd["rnd_q75"]        if rnd else None,
        "rnd_q95":          rnd["rnd_q95"]        if rnd else None,
        "rnd_mean":         rnd["rnd_mean"]       if rnd else None,
        "rnd_skew":         rnd["rnd_skew"]       if rnd else None,
        "rnd_kurt":         rnd["rnd_kurt"]       if rnd else None,
        "rnd_left_tail":    rnd["rnd_left_tail"]  if rnd else None,
        "rnd_right_tail":   rnd["rnd_right_tail"] if rnd else None,
        "rnd_range_90":     rnd["rnd_range_90"]   if rnd else None,
        "rnd_iqr":          rnd["rnd_iqr"]        if rnd else None,
        # ── v21: IV-RV / straddle decay ──────────────────────
        "realized_move":      round(realized_move,     2),
        "implied_move_used":  round(implied_move_used, 3),
        "iv_ema":             round(iv_ema,            4),
        "vrp_proxy":          round(vrp_proxy,         4),
        "vol_regime":         vol_regime,
        "open_price":         round(open_price,        2),
        # ── v21: rho directional bias ─────────────────────────
        "rho_pull":           round(rho_pull,          3),
        # ── v21: put/call volume statistics ───────────────────
        "pc_volume_ratio":    round(pc_volume_ratio, 3),
        "aggr_pc_ratio":      round(aggr_pc_ratio, 3),    # Fix5: aggressive put/call buying
        "call_volume":        _total_call_vol,
        "put_volume":         _total_put_vol,
        "otm_call_vol":       otm_call_vol,
        "otm_put_vol":        otm_put_vol,
        "volume_magnet":      volume_magnet_K,
        "call_volume_magnet": call_volume_magnet,
        "put_volume_magnet":  put_volume_magnet,
        "locked":          False,
        # v23: additional diagnostic fields
        "gap_sigma":       round(float(_gap_sigma), 2),
        "is_gap_open":     _is_gap_open,
        "svi_degenerate":  _svi_degenerate,
        # ── v25: structural bias coefficients ─────────────────────
        # struct_bearish : put wing premium strength x how overwhelming the OI P/C ratio is (0 to 1)
        # struct_bullish : call wing premium strength x how overwhelming the OI C/P ratio is (0 to 1)
        # struct_bias    : net directional bias (-1 = extremely bearish, +1 = extremely bullish)
        # pc_oi_ratio    : put/call ratio at the OI level (>1 = put dominated)
        # oi_gravity_skew: directional shift of the OI center of mass (negative = heavier put-side pressure)
        "struct_bearish":  round(struct_bearish,  3),
        "struct_bullish":  round(struct_bullish,  3),
        "struct_bias":     round(struct_bias,     3),
        "pc_oi_ratio":     round(pc_oi_ratio,     3),
        "oi_gravity_skew": round(float(oi_gravity_skew), 1),
        "struct_gex_mult": round(_struct_gex_mult, 3),
        "struct_skw_mult": round(_struct_skw_mult, 3),
        # ── v26: fields added by Fix A / Fix C ────────────────────
        "flip_side_history": _flip_side_hist,                         # Fix A: carry-forward
        "flip_dist_sigma_hist": _flip_dist_hist,                      # v21 P1: carry-forward
        "rho_history":       rho_history,                              # v21 P5: carry-forward
        "rnd_use_mean":    bool(_use_rnd_mean) if rnd else False,     # Fix C: whether the mean replaced the mode
        "rnd_center":      round(float(_rnd_center), 2) if rnd else None,  # Fix C: the center actually blended in
        # ── v26: Fix D ────────────────────────────────────────────
        "call_wall_magnet": bool(_call_wall_magnet) if structure == "call_wall_dominant" else False,
        "put_wall_magnet":  bool(_put_wall_magnet)  if structure == "put_wall_dominant"  else False,
    }

    # v22: market_regime depends on several fields of result, so it is computed after the dict is built
    # last_regime is passed in for the POST_SHOCK_REBALANCE check
    result["last_regime"] = last_stable.get("market_regime", "NEUTRAL") if last_stable else "NEUTRAL"
    result["market_regime"] = classify_market_regime(result)

    # ── v26: closing forecast rewritten as an MM equilibrium formula ──
    #
    #   Core paradigm: the close is the solution of a three-force game
    #     (1) where the MM wants to go -> P_mm_eq (net dealer delta = 0)
    #     (2) where the MM can go -> P_pin (what it can defend) + P_quote_magnet (explicit commitment)
    #     (3) how much further aggressors can push -> flow_target during a squeeze_breakout
    #
    #   Time weighting: morning - OI is untrustworthy -> the RND dominates
    #                   midday  - OI is the core signal -> mm_eq + pin dominate
    #                   late    - quotes are an explicit commitment -> quote_magnet takes over
    #
    #   Loss-of-control gates: a leaking wall -> down-weight P_pin on that side
    #                          squeeze active -> down-weight every static anchor to make room for momentum
    #                          MM out of control -> discount the confidence

    _rng90_v   = float(result.get("rnd_range_90") or 200)
    _kurt_v    = float(result.get("rnd_kurt")     or 3.0)
    _gex_r     = result.get("gex_regime", "positive")
    _m_regime  = result.get("market_regime", "NEUTRAL")
    _vol_r     = result.get("vol_regime",   "NEUTRAL")
    _t         = t_minutes
    _rnd_ctr_v = float(_rnd_center) if rnd else float(P_pcp)

    # ── v30 Fix-9b: lag correction of the structural criterion P_mm_eq ──
    # The old version (Fix-9) used a t < 240 time window, assuming "mornings are unstable, afternoons are stable".
    # Three days of backtests showed the assumption is wrong:
    #   - 5/6 was an uptrend day; by t=340 in the morning RealMove was already 0.73 sigma (a large move)
    #     -> the time window disabled Fix-9 and the P_mm lag correction was missed
    #   - 5/7 spiked first and then sold off; at t=270 in the morning RealMove was 0.10 sigma (almost flat)
    #     -> the time window enabled Fix-9, but spot was just opening-spike noise, so pulling P_mm made it worse
    #
    # The new version uses RealMove/sig_em as a measure of how committed the spot direction is:
    #   spot has traveled >= 0.5 sigma -> genuine direction -> trust spot and pull P_mm
    #   spot is still chopping within +/-0.5 sigma -> noise -> do not let spot mislead, keep the raw P_mm
    #
    # 5/7 validation: AM 13/13 no trigger (avoids being misled by the morning overshoot),
    #          PM 15/15 all trigger (identical to the original Fix-9 PM behavior, keeping the improvement)
    # 5/6 validation: triggers progressively from t=340 (6/10 fires in the morning), following the uptrend
    #
    # Trigger conditions (all must hold):
    #   1) P_mm sits more than 0.8 sigma below spot (clear lag)
    #   2) not a gap open (gap_open has its own protection)
    #   3) RealMove >= 0.5 x sig_em (spot has shown direction)  <- newly added
    # Pull magnitude: 40% of the excess beyond 0.8 sigma (conservative, never crosses spot)
    _P_mm_raw    = float(P_mm_eq)
    _mm_lag      = _P_mm_raw - S
    _lag_thr     = 0.8 * float(sig_em)
    _rmove_ratio = (realized_move / sig_em) if sig_em > 1.0 else 0.0
    _spot_committed = (_rmove_ratio >= 0.5)
    if (_mm_lag < -_lag_thr
            and not _is_gap_open
            and _spot_committed):
        # v10 Fix-3: adjustment to the P_mm_eq lag compensation
        #   original Fix-9: pull back 40% (over-compensation)
        #   v10 change: pull back 25% (conservative)
        #   Rationale: the logs show P_mm_eq sits 35-55pt from spot all day, which is structural rather than short-term lag
        _pull_amt  = 0.25 * abs(_mm_lag + _lag_thr)  # changed from 0.4 to 0.25
        _P_mm_adj  = _P_mm_raw + _pull_amt
    else:
        _P_mm_adj  = _P_mm_raw
    P_mm_eq = _P_mm_adj

    # ── v7 Patch C: confidence formula rewritten (calibrated on the 5/7 backtest) ──
    #
    #   Background (found in the 5/7 backtest):
    #     the old v6 formula _conf_rng = clip((120 - rng90) / 60, 0, 1) used an absolute threshold,
    #     giving conf=0 on a normal day with sigma=34pt (rng90 was generally 130-200pt)
    #     and conf=1 in the late session with sigma=8pt (rng90 naturally decays below 40pt).
    #     As a result ConfDamp fired 80% of the time on 5/7, dragging an accurate raw_pred toward
    #     P_energy (a lagging follower of spot) and systematically adding +20pt of error.
    #
    #   v7 fix: normalize as a percentage of spot (dimensionless, comparable across volatility regimes)
    #     sig_pct = sig_em / spot x 100   (sigma as a percentage of spot, typically 0.1-0.6% for 0DTE)
    #     rng_pct = rng90 / spot x 100    (the RND 90% range, typically 0.7-2.7%)
    #
    #   Parameter calibration (measured on 5/7, covering the IV 13-20% range):
    #     sig_pct < 0.25%  -> conf_vol=1.0 (sigma_em has tightened, the forecast is trustworthy)
    #     sig_pct > 0.55%  -> conf_vol=0.0 (IV is elevated, confidence should be low anyway)
    #     rng_pct < 1.10%  -> conf_rng=1.0 (a tight RND)
    #     rng_pct > 2.50%  -> conf_rng=0.0 (fat-tailed RND / pathological SVI)
    #
    #   Combined: conf_base = conf_vol x conf_rng x conf_kurt
#     5/7 expectation: 0.05-0.20 in the morning (ConfDamp still fires), 0.50-1.00 late (no trigger)
    # v10 Fix-2: confidence parameter tuning (the logs showed conf=0.0% all day)
    #   The old parameters were too strict: sigma% > 0.55 -> conf_vol=0, rng% > 2.5 -> conf_rng=0
    #   Result: the product of the three was 0, discarding all model information
    #   
    #   v10 fix:
    #     1) loosen the thresholds by 20% (sigma: 0.55->0.65, rng: 2.5->2.8, kurt: 3.5->4.0)
    #     2) add floors (vol/rng at least 5-10%, kurt unchanged)
    #     3) so that even in a volatile market 50-100% of the base confidence survives
    _sig_pct_v = float(sig_em) / max(float(P_pcp), 1.0) * 100.0
    _rng_pct_v = float(_rng90_v) / max(float(P_pcp), 1.0) * 100.0

    _conf_vol  = float(np.clip((0.65 - _sig_pct_v) / 0.40, 0.05, 1.0))  # loosened 0.55->0.65, floor 5%
    _conf_rng  = float(np.clip((2.80 - _rng_pct_v) / 1.60, 0.10, 1.0))  # loosened 2.5->2.8, floor 10%
    _conf_kurt = float(np.clip((4.0  - _kurt_v)    / 1.2,  0.00, 1.0))  # loosened 3.5->4.0
    _confidence_base = float(_conf_vol * _conf_rng * _conf_kurt)

    # Diagnostic print (logs the three factors each round to help with tuning)
    print(f"  [v7 ConfBase] σ%={_sig_pct_v:.2f} (vol={_conf_vol:.2f}) "
          f"rng%={_rng_pct_v:.2f} (rng={_conf_rng:.2f}) "
          f"kurt={_kurt_v:.2f} (k={_conf_kurt:.2f}) → base={_confidence_base:.3f}")

    # ── Time-weighted base weights (qm, mm, pin, rnd) ────────────
    # v27 Fix-2 redesign:
    #   1) sharply raise the midday MM weight (30% -> 50%) and demote the RND to a support role
    #   2) keep 40% MM in the morning too (OI is no longer treated as completely useless)
    #   3) RND-as-sanity-gate: if P_mm_eq falls inside the plausible [q05, q95] band,
    #      the RND drops further to 10% and MM rises to 55% (trusting P_mm_eq)
    if _t < 30:
        # Final 30 minutes: quotes are now an explicit commitment
        _w_qm, _w_mm, _w_pin, _w_rnd = 0.50, 0.30, 0.15, 0.05
    elif _t < 90:
        # 30-90 min: the quote signal starts to be credible
        _w_qm, _w_mm, _w_pin, _w_rnd = 0.20, 0.45, 0.25, 0.10
    elif _t < 240:
        # Midday 90-240 min: MM dominates, the RND is only a sanity check
        _w_qm, _w_mm, _w_pin, _w_rnd = 0.00, 0.50, 0.30, 0.20
    else:
        # Morning >240 min: MM is still valid (dealer positioning matters today), the RND still carries weight
        _w_qm, _w_mm, _w_pin, _w_rnd = 0.00, 0.40, 0.20, 0.40

    # v28 Fix-6: RND-as-sanity-gate + a P_mm_eq distance gate
    # Problem with the original v27 Fix-2: it trusted P_mm_eq simply for falling inside [q05,q95],
    # but on a trend day P_mm_eq can sit 1-2 sigma from spot and stay frozen all day (OI lag).
    # Letting the RND push MM up to 81% then amplifies the error.
    #
    # New condition: P_mm_eq must be within 0.8 sigma of spot before its weight is raised.
    # If P_mm_eq is too far away, the RND keeps its original weight as a pull-back buffer.
    _q05_v = float(result.get("rnd_q05", _rnd_ctr_v - 100)) if rnd else _rnd_ctr_v - 100
    _q95_v = float(result.get("rnd_q95", _rnd_ctr_v + 100)) if rnd else _rnd_ctr_v + 100
    _mm_spot_dist = abs(float(P_mm_eq) - S)
    _mm_near_spot = _mm_spot_dist < 0.8 * float(sig_em)   # trust P_mm only within 0.8 sigma
    if _q05_v <= float(P_mm_eq) <= _q95_v and _t < 240 and _mm_near_spot:
        # The MM anchor is plausible and hugs spot -> the RND yields to MM
        _excess  = _w_rnd * 0.5     # transfer 50% of the RND weight to MM
        _w_rnd  *= 0.5
        _w_mm   += _excess

    # ── v21 Patch 2: P_mm_eq distance decay (stops a far-away MM anchor from dragging the forecast) ──
    #   v22 upgrade: multi-signal staleness gate
    #
    #   v21 problem (found in the 5/7 backtest):
    #     5/7 was a down day: spot spiked to 7380 in the morning and fell back to close at 7337.
    #     P_mm_eq held steady at 7310-7320 all day (correctly predicting the final settlement zone).
    #     The v21 pure distance decay treated P_mm as a stale anchor -> close_pred was pushed back toward spot
    #     => the 5/7 11:00 error flipped from +7pt to +37pt.
    #
    #   Core problem: when P_mm is far from spot, distance alone cannot tell you why
    #     - 5/7: P_mm was far but leading (it predicted spot would fall back) -> should not decay
    #     - 5/11: P_mm was far because it was stale (spot kept rising away from the OI anchor) -> should decay
    #
    #   v22 fix: a multi-signal staleness gate
    #     Require at least 2 momentum signals confirming that P_mm is stale:
    #       (1) |flow_z| > 2      - an aggressive squeeze flow
    #       (2) momentum regime   - BREAKOUT / SQUEEZE_UP/DOWN / RISK_OFF
    #       (3) implied_move > 1.5 - spot has strongly committed to a direction (>1.5 sigma from the open)
    #       (4) rho agrees with the P_mm deviation - the vol surface also points the way spot went
    #     Without confirmation, P_mm keeps its full weight (trusting the leading signal).
    #     5/7 11:00 validation: 0/4 signals -> no decay, close_pred preserved
    #     5/11 validation (expected): 3-4/4 signals -> decay triggers
    _mm_stale_signals = 0
    if abs(_flow_z) > 2.0:
        _mm_stale_signals += 1   # aggressive squeeze
    if _m_regime in ("BREAKOUT", "SQUEEZE_UP", "SQUEEZE_DOWN", "RISK_OFF"):
        _mm_stale_signals += 1   # momentum regime
    if implied_move_used > 1.5:
        _mm_stale_signals += 1   # spot has committed to a direction
    if svi_params and abs(float(svi_params["rho"])) > 0.2:
        _rho_dir       = float(np.sign(float(svi_params["rho"])))
        _spot_from_mm  = float(np.sign(S - float(P_mm_eq)))  # +1 if spot is above P_mm
        # rho positive (call wing expensive) and spot above P_mm -> the vol surface agrees with the deviation
        # rho negative (put wing expensive) and spot below P_mm -> same
        if _rho_dir * _spot_from_mm > 0:
            _mm_stale_signals += 1

    _mm_far_from_spot = abs(S - float(P_mm_eq)) > 1.0 * float(sig_em)

    if _mm_stale_signals >= 2 and _mm_far_from_spot:
        # Multiple signals confirm P_mm is stale -> apply the Gaussian distance decay
        _mm_decay = float(np.exp(-((S - float(P_mm_eq)) / (2.0 * max(sig_em, 1.0))) ** 2))
        if _mm_decay < 0.95 and _w_mm > 0:
            _w_mm_old = _w_mm
            _w_mm_loss = _w_mm * (1.0 - _mm_decay)
            _w_mm     *= _mm_decay
            _w_rnd    += _w_mm_loss
            if _mm_decay < 0.7:
                print(f"  [v22 P2] P_mm stale on multiple signals (stale={_mm_stale_signals}/4, "
                      f"dist={(S-float(P_mm_eq))/max(sig_em,1.0):+.2f}σ): "
                      f"_w_mm {_w_mm_old:.3f}→{_w_mm:.3f} (decay={_mm_decay:.3f})")

    # quote_magnet unavailable -> return its weight to mm_eq
    if P_quote_magnet is None:
        _w_mm += _w_qm
        _w_qm  = 0.0
        _P_qm  = float(P_mm_eq)   # placeholder; its weight is 0 so it cannot affect the result
    else:
        _P_qm  = float(P_quote_magnet)

    # ── Leaking-wall gate: P_pin is down-weighted linearly with defens ──
    # v28 Fix-7: previously a fixed 30% was kept (binary); now it scales with the defens value.
    # defens <= 0    -> pin_keep=0   (the wall has fallen, the pin is invalid)
    # defens = 0.15  -> pin_keep=0.5 (the wall is half held, the pin is half trusted)
    # defens >= 0.3  -> pin_keep=1.0 (the wall is holding, no down-weighting)
    #
    # ── v22 Patch 3: pin-to-wall distance test + spot commitment test ──
    #
    #   v21 only checked |pin - wall| < 0.5 sigma, i.e. "is the pin hugging the leaking wall"
    #   v22 additionally checks whether spot has genuinely crossed the wall (>1 sigma)
    #
    #   Logic:
    #     - pin hugs the leaking wall AND spot is still near the wall -> the leak risk is real, down-weight the pin
    #     - pin is far from the leaking wall OR spot has decisively crossed it (>1 sigma) -> the pin is an independent signal, keep its weight
    #
    #   5/7 11:30 validation:
    #     lower_wall=7360 leaking, pin=7375, spot=7374
    #     |pin-wall|=15pt=0.62 sigma (>0.5 sigma, the pin is not hugging the wall)
    #     spot-wall=14pt=0.58 sigma (<1 sigma, spot has not really crossed)
    #     => the leak down-weighting should not be skipped (which would overestimate)
    #
    #   5/11 hypothetical (uptrend day):
    #     lower_wall=7395 leaking, pin=7410, spot=7420
    #     |pin-wall|=15pt but sig_em is smaller, so the ratio > 0.5
    #     spot-wall=25pt=1.25 sigma (>1 sigma, spot has decisively crossed)
    #     => skip the leak down-weighting (the distant pin is independently valid)
    _pin_used  = float(P_pin)
    _u_defens  = float(wall_defens.get("upper_defens", 10.0))
    _l_defens  = float(wall_defens.get("lower_defens", 10.0))
    _u_wall_K  = oi_struct.get("upper_wall")
    _l_wall_K  = oi_struct.get("lower_wall")

    if wall_defens["upper_leaking"] and _pin_used > S:
        _pin_far_from_uwall = (_u_wall_K is not None
                                and abs(_pin_used - float(_u_wall_K)) >= 0.5 * sig_em)
        _spot_thru_uwall    = (_u_wall_K is not None
                                and (float(_u_wall_K) - S) > 1.0 * sig_em)   # spot is far below the upper wall
        # Only treat the pin as an independent signal when it is far from the wall AND spot is far from the wall
        if _pin_far_from_uwall and _spot_thru_uwall:
            pass   # the distant pin is independently valid, no down-weighting
        else:
            _pin_keep = float(np.clip(_u_defens / 0.3, 0.0, 1.0))
            _excess   = _w_pin * (1.0 - _pin_keep)
            _w_pin   *= _pin_keep
            _w_mm    += _excess

    if wall_defens["lower_leaking"] and _pin_used < S:
        _pin_far_from_lwall = (_l_wall_K is not None
                                and abs(_pin_used - float(_l_wall_K)) >= 0.5 * sig_em)
        _spot_thru_lwall    = (_l_wall_K is not None
                                and (S - float(_l_wall_K)) > 1.0 * sig_em)   # spot is far above the lower wall
        if _pin_far_from_lwall and _spot_thru_lwall:
            pass   # the distant pin is independently valid, no down-weighting
        else:
            _pin_keep = float(np.clip(_l_defens / 0.3, 0.0, 1.0))
            _excess   = _w_pin * (1.0 - _pin_keep)
            _w_pin   *= _pin_keep
            _w_mm    += _excess

    # ── Squeeze gate: down-weight static anchors to make room for momentum ──
    # v21 Patch 4: on a strong squeeze (|flow_z|>4), cut the MM anchor drag completely
    #
    #   2026-05-11 14:50 observation:
    #     flow_z=+9.23 (SQUEEZE_UP) triggered squeeze_breakout
    #     the old _scale=0.4 still left _w_mm at 40% of its original weight ~= 0.12-0.16
    #     P_mm_eq=7350, spot=7420 -> that 16% weight dragged close_pred down 11pt
    #     final close_pred=7405 vs spot 7421 (the momentum signal was drowned by a static anchor)
    #
    #   Fix: tier the squeeze by strength
    #     very strong |flow_z| >= 4: _w_mm=0 (the MM anchor is void), _w_pin x 0.2
    #                        flow_target distance 0.8 sigma (chase the move more aggressively)
    #     moderate 2 <= |flow_z| < 4: keep the original 0.4 scaling
    if squeeze_breakout:
        _flow_z_abs = abs(_flow_z)
        if _flow_z_abs >= 4.0:
            # Very strong squeeze: the MM anchor is harmful (a distant static reference drags the wrong way)
            _w_qm  = 0.0
            _w_mm_killed = _w_mm
            _w_mm  = 0.0
            _w_pin *= 0.2
            _flow_dir = float(np.sign(squeeze_multiplier))
            _flow_target = float(P_pcp + _flow_dir * sig_em * 0.8)  # more aggressive
            print(f"  [v21 P4] very strong SQUEEZE (|flow_z|={_flow_z_abs:.1f}>=4): "
                  f"MM anchor zeroed (_w_mm {_w_mm_killed:.2f}->0), "
                  f"flow_target={_flow_target:.1f} (dir={_flow_dir:+.0f}, 0.8σ)")
        else:
            # Moderate squeeze: conservative down-weighting
            _scale = 0.4
            _w_qm  *= _scale
            _w_mm  *= _scale
            _w_pin *= _scale
            _flow_dir = float(np.sign(squeeze_multiplier))
            _flow_target = float(P_pcp + _flow_dir * sig_em * 0.5)
        # _w_rnd is kept (the RND remains a useful boundary constraint during a squeeze)
        _used     = _w_qm + _w_mm + _w_pin + _w_rnd
        _w_flow   = max(1.0 - _used, 0.0)
    else:
        _w_flow      = 0.0
        _flow_target = 0.0

    # Morning anomaly: on a gap open, hand the mm_eq / pin / qm weights entirely to the RND
    if _is_gap_open:
        _w_rnd += _w_mm + _w_pin + _w_qm
        _w_mm   = 0.0; _w_pin = 0.0; _w_qm = 0.0

    # Normalization (the gates can leave the weights summing to something other than 1)
    _w_total = _w_qm + _w_mm + _w_pin + _w_rnd + _w_flow
    if _w_total <= 0:
        _w_total = 1.0
        _w_rnd   = 1.0   # everything invalid -> fall back to the RND

    _close_pred = (
        _w_qm   * _P_qm
        + _w_mm  * float(P_mm_eq)
        + _w_pin * _pin_used
        + _w_rnd * _rnd_ctr_v
        + _w_flow * _flow_target
    ) / _w_total

    # ── Dominant-force classification (determined by the largest weight) ──
    _weights = {
        "QM":   _w_qm,    "MM":   _w_mm,
        "PIN":  _w_pin,   "RND":  _w_rnd,
        "FLOW": _w_flow,
    }
    _dominant_key = max(_weights, key=_weights.get)
    _dominant = {
        "QM": "QUOTE_MAGNET", "MM": "MM_EQ",
        "PIN": "PIN", "RND": "RND", "FLOW": "FLOW",
    }[_dominant_key]

    # ── MM-control gating: discount the confidence ────────────────
    # MM out of control = (wall leaking OR squeeze active OR IV spiking OR VRP inverted)
    _mm_in_control = (
        not squeeze_breakout
        and not wall_defens["upper_leaking"]
        and not wall_defens["lower_leaking"]
        and atm_iv < (iv_ema or atm_iv) * 1.05
        and vrp_real > -0.03   # the MM is still collecting theta
    )
    _confidence = round(_confidence_base * (1.0 if _mm_in_control else 0.4), 3)

    # ── v6/v7: low-confidence pull-back toward P_energy (confidence damping) ──
    #
    #   Motivation: when close_conf < 30%, the four anchor weights are diffuse and unstable,
    #   and close_pred is easily dragged in an inexplicable direction by noise. Rather than trust
    #   a low-confidence composite, pull the forecast back toward the flow center of mass P_energy
    #   to reduce intraday chop error.
    #
    #   v7 calibration (based on the measured 5/7 session):
    #     the old v6 cap of 0.80 dragged an accurate morning raw_pred hard toward P_energy
    #     (which follows spot and is a lagging anchor), producing a systematic +20pt error.
    #     Tightened to 0.40: a gentle pull-back at low confidence, leaving raw 60% of the expression.
    #     This is a necessary compromise - a statistical formula cannot distinguish "raw is right by
    #     coincidence" from "raw genuinely leads", so all we can do is lower the cost of being wrong (the pull strength).
    #
    #   Linear interpolation scheme:
    #     confidence >= 0.30 -> untouched (trust the composite)
    #     confidence = 0.15 → 20% pull
    #     confidence <= 0.05 -> 40% pull (the cap)
    #   Formula: pull = clip((0.30 - conf) / 0.30 x 0.40, 0, 0.40)
    #
    #   Skipped when the morning OI is unanchored (_is_gap_open), since a strong RND already dominates
    _PULL_CAP = 0.40   # v7: was 0.80 in v6, which the 5/7 backtest showed to be too aggressive
    _close_pred_pre_damp = _close_pred

    # ── v8 Patch A: directional consistency gate (found in the 5/7 backtest) ──
    #
    #   Motivation: v7 already cut the ConfDamp pull cap to 40%, but at low confidence it still
    #   drags an accurate raw_pred toward P_energy. The 5/7 data revealed a key pattern:
    #   when raw deviates strongly from spot (>1 sigma) while P_energy hugs spot (<0.3 sigma),
    #   raw is in fact a leading signal implied by the P_mm_eq lag, and P_energy is merely
    #   a lagging follower of spot. ConfDamp pulling raw toward P_energy therefore drags a
    #   leading signal toward a lagging anchor, which is systematically harmful.
    #
    #   v9 fix (based on the measured 5/7 backtest):
    #     the two v8 conditions A1+A2 fired far too often during the 5/7 midday (4 of 6 PatchA rounds were A2),
    #     pushing the afternoon MAE from v7=10.60 to v8=12.80 (+2.2pt).
    #
    #     Root cause: on the 5/7 midday, A2 ("fully opposite directions") did not actually mean "raw leads,
    #     P_eng lags"; it meant "a badly lagging P_mm_eq made raw systematically low while P_eng drifted up with spot".
    #     In that case raw is not a leading signal, it is a wrong anchor, and Patch A skipping ConfDamp
    #     simply exposed raw's error.
    #
    #     v9 change: keep only A1 (large same-direction divergence) and drop A2 (opposite directions).
    #     The A2 field is still computed for diagnostics but no longer drives the ConfDamp skip.
    #
    #   Trigger conditions (A1 only):
    #     spot_to_raw and spot_to_eng point the same way
    #     AND |raw - spot| > 1.0 x sig_em (raw deviates from spot by more than 1 sigma)
    #     AND |raw - spot| > 3.0 x |P_eng - spot| (raw deviates at least 3x as much as P_eng)
    #
    #   When triggered: skip ConfDamp entirely (_pull=0).
    #
    #   5/7 measured expectation (over 19+17 rounds):
    #     v8 (A1+A2): full-day MAE=9.55, morning 7.01, afternoon 11.82, PA fired 16 rounds
    #     v9 (A1 only): full-day MAE=9.57, morning 8.34, afternoon 10.67, PA fired 11 rounds
    #   v9 matches v8 overall but restores v7-level afternoon performance (it stops breaking ConfDamp's rescue),
    #   and fires 31% less often (much lower overfitting risk).
    _spot_to_raw = float(_close_pred) - float(S)
    _spot_to_eng = float(P_energy) - float(S)
    _sig_safe    = max(float(sig_em), 1.0)

    _patch_a_A1 = (
        _spot_to_raw * _spot_to_eng > 0
        and abs(_spot_to_raw) > 1.0 * _sig_safe
        and abs(_spot_to_raw) > 3.0 * max(abs(_spot_to_eng), 0.1)
    )
    # A2 is still computed (for diagnostics) but no longer drives the skip in v9
    _patch_a_A2 = (
        _spot_to_raw * _spot_to_eng < 0
        and abs(_spot_to_raw) > 0.7 * _sig_safe
    )
    # v9: only A1 triggers the skip (v8 used A1 or A2; the measured 5/7 session proved A2 harmful)
    _patch_a_fire = _patch_a_A1 and _confidence < 0.30 and not _is_gap_open

    # v10 Fix-1: tiered ConfDamp logic
    #   Very low confidence (<0.15): trust raw fully, no pull (such low conf means the model itself is off)
    #   Low confidence (0.15-0.30): gentle 20% smoothing (raw keeps the lead)
    #   Moderate confidence (>=0.30): standard 40% pull (P_energy can be trusted to rescue)
    if _confidence < 0.15 and not _is_gap_open and not _patch_a_fire:
        _pull = 0.0  # very low confidence: no pull, trust raw
        a2_note = "  [kept, very low confidence]" if _patch_a_A2 else ""
        print(f"  [v10 ConfDamp-verylow] conf={_confidence:.2f}<0.15 -> keeping raw, no pull "
              f"(raw={_close_pred:.1f}, P_energy={float(P_energy):.1f}){a2_note}")
    elif _confidence < 0.30 and not _is_gap_open and not _patch_a_fire:
        _pull = float(np.clip((0.30 - _confidence) / 0.30 * 0.20, 0.0, 0.20))  # gentle 20% pull
        _close_pred = (1.0 - _pull) * _close_pred + _pull * float(P_energy)
        a2_note = "  [A2 diagnostic]" if _patch_a_A2 else ""
        print(f"  [v10 ConfDamp-low] conf={_confidence:.2f}<0.30 -> gentle pull to P_energy {_pull:.0%} "
              f"({_close_pred_pre_damp:.1f}→{_close_pred:.1f}, P_energy={float(P_energy):.1f}){a2_note}")
    elif _confidence >= 0.30 and not _is_gap_open and not _patch_a_fire:
        _pull = float(np.clip((0.30 - _confidence) / 0.30 * _PULL_CAP, 0.0, _PULL_CAP))
        _close_pred = (1.0 - _pull) * _close_pred + _pull * float(P_energy)
        print(f"  [v10 ConfDamp-mid] conf={_confidence:.2f}>=0.30 -> standard pull to P_energy {_pull:.0%} "
              f"({_close_pred_pre_damp:.1f}→{_close_pred:.1f}, P_energy={float(P_energy):.1f})")
    else:
        _pull = 0.0
        if _patch_a_fire:
            print(f"  [v10 PatchA-A1] large same-direction divergence (s->raw={_spot_to_raw:+.1f}, s->eng={_spot_to_eng:+.1f}, sigma={_sig_safe:.0f}pt) "
                  f"-> ConfDamp skipped, keeping raw={_close_pred:.1f}")
            _patch_a_active = True  # mark PatchA-A1 as activated
        else:
            _patch_a_active = False

    # ── Butterfly center: EV-peak scan (modeling doc section 8.5, model A, pin/bucket structure) ──
    #   A butterfly pays most when the close lands in [c-W, c+W], so the peak of the convolution of the
    #   triangular payoff with the RND density is the EV-optimal center - on a skewed density that sits
    #   near the mode, not the median used for the continuous forecast.
    #   The old version used round(close_pred/5), i.e. the median as the butterfly center, which now drifts
    _bfly_W = 20 if sig_em > 25.0 else 15
    if _rnd_cdf_arr is not None:
        # Scan a 5pt grid within +/-1 sigma of the mode (_rnd_bucket) and take the highest butterfly payoff probability
        _c0   = float(_rnd_bucket)
        _grid = np.arange(round((_c0 - sig_em) / 5) * 5,
                          round((_c0 + sig_em) / 5) * 5 + 5, 5.0)
        _evs  = [(_bfly_prob(float(c), _bfly_W), float(c)) for c in _grid]
        _bfly_center = max(_evs, key=lambda x: x[0])[1] if _evs else round(_close_pred / 5) * 5
    else:
        _bfly_center = round(_close_pred / 5) * 5
    _spot_offset = round(S - _close_pred, 1) if t_minutes < 390 else 0.0

    # Entry signal: base conditions + MM in control (gate added in v26)
    _pin_stable = (
        last_stable is not None
        and abs(float(last_stable.get("P_pin", P_pin)) - float(P_pin)) < 5.0
    )
    _is_entry = (
        _confidence >= 0.60
        and abs(_spot_offset) < 10.0
        and _rng90_v < 90.0
        and _kurt_v  < 3.0
        and not _is_gap_open
        and _mm_in_control
    )
    _trade_signal = "ENTRY WINDOW" if _is_entry else "WAIT"

    # P(butterfly payoff): computed exactly from the CDF
    _p_bfly = round(_bfly_prob(_bfly_center, _bfly_W), 3) if _rnd_cdf_arr is not None else 0.0

    result["close_pred"]     = round(_close_pred, 2)
    result["close_conf"]     = _confidence
    result["close_offset"]   = _spot_offset
    result["close_dominant"] = _dominant
    result["trade_signal"]   = _trade_signal
    result["bfly_center"]    = _bfly_center
    result["bfly_W"]         = _bfly_W
    result["bfly_p_win"]     = _p_bfly
    result["pin_stable"]     = _pin_stable
    # v31-fix: pin bucket (modeling doc section 8.5, model A) = the RND mode rounded to 5pt
    #   Kept distinct from the continuous median-based close_pred: the bucket answers "which cell is the most likely pin"
    result["close_bucket"]   = round(float(_rnd_bucket) / 5) * 5 if rnd else None
    result["rnd_bucket"]     = round(float(_rnd_bucket), 2) if rnd else None

    # ── Fields added in v6 ────────────────────────────────────────
    result["P_energy_raw"]      = round(P_energy_raw, 2)         # instantaneous value before smoothing
    result["P_energy_ema"]      = round(float(P_energy), 2)       # smoothed value carried into the next round
    result["energy_bucket"]     = _energy_bucket_cur
    result["energy_streak"]     = _energy_streak
    result["energy_smooth_mode"] = _energy_smooth_mode
    result["pin_prob_poisson"]  = round(pin_prob_poisson, 3)
    result["gamma_rel"]         = round(_gamma_rel, 3)
    result["poisson_pin_active"] = bool(_poisson_pin_active)
    result["close_pred_pre_damp"] = round(float(_close_pred_pre_damp), 2)
    result["conf_damp_pull"]    = round(float(_pull), 3)

    # Added in v7: the three confidence factors (for backtest analysis / formula tuning)
    result["conf_sig_pct"]      = round(_sig_pct_v, 3)
    result["conf_rng_pct"]      = round(_rng_pct_v, 3)
    result["conf_vol_factor"]   = round(_conf_vol, 3)
    result["conf_rng_factor"]   = round(_conf_rng, 3)
    result["conf_kurt_factor"]  = round(_conf_kurt, 3)

    # Added in v8: Patch A directional consistency gate diagnostics
    result["patch_a_fire"]      = bool(_patch_a_fire)
    result["patch_a_A1"]        = bool(_patch_a_A1)
    result["patch_a_A2"]        = bool(_patch_a_A2)
    result["spot_to_raw"]       = round(float(_spot_to_raw), 2)
    result["spot_to_eng"]       = round(float(_spot_to_eng), 2)

    # Fields added in v26 (diagnostics + carry-forward)
    result["P_mm_eq"]            = round(float(P_mm_eq), 2)      # v29: lag correction already applied
    result["P_mm_eq_raw"]        = round(float(_P_mm_raw), 2)    # v29: raw uncorrected value
    result["P_mm_eq_valid"]      = bool(P_mm_eq_valid)
    result["P_quote_magnet"]     = round(float(P_quote_magnet), 2) if P_quote_magnet else None
    result["upper_defens"]       = round(wall_defens["upper_defens"], 3)
    result["lower_defens"]       = round(wall_defens["lower_defens"], 3)
    result["upper_leaking"]      = bool(wall_defens["upper_leaking"])
    result["lower_leaking"]      = bool(wall_defens["lower_leaking"])
    result["mm_in_control"]      = bool(_mm_in_control)
    result["rv_intraday"]        = round(rv_intraday, 4)
    result["vrp_real"]           = round(vrp_real, 4)
    result["spot_history"]       = spot_history    # carry-forward
    result["agg_flow_dw"]        = round(float(agg_flow_dw), 2)
    result["spread_cost"]        = round(float(spread_cost), 2)
    result["spread_cost_norm"]   = round(float(spread_cost_per_depth), 6)
    result["intraday_drift_w"]   = round(float(INTRADAY_W), 3)
    result["close_w_qm"]   = round(float(_w_qm   / _w_total), 3)
    result["close_w_mm"]   = round(float(_w_mm   / _w_total), 3)
    result["close_w_pin"]  = round(float(_w_pin  / _w_total), 3)
    result["close_w_rnd"]  = round(float(_w_rnd  / _w_total), 3)
    result["close_w_flow"] = round(float(_w_flow / _w_total), 3)

    return result

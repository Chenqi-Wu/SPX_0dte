"""Option-chain structure: OI walls, dealer equilibrium, and regime classification."""
import numpy as np

from .config import OI_MIN
from .greeks import bs_greeks

def detect_oi_structure(records, iv_cache, P_pcp, R, T, K_lo, K_hi, sig_em=None):
    """
    Identify the dominant OI structures in the option chain, used to adjust the gravity fusion weights.

    Logic:
      - accumulate OI x Gamma for calls and puts separately within [K_lo, K_hi] (unsigned)
      - find the peak GEX on the call side -> upper_wall (resistance above, dealer short-gamma concentration)
      - find the peak GEX on the put  side -> lower_wall (support below, dealer short-gamma concentration)
      - asymmetry = (call_gex - put_gex) / total; positive means heavier resistance above

    Structure types:
      bilateral_cage      : price sits between two walls, iron-condor signature, very strong pin effect
      call_wall_dominant  : call-side GEX >= 2x put side, many bear call spreads, pressure from above
      put_wall_dominant   : put-side  GEX >= 2x call side, many bull put spreads, support from below
      balanced            : both sides comparable, no clear directional bias
    """
    call_gex = {}
    put_gex  = {}

    for r in records:
        K, otype = r["strike"], r["otype"]
        if not (K_lo <= K <= K_hi):
            continue
        oi = r["oi"]
        if oi <= OI_MIN:
            continue
        iv = iv_cache.get((K, otype))
        if not iv:
            continue
        g = bs_greeks(P_pcp, K, R, T, iv, otype)
        if otype == "C":
            call_gex[K] = call_gex.get(K, 0) + oi * g["gamma"]
        else:
            put_gex[K]  = put_gex.get(K, 0)  + oi * g["gamma"]

    _empty = {"structure": "unknown", "upper_wall": None, "lower_wall": None,
              "cage_width": None, "asymmetry": 0.0,
              "upper_gex": 0.0, "lower_gex": 0.0}

    if not call_gex or not put_gex:
        return _empty

    # v26 fix: upper_wall must sit above spot and lower_wall must sit below spot
    #
    # Original bug: a bare max(call_gex, key=...) could mistake an ITM call (below spot)
    # for the "upper wall", producing an inverted upper_wall < lower_wall.
    # Real case: at spot=7350 the largest ITM call OI sits at 7300 (intrinsic-value cluster),
    # but that is support, not resistance (a call below spot is long gamma -> support).
    #
    # After the directional constraint:
    #   upper_wall = strike with max call GEX above spot (true resistance)
    #   lower_wall = strike with max put  GEX below spot (true support)
    call_gex_above = {K: v for K, v in call_gex.items() if K >= P_pcp}
    put_gex_below  = {K: v for K, v in put_gex.items()  if K <= P_pcp}

    # Fallback: if there is no call OI at all above spot, revert to the full set (rare, extreme gap open)
    _ca = call_gex_above if call_gex_above else call_gex
    _pb = put_gex_below  if put_gex_below  else put_gex

    upper_wall = max(_ca, key=_ca.get)
    lower_wall = max(_pb, key=_pb.get)
    upper_gex  = _ca[upper_wall]
    lower_gex  = _pb[lower_wall]
    total_gex  = upper_gex + lower_gex

    if total_gex <= 0:
        return _empty

    # Double safety: if the direction is still inverted (extreme data), return an empty structure instead of a wrong label
    if upper_wall < lower_wall:
        _empty["asymmetry"]   = round((upper_gex - lower_gex) / total_gex, 3)
        return _empty

    asymmetry   = (upper_gex - lower_gex) / total_gex
    cage_width  = upper_wall - lower_wall
    pcp_in_cage = lower_wall <= P_pcp <= upper_wall

    # v23: the cage width threshold scales with the day's sig_em (high-IV days naturally have wider walls)
    _cage_thresh = max(2.5 * sig_em, 50.0) if sig_em and sig_em > 0 else 100.0
    if pcp_in_cage and cage_width <= _cage_thresh:
        structure = "bilateral_cage"
    elif upper_gex >= lower_gex * 2.0:
        structure = "call_wall_dominant"
    elif lower_gex >= upper_gex * 2.0:
        structure = "put_wall_dominant"
    else:
        structure = "balanced"

    return {
        "structure":   structure,
        "upper_wall":  upper_wall,
        "lower_wall":  lower_wall,
        "cage_width":  cage_width,
        "asymmetry":   round(asymmetry, 3),
        "upper_gex":   upper_gex,
        "lower_gex":   lower_gex,
    }

def _compute_mm_delta_zero(records, intraday_flow, spot_now, P_pcp, R, T,
                            vol_surface, K_lo, K_hi, has_real_oi=True,
                            t_minutes=None):
    """
    Scan candidate spots to find where net dealer delta = 0 (the MM equilibrium point).

    Positioning assumption (industry consensus):
      - historical OI: retail is the net buyer -> dealer is net short -> -OI x delta
      - today's aggressive buys  (C_buy + P_buy) -> dealer gets shorter
      - today's aggressive sells (C_sell + P_sell) -> dealer covers

    Returns (P_mm_eq, valid_flag). Returns (P_pcp, False) when there is no zero crossing.

    intraday_flow: dict (K, otype) -> net_volume (positive = aggressor net buying)

    v30 Fix-10: time-weighted amplification of intraday flow
      Problem: raw intraday flow is only 5-8% of the OI magnitude, so it has almost no effect.
      Solution: weight by (1 - t/390), amplified up to INTRADAY_AMP_MAX=5x.
        - morning (t~=390) amp~=0: too little accumulated flow, rely on OI (avoids noise)
        - midday  (t~=195) amp~=2.5: flow carries ~15-20% weight
        - close   (t~=0)   amp~=5: flow carries ~25-40% weight
      Passing t_minutes=None reverts to the old behavior (amp=1) for backward compatibility.
    """
    if not records:
        return P_pcp, False

    # v30 Fix-10: time-weighted amplification factor
    INTRADAY_AMP_MAX = 5.0
    if t_minutes is not None:
        flow_amp = INTRADAY_AMP_MAX * float(
            np.clip(1.0 - t_minutes / 390.0, 0.0, 1.0)
        )
    else:
        flow_amp = 1.0

    # Scan slightly wider than K_lo..K_hi so zero crossings just outside the bounds are not missed
    span = K_hi - K_lo
    lo = K_lo - 0.5 * span
    hi = K_hi + 0.5 * span
    candidates = np.linspace(lo, hi, 120)
    net_deltas = np.zeros_like(candidates)

    # Precompute IV per (K, otype) to avoid repeated vol_surface calls in the inner loop
    iv_map = {}
    for r in records:
        key = (r["strike"], r["otype"])
        if key not in iv_map:
            try:
                iv_map[key] = float(vol_surface(r["strike"]))
            except Exception:
                iv_map[key] = 0.15

    for r in records:
        K     = r["strike"]
        otype = r["otype"]
        oi    = r["oi"] if r["oi"] > OI_MIN else (0 if has_real_oi else 1.0)
        net_intraday = intraday_flow.get((K, otype), 0.0) if intraday_flow else 0.0
        if oi <= 0 and net_intraday == 0:
            continue

        iv_K = iv_map.get((K, otype), 0.15)
        if iv_K <= 0:
            continue

        for i, S_test in enumerate(candidates):
            try:
                d = bs_greeks(S_test, K, R, T, iv_K, otype)["delta"]
            except Exception:
                continue
            # net dealer position = -(OI + intraday_aggr_net x time-weighted amp)
            net_deltas[i] += -(oi + net_intraday * flow_amp) * d

    # Find the zero crossing (the one closest to spot_now)
    signs = np.sign(net_deltas)
    crossings = np.where(np.diff(signs) != 0)[0]
    if len(crossings) == 0:
        return P_pcp, False

    nearest = crossings[np.argmin(np.abs(candidates[crossings] - spot_now))]
    S0, S1 = candidates[nearest], candidates[nearest + 1]
    D0, D1 = net_deltas[nearest], net_deltas[nearest + 1]
    if abs(D1 - D0) < 1e-10:
        return float((S0 + S1) / 2), True
    P_mm_eq = float(S0 + (S1 - S0) * (-D0) / (D1 - D0))

    # Physical bound: the MM equilibrium must not fly outside the scan range (spurious zero from sparse data)
    if not (lo <= P_mm_eq <= hi):
        return P_pcp, False

    return P_mm_eq, True

def _wall_defensibility(oi_struct, aggr_volume_by_strike, t_minutes,
                         struct_bullish=0.0, struct_bearish=0.0,
                         spot=None):
    """
    Assess a wall's defensive capacity against today's attack volume.

    v27 change (Fix-3): normalize against a relative gex_scale instead of a hard-coded /1000
      Original bug: the hard-coded constant labeled every active 0DTE strike as leaking
      New formula:
        ratio = (capacity / gex_scale) / max(attack / 100, 1)
        where gex_scale = max(upper_gex, lower_gex, 1.0)
      Physical meaning: the wall's remaining defensive share vs today's attack per 100 contracts
        ratio > 1.5 -> strongly defended
        ratio < 0.3 -> leaking
        in between  -> unstable

    Sanity check (v26): return safe defaults if the direction is inverted or the wall levels are wrong.
    """
    out = {
        "upper_defens":  10.0,   # default = strongly defended (no wall -> no down-weighting)
        "lower_defens":  10.0,
        "upper_leaking": False,
        "lower_leaking": False,
    }
    time_factor = max(t_minutes / 390.0, 0.05)
    avbs = aggr_volume_by_strike or {}

    upper_K = oi_struct.get("upper_wall")
    lower_K = oi_struct.get("lower_wall")

    # direction sanity check (v26)
    if upper_K is not None and lower_K is not None and upper_K < lower_K:
        return out

    # v27 Fix-3: adaptive gex_scale baseline (the larger of the two walls)
    upper_gex = float(oi_struct.get("upper_gex", 0.0))
    lower_gex = float(oi_struct.get("lower_gex", 0.0))
    gex_scale = max(upper_gex, lower_gex, 1.0)

    if upper_K is not None and (spot is None or upper_K >= spot):
        attack_C = (avbs.get(upper_K, {}) or {}).get("C_buy", 0)
        for dK in (-5.0, +5.0):
            attack_C += (avbs.get(upper_K + dK, {}) or {}).get("C_buy", 0)
        capacity_u = upper_gex * time_factor
        # v27: relative ratio, attack normalized per 100 contracts
        ratio = (capacity_u / gex_scale) / max(attack_C / 100.0, 1.0)
        out["upper_defens"]  = float(ratio)
        out["upper_leaking"] = bool(ratio < 0.3 and struct_bullish > 0.05)

    if lower_K is not None and (spot is None or lower_K <= spot):
        attack_P = (avbs.get(lower_K, {}) or {}).get("P_buy", 0)
        for dK in (-5.0, +5.0):
            attack_P += (avbs.get(lower_K + dK, {}) or {}).get("P_buy", 0)
        capacity_l = lower_gex * time_factor
        ratio = (capacity_l / gex_scale) / max(attack_P / 100.0, 1.0)
        out["lower_defens"]  = float(ratio)
        out["lower_leaking"] = bool(ratio < 0.3 and struct_bearish > 0.05)

    return out

def _compute_quote_magnet(by_strike, book, t_minutes, sig_em, P_pcp, K_lo, K_hi):
    """
    Compute the quote-stability weighted magnet level for the late session.
    Only meaningful when t_minutes < 60 (quotes are still being adjusted in the morning, so there is no "commitment" signal).

    book: OrderBook instance (provides get_quote_stability). The backtest path passes None.
    Returns (P_quote_magnet, n_strikes_used), or (None, 0) when invalid.
    """
    if book is None or t_minutes >= 60:
        return None, 0

    scores_by_K = {}
    for K, pair in by_strike.items():
        if not (K_lo <= K <= K_hi):
            continue
        for otype, rec in pair.items():
            try:
                s = book.get_quote_stability(rec["raw_symbol"])
            except Exception:
                continue
            if s > 0:
                scores_by_K[K] = scores_by_K.get(K, 0.0) + s

    if not scores_by_K:
        return None, 0

    # Take the weighted center of the top 3 to avoid single-point noise
    top3 = sorted(scores_by_K.items(), key=lambda x: -x[1])[:3]
    total_s = sum(s for _, s in top3)
    if total_s <= 0:
        return None, 0
    P_qm = float(sum(K * s for K, s in top3) / total_s)
    return P_qm, len(top3)

def classify_market_regime(r: dict) -> str:
    """
    v22: regime priority (highest to lowest):
      SQUEEZE_DOWN → RISK_OFF → SQUEEZE_UP → BREAKOUT → PIN → VOL_CRUSH → FAKE_BREAKOUT → NEUTRAL

    Core principle: downside risk first, so a high-IV breakdown is never mislabeled as PIN.
    """
    sigma = r.get("sigma_em", 20.0) or 20.0
    spot  = r.get("spot", r.get("P_pcp", 0))
    p_pin = r.get("P_pin", spot)
    p_eng = r.get("P_energy", spot)
    atm_iv_r = r.get("atm_iv", 0.15) or 0.15
    skew_exc  = r.get("skew_excess", 0.0) or 0.0

    # 1. SQUEEZE_DOWN (highest priority: downside shock)
    # v23: use squeeze_direction (sign of flow_z) instead of the sign of sq_mult
    #      fall back to the sign of flow_z when an old snapshot lacks the squeeze_direction field
    _sq_dir = r.get("squeeze_direction", None)
    if _sq_dir is None:
        _sq_dir = int(np.sign(r.get("flow_z", 0.0) or 0.0))
    if r.get("squeeze_breakout") and _sq_dir < 0:
        return "SQUEEZE_DOWN"

    # 2. RISK_OFF: practical conditions (independent of gex_regime, avoids missed detections)
    #    Condition A: IV > 22% + excess skew + spot already 0.25 sigma below the anchor
    #    Condition B (event days only): IV > 25% + high kurtosis + rising IV momentum
    #      -> when P_pin/P_energy drift down together, condition A rarely fires, so B is the backstop
    _risk_off_A = (atm_iv_r > 0.22
                   and skew_exc > 0.015
                   and spot < min(p_pin, p_eng) - 0.25 * sigma)
    _rnd_kurt_r = r.get("rnd_kurt", 3.0) or 3.0
    _risk_off_B = (atm_iv_r > 0.25
                   and _rnd_kurt_r > 4.0
                   and (r.get("vrp_proxy", 0) or 0) > 0.02)   # vrp_proxy = iv_momentum
    if _risk_off_A or _risk_off_B:
        return "RISK_OFF"

    # 3. SQUEEZE_UP (v23: as above, use squeeze_direction rather than the sign of sq_mult)
    if r.get("squeeze_breakout") and _sq_dir > 0:
        return "SQUEEZE_UP"

    # 4. POST_SHOCK_REBALANCE: post-shock rebuilding phase
    #    previous round was SQUEEZE_DOWN + IV still elevated + flow_z back in normal range
    #    in this regime RND/Energy get high weight and GEX pull is zeroed (price is re-discovering its center)
    _last_regime = r.get("last_regime", "NEUTRAL")
    if (_last_regime in ("SQUEEZE_DOWN", "RISK_OFF")
            and atm_iv_r > 0.22
            and abs(r.get("flow_z", 0) or 0) < 1.5):
        return "POST_SHOCK_REBALANCE"

    # 4. BREAKOUT: spot has moved beyond the full-day expected move
    if r.get("vol_regime") == "BREAKOUT_LONG_GAMMA":
        return "BREAKOUT"

    # 5. PIN: positive GEX + spot near P_pin (within 0.4 sigma) + IV < 25%
    if (r.get("gex_regime") == "positive"
            and abs(spot - p_pin) < sigma * 0.4
            and atm_iv_r < 0.25):
        return "PIN"

    # 6. VOL_CRUSH: PIN_DECAY + positive GEX
    if (r.get("vol_regime") == "PIN_DECAY"
            and r.get("gex_regime") == "positive"):
        return "VOL_CRUSH"

    # 8. FAKE_BREAKOUT: near a call/put wall but no squeeze + rho < 0
    #    skipped when IV is high (>25%) or kurtosis is high (>4), so a genuine post-shock retrace is not mislabeled
    #    v28 fix: when range90 < 50 and kurt < 2.5 the distribution has tightened into a platykurtic PIN, not a FAKE_BREAKOUT
    upper = r.get("upper_wall")
    _kurt_r  = r.get("rnd_kurt",    3.0) or 3.0
    _rng90_r = r.get("rnd_range_90", 200.0) or 200.0
    _is_pin_tight = (_rng90_r < 50.0 and _kurt_r < 2.5)   # late-session platykurtic PIN state
    if (upper and abs(spot - upper) < 5
            and (r.get("svi_rho") or 0) < 0
            and atm_iv_r <= 0.25
            and _kurt_r <= 4.0
            and not _is_pin_tight):                        # v28: exclude the tightened PIN state
        return "FAKE_BREAKOUT"

    return "NEUTRAL"

"""Console rendering of a single gravity snapshot."""
import numpy as np

def print_result(r, actual_close=None):
    """
    v6 rewrite: modular sections + traffic-light warnings + a core decision panel.
    Every v5 field stays readable, but the visual density is layered into four quadrants:
      (1) TOP     - spot / forecast / confidence (highest priority)
      (2) ANCHORS - resonance between the Energy / MM / Poisson anchors
      (3) MIDDLE  - regime / structure / SVI / RND / aggressive flow (diagnostics)
      (4) BOTTOM  - butterfly playbook (the plain-language decision)
    """
    if not r: return

    W = 78   # overall line width (English labels need more room than the original CJK ones)

    # ── Base fields ───────────────────────────────────────────
    t_min     = r.get("t_min", 0.0)
    spot      = r.get("P_pcp", 0.0)
    cpred     = r.get("close_pred", spot)
    cconf     = r.get("close_conf", 0.0) or 0.0
    P_eng     = r.get("P_energy", spot)
    P_eng_raw = r.get("P_energy_raw", P_eng)
    P_mm      = r.get("P_mm_eq")
    P_pin     = r.get("P_pin", spot)
    sig_em    = r.get("sigma_em", 20.0) or 20.0
    atm_iv    = r.get("atm_iv", 0.0) or 0.0
    m_regime  = r.get("market_regime", "NEUTRAL")
    v_regime  = r.get("vol_regime", "NEUTRAL")
    flow_z    = r.get("flow_z", 0.0) or 0.0
    sq_flag   = r.get("squeeze_breakout", False)
    sq_mult   = r.get("squeeze_multiplier", 0.0) or 0.0
    agg_flow  = r.get("agg_flow", 0.0) or 0.0
    gex_reg   = r.get("gex_regime", "?")
    gam_rel   = r.get("gamma_rel", 0.0) or 0.0
    pin_pois  = r.get("pin_prob_poisson", 0.0) or 0.0
    pin_pois_on = r.get("poisson_pin_active", False)
    _dom      = r.get("close_dominant", "BALANCE")
    is_gap    = r.get("is_gap_open", False)
    svi_deg   = r.get("svi_degenerate", False)
    wall_mig  = r.get("wall_migrated", False)
    cpred_pre = r.get("close_pred_pre_damp", cpred)
    damp_pull = r.get("conf_damp_pull", 0.0) or 0.0
    e_smooth_mode = r.get("energy_smooth_mode", "—")

    # ── Traffic-light warning system (core regime icon) ────────
    REGIME_LIGHT = {
        "SQUEEZE_UP":   ("[R]", "SQUEEZE_UP",   "no entry / high risk"),
        "SQUEEZE_DOWN": ("[R]", "SQUEEZE_DOWN", "no entry / high risk"),
        "BREAKOUT":     ("[R]", "BREAKOUT",     "momentum driven / stand aside"),
        "RISK_OFF":     ("[R]", "RISK_OFF",     "downside risk / defensive"),
        "FAKE_BREAKOUT":("[Y]", "FAKE_BREAKOUT","wait for confirmation"),
        "POST_SHOCK_REBALANCE": ("[Y]", "POST_SHOCK", "consolidating"),
        "VOL_CRUSH":    ("[G]", "VOL_CRUSH",    "prime butterfly window"),
        "PIN":          ("[G]", "PIN",          "prime butterfly window"),
        "NEUTRAL":      ("[-]", "NEUTRAL",      "stand aside"),
    }
    light, regime_name, regime_advice = REGIME_LIGHT.get(
        m_regime, ("[-]", m_regime, "stand aside"))

    # ── Confidence progress bar (10 cells) ────────────────────
    def _conf_bar(c: float) -> str:
        n_fill = int(round(float(np.clip(c, 0.0, 1.0)) * 10))
        return "█" * n_fill + "░" * (10 - n_fill)
    if cconf > 0.6:   conf_note = "high confidence"
    elif cconf > 0.3: conf_note = "medium confidence"
    else:             conf_note = "high numerical noise"
    conf_bar = _conf_bar(cconf)

    # ── Deviation from the actual close (backtest only) ───────
    close_info = ""
    if actual_close is not None:
        dev = actual_close - cpred
        close_info = f"  actual={actual_close} (dev {dev:+.1f})"

    # ╔════════════════════════════════════════════════════════════════╗
    #                      TOP - spot / forecast / regime
    # ╚════════════════════════════════════════════════════════════════╝
    print(f"\n╔{'═'*W}╗")
    print(f"║  SPX 0DTE GRAVITY REPORT   [{t_min:>3.0f}m]   "
          f"IV={atm_iv:.1%}  σ={sig_em:.0f}pt".ljust(W) + " ║")
    print(f"╠{'═'*W}╣")
    print(f"║ SPOT        {spot:>9.2f}    CLOSE FORECAST {cpred:>9.2f}{close_info}".ljust(W+1) + "║")
    # v9: only A1 triggers the PatchA skip; A2 is shown in the diagnostics area even when detected
    if r.get("patch_a_fire", False):
        _s2r = r.get("spot_to_raw", 0.0)
        _s2e = r.get("spot_to_eng", 0.0)
        print(f"║   +- PatchA[A1 aggressive lead] s->raw={_s2r:+.0f} s->eng={_s2e:+.0f} -> ConfDamp skipped".ljust(W+1) + "║")
    elif abs(cpred_pre - cpred) >= 0.5:
        _a2_note = "  [A2 detected, not skipped]" if r.get("patch_a_A2") else ""
        print(f"║   +- raw forecast={cpred_pre:.2f} -> ConfDamp pulled toward Energy {damp_pull:.0%}{_a2_note}".ljust(W+1) + "║")
    print(f"║ CONFIDENCE  {cconf:>5.1%}  [{conf_bar}]  {conf_note}".ljust(W+1) + "║")
    print(f"║ REGIME      {light} {regime_name:<18} | GEX={gex_reg:<8} | Vol={v_regime}".ljust(W+1) + "║")

    # ╔════════════════════════════════════════════════════════════════╗
    #               ANCHORS - the three anchors + Poisson pin
    # ╚════════════════════════════════════════════════════════════════╝
    print(f"╠{'─'*W}╣")
    print(f"║ Core anchors".ljust(W+1) + "║")

    # Energy well: show raw vs smoothed
    if abs(P_eng - P_eng_raw) >= 0.5:
        e_str = f"{P_eng:>9.2f} (raw={P_eng_raw:.1f}, {e_smooth_mode})"
    else:
        e_str = f"{P_eng:>9.2f}                          "
    print(f"║   Energy well  (P_energy):  {e_str:<30}".ljust(W+1) + "║")

    # MM equilibrium point
    if P_mm is not None:
        mm_lag = P_mm - spot
        mm_lag_str = f"(lag {mm_lag:+.1f}pt)" if abs(mm_lag) >= 5 else "(near spot)"
        print(f"║   MM equilib.  (P_mm_eq):   {P_mm:>9.2f}  {mm_lag_str}".ljust(W+1) + "║")
    else:
        print(f"║   MM equilib.  (P_mm_eq):   insufficient data".ljust(W+1) + "║")

    # Poisson pin: gamma_rel and validity
    pp_icon = "valid" if pin_pois_on else "weak"
    print(f"║   Poisson pin  (P_pin):     {P_pin:>9.2f}  {pp_icon}  "
          f"γ_rel={gam_rel:.2f}  P={pin_pois:.2f}".ljust(W+1) + "║")

    # GEX flip (secondary anchor)
    pgf = r.get("P_gex_flip", spot)
    pgf_ok = r.get("P_gex_flip_valid", True)
    pgf_str = f"{pgf:>9.2f}  ok" if pgf_ok else f"{pgf:>9.2f}  invalid"
    print(f"║   GEX flip     (P_flip):    {pgf_str}".ljust(W+1) + "║")

    # ╔════════════════════════════════════════════════════════════════╗
    #                         STRUCTURE
    # ╚════════════════════════════════════════════════════════════════╝
    print(f"╠{'─'*W}╣")
    struct_icon = {
        "bilateral_cage":     "both walls locked",
        "call_wall_dominant": "call wall dominant",
        "put_wall_dominant":  "put wall dominant",
        "balanced":           "balanced",
        "unknown":            "unknown",
        "SQUEEZE_BREAKOUT":   "squeeze breakout",
    }.get(r.get("oi_structure", "unknown"), "?")
    u_wall = r.get("upper_wall")
    l_wall = r.get("lower_wall")
    cage_w = r.get("cage_width")
    u_leak = r.get("upper_leaking", False)
    l_leak = r.get("lower_leaking", False)
    u_tag  = " LEAKING" if u_leak else ""
    l_tag  = " LEAKING" if l_leak else ""
    print(f"║ Structure: {struct_icon:<16}  "
          f"width={cage_w or '-'}pt".ljust(W+1) + "║")
    print(f"║    upper wall: {str(u_wall or '-'):<8}{u_tag:<10}  "
          f"lower wall: {str(l_wall or '-'):<8}{l_tag}".ljust(W+1) + "║")

    # Wall migration / gap / SVI degradation warnings (merged into the structure section)
    warns = []
    if wall_mig: warns.append("wall migrated")
    if is_gap:   warns.append(f"gap open ({r.get('gap_sigma',0):.1f} sigma)")
    if svi_deg:  warns.append("SVI unstable")
    if warns:
        print(f"║    {'  '.join(warns)}".ljust(W+1) + "║")

    # SVI-JW / StructBias (condensed into one line)
    svi_rho   = r.get("svi_rho")
    svi_ratio = r.get("svi_wing_ratio")
    sb_bias   = r.get("struct_bias", 0.0)
    if svi_rho is not None:
        if   svi_rho > 0.10:   rho_lbl = "call wing up"
        elif svi_rho > -0.10:  rho_lbl = "symmetric"
        elif svi_rho > -0.50:  rho_lbl = "normal put skew"
        else:                   rho_lbl = "put wing up"
        bias_lbl = ("bearish" if sb_bias < -0.10
                    else "bullish" if sb_bias > 0.10 else "neutral")
        print(f"║ Skew:   SVI ρ={svi_rho:+.2f} {rho_lbl}  "
              f"wing ratio={svi_ratio:.2f}  Bias={sb_bias:+.2f}({bias_lbl})".ljust(W+1) + "║")

    # ╔════════════════════════════════════════════════════════════════╗
    #                  FLOW / RND / diagnostics (condensed into one line)
    # ╚════════════════════════════════════════════════════════════════╝
    print(f"╠{'─'*W}╣")
    flow_icon = "!" if sq_flag else ">"
    flow_intensity = ("extreme" if abs(flow_z) >= 4 else
                      "strong"  if abs(flow_z) >= 2 else
                      "medium"  if abs(flow_z) >= 1 else "weak")
    print(f"║ {flow_icon} Aggressive flow:  flow={agg_flow:+.0f}  "
          f"flow_z={flow_z:+.2f} ({flow_intensity})  "
          f"mult={sq_mult:+.3f}".ljust(W+1) + "║")

    # RND on one line
    if r.get("rnd_mode") is not None:
        rnd_ctr = r.get("rnd_center") or r["rnd_mode"]
        rng90   = r.get("rnd_range_90", 0) or 0
        kurt    = r.get("rnd_kurt", 3) or 3
        skew_v  = r.get("rnd_skew", 0) or 0
        sk_ic   = ("-" if skew_v < -0.5 else "+" if skew_v > 0.3 else "=")
        print(f"║ RND:     mode={rnd_ctr:.1f}  range90={rng90:.0f}pt  "
              f"kurt={kurt:.2f}  {sk_ic}skew={skew_v:+.2f}".ljust(W+1) + "║")

    # Weight breakdown (compact single line)
    _w_qm  = r.get("close_w_qm",   0.0) or 0.0
    _w_mm  = r.get("close_w_mm",   0.0) or 0.0
    _w_pin = r.get("close_w_pin",  0.0) or 0.0
    _w_rnd = r.get("close_w_rnd",  0.0) or 0.0
    _w_flow= r.get("close_w_flow", 0.0) or 0.0
    dom_lbl = {"QUOTE_MAGNET":"QM","MM_EQ":"MM","PIN":"Pin",
               "RND":"RND","FLOW":"Flow","BALANCE":"Balance"}.get(_dom, _dom)
    print(f"║ Weights:   QM={_w_qm:.0%} MM={_w_mm:.0%} "
          f"Pin={_w_pin:.0%} RND={_w_rnd:.0%} Flow={_w_flow:.0%}  "
          f"dominant={dom_lbl}".ljust(W+1) + "║")

    # ╔════════════════════════════════════════════════════════════════╗
    #              CORE DECISION - butterfly playbook (plain language)
    # ╚════════════════════════════════════════════════════════════════╝
    print(f"╠{'═'*W}╣")
    print(f"║ Butterfly Playbook".ljust(W+1) + "║")
    _bc  = r.get("bfly_center") or round(cpred / 5) * 5
    _bw  = r.get("bfly_W", 15)
    _bp  = min(r.get("bfly_p_win", 0.0) or 0.0, 0.99)
    bp_str = f"{_bp:.0%}" if _bp > 0 else "—"

    # Resonance analysis: distance between P_energy and P_mm_eq
    if P_mm is not None:
        resonance = abs(float(P_eng) - float(P_mm))
        if resonance < 0.5 * sig_em:
            res_lbl = "STRONG RESONANCE"
            res_ctr = round((float(P_eng) + float(P_mm)) / 2 / 5) * 5
        elif resonance < 1.0 * sig_em:
            res_lbl = "WEAK RESONANCE"
            res_ctr = round((float(P_eng) + float(P_mm)) / 2 / 5) * 5
        else:
            res_lbl = "SPLIT"
            res_ctr = _bc   # fall back to the close_pred center
    else:
        res_lbl = "—"
        res_ctr = _bc

    # Verdict logic (the core decision)
    if m_regime in ("SQUEEZE_UP", "SQUEEZE_DOWN", "BREAKOUT", "RISK_OFF") or abs(flow_z) >= 4:
        verdict = "STAND ASIDE"
        verdict_reason = "momentum not exhausted / high risk"
    elif u_leak or l_leak:
        verdict = "LIGHT / DEFENSIVE"
        verdict_reason = "wall leaking, pin unstable"
    elif cconf < 0.30:
        verdict = "LIGHT / DEFENSIVE"
        verdict_reason = "low confidence / noisy"
    elif (m_regime in ("PIN", "VOL_CRUSH")
          and cconf >= 0.60
          and res_lbl != "SPLIT"):
        verdict = "FULL SIZE PIN"
        verdict_reason = "three anchors resonate + high confidence"
    elif cconf >= 0.30 and abs(spot - cpred) < 10:
        verdict = "HALF SIZE PROBE"
        verdict_reason = "medium confidence + near center"
    else:
        verdict = "LIGHT / DEFENSIVE"
        verdict_reason = "conditions insufficient"

    # Read skew risk from the P/C ratio
    _pcr = r.get("pc_volume_ratio", 1.0) or 1.0
    if   _pcr > 1.3: pc_skew = "puts bid (downside)"
    elif _pcr < 0.77: pc_skew = "calls bid (squeeze)"
    else:            pc_skew = "balanced"

    print(f"║   Verdict: {verdict:<20} ({verdict_reason})".ljust(W+1) + "║")
    print(f"║   Suggested center: {_bc} (resonance={res_ctr})  "
          f"wing width: +/-{_bw}pt".ljust(W+1) + "║")
    print(f"║   Strikes: {_bc - _bw} / {_bc} / {_bc + _bw}".ljust(W+1) + "║")
    print(f"║   P(payoff)={bp_str:<6}  Skew={pc_skew}".ljust(W+1) + "║")
    if P_mm is not None:
        _res_line = f"║   Anchor resonance: {res_lbl}  (|P_energy - P_mm|={abs(float(P_eng) - float(P_mm)):.1f}pt)"
    else:
        _res_line = f"║   Anchor resonance: {res_lbl}  (P_mm missing)"
    print(_res_line.ljust(W+1) + "║")

    # ╔════════════════════════════════════════════════════════════════╗
    #                  DIAGNOSTICS - risk diagnostics (special cases only)
    # ╚════════════════════════════════════════════════════════════════╝
    diag_lines = []
    if u_leak:
        diag_lines.append(f"   Upper wall {u_wall} (call) is leaking (defens={r.get('upper_defens',0):.2f})")
    if l_leak:
        diag_lines.append(f"   Lower wall {l_wall} (put) is leaking (defens={r.get('lower_defens',0):.2f})")
    if svi_deg:
        diag_lines.append(f"   SVI surface is numerically unstable; ignoring instantaneous OTM wing jumps")
    if abs(flow_z) >= 4:
        diag_lines.append(f"   Extreme aggressive flow impact (flow_z={flow_z:+.2f}) -> static anchors frozen")
    if wall_mig:
        diag_lines.append(f"   Wall has migrated, the anchor has been updated to the new center")
    if abs(P_eng - P_eng_raw) >= 3.0:
        diag_lines.append(f"   P_energy raw drifted {P_eng_raw - P_eng:+.1f}pt, slow EMA smoothing in progress")

    if diag_lines:
        print(f"╠{'─'*W}╣")
        print(f"║ Risk diagnostics".ljust(W+1) + "║")
        for line in diag_lines:
            print(f"║{line}".ljust(W+1) + "║")

    print(f"╚{'═'*W}╝\n")

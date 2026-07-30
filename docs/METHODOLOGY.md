# Methodology

Technical notes on the estimators in `spx_gravity.py`: what each one computes, why it is parameterised the way it is, and where it is known to fail.

---

## 1. Why `iv²` space instead of total variance

The standard raw SVI parameterisation fits total implied variance:

```
w(k) = a + b · ( ρ(k − m) + √((k − m)² + σ²) ),    w = iv² · T
```

At 0DTE, `T` is on the order of `1/(252 · 390)` per minute of remaining life, so `w` collapses toward zero and the optimiser loses all conditioning: `b_w = b · T` becomes numerically indistinguishable from zero while `ρ`, `m` and `σ` are left almost unconstrained.

This implementation therefore fits `u = iv²` directly and carries `T` only where it is genuinely needed (the `g(k)` and gamma conversions). The relationship to the literature is exact — setting `w = u · T` gives `a_w = a·T` and `b_w = b·T`, leaving `ρ`, `m`, `σ` unchanged — so the SVI-JW quantities remain interpretable:

```
v_t   = u_atm = atm_iv²                       ATM variance
ψ_t   = (b/2) · ( ρ − m/√(m² + σ²) )          ATM skew
p_t   = b · (1 − ρ)                           put wing slope
c_t   = b · (1 + ρ)                           call wing slope
```

As `T → 0`, `b_w → 0` but `ρ` and `b/√u_atm` stay stable, which is exactly what is needed for a signal that must remain comparable across the session.

### Fitting procedure

1. **Symmetric pre-fit.** Constrain `ρ = 0`, `m = 0` and fit only three parameters. This produces a symmetric-smile initial guess.
2. **Full fit, warm-started.** The five-parameter L-BFGS-B optimisation starts from the symmetric solution. Cold-starting in five-dimensional space reliably finds local optima on sparse 0DTE chains.
3. **Weighting.** Each quote contributes with weight `depth / spread_dollar`, so tight deep quotes dominate and wide junk quotes contribute little. Contracts whose spread exceeds 25% of mid are dropped entirely.
4. **Arbitrage penalty.** A soft penalty on the Theorem 4.2 sufficient condition keeps the fit inside the no-butterfly-arbitrage region without hard constraints that would make the optimisation brittle.

### Kalman smoothing

Fitted parameters are noisy round to round, so each is passed through an independent scalar Kalman filter:

```
state:       θ_t = θ_{t−1} + w_t,   w_t ~ N(0, Q)
observation: z_t = θ_t     + v_t,   v_t ~ N(0, R)
```

The `Q/R` ratio is the design lever, and it is set from each parameter's physical speed rather than tuned uniformly:

| Parameter | Meaning | Q | R | Behaviour |
|---|---|---|---|---|
| `a` | intercept | 1e-8 | 5e-7 | nearly frozen |
| `b` | curvature | 5e-7 | 2e-5 | slow |
| `ρ` | skew | 5e-6 | 8e-6 | medium — must respond to late-session skew flips |
| `m` | smile centre | 5e-5 | 2e-4 | fast — tracks forward price jumps |
| `σ` | width | 1e-7 | 5e-7 | nearly frozen |

Large `Q/R` means the filter trusts new observations (equivalent to no smoothing); small `Q/R` means it trusts history (equivalent to a strong EMA).

---

## 2. Gamma without Black-Scholes differencing

Gatheral's `g(k)` measures how far the surface is from butterfly arbitrage:

```
g(k) ∝ p(k),  the risk-neutral density
g(k) ≥ 0 everywhere   →  no butterfly arbitrage
g(k) < 0              →  arbitrage exists at that strike; the surface is self-contradictory
g(k) → 0              →  pricing is at the arbitrage boundary; dealer hedging is stretched
```

Because the derivatives of `g(k)` are available analytically from the SVI parameters, gamma can be obtained directly through Breeden-Litzenberger rather than by differencing Black-Scholes prices:

```
∂²C/∂K² = e^(−rT) · q_K(K)                    risk-neutral density
q_K(K)  = g(k) · q_K^BS(K, σ_SVI)             smile curvature correction
```

converted into `S`-space to give `Γ = ∂²C/∂S²`, on the same scale as `bs_greeks["gamma"]` and directly substitutable for it.

Interpretation of the correction factor:

- `g(k) < 1` (typically OTM): the smile spread density outward, so true gamma is below the Black-Scholes estimate.
- `g(k) > 1` (extreme skew): density concentrates, so true gamma exceeds it.
- `g(k) → 0`: density collapses near the arbitrage boundary — a gamma-squeeze precursor.

### Fallback chain

```
1.  svi_gamma_pure()                          pure Breeden-Litzenberger
2.  g(k) · (K/S) · e^(−rT) · Γ_BS             hybrid correction
3.  bs_greeks["gamma"]                        raw Black-Scholes
```

Tier 1 fails when `g(k) ≤ 0` or SVI is unfitted. Critically, `g(k) ≤ 0` is *not* clipped into a usable range — density collapse is real information, and clipping it would silently erase a squeeze warning. That case drops straight to tier 3.

---

## 3. Risk-neutral density

Rather than inverting Black-Scholes prices, the RND is obtained by integrating `g(k)` directly and normalising. Non-negativity is guaranteed by the butterfly scan, so the normalised kernel is a valid density.

Outputs: `rnd_mode`, `rnd_median`, `rnd_q05`/`q95`, `rnd_range_90`, `rnd_skew`, `rnd_kurt`, `rnd_left_tail`, `rnd_right_tail`.

### Which estimator for which question

This distinction matters more than it first appears. The optimal point estimate depends on the loss function:

| Loss | Optimal estimator | Used for |
|---|---|---|
| MAE | **median** | `close_pred`, the continuous closing forecast |
| 0-1 / bucket | **mode** | `close_bucket`, the butterfly centre, pin magnets |
| RMSE | mean | reference only |

On a skewed 0DTE density these can differ by 0.3–0.5σ, so mixing them up is a systematic bias rather than a rounding detail. Earlier versions fed the mode into `close_pred` and were quietly paying for it.

---

## 4. Dealer positioning: `P_mm_eq`

The estimator scans candidate spot levels and finds where net dealer delta crosses zero.

Positioning convention (the standard industry assumption, and the model's main structural bet):

```
historical OI          →  retail is the net buyer  →  dealer net short  →  −OI × delta
today's aggressive buy →  dealer gets shorter
today's aggressive sell→  dealer covers
```

Net dealer position at each strike is `−(OI + intraday_aggr_net × amp)`, where `amp` is the v30 time-weighted amplification: intraday flow is only 5–8% of OI magnitude in raw terms, so it is scaled by `(1 − t/390)` up to 5×. In the morning `amp ≈ 0` (too little flow has accumulated to be anything but noise); by the close `amp ≈ 5` and flow carries 25–40% of the weight.

The zero crossing nearest current spot is taken, subject to a physical bound — the equilibrium must lie inside the scan range, otherwise it is a spurious crossing from sparse data and the estimator returns `(P_pcp, False)`.

### Known lag

`P_mm_eq` is anchored to opening OI, so it lags on trend days. The correction (v30 Fix-9b) fires only when spot has demonstrated genuine directional commitment — `RealMove ≥ 0.5 × sig_em` — and then pulls back 25% of the excess beyond a 0.8σ lag threshold. The earlier time-window version of this rule ("mornings unstable, afternoons stable") was falsified by two consecutive backtests and removed.

---

## 5. Wall defensibility

A high-OI strike is only a wall if the dealer can actually defend it. The test compares defensive capacity against attack volume:

```
ratio = (capacity / gex_scale) / max(attack / 100, 1)
gex_scale = max(upper_gex, lower_gex, 1.0)

ratio > 1.5  →  strongly defended, the pin is a real signal
ratio < 0.3  →  leaking, the pin is untrustworthy in that direction
in between   →  unstable
```

Normalisation is relative to an adaptive `gex_scale` rather than a fixed constant. The original hard-coded `/1000` meant that any genuinely active 0DTE strike exceeded it, so everything was flagged as leaking and the diagnostic became worthless.

The pin down-weighting that follows is proportional to `defens`, not binary (v28 Fix-7), and it is skipped when the pin sits far from the leaking wall or spot has already crossed the wall decisively (>1σ) — in those cases the pin is an independent signal rather than a consequence of the wall.

---

## 6. Aggressive flow and squeeze detection

**Live** classification is a simplified Lee-Ready: lifting the offer is buyer-initiated, hitting the bid is seller-initiated, mid-market fills are discarded as directionally ambiguous. The notional delta impact carries a `spot_sign` of `+1` for calls (the dealer is forced long delta, pushing spot up) and `−1` for puts.

**Backtest** classification is harder because OPRA historical trades arrive with `side='N'` essentially always, forcing a tick rule. A quiet-period print that happens to cross the midpoint is then misread as an aggressor, so prints with `|trade_px − mid| < 0.25 × spread` are dropped — keeping only flow that paid a real spread cost, which is the flow plausibly driven by information.

**Squeeze detection** normalises flow by vega-weighted book depth (`Σ depth × |delta|`, so wing "phantom liquidity" cannot dilute the signal) and requires:

- magnitude above `SQUEEZE_MIN_MAG` — noise-level readings around 5.5 previously counted as breakouts;
- `sign(flow_z) == sign(agg_flow_dw)` — direction taken from the trigger signal itself, not from `sq_mult`;
- no trigger within `SQUEEZE_COOLDOWN_MIN` minutes of the previous one, so one event is not counted three times;
- `t_min > SQUEEZE_DISABLE_T_MIN`, because as `vega → 0` into the close the denominator collapses and `sq_mult` blows up (an observed reading of 746);
- values entering the rolling history are clipped, so extremes cannot poison future z-scores.

---

## 7. Anchor blending and confidence

Anchor weights are time-dependent, reflecting what is actually knowable at each point in the session:

| Window | Rationale | Dominant anchor |
|---|---|---|
| `t > 240` | opening OI is yesterday's information | MM 40% / RND 40% |
| `90 < t < 240` | OI is now the core signal | MM ~50%, RND as a sanity check |
| `30 < t < 90` | the quote signal becomes credible | mm_eq + pin, quote magnet entering |
| `t < 30` | quotes are an explicit commitment; OI is stale | quote magnet leading |

Gates applied on top: a leaking wall scales the pin down proportionally; an active squeeze scales static anchors down and, above `|flow_z| ≥ 4`, zeroes the MM anchor entirely (a distant static reference actively drags the forecast the wrong way during a squeeze); a gap open hands the mm_eq/pin/qm weights to the RND.

**Confidence** is the product of three factors — `conf_vol`, `conf_rng`, `conf_kurt` — each normalised as a percentage of spot rather than as an absolute point threshold. The absolute version was scale-dependent in exactly the wrong direction: it returned zero confidence on a normal-volatility day and full confidence in the late session purely because `range90` decays naturally toward the close.

Low confidence triggers a graded pull-back toward `P_energy`:

- `conf < 0.15` — no pull. Confidence this low means the model itself is unreliable, and pulling toward a lagging anchor only adds error.
- `0.15 ≤ conf < 0.30` — gentle 20% pull.
- `conf ≥ 0.30` — standard 40% pull.

The pull is skipped entirely when the forecast deviates strongly from spot in the same direction as `P_energy` but three times as far (Patch A-A1) — that configuration indicates a leading signal, and dragging it toward a lagging anchor is systematically harmful.

---

## 8. Known failure modes

- **Positioning inversion.** Every dealer-side estimator assumes retail is the net option buyer. When that inverts, `P_mm_eq` points the wrong way and there is no internal signal that detects it.
- **Sparse chains.** Wide spreads and thin quotes degrade the SVI fit; the numerical health check catches gross degeneracy (`g_atm > 10`, `min_g < −1`) but not subtle distortion.
- **Gap days.** Opening OI is anchored to the prior day's price centre and is simply detached from today's. The gap path shifts weight to the RND and accelerates the anchor EMA, but the first few rounds after a large gap remain the least reliable of the session.
- **Small calibration sample.** Several thresholds — the 1.5σ gap trigger, the 0.8σ MM distance gate, the 0.5σ commitment criterion, the ConfDamp tiers — were tuned on a handful of named sessions. They are documented in `CHANGELOG.md` with the dates attached rather than presented as general constants, and should be re-fitted on a larger sample before being trusted out of sample.
- **Late-session numerics.** As `t → 0`, `vega → 0` and several normalisations become unstable. Squeeze detection is disabled outright inside `SQUEEZE_DISABLE_T_MIN`; other quantities are capped but not immune.

---

## References

- Gatheral, J. (2004). *A Parsimonious Arbitrage-Free Implied Volatility Parameterization with Application to the Valuation of Volatility Derivatives.*
- Gatheral, J. and Jacquier, A. (2014). *Arbitrage-Free SVI Volatility Surfaces.* Quantitative Finance, 14(1).
- Breeden, D. and Litzenberger, R. (1978). *Prices of State-Contingent Claims Implicit in Option Prices.* Journal of Business, 51(4).
- Lee, C. and Ready, M. (1991). *Inferring Trade Direction from Intraday Data.* Journal of Finance, 46(2).

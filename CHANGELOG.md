# Changelog

Version history for `spx_gravity.py`. Sessions named below (`4/30`, `5/6`, `5/7`, `5/11`, `5/20`) are the specific backtest or live days that motivated each change — recorded deliberately, so that the sample size behind any given threshold stays visible.

---

## Unreleased — repository restructure

No change to model behaviour. Every function body was carried over verbatim and verified
token-by-token against the previous single-file version; the only deliberate edits are the
two path lookups noted below.

- **Split into a package.** The 5,000-line `spx_gravity.py` became `spx_gravity/`, divided
  along the existing dependency boundaries: `config`, `book`, `feed`, `symbols`, `greeks`,
  `surface`, `structure`, `data`, `gravity`, `report`, `runners`. The import graph is
  acyclic and there were no `global` statements to untangle — every cross-function reference
  was already read-only.
- **Invocation changed** from `python spx_gravity.py` to `python -m spx_gravity`, with a
  `spx-gravity` console script declared in `pyproject.toml`.
- **Runtime artefacts moved.** `logs/` and `snapshots/` are now resolved from
  `config.PROJECT_ROOT` rather than `__file__`, so they land in the repository root instead
  of inside the package directory.
- **Databento is imported lazily**, so the pure-maths layer imports and tests cleanly in an
  environment without the client installed.
- **`butterfly_signal` values are plain strings** (`SAFE` / `CAUTION` / `CRITICAL`). They
  previously carried emoji prefixes while also being compared for equality in
  `calc_gravity`, which made a decorative glyph load-bearing.
- **Test suite added** — 104 tests needing no network access or API key, plus CI across
  Python 3.10–3.12. Two layers: unit tests over the deterministic estimators, and
  end-to-end tests that run `calc_gravity` and `print_result` against a synthetic
  in-memory chain across every session window, including chained rounds that carry
  `last_stable` forward.
- **Source is English-only.** All in-code commentary was translated from Chinese, and CI now
  fails if non-English source text reappears.

## v31 — loss-function consistency

- **Median, not mode, drives the continuous forecast.** The target is a continuous closing price evaluated by MAE, so the optimal point estimator is the median — not the mode (optimal under 0-1 loss) and not the mean (optimal under RMSE). On a skewed RND those three can differ by 0.3–0.5σ, so feeding the mode into `close_pred` was a systematic loss-function mismatch. The split is now explicit: `_rnd_center → median` feeds the continuous forecast, `_rnd_bucket → mode` feeds pin-bucket and magnet scoring.
- **Butterfly centre by EV-peak scan.** The optimal butterfly centre is the peak of the triangular payoff convolved with the RND density, which on a skewed density sits near the mode. Replaced `round(close_pred / 5)` with a scan of `P(payoff)` over a candidate 5pt grid.
- **`close_pred` evaluated separately in backtest.** Previously only `P_gravity` was scored, but `ConfDamp`, `PatchA` and the weight logic all move `close_pred`, so tuning showed no MAE change. Backtest now reports `close_pred`, `close_bucket`, and a median/mode/mean reference row.
- **SVI degeneracy guard.** Parameter unpacking now requires `not _svi_degenerate`; without it, a pathological day would silently flip `_use_svi` back to `True` and let `svi_gamma_pure` contaminate the entire GEX / `P_pin` / `P_mm` chain.
- **Dead flow gate removed.** The `POST_SHOCK_REBALANCE` gate read `_flow_z` before it was computed, so it was always zero and the condition always true. It now uses the previous round's `flow_z`.

## v30 — time-weighted intraday flow

- **Fix-10: intraday flow amplification.** Raw intraday flow is only 5–8% of OI magnitude and had almost no effect. It is now weighted by `(1 - t/390)` up to a 5× cap: negligible in the morning (too little accumulated flow), ~2.5× at midday, ~5× into the close. Passing `t_minutes=None` reverts to the old behaviour.
- **Fix-9b: `P_mm_eq` lag correction gated on realised move.** The old time-window rule assumed "mornings are unstable, afternoons are stable". Three days of backtests falsified that — 5/6 had a 0.73σ move by mid-morning, 5/7 had a 0.10σ opening chop that would have pulled `P_mm` the wrong way. The criterion is now `RealMove / sig_em`: trust spot and pull `P_mm` only once spot has committed at least 0.5σ.

## v29 — lag-corrected MM anchor

- `P_mm_eq` now carries its lag correction inline, with `P_mm_eq_raw` retained alongside it for diagnostics.

## v28 — anchor gating refinements

- **Fix-6: RND-as-sanity-gate plus a distance gate.** v27 trusted `P_mm_eq` merely for falling inside `[q05, q95]`, but on a trend day it can sit 1–2σ from spot and stay frozen. The MM weight is now only raised when `P_mm_eq` is also within 0.8σ of spot; otherwise the RND keeps its weight as a pull-back buffer.
- **Fix-7: proportional leaking-wall gate.** The pin weight was previously cut to a fixed 30% (binary). It now scales linearly with `defens`: 0 at `defens ≤ 0`, 0.5 at 0.15, 1.0 at ≥ 0.3.
- **`FAKE_BREAKOUT` exclusion.** When `range90 < 50` and `kurt < 2.5`, the distribution has tightened into a platykurtic pin state and must not be labelled a fake breakout.

## v27 — backtest failure modes

Five failure modes found on the backtest path:

- **Fix-1: cumulative intraday flow.** Each snapshot called `get_trades_agg_flow` for only the trailing 120 seconds, so the "today's aggressive flow" reaching `calc_gravity` was always the last two minutes and `P_mm_eq` reflected little beyond yesterday's OI. The backtest now maintains `cumulative_aggr_by_strike` across the session; window-scoped values are still used for `agg_flow` and `spread_cost`.
- **Fix-2: midday weighting.** Midday RND weight was 40%, but the RND centre sits near spot, so the forecast was being dragged toward spot and missed the direction `P_mm_eq` was pointing. Midday is now MM 50% / RND 20%; morning MM 40% / RND 40%; and when `P_mm_eq` lands inside the RND `q05–q95` band, RND drops to 10% and MM rises to 55%.
- **Fix-3: relative wall normalisation.** Defensibility used a hard-coded `/1000`, so any active 0DTE strike with more than ~600 contracts of attack was flagged as leaking and the logs were full of `defens=0.00`. Normalisation is now relative to an adaptive `gex_scale = max(upper_gex, lower_gex)`: `> 1.5` strongly defended, `< 0.3` leaking.
- **Fix-4: morning SVI degradation.** Within the first 30 minutes a pathological fit (`g_atm` above 19) poisoned the surface and hence the delta used by `_compute_mm_delta_zero`. When SVI is pathological and `t > 360`, `vol_surface` now falls back to a flat interpolation of discrete mid IVs.
- **Fix-5: tick-rule noise filter.** OPRA historical data is 100% `side='N'`, so everything runs through the tick rule, and in quiet periods a single print crossing the midpoint is misread as an aggressor. Prints with `|trade_px - mid| < 0.25 × spread` are now skipped, keeping only flow that paid a real spread cost.

## v26 — rebuilt around market-maker liquidity

The close is modelled as a three-force equilibrium rather than a weighted average of OI anchors.

1. **`P_mm_eq`** replaces `P_gex_flip` as the answer to "where does the dealer want to go" — a scan for the spot where net dealer delta (OI plus today's aggressive flow) is zero, which is physically closer to the settlement target than the point where GEX flips sign.
2. **Wall defensibility** — `(wall OI × gamma × remaining time) / today's attack volume`. Below 0.5 the wall is leaking and the pin is untrustworthy in that direction; above 2.0 the wall holds. This addresses days that look like a pin on OI but get broken in the afternoon.
3. **`P_quote_magnet`** — enabled only inside 60 minutes, scoring each strike by `avg_depth / avg_spread / (1 + spread_CV)` over a rolling 5-minute quote history. Late in the session OI is stale and a persistently tight, deep quote is a more explicit commitment.
4. **Intraday GEX drift** — folds `aggr_volume_by_strike` back into GEX with a time factor `(1 - t/390) × 0.7`, so structure classification evolves through the day instead of being frozen at the open.
5. **Vega-weighted depth normalisation** — the squeeze denominator becomes `Σ depth × |delta|`, removing the phantom wing liquidity that was diluting the signal.
6. **Delta-weighted aggressive flow** — `agg_flow_dw = Σ_K net_aggr_K × |delta_K| × spot_sign`, replacing the `±1` sign assumption that over-amplified wing noise.
7. **Realised intraday volatility** — a 60-round spot history gives `vrp_real = atm_iv - rv_intraday`, replacing the `iv_momentum` placeholder as the measure of whether the dealer is winning.
8. **`close_pred` as an equilibrium formula** — four anchors, time weighting, and loss-of-control gates (leaking wall → pin down-weighted on that side; active squeeze → static anchors down-weighted; MM out of control → confidence discounted).
9. **Gamma fallback chain** — `g(k) ≤ 0` signals density collapse and must not be clipped away; it now falls straight back to BS gamma, and the hybrid correction is reserved for `g(k) > 0` cases where the analytic path fails numerically.

## v25 — structural bias coefficients

- `struct_bearish` / `struct_bullish` / `struct_bias`, derived from the SVI wing ratio and the OI put/call ratio. Both are normalised across days and independent of specific strikes, which solves the problem that put-spread structures differ every session.
- Under negative GEX with `struct_bearish > 0.15`, `gex_pull` amplifies up to ×1.5 (offsetting the ×0.5 damping applied under `put_wall_dominant`) and `skew_pull` up to ×1.3.
- Symmetric logic under positive GEX with `struct_bullish > 0.15`.
- `struct_bias` is exported to the result dict for backtest analysis and regime diagnostics.

## v24 — gap-day handling

- Gap threshold lowered from 2.0σ to 1.5σ. The measured 4/30 gap was 1.93σ and fell just under the old threshold; a normal opening gap is under 1σ, so 1.5 does not produce false triggers.
- On a gap or an SVI degradation, the anchor EMA jumps from 0.30 to 0.80 so the anchor migrates to the correct price centre within 2–3 rounds instead of being held back by a stale OI location.
- Under a single-wall structure with an invalid flip, the anchor degrades to pure Energy. Previously `0.60 × base + 0.40 × P_gex_flip` kept dragging the anchor down 10–15pt while the flip sat frozen at 7137 all day.

## v23 — squeeze robustness and numerical health

- Gap detection at the open.
- SVI numerical health check (`g_atm > 10` or `min_g < -1` triggers degradation to Black-Scholes).
- `squeeze_history` warm-up in backtest (first round seeded with 8 copies), making the z-score usable from round two.
- Regime-adaptive smoothing of `P_gravity` history (5% / 20–50% / 50%).
- `P_energy` node merging extended from top-2 to top-5 with a 5pt distance filter.
- `bilateral_cage` width threshold made dynamic: `max(2.5 × sig_em, 50pt)`.
- Residual-feedback reliability check — zeroed when the OI anchor is unreliable.
- `extract_rnd_from_svi` vectorised with numpy (roughly 30× faster).

Four squeeze bugs exposed live on 5/20 were fixed in the same release: direction now comes from the sign of `flow_z` rather than `sq_mult`; a minimum magnitude is required; a cooldown suppresses aftershock re-triggers; detection is disabled near the close where `vega → 0` blew `sq_mult` up to 746; and values entering the rolling history are clipped so extremes cannot pollute future z-scores.

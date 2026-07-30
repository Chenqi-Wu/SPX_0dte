# SPX 0DTE Closing Gravity Model

Estimating where SPX settles at the 0DTE close from live option-chain structure, dealer positioning, and aggressive order flow.

[![CI](https://github.com/Chenqi-Wu/SPX_0dte/actions/workflows/ci.yml/badge.svg)](https://github.com/Chenqi-Wu/SPX_0dte/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Data: Databento](https://img.shields.io/badge/data-Databento%20OPRA-orange.svg)](https://databento.com)

---

## The idea

Most "gamma exposure" tools reduce the closing price to a weighted average of static anchors — max pain, the largest open-interest strike, the GEX flip. Those anchors are computed from yesterday's open interest, and on any day where price actually travels they lag badly.

This model treats the 0DTE close as the solution of a **three-force equilibrium** instead:

| Force | Question | Estimator |
|---|---|---|
| **Where the dealer wants to go** | At what spot does net dealer delta vanish? | `P_mm_eq` — scan candidate spots over opening OI *plus* today's aggressive flow, find the zero crossing |
| **Where the dealer can hold** | Which levels can still be defended? | `P_pin` (gamma-weighted), wall defensibility, `P_quote_magnet` (late-session quote stability) |
| **How far aggressors can push** | Is anyone able to break the level? | Squeeze detection on delta-weighted aggressive flow, normalised by vega-weighted book depth |

The forecast is a time-weighted blend of those anchors, gated by a set of loss-of-control checks: a leaking wall down-weights the pin on that side, an active squeeze down-weights every static anchor, and low confidence pulls the forecast back toward the flow centre of mass.

---

## Analytics stack

**Volatility surface.** A single-slice raw SVI fit performed in `iv²` space rather than total-variance space, because at 0DTE tenors `w = iv² × T` collapses numerically. Fitted in two stages — a symmetric 3-parameter pre-fit supplies the warm start for the full 5-parameter optimisation — with a butterfly-arbitrage soft penalty and liquidity weighting (`depth / spread`). Parameters are then smoothed one at a time by a scalar Kalman filter whose Q/R ratio is set from each parameter's physical speed: the smile centre `m` is allowed to jump, the intercept `a` is nearly frozen.

**Gamma without Black-Scholes.** Gatheral's `g(k)` is computed analytically from the SVI parameters and used two ways: as a butterfly-arbitrage health scan (`g(k) → 0` means dealer hedging is stretched and a gamma squeeze is near), and as the density kernel for a pure Breeden-Litzenberger gamma. A three-tier fallback chain protects the hot path — analytic SVI gamma, then a `g(k)`-corrected BS gamma, then raw BS — with a numerical health check that abandons SVI entirely when the fit degenerates.

**Risk-neutral density.** The full RND is extracted by integrating `g(k)` directly, with no Black-Scholes intermediate step, yielding mode, median, quantiles, skew, kurtosis, and tail mass. The mode and the median are deliberately used for different jobs: the median feeds the continuous close forecast (optimal under MAE), the mode feeds the pin-bucket and butterfly-centre logic (optimal under 0-1 loss).

**Order flow.** A dual-session Databento Live architecture keeps BBO ingestion isolated from trade processing. Aggressive flow is inferred by a simplified Lee-Ready rule live and by a side-field/tick-rule cascade in backtest, then converted to a notional delta impact and folded back into the gamma surface so that structure classification evolves intraday instead of being frozen at the open.

**Regime layer.** Nine regimes (`PIN`, `VOL_CRUSH`, `BREAKOUT`, `RISK_OFF`, `SQUEEZE_UP/DOWN`, `FAKE_BREAKOUT`, `POST_SHOCK_REBALANCE`, `NEUTRAL`) with a downside-risk-first priority order, each mapping to a different anchor weighting and residual-feedback policy.

---

## Architecture

```
                          ┌──────────────────────────┐
                          │   Databento OPRA.PILLAR  │
                          └────────────┬─────────────┘
                    ┌──────────────────┴──────────────────┐
              Session A (cmbp-1)                   Session B (trades)
                    └──────────────────┬──────────────────┘
                              queue.Queue(100_000)
                                       │
                              FlowProcessor thread
                    ┌──────────────────┼──────────────────┐
            update_symbol()      update_quote()      _handle_trade()
                    └──────────────────┼──────────────────┘
                              OrderBook (thread-safe)
                                       │
                                 calc_gravity()
        ┌──────────────┬───────────────┼───────────────┬──────────────┐
     SVI fit      g(k) / RND       GEX & walls      aggressive     regime
    + Kalman       extraction      P_pin / P_mm    flow / squeeze   classify
        └──────────────┴───────────────┼───────────────┴──────────────┘
                                       │
                         anchor blend → confidence gating
                                       │
                         close_pred  ·  butterfly playbook
```

---

## Quickstart

```bash
git clone https://github.com/Chenqi-Wu/SPX_0dte.git
cd SPX_0dte

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set your Databento API key as an environment variable — never commit it:

```bash
export DATABENTO_API_KEY="your_key_here"      # macOS / Linux
$env:DATABENTO_API_KEY="your_key_here"        # PowerShell
```

---

## Usage

```bash
# Historical replay with MAE / hit-rate reporting
python -m spx_gravity --mode backtest --date 20260506 --close 7519.12

# Live intraday loop (recomputes every UPDATE_SEC seconds during RTH)
python -m spx_gravity --mode live

# Inspect Databento schemas and field availability for a date
python -m spx_gravity --mode diagnose --date 20260506
```

The package is also importable, so individual estimators can be used on their own:

```python
from spx_gravity import fit_svi_slice, extract_rnd_from_svi

params = fit_svi_slice(log_moneyness, implied_vols, atm_iv)
rnd = extract_rnd_from_svi(params, forward, T, sig_em)
print(rnd["rnd_median"], rnd["rnd_q05"], rnd["rnd_q95"])
```

| Flag | Description |
|---|---|
| `--mode` | `live`, `backtest`, or `diagnose` |
| `--date` | Session date, `YYYYMMDD` (backtest / diagnose) |
| `--close` | Actual settlement price; enables error reporting in backtest |
| `--key` | Databento key override; prefer the environment variable |

All console output is mirrored to `logs/`, and live snapshots are appended to `snapshots/snapshots_YYYYMMDD.jsonl` — one JSON object per line, easy to load with pandas or `jq`. Both directories are gitignored.

### Key parameters

All tunables live in `spx_gravity/config.py`:

| Constant | Meaning |
|---|---|
| `SPOT_RANGE` | Half-width of the strike window around spot |
| `OI_MIN` | Minimum open interest for a strike to enter the chain |
| `UPDATE_SEC` | Live recompute interval |
| `SQUEEZE_THRESHOLD` / `SQUEEZE_MIN_MAG` | Squeeze trigger sensitivity |
| `SQUEEZE_COOLDOWN_MIN` | Suppression window after a trigger; prevents aftershock double-counting |
| `SQUEEZE_DISABLE_T_MIN` | Disables squeeze detection near the close, where `vega → 0` destabilises the denominator |
| `TRADE_MIN_PREMIUM` | Deep-OTM noise filter on trade prints |

---

## Repository layout

```
SPX_0dte/
├── spx_gravity/
│   ├── __main__.py      # CLI entry point
│   ├── config.py        # every tunable parameter, in one place
│   ├── book.py          # thread-safe OrderBook
│   ├── feed.py          # dual-session Databento Live feed
│   ├── symbols.py       # OPRA raw-symbol parsing
│   ├── greeks.py        # Black-Scholes, IV inversion, Poisson pin
│   ├── surface.py       # SVI fit, g(k), RND extraction
│   ├── structure.py     # OI walls, dealer equilibrium, regime classification
│   ├── data.py          # Databento retrieval and chain construction
│   ├── gravity.py       # the core calc_gravity computation
│   ├── report.py        # console rendering
│   └── runners.py       # live / backtest / diagnose
├── tests/               # 104 tests, no network or API key required
├── docs/
│   └── METHODOLOGY.md   # derivations, estimator choices, known failure modes
├── CHANGELOG.md         # version history (v23 → v31)
├── pyproject.toml
├── requirements.txt
├── .env.example
└── LICENSE
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
```

The suite has two layers. The unit tests cover the deterministic estimators — Greeks and
put-call parity, implied-vol round-trips, SVI fitting on synthetic smiles, `g(k)` positivity,
RND quantile ordering and CDF validity, OI wall-direction handling, regime priority, and
`OrderBook` behaviour under concurrent writers. The end-to-end tests build a synthetic
BS-priced chain in memory and run `calc_gravity` and `print_result` for real across each
session window, including chained rounds that feed `last_stable` forward to check the
smoothing state does not diverge.

Neither layer needs network access or a Databento key, so the whole suite runs in CI on
every push across Python 3.10–3.12.

---

## Data requirements

Requires a Databento subscription with access to `OPRA.PILLAR`:

- `cmbp-1` — consolidated top-of-book quotes
- `trades` — tick-by-tick prints
- `statistics` — open interest
- `definition` — contract definitions for the 0DTE expiry

Historical backtests consume data per request. The backtest path batches BBO requests and clamps the request window once globally when it runs past Databento's available end, so an out-of-range date does not spend a request per snapshot.

---

## Limitations

- **Single-name, single-tenor.** Built specifically for SPX 0DTE; the `iv²`-space SVI parameterisation and the 390-minute time weighting are not intended to transfer to longer tenors as-is.
- **Positioning is assumed, not observed.** `P_mm_eq` rests on the standard convention that retail is the net option buyer and dealers are net short. On days where that breaks, the anchor is wrong in a way the model cannot detect.
- **Backtest aggressor inference is imperfect.** OPRA historical trades arrive with `side='N'`, so direction comes from a tick rule plus a spread-cost filter for mechanical flow. Live Lee-Ready classification is cleaner.
- **Parameter calibration is sample-limited.** Several thresholds were tuned on a small number of specific sessions, which are named explicitly in `CHANGELOG.md` so the overfitting risk stays visible rather than hidden.

## Disclaimer

Research and educational code. Not investment advice, not a trading recommendation, and not a solicitation. 0DTE options can lose their entire value within hours. Nothing here is a claim of profitability — use at your own risk.

## License

MIT — see [LICENSE](LICENSE).

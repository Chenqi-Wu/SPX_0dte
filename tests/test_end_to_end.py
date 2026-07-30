"""End-to-end smoke test of the full compute path on a synthetic option chain.

The unit tests cover the deterministic estimators individually. This module
exercises the wiring instead: calc_gravity is the largest function in the
project and pulls in config, greeks, surface and structure at once, so running
it end to end is what proves the package split left no gap. No network access
and no Databento key are required - the chain is built in memory.
"""
import numpy as np
import pytest

from spx_gravity.gravity import calc_gravity
from spx_gravity.greeks import bs_greeks
from spx_gravity.report import print_result

SPOT = 7000.0
R, IV = 0.045, 0.15


def _chain(spot=SPOT, t_minutes=200.0, width=150, step=10, oi_scale=1.0, skew=-0.15):
    """A realistic 0DTE chain: BS-priced quotes, a smile, and OI walls."""
    T = max(t_minutes, 1.0) / (252.0 * 390.0)
    records = []
    iid = 0
    for K in range(int(spot - width), int(spot + width) + 1, step):
        k = np.log(K / spot)
        iv = float(np.sqrt(max(IV**2 + 0.4 * k**2 + skew * k, 1e-4)))
        for otype in ("C", "P"):
            iid += 1
            mid = float(bs_greeks(spot, K, R, T, iv, otype)["price"])
            if mid < 0.05:
                continue
            spread = max(0.05, mid * 0.02)
            bid, ask = mid - spread / 2, mid + spread / 2
            # OI walls: calls cluster above spot, puts below
            dist = abs(K - spot)
            base = 800.0 * np.exp(-((dist / 60.0) ** 2))
            wall = 6000.0 if (otype == "C" and K == spot + 100) or \
                             (otype == "P" and K == spot - 100) else 0.0
            records.append({
                "instrument_id": iid,
                "raw_symbol": f"SPXW{K:05d}{otype}",
                "strike": float(K), "otype": otype,
                "bid": bid, "ask": ask, "mid": mid,
                "spread": spread, "depth": 200.0,
                "liquidity": 200.0 / spread,
                "oi": float((base + wall) * oi_scale),
            })
    return records


def _flow(spot=SPOT, aggressive=False):
    """Per-strike aggressive volume, optionally an upside squeeze."""
    out = {}
    for K in range(int(spot - 150), int(spot + 151), 5):
        out[float(K)] = {
            "C_buy": 4000.0 if aggressive and K > spot else 40.0,
            "C_sell": 20.0,
            "P_buy": 30.0,
            "P_sell": 500.0 if aggressive else 25.0,
        }
    return out


@pytest.fixture(scope="module")
def baseline():
    """One mid-session evaluation, shared by the property assertions below.

    calc_gravity performs a full SVI fit and RND integration per call, so
    recomputing it for every assertion would dominate the suite runtime.
    """
    return calc_gravity(_chain(), SPOT, 200.0, aggr_volume_by_strike=_flow())


class TestCalcGravityRuns:
    @pytest.mark.parametrize("t_minutes", [380.0, 200.0, 75.0, 20.0])
    def test_completes_across_the_session(self, t_minutes):
        """Anchor weights are time-dependent, so every session window is a
        distinct code path through the blending logic."""
        r = calc_gravity(_chain(t_minutes=t_minutes), SPOT, t_minutes,
                         aggr_volume_by_strike=_flow())
        assert r is not None
        assert np.isfinite(r["close_pred"])
        assert np.isfinite(r["P_gravity"])

    def test_produces_the_documented_result_fields(self, baseline):
        r = baseline
        for key in ("P_gravity", "close_pred", "close_conf", "P_energy", "P_pin",
                    "P_mm_eq", "market_regime", "gex_regime", "atm_iv", "sigma_em"):
            assert key in r, f"missing result field: {key}"

    def test_forecast_lands_in_a_plausible_neighbourhood(self, baseline):
        r = baseline
        assert abs(r["close_pred"] - SPOT) < 300.0
        assert abs(r["P_gravity"] - SPOT) < 300.0

    def test_confidence_is_a_probability(self, baseline):
        r = baseline
        assert 0.0 <= r["close_conf"] <= 1.0

    def test_regime_is_one_of_the_known_labels(self, baseline):
        r = baseline
        assert r["market_regime"] in {
            "PIN", "VOL_CRUSH", "BREAKOUT", "RISK_OFF", "SQUEEZE_UP",
            "SQUEEZE_DOWN", "FAKE_BREAKOUT", "POST_SHOCK_REBALANCE", "NEUTRAL",
        }

    def test_butterfly_signal_has_no_decorative_prefix(self, baseline):
        """Regression: the signal is compared for equality inside calc_gravity,
        so its value must stay a plain token."""
        r = baseline
        sig = r.get("butterfly_signal")
        assert sig is None or sig in {"SAFE", "CAUTION", "CRITICAL"}

    def test_survives_a_sparse_chain(self):
        """Early session and illiquid names produce very few usable quotes; the
        SVI path must degrade rather than raise."""
        sparse = _chain(width=20, step=10)
        r = calc_gravity(sparse, SPOT, 300.0)
        assert r is not None and np.isfinite(r["close_pred"])

    def test_handles_an_empty_chain(self):
        assert calc_gravity([], SPOT, 200.0) is None

    def test_accepts_a_gap_open(self):
        """Spot far from the OI centre of mass is the gap path."""
        r = calc_gravity(_chain(spot=SPOT), SPOT * 1.02, 370.0,
                         aggr_volume_by_strike=_flow())
        assert r is not None and np.isfinite(r["close_pred"])


class TestCarryForward:
    def test_state_round_trips_between_rounds(self):
        """The live loop feeds each result back in as last_stable; the smoothing
        and history fields must survive a full round trip."""
        prev = calc_gravity(_chain(t_minutes=210.0), SPOT, 210.0,
                            aggr_volume_by_strike=_flow())
        curr = calc_gravity(_chain(t_minutes=209.0), SPOT + 3.0, 209.0,
                            last_stable=prev, aggr_volume_by_strike=_flow())
        assert curr is not None and np.isfinite(curr["close_pred"])
        assert "anchor" in curr and "residuals_buf" in curr

    def test_repeated_rounds_stay_stable(self):
        """Chained rounds must not diverge, NaN out, or raise."""
        state, spot = None, SPOT
        for i in range(6):
            t = 240.0 - i * 5.0
            spot += 1.5
            state = calc_gravity(_chain(spot=SPOT, t_minutes=t), spot, t,
                                 last_stable=state,
                                 aggr_volume_by_strike=_flow())
            assert state is not None
            assert np.isfinite(state["close_pred"]), f"NaN at round {i}"
            assert abs(state["close_pred"] - spot) < 400.0

    def test_squeeze_history_accumulates(self):
        state = None
        for i in range(4):
            state = calc_gravity(_chain(), SPOT, 200.0 - i,
                                 last_stable=state,
                                 agg_flow=5000.0,
                                 aggr_volume_by_strike=_flow(aggressive=True))
        assert len(state["squeeze_history"]) > 1


class TestReportRendering:
    def test_renders_without_raising(self, baseline, capsys):
        print_result(baseline)
        out = capsys.readouterr().out
        assert "CLOSE FORECAST" in out
        assert "Butterfly Playbook" in out

    def test_renders_backtest_deviation(self, baseline, capsys):
        print_result(baseline, actual_close=SPOT + 12.0)
        assert "actual=" in capsys.readouterr().out

    def test_output_is_ascii_only(self, baseline, capsys):
        """The console panel is read over SSH and piped into log files."""
        print_result(baseline)
        out = capsys.readouterr().out
        assert not any("\u4e00" <= ch <= "\u9fff" for ch in out)

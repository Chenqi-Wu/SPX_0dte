"""OI structure detection, wall defensibility, and regime classification."""
import pytest

from spx_gravity.structure import (
    _wall_defensibility,
    classify_market_regime,
    detect_oi_structure,
)

SPOT, R, T = 7000.0, 0.045, 1.0 / 252.0
K_LO, K_HI = 6850, 7150


def _chain(call_oi, put_oi, iv=0.15):
    """Build a synthetic chain from {strike: oi} maps for calls and puts."""
    records, iv_cache = [], {}
    for strikes, otype in ((call_oi, "C"), (put_oi, "P")):
        for k, oi in strikes.items():
            records.append({"strike": k, "otype": otype, "oi": oi, "mid": 5.0})
            iv_cache[(k, otype)] = iv
    return records, iv_cache


def _flat(oi=200):
    return {k: oi for k in range(K_LO, K_HI + 1, 25)}


class TestOiStructure:
    def test_walls_respect_their_side_of_spot(self):
        """Regression for the v26 direction fix.

        A large ITM call block below spot is an intrinsic-value cluster, not
        resistance. The upper wall must still be found above spot.
        """
        calls = _flat()
        calls[6900] = 50_000          # heavy ITM call OI *below* spot
        calls[7100] = 8_000           # the genuine resistance above spot
        puts = _flat()
        puts[6900] = 8_000

        st = detect_oi_structure(*_chain(calls, puts), SPOT, R, T, K_LO, K_HI)
        assert st["upper_wall"] > SPOT, "upper wall must sit above spot"
        assert st["lower_wall"] < SPOT, "lower wall must sit below spot"
        assert st["upper_wall"] == 7100

    def test_identifies_a_bilateral_cage(self):
        calls, puts = _flat(), _flat()
        calls[7100] = 20_000
        puts[6900] = 20_000
        st = detect_oi_structure(*_chain(calls, puts), SPOT, R, T, K_LO, K_HI, sig_em=30.0)
        assert st["lower_wall"] < SPOT < st["upper_wall"]
        assert st["cage_width"] == st["upper_wall"] - st["lower_wall"]

    def test_call_dominance_shows_up_in_the_asymmetry(self):
        calls, puts = _flat(), _flat()
        calls[7100] = 40_000
        st = detect_oi_structure(*_chain(calls, puts), SPOT, R, T, K_LO, K_HI)
        assert st["asymmetry"] > 0.0, "positive asymmetry means heavier resistance above"

    def test_put_dominance_flips_the_asymmetry(self):
        calls, puts = _flat(), _flat()
        puts[6900] = 40_000
        st = detect_oi_structure(*_chain(calls, puts), SPOT, R, T, K_LO, K_HI)
        assert st["asymmetry"] < 0.0

    def test_asymmetry_is_a_normalised_ratio(self):
        calls, puts = _flat(), _flat()
        calls[7100] = 40_000
        st = detect_oi_structure(*_chain(calls, puts), SPOT, R, T, K_LO, K_HI)
        assert -1.0 <= st["asymmetry"] <= 1.0

    def test_empty_chain_degrades_without_raising(self):
        st = detect_oi_structure([], {}, SPOT, R, T, K_LO, K_HI)
        assert st["structure"] in {"unknown", "balanced"}


class TestWallDefensibility:
    BASE = {"upper_wall": 7100, "lower_wall": 6900,
            "upper_gex": 1000.0, "lower_gex": 1000.0}

    def test_light_attack_leaves_a_wall_defended(self):
        quiet = {7100: {"C_buy": 5, "C_sell": 5, "P_buy": 0, "P_sell": 0}}
        out = _wall_defensibility(self.BASE, quiet, t_minutes=200, spot=SPOT)
        assert out["upper_defens"] > out["lower_defens"] or out["upper_defens"] > 0.3

    def test_heavy_attack_reduces_defensibility(self):
        quiet = {7100: {"C_buy": 5, "C_sell": 5, "P_buy": 0, "P_sell": 0}}
        heavy = {7100: {"C_buy": 60_000, "C_sell": 60_000, "P_buy": 0, "P_sell": 0}}
        calm = _wall_defensibility(self.BASE, quiet, t_minutes=200, spot=SPOT)
        under_fire = _wall_defensibility(self.BASE, heavy, t_minutes=200, spot=SPOT)
        assert under_fire["upper_defens"] < calm["upper_defens"]

    def test_inverted_walls_return_safe_defaults(self):
        """Sanity guard: a wall structure pointing the wrong way must not
        silently produce a leak signal."""
        inverted = {"upper_wall": 6900, "lower_wall": 7100,
                    "upper_gex": 1000.0, "lower_gex": 1000.0}
        out = _wall_defensibility(inverted, {}, t_minutes=200, spot=SPOT)
        assert out["upper_defens"] >= 1.0 and out["lower_defens"] >= 1.0

    def test_missing_structure_returns_defaults(self):
        out = _wall_defensibility({}, {}, t_minutes=200, spot=SPOT)
        assert "upper_defens" in out and "lower_defens" in out

    def test_defensibility_decays_toward_the_close(self):
        """Less remaining time means less capacity to defend the same attack."""
        attack = {7100: {"C_buy": 5_000, "C_sell": 5_000, "P_buy": 0, "P_sell": 0}}
        early = _wall_defensibility(self.BASE, attack, t_minutes=360, spot=SPOT)
        late = _wall_defensibility(self.BASE, attack, t_minutes=15, spot=SPOT)
        assert late["upper_defens"] <= early["upper_defens"]


class TestRegimeClassification:
    def _snapshot(self, **over):
        base = {
            "squeeze_breakout": False, "squeeze_direction": 0, "flow_z": 0.0,
            "atm_iv": 0.15, "net_gex": 1e9, "gex_regime": "positive",
            "P_pcp": SPOT, "P_pin": SPOT, "P_energy": SPOT, "sigma_em": 30.0,
            "implied_move_used": 0.2, "skew_excess": 0.0, "iv_momentum": 0.0,
            "vol_regime": "NEUTRAL", "rnd_kurt": 3.0, "rnd_range_90": 100.0,
            "svi_rho": -0.3, "oi_structure": "balanced",
        }
        base.update(over)
        return base

    def test_returns_a_known_regime(self):
        assert classify_market_regime(self._snapshot()) in {
            "PIN", "VOL_CRUSH", "BREAKOUT", "RISK_OFF", "SQUEEZE_UP",
            "SQUEEZE_DOWN", "FAKE_BREAKOUT", "POST_SHOCK_REBALANCE", "NEUTRAL",
        }

    def test_downside_squeeze_takes_top_priority(self):
        """Downside risk outranks a pin even when the pin conditions also hold."""
        r = self._snapshot(squeeze_breakout=True, squeeze_direction=-1, flow_z=-5.0)
        assert classify_market_regime(r) == "SQUEEZE_DOWN"

    def test_upside_squeeze_is_detected(self):
        r = self._snapshot(squeeze_breakout=True, squeeze_direction=1, flow_z=5.0)
        assert classify_market_regime(r) == "SQUEEZE_UP"

    def test_direction_comes_from_flow_not_multiplier(self):
        """v23 regression: an old snapshot without squeeze_direction must fall
        back to the sign of flow_z rather than mislabelling the direction."""
        r = self._snapshot(squeeze_breakout=True, flow_z=-5.0)
        r.pop("squeeze_direction")
        assert classify_market_regime(r) == "SQUEEZE_DOWN"

    def test_quiet_positive_gex_near_the_pin_is_not_a_breakout(self):
        r = self._snapshot(atm_iv=0.12, implied_move_used=0.05)
        assert classify_market_regime(r) not in {"BREAKOUT", "SQUEEZE_UP", "SQUEEZE_DOWN"}

    def test_missing_fields_do_not_raise(self):
        assert isinstance(classify_market_regime({}), str)

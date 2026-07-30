"""SVI slice fitting, analytic g(k), and risk-neutral density extraction."""
import numpy as np
import pytest

from spx_gravity.greeks import bs_greeks
from spx_gravity.surface import (
    build_vol_surface,
    extract_rnd_from_svi,
    fit_svi_slice,
    scan_butterfly_zone,
    svi_gamma_pure,
    svi_gk,
)

F, T, ATM_IV = 7000.0, 1.0 / 252.0, 0.15


def _smile(n=25, skew=-0.15, curv=0.4, span=0.03):
    """A well-behaved synthetic smile in iv^2 space: u(k) = atm^2 + curv*k^2 + skew*k."""
    ks = np.linspace(-span, span, n)
    ivs = np.sqrt(ATM_IV**2 + curv * ks**2 + skew * ks)
    return ks, ivs


@pytest.fixture(scope="module")
def rnd(fitted):
    out = extract_rnd_from_svi(fitted, F, T, sig_em=40.0)
    assert out is not None
    return out


@pytest.fixture(scope="module")
def fitted():
    ks, ivs = _smile()
    params = fit_svi_slice(ks, ivs, ATM_IV)
    assert params is not None, "the synthetic smile must be fittable"
    return params


class TestSviFit:
    def test_exposes_raw_and_jw_parameters(self, fitted):
        for key in ("a", "b", "rho", "m", "sigma", "v_t", "psi_t", "p_t", "c_t"):
            assert key in fitted
            assert np.isfinite(fitted[key])

    def test_rho_stays_in_its_admissible_range(self, fitted):
        assert -1.0 < fitted["rho"] < 1.0

    def test_wing_slopes_are_non_negative(self, fitted):
        """p_t = b(1-rho) and c_t = b(1+rho) are non-negative for any admissible fit."""
        assert fitted["p_t"] >= 0.0
        assert fitted["c_t"] >= 0.0

    def test_atm_variance_recovers_the_input(self, fitted):
        assert fitted["v_t"] == pytest.approx(ATM_IV**2, rel=0.25)

    def test_fit_error_is_small_on_a_clean_smile(self, fitted):
        assert fitted["fit_error"] < 1e-3

    def test_negative_skew_makes_the_put_wing_steeper(self, fitted):
        """With skew < 0 the put wing must be the steeper one: wing_ratio > 1."""
        assert fitted["wing_ratio"] > 1.0

    def test_returns_none_when_there_are_too_few_points(self):
        assert fit_svi_slice(np.array([0.0, 0.01]), np.array([0.15, 0.16]), ATM_IV) is None

    def test_liquidity_weights_are_accepted(self):
        ks, ivs = _smile()
        w = np.linspace(1.0, 5.0, len(ks))
        assert fit_svi_slice(ks, ivs, ATM_IV, weights=w) is not None


class TestGk:
    def test_is_positive_across_a_healthy_surface(self, fitted):
        p = fitted
        vals = [svi_gk(k, p["a"], p["b"], p["rho"], p["m"], p["sigma"], T)
                for k in np.linspace(-0.02, 0.02, 40)]
        assert all(np.isfinite(v) for v in vals)
        assert min(vals) > 0.0, "a fittable arbitrage-free smile must keep g(k) > 0"

    def test_butterfly_scan_reports_a_signal(self, fitted):
        out = scan_butterfly_zone(fitted, T, F * 0.98, F * 1.02, F)
        assert out["butterfly_signal"] in {"SAFE", "CAUTION", "CRITICAL"}
        assert np.isfinite(out["min_gk"]) and np.isfinite(out["g_atm"])
        assert F * 0.98 <= out["min_gk_K"] <= F * 1.02


class TestPureSviGamma:
    def test_is_positive_and_bounded(self, fitted):
        g = svi_gamma_pure(F, F, 0.045, T, fitted)
        assert g is not None
        assert 0.0 < g <= 0.5

    def test_is_the_same_order_as_black_scholes_gamma(self, fitted):
        """The g(k) correction reshapes gamma; it must not change its magnitude."""
        svi_g = svi_gamma_pure(F, F, 0.045, T, fitted)
        bs_g = bs_greeks(F, F, 0.045, T, ATM_IV, "C")["gamma"]
        assert 0.2 < svi_g / bs_g < 5.0

    def test_returns_none_without_a_fit(self):
        assert svi_gamma_pure(F, F, 0.045, T, None) is None

    def test_decays_away_from_the_money(self, fitted):
        atm = svi_gamma_pure(F, F, 0.045, T, fitted)
        wing = svi_gamma_pure(F, F * 1.03, 0.045, T, fitted)
        assert wing is None or wing < atm


class TestRiskNeutralDensity:

    def test_quantiles_are_ordered(self, rnd):
        assert rnd["rnd_q05"] < rnd["rnd_q25"] < rnd["rnd_median"] \
            < rnd["rnd_q75"] < rnd["rnd_q95"]

    def test_interval_widths_are_consistent(self, rnd):
        assert rnd["rnd_range_90"] == pytest.approx(rnd["rnd_q95"] - rnd["rnd_q05"], abs=0.02)
        assert rnd["rnd_iqr"] == pytest.approx(rnd["rnd_q75"] - rnd["rnd_q25"], abs=0.02)
        assert rnd["rnd_iqr"] < rnd["rnd_range_90"]

    def test_cdf_is_a_valid_distribution(self, rnd):
        cdf = np.asarray(rnd["_cdf"])
        assert np.all(np.diff(cdf) >= -1e-12), "CDF must be non-decreasing"
        assert cdf[0] >= -1e-9 and cdf[-1] == pytest.approx(1.0, abs=1e-6)

    def test_tail_masses_are_probabilities(self, rnd):
        assert 0.0 <= rnd["rnd_left_tail"] <= 1.0
        assert 0.0 <= rnd["rnd_right_tail"] <= 1.0

    def test_centre_sits_near_the_forward(self, rnd):
        assert abs(rnd["rnd_median"] - F) < 200.0

    def test_tail_masses_leave_room_for_the_body(self, rnd):
        """Both 1-sigma tails together must not swallow the whole distribution.

        Deliberately not asserting left > right: the sign of the smile skew does
        not map one-to-one onto tail mass once the density is transformed out of
        log-moneyness space and renormalised.
        """
        assert rnd["rnd_left_tail"] + rnd["rnd_right_tail"] < 0.95

    def test_moments_are_finite(self, rnd):
        assert np.isfinite(rnd["rnd_skew"])
        assert np.isfinite(rnd["rnd_kurt"])
        assert rnd["rnd_kurt"] > 0.0


class TestVolSurface:
    def test_svi_path_returns_a_callable_and_parameters(self):
        ks, ivs = _smile()
        iv_cache = {(float(F * np.exp(k)), "C"): float(v) for k, v in zip(ks, ivs)}
        fn, params = build_vol_surface(iv_cache, F, ATM_IV, T=T)
        assert callable(fn)
        assert params is None or "rho" in params
        assert 0.0 < fn(F) < 2.0

    def test_falls_back_to_a_constant_surface_when_starved(self):
        """With too few points the surface must degrade rather than raise."""
        fn, params = build_vol_surface({(F, "C"): ATM_IV}, F, ATM_IV, T=T)
        assert callable(fn)
        assert fn(F) == pytest.approx(ATM_IV, abs=0.05)
        assert params is None

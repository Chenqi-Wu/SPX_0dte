"""Greeks, implied-volatility inversion, and the Poisson pin model."""
import math

import numpy as np
import pytest

from spx_gravity.greeks import bs_greeks, calc_iv, poisson_pin_prob

S, R, T, SIGMA = 7000.0, 0.045, 1.0 / 252.0, 0.15


class TestBlackScholes:
    def test_returns_the_full_greek_set(self):
        g = bs_greeks(S, S, R, T, SIGMA, "C")
        assert set(g) == {"price", "delta", "gamma", "vega", "vanna", "vomma", "charm"}
        assert all(np.isfinite(v) for v in g.values())

    def test_put_call_parity(self):
        c = bs_greeks(S, S, R, T, SIGMA, "C")["price"]
        p = bs_greeks(S, S, R, T, SIGMA, "P")["price"]
        assert c - p == pytest.approx(S - S * math.exp(-R * T), abs=1e-6)

    def test_delta_signs_and_bounds(self):
        assert 0.0 < bs_greeks(S, S, R, T, SIGMA, "C")["delta"] < 1.0
        assert -1.0 < bs_greeks(S, S, R, T, SIGMA, "P")["delta"] < 0.0

    def test_gamma_and_vega_are_strike_independent_of_type(self):
        """Gamma and vega are identical for a call and a put at the same strike."""
        c = bs_greeks(S, S, R, T, SIGMA, "C")
        p = bs_greeks(S, S, R, T, SIGMA, "P")
        assert c["gamma"] == pytest.approx(p["gamma"], rel=1e-9)
        assert c["vega"] == pytest.approx(p["vega"], rel=1e-9)

    def test_gamma_peaks_near_the_money(self):
        atm = bs_greeks(S, S, R, T, SIGMA, "C")["gamma"]
        otm = bs_greeks(S, S * 1.02, R, T, SIGMA, "C")["gamma"]
        itm = bs_greeks(S, S * 0.98, R, T, SIGMA, "C")["gamma"]
        assert atm > otm and atm > itm

    def test_price_is_monotonic_in_volatility(self):
        prices = [bs_greeks(S, S, R, T, s, "C")["price"] for s in (0.10, 0.15, 0.25)]
        assert prices == sorted(prices)

    @pytest.mark.parametrize("otype", ["C", "P"])
    def test_price_respects_the_no_arbitrage_lower_bound(self, otype):
        """European lower bounds are discounted: C >= S - Ke^-rT, P >= Ke^-rT - S.

        A deep ITM European put legitimately trades below K - S, so the
        undiscounted intrinsic is the wrong bound to assert on.
        """
        K = S * 0.97 if otype == "C" else S * 1.03
        disc = K * math.exp(-R * T)
        bound = max(S - disc, 0.0) if otype == "C" else max(disc - S, 0.0)
        assert bs_greeks(S, K, R, T, SIGMA, otype)["price"] >= bound - 1e-6


class TestImpliedVolatility:
    @pytest.mark.parametrize("true_iv", [0.10, 0.15, 0.30])
    @pytest.mark.parametrize("otype", ["C", "P"])
    def test_round_trip_recovers_the_input_vol(self, true_iv, otype):
        price = bs_greeks(S, S, R, T, true_iv, otype)["price"]
        assert calc_iv(price, S, S, R, T, otype) == pytest.approx(true_iv, abs=1e-3)

    def test_round_trip_holds_away_from_the_money(self):
        K = S * 1.01
        price = bs_greeks(S, K, R, T, 0.20, "C")["price"]
        assert calc_iv(price, S, K, R, T, "C") == pytest.approx(0.20, abs=5e-3)

    def test_returns_none_for_an_unpriceable_quote(self):
        """A price below intrinsic has no implied vol and must not raise."""
        assert calc_iv(0.0, S, S * 0.5, R, T, "C") is None


class TestPoissonPin:
    def test_stays_within_the_theoretical_bounds(self):
        """P(N odd) = 0.5(1 - e^-2L) is bounded by [0, 0.5] for all lambda."""
        for gamma_rel in (0.0, 0.5, 1.0, 5.0):
            for dist in (0.0, 1.0, 4.0):
                p = poisson_pin_prob(gamma_rel, 2000, 10_000, dist, 0.5)
                assert 0.0 <= p <= 0.5

    def test_increases_with_gamma_concentration(self):
        low = poisson_pin_prob(0.2, 2000, 10_000, 0.2, 0.5)
        high = poisson_pin_prob(1.5, 2000, 10_000, 0.2, 0.5)
        assert high > low

    def test_decays_with_distance_from_the_pin(self):
        near = poisson_pin_prob(1.0, 2000, 10_000, 0.1, 0.5)
        far = poisson_pin_prob(1.0, 2000, 10_000, 3.0, 0.5)
        assert near > far

    def test_zero_gamma_gives_no_pin(self):
        assert poisson_pin_prob(0.0, 2000, 10_000, 0.5, 0.5) == pytest.approx(0.0, abs=1e-9)

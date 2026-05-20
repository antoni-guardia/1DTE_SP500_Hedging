import numpy as np
import pytest
from scipy.stats import norm

from src.stochastic_models.black_scholes.pricer import (
    _bs_d1_d2,
    bs_price,
    bs_forward_delta,
    bs_vega,
    bs_price_and_forward_delta,
)

# ----------------------------------------------------------------------
# Tolerances
# ----------------------------------------------------------------------

TOL_CLOSED_FORM = 1e-12
TOL_PARITY = 1e-10
TOL_BOUNDS = 1e-12
TOL_FD = 5e-5
FD_H_F = 1e-4  # relative bump for ∂/∂F (1 bp of forward)
FD_H_SIGMA = 1e-4  # absolute bump for ∂/∂σ


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture
def atm_params() -> dict:
    """Forward-ATM, no dividend equivalent."""
    return dict(F=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20)


@pytest.fixture
def hull_params() -> dict:
    """
    Hull 7e, Example 15.6 in forward parametrization.
    Original: S=42, K=40, T=0.5, r=0.10, q=0.0, sigma=0.20.
    F = S·exp(r·T) = 42·exp(0.05) ≈ 44.152.
    Reference: C ≈ 4.7594, P ≈ 0.8086.
    """
    return dict(F=42.0 * np.exp(0.05), K=40.0, T=0.5, r=0.10, sigma=0.20)


# Grid of (F, K, T, r, sigma) for parametrised tests.
PARAM_GRID = [
    # (F,      K,     T,    r,    sigma)
    (100.0, 100.0, 1 / 365, 0.05, 0.15),  # 1DTE ATM, typical SPX
    (100.0, 95.0, 1 / 365, 0.05, 0.18),  # 1DTE ITM call / OTM put
    (100.0, 105.0, 1 / 365, 0.05, 0.22),  # 1DTE OTM call / ITM put
    (100.0, 100.0, 5 / 365, 0.05, 0.20),  # 5D ATM
    (100.0, 100.0, 30 / 365, 0.05, 0.20),  # 1M ATM
    (100.0, 100.0, 1.0, 0.05, 0.20),  # 1Y ATM
    (100.0, 110.0, 0.25, 0.03, 0.30),  # high-vol OTM call
    (100.0, 90.0, 0.25, 0.03, 0.30),  # high-vol ITM call
    (1.0, 1.0, 1.0, 0.00, 0.40),  # dimensionless, zero r
]
PARAM_IDS = [f"{i}" for i in range(len(PARAM_GRID))]


# =====================================================================
# _bs_d1_d2
# =====================================================================


class TestD1D2:

    def test_identity_d1_minus_d2_equals_sigma_sqrt_T(self, atm_params):
        p = atm_params
        d1, d2 = _bs_d1_d2(p["F"], p["K"], p["T"], p["sigma"])
        assert d1 - d2 == pytest.approx(
            p["sigma"] * np.sqrt(p["T"]), abs=TOL_CLOSED_FORM
        )

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    def test_identity_holds_across_grid(self, F, K, T, r, sigma):
        d1, d2 = _bs_d1_d2(F, K, T, sigma)
        assert d1 - d2 == pytest.approx(sigma * np.sqrt(T), abs=TOL_CLOSED_FORM)

    def test_forward_atm_d1_equals_half_sigma_sqrt_T(self):
        # F = K (forward-ATM) ⇒ d1 = +½σ√T, d2 = −½σ√T.
        T, sigma = 0.5, 0.20
        F = K = 100.0
        d1, d2 = _bs_d1_d2(F, K, T, sigma)
        half = 0.5 * sigma * np.sqrt(T)
        assert d1 == pytest.approx(+half, abs=TOL_CLOSED_FORM)
        assert d2 == pytest.approx(-half, abs=TOL_CLOSED_FORM)

    def test_higher_F_increases_d1(self):
        # Higher forward ⇒ higher log-moneyness ⇒ higher d1.
        d1_lo, _ = _bs_d1_d2(90.0, 100.0, 1.0, 0.20)
        d1_hi, _ = _bs_d1_d2(110.0, 100.0, 1.0, 0.20)
        assert d1_hi > d1_lo

    def test_vectorized_spot(self):
        F = np.array([80.0, 100.0, 120.0])
        d1, d2 = _bs_d1_d2(F, 100.0, 1.0, 0.20)
        assert d1.shape == (3,)
        assert np.all(np.diff(d1) > 0)
        assert np.all(np.diff(d2) > 0)


# =====================================================================
# bs_price
# =====================================================================


class TestBSPrice:

    # --- reference values ------------------------------------------------

    def test_hull_example_call(self, hull_params):
        got = bs_price(option_type="call", **hull_params)
        assert float(got) == pytest.approx(4.76, abs=5e-3)

    def test_hull_example_put(self, hull_params):
        got = bs_price(option_type="put", **hull_params)
        assert float(got) == pytest.approx(0.81, abs=5e-3)

    def test_hull_example_independent_closed_form(self, hull_params):
        """
        Independent closed-form re-derivation using scipy primitives directly.
        Catches any discrepancy between bs_price and the textbook formula.
        """
        F, K, T, r, sigma = (hull_params[k] for k in ("F", "K", "T", "r", "sigma"))
        sqrtT = np.sqrt(T)
        d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * sqrtT)
        d2 = d1 - sigma * sqrtT
        disc = np.exp(-r * T)
        ref_call = disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
        ref_put = disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
        assert float(bs_price(option_type="call", **hull_params)) == pytest.approx(
            ref_call, abs=1e-13
        )
        assert float(bs_price(option_type="put", **hull_params)) == pytest.approx(
            ref_put, abs=1e-13
        )

    # --- invariants ------------------------------------------------------

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    def test_put_call_parity(self, F, K, T, r, sigma):
        C = bs_price(F, K, T, r, sigma, "call")
        P = bs_price(F, K, T, r, sigma, "put")
        parity = (F - K) * np.exp(-r * T)
        assert (C - P) == pytest.approx(parity, abs=TOL_PARITY)

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    def test_non_negativity_and_bounds(self, F, K, T, r, sigma):
        C = bs_price(F, K, T, r, sigma, "call")
        P = bs_price(F, K, T, r, sigma, "put")
        disc = np.exp(-r * T)
        assert C >= -TOL_BOUNDS
        assert P >= -TOL_BOUNDS
        assert C <= F * disc + TOL_BOUNDS
        assert P <= K * disc + TOL_BOUNDS
        assert C >= max(F * disc - K * disc, 0.0) - TOL_BOUNDS
        assert P >= max(K * disc - F * disc, 0.0) - TOL_BOUNDS

    # --- limit behavior --------------------------------------------------

    def test_T_zero_call_returns_intrinsic(self):
        assert bs_price(120.0, 100.0, 0.0, 0.05, 0.20, "call") == pytest.approx(20.0)
        assert bs_price(80.0, 100.0, 0.0, 0.05, 0.20, "call") == pytest.approx(0.0)

    def test_T_zero_put_returns_intrinsic(self):
        assert bs_price(120.0, 100.0, 0.0, 0.05, 0.20, "put") == pytest.approx(0.0)
        assert bs_price(80.0, 100.0, 0.0, 0.05, 0.20, "put") == pytest.approx(20.0)

    def test_T_negative_treated_as_expiry(self):
        assert bs_price(100.0, 100.0, -1e-3, 0.05, 0.20, "call") == pytest.approx(0.0)

    def test_deep_ITM_call_approaches_forward_discounted(self):
        # Deep ITM: C → (F − K)·e^{−rT}.
        F, K, T, r = 10_000.0, 100.0, 1.0, 0.05
        C = bs_price(F, K, T, r, 0.20, "call")
        assert C == pytest.approx((F - K) * np.exp(-r * T), rel=1e-8)

    def test_deep_OTM_call_vanishes(self):
        C = bs_price(1.0, 10_000.0, 1.0, 0.05, 0.20, "call")
        assert C == pytest.approx(0.0, abs=1e-12)

    # --- vectorization ---------------------------------------------------

    def test_vectorized_spot_matches_scalar(self):
        F_vec = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        P_vec = bs_price(F_vec, 100.0, 0.5, 0.05, 0.20, "call")
        P_loop = np.array(
            [bs_price(float(f), 100.0, 0.5, 0.05, 0.20, "call") for f in F_vec]
        )
        np.testing.assert_allclose(P_vec, P_loop, atol=TOL_CLOSED_FORM)

    # --- error handling --------------------------------------------------

    def test_invalid_option_type_raises(self):
        with pytest.raises(ValueError, match="option_type"):
            bs_price(100.0, 100.0, 1.0, 0.05, 0.20, "straddle")

    def test_invalid_option_type_at_T_zero_raises(self):
        with pytest.raises(ValueError, match="option_type"):
            bs_price(100.0, 100.0, 0.0, 0.05, 0.20, "straddle")


# =====================================================================
# bs_forward_delta
# =====================================================================


class TestBSForwardDelta:

    # --- parity and bounds ----------------------------------------------

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    def test_put_call_delta_parity(self, F, K, T, r, sigma):
        DC = bs_forward_delta(F, K, T, r, sigma, "call")
        DP = bs_forward_delta(F, K, T, r, sigma, "put")
        assert (DC - DP) == pytest.approx(np.exp(-r * T), abs=TOL_PARITY)

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    def test_delta_bounds(self, F, K, T, r, sigma):
        DC = bs_forward_delta(F, K, T, r, sigma, "call")
        DP = bs_forward_delta(F, K, T, r, sigma, "put")
        disc = np.exp(-r * T)
        assert 0.0 - TOL_BOUNDS <= DC <= disc + TOL_BOUNDS
        assert -disc - TOL_BOUNDS <= DP <= 0.0 + TOL_BOUNDS

    # --- forward-ATM anchor ---------------------------------------------

    def test_forward_ATM_call_delta(self):
        # F = K ⇒ d1 = ½σ√T ⇒ forward_delta = e^{−rT} · N(½σ√T).
        T, r, sigma = 0.5, 0.05, 0.20
        F = K = 100.0
        DC = bs_forward_delta(F, K, T, r, sigma, "call")
        expected = np.exp(-r * T) * norm.cdf(0.5 * sigma * np.sqrt(T))
        assert DC == pytest.approx(expected, abs=TOL_CLOSED_FORM)

    # --- finite-difference consistency ----------------------------------

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_delta_matches_central_FD_of_price(self, F, K, T, r, sigma, opt_type):
        h = FD_H_F * max(F, 1.0)
        P_up = bs_price(F + h, K, T, r, sigma, opt_type)
        P_dn = bs_price(F - h, K, T, r, sigma, opt_type)
        fd = (P_up - P_dn) / (2 * h)
        analytic = bs_forward_delta(F, K, T, r, sigma, opt_type)
        assert fd == pytest.approx(analytic, abs=TOL_FD)

    # --- limit behavior --------------------------------------------------

    def test_T_zero_call_delta_indicator(self):
        assert float(bs_forward_delta(120.0, 100.0, 0.0, 0.05, 0.20, "call")) == 1.0
        assert float(bs_forward_delta(80.0, 100.0, 0.0, 0.05, 0.20, "call")) == 0.0
        assert float(bs_forward_delta(80.0, 100.0, 0.0, 0.05, 0.20, "put")) == -1.0
        assert float(bs_forward_delta(120.0, 100.0, 0.0, 0.05, 0.20, "put")) == 0.0

    def test_deep_ITM_call_delta_approaches_disc(self):
        DC = bs_forward_delta(10_000.0, 100.0, 1.0, 0.05, 0.20, "call")
        assert DC == pytest.approx(np.exp(-0.05), rel=1e-10)

    def test_deep_OTM_call_delta_vanishes(self):
        DC = bs_forward_delta(1.0, 10_000.0, 1.0, 0.05, 0.20, "call")
        assert DC == pytest.approx(0.0, abs=1e-10)

    # --- error handling --------------------------------------------------

    def test_invalid_option_type_raises(self):
        with pytest.raises(ValueError, match="option_type"):
            bs_forward_delta(100.0, 100.0, 1.0, 0.05, 0.20, "strangle")


# =====================================================================
# bs_vega
# =====================================================================


class TestBSVega:

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    def test_non_negativity(self, F, K, T, r, sigma):
        v = bs_vega(F, K, T, r, sigma)
        assert float(v) >= -TOL_BOUNDS

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    def test_vega_matches_central_FD_of_call_price(self, F, K, T, r, sigma):
        up = bs_price(F, K, T, r, sigma + FD_H_SIGMA, "call")
        dn = bs_price(F, K, T, r, sigma - FD_H_SIGMA, "call")
        fd = (up - dn) / (2 * FD_H_SIGMA)
        analytic = bs_vega(F, K, T, r, sigma)
        assert fd == pytest.approx(float(analytic), abs=TOL_FD * max(F, 1.0))

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    def test_vega_matches_central_FD_of_put_price(self, F, K, T, r, sigma):
        up = bs_price(F, K, T, r, sigma + FD_H_SIGMA, "put")
        dn = bs_price(F, K, T, r, sigma - FD_H_SIGMA, "put")
        fd = (up - dn) / (2 * FD_H_SIGMA)
        analytic = bs_vega(F, K, T, r, sigma)
        assert fd == pytest.approx(float(analytic), abs=TOL_FD * max(F, 1.0))

    def test_T_zero_returns_zero(self):
        v = bs_vega(100.0, 100.0, 0.0, 0.05, 0.20)
        assert float(v) == 0.0

    def test_deep_OTM_vega_vanishes(self):
        v = bs_vega(100.0, 10_000.0, 0.01, 0.05, 0.20)
        assert float(v) == pytest.approx(0.0, abs=1e-12)

    def test_forward_ATM_vega_formula(self):
        # F = K ⇒ vega = F · e^{−rT} · φ(½σ√T) · √T.
        T, r, sigma = 0.5, 0.05, 0.20
        F = K = 100.0
        v = bs_vega(F, K, T, r, sigma)
        expected = F * np.exp(-r * T) * norm.pdf(0.5 * sigma * np.sqrt(T)) * np.sqrt(T)
        assert float(v) == pytest.approx(expected, abs=TOL_CLOSED_FORM)

    def test_vectorized_spot(self):
        F = np.array([80.0, 100.0, 120.0])
        v = bs_vega(F, 100.0, 1.0, 0.05, 0.20)
        assert v.shape == (3,)
        # Vega maximised near forward-ATM.
        assert v[1] >= v[0] and v[1] >= v[2]


# =====================================================================
# bs_price_and_forward_delta
# =====================================================================


class TestBSPriceAndForwardDelta:

    @pytest.mark.parametrize("F,K,T,r,sigma", PARAM_GRID, ids=PARAM_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_joint_matches_separate_calls(self, F, K, T, r, sigma, opt_type):
        price_joint, delta_joint = bs_price_and_forward_delta(
            F, K, T, r, sigma, opt_type
        )
        price_sep = bs_price(F, K, T, r, sigma, opt_type)
        delta_sep = bs_forward_delta(F, K, T, r, sigma, opt_type)
        assert float(price_joint) == pytest.approx(
            float(price_sep), abs=TOL_CLOSED_FORM
        )
        assert float(delta_joint) == pytest.approx(
            float(delta_sep), abs=TOL_CLOSED_FORM
        )

    def test_T_zero_joint_call(self):
        p, d = bs_price_and_forward_delta(120.0, 100.0, 0.0, 0.05, 0.20, "call")
        assert float(p) == pytest.approx(20.0)
        assert float(d) == pytest.approx(1.0)

    def test_T_zero_joint_put(self):
        p, d = bs_price_and_forward_delta(80.0, 100.0, 0.0, 0.05, 0.20, "put")
        assert float(p) == pytest.approx(20.0)
        assert float(d) == pytest.approx(-1.0)

    def test_vectorized_joint_matches_separate(self):
        F = np.array([80.0, 100.0, 120.0])
        p_j, d_j = bs_price_and_forward_delta(F, 100.0, 0.5, 0.05, 0.20, "call")
        p_s = bs_price(F, 100.0, 0.5, 0.05, 0.20, "call")
        d_s = bs_forward_delta(F, 100.0, 0.5, 0.05, 0.20, "call")
        np.testing.assert_allclose(p_j, p_s, atol=TOL_CLOSED_FORM)
        np.testing.assert_allclose(d_j, d_s, atol=TOL_CLOSED_FORM)

    def test_invalid_option_type_raises(self):
        with pytest.raises(ValueError, match="option_type"):
            bs_price_and_forward_delta(100.0, 100.0, 1.0, 0.05, 0.20, "butterfly")

    def test_invalid_option_type_at_T_zero_raises(self):
        with pytest.raises(ValueError, match="option_type"):
            bs_price_and_forward_delta(100.0, 100.0, 0.0, 0.05, 0.20, "butterfly")

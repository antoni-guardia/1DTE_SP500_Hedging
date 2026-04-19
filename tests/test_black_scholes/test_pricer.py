"""
Unit tests for ``src.black_scholes.pricer``.

Covers: ``_bs_d1_d2``, ``bs_price``, ``bs_delta``, ``bs_vega``, ``bs_price_and_delta``.

Test strategy (ordered by decreasing theoretical strength):
    1.  Reference values (Hull 7e, Example 15.6) — sanity anchor.
    2.  Closed-form invariants — put-call parity, d1 − d2 = σ√T.
    3.  No-arbitrage bounds — max(Se^{-qT} − Ke^{-rT}, 0) ≤ C ≤ Se^{-qT}.
    4.  Limit behavior — T↓0, deep ITM/OTM, σ→0.
    5.  Greek consistency via central finite differences of ``bs_price``
        (Δ = ∂price/∂S, vega = ∂price/∂σ).
    6.  Put-call delta parity:  Δ_C − Δ_P = e^{-qT}.
    7.  Put-call vega equality.
    8.  Vectorization: array results equal scalar results element-wise.
    9.  Joint ``bs_price_and_delta`` bit-matches separate ``bs_price`` /
        ``bs_delta`` calls.

Pytest invocation:
    pytest -v tests/test_black_scholes.py
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from src.black_scholes.pricer import (
    _bs_d1_d2,
    bs_price,
    bs_delta,
    bs_vega,
    bs_price_and_delta,
)


# ----------------------------------------------------------------------
# Tolerances
# ----------------------------------------------------------------------

TOL_CLOSED_FORM = 1e-12  # closed-form ↔ closed-form
TOL_PARITY = 1e-10  # put-call parity residual
TOL_BOUNDS = 1e-12  # no-arb bound residual
TOL_FD = 5e-5  # central-difference vs analytic Greek
FD_H_S = 1e-4  # relative bump for ∂/∂S (1 bp of spot).
# Do NOT enlarge: central-difference error
# is O(h² · Speed), and Speed = ∂³C/∂S³
# explodes for short-dated ATM options.
FD_H_SIGMA = 1e-4  # bump for ∂/∂σ (absolute, 1 bp of vol)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture
def atm_params() -> dict:
    """ATM, no dividend."""
    return dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20, q=0.0)


@pytest.fixture
def hull_params() -> dict:
    """Hull 7e, Example 15.6. Reference: C = 4.7594, P = 0.8086."""
    return dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20, q=0.0)


@pytest.fixture
def div_params() -> dict:
    """ATM with continuous dividend — exercises Garman-Kohlhagen path."""
    return dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25, q=0.03)


# A grid of param combinations for parametrized tests.
# Mix: ATM/ITM/OTM, short/medium T, low/high vol, with/without dividend.
PARAM_GRID = [
    # (S,     K,     T,    r,    sigma, q)
    (100.0, 100.0, 1 / 365, 0.05, 0.15, 0.00),  # 1DTE ATM, typical SPX
    (100.0, 95.0, 1 / 365, 0.05, 0.18, 0.02),  # 1DTE ITM call / OTM put
    (100.0, 105.0, 1 / 365, 0.05, 0.22, 0.02),  # 1DTE OTM call / ITM put
    (100.0, 100.0, 5 / 365, 0.05, 0.20, 0.02),  # 5D ATM
    (100.0, 100.0, 30 / 365, 0.05, 0.20, 0.02),  # 1M ATM
    (100.0, 100.0, 1.0, 0.05, 0.20, 0.02),  # 1Y ATM
    (100.0, 110.0, 0.25, 0.03, 0.30, 0.01),  # high-vol OTM call
    (100.0, 90.0, 0.25, 0.03, 0.30, 0.01),  # high-vol ITM call
    (1.0, 1.0, 1.0, 0.00, 0.40, 0.00),  # dimensionless, zero r/q
]
PARAM_IDS = [f"{i}" for i in range(len(PARAM_GRID))]


# =====================================================================
# _bs_d1_d2
# =====================================================================


class TestD1D2:

    def test_identity_d1_minus_d2_equals_sigma_sqrt_T(self, atm_params):
        d1, d2 = _bs_d1_d2(**atm_params)
        expected = atm_params["sigma"] * np.sqrt(atm_params["T"])
        assert d1 - d2 == pytest.approx(expected, abs=TOL_CLOSED_FORM)

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    def test_identity_holds_across_grid(self, S, K, T, r, sigma, q):
        d1, d2 = _bs_d1_d2(S, K, T, r, sigma, q)
        assert d1 - d2 == pytest.approx(sigma * np.sqrt(T), abs=TOL_CLOSED_FORM)

    def test_atm_forward_d1_equals_half_sigma_sqrt_T(self):
        # When S*e^{(r-q)T} = K (i.e. forward-ATM), d1 = ½σ√T, d2 = −½σ√T.
        T, r, sigma, q = 0.5, 0.05, 0.20, 0.03
        K = 100.0
        S = K * np.exp(-(r - q) * T)
        d1, d2 = _bs_d1_d2(S, K, T, r, sigma, q)
        half = 0.5 * sigma * np.sqrt(T)
        assert d1 == pytest.approx(+half, abs=TOL_CLOSED_FORM)
        assert d2 == pytest.approx(-half, abs=TOL_CLOSED_FORM)

    def test_dividend_shifts_d1_downward(self):
        base = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20)
        d1_no_q, _ = _bs_d1_d2(**base, q=0.0)
        d1_q, _ = _bs_d1_d2(**base, q=0.03)
        # Dividend yield enters drift negatively: r−q drops ⇒ d1 drops.
        assert d1_q < d1_no_q
        # The exact shift is −q*T / (σ√T) = −q√T/σ.
        expected_shift = -0.03 * np.sqrt(1.0) / 0.20
        assert (d1_q - d1_no_q) == pytest.approx(expected_shift, abs=TOL_CLOSED_FORM)

    def test_vectorized_spot(self):
        S = np.array([80.0, 100.0, 120.0])
        d1, d2 = _bs_d1_d2(S, 100.0, 1.0, 0.05, 0.20, q=0.0)
        assert d1.shape == (3,)
        # Monotone in S (log-moneyness is increasing).
        assert np.all(np.diff(d1) > 0)
        assert np.all(np.diff(d2) > 0)


# =====================================================================
# bs_price
# =====================================================================


class TestBSPrice:

    # --- reference values ------------------------------------------------
    # Anchor: Hull 7e, Example 15.6. Published values are C ≈ 4.76, P ≈ 0.81.
    # We test against the *rounded* textbook figures — that is the only
    # externally verifiable claim. Tight-precision correctness is handled by
    # put-call parity and FD-vs-analytic tests; no need to bake 15 digits of a
    # scipy evaluation into a "reference".

    def test_hull_example_call(self, hull_params):
        got = bs_price(option_type="call", **hull_params)
        assert float(got) == pytest.approx(4.76, abs=5e-3)

    def test_hull_example_put(self, hull_params):
        got = bs_price(option_type="put", **hull_params)
        assert float(got) == pytest.approx(0.81, abs=5e-3)

    def test_hull_example_independent_closed_form(self, hull_params):
        """
        Independent closed-form re-derivation using scipy primitives directly.
        If this drifts from bs_price by more than float noise, the pricer is
        actually wrong — the Hull rounded tests above are too loose to catch it.
        """
        S, K, T, r, sigma, q = (
            hull_params[k] for k in ("S", "K", "T", "r", "sigma", "q")
        )
        sqrtT = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
        d2 = d1 - sigma * sqrtT
        ref_call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        ref_put = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(
            -d1
        )
        assert float(bs_price(option_type="call", **hull_params)) == pytest.approx(
            ref_call, abs=1e-13
        )
        assert float(bs_price(option_type="put", **hull_params)) == pytest.approx(
            ref_put, abs=1e-13
        )

    # --- invariants ------------------------------------------------------

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    def test_put_call_parity(self, S, K, T, r, sigma, q):
        C = bs_price(S, K, T, r, sigma, "call", q)
        P = bs_price(S, K, T, r, sigma, "put", q)
        parity = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert (C - P) == pytest.approx(parity, abs=TOL_PARITY)

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    def test_non_negativity_and_bounds(self, S, K, T, r, sigma, q):
        C = bs_price(S, K, T, r, sigma, "call", q)
        P = bs_price(S, K, T, r, sigma, "put", q)
        assert C >= -TOL_BOUNDS
        assert P >= -TOL_BOUNDS
        # Upper bounds: C ≤ S e^{-qT}, P ≤ K e^{-rT}.
        assert C <= S * np.exp(-q * T) + TOL_BOUNDS
        assert P <= K * np.exp(-r * T) + TOL_BOUNDS
        # Lower bounds: C ≥ max(Se^{-qT} − Ke^{-rT}, 0), symmetric for P.
        assert C >= max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0) - TOL_BOUNDS
        assert P >= max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0) - TOL_BOUNDS

    # --- limit behavior --------------------------------------------------

    def test_T_zero_call_returns_intrinsic(self):
        assert bs_price(120.0, 100.0, 0.0, 0.05, 0.20, "call") == pytest.approx(20.0)
        assert bs_price(80.0, 100.0, 0.0, 0.05, 0.20, "call") == pytest.approx(0.0)

    def test_T_zero_put_returns_intrinsic(self):
        assert bs_price(120.0, 100.0, 0.0, 0.05, 0.20, "put") == pytest.approx(0.0)
        assert bs_price(80.0, 100.0, 0.0, 0.05, 0.20, "put") == pytest.approx(20.0)

    def test_T_negative_treated_as_expiry(self):
        # Defensive: T<0 should not crash.
        assert bs_price(100.0, 100.0, -1e-3, 0.05, 0.20, "call") == pytest.approx(0.0)

    def test_deep_ITM_call_approaches_forward_discounted(self):
        # Deep ITM: C → S e^{-qT} − K e^{-rT}.
        C = bs_price(10_000.0, 100.0, 1.0, 0.05, 0.20, "call", q=0.02)
        parity = 10_000.0 * np.exp(-0.02) - 100.0 * np.exp(-0.05)
        assert C == pytest.approx(parity, rel=1e-8)

    def test_deep_OTM_call_vanishes(self):
        C = bs_price(1.0, 10_000.0, 1.0, 0.05, 0.20, "call", q=0.0)
        assert C == pytest.approx(0.0, abs=1e-12)

    # --- vectorization ---------------------------------------------------

    def test_vectorized_spot_matches_scalar(self):
        S_vec = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        P_vec = bs_price(S_vec, 100.0, 0.5, 0.05, 0.20, "call")
        P_loop = np.array(
            [bs_price(float(s), 100.0, 0.5, 0.05, 0.20, "call") for s in S_vec]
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
# bs_delta
# =====================================================================


class TestBSDelta:

    # --- parity and bounds ----------------------------------------------

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    def test_put_call_delta_parity(self, S, K, T, r, sigma, q):
        DC = bs_delta(S, K, T, r, sigma, "call", q)
        DP = bs_delta(S, K, T, r, sigma, "put", q)
        assert (DC - DP) == pytest.approx(np.exp(-q * T), abs=TOL_PARITY)

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    def test_delta_bounds(self, S, K, T, r, sigma, q):
        DC = bs_delta(S, K, T, r, sigma, "call", q)
        DP = bs_delta(S, K, T, r, sigma, "put", q)
        disc_q = np.exp(-q * T)
        assert 0.0 - TOL_BOUNDS <= DC <= disc_q + TOL_BOUNDS
        assert -disc_q - TOL_BOUNDS <= DP <= 0.0 + TOL_BOUNDS

    # --- forward-ATM anchor ---------------------------------------------

    def test_ATM_forward_call_delta_half_times_disc_q(self):
        # Forward-ATM ⇒ d1 = ½σ√T ⇒ N(d1) > ½, but e^{-qT}N(d1) takes a tight known value.
        T, r, sigma, q = 0.5, 0.05, 0.20, 0.03
        K = 100.0
        S = K * np.exp(-(r - q) * T)
        DC = bs_delta(S, K, T, r, sigma, "call", q)
        expected = np.exp(-q * T) * norm.cdf(0.5 * sigma * np.sqrt(T))
        assert DC == pytest.approx(expected, abs=TOL_CLOSED_FORM)

    # --- finite-difference consistency ----------------------------------

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_delta_matches_central_FD_of_price(self, S, K, T, r, sigma, q, opt_type):
        # Central difference of bs_price w.r.t. S.
        h = FD_H_S * max(S, 1.0)
        P_up = bs_price(S + h, K, T, r, sigma, opt_type, q)
        P_dn = bs_price(S - h, K, T, r, sigma, opt_type, q)
        fd = (P_up - P_dn) / (2 * h)
        analytic = bs_delta(S, K, T, r, sigma, opt_type, q)
        assert fd == pytest.approx(analytic, abs=TOL_FD)

    # --- limit behavior --------------------------------------------------

    def test_T_zero_call_delta_indicator(self):
        # At expiry, Δ_C = 1_{S>K}, Δ_P = −1_{S<K}.
        assert float(bs_delta(120.0, 100.0, 0.0, 0.05, 0.20, "call")) == 1.0
        assert float(bs_delta(80.0, 100.0, 0.0, 0.05, 0.20, "call")) == 0.0
        assert float(bs_delta(80.0, 100.0, 0.0, 0.05, 0.20, "put")) == -1.0
        assert float(bs_delta(120.0, 100.0, 0.0, 0.05, 0.20, "put")) == 0.0

    def test_deep_ITM_call_delta_approaches_disc_q(self):
        DC = bs_delta(10_000.0, 100.0, 1.0, 0.05, 0.20, "call", q=0.03)
        assert DC == pytest.approx(np.exp(-0.03), rel=1e-10)

    def test_deep_OTM_call_delta_vanishes(self):
        DC = bs_delta(1.0, 10_000.0, 1.0, 0.05, 0.20, "call", q=0.0)
        assert DC == pytest.approx(0.0, abs=1e-10)

    # --- error handling --------------------------------------------------

    def test_invalid_option_type_raises(self):
        with pytest.raises(ValueError, match="option_type"):
            bs_delta(100.0, 100.0, 1.0, 0.05, 0.20, "strangle")


# =====================================================================
# bs_vega
# =====================================================================


class TestBSVega:

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    def test_non_negativity(self, S, K, T, r, sigma, q):
        v = bs_vega(S, K, T, r, sigma, q)
        assert float(v) >= -TOL_BOUNDS

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    def test_vega_matches_central_FD_of_call_price(self, S, K, T, r, sigma, q):
        # Central difference of bs_price w.r.t. σ.
        up = bs_price(S, K, T, r, sigma + FD_H_SIGMA, "call", q)
        dn = bs_price(S, K, T, r, sigma - FD_H_SIGMA, "call", q)
        fd = (up - dn) / (2 * FD_H_SIGMA)
        analytic = bs_vega(S, K, T, r, sigma, q)
        assert fd == pytest.approx(float(analytic), abs=TOL_FD * max(S, 1.0))

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    def test_vega_matches_central_FD_of_put_price(self, S, K, T, r, sigma, q):
        # Vega is same for call and put (put-call parity differentiated in σ
        # gives 0, since parity is σ-free).
        up = bs_price(S, K, T, r, sigma + FD_H_SIGMA, "put", q)
        dn = bs_price(S, K, T, r, sigma - FD_H_SIGMA, "put", q)
        fd = (up - dn) / (2 * FD_H_SIGMA)
        analytic = bs_vega(S, K, T, r, sigma, q)
        assert fd == pytest.approx(float(analytic), abs=TOL_FD * max(S, 1.0))

    def test_T_zero_returns_zero(self):
        v = bs_vega(100.0, 100.0, 0.0, 0.05, 0.20)
        assert float(v) == 0.0

    def test_deep_OTM_vega_vanishes(self):
        # Far from the money with short T, vega → 0 (norm.pdf(d1) → 0).
        v = bs_vega(100.0, 10_000.0, 0.01, 0.05, 0.20)
        assert float(v) == pytest.approx(0.0, abs=1e-12)

    def test_ATM_forward_vega_formula(self):
        # At forward-ATM, d1 = ½σ√T, so vega = Se^{-qT}√T · φ(½σ√T).
        T, r, sigma, q = 0.5, 0.05, 0.20, 0.03
        K = 100.0
        S = K * np.exp(-(r - q) * T)
        v = bs_vega(S, K, T, r, sigma, q)
        expected = S * np.exp(-q * T) * norm.pdf(0.5 * sigma * np.sqrt(T)) * np.sqrt(T)
        assert float(v) == pytest.approx(expected, abs=TOL_CLOSED_FORM)

    def test_vectorized_spot(self):
        S = np.array([80.0, 100.0, 120.0])
        v = bs_vega(S, 100.0, 1.0, 0.05, 0.20)
        assert v.shape == (3,)
        # Vega is maximized near forward-ATM; away from there it decays.
        assert v[1] >= v[0] and v[1] >= v[2]


# =====================================================================
# bs_price_and_delta
# =====================================================================


class TestBSPriceAndDelta:

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAM_GRID, ids=PARAM_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_joint_matches_separate_calls(self, S, K, T, r, sigma, q, opt_type):
        price_joint, delta_joint = bs_price_and_delta(S, K, T, r, sigma, opt_type, q)
        price_sep = bs_price(S, K, T, r, sigma, opt_type, q)
        delta_sep = bs_delta(S, K, T, r, sigma, opt_type, q)
        # The joint function is just a rearrangement — should match bit-for-bit.
        assert float(price_joint) == pytest.approx(
            float(price_sep), abs=TOL_CLOSED_FORM
        )
        assert float(delta_joint) == pytest.approx(
            float(delta_sep), abs=TOL_CLOSED_FORM
        )

    def test_T_zero_joint_call(self):
        p, d = bs_price_and_delta(120.0, 100.0, 0.0, 0.05, 0.20, "call")
        assert float(p) == pytest.approx(20.0)
        assert float(d) == pytest.approx(1.0)

    def test_T_zero_joint_put(self):
        p, d = bs_price_and_delta(80.0, 100.0, 0.0, 0.05, 0.20, "put")
        assert float(p) == pytest.approx(20.0)
        assert float(d) == pytest.approx(-1.0)

    def test_vectorized_joint_matches_separate(self):
        S = np.array([80.0, 100.0, 120.0])
        p_j, d_j = bs_price_and_delta(S, 100.0, 0.5, 0.05, 0.20, "call")
        p_s = bs_price(S, 100.0, 0.5, 0.05, 0.20, "call")
        d_s = bs_delta(S, 100.0, 0.5, 0.05, 0.20, "call")
        np.testing.assert_allclose(p_j, p_s, atol=TOL_CLOSED_FORM)
        np.testing.assert_allclose(d_j, d_s, atol=TOL_CLOSED_FORM)

    def test_invalid_option_type_raises(self):
        with pytest.raises(ValueError, match="option_type"):
            bs_price_and_delta(100.0, 100.0, 1.0, 0.05, 0.20, "butterfly")

    def test_invalid_option_type_at_T_zero_raises(self):
        with pytest.raises(ValueError, match="option_type"):
            bs_price_and_delta(100.0, 100.0, 0.0, 0.05, 0.20, "butterfly")

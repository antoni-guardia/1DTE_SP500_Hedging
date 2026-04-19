"""
Unit tests for ``src.merton.pricer``.

Covers:
    _jd_sum_params, jd_pricer, jd_delta, jd_price_and_delta

Strategy: focus on LIMIT CONDITIONS and INVARIANTS. There is no canonical
"Hull example" for Merton — published reference prices are parameterization-
dependent and framework-sensitive, so anchoring on them is circular. Instead,
the validation rests on three classes of identities that are *independent* of
any particular implementation.

    (1) Model reductions — Merton must collapse to BS in two limits:
          (a) λ = 0                     : no jumps ever fire
          (b) μ_j = 0 AND δ_j = 0        : jumps fire but are size-0
        Both are EXACT at the PDE/SDE level, i.e. modulo Poisson-truncation
        residual only. For λ̃T ≤ 5 at N=20 that residual is below 1e-13.

    (2) Martingale / no-arbitrage invariants, analytically exact under
        the Merton drift compensator r_n = r − λμ + n·log(1+μ)/T:
          (a) Put-call parity       C − P = Se^{−qT} − Ke^{−rT}
          (b) Non-negativity and upper bounds from BS building blocks
          (c) Jensen: Merton ≥ BS at matched σ, because jumps add
              log-return variance while preserving the forward, and the
              call payoff is convex in log-price.

    (3) Limit regimes:
          (a) T → 0                  : intrinsic value (delegation path)
          (b) S → ∞  (call)          : forward-discounted lower bound
          (c) S → 0  (call), K → ∞   : price vanishes
          (d) Truncation order N     : stability as N ↑ from default to 80.

    (4) Greek-pricer consistency:
          (a) Δ = ∂price/∂S via central finite difference.
              Bump is 1 bp of S (FD_H_S = 1e-4). Do NOT enlarge — at short T
              the ATM Speed = ∂³C/∂S³ is large and dominates as O(h²·Speed).
          (b) Joint jd_price_and_delta bit-matches separate calls.

The calibration functions (jd_rmse, jd_calibration) are intentionally NOT
tested here: on a synthetic surface recovery is confounded by identifiability
(σ/λ/δ are weakly separated at a single maturity), and the dependency graph
reaches into helper modules with their own test surfaces. Test them at the
helper level and via end-to-end calibration-diagnostic runs, not here.

Pytest invocation:
    pytest -v tests/test_merton.py
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import poisson

from src.black_scholes.pricer import bs_price, bs_delta
from src.merton.pricer import (
    _jd_sum_params,
    jd_pricer,
    jd_delta,
    jd_price_and_delta,
)


# ----------------------------------------------------------------------
# Tolerances
# ----------------------------------------------------------------------

TOL_CLOSED_FORM = 1e-10
TOL_PARITY = 1e-9  # Merton parity residual = O(truncation)
TOL_PARITY_HIGH = 1e-6  # looser for aggressive λ (still conservative)
TOL_BS_LIMIT = 1e-12  # λ=0 reduction is exact up to floating point
TOL_FD = 1e-4  # FD vs analytic Greek
FD_H_S = 1e-4  # relative bump for ∂/∂S (1 bp of spot).
# Short-T ATM Speed is large: bigger h ⇒
# truncation error blows past tolerance.


# ----------------------------------------------------------------------
# Fixtures: canonical Merton parameter sets
# ----------------------------------------------------------------------


@pytest.fixture
def bs_only_params() -> dict:
    """λ=0: Merton ≡ BS exactly, regardless of (μ, δ)."""
    return dict(lambda_j=0.0, mu_j=0.1, delta_j=0.2)


@pytest.fixture
def zero_jump_size_params() -> dict:
    """μ=δ=0 (jumps fire but have size 0): Merton ≡ BS for any λ."""
    return dict(lambda_j=2.0, mu_j=0.0, delta_j=0.0)


@pytest.fixture
def realistic_params() -> dict:
    """Neighborhood of typical SPX-calibrated Merton params."""
    return dict(lambda_j=0.50, mu_j=-0.05, delta_j=0.15)


@pytest.fixture
def aggressive_params() -> dict:
    """High-intensity jumps — stresses the Poisson truncation."""
    return dict(lambda_j=5.0, mu_j=-0.10, delta_j=0.25)


BASE_GRID = [
    # (S,     K,     T,    r,    sigma, q)
    (100.0, 100.0, 1 / 365, 0.05, 0.15, 0.00),  # 1DTE ATM — the thesis target
    (100.0, 95.0, 1 / 365, 0.05, 0.18, 0.02),  # 1DTE ITM call
    (100.0, 105.0, 1 / 365, 0.05, 0.22, 0.02),  # 1DTE OTM call
    (100.0, 100.0, 5 / 365, 0.05, 0.20, 0.02),  # 5DTE ATM
    (100.0, 100.0, 30 / 365, 0.05, 0.20, 0.02),  # 1M ATM
    (100.0, 110.0, 0.25, 0.03, 0.30, 0.01),  # 3M OTM
    (100.0, 90.0, 0.25, 0.03, 0.30, 0.01),  # 3M ITM
]
BASE_IDS = [f"{i}" for i in range(len(BASE_GRID))]


# =====================================================================
# _jd_sum_params — structural correctness of the per-term parameters
# =====================================================================


class TestJDSumParams:

    def test_shapes(self, realistic_params):
        N = 20
        r_n, sigma_n, w_n = _jd_sum_params(
            T=1.0, r=0.05, sigma=0.20, **realistic_params, N=N
        )
        assert r_n.shape == (N + 1,)
        assert sigma_n.shape == (N + 1,)
        assert w_n.shape == (N + 1,)

    def test_n0_equals_r_and_sigma(self, realistic_params):
        # r_0 = r − λμ; σ_0 = σ. Independent of N, T.
        r, sigma = 0.05, 0.20
        T = 0.5
        r_n, sigma_n, _ = _jd_sum_params(
            T=T, r=r, sigma=sigma, **realistic_params, N=10
        )
        expected_r0 = r - realistic_params["lambda_j"] * realistic_params["mu_j"]
        assert r_n[0] == pytest.approx(expected_r0, abs=TOL_CLOSED_FORM)
        assert sigma_n[0] == pytest.approx(sigma, abs=TOL_CLOSED_FORM)

    def test_weights_non_negative(self, realistic_params):
        _, _, w_n = _jd_sum_params(T=1.0, r=0.05, sigma=0.20, **realistic_params, N=30)
        assert np.all(w_n >= 0.0)

    def test_weights_sum_to_one_for_large_N(self, realistic_params):
        # With N=60 and λ̃T=0.475, residual mass < 1e-40. Sum must hit 1.
        _, _, w_n = _jd_sum_params(T=1.0, r=0.05, sigma=0.20, **realistic_params, N=60)
        assert w_n.sum() == pytest.approx(1.0, abs=1e-14)

    def test_weights_match_scipy_poisson(self, realistic_params):
        # Direct formula check. Bug target: off-by-one on n, wrong λ̃.
        T = 1.0
        lambda_tilde = realistic_params["lambda_j"] * (1 + realistic_params["mu_j"])
        _, _, w_n = _jd_sum_params(T=T, r=0.05, sigma=0.20, **realistic_params, N=20)
        expected = poisson.pmf(np.arange(21), lambda_tilde * T)
        np.testing.assert_allclose(w_n, expected, atol=TOL_CLOSED_FORM)

    def test_lambda_zero_mass_on_n0(self, bs_only_params):
        _, _, w_n = _jd_sum_params(T=1.0, r=0.05, sigma=0.20, **bs_only_params, N=10)
        assert w_n[0] == pytest.approx(1.0, abs=TOL_CLOSED_FORM)
        assert np.all(np.abs(w_n[1:]) < TOL_CLOSED_FORM)

    def test_zero_jump_sizes_rn_equals_r_sigman_equals_sigma(
        self, zero_jump_size_params
    ):
        # μ=δ=0 ⇒ r_n = r (log1p(0)=0 and −λμ=0) and σ_n = σ.
        # This is what makes the "μ=δ=0 ⇒ Merton=BS" reduction work.
        r, sigma, T = 0.05, 0.20, 1.0
        r_n, sigma_n, _ = _jd_sum_params(
            T=T, r=r, sigma=sigma, **zero_jump_size_params, N=15
        )
        np.testing.assert_allclose(r_n, r, atol=TOL_CLOSED_FORM)
        np.testing.assert_allclose(sigma_n, sigma, atol=TOL_CLOSED_FORM)

    def test_sigma_n_monotone_in_n(self, realistic_params):
        # σ_n² = σ² + n·δ²/T, strictly increasing when δ > 0.
        _, sigma_n, _ = _jd_sum_params(
            T=1.0, r=0.05, sigma=0.20, **realistic_params, N=15
        )
        assert np.all(np.diff(sigma_n) > 0)


# =====================================================================
# jd_pricer — reductions, invariants, limits
# =====================================================================


class TestJDPricer:

    # --- BS reductions (the core sanity anchor) -------------------------

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_lambda_zero_reduces_to_BS(
        self, S, K, T, r, sigma, q, opt_type, bs_only_params
    ):
        merton = jd_pricer(S, K, T, r, sigma, opt_type, q=q, **bs_only_params)
        bs = bs_price(S, K, T, r, sigma, opt_type, q)
        assert float(merton) == pytest.approx(float(bs), abs=TOL_BS_LIMIT)

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_zero_jump_sizes_reduces_to_BS(
        self, S, K, T, r, sigma, q, opt_type, zero_jump_size_params
    ):
        # λ arbitrary, μ=δ=0 ⇒ each per-term BS call is identical, Poisson
        # weights sum to 1 (up to truncation), so Merton ≡ BS.
        merton = jd_pricer(S, K, T, r, sigma, opt_type, q=q, **zero_jump_size_params)
        bs = bs_price(S, K, T, r, sigma, opt_type, q)
        assert float(merton) == pytest.approx(float(bs), abs=TOL_CLOSED_FORM)

    # --- martingale invariants ------------------------------------------

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    def test_put_call_parity(self, S, K, T, r, sigma, q, realistic_params):
        C = jd_pricer(S, K, T, r, sigma, "call", q=q, **realistic_params)
        P = jd_pricer(S, K, T, r, sigma, "put", q=q, **realistic_params)
        parity = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert float(C - P) == pytest.approx(parity, abs=TOL_PARITY)

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    def test_put_call_parity_aggressive(self, S, K, T, r, sigma, q, aggressive_params):
        # Parity must still hold under high λ — stresses truncation. If this
        # fails and realistic_params passes, MERTON_N_SUM is too small for the
        # λ̃T regime the calibrator can reach.
        C = jd_pricer(S, K, T, r, sigma, "call", q=q, **aggressive_params)
        P = jd_pricer(S, K, T, r, sigma, "put", q=q, **aggressive_params)
        parity = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert float(C - P) == pytest.approx(parity, abs=TOL_PARITY_HIGH)

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    def test_non_negativity_and_upper_bounds(
        self, S, K, T, r, sigma, q, realistic_params
    ):
        C = jd_pricer(S, K, T, r, sigma, "call", q=q, **realistic_params)
        P = jd_pricer(S, K, T, r, sigma, "put", q=q, **realistic_params)
        assert float(C) >= -1e-12
        assert float(P) >= -1e-12
        # Each BS building-block respects these bounds; Poisson weights
        # are a (sub-)probability measure ⇒ the sum does too.
        assert float(C) <= S * np.exp(-q * T) + 1e-10
        assert float(P) <= K * np.exp(-r * T) + 1e-10

    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_jensen_merton_dominates_BS_at_matched_sigma(
        self, opt_type, realistic_params
    ):
        """
        Jensen's bound. Under both Merton-Q and BS-Q the forward is
        S·exp((r-q)T) (the drift compensator is built into r_n). Jumps add
        log-return variance: Var_M(log S_T) = σ²T + λT(ν_J² + δ²) > σ²T.
        Since max(S_T−K, 0) is convex in log S_T, a mean-preserving spread
        raises the price. Hence Merton ≥ BS at matched σ.

        Sanity: catches sign errors in the compensator that would silently
        leave parity-correct prices but place Merton BELOW BS.
        """
        S, K, T, r, sigma, q = 100.0, 100.0, 0.25, 0.03, 0.20, 0.01
        merton = jd_pricer(S, K, T, r, sigma, opt_type, q=q, **realistic_params)
        bs = bs_price(S, K, T, r, sigma, opt_type, q)
        assert float(merton) >= float(bs) - 1e-12
        # Strict inequality required here (λ·(ν_J²+δ²) > 0). If Merton
        # matches BS to machine precision, the jump contribution vanished
        # — almost certainly a bug.
        assert float(merton) - float(bs) > 1e-4

    # --- limit regimes ---------------------------------------------------

    def test_T_zero_returns_intrinsic(self, realistic_params):
        # T=0 delegates to BS with T=0; jumps cannot fire in an instant.
        assert jd_pricer(
            120.0, 100.0, 0.0, 0.05, 0.20, "call", **realistic_params
        ) == pytest.approx(20.0)
        assert jd_pricer(
            80.0, 100.0, 0.0, 0.05, 0.20, "put", **realistic_params
        ) == pytest.approx(20.0)
        assert jd_pricer(
            80.0, 100.0, 0.0, 0.05, 0.20, "call", **realistic_params
        ) == pytest.approx(0.0)
        assert jd_pricer(
            120.0, 100.0, 0.0, 0.05, 0.20, "put", **realistic_params
        ) == pytest.approx(0.0)

    def test_T_negative_treated_as_expiry(self, realistic_params):
        # Defensive: optimizer rounding errors can push T<0 in edge cases.
        p = jd_pricer(100.0, 100.0, -1e-3, 0.05, 0.20, "call", **realistic_params)
        assert float(p) == pytest.approx(0.0)

    def test_deep_ITM_call_approaches_forward_discounted(self, realistic_params):
        # S ≫ K ⇒ C → S·e^{−qT} − K·e^{−rT}. Tests that Poisson weights
        # sum to 1 and the drift compensator is correctly placed.
        S, K, T, r, q = 10_000.0, 100.0, 0.5, 0.05, 0.02
        C = jd_pricer(S, K, T, r, 0.20, "call", q=q, **realistic_params)
        forward_discounted = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert float(C) == pytest.approx(forward_discounted, rel=1e-8)

    def test_deep_OTM_call_vanishes(self, realistic_params):
        C = jd_pricer(1.0, 10_000.0, 1.0, 0.05, 0.20, "call", q=0.0, **realistic_params)
        assert float(C) == pytest.approx(0.0, abs=1e-10)

    def test_deep_OTM_put_vanishes(self, realistic_params):
        P = jd_pricer(
            10_000.0, 100.0, 1.0, 0.05, 0.20, "put", q=0.0, **realistic_params
        )
        assert float(P) == pytest.approx(0.0, abs=1e-8)

    # --- truncation stability -------------------------------------------

    @pytest.mark.parametrize("params_name", ["realistic_params", "aggressive_params"])
    def test_truncation_convergence(self, request, params_name):
        # Default N vs N=80. If this fails at aggressive_params but passes at
        # realistic_params, MERTON_N_SUM needs to be a function of λ̃T, not
        # a constant. The 0DTE/1DTE regime hides this because λ̃T is small,
        # but calibration can propose λ in the tens.
        params = request.getfixturevalue(params_name)
        S, K, T, r, sigma, q = 100.0, 100.0, 0.5, 0.05, 0.20, 0.02
        p_default = jd_pricer(S, K, T, r, sigma, "call", q=q, **params)
        p_large = jd_pricer(S, K, T, r, sigma, "call", q=q, N=80, **params)
        assert float(p_default) == pytest.approx(float(p_large), abs=1e-10)

    # --- vectorization contract -----------------------------------------

    def test_vectorized_spot_matches_scalar(self, realistic_params):
        S = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        P_vec = jd_pricer(S, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
        P_loop = np.array(
            [
                jd_pricer(float(s), 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
                for s in S
            ]
        )
        np.testing.assert_allclose(P_vec, P_loop, atol=TOL_CLOSED_FORM)

    def test_scalar_returns_float(self, realistic_params):
        p = jd_pricer(100.0, 100.0, 1.0, 0.05, 0.20, "call", **realistic_params)
        assert isinstance(p, float)

    def test_vector_returns_ndarray(self, realistic_params):
        p = jd_pricer(
            np.array([100.0, 110.0]), 100.0, 1.0, 0.05, 0.20, "call", **realistic_params
        )
        assert isinstance(p, np.ndarray)
        assert p.shape == (2,)


# =====================================================================
# jd_delta
# =====================================================================


class TestJDDelta:

    # --- BS reductions --------------------------------------------------

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_lambda_zero_reduces_to_BS_delta(
        self, S, K, T, r, sigma, q, opt_type, bs_only_params
    ):
        d_merton = jd_delta(S, K, T, r, sigma, opt_type, q=q, **bs_only_params)
        d_bs = bs_delta(S, K, T, r, sigma, opt_type, q)
        assert float(d_merton) == pytest.approx(float(d_bs), abs=TOL_BS_LIMIT)

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_zero_jump_sizes_reduces_to_BS_delta(
        self, S, K, T, r, sigma, q, opt_type, zero_jump_size_params
    ):
        d_merton = jd_delta(S, K, T, r, sigma, opt_type, q=q, **zero_jump_size_params)
        d_bs = bs_delta(S, K, T, r, sigma, opt_type, q)
        assert float(d_merton) == pytest.approx(float(d_bs), abs=TOL_CLOSED_FORM)

    # --- parity and bounds ----------------------------------------------

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    def test_put_call_delta_parity(self, S, K, T, r, sigma, q, realistic_params):
        DC = jd_delta(S, K, T, r, sigma, "call", q=q, **realistic_params)
        DP = jd_delta(S, K, T, r, sigma, "put", q=q, **realistic_params)
        assert float(DC - DP) == pytest.approx(np.exp(-q * T), abs=TOL_PARITY)

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    def test_delta_bounds(self, S, K, T, r, sigma, q, realistic_params):
        DC = jd_delta(S, K, T, r, sigma, "call", q=q, **realistic_params)
        DP = jd_delta(S, K, T, r, sigma, "put", q=q, **realistic_params)
        disc_q = np.exp(-q * T)
        assert 0.0 - 1e-12 <= float(DC) <= disc_q + 1e-12
        assert -disc_q - 1e-12 <= float(DP) <= 0.0 + 1e-12

    # --- finite-difference consistency ----------------------------------
    # Bump is 1 bp of S. At short T, ATM Speed = ∂³C/∂S³ ≈ 5e-3, so FD
    # truncation error ≈ h²·|Speed|/6 ≈ (0.01)²·5e-3/6 ≈ 8e-8. Well inside
    # TOL_FD=1e-4. With the earlier 1% bump this number was ~8e-4 and the
    # tests failed across the short-T grid.

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_delta_matches_central_FD_of_jd_pricer(
        self, S, K, T, r, sigma, q, opt_type, realistic_params
    ):
        h = FD_H_S * max(S, 1.0)
        P_up = jd_pricer(S + h, K, T, r, sigma, opt_type, q=q, **realistic_params)
        P_dn = jd_pricer(S - h, K, T, r, sigma, opt_type, q=q, **realistic_params)
        fd = (float(P_up) - float(P_dn)) / (2 * h)
        analytic = jd_delta(S, K, T, r, sigma, opt_type, q=q, **realistic_params)
        assert fd == pytest.approx(float(analytic), abs=TOL_FD)

    # --- limit behavior -------------------------------------------------

    def test_T_zero_delta_indicator(self, realistic_params):
        assert (
            float(jd_delta(120.0, 100.0, 0.0, 0.05, 0.20, "call", **realistic_params))
            == 1.0
        )
        assert (
            float(jd_delta(80.0, 100.0, 0.0, 0.05, 0.20, "call", **realistic_params))
            == 0.0
        )
        assert (
            float(jd_delta(80.0, 100.0, 0.0, 0.05, 0.20, "put", **realistic_params))
            == -1.0
        )
        assert (
            float(jd_delta(120.0, 100.0, 0.0, 0.05, 0.20, "put", **realistic_params))
            == 0.0
        )

    def test_deep_ITM_call_delta_approaches_disc_q(self, realistic_params):
        DC = jd_delta(
            10_000.0, 100.0, 1.0, 0.05, 0.20, "call", q=0.03, **realistic_params
        )
        assert float(DC) == pytest.approx(np.exp(-0.03), rel=1e-8)

    def test_deep_OTM_call_delta_vanishes(self, realistic_params):
        DC = jd_delta(1.0, 10_000.0, 1.0, 0.05, 0.20, "call", q=0.0, **realistic_params)
        assert float(DC) == pytest.approx(0.0, abs=1e-10)

    # --- vectorization --------------------------------------------------

    def test_vectorized_spot(self, realistic_params):
        S = np.array([80.0, 100.0, 120.0])
        d = jd_delta(S, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
        assert d.shape == (3,)
        assert np.all(np.diff(d) > 0)  # monotone in S


# =====================================================================
# jd_price_and_delta — rearrangement identity with the separate calls
# =====================================================================


class TestJDPriceAndDelta:

    @pytest.mark.parametrize("S,K,T,r,sigma,q", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_joint_matches_separate(
        self, S, K, T, r, sigma, q, opt_type, realistic_params
    ):
        p_j, d_j = jd_price_and_delta(
            S, K, T, r, sigma, opt_type, q=q, **realistic_params
        )
        p_s = jd_pricer(S, K, T, r, sigma, opt_type, q=q, **realistic_params)
        d_s = jd_delta(S, K, T, r, sigma, opt_type, q=q, **realistic_params)
        # The joint call just shares the (r_n, σ_n, w_n) computation and the
        # BS-step; results must match to floating-point noise.
        assert float(p_j) == pytest.approx(float(p_s), abs=1e-12)
        assert float(d_j) == pytest.approx(float(d_s), abs=1e-12)

    def test_T_zero_call(self, realistic_params):
        p, d = jd_price_and_delta(
            120.0, 100.0, 0.0, 0.05, 0.20, "call", **realistic_params
        )
        assert float(p) == pytest.approx(20.0)
        assert float(d) == pytest.approx(1.0)

    def test_T_zero_put(self, realistic_params):
        p, d = jd_price_and_delta(
            80.0, 100.0, 0.0, 0.05, 0.20, "put", **realistic_params
        )
        assert float(p) == pytest.approx(20.0)
        assert float(d) == pytest.approx(-1.0)

    def test_vectorized_joint(self, realistic_params):
        S = np.array([80.0, 100.0, 120.0])
        p_j, d_j = jd_price_and_delta(
            S, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params
        )
        p_s = jd_pricer(S, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
        d_s = jd_delta(S, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
        np.testing.assert_allclose(p_j, p_s, atol=1e-12)
        np.testing.assert_allclose(d_j, d_s, atol=1e-12)

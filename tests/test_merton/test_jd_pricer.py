"""
Unit tests for ``src.merton.pricer``.

Covers:
    _jd_sum_params, jd_pricer, jd_forward_delta, jd_price_and_forward_delta

Strategy: focus on LIMIT CONDITIONS and INVARIANTS. Validation rests on
three classes of identities that are *independent* of any particular
implementation.

    (1) Model reductions — Merton must collapse to BS in two limits:
          (a) λ = 0                     : no jumps ever fire
          (b) μ_j = 0 AND δ_j = 0        : jumps fire but are size-0
        Both are EXACT at the PDE/SDE level, modulo Poisson-truncation
        residual only. For λ̃T ≤ 5 at N=20 that residual is below 1e-13.

    (2) Martingale / no-arbitrage invariants (q=0, forward parametrisation):
          (a) Put-call parity       C − P = (F − K) e^{−rT}
          (b) Non-negativity and upper bounds from BS building blocks
          (c) Jensen: Merton ≥ BS at matched σ, because jumps add
              log-return variance while preserving the forward.

    (3) Limit regimes:
          (a) T → 0  : intrinsic value
          (b) F → ∞  : forward-discounted lower bound
          (c) F → 0  : price vanishes
          (d) Truncation order N: stability as N ↑ from default to 80.

    (4) Greek-pricer consistency:
          (a) Forward Δ = ∂price/∂F via central finite difference (1 bp bump).
          (b) Joint jd_price_and_forward_delta bit-matches separate calls.

Pytest invocation:
    pytest -v tests/test_merton/test_jd_pricer.py
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import poisson

from src.black_scholes.pricer import bs_price, bs_forward_delta
from src.merton.pricer import (
    _jd_sum_params,
    jd_pricer,
    jd_forward_delta,
    jd_price_and_forward_delta,
)

# ----------------------------------------------------------------------
# Tolerances
# ----------------------------------------------------------------------

TOL_CLOSED_FORM = 1e-10
TOL_PARITY = 1e-9
TOL_PARITY_HIGH = 1e-6
TOL_BS_LIMIT = 1e-12
TOL_FD = 1e-4
FD_H_F = 1e-4  # relative bump for ∂/∂F (1 bp of forward)


# ----------------------------------------------------------------------
# Fixtures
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
    # (F,       K,     T,    r,    sigma)
    (100.0, 100.0, 1 / 365, 0.05, 0.15),  # 1DTE ATM — the thesis target
    (100.0, 95.0, 1 / 365, 0.05, 0.18),  # 1DTE ITM call
    (100.0, 105.0, 1 / 365, 0.05, 0.22),  # 1DTE OTM call
    (100.0, 100.0, 5 / 365, 0.05, 0.20),  # 5DTE ATM
    (100.0, 100.0, 30 / 365, 0.05, 0.20),  # 1M ATM
    (100.0, 110.0, 0.25, 0.03, 0.30),  # 3M OTM
    (100.0, 90.0, 0.25, 0.03, 0.30),  # 3M ITM
]
BASE_IDS = [f"{i}" for i in range(len(BASE_GRID))]


# =====================================================================
# _jd_sum_params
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
        _, _, w_n = _jd_sum_params(T=1.0, r=0.05, sigma=0.20, **realistic_params, N=60)
        assert w_n.sum() == pytest.approx(1.0, abs=1e-14)

    def test_weights_match_scipy_poisson(self, realistic_params):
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
        r, sigma, T = 0.05, 0.20, 1.0
        r_n, sigma_n, _ = _jd_sum_params(
            T=T, r=r, sigma=sigma, **zero_jump_size_params, N=15
        )
        np.testing.assert_allclose(r_n, r, atol=TOL_CLOSED_FORM)
        np.testing.assert_allclose(sigma_n, sigma, atol=TOL_CLOSED_FORM)

    def test_sigma_n_monotone_in_n(self, realistic_params):
        _, sigma_n, _ = _jd_sum_params(
            T=1.0, r=0.05, sigma=0.20, **realistic_params, N=15
        )
        assert np.all(np.diff(sigma_n) > 0)


# =====================================================================
# jd_pricer
# =====================================================================


class TestJDPricer:

    # --- BS reductions --------------------------------------------------

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_lambda_zero_reduces_to_BS(
        self, F, K, T, r, sigma, opt_type, bs_only_params
    ):
        merton = jd_pricer(F, K, T, r, sigma, opt_type, **bs_only_params)
        bs = bs_price(F, K, T, r, sigma, opt_type)
        assert float(merton) == pytest.approx(float(bs), abs=TOL_BS_LIMIT)

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_zero_jump_sizes_reduces_to_BS(
        self, F, K, T, r, sigma, opt_type, zero_jump_size_params
    ):
        merton = jd_pricer(F, K, T, r, sigma, opt_type, **zero_jump_size_params)
        bs = bs_price(F, K, T, r, sigma, opt_type)
        assert float(merton) == pytest.approx(float(bs), abs=TOL_CLOSED_FORM)

    # --- martingale invariants ------------------------------------------

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    def test_put_call_parity(self, F, K, T, r, sigma, realistic_params):
        C = jd_pricer(F, K, T, r, sigma, "call", **realistic_params)
        P = jd_pricer(F, K, T, r, sigma, "put", **realistic_params)
        parity = (F - K) * np.exp(-r * T)
        assert float(C - P) == pytest.approx(parity, abs=TOL_PARITY)

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    def test_put_call_parity_aggressive(self, F, K, T, r, sigma, aggressive_params):
        C = jd_pricer(F, K, T, r, sigma, "call", **aggressive_params)
        P = jd_pricer(F, K, T, r, sigma, "put", **aggressive_params)
        parity = (F - K) * np.exp(-r * T)
        assert float(C - P) == pytest.approx(parity, abs=TOL_PARITY_HIGH)

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    def test_non_negativity_and_upper_bounds(self, F, K, T, r, sigma, realistic_params):
        C = jd_pricer(F, K, T, r, sigma, "call", **realistic_params)
        P = jd_pricer(F, K, T, r, sigma, "put", **realistic_params)
        disc = np.exp(-r * T)
        assert float(C) >= -1e-12
        assert float(P) >= -1e-12
        assert float(C) <= F * disc + 1e-10
        assert float(P) <= K * disc + 1e-10

    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_jensen_merton_dominates_BS_at_matched_sigma(
        self, opt_type, realistic_params
    ):
        """
        Jensen's bound. Forward is S·exp(rT) under both Merton-Q and BS-Q.
        Jumps add log-return variance: Var_M(log S_T) = σ²T + λT(ν_J² + δ²) > σ²T.
        Since max(S_T−K, 0) is convex in log S_T, a mean-preserving spread raises
        the price. Hence Merton ≥ BS at matched σ.
        """
        F, K, T, r, sigma = 100.0, 100.0, 0.25, 0.03, 0.20
        merton = jd_pricer(F, K, T, r, sigma, opt_type, **realistic_params)
        bs = bs_price(F, K, T, r, sigma, opt_type)
        assert float(merton) >= float(bs) - 1e-12
        assert float(merton) - float(bs) > 1e-4

    # --- limit regimes --------------------------------------------------

    def test_T_zero_returns_intrinsic(self, realistic_params):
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
        p = jd_pricer(100.0, 100.0, -1e-3, 0.05, 0.20, "call", **realistic_params)
        assert float(p) == pytest.approx(0.0)

    def test_deep_ITM_call_approaches_forward_discounted(self, realistic_params):
        # F ≫ K ⇒ C → (F − K)·e^{−rT}.
        F, K, T, r = 10_000.0, 100.0, 0.5, 0.05
        C = jd_pricer(F, K, T, r, 0.20, "call", **realistic_params)
        forward_discounted = (F - K) * np.exp(-r * T)
        assert float(C) == pytest.approx(forward_discounted, rel=1e-8)

    def test_deep_OTM_call_vanishes(self, realistic_params):
        C = jd_pricer(1.0, 10_000.0, 1.0, 0.05, 0.20, "call", **realistic_params)
        assert float(C) == pytest.approx(0.0, abs=1e-10)

    def test_deep_OTM_put_vanishes(self, realistic_params):
        P = jd_pricer(10_000.0, 100.0, 1.0, 0.05, 0.20, "put", **realistic_params)
        assert float(P) == pytest.approx(0.0, abs=1e-8)

    # --- truncation stability -------------------------------------------

    @pytest.mark.parametrize("params_name", ["realistic_params", "aggressive_params"])
    def test_truncation_convergence(self, request, params_name):
        params = request.getfixturevalue(params_name)
        F, K, T, r, sigma = 100.0, 100.0, 0.5, 0.05, 0.20
        p_default = jd_pricer(F, K, T, r, sigma, "call", **params)
        p_large = jd_pricer(F, K, T, r, sigma, "call", N=80, **params)
        assert float(p_default) == pytest.approx(float(p_large), abs=1e-10)

    # --- vectorization contract -----------------------------------------

    def test_vectorized_spot_matches_scalar(self, realistic_params):
        F = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        P_vec = jd_pricer(F, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
        P_loop = np.array(
            [
                jd_pricer(float(f), 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
                for f in F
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
# jd_forward_delta
# =====================================================================


class TestJDForwardDelta:

    # --- BS reductions --------------------------------------------------

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_lambda_zero_reduces_to_BS_delta(
        self, F, K, T, r, sigma, opt_type, bs_only_params
    ):
        d_merton = jd_forward_delta(F, K, T, r, sigma, opt_type, **bs_only_params)
        d_bs = bs_forward_delta(F, K, T, r, sigma, opt_type)
        assert float(d_merton) == pytest.approx(float(d_bs), abs=TOL_BS_LIMIT)

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_zero_jump_sizes_reduces_to_BS_delta(
        self, F, K, T, r, sigma, opt_type, zero_jump_size_params
    ):
        d_merton = jd_forward_delta(
            F, K, T, r, sigma, opt_type, **zero_jump_size_params
        )
        d_bs = bs_forward_delta(F, K, T, r, sigma, opt_type)
        assert float(d_merton) == pytest.approx(float(d_bs), abs=TOL_CLOSED_FORM)

    # --- parity and bounds ----------------------------------------------

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    def test_put_call_delta_parity(self, F, K, T, r, sigma, realistic_params):
        DC = jd_forward_delta(F, K, T, r, sigma, "call", **realistic_params)
        DP = jd_forward_delta(F, K, T, r, sigma, "put", **realistic_params)
        assert float(DC - DP) == pytest.approx(np.exp(-r * T), abs=TOL_PARITY)

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    def test_delta_bounds(self, F, K, T, r, sigma, realistic_params):
        DC = jd_forward_delta(F, K, T, r, sigma, "call", **realistic_params)
        DP = jd_forward_delta(F, K, T, r, sigma, "put", **realistic_params)
        disc = np.exp(-r * T)
        assert 0.0 - 1e-12 <= float(DC) <= disc + 1e-12
        assert -disc - 1e-12 <= float(DP) <= 0.0 + 1e-12

    # --- finite-difference consistency ----------------------------------

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_delta_matches_central_FD_of_jd_pricer(
        self, F, K, T, r, sigma, opt_type, realistic_params
    ):
        h = FD_H_F * max(F, 1.0)
        P_up = jd_pricer(F + h, K, T, r, sigma, opt_type, **realistic_params)
        P_dn = jd_pricer(F - h, K, T, r, sigma, opt_type, **realistic_params)
        fd = (float(P_up) - float(P_dn)) / (2 * h)
        analytic = jd_forward_delta(F, K, T, r, sigma, opt_type, **realistic_params)
        assert fd == pytest.approx(float(analytic), abs=TOL_FD)

    # --- limit behavior -------------------------------------------------

    def test_T_zero_delta_indicator(self, realistic_params):
        assert (
            float(
                jd_forward_delta(
                    120.0, 100.0, 0.0, 0.05, 0.20, "call", **realistic_params
                )
            )
            == 1.0
        )
        assert (
            float(
                jd_forward_delta(
                    80.0, 100.0, 0.0, 0.05, 0.20, "call", **realistic_params
                )
            )
            == 0.0
        )
        assert (
            float(
                jd_forward_delta(
                    80.0, 100.0, 0.0, 0.05, 0.20, "put", **realistic_params
                )
            )
            == -1.0
        )
        assert (
            float(
                jd_forward_delta(
                    120.0, 100.0, 0.0, 0.05, 0.20, "put", **realistic_params
                )
            )
            == 0.0
        )

    def test_deep_ITM_call_delta_approaches_disc(self, realistic_params):
        r, T = 0.05, 1.0
        DC = jd_forward_delta(10_000.0, 100.0, T, r, 0.20, "call", **realistic_params)
        assert float(DC) == pytest.approx(np.exp(-r * T), rel=1e-8)

    def test_deep_OTM_call_delta_vanishes(self, realistic_params):
        DC = jd_forward_delta(
            1.0, 10_000.0, 1.0, 0.05, 0.20, "call", **realistic_params
        )
        assert float(DC) == pytest.approx(0.0, abs=1e-10)

    # --- vectorization --------------------------------------------------

    def test_vectorized_spot(self, realistic_params):
        F = np.array([80.0, 100.0, 120.0])
        d = jd_forward_delta(F, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
        assert d.shape == (3,)
        assert np.all(np.diff(d) > 0)


# =====================================================================
# jd_price_and_forward_delta
# =====================================================================


class TestJDPriceAndForwardDelta:

    @pytest.mark.parametrize("F,K,T,r,sigma", BASE_GRID, ids=BASE_IDS)
    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_joint_matches_separate(
        self, F, K, T, r, sigma, opt_type, realistic_params
    ):
        p_j, d_j = jd_price_and_forward_delta(
            F, K, T, r, sigma, opt_type, **realistic_params
        )
        p_s = jd_pricer(F, K, T, r, sigma, opt_type, **realistic_params)
        d_s = jd_forward_delta(F, K, T, r, sigma, opt_type, **realistic_params)
        assert float(p_j) == pytest.approx(float(p_s), abs=1e-12)
        assert float(d_j) == pytest.approx(float(d_s), abs=1e-12)

    def test_T_zero_call(self, realistic_params):
        p, d = jd_price_and_forward_delta(
            120.0, 100.0, 0.0, 0.05, 0.20, "call", **realistic_params
        )
        assert float(p) == pytest.approx(20.0)
        assert float(d) == pytest.approx(1.0)

    def test_T_zero_put(self, realistic_params):
        p, d = jd_price_and_forward_delta(
            80.0, 100.0, 0.0, 0.05, 0.20, "put", **realistic_params
        )
        assert float(p) == pytest.approx(20.0)
        assert float(d) == pytest.approx(-1.0)

    def test_vectorized_joint(self, realistic_params):
        F = np.array([80.0, 100.0, 120.0])
        p_j, d_j = jd_price_and_forward_delta(
            F, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params
        )
        p_s = jd_pricer(F, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
        d_s = jd_forward_delta(F, 100.0, 0.5, 0.05, 0.20, "call", **realistic_params)
        np.testing.assert_allclose(p_j, p_s, atol=1e-12)
        np.testing.assert_allclose(d_j, d_s, atol=1e-12)

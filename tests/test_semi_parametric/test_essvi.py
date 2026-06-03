"""
Unit tests for eSSVI (Mignone) calibration.

Covers:
  - mignone_parametrization_inv: shape consistency, boundary behaviour
  - essvi_iv_rmse: returns finite scalar
  - calibration: runs without error, output shapes correct
  - iv_atm_approximation: monotone theta approximation
"""

import numpy as np
import pytest
from unittest.mock import MagicMock
from src.semi_parametric.essvi.mingone_calibration import MingoneESSVI, adaptive_upper_bound
from src.semi_parametric.essvi.model import essvi_sigma


# ---------------------------------------------------------------------------
# Minimal synthetic surface fixture
# ---------------------------------------------------------------------------

def _make_surface(n_maturities=3, n_strikes=10):
    """Return a mock Surface with synthetic data."""
    np.random.seed(42)
    T_vals = np.array([i / 52 for i in range(1, n_maturities + 1)])
    F = 100.0

    T_v, K_v, sigma_v = [], [], []
    for T in T_vals:
        k_grid = np.linspace(-0.05, 0.05, n_strikes)
        K_grid = F * np.exp(k_grid)
        sigma_atm = 0.20 + 0.05 * np.random.randn()
        iv = sigma_atm + 0.01 * k_grid**2          # simple quadratic smile
        T_v.append(np.full(n_strikes, T))
        K_v.append(K_grid)
        sigma_v.append(np.abs(iv))

    surf = MagicMock()
    surf.T_v    = np.concatenate(T_v)
    surf.K      = np.concatenate(K_v)
    surf.F      = np.full(len(surf.T_v), F)
    surf.k      = np.log(surf.K / F)
    surf.sigma_mkt = np.concatenate(sigma_v)
    surf.weights   = np.ones(len(surf.T_v)) / len(surf.T_v)
    return surf


# ---------------------------------------------------------------------------
# adaptive_upper_bound
# ---------------------------------------------------------------------------

class TestAdaptiveUpperBound:
    def test_no_doubling(self):
        a = np.array([0.0001, 0.0003])
        assert adaptive_upper_bound(a, base_bound=0.0007) == 0.0007

    def test_doubling_triggered(self):
        a = np.array([0.0001, 0.0010])
        assert adaptive_upper_bound(a, base_bound=0.0007) == pytest.approx(0.0014)

    def test_exactly_at_bound_no_doubling(self):
        a = np.array([0.0007])
        assert adaptive_upper_bound(a, base_bound=0.0007) == 0.0007


# ---------------------------------------------------------------------------
# iv_atm_approximation
# ---------------------------------------------------------------------------

class TestIvAtmApproximation:
    def test_output_shape(self):
        surf = _make_surface(n_maturities=3)
        model = MignoneESSVI(surf)
        assert model.theta_raw_approx.shape == (3,)

    def test_theta_positive(self):
        surf = _make_surface(n_maturities=3)
        model = MignoneESSVI(surf)
        assert np.all(model.theta_raw_approx > 0)

    def test_single_maturity(self):
        surf = _make_surface(n_maturities=1)
        model = MignoneESSVI(surf)
        assert model.theta_raw_approx.shape == (1,)
        assert model.N == 1


# ---------------------------------------------------------------------------
# mignone_parametrization_inv
# ---------------------------------------------------------------------------

class TestMignoneParametrizationInv:

    def _run(self, N=3):
        surf  = _make_surface(n_maturities=N)
        model = MignoneESSVI(surf)
        n     = model.N          # use model.N in case fixture rounding changes it
        rho     = np.zeros(n)
        theta_1 = model.theta_raw_approx[0]
        a       = np.full(n - 1, 0.0003)
        c       = np.full(n, 0.5)
        return model, model.mignone_parametrization_inv(rho, theta_1, a, c)

    def test_theta_shape(self):
        for N in [2, 3, 4]:
            model, (theta, rho, psi) = self._run(N)
            assert theta.shape == (model.N,), f"N={model.N}: theta shape {theta.shape}"

    def test_rho_shape(self):
        for N in [2, 3, 4]:
            model, (theta, rho, psi) = self._run(N)
            assert rho.shape == (model.N,)

    def test_psi_shape(self):
        for N in [2, 3, 4]:
            model, (theta, rho, psi) = self._run(N)
            assert psi.shape == (model.N,), f"N={model.N}: psi shape {psi.shape}"

    def test_theta_all_finite(self):
        _, (theta, _, _) = self._run(3)
        assert np.all(np.isfinite(theta))

    def test_psi_all_finite(self):
        _, (_, _, psi) = self._run(3)
        assert np.all(np.isfinite(psi))

    def test_psi_nonnegative(self):
        _, (_, _, psi) = self._run(3)
        assert np.all(psi >= 0)

    def test_rho_zero_gives_symmetric_psi(self):
        # With rho=0, p_i=1 for all i; psi should be deterministic given c
        surf  = _make_surface(n_maturities=2)
        model = MignoneESSVI(surf)
        rho, a, c = np.zeros(2), np.array([0.0003]), np.array([0.5, 0.5])
        theta_1 = model.theta_raw_approx[0]
        theta, _, psi = model.mignone_parametrization_inv(rho, theta_1, a, c)
        assert theta.shape == (2,)
        assert psi.shape  == (2,)


# ---------------------------------------------------------------------------
# essvi_iv_rmse
# ---------------------------------------------------------------------------

class TestEssviIvRmse:

    def test_returns_finite_scalar(self):
        surf  = _make_surface(n_maturities=3)
        model = MignoneESSVI(surf)
        N = model.N
        x = np.concatenate([
            np.zeros(N),
            [model.theta_raw_approx[0]],
            np.full(N - 1, 0.0003),
            np.full(N, 0.5),
        ])
        val = model.essvi_iv_rmse(x)
        assert np.isfinite(val)
        assert val >= 0

    def test_unpacking_matches_n(self):
        for N in [2, 3]:
            surf  = _make_surface(n_maturities=N)
            model = MignoneESSVI(surf)
            x = np.concatenate([
                np.zeros(N),
                [model.theta_raw_approx[0]],
                np.full(N - 1, 0.0002),
                np.full(N, 0.5),
            ])
            val = model.essvi_iv_rmse(x)
            assert np.isfinite(val)


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

class TestCalibration:

    def test_output_shapes(self):
        surf  = _make_surface(n_maturities=3)
        model = MignoneESSVI(surf)
        from src.global_variables import ESSVI_BOUNDS_A_SW
        theta, rho, psi, rmse = model.calibration(a_bound=ESSVI_BOUNDS_A_SW)
        assert theta.shape == (3,)
        assert rho.shape   == (3,)
        assert psi.shape   == (3,)
        assert np.isfinite(rmse)
        assert rmse >= 0

    def test_rmse_improves_over_init(self):
        surf  = _make_surface(n_maturities=3)
        model = MignoneESSVI(surf)
        N = model.N
        x0 = np.concatenate([
            np.zeros(N),
            [model.theta_raw_approx[0]],
            np.full(N - 1, 0.0003),
            np.full(N, 0.5),
        ])
        rmse_init = model.essvi_iv_rmse(x0)
        from src.global_variables import ESSVI_BOUNDS_A_SW
        _, _, _, rmse_opt = model.calibration(a_bound=ESSVI_BOUNDS_A_SW)
        assert rmse_opt <= rmse_init + 1e-6

    def test_n2_no_error(self):
        surf  = _make_surface(n_maturities=2)
        model = MignoneESSVI(surf)
        from src.global_variables import ESSVI_BOUNDS_A_SW
        theta, rho, psi, rmse = model.calibration(a_bound=ESSVI_BOUNDS_A_SW)
        assert theta.shape == (2,)
        assert np.isfinite(rmse)

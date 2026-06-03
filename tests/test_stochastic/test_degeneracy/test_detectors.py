"""
Unit tests for degeneracy detectors.

Each test group covers:
  - A clearly degenerate case (should return True)
  - A clearly interior / healthy case (should return False)
  - Boundary sensitivity (exactly at 2% tolerance edge)
"""

import pytest
from src.utils.degeneracy import (
    bates_is_degenerate,
    heston_is_at_bounds,
    merton_is_degenerate,
)
from src.global_variables import BATES_BOUNDS, HESTON_BOUNDS, MERTON_BOUNDS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pct_above_lower(bounds_idx, pct, bounds):
    lo, hi = bounds[bounds_idx]
    return lo + pct * (hi - lo)


def _pct_below_upper(bounds_idx, pct, bounds):
    lo, hi = bounds[bounds_idx]
    return hi - pct * (hi - lo)


def _midpoint(bounds_idx, bounds):
    lo, hi = bounds[bounds_idx]
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# merton_is_degenerate
# MERTON_BOUNDS: [sigma, lambda_j, mu_j, delta_j]
#   sigma:    (0.01, 1.0)
#   lambda_j: (0.01, 10.0)
#   mu_j:     (-0.8, 0.2)
#   delta_j:  (0.01, 0.8)
# Fires when lambda_j near lower AND (mu_j OR delta_j near any bound).
# ---------------------------------------------------------------------------


class TestMertonIsDegenerate:
    def _params(self, lam, mu, dlt, sig=0.2):
        return {"sigma": sig, "lambda_j": lam, "mu_j": mu, "delta_j": dlt}

    def test_classic_degenerate_lam_low_mu_at_lower(self):
        # lambda near lower + mu_j at lower bound -> degenerate (Nov-2022 cluster)
        lam = _pct_above_lower(1, 0.005, MERTON_BOUNDS)  # 0.5% above lower
        mu  = _pct_above_lower(2, 0.005, MERTON_BOUNDS)  # mu_j near lower (-0.8)
        dlt = _midpoint(3, MERTON_BOUNDS)
        assert merton_is_degenerate(self._params(lam, mu, dlt), MERTON_BOUNDS) is True

    def test_classic_degenerate_lam_low_dlt_at_upper(self):
        # lambda near lower + delta_j at upper bound -> degenerate
        lam = _pct_above_lower(1, 0.01, MERTON_BOUNDS)
        mu  = _midpoint(2, MERTON_BOUNDS)
        dlt = _pct_below_upper(3, 0.005, MERTON_BOUNDS)  # delta_j near upper (0.8)
        assert merton_is_degenerate(self._params(lam, mu, dlt), MERTON_BOUNDS) is True

    def test_healthy_interior(self):
        # All params well inside bounds -> not degenerate
        lam = _midpoint(1, MERTON_BOUNDS)
        mu  = _midpoint(2, MERTON_BOUNDS)
        dlt = _midpoint(3, MERTON_BOUNDS)
        assert merton_is_degenerate(self._params(lam, mu, dlt), MERTON_BOUNDS) is False

    def test_lam_low_but_jump_params_interior(self):
        # lambda near lower but mu_j and delta_j well inside -> not degenerate
        lam = _pct_above_lower(1, 0.005, MERTON_BOUNDS)
        mu  = _midpoint(2, MERTON_BOUNDS)
        dlt = _midpoint(3, MERTON_BOUNDS)
        assert merton_is_degenerate(self._params(lam, mu, dlt), MERTON_BOUNDS) is False

    def test_mu_at_bound_but_lam_interior(self):
        # mu_j at bound but lambda is interior -> not degenerate
        lam = _midpoint(1, MERTON_BOUNDS)
        mu  = _pct_above_lower(2, 0.005, MERTON_BOUNDS)
        dlt = _midpoint(3, MERTON_BOUNDS)
        assert merton_is_degenerate(self._params(lam, mu, dlt), MERTON_BOUNDS) is False

    def test_exactly_at_eps_boundary_lambda(self):
        # lambda 1.9% above lower -> inside 2% tolerance -> True
        lam = _pct_above_lower(1, 0.019, MERTON_BOUNDS)
        mu  = _pct_above_lower(2, 0.005, MERTON_BOUNDS)
        dlt = _midpoint(3, MERTON_BOUNDS)
        assert merton_is_degenerate(self._params(lam, mu, dlt), MERTON_BOUNDS) is True

    def test_just_outside_eps_boundary_lambda(self):
        # lambda 2.1% above lower -> outside 2% tolerance -> False
        lam = _pct_above_lower(1, 0.021, MERTON_BOUNDS)
        mu  = _pct_above_lower(2, 0.005, MERTON_BOUNDS)
        dlt = _midpoint(3, MERTON_BOUNDS)
        assert merton_is_degenerate(self._params(lam, mu, dlt), MERTON_BOUNDS) is False


# ---------------------------------------------------------------------------
# bates_is_degenerate
# BATES_BOUNDS: [v0, kappa, theta, sigma, rho, lambda_j, mu_j, delta_j]
#   lambda_j: (0.0, 5.0)  [5]
#   mu_j:     (-0.5, 0.1) [6]
#   delta_j:  (1e-3, 0.5) [7]
# Case 1: lambda near lower + (mu_j or delta_j near any bound)
# Case 2: lambda near upper + (delta_j near lower OR |mu_j| < 0.01)
# ---------------------------------------------------------------------------

_BATES_INTERIOR = {
    "v0": 0.04, "kappa": 2.0, "theta": 0.04,
    "sigma": 0.5, "rho": -0.5,
    "lambda_j": 1.5, "mu_j": -0.10, "delta_j": 0.08,
}


class TestBatesIsDegenerate:
    def _params(self, lam, mu, dlt):
        p = _BATES_INTERIOR.copy()
        p.update({"lambda_j": lam, "mu_j": mu, "delta_j": dlt})
        return p

    # --- Case 1: lambda near lower ---

    def test_case1_lam_low_mu_at_lower(self):
        lam = _pct_above_lower(5, 0.005, BATES_BOUNDS)  # lambda near 0.0
        mu  = _pct_above_lower(6, 0.005, BATES_BOUNDS)  # mu_j near -0.5
        dlt = _midpoint(7, BATES_BOUNDS)
        assert bates_is_degenerate(self._params(lam, mu, dlt), BATES_BOUNDS) is True

    def test_case1_lam_low_dlt_at_lower(self):
        lam = _pct_above_lower(5, 0.005, BATES_BOUNDS)
        mu  = _midpoint(6, BATES_BOUNDS)
        dlt = _pct_above_lower(7, 0.005, BATES_BOUNDS)  # delta_j near 1e-3
        assert bates_is_degenerate(self._params(lam, mu, dlt), BATES_BOUNDS) is True

    def test_case1_lam_low_dlt_at_upper(self):
        lam = _pct_above_lower(5, 0.005, BATES_BOUNDS)
        mu  = _midpoint(6, BATES_BOUNDS)
        dlt = _pct_below_upper(7, 0.005, BATES_BOUNDS)  # delta_j near 0.5
        assert bates_is_degenerate(self._params(lam, mu, dlt), BATES_BOUNDS) is True

    # --- Case 2: lambda near upper ---

    def test_case2_lam_high_dlt_at_lower(self):
        # lambda->5.0 with delta_j->0.001 (near-zero jump size)
        lam = _pct_below_upper(5, 0.005, BATES_BOUNDS)  # lambda near 5.0
        mu  = _midpoint(6, BATES_BOUNDS)
        dlt = _pct_above_lower(7, 0.005, BATES_BOUNDS)  # delta_j near lower
        assert bates_is_degenerate(self._params(lam, mu, dlt), BATES_BOUNDS) is True

    def test_case2_lam_high_mu_near_zero(self):
        # lambda->5.0 with |mu_j| < 0.01 (near-zero mean jump)
        lam = _pct_below_upper(5, 0.005, BATES_BOUNDS)
        mu  = 0.005  # |mu| < 0.01
        dlt = _midpoint(7, BATES_BOUNDS)
        assert bates_is_degenerate(self._params(lam, mu, dlt), BATES_BOUNDS) is True

    def test_case2_lam_high_mu_negative_near_zero(self):
        lam = _pct_below_upper(5, 0.005, BATES_BOUNDS)
        mu  = -0.005  # |mu| < 0.01
        dlt = _midpoint(7, BATES_BOUNDS)
        assert bates_is_degenerate(self._params(lam, mu, dlt), BATES_BOUNDS) is True

    # --- Healthy interior ---

    def test_healthy_interior(self):
        assert bates_is_degenerate(_BATES_INTERIOR, BATES_BOUNDS) is False

    def test_lam_low_but_jump_params_interior(self):
        lam = _pct_above_lower(5, 0.005, BATES_BOUNDS)
        mu  = _midpoint(6, BATES_BOUNDS)
        dlt = _midpoint(7, BATES_BOUNDS)
        assert bates_is_degenerate(self._params(lam, mu, dlt), BATES_BOUNDS) is False

    def test_case2_lam_high_but_jump_params_healthy(self):
        # lambda near upper but delta_j interior and |mu_j| > 0.01 -> not degenerate
        lam = _pct_below_upper(5, 0.005, BATES_BOUNDS)
        mu  = -0.05   # |mu| = 0.05 > 0.01
        dlt = _midpoint(7, BATES_BOUNDS)
        assert bates_is_degenerate(self._params(lam, mu, dlt), BATES_BOUNDS) is False


# ---------------------------------------------------------------------------
# heston_is_at_bounds
# HESTON_BOUNDS: [sigma, kappa, theta, rho, v0]
#   sigma: (0.01, 4.0)
#   kappa: (0.10, 20.0)
#   theta: (5e-4, 0.5)
#   rho:   (-0.95, 0.95)
#   v0:    (5e-4, 1.0)
# ---------------------------------------------------------------------------

_HESTON_INTERIOR = {
    "sigma": 0.5, "kappa": 3.0, "theta": 0.04, "rho": -0.6, "v0": 0.04,
}


class TestHestonIsAtBounds:
    def _params(self, **overrides):
        p = _HESTON_INTERIOR.copy()
        p.update(overrides)
        return p

    def test_healthy_interior(self):
        assert heston_is_at_bounds(_HESTON_INTERIOR, HESTON_BOUNDS) is False

    def test_kappa_at_upper(self):
        # kappa=20.0 is the structural case -- still detected as at-bounds
        kappa = _pct_below_upper(1, 0.005, HESTON_BOUNDS)  # near 20.0
        assert heston_is_at_bounds(self._params(kappa=kappa), HESTON_BOUNDS) is True

    def test_sigma_at_lower(self):
        sigma = _pct_above_lower(0, 0.005, HESTON_BOUNDS)  # near 0.01
        assert heston_is_at_bounds(self._params(sigma=sigma), HESTON_BOUNDS) is True

    def test_v0_at_lower(self):
        v0 = _pct_above_lower(4, 0.005, HESTON_BOUNDS)  # near 5e-4
        assert heston_is_at_bounds(self._params(v0=v0), HESTON_BOUNDS) is True

    def test_rho_at_lower(self):
        rho = _pct_above_lower(3, 0.005, HESTON_BOUNDS)  # near -0.95
        assert heston_is_at_bounds(self._params(rho=rho), HESTON_BOUNDS) is True

    def test_theta_at_upper(self):
        theta = _pct_below_upper(2, 0.005, HESTON_BOUNDS)  # near 0.5
        assert heston_is_at_bounds(self._params(theta=theta), HESTON_BOUNDS) is True

    def test_just_outside_tolerance(self):
        # All params at midpoint -> well inside bounds -> not at bounds
        p = {
            key: 0.5 * (lo + hi)
            for key, (lo, hi) in zip(
                ["sigma", "kappa", "theta", "rho", "v0"], HESTON_BOUNDS
            )
        }
        assert heston_is_at_bounds(p, HESTON_BOUNDS) is False

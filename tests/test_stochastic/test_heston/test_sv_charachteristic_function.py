import numpy as np
import pytest

from src.stochastic_models.heston.characterisitc_function import sv_cf


# ----------------------------------------------------------------------
# Tolerances
# ----------------------------------------------------------------------

TOL_CF_IDENTITY = 1e-12  # φ(0) = 1 and Hermitian symmetry
TOL_MAGNITUDE = 1e-12  # |φ(u)| ≤ 1 slack
TOL_GAUSSIAN = 1e-5  # σ → 0 limit vs analytic Gaussian
TOL_T_ZERO = 1e-10  # T = 0 evaluates exactly from guard


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture
def heston_params() -> dict:
    """Thesis-realistic Heston parameters (SPX-like)."""
    return dict(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)


@pytest.fixture
def strike_params() -> dict:
    """Forward-ATM, six months."""
    return dict(F=100.0, K=100.0, T=0.5)


# Grid: (T, v0, kappa, theta, sigma_vol, rho). Includes a Feller-violating
# line because calibration routinely pushes there.
HESTON_GRID = [
    # (T,       v0,    kappa, theta, sigma_vol, rho)
    (1 / 365, 0.04, 2.0, 0.04, 0.3, -0.7),  # 1DTE, Feller OK
    (1 / 365, 0.10, 2.0, 0.04, 0.8, -0.8),  # 1DTE, Feller violated
    (5 / 365, 0.04, 2.0, 0.04, 0.5, -0.7),  # 5DTE
    (30 / 365, 0.04, 2.0, 0.04, 0.5, -0.7),  # 1M
    (0.25, 0.04, 2.0, 0.04, 0.5, -0.7),  # 3M
    (1.0, 0.04, 5.0, 0.04, 0.3, -0.5),  # 1Y, high κ
    (0.5, 0.06, 2.0, 0.04, 0.3, -0.3),  # v_0 > θ
    (0.5, 0.03, 2.0, 0.04, 0.3, -0.3),  # v_0 < θ
]
GRID_IDS = [f"{i}" for i in range(len(HESTON_GRID))]

# u values spanning negative, positive, small, large — tests Hermitian and |φ|
# at points where the CF magnitude is neither ~1 nor ~0.
U_VALUES = [-10.0, -5.0, -1.0, -0.1, 0.1, 1.0, 5.0, 10.0]


# =====================================================================
# Basic CF identities
# =====================================================================


class TestSVCFBasic:

    @pytest.mark.parametrize("T,v0,kappa,theta,sigma,rho", HESTON_GRID, ids=GRID_IDS)
    def test_phi_at_zero_equals_one(self, T, v0, kappa, theta, sigma, rho):
        val = sv_cf(
            0.0,
            F=100.0,
            K=100.0,
            T=T,
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
        assert val == pytest.approx(1.0 + 0j, abs=TOL_CF_IDENTITY)

    @pytest.mark.parametrize("T,v0,kappa,theta,sigma,rho", HESTON_GRID, ids=GRID_IDS)
    def test_phi_at_zero_invariant_to_moneyness(self, T, v0, kappa, theta, sigma, rho):
        # φ(0) = E[1] = 1 regardless of F/K.
        val = sv_cf(
            0.0,
            F=120.0,
            K=100.0,
            T=T,
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
        assert val == pytest.approx(1.0 + 0j, abs=TOL_CF_IDENTITY)

    @pytest.mark.parametrize("u", U_VALUES)
    @pytest.mark.parametrize("T,v0,kappa,theta,sigma,rho", HESTON_GRID, ids=GRID_IDS)
    def test_hermitian_symmetry(self, u, T, v0, kappa, theta, sigma, rho):
        # φ(-u) = conj(φ(u)) for real-valued X. A sign error in the drift
        # compensator or in A = iu·log(F/K) breaks this.
        phi_pos = sv_cf(
            u,
            F=100.0,
            K=100.0,
            T=T,
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
        phi_neg = sv_cf(
            -u,
            F=100.0,
            K=100.0,
            T=T,
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
        assert phi_neg == pytest.approx(np.conj(phi_pos), abs=TOL_CF_IDENTITY)

    @pytest.mark.parametrize("u", U_VALUES)
    @pytest.mark.parametrize("T,v0,kappa,theta,sigma,rho", HESTON_GRID, ids=GRID_IDS)
    def test_magnitude_bounded_by_one(self, u, T, v0, kappa, theta, sigma, rho):
        val = sv_cf(
            u,
            F=100.0,
            K=100.0,
            T=T,
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
        assert abs(val) <= 1.0 + TOL_MAGNITUDE


# =====================================================================
# Limit regimes
# =====================================================================


class TestSVCFLimits:

    @staticmethod
    def _gaussian_cf(u, F, K, T, v0, kappa, theta):
        """
        CF of log(S_T/K) under deterministic-variance dynamics
        (σ_vol = 0, but v_0 and θ remain free):

            V_t = θ + (v_0 − θ) e^{−κt}
            W   = ∫_0^T V_t dt = θT + (v_0 − θ)(1 − e^{−κT})/κ
            log(S_T/K) ~ N( log(F/K) − W/2 ,  W )

        Gaussian CF:   exp( iu·log(F/K) − (u² + iu)·W/2 )
        """
        W = theta * T + (v0 - theta) * (1.0 - np.exp(-kappa * T)) / kappa
        return np.exp(1j * u * np.log(F / K) - 0.5 * (u * u + 1j * u) * W)

    def test_T_zero_returns_point_mass_at_log_F_K(self, strike_params, heston_params):
        # At T=0, S_T = S_0 deterministically; CF = exp(iu·log(S_0/K)) = exp(iu·log(F/K))
        # since F → S as T → 0.
        p = dict(strike_params)
        p["T"] = 0.0
        u = 3.7
        expected = np.exp(1j * u * np.log(p["F"] / p["K"]))
        assert sv_cf(u, **p, **heston_params) == pytest.approx(expected, abs=TOL_T_ZERO)

    @pytest.mark.parametrize("u", [-5.0, -1.0, -0.1, 0.1, 1.0, 5.0])
    def test_small_sigma_vol_matches_deterministic_variance(self, u):
        """
        σ_vol → 0 reduction. This is the core sanity anchor for the CF.

        With σ_vol = 1e-5, σ_vol² = 1e-10 ⇒ stochastic-variance corrections
        are numerically invisible at TOL_GAUSSIAN = 1e-6. Picks up:
          - wrong sign in b − d
          - wrong branch of complex sqrt
          - wrong placement of log(F/K) in A
          - miscoded drift compensator in B or C
        which Hermitian + |φ| ≤ 1 do NOT catch.
        """
        F, K, T = 100.0, 100.0, 0.5
        v0, kappa, theta = 0.06, 2.0, 0.04  # v_0 ≠ θ on purpose
        sigma_vol, rho = 1e-5, -0.7

        phi = sv_cf(u, F, K, T, v0, kappa, theta, sigma_vol, rho)
        phi_ref = self._gaussian_cf(u, F, K, T, v0, kappa, theta)
        assert phi == pytest.approx(
            phi_ref, abs=TOL_GAUSSIAN
        ), f"σ → 0 limit fails at u={u}: |Δ| = {abs(phi - phi_ref):.3e}"


# =====================================================================
# Vectorization
# =====================================================================


class TestSVCFVectorization:

    def test_array_u_matches_scalar_loop(self, strike_params, heston_params):
        u_vec = np.array(U_VALUES)
        phi_vec = sv_cf(u_vec, **strike_params, **heston_params)
        phi_loop = np.array(
            [sv_cf(float(u), **strike_params, **heston_params) for u in U_VALUES]
        )
        np.testing.assert_allclose(phi_vec, phi_loop, atol=TOL_CF_IDENTITY)

    def test_array_u_preserves_shape(self, strike_params, heston_params):
        u_vec = np.linspace(-10, 10, 100)
        phi = sv_cf(u_vec, **strike_params, **heston_params)
        assert phi.shape == u_vec.shape


# =====================================================================
# Branch-cut stability (Little Heston Trap)
# =====================================================================


class TestSVCFContinuity:

    def test_no_branch_cut_jumps_long_maturity(self, heston_params):
        """
        Evaluate CF on a dense u grid at moderate-to-long maturity —
        this is where the naive Heston-1993 form (g = (b+d)/(b−d))
        develops branch-cut discontinuities. Little Heston Trap should
        be smooth.

        If someone "optimizes" back to the unsafe form, or drops the
        expm1 guard in _sv_interval, consecutive |φ(u_i+1) − φ(u_i)|
        will spike at the cut.
        """
        u = np.linspace(-50, 50, 2000)
        phi = sv_cf(u, F=100.0, K=100.0, T=2.0, **heston_params)
        jumps = np.abs(np.diff(phi))
        # With du ≈ 0.05 and smooth φ, jumps should be O(du) ≪ 1.
        assert jumps.max() < 0.05, (
            f"Max |Δφ| = {jumps.max():.3e} across dense u grid — "
            f"probable branch cut violation."
        )

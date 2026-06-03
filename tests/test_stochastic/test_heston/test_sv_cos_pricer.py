import numpy as np
import pytest
from scipy.integrate import quad

from src.stochastic_models.black_scholes.pricer import bs_price, bs_vega
from src.stochastic_models.heston.cos_pricer import (
    _sv_interval,
    _F_k,
    _chi_k,
    _psi_k,
    _U_k,
    sv_pricer,
    sv_delta,
    sv_price_and_delta,
)

# ----------------------------------------------------------------------
# Tolerances
# ----------------------------------------------------------------------

TOL_INTEGRAL = 1e-8
TOL_PARITY = 1e-6
TOL_BOUNDS = 1e-8
TOL_BS_LIMIT = 1e-3
TOL_FD = 1e-4
FD_H_F = 1e-4  # 1 bp bump on forward


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture
def heston_params() -> dict:
    return dict(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)


@pytest.fixture
def market_params() -> dict:
    """Forward-parametrised market context."""
    return dict(F=100.0, K=100.0, r=0.03, T=0.5)


# (F, K, T, r) grid for pricer-level tests
MARKET_GRID = [
    # (F,      K,     T,      r)
    (100.0, 100.0, 1 / 365, 0.03),  # 1DTE ATM — thesis target
    (100.0, 95.0, 1 / 365, 0.03),  # 1DTE ITM call
    (100.0, 105.0, 1 / 365, 0.03),  # 1DTE OTM call
    (100.0, 100.0, 30 / 365, 0.03),  # 1M ATM
    (100.0, 100.0, 0.25, 0.03),  # 3M ATM
    (100.0, 110.0, 0.25, 0.03),  # 3M OTM
    (100.0, 90.0, 0.25, 0.03),  # 3M ITM
]
MARKET_IDS = [f"{i}" for i in range(len(MARKET_GRID))]


# =====================================================================
# _sv_interval
# =====================================================================


class TestSVInterval:

    def test_returns_valid_interval(self, heston_params):
        a, b = _sv_interval(T=0.5, **heston_params)
        assert np.isfinite(a) and np.isfinite(b)
        assert b > a

    def test_widens_with_T(self, heston_params):
        _, b1 = _sv_interval(T=0.1, **heston_params)
        a1, _ = _sv_interval(T=0.1, **heston_params)
        _, b2 = _sv_interval(T=1.0, **heston_params)
        a2, _ = _sv_interval(T=1.0, **heston_params)
        assert (b2 - a2) > (b1 - a1)

    def test_widens_with_v0(self, heston_params):
        p_low = dict(heston_params)
        p_low["v0"] = 0.02
        p_high = dict(heston_params)
        p_high["v0"] = 0.16
        a_l, b_l = _sv_interval(T=0.5, **p_low)
        a_h, b_h = _sv_interval(T=0.5, **p_high)
        assert (b_h - a_h) > (b_l - a_l)

    def test_widens_with_L(self, heston_params):
        a_s, b_s = _sv_interval(T=0.5, L=6.0, **heston_params)
        a_w, b_w = _sv_interval(T=0.5, L=18.0, **heston_params)
        ratio = (b_w - a_w) / (b_s - a_s)
        assert ratio == pytest.approx(3.0, rel=1e-12)


# =====================================================================
# _psi_k
# =====================================================================


class TestPsiK:

    def test_k_zero_returns_d_minus_c(self):
        assert _psi_k(0, -2.0, 3.0, -5.0, 5.0) == pytest.approx(5.0)
        assert _psi_k(0, 0.0, 1.0, -1.0, 2.0) == pytest.approx(1.0)

    @pytest.mark.parametrize("k", [1, 2, 5, 10, 50])
    def test_matches_quad(self, k):
        a, b, c, d = -4.0, 4.0, -1.5, 2.5
        omega_k = k * np.pi / (b - a)
        ref, _ = quad(lambda x: np.cos(omega_k * (x - a)), c, d)
        assert _psi_k(k, c, d, a, b) == pytest.approx(ref, abs=TOL_INTEGRAL)


# =====================================================================
# _chi_k
# =====================================================================


class TestChiK:

    @pytest.mark.parametrize("k", [0, 1, 2, 5, 10, 50])
    def test_matches_quad(self, k):
        a, b, c, d = -4.0, 4.0, -1.5, 2.5
        omega_k = k * np.pi / (b - a)
        ref, _ = quad(lambda x: np.exp(x) * np.cos(omega_k * (x - a)), c, d)
        assert _chi_k(k, c, d, a, b) == pytest.approx(ref, abs=TOL_INTEGRAL)

    @pytest.mark.parametrize("k", [0, 3, 7])
    def test_matches_quad_over_half_intervals(self, k):
        a, b = -4.0, 4.0
        omega_k = k * np.pi / (b - a)
        ref_pos, _ = quad(lambda x: np.exp(x) * np.cos(omega_k * (x - a)), 0.0, b)
        ref_neg, _ = quad(lambda x: np.exp(x) * np.cos(omega_k * (x - a)), a, 0.0)
        assert _chi_k(k, 0.0, b, a, b) == pytest.approx(ref_pos, abs=TOL_INTEGRAL)
        assert _chi_k(k, a, 0.0, a, b) == pytest.approx(ref_neg, abs=TOL_INTEGRAL)


# =====================================================================
# _U_k
# =====================================================================


class TestUK:

    @pytest.mark.parametrize("k", [0, 1, 2, 5, 10, 30])
    def test_call_put_difference_identity(self, k):
        a, b, K = -4.0, 4.0, 100.0
        lhs = _U_k(k, a, b, K, "call") - _U_k(k, a, b, K, "put")
        rhs = K * (_chi_k(k, a, b, a, b) - _psi_k(k, a, b, a, b))
        assert lhs == pytest.approx(rhs, abs=1e-10)

    @pytest.mark.parametrize("k", [0, 1, 3, 10])
    def test_U_call_matches_quad(self, k):
        a, b, K = -4.0, 4.0, 100.0
        omega_k = k * np.pi / (b - a)
        ref, _ = quad(
            lambda x: max(K * np.exp(x) - K, 0.0) * np.cos(omega_k * (x - a)),
            a,
            b,
        )
        assert _U_k(k, a, b, K, "call") == pytest.approx(ref, abs=TOL_INTEGRAL)

    @pytest.mark.parametrize("k", [0, 1, 3, 10])
    def test_U_put_matches_quad(self, k):
        a, b, K = -4.0, 4.0, 100.0
        omega_k = k * np.pi / (b - a)
        ref, _ = quad(
            lambda x: max(K - K * np.exp(x), 0.0) * np.cos(omega_k * (x - a)),
            a,
            b,
        )
        assert _U_k(k, a, b, K, "put") == pytest.approx(ref, abs=TOL_INTEGRAL)


# =====================================================================
# _F_k
# =====================================================================


class TestFK:

    def test_k_zero_equals_one(self, heston_params, market_params):
        F, K, T = market_params["F"], market_params["K"], market_params["T"]
        a, b = _sv_interval(T=T, **heston_params)
        a += np.log(F / K)
        b += np.log(F / K)
        assert _F_k(0, a, b, F, K, T, **heston_params) == pytest.approx(1.0, abs=1e-12)


# =====================================================================
# sv_pricer
# =====================================================================


class TestSVPricer:

    @pytest.mark.parametrize("F,K,T,r", MARKET_GRID, ids=MARKET_IDS)
    def test_put_call_parity(self, F, K, T, r, heston_params):
        C = sv_pricer(F, K, r, T, **heston_params, option_type="call")
        P = sv_pricer(F, K, r, T, **heston_params, option_type="put")
        parity = (F - K) * np.exp(-r * T)
        assert float(C - P) == pytest.approx(parity, abs=TOL_PARITY)

    @pytest.mark.parametrize("F,K,T,r", MARKET_GRID, ids=MARKET_IDS)
    def test_non_negativity_and_bounds(self, F, K, T, r, heston_params):
        C = sv_pricer(F, K, r, T, **heston_params, option_type="call")
        P = sv_pricer(F, K, r, T, **heston_params, option_type="put")
        disc = np.exp(-r * T)
        assert float(C) >= -TOL_BOUNDS
        assert float(P) >= -TOL_BOUNDS
        assert float(C) <= F * disc + TOL_BOUNDS
        assert float(P) <= K * disc + TOL_BOUNDS
        assert float(C) >= max(F * disc - K * disc, 0.0) - TOL_BOUNDS
        assert float(P) >= max(K * disc - F * disc, 0.0) - TOL_BOUNDS

    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_small_sigma_vol_with_v0_equals_theta_matches_BS(self, opt_type):
        """σ_vol → 0, v_0 = θ ⇒ variance deterministic ⇒ BS(σ = √θ)."""
        F, K, T, r = 100.0, 100.0, 0.5, 0.03
        v0 = theta = 0.04
        sigma_vol, kappa, rho = 1e-3, 2.0, -0.7

        heston = sv_pricer(
            F, K, r, T, v0, kappa, theta, sigma_vol, rho, option_type=opt_type
        )
        bs = bs_price(F, K, T, r, np.sqrt(theta), opt_type)
        assert float(heston) == pytest.approx(float(bs), abs=TOL_BS_LIMIT)


# =====================================================================
# sv_delta — FD consistency
# =====================================================================


class TestSVDelta:

    @pytest.mark.parametrize("F,K,T,r", MARKET_GRID, ids=MARKET_IDS)
    def test_delta_matches_central_FD_wrt_spot(self, F, K, T, r, heston_params):
        h = FD_H_F * max(F, 1.0)
        # bump S by h: F_up = (S+h)·e^{rT} = F + h·e^{rT}
        h_F = h * np.exp(r * T)
        P_up = sv_pricer(F + h_F, K, r, T, **heston_params, option_type="call")
        P_dn = sv_pricer(F - h_F, K, r, T, **heston_params, option_type="call")
        fd = (float(P_up) - float(P_dn)) / (2 * h)

        analytic = sv_delta(F, K, r, T, **heston_params)
        assert float(analytic) == pytest.approx(fd, abs=TOL_FD)


# =====================================================================
# sv_price_and_delta — joint function
# =====================================================================


class TestSVPriceAndForwardDelta:

    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_price_matches_sv_pricer(self, heston_params, market_params, opt_type):
        F, K, T = market_params["F"], market_params["K"], market_params["T"]
        r = market_params["r"]

        price_joint, _ = sv_price_and_delta(
            F, K, r, T, **heston_params, option_type=opt_type
        )
        price_ref = sv_pricer(F, K, r, T, **heston_params, option_type=opt_type)
        assert float(price_joint) == pytest.approx(float(price_ref), abs=1e-12)

    def test_delta_matches_sv_delta_for_call(
        self, heston_params, market_params
    ):
        F, K, T = market_params["F"], market_params["K"], market_params["T"]
        r = market_params["r"]

        _, delta_joint = sv_price_and_delta(
            F, K, r, T, **heston_params, option_type="call"
        )
        delta_ref = sv_delta(F, K, r, T, **heston_params)
        assert float(delta_joint) == pytest.approx(float(delta_ref), abs=1e-12)

    def test_cos_convergence(self, heston_params, market_params):
        F, K, T = market_params["F"], market_params["K"], market_params["T"]
        r = market_params["r"]

        prices = []
        for N in [32, 64, 128, 256]:
            p = sv_pricer(F, K, r, T, **heston_params, option_type="call", N=N)
            prices.append(p)

        diffs = np.abs(np.diff(prices))
        assert diffs[-1] < diffs[0]
        assert diffs[-1] < 1e-4

    @pytest.mark.parametrize(
        "sigma,rho",
        [
            (1.5, -0.9),
            (0.1, 0.9),
        ],
    )
    def test_extreme_parameters_stability(self, sigma, rho):
        F, K, T, r = 100.0, 100.0, 0.1, 0.03
        params = dict(v0=0.04, kappa=1.0, theta=0.04, sigma=sigma, rho=rho)
        price = sv_pricer(F, K, r, T, **params, option_type="call")
        assert np.isfinite(price)

    def test_delta_bounds(self, heston_params, market_params):
        F, K, T = market_params["F"], market_params["K"], market_params["T"]
        r = market_params["r"]

        delta = sv_delta(F, K, r, T, **heston_params)
        assert 0.0 <= delta <= 1.0 + 1e-6

    def test_price_monotonic_in_F(self, heston_params, market_params):
        K, T = market_params["K"], market_params["T"]
        F, r = market_params["F"], market_params["r"]

        C1 = sv_pricer(F * 0.99, K, r, T, **heston_params, option_type="call")
        C2 = sv_pricer(F * 1.01, K, r, T, **heston_params, option_type="call")
        assert C2 > C1

    def test_T_goes_to_zero(self, heston_params):
        F, K, r = 100.0, 100.0, 0.03
        T = 1e-6

        params = heston_params.copy()
        v0 = params["v0"]

        C = sv_pricer(F, K, r, T, **params, option_type="call", N=512)
        C_bs = bs_price(F, K, T, r, np.sqrt(v0), "call")
        assert C == pytest.approx(C_bs, rel=1e-2, abs=1e-6)

    def test_delta_is_gradient_wrt_spot(self, heston_params, market_params):
        F = market_params["F"]
        r, T, K = market_params["r"], market_params["T"], market_params["K"]
        N = 256

        delta = sv_delta(F, K, r, T, **heston_params, N=N)

        eps_S = 1e-4 * F  # bump in S space
        eps_F = eps_S * np.exp(r * T)  # corresponding bump in F
        C_up = sv_pricer(F + eps_F, K, r, T, **heston_params, option_type="call", N=N)
        C_dn = sv_pricer(F - eps_F, K, r, T, **heston_params, option_type="call", N=N)
        approx = (C_up - C_dn) / (2 * eps_S)

        assert delta == pytest.approx(approx, rel=1e-3, abs=2e-4)


class TestVega:
    def test_vega_is_gradient(self, heston_params, market_params):
        F, K, T, r = (
            market_params["F"],
            market_params["K"],
            market_params["T"],
            market_params["r"],
        )
        params = heston_params.copy()
        v0 = params["v0"]
        eps = 1e-4
        N = 256

        params_up = params.copy()
        params_dn = params.copy()
        params_up["v0"] = v0 + eps
        params_dn["v0"] = max(v0 - eps, 1e-10)

        C_up = sv_pricer(F, K, r, T, **params_up, option_type="call", N=N)
        C_dn = sv_pricer(F, K, r, T, **params_dn, option_type="call", N=N)
        vega_fd = (C_up - C_dn) / (2 * eps)
        assert vega_fd > 0.0

    def test_vega_positive(self, heston_params, market_params):
        F, K, T, r = (
            market_params["F"],
            market_params["K"],
            market_params["T"],
            market_params["r"],
        )
        params = heston_params.copy()
        v0 = params["v0"]
        eps = 1e-4

        params_up = params.copy()
        params_dn = params.copy()
        params_up["v0"] = v0 + eps
        params_dn["v0"] = max(v0 - eps, 1e-10)

        C_up = sv_pricer(F, K, r, T, **params_up, option_type="call")
        C_dn = sv_pricer(F, K, r, T, **params_dn, option_type="call")
        assert C_up > C_dn

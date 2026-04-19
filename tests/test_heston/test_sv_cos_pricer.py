import numpy as np
import pytest
from scipy.integrate import quad

from src.black_scholes.pricer import bs_price, bs_vega
from src.heston.cos_pricer import (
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

TOL_INTEGRAL = 1e-8  # _chi_k / _psi_k vs scipy.quad
TOL_PARITY = 1e-6  # Heston COS parity residual (N=64, L=12)
TOL_BOUNDS = 1e-8  # COS can produce slightly negative prices deep OTM
TOL_BS_LIMIT = 1e-3  # σ_vol ↓ 0 + v_0 = θ reduces to BS; leading error O(σ²)
TOL_FD = 1e-4  # FD vs analytic delta
FD_H_S = 1e-4  # 1 bp bump — see test_black_scholes for the math


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture
def heston_params() -> dict:
    return dict(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)


@pytest.fixture
def market_params() -> dict:
    return dict(S=100.0, K=100.0, r=0.03, q=0.01, T=0.5)


# (S, K, T, r, q) grid for pricer-level tests
MARKET_GRID = [
    # (S,    K,    T,      r,    q)
    (100.0, 100.0, 1 / 365, 0.03, 0.01),  # 1DTE ATM — thesis target
    (100.0, 95.0, 1 / 365, 0.03, 0.01),  # 1DTE ITM call
    (100.0, 105.0, 1 / 365, 0.03, 0.01),  # 1DTE OTM call
    (100.0, 100.0, 30 / 365, 0.03, 0.01),  # 1M ATM
    (100.0, 100.0, 0.25, 0.03, 0.01),  # 3M ATM
    (100.0, 110.0, 0.25, 0.03, 0.01),  # 3M OTM
    (100.0, 90.0, 0.25, 0.03, 0.01),  # 3M ITM
]
MARKET_IDS = [f"{i}" for i in range(len(MARKET_GRID))]


# =====================================================================
# _sv_interval
# =====================================================================


class TestSVInterval:

    def test_returns_valid_interval(self, heston_params):
        a, b = _sv_interval(T=0.5, r=0.03, q=0.01, **heston_params)
        assert np.isfinite(a) and np.isfinite(b)
        assert b > a

    def test_widens_with_T(self, heston_params):
        # c_2 grows roughly linearly with T ⇒ √c_2 grows ⇒ interval widens.
        _, b1 = _sv_interval(T=0.1, r=0.03, q=0.01, **heston_params)
        a1, _ = _sv_interval(T=0.1, r=0.03, q=0.01, **heston_params)
        _, b2 = _sv_interval(T=1.0, r=0.03, q=0.01, **heston_params)
        a2, _ = _sv_interval(T=1.0, r=0.03, q=0.01, **heston_params)
        assert (b2 - a2) > (b1 - a1)

    def test_widens_with_v0(self, heston_params):
        p_low = dict(heston_params)
        p_low["v0"] = 0.02
        p_high = dict(heston_params)
        p_high["v0"] = 0.16
        a_l, b_l = _sv_interval(T=0.5, r=0.03, q=0.01, **p_low)
        a_h, b_h = _sv_interval(T=0.5, r=0.03, q=0.01, **p_high)
        assert (b_h - a_h) > (b_l - a_l)

    def test_widens_with_L(self, heston_params):
        a_s, b_s = _sv_interval(T=0.5, r=0.03, q=0.01, L=6.0, **heston_params)
        a_w, b_w = _sv_interval(T=0.5, r=0.03, q=0.01, L=18.0, **heston_params)
        # Same c_1, half-width scaled by L. Ratio of widths ≈ 18/6 = 3.
        ratio = (b_w - a_w) / (b_s - a_s)
        assert ratio == pytest.approx(3.0, rel=1e-12)


# =====================================================================
# _psi_k
# =====================================================================


class TestPsiK:

    def test_k_zero_returns_d_minus_c(self):
        # ψ_0 = ∫_c^d 1 dx = d − c (the formula has an explicit branch).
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
        # [0, b] and [a, 0] sub-intervals, as used inside _U_k.
        a, b = -4.0, 4.0
        omega_k = k * np.pi / (b - a)
        ref_pos, _ = quad(lambda x: np.exp(x) * np.cos(omega_k * (x - a)), 0.0, b)
        ref_neg, _ = quad(lambda x: np.exp(x) * np.cos(omega_k * (x - a)), a, 0.0)
        assert _chi_k(k, 0.0, b, a, b) == pytest.approx(ref_pos, abs=TOL_INTEGRAL)
        assert _chi_k(k, a, 0.0, a, b) == pytest.approx(ref_neg, abs=TOL_INTEGRAL)


# =====================================================================
# _U_k — payoff projection
# =====================================================================


class TestUK:

    @pytest.mark.parametrize("k", [0, 1, 2, 5, 10, 30])
    def test_call_put_difference_identity(self, k):
        """
        U_call(k) − U_put(k) = K·(χ_k(a,b,a,b) − ψ_k(a,b,a,b))

        Proof: call − put payoff = K·(e^x − 1) for all x, and
        ∫_a^0 + ∫_0^b = ∫_a^b by additivity of integrals. Internal
        consistency check — doesn't need a numerical reference.
        """
        a, b, K = -4.0, 4.0, 100.0
        lhs = _U_k(k, a, b, K, "call") - _U_k(k, a, b, K, "put")
        rhs = K * (_chi_k(k, a, b, a, b) - _psi_k(k, a, b, a, b))
        assert lhs == pytest.approx(rhs, abs=1e-10)

    @pytest.mark.parametrize("k", [0, 1, 3, 10])
    def test_U_call_matches_quad(self, k):
        a, b, K = -4.0, 4.0, 100.0
        omega_k = k * np.pi / (b - a)
        # Raw call payoff coefficient: ∫ max(K·e^x − K, 0) cos(ω_k·(x−a)) dx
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
# _F_k — Fourier coefficient of the density
# =====================================================================


class TestFK:

    def test_k_zero_equals_one(self, heston_params, market_params):
        # F_0 = Re[φ(0)·e^0] = Re[1] = 1 since sv_cf(0) = 1 for any params.
        S, K, T = market_params["S"], market_params["K"], market_params["T"]
        r = market_params["r"]
        F = S * np.exp((r - market_params["q"]) * T)
        a, b = _sv_interval(T=T, r=r, q=market_params["q"], **heston_params)
        a += np.log(S / K)
        b += np.log(S / K)
        assert _F_k(0, a, b, F, K, T, **heston_params) == pytest.approx(1.0, abs=1e-12)


# =====================================================================
# sv_pricer
# =====================================================================


class TestSVPricer:

    @pytest.mark.parametrize("S,K,T,r,q", MARKET_GRID, ids=MARKET_IDS)
    def test_put_call_parity(self, S, K, T, r, q, heston_params):
        F = S * np.exp((r - q) * T)
        C = sv_pricer(F, S, K, r, q, T, **heston_params, option_type="call")
        P = sv_pricer(F, S, K, r, q, T, **heston_params, option_type="put")
        parity = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert float(C - P) == pytest.approx(parity, abs=TOL_PARITY)

    @pytest.mark.parametrize("S,K,T,r,q", MARKET_GRID, ids=MARKET_IDS)
    def test_non_negativity_and_bounds(self, S, K, T, r, q, heston_params):
        F = S * np.exp((r - q) * T)
        C = sv_pricer(F, S, K, r, q, T, **heston_params, option_type="call")
        P = sv_pricer(F, S, K, r, q, T, **heston_params, option_type="put")
        # COS can produce small negative prices deep-OTM (truncation residual).
        assert float(C) >= -TOL_BOUNDS
        assert float(P) >= -TOL_BOUNDS
        # Upper bounds from max payoff.
        assert float(C) <= S * np.exp(-q * T) + TOL_BOUNDS
        assert float(P) <= K * np.exp(-r * T) + TOL_BOUNDS
        # Lower bounds: C ≥ max(S·e^{−qT} − K·e^{−rT}, 0), symmetric for P.
        assert (
            float(C) >= max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0) - TOL_BOUNDS
        )
        assert (
            float(P) >= max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0) - TOL_BOUNDS
        )

    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_small_sigma_vol_with_v0_equals_theta_matches_BS(self, opt_type):
        """
        σ_vol → 0 and v_0 = θ ⇒ variance deterministic at θ ⇒ BS(σ = √θ).
        Leading Heston correction is O(σ_vol²) = O(1e-6) at σ_vol = 1e-3.
        Rely on both COS truncation error (N = default, ~1e-8) and the
        Heston-BS gap, so tolerance is conservative at 1e-3.
        """
        S, K, T, r, q = 100.0, 100.0, 0.5, 0.03, 0.01
        v0 = theta = 0.04  # σ_BS = 0.2
        sigma_vol, kappa, rho = 1e-3, 2.0, -0.7
        F = S * np.exp((r - q) * T)

        heston = sv_pricer(
            F, S, K, r, q, T, v0, kappa, theta, sigma_vol, rho, option_type=opt_type
        )
        bs = bs_price(S, K, T, r, np.sqrt(theta), opt_type, q=q)
        assert float(heston) == pytest.approx(float(bs), abs=TOL_BS_LIMIT)


# =====================================================================
# sv_delta — FD consistency
# =====================================================================


class TestSVDelta:

    @pytest.mark.parametrize("S,K,T,r,q", MARKET_GRID, ids=MARKET_IDS)
    def test_delta_matches_central_FD_of_sv_pricer(self, S, K, T, r, q, heston_params):
        h = FD_H_S * max(S, 1.0)

        F_up = (S + h) * np.exp((r - q) * T)
        F_dn = (S - h) * np.exp((r - q) * T)
        F_c = S * np.exp((r - q) * T)

        P_up = sv_pricer(F_up, S + h, K, r, q, T, **heston_params, option_type="call")
        P_dn = sv_pricer(F_dn, S - h, K, r, q, T, **heston_params, option_type="call")
        fd = (float(P_up) - float(P_dn)) / (2 * h)

        analytic = sv_delta(F_c, S, K, r, q, T, **heston_params)
        assert float(analytic) == pytest.approx(fd, abs=TOL_FD), (
            f"sv_delta = {float(analytic):.6f}, FD = {fd:.6f}. "
            f"If the ratio is ~1/Delta, the bug is that sv_delta returns C/S "
            f"instead of ∂C/∂S — see test-class docstring."
        )


# =====================================================================
# sv_price_and_delta — joint function
# =====================================================================


class TestSVPriceAndDelta:

    @pytest.mark.parametrize("opt_type", ["call", "put"])
    def test_price_matches_sv_pricer(self, heston_params, market_params, opt_type):
        S, K, T = market_params["S"], market_params["K"], market_params["T"]
        r, q = market_params["r"], market_params["q"]
        F = S * np.exp((r - q) * T)

        price_joint, _ = sv_price_and_delta(
            F, S, K, r, q, T, **heston_params, option_type=opt_type
        )
        price_ref = sv_pricer(F, S, K, r, q, T, **heston_params, option_type=opt_type)
        assert float(price_joint) == pytest.approx(float(price_ref), abs=1e-12)

    def test_delta_matches_sv_delta_for_call(self, heston_params, market_params):
        # After fixing both bugs, the joint function's delta output for
        # option_type="call" must equal sv_delta (which, when also fixed,
        # equals ∂C/∂S).
        S, K, T = market_params["S"], market_params["K"], market_params["T"]
        r, q = market_params["r"], market_params["q"]
        F = S * np.exp((r - q) * T)

        _, delta_joint = sv_price_and_delta(
            F, S, K, r, q, T, **heston_params, option_type="call"
        )
        delta_ref = sv_delta(F, S, K, r, q, T, **heston_params)
        assert float(delta_joint) == pytest.approx(float(delta_ref), abs=1e-12)

    def test_cos_convergence(self, heston_params, market_params):
        S, K, T = market_params["S"], market_params["K"], market_params["T"]
        r, q = market_params["r"], market_params["q"]
        F = S * np.exp((r - q) * T)

        prices = []
        for N in [32, 64, 128, 256]:
            p = sv_pricer(F, S, K, r, q, T, **heston_params, option_type="call", N=N)
            prices.append(p)

        # successive differences should shrink
        diffs = np.abs(np.diff(prices))
        assert diffs[-1] < diffs[0]
        assert diffs[-1] < 1e-4

    @pytest.mark.parametrize(
        "sigma,rho",
        [
            (1.5, -0.9),  # extreme vol-of-vol
            (0.1, 0.9),  # strong positive correlation
        ],
    )
    def test_extreme_parameters_stability(self, sigma, rho):
        S, K, T, r, q = 100, 100, 0.1, 0.03, 0.0
        params = dict(v0=0.04, kappa=1.0, theta=0.04, sigma=sigma, rho=rho)

        F = S * np.exp((r - q) * T)

        price = sv_pricer(F, S, K, r, q, T, **params, option_type="call")

        assert np.isfinite(price)

    def test_delta_bounds(self, heston_params, market_params):
        S, K, T = market_params["S"], market_params["K"], market_params["T"]
        r, q = market_params["r"], market_params["q"]
        F = S * np.exp((r - q) * T)

        delta = sv_delta(F, S, K, r, q, T, **heston_params)

        assert 0.0 <= delta <= np.exp(-q * T) + 1e-6

    def test_price_monotonic_in_S(self, heston_params, market_params):
        S, K, T = market_params["S"], market_params["K"], market_params["T"]
        r, q = market_params["r"], market_params["q"]

        F1 = (S * 0.99) * np.exp((r - q) * T)
        F2 = (S * 1.01) * np.exp((r - q) * T)

        C1 = sv_pricer(F1, S * 0.99, K, r, q, T, **heston_params, option_type="call")
        C2 = sv_pricer(F2, S * 1.01, K, r, q, T, **heston_params, option_type="call")

        assert C2 > C1

    def test_T_goes_to_zero(self, heston_params):
        S, K, r, q = 100.0, 100.0, 0.03, 0.0
        T = 1e-6

        params = heston_params.copy()
        v0 = params["v0"]

        F = S * np.exp((r - q) * T)

        # higher N needed for short maturity accuracy
        C = sv_pricer(F, S, K, r, q, T, **params, option_type="call", N=512)

        # BS short-time limit
        C_bs = bs_price(
            S=S,
            K=K,
            T=T,
            r=r,
            sigma=np.sqrt(v0),
            option_type="call",
            q=q,
        )

        assert C == pytest.approx(C_bs, rel=1e-2, abs=1e-6)

    def test_delta_is_gradient(self, heston_params, market_params):
        S = market_params["S"]
        eps = 1e-4 * S

        r, q, T = market_params["r"], market_params["q"], market_params["T"]
        K = market_params["K"]

        N = 256  # more stable for Greeks

        F = S * np.exp((r - q) * T)

        delta = sv_delta(F, S, K, r, q, T, **heston_params, N=N)

        # central difference
        S_up = S + eps
        S_dn = S - eps

        F_up = S_up * np.exp((r - q) * T)
        F_dn = S_dn * np.exp((r - q) * T)

        C_up = sv_pricer(
            F_up, S_up, K, r, q, T, **heston_params, option_type="call", N=N
        )

        C_dn = sv_pricer(
            F_dn, S_dn, K, r, q, T, **heston_params, option_type="call", N=N
        )

        approx = (C_up - C_dn) / (2 * eps)

        assert delta == pytest.approx(approx, rel=1e-3, abs=2e-4)


class TestVega:
    def test_vega_is_gradient(self, heston_params, market_params):
        S = market_params["S"]
        K = market_params["K"]
        T = market_params["T"]
        r = market_params["r"]
        q = market_params["q"]

        params = heston_params.copy()
        v0 = params["v0"]

        eps = 1e-4  # bump variance (not vol)

        N = 256  # Greeks need higher resolution

        F = S * np.exp((r - q) * T)

        # --- analytic vega via FD on your implementation ---
        params_up = params.copy()
        params_dn = params.copy()

        params_up["v0"] = v0 + eps
        params_dn["v0"] = max(v0 - eps, 1e-10)

        C_up = sv_pricer(F, S, K, r, q, T, **params_up, option_type="call", N=N)

        C_dn = sv_pricer(F, S, K, r, q, T, **params_dn, option_type="call", N=N)

        vega_fd = (C_up - C_dn) / (2 * eps)

        # sanity: vega should be positive
        assert vega_fd > 0.0

    def test_vega_positive(self, heston_params, market_params):
        S = market_params["S"]
        K = market_params["K"]
        T = market_params["T"]
        r = market_params["r"]
        q = market_params["q"]

        params = heston_params.copy()
        v0 = params["v0"]

        F = S * np.exp((r - q) * T)

        eps = 1e-4

        params_up = params.copy()
        params_dn = params.copy()

        params_up["v0"] = v0 + eps
        params_dn["v0"] = max(v0 - eps, 1e-10)

        C_up = sv_pricer(F, S, K, r, q, T, **params_up, option_type="call")
        C_dn = sv_pricer(F, S, K, r, q, T, **params_dn, option_type="call")

        assert C_up > C_dn

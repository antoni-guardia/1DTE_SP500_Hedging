import numpy as np
from src.stochastic_models.merton.characteristic_function import (
    jd_cumulant_1,
    jd_cumulant_2,
    jd_cumulant_4,
)
from src.stochastic_models.heston.cos_pricer import sv_cumulant_1, sv_cumulant_2
from src.stochastic_models.bates.characterisitc_function import svj_cf
from src.stochastic_models.bates.cos_pricer import _svj_cos_prices_nb
from src.global_variables import BATES_L, BATES_N_SUM

# =========================================================================
# Cumulants and truncation interval
# =========================================================================


def svj_cumulant_1(T, lambda_j, mu_j, delta_j, kappa, theta, v0):
    return jd_cumulant_1(T, lambda_j, mu_j, delta_j) + sv_cumulant_1(
        kappa, theta, v0, T
    )


def svj_cumulant_2(T, lambda_j, mu_j, delta_j, kappa, theta, v0, sigma, rho):
    return jd_cumulant_2(T, lambda_j, mu_j, delta_j) + sv_cumulant_2(
        kappa, theta, sigma, v0, rho, T
    )


def svj_cumulant_4(T, lambda_j, mu_j, delta_j):
    return jd_cumulant_4(T, lambda_j, mu_j, delta_j)


def _svj_interval(lambda_j, mu_j, delta_j, kappa, theta, sigma, v0, rho, T, L=BATES_L):
    """
    COS truncation interval [a, b] for the Bates SVJ model in the forward measure.

    Combines Heston SV cumulants and Merton JD cumulants for the combined
    log-return distribution. Uses c4 (excess kurtosis from jumps) to widen
    the interval when jump tails are heavy.

    Parameters
    ----------
    lambda_j, mu_j, delta_j : float
        Jump parameters (intensity, mean log-jump, jump vol).
    kappa, theta, sigma, v0, rho : float
        Heston SV parameters.
    T : float
        Time to maturity in years.
    L : float, optional
        Half-width multiplier in units of sqrt(c2 + sqrt(c4)).

    Returns
    -------
    (a, b) : tuple of floats
    """
    c1 = svj_cumulant_1(T, lambda_j, mu_j, delta_j, kappa, theta, v0)
    c2 = svj_cumulant_2(T, lambda_j, mu_j, delta_j, kappa, theta, v0, sigma, rho)
    c4 = svj_cumulant_4(T, lambda_j, mu_j, delta_j)

    fo_inside    = c2 + np.sqrt(abs(c4))
    fallback_var = theta * T + lambda_j * T * (mu_j ** 2 + delta_j ** 2)
    if fo_inside > fallback_var * 0.1:
        half_width = L * np.sqrt(fo_inside)
    else:
        half_width = L * np.sqrt(fallback_var)
    return c1 - half_width, c1 + half_width


def _chi_k(k, c, d, a, b):
    omega_k = (k * np.pi) / (b - a)
    return (1.0 / (1.0 + omega_k**2)) * (
        np.cos(omega_k * (d - a)) * np.exp(d)
        - np.cos(omega_k * (c - a)) * np.exp(c)
        + omega_k * np.sin(omega_k * (d - a)) * np.exp(d)
        - omega_k * np.sin(omega_k * (c - a)) * np.exp(c)
    )


def _psi_k(k, c, d, a, b):
    omega_k = (k * np.pi) / (b - a)
    if k == 0:
        return d - c
    return (np.sin(omega_k * (d - a)) - np.sin(omega_k * (c - a))) / omega_k


def _U_k(k, a, b, K, option_type):
    if option_type == "call":
        return K * (_chi_k(k, 0, b, a, b) - _psi_k(k, 0, b, a, b))
    return K * (-_chi_k(k, a, 0, a, b) + _psi_k(k, a, 0, a, b))


# =========================================================================
# Single-option pricers
# =========================================================================


def svj_pricer(
    F,
    K,
    r,
    T,
    v0,
    kappa,
    theta,
    sigma,
    rho,
    lambda_j,
    mu_j,
    delta_j,
    option_type,
    N=BATES_N_SUM,
):
    """
    Bates SVJ price via the COS method.

    Parameters
    ----------
    F : float
        Forward price  F = S · e^{r T}.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    T : float
        Time to maturity (years).
    v0, kappa, theta, sigma, rho : float
        Heston SV parameters.
    lambda_j, mu_j, delta_j : float
        Merton jump parameters.
    option_type : str
        "call" or "put".
    N : int, optional
        Number of COS terms.

    Returns
    -------
    float
        European option price under Bates.
    """
    a, b = _svj_interval(lambda_j, mu_j, delta_j, kappa, theta, sigma, v0, rho, T)
    x0 = np.log(F / K)
    a += x0
    b += x0

    k_arr = np.arange(N + 1)
    u = (k_arr * np.pi) / (b - a)

    phi = np.array(
        [
            svj_cf(ui, F, K, T, lambda_j, mu_j, delta_j, v0, kappa, theta, sigma, rho)
            for ui in u
        ],
        dtype=complex,
    )
    F_array = np.real(phi * np.exp(-1j * u * a))
    F_array[0] *= 0.5

    U_array = np.array(
        [_U_k(k, a, b, K, option_type) for k in range(N + 1)], dtype=float
    )

    return np.exp(-r * T) * (2 / (b - a)) * (F_array @ U_array)


def svj_delta(
    F,
    K,
    r,
    T,
    v0,
    kappa,
    theta,
    sigma,
    rho,
    lambda_j,
    mu_j,
    delta_j,  # noqa: ARG001
    N=BATES_N_SUM,
):
    """
    Bates SVJ spot delta  ∂C/∂S  via the COS method (BCC97 parameterization).

    The e^{rT} factor from ∂F/∂S cancels the e^{-rT} discount, so r does not
    appear in the result (kept in the signature for API symmetry).

    Parameters
    ----------
    F : float
        Forward price  F = S · e^{r T}.
    K : float
        Strike price.
    r : float
        Risk-free rate (kept for API symmetry; cancels in spot-delta formula).
    T : float
        Time to maturity (years).
    v0, kappa, theta, sigma, rho : float
        Heston SV parameters.
    lambda_j, mu_j, delta_j : float
        Merton jump parameters.
    N : int, optional
        Number of COS terms.

    Returns
    -------
    float
        Spot delta ∂C/∂S of the call.
    """
    a, b = _svj_interval(lambda_j, mu_j, delta_j, kappa, theta, sigma, v0, rho, T)
    x0 = np.log(F / K)
    a += x0
    b += x0

    k_arr = np.arange(N + 1)
    u = (k_arr * np.pi) / (b - a)

    U_array = np.array([_U_k(k, a, b, K, "call") for k in k_arr], dtype=float)
    phi = np.array(
        [
            svj_cf(ui, F, K, T, lambda_j, mu_j, delta_j, v0, kappa, theta, sigma, rho)
            for ui in u
        ],
        dtype=complex,
    )

    dphi_dS = (phi * (1j * u)) / F
    exp_term = np.exp(-1j * u * a)
    dS_array = np.real(dphi_dS * exp_term)
    dS_array[0] *= 0.5

    return (2 / (b - a)) * (dS_array @ U_array)


def svj_price_and_delta(
    F,
    K,
    r,
    T,
    v0,
    kappa,
    theta,
    sigma,
    rho,
    lambda_j,
    mu_j,
    delta_j,
    option_type,
    N=BATES_N_SUM,
):
    """
    Jointly computes Bates SVJ price and spot delta ∂C/∂S via the COS method.

    Parameters
    ----------
    F : float
        Forward price  F = S · e^{r T}.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    T : float
        Time to maturity (years).
    v0, kappa, theta, sigma, rho : float
        Heston SV parameters.
    lambda_j, mu_j, delta_j : float
        Merton jump parameters.
    option_type : str
        "call" or "put".
    N : int, optional
        Number of COS terms.

    Returns
    -------
    price : float
    delta : float
        Spot delta ∂C/∂S.
    """
    a, b = _svj_interval(lambda_j, mu_j, delta_j, kappa, theta, sigma, v0, rho, T)
    x0 = np.log(F / K)
    a += x0
    b += x0

    k_arr = np.arange(N + 1)
    u = (k_arr * np.pi) / (b - a)

    phi = np.array(
        [
            svj_cf(ui, F, K, T, lambda_j, mu_j, delta_j, v0, kappa, theta, sigma, rho)
            for ui in u
        ],
        dtype=complex,
    )

    exp_term = np.exp(-1j * u * a)
    F_array = np.real(phi * exp_term)
    dphi_dS = (phi * (1j * u)) / F
    dS_array = np.real(dphi_dS * exp_term)

    U_array = np.array(
        [_U_k(k, a, b, K, option_type) for k in range(N + 1)], dtype=float
    )

    F_array[0] *= 0.5
    dS_array[0] *= 0.5

    price = np.exp(-r * T) * (2 / (b - a)) * (F_array @ U_array)
    delta = (2 / (b - a)) * (dS_array @ U_array)

    return price, delta


# =========================================================================
# Surface pricer (calibration)
# =========================================================================


def svj_pricer_surface(
    groups,
    v0,
    kappa,
    theta,
    sigma,
    rho,
    lambda_j,
    mu_j,
    delta_j,
    N=BATES_N_SUM,
):
    """
    Bates COS prices for a full volatility surface grouped by (T, option_type).

    Parameters
    ----------
    groups : list[SurfaceGroup]
        Expiry × option-type slices; each has F_flat, K_flat, idx, t_val,
        r_val, option_type.
    v0, kappa, theta, sigma, rho : float
        Heston SV parameters.
    lambda_j, mu_j, delta_j : float
        Merton jump parameters.
    N : int, optional
        Number of COS terms.

    Returns
    -------
    results : ndarray, shape (total_options,)
        Prices at the positions given by g.idx across all groups.
    """
    total_size = sum(len(g.idx) for g in groups)
    results = np.full(total_size, np.nan)

    for g in groups:
        a_base, b_base = _svj_interval(
            lambda_j, mu_j, delta_j, kappa, theta, sigma, v0, rho, g.t_val
        )
        results[g.idx] = _svj_cos_prices_nb(
            g.F_flat,
            g.K_flat,
            a_base,
            b_base,
            sigma,
            kappa,
            theta,
            rho,
            v0,
            lambda_j,
            mu_j,
            delta_j,
            g.r_val,
            g.t_val,
            N,
            g.option_type == "call",
        )

    return results

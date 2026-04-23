import numpy as np
from src.stochastic_models.merton.characteristic_function import (
    jd_cumulant_1,
    jd_cumulant_2,
    jd_cumulant_4,
)
from src.stochastic_models.heston.cos_pricer import sv_cumulant_1, sv_cumulant_2
from src.global_variables import BATES_L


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
    COS truncation interval [a, b] for the Heston model in the forward measure.

    Parameters
    ----------
    kappa : float
        Mean reversion speed of the variance process.
    theta : float
        Long-term (steady-state) variance.
    sigma : float
        Volatility of variance (vol-of-vol).
    v0 : float
        Initial instantaneous variance.
    rho : float
        Correlation between the asset and variance Brownian motions.
    T : float
        Time to maturity in years.
    L : float, optional
        Interval half-width multiplier in units of sqrt(c_2). Default 12.

    Returns
    -------
    (a, b) : tuple of floats, truncation range in x = ln(F_T / F_0).

    Notes
    -----
    Under the forward measure the drift of log(S) is zero, so mu = 0.
    c_1, c_2 follow Fang (2010, PhD thesis), cross-checked against
    Oosterlee & Grzelak (2020).
    """
    # Forward measure: mu = 0
    c1 = svj_cumulant_1(T, lambda_j, mu_j, delta_j, kappa, theta, v0)
    c2 = svj_cumulant_2(T, lambda_j, mu_j, delta_j, kappa, theta, v0, sigma, rho)
    c4 = svj_cumulant_4(T, lambda_j, mu_j, delta_j)

    if c2 < 0.0:
        if c2 > -1e-12:
            c2 = 0.0
        else:
            raise ValueError(
                f"c_2 = {c2:.3e} < 0 — check parameters "
                f"(kappa={kappa}, theta={theta}, sigma={sigma}, v0={v0}, rho={rho}, T={T})."
            )

    half_width = L * np.sqrt(c2 + np.sqrt(c4))
    return c1 - half_width, c1 + half_width


def svj_pricer():
    pass


def svj_forward_delta():
    pass


def svj_price_and_forward_delta():
    pass


def svj_pricer_surface():
    pass

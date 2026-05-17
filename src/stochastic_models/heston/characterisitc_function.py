import numpy as np


def sv_cf(u, F, K, T, v0, kappa, theta, sigma, rho):
    """
    Heston characteristic function for log(S_T / K) under the forward measure.

    Parameters
    ----------
    u : complex or np.ndarray
        Fourier variable
    F : float
        Forward price F = S * exp((r - q) * T)
    K : float
        Strike price
    T : float
        Time to maturity (years)
    v0 : float
        Initial variance
    kappa : float
        Mean reversion speed
    theta : float
        Long-term variance
    sigma : float
        Volatility of variance (vol-of-vol)
    rho : float
        Correlation between asset and variance Brownian motions

    Returns
    -------
    complex or np.ndarray
        CF of log(S_T / K) evaluated at u, using the Little Heston Trap
        formulation (Albrecher et al. 2007) to avoid branch cut discontinuities.

    Notes
    -----
    The centering is log(S_T / K), not log(S_T). The strike K enters via the
    e^{-iu * log(K)} term. This is the form required by the COS pricer
    (Fang & Oosterlee 2008).
    """
    if T <= 0 or sigma <= 0:
        return np.exp(1j * u * np.log(F / K))

    iu = 1j * u
    sig2 = sigma * sigma
    b = kappa - rho * sigma * iu
    d = np.sqrt(b * b + sig2 * (u * u + iu))
    b_minus_d = b - d
    g = b_minus_d / (b + d)

    exp_dt = np.exp(-d * T)
    log_term = np.log(1.0 - g * exp_dt) - np.log(1.0 - g)

    A = iu * np.log(F / K)
    B = (kappa * theta / sig2) * (b_minus_d * T - 2.0 * log_term)
    C = (b_minus_d / sig2) * ((1.0 - exp_dt) / (1.0 - g * exp_dt)) * v0

    return np.exp(A + B + C)

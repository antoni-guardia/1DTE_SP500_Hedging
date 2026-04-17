import numpy as np


def sv_phi_2(u, F, v0, T, kappa, theta, sigma, rho):
    """
    Heston characteristic function phi_2.

    Parameters
    ----------
    u : complex or np.ndarray
        Fourier variable
    F : float
        Forward price of the underlying
    v0 : float
        Initial variance
    T : float
        Time to maturity
    kappa : float
        Mean reversion speed
    theta : float
        Long-term variance level
    sigma : float
        Volatility of variance
    rho : float
        Correlation between asset and variance Brownian motions

    Returns
    -------
    complex or np.ndarray
        Characteristic function phi_2

    Notes
    -----
    Formula computed using the "Little Heston Trap" formulation in Heston 2010 [Zelaide Systems].
    """

    alpha = kappa / sigma
    psi = kappa * theta / sigma**2
    tau = sigma * T
    v_bar = v0 / sigma

    iu = 1j * u
    d = np.lib.scimath.sqrt((alpha - rho * iu) ** 2 + (u**2 + iu))
    gamma = (alpha - rho * iu - d) / (alpha - rho * iu + d)
    exp_minus_dtau = np.exp(-d * tau)

    return np.exp(
        iu * np.log(F)
        + psi
        * (
            (alpha - rho * iu - d) * tau
            - 2.0 * np.log((1.0 - gamma * exp_minus_dtau) / (1.0 - gamma))
        )
        + (alpha - rho * iu - d)
        * ((1.0 - exp_minus_dtau) / (1.0 - gamma * exp_minus_dtau))
        * v_bar
    )

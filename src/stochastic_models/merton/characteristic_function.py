import numpy as np


def jd_cf(u, T, lambda_j, mu_j, delta_j):
    """
    Merton characteristic function.

    Parameters
    ----------
    u : complex or np.ndarray
        Fourier variable
    T : float
        Time to maturity (years)
    v0 : float
        Initial variance
    lambda_j, mu_j, delta_j : float
        Jump parameters.
    Returns
    -------
    complex or np.ndarray
        CF of pure jump process.
    """
    mu_bar = np.exp(mu_j + 0.5 * (delta_j**2)) - 1

    return np.exp(
        lambda_j * T * (np.exp(1j * u * mu_j - 0.5 * u**2 * delta_j**2) - 1)
        - 1j * u * lambda_j * mu_bar * T
    )


def jd_cumulant_1(T, lambda_j, mu_j, delta_j):
    return lambda_j * T * (mu_j - (np.exp(mu_j + 0.5 * (delta_j**2)) - 1))


def jd_cumulant_2(T, lambda_j, mu_j, delta_j):
    return lambda_j * T * (mu_j**2 + delta_j**2)


def jd_cumulant_4(T, lambda_j, mu_j, delta_j):
    return lambda_j * T * (mu_j**4 + 6 * (mu_j**2) * (delta_j**2) + 3 * delta_j**4)

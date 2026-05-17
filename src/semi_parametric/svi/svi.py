import numpy as np

from src.global_variables import SVI_DURRLEMAN_NGRID


def _svi_w(k, a, b, rho, m, sigma):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma**2))


def _svi_g(k, a, b, rho, m, sigma):
    w = _svi_w(k, a, b, rho, m, sigma)
    z = k - m
    r = np.sqrt(z**2 + sigma**2)
    wp = b * (rho + z / r)
    wpp = b * sigma**2 / r**3
    return (
        (1.0 - k * wp / (2.0 * w)) ** 2 - (wp**2 / 4.0) * (1.0 / w + 0.25) + wpp / 2.0
    )


def _svi_iv(k, a, b, rho, m, sigma, T):
    return np.sqrt(np.maximum(_svi_w(k, a * T, b * T, rho, m, sigma), 0.0) / T)


def _dsvi_iv(k, a, b, rho, m, sigma, T):
    sqrt_v = _svi_iv(k, a, b, rho, m, sigma, T)
    dv = b * (rho + (k - m) / np.sqrt((k - m) ** 2 + sigma**2))
    return 0.5 * np.reciprocal(sqrt_v) * dv


def _ddsvi_iv(k, a, b, rho, m, sigma, T):
    sqrt_v = _svi_iv(k, a, b, rho, m, sigma, T)
    r = np.sqrt((k - m) ** 2 + sigma**2)
    dv = b * (rho + (k - m) / r)
    ddv = b * sigma**2 / r**3
    return 0.5 * ddv * np.reciprocal(sqrt_v) - 0.25 * dv**2 * np.reciprocal(sqrt_v) ** 3


def _durrleman_stats(a_T, b_T, rho, m, sigma, k_data):
    """
    (min_g, arb_width_k, has_arb) over data range [k_min, k_max].
    Inputs are TOTAL-variance parameters: a_T = a*T, b_T = b*T.
    Wing-extrapolation arbitrage excluded — irrelevant for hedging within strikes.
    """
    k_lo, k_hi = float(k_data.min()), float(k_data.max())
    k_grid = np.linspace(k_lo, k_hi, SVI_DURRLEMAN_NGRID)
    dk = (k_hi - k_lo) / (SVI_DURRLEMAN_NGRID - 1)
    g = _svi_g(k_grid, a_T, b_T, rho, m, sigma)
    min_g = float(np.min(g))
    arb_width_k = float(np.sum(g < 0) * dk)
    return min_g, arb_width_k, min_g < 0

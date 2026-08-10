import numpy as np
from scipy.stats import norm

from src.stochastic_models.black_scholes.pricer import bs_price

_H_GRID = np.logspace(-2, -8, 25)


def _fd_delta_gamma(V_up, V_mid, V_dn, F, h):

    step = F * h
    delta = (V_up - V_dn) / (2.0 * step)
    gamma = (V_up - 2.0 * V_mid + V_dn) / step**2
    return delta, gamma


def _find_h(F_arr, K_arr, T_arr, r_arr, sigma_arr, is_call_arr, h_grid, mode):
    """
    h search on a BS (F, K) grid.
    """
    F = np.asarray(F_arr, dtype=float)
    K = np.asarray(K_arr, dtype=float)
    T = np.asarray(T_arr, dtype=float)
    r = np.asarray(r_arr, dtype=float)
    sig = np.asarray(sigma_arr, dtype=float)
    ic = np.asarray(is_call_arr, dtype=bool)

    sig_sqT = sig * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sig**2 * T) / sig_sqT
    disc = np.exp(-r * T)
    true_delta = disc * np.where(ic, norm.cdf(d1), -norm.cdf(-d1))
    true_gamma = disc * norm.pdf(d1) / (F * sig_sqT)

    def _bs_vec(Fv):
        d1_v = (np.log(Fv / K) + 0.5 * sig**2 * T) / sig_sqT
        d2_v = d1_v - sig_sqT
        dv = disc
        price = np.empty_like(Fv)
        price[ic] = dv[ic] * (Fv[ic] * norm.cdf(d1_v[ic]) - K[ic] * norm.cdf(d2_v[ic]))
        price[~ic] = dv[~ic] * (
            K[~ic] * norm.cdf(-d2_v[~ic]) - Fv[~ic] * norm.cdf(-d1_v[~ic])
        )
        return price

    V_mid = _bs_vec(F)
    ref_d2 = np.mean(true_delta**2) or 1.0
    ref_g2 = np.mean(true_gamma**2) or 1.0

    best_h, best_err = float(h_grid[0]), np.inf
    for h in h_grid:
        V_up = _bs_vec(F * (1.0 + h))
        V_dn = _bs_vec(F * (1.0 - h))
        fd_d, fd_g = _fd_delta_gamma(V_up, V_mid, V_dn, F, h)
        if mode == "delta":
            err = np.mean((fd_d - true_delta) ** 2) / ref_d2
        elif mode == "gamma":
            err = np.mean((fd_g - true_gamma) ** 2) / ref_g2
        else:
            err = (
                np.mean((fd_d - true_delta) ** 2) / ref_d2
                + np.mean((fd_g - true_gamma) ** 2) / ref_g2
            )
        if err < best_err:
            best_err, best_h = err, float(h)

    return best_h


def find_optimal_h_delta(
    F_arr, K_arr, T_arr, r_arr, sigma_arr, is_call_arr, h_grid=_H_GRID
):
    """Return h minimizing forward-delta FD error on a BS grid."""
    return _find_h(
        F_arr, K_arr, T_arr, r_arr, sigma_arr, is_call_arr, h_grid, mode="delta"
    )


def find_optimal_h_gamma(
    F_arr, K_arr, T_arr, r_arr, sigma_arr, is_call_arr, h_grid=_H_GRID
):
    """Return h minimizing forward-gamma FD error on a BS grid."""
    return _find_h(
        F_arr, K_arr, T_arr, r_arr, sigma_arr, is_call_arr, h_grid, mode="gamma"
    )


def compute_eta_bs(
    F_arr, K_arr, T_arr, r_arr, sigma_arr, is_call_arr, h_delta: float, h_gamma: float
):
    """
    Return (eta_delta, eta_gamma): max absolute FD error vs closed-form BS
    at the production bump sizes h_delta / h_gamma.
    """
    F = np.asarray(F_arr, dtype=float)
    K = np.asarray(K_arr, dtype=float)
    T = np.asarray(T_arr, dtype=float)
    r = np.asarray(r_arr, dtype=float)
    sig = np.asarray(sigma_arr, dtype=float)
    ic = np.asarray(is_call_arr, dtype=bool)

    sig_sqT = sig * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sig**2 * T) / sig_sqT
    disc = np.exp(-r * T)
    true_d = disc * np.where(ic, norm.cdf(d1), -norm.cdf(-d1))
    true_g = disc * norm.pdf(d1) / (F * sig_sqT)

    def _bs_vec(Fv):
        d1_v = (np.log(Fv / K) + 0.5 * sig**2 * T) / sig_sqT
        d2_v = d1_v - sig_sqT
        dv = disc
        price = np.empty_like(Fv)
        price[ic] = dv[ic] * (Fv[ic] * norm.cdf(d1_v[ic]) - K[ic] * norm.cdf(d2_v[ic]))
        price[~ic] = dv[~ic] * (
            K[~ic] * norm.cdf(-d2_v[~ic]) - Fv[~ic] * norm.cdf(-d1_v[~ic])
        )
        return price

    V_mid = _bs_vec(F)

    def _errors(h):
        V_up = _bs_vec(F * (1.0 + h))
        V_dn = _bs_vec(F * (1.0 - h))
        fd_d, fd_g = _fd_delta_gamma(V_up, V_mid, V_dn, F, h)
        return float(np.max(np.abs(fd_d - true_d))), float(
            np.max(np.abs(fd_g - true_g))
        )

    eta_d, _ = _errors(h_delta)
    _, eta_g = _errors(h_gamma)
    return eta_d, eta_g


def fd_greeks_parametric(price_func, F, h):
    """
    Forward delta and gamma for a parametric model via central FD.

    Parameters
    ----------
    price_func : callable(F) -> float
        Pricer with K, r, T, and calibrated params already bound.
    F : float
        Current forward price.
    h : float
        Relative bump size.

    Returns
    -------
    (delta, gamma) : (float, float)
    """
    V_up = price_func(F * (1.0 + h))
    V_mid = price_func(F)
    V_dn = price_func(F * (1.0 - h))
    return _fd_delta_gamma(V_up, V_mid, V_dn, F, h)


def fd_greeks_semiparametric(iv_func, F, K, r, T, option_type, h):
    """
    Forward delta and gamma for a semi-parametric model via central FD
    under the sticky-moneyness convention.

    The IV surface is frozen in log-moneyness k = log(K/F). When F is bumped,
    the log-moneyness shifts to k± = log(K/F±) and the IV is re-read there.

    Parameters
    ----------
    iv_func : callable(k) -> float
        Model implied vol as a function of log-moneyness, with surface params bound.
    F : float
        Current forward price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    T : float
        Time to maturity (years).
    option_type : str
        "call" or "put".
    h : float
        Relative bump size.

    Returns
    -------
    (delta, gamma) : (float, float)
    """
    F_up = F * (1.0 + h)
    F_dn = F * (1.0 - h)

    V_up = bs_price(F_up, K, T, r, iv_func(np.log(K / F_up)), option_type)
    V_mid = bs_price(F, K, T, r, iv_func(np.log(K / F)), option_type)
    V_dn = bs_price(F_dn, K, T, r, iv_func(np.log(K / F_dn)), option_type)

    return _fd_delta_gamma(V_up, V_mid, V_dn, F, h)

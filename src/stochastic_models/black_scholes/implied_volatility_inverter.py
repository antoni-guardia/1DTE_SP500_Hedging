from src.stochastic_models.black_scholes.pricer import bs_price, bs_vega, _bs_price_vec
import numpy as np
from src.global_variables import (
    CAL_TOL,
    CAL_MIN_IV,
    CAL_MAX_IV,
    CAL_MAX_ITER,
    CAL_SIGMA_INIT,
    CAL_MIN_VEGA,
    CAL_BIS_N,
)


def iv_from_price(
    price,
    F,
    K,
    T,
    r,
    option_type,
    sigma_init=CAL_SIGMA_INIT,
    tol=CAL_TOL,
    max_iter=CAL_MAX_ITER,
):
    """
    Newton-Raphson IV inversion with damping and bisection fallback.

    Parameters
    ----------
    price : float
        Target option price.
    F, K, T, r : float
        Forward price, strike, time to maturity, risk-free rate.
    option_type : str
        "call" or "put".
    sigma_init : float
        Initial volatility guess.
    tol : float
        Convergence tolerance on the Newton step size.
    max_iter : int
        Maximum Newton iterations before falling back to bisection.

    Returns
    -------
    float
        Implied volatility, or np.nan if the price is non-invertible.
    """
    if sigma_init is None:
        sigma_init = CAL_SIGMA_INIT
    if tol is None:
        tol = CAL_TOL
    if max_iter is None:
        max_iter = CAL_MAX_ITER

    disc = np.exp(-r * T)
    intrinsic = (
        max(disc * (F - K), 0.0) if option_type == "call" else max(disc * (K - F), 0.0)
    )
    if price <= intrinsic + 1e-8 or price <= 0:
        return np.nan

    sigma = sigma_init
    prev_step = np.inf

    for _ in range(max_iter):
        price_bs = bs_price(F, K, T, r, sigma, option_type)
        vega_bs = bs_vega(F, K, T, r, sigma)

        if vega_bs < CAL_MIN_VEGA:
            return _bisection_iv(price, F, K, T, r, option_type, tol)

        step = (price_bs - price) / vega_bs

        if abs(step) > abs(prev_step):
            step *= 0.5

        sigma -= step
        sigma = np.clip(sigma, CAL_MIN_IV, CAL_MAX_IV)
        prev_step = step

        if abs(step) < tol:
            return sigma

    return _bisection_iv(price, F, K, T, r, option_type, tol)


def _bisection_iv(price, F, K, T, r, option_type, tol=CAL_TOL, n_iter=CAL_BIS_N):
    """
    Bisection fallback for IV inversion when Newton-Raphson fails.

    Parameters
    ----------
    price : float
        Target option price.
    F, K, T, r : float
        Forward price, strike, time to maturity, risk-free rate.
    option_type : str
        "call" or "put".
    tol : float
        Convergence tolerance on the sigma interval width.

    Returns
    -------
    float
        Implied volatility, or np.nan if non-invertible.
    """
    lo, hi = CAL_MIN_IV, CAL_MAX_IV

    price_lo = bs_price(F, K, T, r, lo, option_type)
    price_hi = bs_price(F, K, T, r, hi, option_type)

    if price < price_lo or price > price_hi:
        return np.nan

    for _ in range(n_iter):
        mid = (lo + hi) / 2
        if bs_price(F, K, T, r, mid, option_type) < price:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


def iv_from_price_vec(prices, F, K, T, r, option_types):
    """
    Vectorized Newton-Raphson IV inversion over arrays.
    Returns np.ndarray of IVs, NaN where non-invertible.
    """
    prices = np.asarray(prices, dtype=float)
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    is_call = np.asarray(option_types) == "call"

    disc = np.exp(-r * T)
    intrinsic = np.where(
        is_call,
        np.maximum(disc * (F - K), 0.0),
        np.maximum(disc * (K - F), 0.0),
    )
    valid = (prices > intrinsic + 1e-8) & (prices > 0) & np.isfinite(prices)

    sigma = np.full(len(prices), CAL_SIGMA_INIT, dtype=float)
    result = np.full(len(prices), np.nan, dtype=float)
    converged = ~valid
    prev_step = np.full(len(prices), np.inf, dtype=float)

    for _ in range(CAL_MAX_ITER):
        active_idx = np.where(~converged)[0]
        if len(active_idx) == 0:
            break

        Fi = F[active_idx]
        Ki = K[active_idx]
        Ti = T[active_idx]
        ri = r[active_idx]
        si = sigma[active_idx]
        ic_i = is_call[active_idx]
        pi = prices[active_idx]

        price_bs = _bs_price_vec(Fi, Ki, Ti, ri, si, ic_i)
        vega_bs = bs_vega(Fi, Ki, Ti, ri, si)

        low_vega = vega_bs < CAL_MIN_VEGA
        safe_vega = np.where(low_vega, np.inf, vega_bs)
        step = np.where(low_vega, 0.0, (price_bs - pi) / safe_vega)

        prev_i = prev_step[active_idx]
        step = np.where(np.abs(step) > np.abs(prev_i), step * 0.5, step)

        sigma_new = np.clip(si - step, CAL_MIN_IV, CAL_MAX_IV)
        sigma[active_idx] = sigma_new
        prev_step[active_idx] = step

        just_conv = np.abs(step) < CAL_TOL
        conv_global = active_idx[just_conv]
        result[conv_global] = sigma_new[just_conv]
        converged[conv_global] = True

        lv_global = active_idx[low_vega & ~just_conv]
        converged[lv_global] = True  # result stays NaN → bisection fallback below

    for i in np.where(valid & np.isnan(result))[0]:
        result[i] = _bisection_iv(
            prices[i],
            F[i],
            K[i],
            T[i],
            r[i],
            "call" if is_call[i] else "put",
        )

    return result

from src.black_scholes import bs_price, bs_vega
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
    S,
    K,
    T,
    r,
    option_type,
    q=0.0,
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
    S, K, T, r : float
        Spot, strike, time to maturity, risk-free rate.
    option_type : str
        "call" or "put".
    q : float, optional
        Continuous dividend yield. Default 0.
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

    Notes
    -----
    Non-convergence handling:
      - Oscillation  → step damping (halve step if larger than previous step)
      - Out-of-bounds → clamp sigma to [1e-4, 5.0]
      - Non-invertible → return np.nan (price outside BS range for any sigma)
    """
    if sigma_init is None:
        sigma_init = CAL_SIGMA_INIT
    if tol is None:
        tol = CAL_TOL
    if max_iter is None:
        max_iter = CAL_MAX_ITER

    intrinsic = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
    if price <= intrinsic + 1e-8 or price <= 0:
        # uninvertable IV
        return np.nan

    sigma = sigma_init
    prev_step = np.inf

    for _ in range(max_iter):
        price_bs = bs_price(S, K, T, r, sigma, option_type, q)
        vega_bs = bs_vega(S, K, T, r, sigma, q)

        if vega_bs < CAL_MIN_VEGA:
            # Vega too small for Newton
            return _bisection_iv(price, S, K, T, r, option_type, q, tol)

        step = (price_bs - price) / vega_bs

        # Prevents oscillation around the solution
        if abs(step) > abs(prev_step):
            step *= 0.5

        sigma -= step
        sigma = np.clip(sigma, CAL_MIN_IV, CAL_MAX_IV)  # stay in valid range
        prev_step = step

        if abs(step) < tol:
            return sigma

    # Newton exhausted iterations
    return _bisection_iv(price, S, K, T, r, option_type, q, tol)


def _bisection_iv(price, S, K, T, r, option_type, q=0.0, tol=CAL_TOL, n_iter=CAL_BIS_N):
    """
    Bisection fallback for IV inversion when Newton-Raphson fails.

    Searches sigma in [CAL_MIN_IV, CAL_MAX_IV]. Returns np.nan if the target price lies
    outside the BS range achievable by any sigma in that interval.

    Parameters
    ----------
    price : float
        Target option price.
    S, K, T, r : float
        Spot, strike, time to maturity, risk-free rate.
    option_type : str
        "call" or "put".
    q : float, optional
        Continuous dividend yield. Default 0.
    tol : float
        Convergence tolerance on the sigma interval width.

    Returns
    -------
    float
        Implied volatility, or np.nan if non-invertible.
    """
    lo, hi = CAL_MIN_IV, CAL_MAX_IV

    # Check if price is within the invertible range
    price_lo = bs_price(S, K, T, r, lo, option_type, q)
    price_hi = bs_price(S, K, T, r, hi, option_type, q)

    if price < price_lo or price > price_hi:
        return np.nan  # genuine non-invertibility — no sigma can match this price

    for _ in range(n_iter):
        mid = (lo + hi) / 2
        if bs_price(S, K, T, r, mid, option_type, q) < price:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2

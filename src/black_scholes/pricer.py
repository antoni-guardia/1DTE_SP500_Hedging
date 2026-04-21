import numpy as np
from scipy.stats import norm


def _bs_d1_d2(F, K, T, sigma):
    """
    Black-Scholes d1 and d2 in forward-price parametrization.

    Parameters
    ----------
    F : float or np.ndarray
        Forward price.
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    sigma : float
        Volatility.

    Returns
    -------
    tuple: (d1, d2)
    """
    sigma_sqrt_T = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / sigma_sqrt_T
    d2 = d1 - sigma_sqrt_T
    return d1, d2


def bs_price(F, K, T, r, sigma, option_type):
    """
    Black-Scholes price in forward-price parametrization.

    Parameters
    ----------
    F : float or np.ndarray
        Forward price  F = S · exp((r − q) · T).
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    r : float
        Risk-free rate (used only for discounting).
    sigma : float
        Volatility.
    option_type : str
        "call" or "put".

    Returns
    -------
    float or np.ndarray
        Option price  =  e^{−rT} · (F · N(d1) − K · N(d2))  for a call.
    """
    if T <= 0:
        if option_type == "call":
            return np.maximum(F - K, 0.0)
        elif option_type == "put":
            return np.maximum(K - F, 0.0)
        else:
            raise ValueError(
                f"option_type must be 'call' or 'put', got '{option_type}'"
            )

    d1, d2 = _bs_d1_d2(F, K, T, sigma)
    disc = np.exp(-r * T)

    if option_type == "call":
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    elif option_type == "put":
        return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")


def bs_forward_delta(F, K, T, r, sigma, option_type):
    """
    Black-Scholes forward delta  ∂C/∂F  in forward-price parametrization.

    Parameters
    ----------
    F : float or np.ndarray
        Forward price.
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    r : float
        Risk-free rate (used for discounting).
    sigma : float
        Volatility.
    option_type : str
        "call" or "put".

    Returns
    -------
    float or np.ndarray
        Forward delta  =  e^{−rT} · N(d1)  for a call.
    """
    if T <= 0:
        if option_type == "call":
            return np.where(F > K, 1.0, 0.0)
        elif option_type == "put":
            return np.where(F < K, -1.0, 0.0)
        else:
            raise ValueError(
                f"option_type must be 'call' or 'put', got '{option_type}'"
            )

    disc = np.exp(-r * T)
    d1, _ = _bs_d1_d2(F, K, T, sigma)

    if option_type == "call":
        return disc * norm.cdf(d1)
    elif option_type == "put":
        return disc * (norm.cdf(d1) - 1.0)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")


def bs_vega(F, K, T, r, sigma):
    """
    Black-Scholes vega  ∂C/∂σ  in forward-price parametrization.

    Parameters
    ----------
    F : float or np.ndarray
        Forward price.
    K : float
        Strike price.
    T : float or np.ndarray
        Time to maturity (in years).
    r : float or np.ndarray
        Risk-free rate.
    sigma : float or np.ndarray
        Volatility.

    Returns
    -------
    float or np.ndarray
        Vega  =  F · e^{−rT} · φ(d1) · √T.
    """
    T_arr = np.asarray(T, dtype=float)
    if T_arr.ndim == 0:
        if T_arr <= 0:
            return np.zeros_like(np.asarray(F, dtype=float))
        d1, _ = _bs_d1_d2(F, K, T, sigma)
        return F * np.exp(-r * T) * norm.pdf(d1) * np.sqrt(T)
    # Array path: avoid scalar guard ambiguity
    safe_T = np.maximum(T_arr, 1e-15)
    d1, _ = _bs_d1_d2(
        np.asarray(F, dtype=float),
        np.asarray(K, dtype=float),
        safe_T,
        np.asarray(sigma, dtype=float),
    )
    v = (
        np.asarray(F, dtype=float)
        * np.exp(-np.asarray(r, dtype=float) * T_arr)
        * norm.pdf(d1)
        * np.sqrt(safe_T)
    )
    return np.where(T_arr > 0, v, 0.0)


def _bs_price_vec(F, K, T, r, sigma, is_call):
    """
    Vectorized BS price for IV inversion. is_call is a boolean array. Assumes T > 0.
    """
    d1, d2 = _bs_d1_d2(F, K, T, sigma)
    disc = np.exp(-r * T)
    call_price = disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    put_price = disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    return np.where(is_call, call_price, put_price)


def bs_price_and_forward_delta(F, K, T, r, sigma, option_type):
    """
    Jointly computes Black-Scholes price and forward delta.

    More efficient than calling bs_price and bs_forward_delta separately
    because d1, d2, and norm.cdf evaluations are shared.

    Parameters
    ----------
    F : float or np.ndarray
        Forward price.
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    option_type : str
        "call" or "put".

    Returns
    -------
    price : float or np.ndarray
    forward_delta : float or np.ndarray
    """
    if T <= 0:
        if option_type == "call":
            return np.maximum(F - K, 0.0), np.where(F > K, 1.0, 0.0)
        elif option_type == "put":
            return np.maximum(K - F, 0.0), np.where(F < K, -1.0, 0.0)
        else:
            raise ValueError(
                f"option_type must be 'call' or 'put', got '{option_type}'"
            )

    d1, d2 = _bs_d1_d2(F, K, T, sigma)
    disc = np.exp(-r * T)
    disc_K = K * disc

    if option_type == "call":
        cdf_d1 = norm.cdf(d1)
        price = disc * F * cdf_d1 - disc_K * norm.cdf(d2)
        fwd_delta = disc * cdf_d1
    elif option_type == "put":
        cdf_neg_d1 = norm.cdf(-d1)
        price = disc_K * norm.cdf(-d2) - disc * F * cdf_neg_d1
        fwd_delta = -disc * cdf_neg_d1
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    return price, fwd_delta

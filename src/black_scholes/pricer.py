import numpy as np
from scipy.stats import norm


def _bs_d1_d2(S, K, T, r, sigma, q=0):
    """
    Computes Black-Scholes d1 and d2 for a EU option (Garman-Kohlhagen).

    Parameters
    ----------
    S : float
        Spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility
    q : float, optional
        Continuous dividend yield. Default 0.

    Returns
    -------
    tuple: (d1, d2)
    """
    sigma_sqrt_T = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sigma_sqrt_T
    d2 = d1 - sigma_sqrt_T

    return d1, d2


def bs_price(S, K, T, r, sigma, option_type, q=0):
    """
    Computes Black-Scholes price for a EU option (Garman-Kohlhagen).

    Parameters
    ----------
    S : float
        Spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility
    option_type : str
        "call" or "put" for call and put respectively
    q : float, optional
        Continuous dividend yield. Default 0.

    Returns
    -------
    float: price
    """
    if T <= 0:
        if option_type == "call":
            return np.maximum(S - K, 0.0)
        elif option_type == "put":
            return np.maximum(K - S, 0.0)
        else:
            raise ValueError(
                f"option_type must be 'call' or 'put', got '{option_type}'"
            )

    d1, d2 = _bs_d1_d2(S, K, T, r, sigma, q)
    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)

    if option_type == "call":
        price = S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
    elif option_type == "put":
        price = K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    return price


def bs_delta(S, K, T, r, sigma, option_type, q=0):
    """
    Computes Black-Scholes delta for a EU option (Garman-Kohlhagen).

    Parameters
    ----------
    S : float
        Spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility
    option_type : str
        "call" or "put" for call and put respectively
    q : float, optional
        Continuous dividend yield. Default 0.

    Returns
    -------
    float: delta
    """
    if T <= 0:
        if option_type == "call":
            return np.where(S > K, 1.0, 0.0)
        elif option_type == "put":
            return np.where(S < K, -1.0, 0.0)
        else:
            raise ValueError(
                f"option_type must be 'call' or 'put', got '{option_type}'"
            )

    d1, _ = _bs_d1_d2(S, K, T, r, sigma, q)
    disc_q = np.exp(-q * T)

    if option_type == "call":
        delta = disc_q * norm.cdf(d1)
    elif option_type == "put":
        delta = disc_q * (norm.cdf(d1) - 1)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    return delta


def bs_vega(S, K, T, r, sigma, q=0):
    """
    Computes Black-Scholes vega for a EU option (Garman-Kohlhagen).

    Parameters
    ----------
    S : float or np.ndarray
        Spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility
    q : float, optional
        Continuous dividend yield. Default 0.

    Returns
    -------
    float or np.ndarray
        Vega
    """
    if T <= 0:
        return np.zeros_like(np.asarray(S, dtype=float))

    d1, _ = _bs_d1_d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def bs_price_and_delta(S, K, T, r, sigma, option_type, q=0):
    """
    Jointly computes Black-Scholes price and delta for a EU option (Garman-Kohlhagen).

    More efficient than calling bs_price and bs_delta separately because d1, d2
    and the norm.cdf evaluations are shared.

    Parameters
    ----------
    S : float or np.ndarray
        Spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility
    option_type : str
        "call" or "put"
    q : float, optional
        Continuous dividend yield. Default 0.

    Returns
    -------
    price : float or np.ndarray
    delta : float or np.ndarray
    """
    if T <= 0:
        if option_type == "call":
            return np.maximum(S - K, 0.0), np.where(S > K, 1.0, 0.0)
        elif option_type == "put":
            return np.maximum(K - S, 0.0), np.where(S < K, -1.0, 0.0)
        else:
            raise ValueError(
                f"option_type must be 'call' or 'put', got '{option_type}'"
            )

    d1, d2 = _bs_d1_d2(S, K, T, r, sigma, q)
    disc_q = np.exp(-q * T)
    disc_r = K * np.exp(-r * T)

    if option_type == "call":
        cdf_d1 = norm.cdf(d1)
        price = S * disc_q * cdf_d1 - disc_r * norm.cdf(d2)
        delta = disc_q * cdf_d1
    elif option_type == "put":
        cdf_neg_d1 = norm.cdf(-d1)
        price = disc_r * norm.cdf(-d2) - S * disc_q * cdf_neg_d1
        delta = -disc_q * cdf_neg_d1
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    return price, delta


if __name__ == "__main__":
    from src.utils.market_data import load_data_test_calibration

    df = load_data_test_calibration()
    option = df.iloc[[0]]
    bs_price(
        S=option["S"].iloc[0],
        K=option["K"].iloc[0],
        T=option["T"].iloc[0],
        r=option["r"].iloc[0],
        sigma=option["sigma"].iloc[0],
        option_type=option["option_type"].iloc[0],
        q=0.0,
    )
    bs_delta(
        S=option["S"].iloc[0],
        K=option["K"].iloc[0],
        T=option["T"].iloc[0],
        r=option["r"].iloc[0],
        sigma=option["sigma"].iloc[0],
        option_type=option["option_type"].iloc[0],
        q=0.0,
    )

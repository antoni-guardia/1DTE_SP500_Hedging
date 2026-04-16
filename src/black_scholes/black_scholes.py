from src.utils.market_data import load_data_test_calibration
import numpy as np
from scipy.stats import norm


def _bs_d1_d2(S, K, T, r, sigma):
    """
    Computes Black-Scholes d1 and d2 for a EU option.

    Parameters
    ----------
    S : float or np.array
        Spot price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility

    Returns
    -------
        tuple: (d1, d2)
    """

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    return d1, d2


def bs_price(S, K, T, r, sigma, option_type):
    """
    Computes Black-Scholes price for a EU option.

    Parameters
    ----------
    S : float or np.array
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

    d1, d2 = _bs_d1_d2(S, K, T, r, sigma)

    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    return price


def bs_delta(S, K, T, r, sigma, option_type):
    """
    Computes Black-Scholes delta for a EU option.

    Parameters
    ----------
    S : float or np.array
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

    d1, _ = _bs_d1_d2(S, K, T, r, sigma)

    if option_type == "call":
        delta = norm.cdf(d1)
    elif option_type == "put":
        delta = norm.cdf(d1) - 1
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    return delta


if __name__ == "__main__":
    df = load_data_test_calibration()
    option = df.iloc[[0]]
    bs_price(
        S=option["S"].iloc[0],
        K=option["K"].iloc[0],
        T=option["T"].iloc[0],
        r=option["r"].iloc[0],
        sigma=option["sigma"].iloc[0],
        option_type=option["option_type"].iloc[0],
    )
    bs_delta(
        S=option["S"].iloc[0],
        K=option["K"].iloc[0],
        T=option["T"].iloc[0],
        r=option["r"].iloc[0],
        sigma=option["sigma"].iloc[0],
        option_type=option["option_type"].iloc[0],
    )

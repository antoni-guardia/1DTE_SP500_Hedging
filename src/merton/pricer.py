import numpy as np
from scipy.stats import poisson
from src.black_scholes.pricer import bs_price, bs_delta, bs_price_and_delta
from src.global_variables import MERTON_N_SUM


def _jd_sum_params(T, r, sigma, lambda_j, mu_j, delta_j, N=MERTON_N_SUM):
    """
    Vectorised per-term parameters for the Merton JD infinite sum, truncated at N.

    Parameters
    ----------
    T : float
        Time to maturity (in years, must be > 0)
    r : float
        Risk-free rate
    sigma : float
        Diffusion volatility
    lambda_j : float
        Jump intensity
    mu_j : float
        Mean relative jump size
    delta_j : float
        Jump volatility
    N : int
        Truncation order

    Returns
    -------
    r_n : ndarray, shape (N+1,)
        Adjusted risk-free rate for each term
    sigma_n : ndarray, shape (N+1,)
        Adjusted volatility for each term
    w_n : ndarray, shape (N+1,)
        Poisson weights (sum ≈ 1 for large enough N)
    """
    n = np.arange(N + 1, dtype=float)
    lambda_tilde = lambda_j * (1.0 + mu_j)

    # q does not enter r_n: it is absorbed into the Garman-Kohlhagen BS call
    r_n = r - lambda_j * mu_j + (n * np.log1p(mu_j)) / T
    sigma_n = np.sqrt(sigma**2 + (n * delta_j**2) / T)
    w_n = poisson.pmf(n, lambda_tilde * T)

    return r_n, sigma_n, w_n


def jd_pricer(
    S, K, T, r, sigma, option_type, lambda_j, mu_j, delta_j, q=0, N=MERTON_N_SUM
):
    """
    Computes Merton jump-diffusion price for a European option.

    Parameters
    ----------
    S : float or np.ndarray
        Spot price(s)
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Diffusion volatility
    option_type : str
        "call" or "put"
    lambda_j : float
        Jump intensity
    mu_j : float
        Mean relative jump size
    delta_j : float
        Jump volatility
    q : float, optional
        Continuous dividend yield. Default 0.
    N : int
        Truncation order for the Poisson sum (default 20)

    Returns
    -------
    float or np.ndarray
        Option price(s), same shape as S
    """
    if T <= 0:
        return bs_price(S, K, 0.0, r, sigma, option_type, q)

    r_n, sigma_n, w_n = _jd_sum_params(T, r, sigma, lambda_j, mu_j, delta_j, N)

    scalar = np.ndim(S) == 0
    S_arr = np.atleast_1d(np.asarray(S, dtype=float))

    # S_arr[:, None]: (M, 1)  ×  r_n/sigma_n[None, :]: (1, N+1)  →  (M, N+1)
    prices = bs_price(
        S_arr[:, None], K, T, r_n[None, :], sigma_n[None, :], option_type, q
    )
    result = prices @ w_n

    return float(result[0]) if scalar else result


def jd_delta(
    S, K, T, r, sigma, option_type, lambda_j, mu_j, delta_j, q=0, N=MERTON_N_SUM
):
    """
    Computes Merton jump-diffusion delta for a European option.

    Parameters
    ----------
    S : float or np.ndarray
        Spot price(s)
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Diffusion volatility
    option_type : str
        "call" or "put"
    lambda_j : float
        Jump intensity
    mu_j : float
        Mean relative jump size
    delta_j : float
        Jump volatility
    q : float, optional
        Continuous dividend yield. Default 0.
    N : int
        Truncation order for the Poisson sum (default 20)

    Returns
    -------
    float or np.ndarray
        Option delta(s), same shape as S
    """
    if T <= 0:
        return bs_delta(S, K, 0.0, r, sigma, option_type, q)

    r_n, sigma_n, w_n = _jd_sum_params(T, r, sigma, lambda_j, mu_j, delta_j, N)

    scalar = np.ndim(S) == 0
    S_arr = np.atleast_1d(np.asarray(S, dtype=float))

    deltas = bs_delta(
        S_arr[:, None], K, T, r_n[None, :], sigma_n[None, :], option_type, q
    )
    result = deltas @ w_n

    return float(result[0]) if scalar else result


def jd_price_and_delta(
    S, K, T, r, sigma, option_type, lambda_j, mu_j, delta_j, q=0, N=MERTON_N_SUM
):
    """
    Jointly computes Merton jump-diffusion price and delta for a European option.

    More efficient than calling jd_pricer and jd_delta separately because the
    shared intermediate quantities (r_n, sigma_n, w_n) are only computed once.

    Parameters
    ----------
    S : float or np.ndarray
        Spot price(s)
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Diffusion volatility
    option_type : str
        "call" or "put"
    lambda_j : float
        Jump intensity
    mu_j : float
        Mean relative jump size
    delta_j : float
        Jump volatility
    q : float, optional
        Continuous dividend yield. Default 0.
    N : int
        Truncation order for the Poisson sum (default 20)

    Returns
    -------
    price : float or np.ndarray
    delta : float or np.ndarray
    """
    if T <= 0:
        return bs_price_and_delta(S, K, 0.0, r, sigma, option_type, q)

    r_n, sigma_n, w_n = _jd_sum_params(T, r, sigma, lambda_j, mu_j, delta_j, N)

    scalar = np.ndim(S) == 0
    S_arr = np.atleast_1d(np.asarray(S, dtype=float))

    S2d = S_arr[:, None]  # (M, 1)
    r_n2d = r_n[None, :]  # (1, N+1)
    sigma_n2d = sigma_n[None, :]  # (1, N+1)

    bs_prices, bs_deltas = bs_price_and_delta(
        S2d, K, T, r_n2d, sigma_n2d, option_type, q
    )
    price = bs_prices @ w_n
    delta = bs_deltas @ w_n

    if scalar:
        return float(price[0]), float(delta[0])
    return price, delta

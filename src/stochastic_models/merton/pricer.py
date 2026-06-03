import numpy as np
from scipy.stats import poisson

from src.stochastic_models.black_scholes.pricer import (
    bs_price,
    bs_price_and_delta,
)
from src.global_variables import MERTON_N_SUM


def _jd_sum_params(T, r, sigma, lambda_j, mu_j, delta_j, N=MERTON_N_SUM):
    """
    Per-term effective rate, volatility, and Poisson weights for the jump-diffusion sum.

    Parameters
    ----------
    T : float
        Time to maturity (in years).
    r : float
        Risk-free rate.
    sigma : float
        Diffusion volatility.
    lambda_j : float
        Jump intensity (jumps per year).
    mu_j : float
        Mean relative jump size.
    delta_j : float
        Jump size volatility.
    N : int, optional
        Number of terms in the Poisson sum. Default MERTON_N_SUM.

    Returns
    -------
    r_n : np.ndarray
        Effective risk-free rate for each term.
    sigma_n : np.ndarray
        Effective volatility for each term.
    w_n : np.ndarray
        Poisson probability weights.
    """
    n = np.arange(N + 1, dtype=float)

    lambda_tilde = lambda_j * (1.0 + mu_j)

    r_n = r - lambda_j * mu_j + (n * np.log1p(mu_j)) / T
    sigma_n = np.sqrt(sigma**2 + (n * delta_j**2) / T)

    w_n = poisson.pmf(n, lambda_tilde * T)

    return r_n, sigma_n, w_n


def _jd_core(
    F,
    K,
    T,
    r,
    sigma,
    option_type,
    lambda_j,
    mu_j,
    delta_j,
    N=MERTON_N_SUM,
):
    """
    Vectorized core pricing engine for Merton jump-diffusion (price only).

    Parameters
    ----------
    F : float or np.ndarray
        Forward price  F = S · exp(r · T)  (q = 0 in this model).
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    r : float
        Risk-free rate.
    sigma : float
        Diffusion volatility.
    option_type : str
        "call" or "put".
    lambda_j, mu_j, delta_j : float
        Jump parameters.
    N : int, optional
        Number of Poisson sum terms.

    Returns
    -------
    np.ndarray
        Model prices aligned with F.
    """
    if T <= 0:
        return np.atleast_1d(
            np.asarray(bs_price(F, K, 0.0, r, sigma, option_type), dtype=float)
        )

    r_n, sigma_n, w_n = _jd_sum_params(T, r, sigma, lambda_j, mu_j, delta_j, N)

    F_arr = np.atleast_1d(np.asarray(F, dtype=float))

    # F_n = F · exp((r_n − r) · T): the per-term adjusted forward
    F_n_adjust = np.exp((r_n - r) * T)  # shape (N+1,)

    prices = bs_price(
        F_arr[:, None] * F_n_adjust[None, :],
        K,
        T,
        r_n[None, :],
        sigma_n[None, :],
        option_type,
    )

    return prices @ w_n


def _jd_core_dual(
    F,
    K,
    T,
    r,
    sigma,
    option_type,
    lambda_j,
    mu_j,
    delta_j,
    N=MERTON_N_SUM,
):
    """
    Vectorized core pricing engine for Merton jump-diffusion (price and spot delta).

    Returns
    -------
    price : np.ndarray
    delta : np.ndarray
        Spot delta ∂C/∂S.
    """
    if T <= 0:
        p, d = bs_price_and_delta(F, K, 0.0, r, sigma, option_type)
        return np.atleast_1d(np.asarray(p, dtype=float)), np.atleast_1d(
            np.asarray(d, dtype=float)
        )

    r_n, sigma_n, w_n = _jd_sum_params(T, r, sigma, lambda_j, mu_j, delta_j, N)

    F_arr = np.atleast_1d(np.asarray(F, dtype=float))
    F_n_adjust = np.exp((r_n - r) * T)  # shape (N+1,)
    F_n_2d = F_arr[:, None] * F_n_adjust[None, :]  # shape (M, N+1)

    # bs_price_and_delta returns spot delta N(d1_n) for each term; since
    # F_n = S · e^{r_n T}, ∂C_Merton/∂S = Σ w_n · N(d1_n) directly.
    bs_prices, bs_spot_deltas = bs_price_and_delta(
        F_n_2d,
        K,
        T,
        r_n[None, :],
        sigma_n[None, :],
        option_type,
    )

    price = bs_prices @ w_n
    delta = bs_spot_deltas @ w_n

    return price, delta


def jd_pricer(
    F,
    K,
    T,
    r,
    sigma,
    option_type,
    lambda_j,
    mu_j,
    delta_j,
    N=MERTON_N_SUM,
):
    """
    Merton JD price for a European option.

    Parameters
    ----------
    F : float or np.ndarray
        Forward price  F = S · exp(r · T).
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    r : float
        Risk-free rate.
    sigma : float
        Diffusion volatility.
    option_type : str
        "call" or "put".
    lambda_j : float
        Jump intensity (jumps per year).
    mu_j : float
        Mean relative jump size.
    delta_j : float
        Jump size volatility.
    N : int, optional
        Number of Poisson sum terms. Default MERTON_N_SUM.

    Returns
    -------
    float or np.ndarray
        Option price.
    """
    result = _jd_core(F, K, T, r, sigma, option_type, lambda_j, mu_j, delta_j, N)

    if np.ndim(F) == 0:
        return float(result[0])
    return result


def jd_delta(
    F,
    K,
    T,
    r,
    sigma,
    option_type,
    lambda_j,
    mu_j,
    delta_j,
    N=MERTON_N_SUM,
):
    """
    Merton JD spot delta  ∂C/∂S.

    Parameters
    ----------
    F : float or np.ndarray
        Forward price  F = S · e^{r T}.
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    r : float
        Risk-free rate.
    sigma : float
        Diffusion volatility.
    option_type : str
        "call" or "put".
    lambda_j, mu_j, delta_j : float
        Jump parameters.
    N : int, optional
        Number of Poisson sum terms.

    Returns
    -------
    float or np.ndarray
        Spot delta ∂C/∂S.
    """
    _, delta = _jd_core_dual(
        F, K, T, r, sigma, option_type, lambda_j, mu_j, delta_j, N
    )

    if np.ndim(F) == 0:
        return float(delta[0])
    return delta


def jd_price_and_delta(
    F,
    K,
    T,
    r,
    sigma,
    option_type,
    lambda_j,
    mu_j,
    delta_j,
    N=MERTON_N_SUM,
):
    """
    Jointly computes Merton jump-diffusion price and spot delta ∂C/∂S.

    Parameters
    ----------
    F : float or np.ndarray
        Forward price  F = S · e^{r T}.
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    r : float
        Risk-free rate.
    sigma : float
        Diffusion volatility.
    option_type : str
        "call" or "put".
    lambda_j, mu_j, delta_j : float
        Jump parameters.
    N : int, optional
        Number of Poisson sum terms.

    Returns
    -------
    price : float or np.ndarray
    delta : float or np.ndarray
        Spot delta ∂C/∂S.
    """
    price, delta = _jd_core_dual(
        F, K, T, r, sigma, option_type, lambda_j, mu_j, delta_j, N
    )

    if np.ndim(F) == 0:
        return float(price[0]), float(delta[0])
    return price, delta


def jd_pricer_surface(groups, sigma, lambda_j, mu_j, delta_j):
    """
    Calibration-only batch pricer over precomputed surface groups.

    Parameters
    ----------
    groups : list of SurfaceGroup
        Precomputed surface groups from precompute_surface_groups.
    sigma : float
        Diffusion volatility.
    lambda_j, mu_j, delta_j : float
        Jump parameters.

    Returns
    -------
    np.ndarray
        Model prices aligned with dataset indices.
    """
    total_size = sum(len(g.idx) for g in groups)
    results = np.full(total_size, np.nan)

    for g in groups:
        F_arr = g.F_flat
        K_arr = g.K_flat

        if g.t_val <= 0:
            if g.option_type == "call":
                prices = np.maximum(F_arr - K_arr, 0.0)
            else:
                prices = np.maximum(K_arr - F_arr, 0.0)
        else:
            r_n, sigma_n, w_n = _jd_sum_params(
                g.t_val, g.r_val, sigma, lambda_j, mu_j, delta_j
            )
            # F_arr[:, None] (M,1) * exp(...)[None,:] (1,N+1) → F_n (M, N+1)
            F_n = F_arr[:, None] * np.exp((r_n - g.r_val) * g.t_val)[None, :]
            prices_2d = bs_price(
                F_n,
                K_arr[:, None],
                g.t_val,
                r_n[None, :],
                sigma_n[None, :],
                g.option_type,
            )
            prices = prices_2d @ w_n  # shape (M,)

        for j, i in enumerate(g.idx):
            results[i] = prices[j]

    return results


def jd_pricer_surface_batch(groups, params_batch, N=MERTON_N_SUM):
    """
    Evaluate jd_pricer_surface for an entire population in one call.

    Parameters
    ----------
    groups : list of SurfaceGroup
    params_batch : (P, 4) array — [sigma, lambda_j, mu_j, delta_j] for P candidates
    N : int

    Returns
    -------
    (P, total_size) array of prices
    """
    P = params_batch.shape[0]
    sigma_arr = params_batch[:, 0]
    lambda_arr = params_batch[:, 1]
    mu_arr = params_batch[:, 2]
    delta_arr = params_batch[:, 3]

    total_size = sum(len(g.idx) for g in groups)
    results = np.full((P, total_size), np.nan)
    n = np.arange(N + 1, dtype=float)

    for g in groups:
        F_arr = g.F_flat
        K_arr = g.K_flat

        if g.t_val <= 0:
            if g.option_type == "call":
                payoff = np.maximum(F_arr - K_arr, 0.0)
            else:
                payoff = np.maximum(K_arr - F_arr, 0.0)
            results[:, g.idx] = np.broadcast_to(payoff[None, :], (P, len(K_arr)))
            continue

        r_n = (g.r_val - lambda_arr * mu_arr)[:, None] + (
            np.log1p(mu_arr)[:, None] * n[None, :] / g.t_val
        )
        sigma_n = np.sqrt(
            sigma_arr[:, None] ** 2 + delta_arr[:, None] ** 2 * n[None, :] / g.t_val
        )
        w_n = poisson.pmf(n[None, :], (lambda_arr * (1.0 + mu_arr) * g.t_val)[:, None])

        F_n = F_arr[None, :, None] * np.exp((r_n - g.r_val) * g.t_val)[:, None, :]

        # BS price
        prices_3d = bs_price(
            F_n,
            K_arr[None, :, None],
            g.t_val,
            r_n[:, None, :],
            sigma_n[:, None, :],
            g.option_type,
        )
        results[:, g.idx] = np.einsum("pmk,pk->pm", prices_3d, w_n)

    return results

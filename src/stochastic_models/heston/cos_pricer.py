import numpy as np
from src.stochastic_models.heston.characterisitc_function import sv_cf
from src.global_variables import HESTON_N_SUM, HESTON_L


def sv_cumulant_1(kappa, theta, v0, T):
    kT = kappa * T
    om = -np.expm1(-kT)
    return om * (theta - v0) / (2.0 * kappa) - 0.5 * theta * T


def sv_cumulant_2(kappa, theta, sigma, v0, rho, T):
    kT = kappa * T
    e1 = np.exp(-kT)
    e2 = np.exp(-2.0 * kT)
    om = -np.expm1(-kT)

    t1 = sigma * T * kappa * e1 * (v0 - theta) * (8.0 * kappa * rho - 4.0 * sigma)
    t2 = kappa * rho * sigma * om * (16.0 * theta - 8.0 * v0)
    t3 = (
        2.0
        * theta
        * kappa
        * T
        * (-4.0 * kappa * rho * sigma + sigma**2 + 4.0 * kappa**2)
    )
    t4 = sigma**2 * ((theta - 2.0 * v0) * e2 + theta * (6.0 * e1 - 7.0) + 2.0 * v0)
    t5 = 8.0 * kappa**2 * (v0 - theta) * om

    return (t1 + t2 + t3 + t4 + t5) / (8.0 * kappa**3)


def _sv_interval(kappa, theta, sigma, v0, rho, T, L=HESTON_L):
    """
    COS truncation interval [a, b] for the Heston model in the forward measure.

    Parameters
    ----------
    kappa : float
        Mean reversion speed of the variance process.
    theta : float
        Long-term (steady-state) variance.
    sigma : float
        Volatility of variance (vol-of-vol).
    v0 : float
        Initial instantaneous variance.
    rho : float
        Correlation between the asset and variance Brownian motions.
    T : float
        Time to maturity in years.
    L : float, optional
        Interval half-width multiplier in units of sqrt(c_2). Default 12.

    Returns
    -------
    (a, b) : tuple of floats, truncation range in x = ln(F_T / F_0).

    Notes
    -----
    Under the forward measure the drift of log(S) is zero, so mu = 0.
    c_1, c_2 follow Fang (2010, PhD thesis), cross-checked against
    Oosterlee & Grzelak (2020).
    """
    # Forward measure: mu = 0
    c1 = sv_cumulant_1(kappa, theta, v0, T)
    c2 = sv_cumulant_2(kappa, theta, sigma, v0, rho, T)

    if c2 < 0.0:
        if c2 > -1e-12:
            c2 = 0.0
        else:
            raise ValueError(
                f"c_2 = {c2:.3e} < 0 — check parameters "
                f"(kappa={kappa}, theta={theta}, sigma={sigma}, v0={v0}, rho={rho}, T={T})."
            )

    half_width = L * np.sqrt(c2)
    return c1 - half_width, c1 + half_width


def _F_k(k, a, b, F, K, T, v0, kappa, theta, sigma, rho):
    """
    COS coefficient F_k: projection of the Heston CF onto the k-th cosine basis.

    Parameters
    ----------
    k : int
        Cosine series index.
    a, b : float
        Left/right truncation bounds (in log-moneyness space).
    F : float
        Forward price.
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    v0, kappa, theta, sigma, rho : float
        Heston parameters.

    Returns
    -------
    float
        Real part of the k-th CF coefficient.
    """
    return np.real(
        sv_cf((k * np.pi) / (b - a), F, K, T, v0, kappa, theta, sigma, rho)
        * np.exp(-1j * (k * a * np.pi) / (b - a))
    )


def _chi_k(k, c, d, a, b):
    """
    COS payoff integral chi_k: integral of e^x * cos(omega_k * (x - a)) over [c, d].
    """
    omega_k = (k * np.pi) / (b - a)
    return (1.0 / (1.0 + omega_k**2)) * (
        np.cos(omega_k * (d - a)) * np.exp(d)
        - np.cos(omega_k * (c - a)) * np.exp(c)
        + omega_k * np.sin(omega_k * (d - a)) * np.exp(d)
        - omega_k * np.sin(omega_k * (c - a)) * np.exp(c)
    )


def _psi_k(k, c, d, a, b):
    """
    COS payoff integral psi_k: integral of cos(omega_k * (x - a)) over [c, d].
    When k == 0 returns d - c exactly.
    """
    omega_k = (k * np.pi) / (b - a)

    if k == 0:
        return d - c

    return (np.sin(omega_k * (d - a)) - np.sin(omega_k * (c - a))) / omega_k


def _U_k(k, a, b, K, option_type):
    """
    COS payoff coefficient U_k for the truncation interval [a, b].
    """
    if option_type == "call":
        return K * (_chi_k(k, 0, b, a, b) - _psi_k(k, 0, b, a, b))
    elif option_type == "put":
        return K * (-_chi_k(k, a, 0, a, b) + _psi_k(k, a, 0, a, b))


def sv_pricer(F, K, r, T, v0, kappa, theta, sigma, rho, option_type, N=HESTON_N_SUM):
    """
    Heston stochastic-volatility price via the COS method.

    Parameters
    ----------
    F : float
        Forward price  F = S · exp((r - q) · T).
    K : float
        Strike price.
    r : float
        Risk-free rate (used for discounting only).
    T : float
        Time to maturity (in years).
    v0 : float
        Initial instantaneous variance.
    kappa : float
        Mean reversion speed.
    theta : float
        Long-term variance.
    sigma : float
        Volatility of variance (vol-of-vol).
    rho : float
        Correlation between asset and variance Brownian motions.
    option_type : str
        "call" or "put".
    N : int, optional
        Number of COS terms (default from HESTON_N_SUM).

    Returns
    -------
    float
        European option price under Heston.
    """
    a, b = _sv_interval(kappa, theta, sigma, v0, rho, T, L=HESTON_L)
    x0 = np.log(F / K)
    a += x0
    b += x0

    U_array = np.array(
        [_U_k(k, a, b, K, option_type) for k in range(N + 1)], dtype=float
    )
    F_array = np.array(
        [_F_k(k, a, b, F, K, T, v0, kappa, theta, sigma, rho) for k in range(N + 1)],
        dtype=float,
    )
    F_array[0] *= 0.5

    return np.exp(-r * T) * (2 / (b - a)) * (F_array @ U_array)


def sv_forward_delta(F, K, r, T, v0, kappa, theta, sigma, rho, N=HESTON_N_SUM):
    """
    Heston forward delta  ∂C/∂F  via the COS method.

    Parameters
    ----------
    F : float
        Forward price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    T : float
        Time to maturity (in years).
    v0, kappa, theta, sigma, rho : float
        Heston parameters.
    N : int, optional
        Number of COS terms.

    Returns
    -------
    float
        Forward delta of the call.
    """
    a, b = _sv_interval(kappa, theta, sigma, v0, rho, T, L=HESTON_L)
    x0 = np.log(F / K)
    a += x0
    b += x0

    k_arr = np.arange(N + 1)
    u = (k_arr * np.pi) / (b - a)

    U_array = np.array([_U_k(k, a, b, K, "call") for k in k_arr], dtype=float)
    phi = np.array(
        [sv_cf(ui, F, K, T, v0, kappa, theta, sigma, rho) for ui in u],
        dtype=complex,
    )

    # ∂φ/∂F = (iu / F) · φ
    dphi_dF = (phi * (1j * u)) / F
    exp_term = np.exp(-1j * u * a)

    dF_array = np.real(dphi_dF * exp_term)
    dF_array[0] *= 0.5

    return np.exp(-r * T) * (2 / (b - a)) * (dF_array @ U_array)


def sv_price_and_forward_delta(
    F, K, r, T, v0, kappa, theta, sigma, rho, option_type, N=HESTON_N_SUM, L=HESTON_L
):
    """
    Jointly computes Heston price and forward delta via the COS method.

    Parameters
    ----------
    F : float
        Forward price.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    T : float
        Time to maturity (in years).
    v0, kappa, theta, sigma, rho : float
        Heston parameters.
    option_type : str
        "call" or "put".
    N : int, optional
        Number of COS terms.
    L: float, optional
        interval length parameter

    Returns
    -------
    price : float
    forward_delta : float
    """
    a, b = _sv_interval(kappa, theta, sigma, v0, rho, T, L=L)
    x0 = np.log(F / K)
    a += x0
    b += x0

    k_arr = np.arange(N + 1)
    u = (k_arr * np.pi) / (b - a)

    U_array = np.array([_U_k(k, a, b, K, option_type) for k in k_arr], dtype=float)

    F_array = np.array(
        [_F_k(k, a, b, F, K, T, v0, kappa, theta, sigma, rho) for k in k_arr],
        dtype=float,
    )

    phi = np.array(
        [sv_cf(ui, F, K, T, v0, kappa, theta, sigma, rho) for ui in u],
        dtype=complex,
    )

    dphi_dF = (phi * (1j * u)) / F
    exp_term = np.exp(-1j * u * a)
    dF_array = np.real(dphi_dF * exp_term)

    F_array[0] *= 0.5
    dF_array[0] *= 0.5

    price = np.exp(-r * T) * (2 / (b - a)) * (F_array @ U_array)
    fwd_delta = np.exp(-r * T) * (2 / (b - a)) * (dF_array @ U_array)

    return price, fwd_delta


def sv_pricer_surface(groups, sigma, kappa, theta, rho, v0, N=HESTON_N_SUM):
    """
    Heston COS prices for a full volatility surface grouped by (T, option_type).

    Parameters
    ----------
    groups : list
        Each element has attributes: idx, F_flat, T_flat, K_flat, r_val, option_type.
    sigma, kappa, theta, rho, v0 : float
        Heston parameters.
    N : int, optional
        Number of COS terms.

    Returns
    -------
    results : ndarray of shape (total_size,)
        Prices indexed by the original positions in g.idx.
    """
    total_size = sum(len(g.idx) for g in groups)
    results = np.full(total_size, np.nan)
    for g in groups:
        F_arr = g.F_flat
        T_g = g.t_val
        K_arr = g.K_flat

        a, b = _sv_interval(kappa, theta, sigma, v0, rho, T_g, L=HESTON_L)
        x0 = np.log(F_arr / K_arr)
        a += x0
        b += x0

        # a, b are now arrays of shape (n_strikes,); b - a is scalar
        U_array = np.array(
            [_U_k(k, a, b, K_arr, g.option_type) for k in range(N + 1)], dtype=float
        )
        F_array = np.array(
            [
                _F_k(k, a, b, F_arr, K_arr, T_g, v0, kappa, theta, sigma, rho)
                for k in range(N + 1)
            ],
            dtype=float,
        )
        F_array[0] *= 0.5

        # sum over COS index k for each strike → shape (n_strikes,)
        prices = (
            np.exp(-g.r_val * T_g) * (2 / (b - a)) * (F_array * U_array).sum(axis=0)
        )

        for j, i in enumerate(g.idx):
            results[i] = prices[j]

    return results

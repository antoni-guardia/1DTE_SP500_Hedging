import numpy as np
from src.heston.characterisitc_function import sv_cf
from src.global_variables import HESTON_N_SUM, HESTON_L


def _sv_interval(kappa, theta, sigma, v0, rho, r, T, L=12.0, q=0):
    """
    COS truncation interval [a, b] for the Heston model:
      c_4 = 0,  half-width = L * sqrt(c_2),  centred at c_1.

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
    r : float
        Risk-free rate (continuously compounded).
    q : float
        Continuous dividend yield.
    T : float
        Time to maturity in years.
    L : float, optional
        Interval half-width multiplier in units of sqrt(c_2). Default 12.
        Larger values widen the truncation interval at the cost of more
        COS terms needed for the same accuracy. c_2 scales as v0*T at
        short maturities, so the interval naturally narrows with T,
        giving finer grid resolution where the density is most peaked.

    Returns
    -------
    (a, b) : tuple of floats, the truncation range in x = ln(S_T / S_0).

    Notes
    -----
    c_1, c_2 follow Fang (2010, PhD thesis). There are typos in the
    commonly-circulated c_2 formula across sources — this version has been
    cross-checked against Oosterlee & Grzelak (2020).
    """
    mu = r - q

    # Stable exponentials. expm1 avoids cancellation when kappa*T is small
    # (critical at 1DTE where kappa*T ~ 1e-3).
    kT = kappa * T
    e1 = np.exp(-kT)
    e2 = np.exp(-2.0 * kT)
    om = -np.expm1(-kT)

    # ----- c_1 : E[X_T] -----
    c1 = mu * T + om * (theta - v0) / (2.0 * kappa) - 0.5 * theta * T

    # ----- c_2 : Var[X_T] -----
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

    c2 = (t1 + t2 + t3 + t4 + t5) / (8.0 * kappa**3)

    # Roundoff guard: c_2 is mathematically > 0, but can hit -1e-16 degenerate parameters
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
    COS coefficient F_k: projection of the Heston characteristic function onto
    the k-th cosine basis function over [a, b].

    Parameters
    ----------
    k : int
        Cosine series index.
    a : float
        Left truncation bound (in log-moneyness space).
    b : float
        Right truncation bound (in log-moneyness space).
    F : float
        Forward price.
    K : float
        Strike price.
    T : float
        Time to maturity (in years).
    v0 : float
        Initial instantaneous variance.
    kappa : float
        Mean reversion speed of the variance process.
    theta : float
        Long-term (steady-state) variance.
    sigma : float
        Volatility of variance (vol-of-vol).
    rho : float
        Correlation between asset and variance Brownian motions.

    Returns
    -------
    float
        Real part of the k-th characteristic function coefficient.
    """
    return np.real(
        sv_cf((k * np.pi) / (b - a), F, K, T, v0, kappa, theta, sigma, rho)
        * np.exp(-1j * (k * a * np.pi) / (b - a))
    )


def _chi_k(k, c, d, a, b):
    """
    COS payoff integral chi_k: integral of e^x * cos(omega_k * (x - a)) over [c, d].

    Parameters
    ----------
    k : int
        Cosine series index.
    c : float
        Lower integration bound (clipped payoff region).
    d : float
        Upper integration bound (clipped payoff region).
    a : float
        Left truncation bound.
    b : float
        Right truncation bound.

    Returns
    -------
    float
        Value of the chi_k integral.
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

    Parameters
    ----------
    k : int
        Cosine series index. When k == 0 returns d - c exactly.
    c : float
        Lower integration bound (clipped payoff region).
    d : float
        Upper integration bound (clipped payoff region).
    a : float
        Left truncation bound.
    b : float
        Right truncation bound.

    Returns
    -------
    float
        Value of the psi_k integral.
    """
    omega_k = (k * np.pi) / (b - a)

    if k == 0:
        return d - c

    return (np.sin(omega_k * (d - a)) - np.sin(omega_k * (c - a))) / omega_k


def _U_k(k, a, b, K, option_type):
    """
    COS payoff coefficient U_k: cosine-series coefficient of the discounted payoff
    function (call or put) over the truncation interval [a, b].

    Parameters
    ----------
    k : int
        Cosine series index.
    a : float
        Left truncation bound (in log-moneyness space).
    b : float
        Right truncation bound (in log-moneyness space).
    K : float
        Strike price.
    option_type : str
        "call" or "put".

    Returns
    -------
    float
        k-th payoff coefficient.
    """
    if option_type == "call":
        return K * (_chi_k(k, 0, b, a, b) - _psi_k(k, 0, b, a, b))
    elif option_type == "put":
        return K * (-_chi_k(k, a, 0, a, b) + _psi_k(k, a, 0, a, b))


def sv_pricer(
    F, S, K, r, q, T, v0, kappa, theta, sigma, rho, option_type, N=HESTON_N_SUM
):
    """
    Computes Heston stochastic-volatility price for a European option via the COS method.

    Parameters
    ----------
    F : float
        Forward price.
    S : float
        Spot price.
    K : float
        Strike price.
    r : float
        Risk-free rate (continuously compounded).
    q : float
        Continuous dividend yield.
    T : float
        Time to maturity (in years).
    v0 : float
        Initial instantaneous variance.
    kappa : float
        Mean reversion speed of the variance process.
    theta : float
        Long-term (steady-state) variance.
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
        European option price under the Heston model.
    """
    a, b = _sv_interval(kappa, theta, sigma, v0, rho, r, T, L=HESTON_L, q=q)
    a += np.log(S / K)
    b += np.log(S / K)

    U_array = np.array(
        [_U_k(k, a, b, K, option_type) for k in range(N + 1)], dtype=float
    )
    F_array = np.array(
        [_F_k(k, a, b, F, K, T, v0, kappa, theta, sigma, rho) for k in range(N + 1)],
        dtype=float,
    )
    F_array[0] *= 0.5

    return np.exp(-r * T) * (2 / (b - a)) * (F_array @ U_array)


def sv_delta(F, S, K, r, q, T, v0, kappa, theta, sigma, rho, N=HESTON_N_SUM):
    a, b = _sv_interval(kappa, theta, sigma, v0, rho, r, T, L=HESTON_L, q=q)
    x0 = np.log(S / K)
    a += x0
    b += x0

    k_arr = np.arange(N + 1)
    u = (k_arr * np.pi) / (b - a)

    U_array = np.array([_U_k(k, a, b, K, "call") for k in k_arr], dtype=float)
    phi = np.array(
        [sv_cf(ui, F, K, T, v0, kappa, theta, sigma, rho) for ui in u],
        dtype=complex,
    )

    dphi_dS = (phi * (1j * u)) / S
    exp_term = np.exp(-1j * u * a)

    dF_array = np.real(dphi_dS * exp_term)

    dF_array[0] *= 0.5

    return np.exp(-r * T) * (2 / (b - a)) * (dF_array @ U_array)


def sv_price_and_delta(
    F, S, K, r, q, T, v0, kappa, theta, sigma, rho, option_type, N=HESTON_N_SUM
):
    a, b = _sv_interval(kappa, theta, sigma, v0, rho, r, T, L=HESTON_L, q=q)
    x0 = np.log(S / K)
    a += x0
    b += x0

    k_arr = np.arange(N + 1)
    u = (k_arr * np.pi) / (b - a)

    # --- payoff ---
    U_array = np.array([_U_k(k, a, b, K, option_type) for k in k_arr], dtype=float)

    # --- price (SAFE: reuse your working implementation) ---
    F_array = np.array(
        [_F_k(k, a, b, F, K, T, v0, kappa, theta, sigma, rho) for k in k_arr],
        dtype=float,
    )

    # --- delta (manual differentiation) ---
    phi = np.array(
        [sv_cf(ui, F, K, T, v0, kappa, theta, sigma, rho) for ui in u],
        dtype=complex,
    )

    dphi_dS = (phi * (1j * u)) / S
    exp_term = np.exp(-1j * u * a)

    dF_array = np.real(dphi_dS * exp_term)

    # --- k=0 correction ---
    F_array[0] *= 0.5
    dF_array[0] *= 0.5

    price = np.exp(-r * T) * (2 / (b - a)) * (F_array @ U_array)
    delta = np.exp(-r * T) * (2 / (b - a)) * (dF_array @ U_array)

    return price, delta

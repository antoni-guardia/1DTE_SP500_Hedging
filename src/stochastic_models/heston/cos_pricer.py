import numpy as np
from src.stochastic_models.heston.characteristic_function import sv_cf
from src.global_variables import HESTON_N_SUM, HESTON_L
import numba as _nb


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
    """
    # Forward measure: mu = 0
    c1 = sv_cumulant_1(kappa, theta, v0, T)
    c2 = sv_cumulant_2(kappa, theta, sigma, v0, rho, T)

    if c2 < 1e-12:
        raise ValueError(
            f"c_2 = {c2:.3e} ≤ 0 — degenerate interval "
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
    COS payoff integral chi_k.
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
    COS payoff integral psi_k.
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


@_nb.njit(cache=True)
def _cos_prices_nb(
    F_arr,
    K_arr,
    a_base,
    b_base,
    sigma,
    kappa,
    theta,
    rho,
    v0,
    r_val,
    T_g,
    N,
    is_call,
):
    """
    Fused Heston COS pricer for one maturity group.

    Replaces the numpy (N+1, n_strikes) intermediate matrices with a k-outer
    j-inner loop, keeping the hot per-strike arrays (n_strikes * 4 floats) in
    L1/L2 cache throughout.

    F_coef[k] = Re(CF(omega_k) * exp(-i*omega_k*a_base))
    where CF is evaluated with F=K so the A-term vanishes (log(F/K)=0).
    """
    width = b_base - a_base
    inv_pi_w = np.pi / width
    n = len(F_arr)
    prices = np.zeros(n)
    sig2 = sigma * sigma
    discount = np.exp(-r_val * T_g) * (2.0 / width)

    x0 = np.empty(n)
    a_arr = np.empty(n)
    exp_end = np.empty(n)
    for j in range(n):
        x0[j] = np.log(F_arr[j] / K_arr[j])
        a_arr[j] = a_base + x0[j]
        if is_call:
            exp_end[j] = np.exp(b_base + x0[j])
        else:
            exp_end[j] = np.exp(a_arr[j])

    for j in range(n):
        if is_call:
            b_j = b_base + x0[j]
            prices[j] += 0.5 * K_arr[j] * (exp_end[j] - 1.0 - b_j)
        else:
            prices[j] += 0.5 * K_arr[j] * (exp_end[j] - 1.0 - a_arr[j])

    for k in range(1, N + 1):
        omega_k = k * inv_pi_w

        iu = 1j * omega_k
        b_cf = kappa - rho * sigma * iu
        d = np.sqrt(b_cf * b_cf + sig2 * (omega_k * omega_k + iu))
        bmd = b_cf - d
        g = bmd / (b_cf + d)
        edt = np.exp(-d * T_g)
        gedt = g * edt
        lt = np.log(1.0 - gedt) - np.log(1.0 - g)
        B = (kappa * theta / sig2) * (bmd * T_g - 2.0 * lt)
        C = (bmd / sig2) * ((1.0 - edt) / (1.0 - gedt)) * v0
        phi = np.exp(B + C)

        ang = omega_k * a_base
        f_k = phi.real * np.cos(ang) + phi.imag * np.sin(ang)

        omega2_inv = 1.0 / (1.0 + omega_k * omega_k)
        sgn_k = 1.0 if (k % 2 == 0) else -1.0  # (-1)^k
        inv_omega = 1.0 / omega_k

        for j in range(n):
            wa = omega_k * a_arr[j]
            cos_wa = np.cos(wa)
            sin_wa = np.sin(wa)
            if is_call:
                chi_k = omega2_inv * (sgn_k * exp_end[j] - cos_wa + omega_k * sin_wa)
                psi_k = sin_wa * inv_omega
                prices[j] += f_k * K_arr[j] * (chi_k - psi_k)
            else:
                chi_k = omega2_inv * (cos_wa - exp_end[j] - omega_k * sin_wa)
                psi_k = -sin_wa * inv_omega
                prices[j] += f_k * K_arr[j] * (psi_k - chi_k)

    for j in range(n):
        prices[j] *= discount

    return prices


def sv_pricer_surface(groups, sigma, kappa, theta, rho, v0, N=HESTON_N_SUM):
    """
    Heston COS prices for a full volatility surface grouped by (T, option_type).

    Parameters
    ----------
    groups : list
        Each element has attributes: idx, F_flat, K_flat, r_val, t_val, option_type.
    sigma, kappa, theta, rho, v0 : float
        Heston parameters.
    N : int, optional
        Number of COS terms.

    Returns
    -------
    results : ndarray of shape (total_size,)
        Prices indexed by the original positions in g.idx.

    Notes
    -----
    Vectorized over both COS index k and strikes within each maturity group.

    Two key facts enable full vectorization:
      1. b - a = 2·L·sqrt(c_2) is independent of strike, so omega_k = k·π/(b-a)
         is the same for every strike in a group.
      2. The log(F/K) term in the CF's A-coefficient cancels exactly with the
         exp(-i·omega_k·a) phase factor (where a = a_base + log(F/K)), so the
         COS coefficient F_k does not depend on the individual strike.  The CF
         is therefore evaluated once per group via a single vectorized call over
         all N+1 frequencies.

    Payoff integrals chi_k and psi_k exploit sin(k·π) = 0 and cos(k·π) = (-1)^k
    to avoid trigonometric evaluations at the fixed endpoint.
    """
    total_size = sum(len(g.idx) for g in groups)
    results = np.full(total_size, np.nan)

    for g in groups:
        try:
            a_base, b_base = _sv_interval(kappa, theta, sigma, v0, rho, g.t_val)
        except ValueError:
            continue
        results[g.idx] = _cos_prices_nb(
            g.F_flat,
            g.K_flat,
            a_base,
            b_base,
            sigma,
            kappa,
            theta,
            rho,
            v0,
            g.r_val,
            g.t_val,
            N,
            g.option_type == "call",
        )
    return results

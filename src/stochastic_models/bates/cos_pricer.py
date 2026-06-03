import numpy as np
import numba as _nb


@_nb.njit(cache=True)
def _svj_cos_prices_nb(
    F_arr,
    K_arr,
    a_base,
    b_base,
    sigma,
    kappa,
    theta,
    rho,
    v0,
    lambda_j,
    mu_j,
    delta_j,
    r_val,
    T_g,
    N,
    is_call,
):
    """
    Fused Bates (SVJ) COS pricer for one maturity group.

    Identical loop structure to Heston's _cos_prices_nb; the only difference
    is that the CF at each frequency k is phi = jd * sv where jd is the Merton
    jump CF and sv is the Little-Heston-Trap SV CF, both evaluated without the
    A = i·u·ln(F/K) term (which is strike-specific and handled via the payoff
    coefficients instead).

    Parameters
    ----------
    F_arr, K_arr : 1-D arrays
        Forwards and strikes for every option in the group.
    a_base, b_base : float
        COS truncation bounds computed at x=0 (F=K), shifted per-strike inside.
    sigma, kappa, theta, rho, v0 : float
        Heston SV parameters.
    lambda_j, mu_j, delta_j : float
        Merton jump parameters.
    r_val, T_g : float
        Risk-free rate and time to expiry for this group.
    N : int
        Number of COS terms (k = 1 … N; k=0 handled separately).
    is_call : bool
        True for calls, False for puts.

    Returns
    -------
    prices : 1-D array, same length as F_arr.
    """
    width = b_base - a_base
    inv_pi_w = np.pi / width
    n = len(F_arr)
    prices = np.zeros(n)
    sig2 = sigma * sigma
    discount = np.exp(-r_val * T_g) * (2.0 / width)
    delta2 = delta_j * delta_j
    mu_bar = np.exp(mu_j + 0.5 * delta2) - 1.0

    # Per-strike: log-moneyness shift, shifted truncation left bound, payoff end-point.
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

    # k=0: phi(0)=1, U_0 = K·(exp(b_j)−1−b_j) call / K·(exp(a_j)−1−a_j) put.
    for j in range(n):
        if is_call:
            b_j = b_base + x0[j]
            prices[j] += 0.5 * K_arr[j] * (exp_end[j] - 1.0 - b_j)
        else:
            prices[j] += 0.5 * K_arr[j] * (exp_end[j] - 1.0 - a_arr[j])

    for k in range(1, N + 1):
        omega_k = k * inv_pi_w
        iu = 1j * omega_k

        # ---- Merton JD CF (no A term) ------------------------------------
        # jd = exp(lambda_j·T·(exp(i·u·mu_j − ½·delta_j²·u²) − 1) − i·u·lambda_j·mu_bar·T)
        jd = np.exp(
            lambda_j * T_g * (
                np.exp(iu * mu_j - 0.5 * delta2 * omega_k * omega_k) - 1.0
            )
            - iu * lambda_j * mu_bar * T_g
        )

        # ---- Heston SV CF (Little Heston Trap, no A term) ----------------
        b_cf = kappa - rho * sigma * iu
        d = np.sqrt(b_cf * b_cf + sig2 * (omega_k * omega_k + iu))
        bmd = b_cf - d
        g = bmd / (b_cf + d)
        edt = np.exp(-d * T_g)
        gedt = g * edt
        lt = np.log(1.0 - gedt) - np.log(1.0 - g)
        B = (kappa * theta / sig2) * (bmd * T_g - 2.0 * lt)
        C = (bmd / sig2) * ((1.0 - edt) / (1.0 - gedt)) * v0
        sv = np.exp(B + C)

        phi = jd * sv

        ang = omega_k * a_base
        f_k = phi.real * np.cos(ang) + phi.imag * np.sin(ang)

        omega2_inv = 1.0 / (1.0 + omega_k * omega_k)
        sgn_k = 1.0 if (k % 2 == 0) else -1.0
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

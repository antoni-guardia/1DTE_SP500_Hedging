import numpy as np


def sv_interval(kappa, theta, sigma, v0, rho, r, T, L=12.0, q=0):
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

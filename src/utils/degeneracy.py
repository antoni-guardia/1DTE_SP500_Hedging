"""
Degeneracy detectors for Merton and Bates calibrations.

A calibration is degenerate when the optimizer has collapsed into a basin
where the jump block produces near-zero impact (lambda->lower bound with extreme
shape parameters, or lambda->upper bound with near-zero jump size).  These basins
produce artificially low RMSE for the current day but contaminate warm-starts
for subsequent days.
"""


def _near_lower(value, lo, hi, eps):
    return (value - lo) < eps * (hi - lo)


def _near_upper(value, lo, hi, eps):
    return (hi - value) < eps * (hi - lo)


def _near_bound(value, lo, hi, eps):
    return _near_lower(value, lo, hi, eps) or _near_upper(value, lo, hi, eps)


def merton_is_degenerate(params, bounds, eps=0.02):
    """
    True when Merton calibration has collapsed to a degenerate basin.

    Fires when lambda is near its lower bound AND either mu_J or delta_J is near
    either of its bounds (jump block is near-zero impact).

    Parameters
    ----------
    params : dict
        Keys: sigma, lambda_j, mu_j, delta_j.
    bounds : list of (lo, hi)
        In order [sigma, lambda_j, mu_j, delta_j] (i.e. MERTON_BOUNDS).
    eps : float
        Fraction of range used as "near bound" tolerance (default 2%).
    """
    lam_lo, lam_hi = bounds[1]
    mu_lo,  mu_hi  = bounds[2]
    dlt_lo, dlt_hi = bounds[3]

    lam_at_lower = _near_lower(params["lambda_j"], lam_lo, lam_hi, eps)
    mu_at_bound  = _near_bound(params["mu_j"],    mu_lo,  mu_hi,  eps)
    dlt_at_bound = _near_bound(params["delta_j"], dlt_lo, dlt_hi, eps)

    return lam_at_lower and (mu_at_bound or dlt_at_bound)


def bates_is_degenerate(params, bounds, eps=0.02):
    """
    True when Bates calibration has collapsed to a degenerate jump basin.

    Case 1 (lower-bound lambda):
        lambda near lower bound AND (mu_J or delta_J near any bound).

    Case 2 (upper-bound lambda):
        lambda near upper bound AND (delta_J near lower bound OR |mu_J| < 0.01).

    Parameters
    ----------
    params : dict
        Keys: v0, kappa, theta, sigma, rho, lambda_j, mu_j, delta_j.
    bounds : list of (lo, hi)
        In order matching BATES_BOUNDS.
    eps : float
        Fraction of range used as "near bound" tolerance (default 2%).
    """
    lam_lo, lam_hi = bounds[5]
    mu_lo,  mu_hi  = bounds[6]
    dlt_lo, dlt_hi = bounds[7]

    lam = params["lambda_j"]
    mu  = params["mu_j"]
    dlt = params["delta_j"]

    case1 = _near_lower(lam, lam_lo, lam_hi, eps) and (
        _near_bound(mu, mu_lo, mu_hi, eps) or _near_bound(dlt, dlt_lo, dlt_hi, eps)
    )
    case2 = _near_upper(lam, lam_lo, lam_hi, eps) and (
        _near_lower(dlt, dlt_lo, dlt_hi, eps) or abs(mu) < 0.01
    )

    return case1 or case2


def heston_is_at_bounds(params, bounds, eps=0.02):
    """
    True if any Heston parameter is within eps*range of either bound.

    Used to validate combined (Heston+Merton) seeds before injecting them
    into the Bates DE population.

    Parameters
    ----------
    params : dict
        Keys: sigma, kappa, theta, rho, v0.
    bounds : list of (lo, hi)
        In order [sigma, kappa, theta, rho, v0] (i.e. HESTON_BOUNDS).
    eps : float
        Fraction of range used as "near bound" tolerance (default 2%).
    """
    keys = ["sigma", "kappa", "theta", "rho", "v0"]
    for i, key in enumerate(keys):
        lo, hi = bounds[i]
        if _near_bound(params[key], lo, hi, eps):
            return True
    return False
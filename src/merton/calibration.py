from collections import namedtuple

import numpy as np
from scipy.optimize import differential_evolution, minimize

from src.black_scholes.pricer import bs_price
from src.merton.pricer import _jd_sum_params
from src.utils.calibration_utils import iv_rmse, store_calibration_result, vega_weights
from src.utils.implied_volatility_inverter import iv_from_price
from src.utils.market_data import load_dates, load_surface
from src.global_variables import (
    N_SEED,
    POOR_FIT_THRESHOLD,
    MERTON_BOUNDS,
    MERTON_N_SUM,
    MERTON_OPTI_MAX_ITER,
    MERTON_OPTI_TOL,
)

# Precomputed slice of the option surface sharing the same (T, r, option_type).
# S_g / K_g are shaped (M_g, 1) for broadcasting against (1, N+1) sum-term arrays.
# S_flat / K_flat are the same data as 1D arrays for the scalar IV inversion loop.
# idx maps each group position back to the full surface array.
_SurfaceGroup = namedtuple(
    "_SurfaceGroup",
    ["t_val", "r_val", "opt_type", "S_g", "K_g", "S_flat", "K_flat", "idx"],
)


def _precompute_surface_groups(S, K, T, r, option_types):
    """
    Partition the option surface into groups sharing the same (T, r, option_type).

    Must be called once per calibration day, before passing the surface to the
    optimizer.  The result is constant for the entire optimisation and eliminates
    all mask and array-slicing work from the hot objective loop.

    Parameters
    ----------
    S, K, T, r : np.ndarray, shape (M,)
    option_types : np.ndarray of str, shape (M,)

    Returns
    -------
    list of _SurfaceGroup
    """
    groups = []
    for t_val in np.unique(T):
        t_mask = T == t_val
        for r_val in np.unique(r[t_mask]):
            tr_mask = t_mask & (r == r_val)
            for opt_type in ("call", "put"):
                mask = tr_mask & (option_types == opt_type)
                if not mask.any():
                    continue
                idx = np.where(mask)[0]
                S_flat = S[idx]
                K_flat = K[idx]
                groups.append(
                    _SurfaceGroup(
                        t_val=t_val,
                        r_val=r_val,
                        opt_type=opt_type,
                        S_g=S_flat[:, None],  # (M_g, 1) for pricing broadcast
                        K_g=K_flat[:, None],  # (M_g, 1) for pricing broadcast
                        S_flat=S_flat,  # (M_g,) for IV inversion
                        K_flat=K_flat,  # (M_g,) for IV inversion
                        idx=idx,
                    )
                )
    return groups


def jd_rmse(params, groups, market_iv, weights, N=MERTON_N_SUM):
    """
    Objective function for Merton jump-diffusion calibration.

    Computes the vega-weighted RMSE between Merton model implied volatilities
    and market implied volatilities. Designed to be passed directly to scipy
    optimisers (differential_evolution, minimize) as the objective.

    ``groups`` must be precomputed once per day via ``_precompute_surface_groups``
    before calling the optimiser.  This moves all mask, array-slicing, and
    redundant per-option data lookups outside the hot loop so each call only
    performs ``_jd_sum_params`` and ``bs_price`` matrix operations.

    Parameters
    ----------
    params : array-like, shape (4,)
        Merton parameters ``(sigma, lambda_j, mu_j, delta_j)``.
    groups : list of _SurfaceGroup
        Precomputed surface partition (see ``_precompute_surface_groups``).
    market_iv : np.ndarray, shape (M,)
        Market-observed implied volatilities.
    weights : np.ndarray, shape (M,)
        Non-negative calibration weights (typically vega-normalised).
    N : int
        Truncation order for the Merton Poisson sum.

    Returns
    -------
    float
        Weighted IV RMSE. Returns ``np.inf`` if all model prices are non-invertible.
    """
    sigma, lambda_j, mu_j, delta_j = params
    merton_ivs = np.full(len(market_iv), np.nan)

    for g in groups:
        r_n, sigma_n, w_n = _jd_sum_params(
            g.t_val, g.r_val, sigma, lambda_j, mu_j, delta_j, N
        )
        # (M_g, 1) × (1, N+1) → (M_g, N+1) → weighted sum → (M_g,)
        merton_prices_g = (
            bs_price(g.S_g, g.K_g, g.t_val, r_n[None, :], sigma_n[None, :], g.opt_type)
            @ w_n
        )
        # Invert each group's prices to IVs — t_val, r_val, opt_type from group
        for j, i in enumerate(g.idx):
            merton_ivs[i] = iv_from_price(
                merton_prices_g[j],
                g.S_flat[j],
                g.K_flat[j],
                g.t_val,
                g.r_val,
                g.opt_type,
            )

    # Drop options whose model price fell outside the invertible range
    valid = ~np.isnan(merton_ivs)
    if not valid.any():
        return np.inf

    w_valid = weights[valid]
    w_valid = (
        w_valid / w_valid.sum()
    )  # renormalize: prevents optimizer being rewarded for non-invertible options
    return iv_rmse(merton_ivs[valid], market_iv[valid], w_valid)


def jd_calibration(df):
    """
    Calibrates the Merton jump-diffusion model day-by-day across a dataset.

    Strategy:
      - Day 0 (or after a poor local fit): global search via differential_evolution.
      - Subsequent days: warm-started local search via L-BFGS-B; falls back to
        differential_evolution if the local RMSE exceeds ``POOR_FIT_THRESHOLD``.

    Parameters
    ----------
    df : pd.DataFrame
        Calibration surface data. Must contain columns ``date``, ``S``, ``K``,
        ``T``, ``sigma`` (market IV), ``vega``, ``option_type``, ``r``.

    Returns
    -------
    list of dict
        One record per trading day with keys ``date``, ``model``, ``rmse``,
        ``sigma``, ``lambda_j``, ``mu_j``, ``delta_j``.
    """
    dates = load_dates(df)
    results = []
    x0 = None  # warm-start point; None on the first day

    for date in dates:
        S, K, T, sigma_mkt, vega, option_types, _, r = load_surface(date, df)
        weights = vega_weights(vega)

        # Precompute surface partition once — reused across all optimizer calls
        groups = _precompute_surface_groups(S, K, T, r, option_types)
        args = (groups, sigma_mkt, weights)

        rmse = np.inf

        if x0 is not None:
            # Warm start from previous day — fast local convergence
            res_local = minimize(
                jd_rmse,
                x0,
                args=args,
                method="L-BFGS-B",
                bounds=MERTON_BOUNDS,
                options={"maxiter": MERTON_OPTI_MAX_ITER, "ftol": MERTON_OPTI_TOL},
            )
            rmse = res_local.fun
            x0 = res_local.x

        if x0 is None or rmse > POOR_FIT_THRESHOLD:
            # First day or local search stuck — global search
            res_global = differential_evolution(
                jd_rmse,
                bounds=MERTON_BOUNDS,
                args=args,
                maxiter=MERTON_OPTI_MAX_ITER,
                tol=MERTON_OPTI_TOL,
                seed=N_SEED,
            )
            if (
                x0 is None or res_global.fun < rmse
            ):  # always set on day 0; keep best thereafter
                rmse = res_global.fun
                x0 = res_global.x

        sigma_jd, lambda_j, mu_j, delta_j = x0
        results.append(
            store_calibration_result(
                date=date,
                params={
                    "sigma": sigma_jd,
                    "lambda_j": lambda_j,
                    "mu_j": mu_j,
                    "delta_j": delta_j,
                },
                rmse=rmse,
                model_name="Merton",
            )
        )

    return results

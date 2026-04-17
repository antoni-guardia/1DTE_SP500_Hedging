import numpy as np
from scipy.optimize import differential_evolution, minimize
from src.black_scholes.pricer import bs_price
from src.merton.pricer import _jd_sum_params
from src.utils.surface_groups import precompute_surface_groups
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


def jd_rmse(params, groups, market_iv, weights, N=MERTON_N_SUM):
    """
    Objective function for Merton jump-diffusion calibration.

    Parameters
    ----------
    params : array-like, shape (4,)
        Merton parameters ``(sigma, lambda_j, mu_j, delta_j)``.
    groups : list
        Precomputed surface partition (see ``precompute_surface_groups``).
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
    # renormalize
    w_valid = w_valid / w_valid.sum()

    return iv_rmse(merton_ivs[valid], market_iv[valid], w_valid)


def jd_calibration(df):
    """
    Calibrates the Merton jump-diffusion model day-by-day across a dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Calibration surface data. Must contain columns ``date``, ``S``, ``K``,
        ``T``, ``sigma``, ``vega``, ``option_type``, ``r``.

    Returns
    -------
    list of dict
        One record per trading day with keys ``date``, ``model``, ``rmse``,
        ``sigma``, ``lambda_j``, ``mu_j``, ``delta_j``.
    """
    dates = load_dates(df)
    results = []
    x0 = None  # start point; None on the first day

    for date in dates:
        S, K, T, sigma_mkt, vega, option_types, _, r = load_surface(date, df)
        weights = vega_weights(vega)

        groups = precompute_surface_groups(S, K, T, r, option_types)
        args = (groups, sigma_mkt, weights)

        rmse = np.inf

        if x0 is not None:
            # Start from previous day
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
            # if better solution or day 0 -> DE
            if x0 is None or res_global.fun < rmse:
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

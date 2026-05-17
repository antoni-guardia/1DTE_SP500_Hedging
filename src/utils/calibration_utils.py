import numpy as np


def spread_weights(iv_spread_arr):
    """
    Inverse-spread weights normalised to sum to 1.

    Wider bid-ask spread → less reliable quote → lower weight.
    Rows with NaN or zero spread receive the weight of the widest valid spread
    (i.e. the minimum positive weight).  Falls back to uniform if no finite
    positive spread exists.

    Parameters
    ----------
    iv_spread_arr : np.ndarray
        iv_ask − iv_bid values; may contain NaN where bid/ask IV inversion failed.

    Returns
    -------
    np.ndarray
        Non-negative weights summing to 1, same shape as iv_spread_arr.
    """
    s = np.array(iv_spread_arr, dtype=float).copy()
    valid = np.isfinite(s) & (s > 0)
    if not valid.any():
        return np.ones(len(s)) / len(s)
    max_valid = float(s[valid].max())
    s[~valid] = max_valid  # NaN/zero rows get the minimum weight
    w = 1.0 / s
    return w / w.sum()


def vega_weights(vega_arr):
    """
    Normalises a vega array to sum to 1, for use as calibration weights.

    Falls back to uniform weights if the total vega is zero (e.g. at expiry).

    Parameters
    ----------
    vega_arr : np.ndarray
        Raw vega values across the option surface.

    Returns
    -------
    np.ndarray
        Weights summing to 1, same shape as vega_arr.
    """
    total = vega_arr.sum()
    return vega_arr / total if total > 0 else np.ones_like(vega_arr) / vega_arr.size


def iv_rmse(model_ivs, market_ivs, weights):
    """
    Weighted root-mean-square error between model and market implied volatilities.

    Parameters
    ----------
    model_ivs : np.ndarray
        Model-implied volatilities.
    market_ivs : np.ndarray
        Market-observed implied volatilities.
    weights : np.ndarray
        Non-negative weights (need not sum to 1).

    Returns
    -------
    float
        Weighted RMSE.
    """
    return np.sqrt(np.sum(weights * (model_ivs - market_ivs) ** 2))


def store_calibration_result(
    date,
    params,
    rmse_price,
    rmse_iv,
    model_name,
    de_triggered=False,
    de_reason="none",
    warm_rmse=float("nan"),
    wall_sec=float("nan"),
):
    return {
        "date": date,
        "model": model_name,
        "rmse_price": rmse_price,
        "rmse_iv": rmse_iv,
        "de_triggered": de_triggered,
        "de_reason": de_reason,
        "warm_rmse": warm_rmse,
        "wall_sec": wall_sec,
        **params,
    }

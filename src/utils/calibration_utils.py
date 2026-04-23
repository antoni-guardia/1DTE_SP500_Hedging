import numpy as np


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


def store_calibration_result(date, params, rmse_price, rmse_iv, model_name):
    return {
        "date": date,
        "model": model_name,
        "rmse_price": rmse_price,
        "rmse_iv": rmse_iv,
        **params,
    }

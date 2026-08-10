import pandas as pd
import numpy as np
from src.global_variables import DATE_INIT, DATE_END
import pickle as pkl


def _load_data_parquet(
    path,
    date_init,
    date_end,
):
    """
    loads the data set
    Arguments
    ---------
    path: str
        path in which the .parquet file is located
    date_init: str or datetime
        starting date of the dataset
    date_end: str or datetime
        ending date of the dataset

    Returns
    -------
        pd.DataFrame
    """
    df = pd.read_parquet(path)
    if isinstance(date_init, str):
        date_init = pd.to_datetime(date_init)
    if isinstance(date_end, str):
        date_end = pd.to_datetime(date_end)

    df = df[(df["date"] >= date_init) & (df["date"] <= date_end)]
    return df


def load_calibration_data(
    path="data/cleaned/calibration_surface.parquet",
    date_init=DATE_INIT,
    date_end=DATE_END,
):
    """
    loads the data need it for calibration

    Arguments
    ---------
    path: str
        path in which the .parquet file is located
    date_init: str or datetime
        starting date of the dataset
    date_end: str or datetime
        ending date of the dataset

    Returns
    -------
        pd.DataFrame
    """
    return _load_data_parquet(path, date_init, date_end)


def load_hedge_data(
    path="data/cleaned/hedge_universe.parquet",
    date_init=DATE_INIT,
    date_end=DATE_END,
):
    """
    loads the data need it for hedging

    Arguments
    ---------
    path: str
        path in which the .parquet file is located
    date_init: str or datetime
        starting date of the dataset
    date_end: str or datetime
        ending date of the dataset

    Returns
    -------
        pd.DataFrame
    """
    return _load_data_parquet(path, date_init, date_end)


def load_surfaces(path="data/surfaces/surface_dict.pkl"):
    """Load a pre-built surface dict from a pickle file."""
    with open(path, "rb") as f:
        return pkl.load(f)


def load_surfaces_dte1():
    """Load the surface dict filtered to dte == 1 (single 1DTE smile per day)."""
    return load_surfaces("data/surfaces/surface_dict_dte1.pkl")


def load_surfaces_dte7():
    """Load the surface dict filtered to dte ≤ 7."""
    return load_surfaces("data/surfaces/surface_dict_dte7.pkl")


def load_surfaces_dte30():
    """Load the surface dict filtered to dte ≤ 30."""
    return load_surfaces("data/surfaces/surface_dict_dte30.pkl")


def load_surfaces_dte90():
    """Load the surface dict filtered to dte ≤ 90."""
    return load_surfaces("data/surfaces/surface_dict_dte90.pkl")


def load_model_params(date, model: str, dte: int) -> dict:
    """
    Load calibrated model parameters for a given date, model, and DTE window.

    Parameters
    ----------
    date : str or datetime
        The calibration date.
    model : str
        Model name: "black", "merton", "heston", or "bates".
    dte : int
        DTE window (7, 30, or 90).

    Returns
    -------
    dict
        Parameter names and values for that date (excludes metadata columns).

    Raises
    ------
    KeyError
        If no calibration result exists for the given date.
    """
    path = f"data/calibration/{model}/dte{dte}.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    date = pd.to_datetime(date)
    row = df[df["date"] == date]
    if row.empty:
        raise KeyError(f"No calibration result for {date.date()} in {path}")
    meta = {
        "date",
        "model",
        "rmse_price",
        "rmse_iv",
        "de_triggered",
        "de_reason",
        "warm_rmse",
        "wall_sec",
    }
    param_cols = [c for c in df.columns if c not in meta]
    return row.iloc[0][param_cols].to_dict()


def load_vix_data():
    vix = pd.read_csv("data/raw/df_vix.csv")
    vix["date"] = pd.to_datetime(vix["DATE"])
    regime_window = vix[
        (vix["date"] >= pd.to_datetime("2022-01-03"))
        & (vix["date"] <= pd.to_datetime("2024-08-29"))
    ]
    q1 = np.percentile(regime_window["CLOSE"], 25)
    q2 = np.percentile(regime_window["CLOSE"], 75)
    vix["vix_cat"] = pd.cut(
        vix["CLOSE"],
        bins=[-np.inf, q1, q2, np.inf],
        labels=["low", "normal", "high"],
    )
    vix["vix"] = vix["CLOSE"]

    return vix

import pandas as pd
import numpy as np
from src.global_variables import DATE_INIT, DATE_END, DATE_INIT_SS, DATE_END_SS
import pickle as pkl


def _load_data_parquet(
    path,
    date_init,
    date_end,
):
    """
    loads the data set specified by path must be parquet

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
    loads the data need it for callibration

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


def load_data_test_calibration(
    path="data/cleaned/calibration_surface.parquet",
    date_init=DATE_INIT_SS,
    date_end=DATE_END_SS,
):
    """
    loads the data for fast testing the callibration functions
    (2 months by default)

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


def load_data_test_hedge(
    path="data/cleaned/hedge_universe.parquet",
    date_init=DATE_INIT_SS,
    date_end=DATE_END_SS,
):
    """
    loads the data for fast testing the hedging functions
    (2 months by default)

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


def load_surface(date, df):
    """
    Given a date and the full calibration surface dataframe

    Parameters
    __________
    date: str or datetime

    df: options dataframe

    Returns
    _______
    array: (K, T_v, iv_mid, option_type, F, r_eff)
        returns the slice for that date as arrays ready for optimization.

    """
    if isinstance(date, str):
        date = pd.to_datetime(date)

    slice_ = df[df["date"] == date]
    return (
        slice_["K"].values,
        slice_["T_v"].values,
        slice_["iv_mid"].values,
        slice_["option_type"].values,
        slice_["F"].values,
        slice_["r_eff"].values,
    )


def load_surfaces(path="data/surfaces/surface_dict.pkl"):
    """Load a pre-built surface dict from a pickle file."""
    with open(path, "rb") as f:
        return pkl.load(f)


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
    meta = {"date", "model", "rmse_price", "rmse_iv", "de_triggered", "de_reason", "warm_rmse", "wall_sec"}
    param_cols = [c for c in df.columns if c not in meta]
    return row.iloc[0][param_cols].to_dict()


def load_vix_data():
    vix = pd.read_csv("data/raw/df_vix.csv")
    vix["date"] = pd.to_datetime(vix["DATE"])
    q1 = np.percentile(vix["CLOSE"], 25)
    q2 = np.percentile(vix["CLOSE"], 75)
    vix["vix_cat"] = pd.cut(
        vix["CLOSE"],
        bins=[-np.inf, q1, q2, np.inf],
        labels=["low", "normal", "high"],
    )
    vix["vix"] = vix["CLOSE"]

    return vix

import pandas as pd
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
    array: (S, K, T, sigma_mkt, vega, option_type, F, r)
        returns the slice for that date as arrays ready for optimization.

    """
    if isinstance(date, str):
        date = pd.to_datetime(date)

    slice_ = df[df["date"] == date]
    return (
        slice_["S"].values,
        slice_["K"].values,
        slice_["T"].values,
        slice_["sigma"].values,
        slice_["vega"].values,
        slice_["option_type"].values,
        slice_["F"].values,
        slice_["r"].values,
        slice_["q"].values,
    )


def load_surfaces(path="data/surfaces/surface_dict.pkl"):
    """
    Given a dataframe returns all the unique dates

    Parameters
    __________

    path: str

    Returns
    _______

    dict[Surfaces]

    """
    surface_dict = None
    with open(path, "rb") as f:
        surface_dict = pkl.load(f)
    return surface_dict

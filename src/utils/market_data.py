import pandas as pd


def _load_data_parquet(
    path,
    date_init="2022-01-01",
    date_end="2025-08-29",
):
    """
    loads the data set specified by path must be parquet

    Arguments
    ---------
    path: str
        path in which the .parquet file is located

    Returns
    -------
        pd.DataFrame
    """
    df = pd.read_parquet(path)

    date_init = pd.to_datetime(date_init)
    date_end = pd.to_datetime(date_end)

    df = df[(df["date"] >= date_init) & (df["date"] <= date_end)]
    return df


def load_calibration_data(
    path="data/cleaned/calibration_surface.parquet",
    date_init="2022-01-01",
    date_end="2025-08-29",
):
    """
    loads the data need it for callibration

    Returns
    -------
        pd.DataFrame
    """
    return _load_data_parquet(path, date_init, date_end)


def load_hedge_data(
    path="data/cleaned/hedge_universe.parquet",
    date_init="2022-01-01",
    date_end="2025-08-29",
):
    """
    loads the data need it for hedging

    Returns
    -------
        pd.DataFrame
    """
    return _load_data_parquet(path, date_init, date_end)


def load_data_test_calibration(
    path="data/cleaned/calibration_surface.parquet",
    date_init="2025-07-01",
    date_end="2025-08-29",
):
    """
    loads the data for fast testing the callibration functions
    (2 months by default)


    Returns
    -------
        pd.DataFrame
    """
    return _load_data_parquet(path, date_init, date_end)


def load_data_test_hedge(
    path="data/cleaned/hedge_universe.parquet",
    date_init="2025-07-01",
    date_end="2025-08-29",
):
    """
    loads the data for fast testing the hedging functions
    (2 months by default)

    Returns
    -------
        pd.DataFrame
    """
    return _load_data_parquet(path, date_init, date_end)

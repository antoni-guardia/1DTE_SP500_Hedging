import pickle as pkl
import pandas as pd
from src.utils.market_data import load_calibration_data
from src.utils.surface import Surface

_DTE_RANGES = [7, 30, 90]


def create_surfaces_dict():
    """Build the full (unfiltered) surface dict used by SVI calibration."""
    df = load_calibration_data()
    dates = sorted(pd.to_datetime(df["date"]).unique())
    surfaces_dict = {date: Surface(df, date) for date in dates}
    with open("data/surfaces/surface_dict.pkl", "wb") as f:
        pkl.dump(surfaces_dict, f)


def create_surfaces_dict_dte(max_dte: int):
    """Build a surface dict restricted to options with dte ≤ max_dte."""
    df = load_calibration_data()
    df = df[df["dte"] <= max_dte]
    dates = sorted(pd.to_datetime(df["date"]).unique())
    surfaces_dict = {date: Surface(df, date) for date in dates}
    with open(f"data/surfaces/surface_dict_dte{max_dte}.pkl", "wb") as f:
        pkl.dump(surfaces_dict, f)


def create_all_surface_dicts():
    """Build surface dicts for all three DTE windows (7, 30, 90)."""
    for max_dte in _DTE_RANGES:
        print(f"Building surface dict dte≤{max_dte}...")
        create_surfaces_dict_dte(max_dte)
    print("Done.")


if __name__ == "__main__":
    create_all_surface_dicts()

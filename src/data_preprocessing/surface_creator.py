import pickle as pkl
import numpy as np
import pandas as pd
from src.utils.market_data import load_calibration_data
from src.utils.surface import Surface

_DTE_RANGES = [7, 30, 90]


def create_surfaces_dict():
    """Build the full-term-structure surface dict (Corbetta / SVI)."""
    df = load_calibration_data()
    dates = sorted(pd.to_datetime(df["date"]).unique())
    surfaces_dict = {date: Surface(df, date) for date in dates}
    with open("data/surfaces/surface_dict.pkl", "wb") as f:
        pkl.dump(surfaces_dict, f)
    print(f"  Saved surface_dict.pkl  ({len(surfaces_dict)} days)")


def create_surfaces_dict_dte(max_dte: int):
    """Build a surface dict restricted to dte ≤ max_dte."""
    df = load_calibration_data()
    df = df[df["dte"] <= max_dte]
    dates = sorted(pd.to_datetime(df["date"]).unique())
    surfaces_dict = {date: Surface(df, date) for date in dates}
    with open(f"data/surfaces/surface_dict_dte{max_dte}.pkl", "wb") as f:
        pkl.dump(surfaces_dict, f)
    print(f"  Saved surface_dict_dte{max_dte}.pkl  ({len(surfaces_dict)} days)")


def create_surfaces_dict_1dte():
    """
    Build the surface dict for the single T_v == 1/252 (one *trading*-day) smile.
    """
    df = load_calibration_data()
    df = df[np.isclose(df["T_v"], 1 / 252, atol=1e-9)]
    dates = sorted(pd.to_datetime(df["date"]).unique())
    surfaces_dict = {date: Surface(df, date) for date in dates}
    with open("data/surfaces/surface_dict_dte1.pkl", "wb") as f:
        pkl.dump(surfaces_dict, f)
    print(f"  Saved surface_dict_dte1.pkl  ({len(surfaces_dict)} days, T_v==1/252)")


def create_all_surface_dicts():
    """Build full + all three DTE-window surface dicts + the 1DTE (T_v-based) dict."""
    print("Building full surface dict (Corbetta / SVI)...")
    create_surfaces_dict()
    print("Building 1DTE (T_v == 1/252) surface dict...")
    create_surfaces_dict_1dte()
    for max_dte in _DTE_RANGES:
        print(f"Building surface dict dte≤{max_dte}...")
        create_surfaces_dict_dte(max_dte)
    print("Done.")


if __name__ == "__main__":
    create_all_surface_dicts()

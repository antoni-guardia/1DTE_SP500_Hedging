import pickle as pkl
import pandas as pd
from src.utils.market_data import load_calibration_data
from src.utils.surface import Surface


def create_surfaces_dict():
    df = load_calibration_data()
    dates = sorted(pd.to_datetime(df["date"]).unique())

    surfaces_dict = {date: Surface(df, date).to_dict() for date in dates}

    with open("data/surfaces/surface_dict.pkl", "wb") as f:
        pkl.dump(surfaces_dict, f)

import pandas as pd
import datetime as dt
from src.utils.calibration_utils import vega_weights
from src.utils.surface_groups import precompute_surface_groups


class Surface:
    def __init__(self, df, day):
        if isinstance(day, str):
            self.day = pd.to_datetime(day)
        elif isinstance(day, dt.datetime):
            self.day = day

        df = df[df["date"] == self.day]
        self.F = df["F"].values
        self.K = df["K"].values
        self.T = df["T"].values
        self.r = df["r"].values
        self.q = df["q"].values
        self.option_type = df["option_type"].values
        self.market_prices = df["mid_price"].values
        self.sigma_mkt = df["sigma"].values
        self.vega = df["vega"].values
        self.k = df["k"].values

        self.vix = float(df["vix"].iloc[0])
        self.vix_cat = str(df["vix_cat"].iloc[0])

        self.groups = precompute_surface_groups(
            self.F, self.K, self.T, self.r, self.option_type
        )
        self.weights = vega_weights(self.vega)

    def to_dict(self):
        return {
            "day": self.day,
            "F": self.F,
            "K": self.K,
            "T": self.T,
            "r": self.r,
            "q": self.q,
            "option_type": self.option_type,
            "sigma_mkt": self.sigma_mkt,
            "vega": self.vega,
            "k": self.k,
            "weights": self.weights,
            "groups": self.groups,
            "vix": self.vix,
            "vix_cat": self.vix_cat,
        }

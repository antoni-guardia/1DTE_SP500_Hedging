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
        self.S = df["S"].values
        self.K = df["K"].values
        self.T = df["T"].values
        self.r = df["r"].values
        self.q = df["q"].values
        self.option_type = df["option_type"].values
        self.sigma_mkt = df["sigma"].values
        self.vega = df["vega"].values

        self.groups = precompute_surface_groups(
            self.S, self.K, self.T, self.r, self.q, self.option_type
        )
        self.weights = vega_weights(self.vega)

    def to_dict(self):
        return {
            "day": self.day,
            "S": self.S,
            "K": self.K,
            "T": self.T,
            "r": self.r,
            "q": self.q,
            "option_type": self.option_type,
            "sigma_mkt": self.sigma_mkt,
            "vega": self.vega,
            "weights": self.weights,
            "groups": self.groups,
        }

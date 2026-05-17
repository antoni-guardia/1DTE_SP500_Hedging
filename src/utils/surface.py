import pandas as pd
import datetime as dt
from src.utils.calibration_utils import spread_weights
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
        self.T_v = df["T_v"].values
        self.r = df["r_eff"].values
        self.option_type = df["option_type"].values
        self.market_prices = df["mid_price"].values
        self.sigma_mkt = df["iv_mid"].values
        self.iv_spread = df["iv_spread"].values
        self.k = df["k"].values

        self.vix = float(df["vix"].iloc[0])
        self.vix_cat = str(df["vix_cat"].iloc[0])

        self.groups = precompute_surface_groups(
            self.F, self.K, self.T_v, self.r, self.option_type
        )
        self.weights = spread_weights(self.iv_spread)

    def to_dict(self):
        return {
            "day": self.day,
            "F": self.F,
            "K": self.K,
            "T_v": self.T_v,
            "r": self.r,
            "option_type": self.option_type,
            "sigma_mkt": self.sigma_mkt,
            "iv_spread": self.iv_spread,
            "k": self.k,
            "weights": self.weights,
            "groups": self.groups,
            "vix": self.vix,
            "vix_cat": self.vix_cat,
        }

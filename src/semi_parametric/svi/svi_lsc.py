# %%
import numpy as np


def svi_lsc(a, b, rho, m, sigma, T):
    """
    Computes the level, skew and curvature from a SVI smile

    Parameters
    __________

    a: float
    b: float
    rho: float
    m: float
    sigma: float
    T: float
        Maturity


    Returns
    _______
    (float, float, flota): level, skew, curvature
    """
    r0 = np.sqrt(m**2 + sigma**2)
    r0_inv = np.reciprocal(r0)
    T_inv = np.reciprocal(T)
    w0 = a + b * (r0 - rho * m)
    wp0 = b * (rho - m * r0_inv)
    wpp0 = b * sigma**2 * r0_inv**3

    w0_safe = np.where(w0 > 0, w0, np.nan)
    level = np.sqrt(w0_safe * T_inv)
    level_inv = np.reciprocal(level)

    skew = wp0 * 0.5 * T_inv * level_inv
    curv = wpp0 * 0.5 * T_inv * level_inv - skew**2 * level_inv

    return level, skew, curv


# %%
if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("data/calibration/smile/svi_calibration.csv")
    df = df[df["iv_rmse"] < 0.01]
    df["date"] = pd.to_datetime(df["date"])

    df["level"], df["skew"], df["curv"] = svi_lsc(
        a=df["a"],
        b=df["b"],
        rho=df["rho"],
        m=df["m"],
        sigma=df["sigma"],
        T=df["T"],
    )
    df_1 = df[round(df["T"] * 365, 2) == 2]
    df_1 = df_1.sort_values("date")
    df_1 = df_1.set_index("date")


# %%

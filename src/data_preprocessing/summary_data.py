# %%
import pandas as pd
import numpy as np

if __name__ == "__main__":
    df = pd.read_parquet("data/cleaned/calibration_surface.parquet")

    # %%
    df["tau_class"] = pd.cut(
        df["dte"],
        bins=[0, 1, 7, 30, 90, np.inf],
        labels=["1DTE", "2-7", "8-30", "31-90", "91+"],
        right=True,
    )

    # %%
    summary = (
        df.groupby(["tau_class", "moneyness_cat"], observed=True)
        .agg(
            count=("optionid", "size"),
            avg_mid=("mid_price", "mean"),
            avg_iv=("sigma", "mean"),
            avg_rel_spread=("rel_spread", "mean"),
        )
        .round(4)
    )

    summary_table = summary.unstack("tau_class")
    print(summary_table.to_string())

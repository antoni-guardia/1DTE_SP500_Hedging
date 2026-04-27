# %%
import numpy as np
import pandas as pd

# %%
if __name__ == "__main__":
    df = pd.read_csv("data/calibration/smile/svi_calibration.csv")

    df["maturity_cat"] = pd.cut(
        df["T"] * 365,
        bins=[0, 1, 7, 30, 90, np.inf],
        labels=["1DTE", "2-7", "8-30", "31-90", "91+"],
        right=True,
    )
    summary = (
        df.groupby("maturity_cat")
        .agg(
            bucket_size=("maturity_cat", "size"),
            min_rmse=("iv_rmse", lambda x: min(x) * 100),
            rmse_05=("iv_rmse", lambda x: np.percentile(x, 5) * 100),
            rmse_50=("iv_rmse", lambda x: np.percentile(x, 50) * 100),
            rmse_95=("iv_rmse", lambda x: np.percentile(x, 95) * 100),
            max_rmse=("iv_rmse", lambda x: max(x) * 100),
            count_rho_1=("rho", lambda x: (abs(x).round(3) == 1).sum()),
            percentage_rho_1=("rho", lambda x: (abs(x).round(3) == 1).mean() * 100),
            count_has_arbitage=("has_arb", lambda x: x.sum()),
            percentage_has_arbitage=("has_arb", lambda x: x.mean() * 100),
            min_g=("min_g", "min"),
            g_05=("min_g", lambda x: np.percentile(x, 5)),
            g_50=("min_g", lambda x: np.percentile(x, 50)),
            g_95=("min_g", lambda x: np.percentile(x, 95)),
            max_g=("min_g", "max"),
            min_delta_k=("arb_width_k", "min"),
            delta_k_05=("arb_width_k", lambda x: np.percentile(x, 5)),
            delta_k_50=("arb_width_k", lambda x: np.percentile(x, 50)),
            delta_k_95=("arb_width_k", lambda x: np.percentile(x, 95)),
            max_delta_k=("arb_width_k", "max"),
        )
        .round(3)
        .reset_index()
    )
    parameter_summary


# %%

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.market_data import load_surfaces, load_vix_data
from src.semi_parametric.svi.svi import _svi_w, _svi_g, _svi_iv

# %%
if __name__ == "__main__":
    calib = pd.read_csv("data/calibration/smile/svi_calibration.csv")
    calib["date"] = pd.to_datetime(calib["date"])
    calib["T_days"] = (calib["T_v"] * 252).round().astype(int)

    vix = load_vix_data()
    calib = calib.merge(
        vix[["date", "vix", "vix_cat"]], on="date", how="left"
    )

    calib["maturity_cat"] = pd.cut(
        calib["T_v"] * 252,
        bins=[0, 1, 5, 22, 65, np.inf],
        labels=["1BDay", "2-5", "6-22", "23-65", "66+"],
        right=True,
    )

    # %%
    summary = (
        calib.groupby("maturity_cat")
        .agg(
            bucket_size=("maturity_cat", "size"),
            rmse_sup_2_per=("iv_rmse", lambda x: (x >= 0.02).mean() * 100),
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

    summary_conditional = (
        calib[calib["has_arb"]]
        .groupby("maturity_cat")
        .agg(
            percentage_rho_1=("rho", lambda x: (abs(x).round(3) == 1).mean() * 100),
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
    print(summary)
    print(summary_conditional)

    # %%
    # Worst 1DTE slice by IV-RMSE
    mask_1dte = (calib["T_days"] <= 1) & calib["success"]
    worst = calib.loc[mask_1dte].sort_values("iv_rmse", ascending=False).iloc[0]

    print(f"Worst 1DTE slice: {worst['date'].date()}, T_v={worst['T_v']:.5f}")
    print(f"  IV-RMSE = {worst['iv_rmse']*100:.2f}%")
    print(f"  rho = {worst['rho']:.3f}, sigma = {worst['sigma']:.4f}")
    print(f"  has_arb = {worst['has_arb']}, min_g = {worst['min_g']:.4f}")

    surfaces = load_surfaces()
    surface = surfaces[worst["date"]]

    target_T = float(worst["T_v"])
    T_array = np.asarray(surface.T_v)
    mask = np.isclose(T_array, target_T, rtol=0, atol=1e-8)

    if not mask.any():
        idx = np.argmin(np.abs(T_array - target_T))
        print(f"Exact T_v={target_T} not found. Available T_vs: {np.unique(T_array)}")
        print(f"Nearest: {T_array[idx]}")
        raise ValueError("T mismatch — investigate before plotting.")

    k_mkt = np.asarray(surface.k)[mask]
    iv_mkt = np.asarray(surface.sigma_mkt)[mask]

    # %%
    T = worst["T_v"]
    a, b, rho, m, sigma = worst[["a", "b", "rho", "m", "sigma"]].values

    k_grid = np.linspace(k_mkt.min(), k_mkt.max(), 400)
    iv_svi = _svi_iv(k_grid, a, b, rho, m, sigma, T)
    g_grid = _svi_g(k_grid, a * T, b * T, rho, m, sigma)

    fig, (ax_iv, ax_g) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(6.5, 2.5),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    ax_iv.scatter(
        k_mkt,
        iv_mkt * 100,
        marker="o",
        s=10,
        color="black",
        zorder=3,
        label="Market IV",
    )
    ax_iv.plot(k_grid, iv_svi * 100, color="C0", lw=1.5, label="SVI fit")
    ax_iv.set_ylabel("IV(%)")
    ax_iv.legend(frameon=False, loc="upper right")
    ax_iv.text(
        0.02,
        0.95,
        f"Date: {worst['date'].strftime('%Y-%m-%d')}\n"
        f"$T = $ 1 day\n"
        f"IV-RMSE = {worst['iv_rmse']*100:.2f}%\n"
        f"$\\rho = $ {rho:+.2f},  $\\sigma = $ {sigma:.3f}\n"
        f"min $g = $ {worst['min_g']:+.3f}",
        transform=ax_iv.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="0.8", boxstyle="round,pad=0.3"),
    )

    ax_g.axhline(0, color="0.6", lw=0.5)
    ax_g.plot(k_grid, g_grid, color="C3", lw=1.2)
    ax_g.fill_between(
        k_grid,
        g_grid,
        0,
        where=(g_grid < 0),
        color="C3",
        alpha=0.25,
        label="$g(k) < 0$",
    )
    ax_g.set_xlabel("$k$")
    ax_g.set_ylabel("$g(k)$")
    if (g_grid < 0).any():
        ax_g.legend(frameon=False, loc="lower right", fontsize=8)

    for ax in (ax_iv, ax_g):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3, lw=0.4)

    ax_iv.set_ylim(0, 200)  # IV from 0% to 30%
    ax_g.set_ylim(g_grid.min() * 1.2, 0.19)
    ax_g.set_xlim(-0.35, 0.09)

    plt.show()

    # %%
    params = ["a", "b", "rho", "m", "sigma"]

    agg_dict = {
        **{f"{p}_mean": (p, "mean") for p in params},
        **{f"{p}_std": (p, "std") for p in params},
    }
    svi_param_summary_vix = (
        calib.groupby(["maturity_cat", "vix_cat"])
        .agg(bucket_size=("maturity_cat", "size"), **agg_dict)
        .round(4)
        .reset_index()
    )
    svi_param_summary = (
        calib.groupby(["maturity_cat"])
        .agg(bucket_size=("maturity_cat", "size"), **agg_dict)
        .round(4)
        .reset_index()
    )
    print(svi_param_summary)
    print(svi_param_summary_vix)


# %%

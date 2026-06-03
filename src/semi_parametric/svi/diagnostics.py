# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.market_data import (
    load_surfaces,
    load_surfaces_dte7,
    load_surfaces_dte30,
    load_surfaces_dte90,
    load_vix_data,
)
from src.semi_parametric.svi.svi import _svi_g, _svi_iv
from src.stochastic_models.black_scholes.pricer import bs_price


def _surface_rmse_svi(surface_dict, svi_by_date, t_days_max=None):
    """
    Per-day weighted surface-level IV-RMSE and relative price-RMSE for SVI.

    svi_by_date: {date: {T_float: (a, b, rho, m, sigma)}}
    t_days_max:  if set, only observations with T_v*252 <= t_days_max are used.

    Price-RMSE is relative: sqrt( sum(w * ((p_model - p_mkt)/p_mkt)^2) ),
    same convention as abstract_calibration.py for Heston / Merton / Bates.
    """
    rows = []
    for date, surface in surface_dict.items():
        if date not in svi_by_date:
            continue
        params_day = svi_by_date[date]

        T_arr  = np.asarray(surface.T_v)
        k_arr  = np.asarray(surface.k)
        iv_mkt = np.asarray(surface.sigma_mkt)
        F_arr  = np.asarray(surface.F)
        K_arr  = np.asarray(surface.K)
        r_arr  = np.asarray(surface.r)
        ot_arr = np.asarray(surface.option_type)
        p_mkt  = np.asarray(surface.market_prices)
        w_arr  = np.asarray(surface.weights)

        if t_days_max is not None:
            keep = (T_arr * 252).round() <= t_days_max
            if not keep.any():
                continue
            T_arr  = T_arr[keep];  k_arr  = k_arr[keep];  iv_mkt = iv_mkt[keep]
            F_arr  = F_arr[keep];  K_arr  = K_arr[keep];  r_arr  = r_arr[keep]
            ot_arr = ot_arr[keep]; p_mkt  = p_mkt[keep];  w_arr  = w_arr[keep]

        iv_model = np.full(len(T_arr), np.nan)
        for T_v, (a, b, rho, m, sigma) in params_day.items():
            mask = np.isclose(T_arr, T_v, rtol=0, atol=1e-9)
            if mask.any():
                iv_model[mask] = _svi_iv(k_arr[mask], a, b, rho, m, sigma, T_v)

        valid = np.isfinite(iv_model)
        if not valid.any():
            continue

        w = w_arr[valid]; w_n = w / w.sum()
        iv_rmse_val = float(np.sqrt(np.dot(w_n, (iv_model[valid] - iv_mkt[valid]) ** 2)))

        T_v_v = T_arr[valid]; F_v = F_arr[valid]; K_v = K_arr[valid]
        r_v   = r_arr[valid]; iv_v = iv_model[valid]; ot_v = ot_arr[valid]
        p_v   = p_mkt[valid]

        p_model = np.full(valid.sum(), np.nan)
        for ot in ("call", "put"):
            ot_mask = ot_v == ot
            if not ot_mask.any():
                continue
            for T_u in np.unique(T_v_v[ot_mask]):
                tm = ot_mask & (T_v_v == T_u)
                p_model[tm] = bs_price(F_v[tm], K_v[tm], float(T_u), r_v[tm], iv_v[tm], ot)

        price_valid = (p_v > 0) & np.isfinite(p_model)
        if price_valid.any():
            w2 = w_arr[valid][price_valid]; w2_n = w2 / w2.sum()
            rel_err = (p_model[price_valid] - p_v[price_valid]) / p_v[price_valid]
            price_rmse_val = float(np.sqrt(np.dot(w2_n, rel_err ** 2)))
        else:
            price_rmse_val = np.nan

        rows.append({"date": date, "iv_rmse": iv_rmse_val, "price_rmse": price_rmse_val})

    return pd.DataFrame(rows)

# %%
if __name__ == "__main__":
    calib = pd.read_csv("data/calibration/lsc/lsc_raw.csv")
    calib["date"] = pd.to_datetime(calib["date"])
    calib["T_days"] = (calib["T"] * 252).round().astype(int)

    # iv_rmse in lsc_raw is sqrt(dot(w_norm, err^2)) with per-slice
    # inverse-spread weights normalised to sum to 1 (weighted RMSE).

    calib["maturity_cat"] = pd.cut(
        calib["T"] * 252,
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
            min_rmse=("iv_rmse", lambda x: x.min() * 100),
            rmse_05=("iv_rmse", lambda x: np.percentile(x, 5) * 100),
            rmse_50=("iv_rmse", lambda x: np.percentile(x, 50) * 100),
            rmse_95=("iv_rmse", lambda x: np.percentile(x, 95) * 100),
            max_rmse=("iv_rmse", lambda x: x.max() * 100),
            count_rho_1=("rho", lambda x: (abs(x).round(3) == 1).sum()),
            pct_rho_1=("rho", lambda x: (abs(x).round(3) == 1).mean() * 100),
            count_has_arb=("has_arb", lambda x: x.sum()),
            pct_has_arb=("has_arb", lambda x: x.mean() * 100),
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
            pct_rho_1=("rho", lambda x: (abs(x).round(3) == 1).mean() * 100),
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
    print(summary.to_string(index=False))
    print()
    print(summary_conditional.to_string(index=False))

    # %%
    # Worst 1DTE slice by weighted IV-RMSE
    mask_1dte = (calib["T_days"] <= 1) & calib["success"]
    worst = calib.loc[mask_1dte].sort_values("iv_rmse", ascending=False).iloc[0]

    print(f"\nWorst 1DTE slice: {worst['date'].date()}, T={worst['T']:.5f}")
    print(f"  IV-RMSE = {worst['iv_rmse']*100:.2f}%")
    print(f"  rho = {worst['rho']:.3f}, sigma = {worst['sigma']:.4f}")
    print(f"  has_arb = {worst['has_arb']}, min_g = {worst['min_g']:.4f}")

    surfaces = load_surfaces()
    surface = surfaces[worst["date"]]

    target_T = float(worst["T"])
    T_array = np.asarray(surface.T_v)
    mask = np.isclose(T_array, target_T, rtol=0, atol=1e-8)
    if not mask.any():
        idx = np.argmin(np.abs(T_array - target_T))
        raise ValueError(f"T mismatch: {target_T} not found. Nearest: {T_array[idx]}")

    k_mkt  = np.asarray(surface.k)[mask]
    iv_mkt = np.asarray(surface.sigma_mkt)[mask]

    T = float(worst["T"])
    a, b, rho, m, sigma = worst[["a", "b", "rho", "m", "sigma"]].values
    k_grid = np.linspace(k_mkt.min(), k_mkt.max(), 400)
    iv_svi = _svi_iv(k_grid, a, b, rho, m, sigma, T)
    g_grid = _svi_g(k_grid, a * T, b * T, rho, m, sigma)

    fig, (ax_iv, ax_g) = plt.subplots(
        2, 1, sharex=True, figsize=(6.5, 2.5),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )
    ax_iv.scatter(k_mkt, iv_mkt * 100, marker="o", s=10, color="black",
                  zorder=3, label="Market IV")
    ax_iv.plot(k_grid, iv_svi * 100, color="C0", lw=1.5, label="SVI fit")
    ax_iv.set_ylabel("IV (%)")
    ax_iv.legend(frameon=False, loc="upper right")
    ax_iv.text(
        0.02, 0.95,
        f"Date: {worst['date'].strftime('%Y-%m-%d')}\n"
        f"$T = $ 1 day\n"
        f"IV-RMSE = {worst['iv_rmse']*100:.2f}%\n"
        f"$\\rho = $ {rho:+.2f},  $\\sigma = $ {sigma:.3f}\n"
        f"min $g = $ {worst['min_g']:+.3f}",
        transform=ax_iv.transAxes, va="top", ha="left", fontsize=8,
        bbox=dict(facecolor="white", edgecolor="0.8", boxstyle="round,pad=0.3"),
    )
    ax_g.axhline(0, color="0.6", lw=0.5)
    ax_g.plot(k_grid, g_grid, color="C3", lw=1.2)
    ax_g.fill_between(k_grid, g_grid, 0, where=(g_grid < 0),
                      color="C3", alpha=0.25, label="$g(k) < 0$")
    ax_g.set_xlabel("$k$")
    ax_g.set_ylabel("$g(k)$")
    if (g_grid < 0).any():
        ax_g.legend(frameon=False, loc="lower right", fontsize=8)
    for ax in (ax_iv, ax_g):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3, lw=0.4)
    ax_iv.set_ylim(0, 200)
    ax_g.set_ylim(g_grid.min() * 1.2, 0.19)
    ax_g.set_xlim(-0.35, 0.09)
    plt.show()

    # %%
    params = ["a", "b", "rho", "m", "sigma"]
    agg_dict = {
        **{f"{p}_mean": (p, "mean") for p in params},
        **{f"{p}_std":  (p, "std")  for p in params},
    }
    svi_param_summary = (
        calib.groupby("maturity_cat")
        .agg(bucket_size=("maturity_cat", "size"), **agg_dict)
        .round(4).reset_index()
    )
    svi_param_summary_vix = (
        calib.groupby(["maturity_cat", "vix_cat"])
        .agg(bucket_size=("maturity_cat", "size"), **agg_dict)
        .round(4).reset_index()
    )
    print(svi_param_summary.to_string(index=False))
    print()
    print(svi_param_summary_vix.to_string(index=False))

    # %%
    # ---- Surface-level RMSE (1DTE / SW / MW / LW) for comparison with other models ----
    svi_by_date = {}
    for date, group in calib.groupby("date"):
        svi_by_date[date] = {
            float(row["T"]): (
                float(row["a"]), float(row["b"]), float(row["rho"]),
                float(row["m"]), float(row["sigma"]),
            )
            for _, row in group.iterrows()
            if row["success"]
        }

    print("\nComputing surface-level RMSE for 1DTE / SW / MW / LW windows...")
    sd7 = load_surfaces_dte7()
    window_specs = [
        ("1DTE",         sd7,                    1),
        ("SW (DTE<=7)",  sd7,                    7),
        ("MW (DTE<=30)", load_surfaces_dte30(),  30),
        ("LW (DTE<=90)", load_surfaces_dte90(),  90),
    ]

    surf_rows = []
    for window_label, sd, t_max in window_specs:
        df_w = _surface_rmse_svi(sd, svi_by_date, t_days_max=t_max)
        if df_w.empty:
            continue
        surf_rows.append({
            "window":        window_label,
            "n_days":        len(df_w),
            "iv_rmse_mean":  df_w["iv_rmse"].mean()          * 100,
            "iv_rmse_50":    df_w["iv_rmse"].median()         * 100,
            "iv_rmse_95":    df_w["iv_rmse"].quantile(0.95)   * 100,
            "iv_rmse_max":   df_w["iv_rmse"].max()            * 100,
            "prc_rmse_mean": df_w["price_rmse"].mean()        * 100,
            "prc_rmse_50":   df_w["price_rmse"].median()      * 100,
            "prc_rmse_95":   df_w["price_rmse"].quantile(0.95)* 100,
            "prc_rmse_max":  df_w["price_rmse"].max()         * 100,
        })
    del sd7

    df_surf = pd.DataFrame(surf_rows).round(4)
    print()
    print("=== SVI — surface-level IV-RMSE and price-RMSE by window ===")
    print(df_surf.to_string(index=False))

# %%

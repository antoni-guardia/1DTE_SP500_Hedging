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
from src.semi_parametric.essvi.model import essvi_sigma
from src.stochastic_models.black_scholes.pricer import bs_price


# %%
def _surface_rmse(surface_dict, calib_by_date, t_days_max=None):
    """
    Per-day weighted IV-RMSE and relative price-RMSE for a windowed surface,
    using the Corbetta eSSVI parameters in calib_by_date.

    calib_by_date: {date: {T_v_float: (theta, rho, psi)}}
    t_days_max: if set, only observations with T_v*252 <= t_days_max are used
                (allows 1DTE sub-window from the dte7 surface dict).

    Weights are from the windowed surface (same convention as Mignone / stochastic models).
    Price-RMSE is relative: sqrt( sum(w * ((p_model - p_mkt)/p_mkt)^2) ).
    """
    rows = []
    for date, surface in surface_dict.items():
        if date not in calib_by_date:
            continue
        params_day = calib_by_date[date]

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
        for T_v, (theta, rho, psi) in params_day.items():
            mask = np.isclose(T_arr, T_v, rtol=0, atol=1e-9)
            if mask.any():
                iv_model[mask] = essvi_sigma(T_v, k_arr[mask], theta, rho, psi)

        valid = np.isfinite(iv_model)
        if not valid.any():
            continue

        w = w_arr[valid]; w_n = w / w.sum()

        iv_rmse = float(np.sqrt(np.dot(w_n, (iv_model[valid] - iv_mkt[valid]) ** 2)))

        # BS prices — split by option type; bs_price expects scalar T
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
            price_rmse = float(np.sqrt(np.dot(w2_n, rel_err ** 2)))
        else:
            price_rmse = np.nan

        rows.append({"date": date, "iv_rmse": iv_rmse, "price_rmse": price_rmse})

    return pd.DataFrame(rows)


# %%
if __name__ == "__main__":
    calib = pd.read_csv("data/calibration/corbetta/full.csv")
    calib["date"] = pd.to_datetime(calib["date"])
    calib["T_days"] = (calib["T_v"] * 252).round().astype(int)

    if "interpolated" not in calib.columns:
        calib["interpolated"] = False

    calib["bucket"] = pd.cut(
        calib["T_days"],
        bins=[0, 7, 30, 90, np.inf],
        labels=["1-7", "8-30", "31-90", "91+"],
        right=True,
    )

    # Re-compute per-slice normalised weighted IV-RMSE
    print("Loading surfaces to re-compute normalised per-slice RMSE...")
    surfaces = load_surfaces()

    rmse_norm = []
    for _, row in calib.iterrows():
        surface = surfaces.get(row["date"])
        if surface is None:
            rmse_norm.append(np.nan)
            continue
        T_arr = np.asarray(surface.T_v)
        mask  = np.isclose(T_arr, row["T_v"], rtol=0, atol=1e-9)
        if not mask.any():
            rmse_norm.append(np.nan)
            continue
        k_s  = np.asarray(surface.k)[mask]
        iv_s = np.asarray(surface.sigma_mkt)[mask]
        w_s  = np.asarray(surface.weights)[mask]; w_n = w_s / w_s.sum()
        iv_m = essvi_sigma(row["T_v"], k_s,
                           float(row["theta"]), float(row["rho"]), float(row["psi"]))
        rmse_norm.append(float(np.sqrt(np.dot(w_n, (iv_m - iv_s) ** 2))))

    calib["iv_rmse"] = rmse_norm

    # %%
    # Summary by calibration window — all slices (calibrated + interpolated)
    summary = (
        calib.groupby("bucket")
        .agg(
            bucket_size=("bucket", "size"),
            pct_interpolated=("interpolated", lambda x: x.mean() * 100),
            rmse_sup_2_per=("iv_rmse", lambda x: (x >= 0.02).mean() * 100),
            min_rmse=("iv_rmse", lambda x: np.nanmin(x) * 100),
            rmse_05=("iv_rmse", lambda x: np.nanpercentile(x, 5) * 100),
            rmse_50=("iv_rmse", lambda x: np.nanpercentile(x, 50) * 100),
            rmse_95=("iv_rmse", lambda x: np.nanpercentile(x, 95) * 100),
            max_rmse=("iv_rmse", lambda x: np.nanmax(x) * 100),
            rho_mean=("rho", "mean"), rho_std=("rho", "std"),
            psi_mean=("psi", "mean"), psi_std=("psi", "std"),
            theta_mean=("theta", "mean"), theta_std=("theta", "std"),
        )
        .round(4)
        .reset_index()
    )
    print("=== Corbetta eSSVI — per-slice IV-RMSE by window ===")
    print(summary.to_string(index=False))

    # Calibrated vs interpolated split
    for label, sub in [("calibrated", calib[~calib["interpolated"]]),
                       ("interpolated", calib[calib["interpolated"]])]:
        if sub.empty:
            continue
        s = (
            sub.groupby("bucket")
            .agg(
                n=("iv_rmse", "count"),
                rmse_50=("iv_rmse", lambda x: np.nanpercentile(x, 50) * 100),
                rmse_95=("iv_rmse", lambda x: np.nanpercentile(x, 95) * 100),
                max_rmse=("iv_rmse", lambda x: np.nanmax(x) * 100),
            )
            .round(4).reset_index()
        )
        print(f"\n--- {label} slices only ---")
        print(s.to_string(index=False))

    # Parameter summary
    params = ["theta", "rho", "psi"]
    agg_dict = {**{f"{p}_mean": (p, "mean") for p in params},
                **{f"{p}_std":  (p, "std")  for p in params}}
    param_summary = (
        calib.groupby("bucket")
        .agg(bucket_size=("bucket", "size"), **agg_dict)
        .round(4).reset_index()
    )
    print()
    print(param_summary.to_string(index=False))

    # %%
    # Worst-slice plot per window (interpolated flagged in title)
    for label in ["1-7", "8-30", "31-90"]:
        sub = calib[(calib["bucket"] == label) & calib["iv_rmse"].notna()]
        if sub.empty:
            continue
        worst = sub.sort_values("iv_rmse", ascending=False).iloc[0]
        surface = surfaces[worst["date"]]
        T_arr  = np.asarray(surface.T_v)
        mask   = np.isclose(T_arr, worst["T_v"], rtol=0, atol=1e-9)
        k_mkt  = np.asarray(surface.k)[mask]
        iv_mkt = np.asarray(surface.sigma_mkt)[mask]
        k_grid = np.linspace(k_mkt.min(), k_mkt.max(), 400)
        iv_mod = essvi_sigma(worst["T_v"], k_grid,
                             float(worst["theta"]), float(worst["rho"]), float(worst["psi"]))
        interp_flag = " [interpolated]" if worst["interpolated"] else ""
        fig, ax = plt.subplots(figsize=(6.5, 3))
        ax.scatter(k_mkt, iv_mkt * 100, marker="o", s=10, color="black",
                   zorder=3, label="Market IV")
        ax.plot(k_grid, iv_mod * 100, color="C0", lw=1.5, label="Corbetta eSSVI")
        ax.set_xlabel("$k$"); ax.set_ylabel("IV (%)")
        ax.set_title(f"Worst fit — window {label}{interp_flag}")
        ax.legend(frameon=False)
        ax.text(
            0.02, 0.95,
            f"Date: {worst['date'].strftime('%Y-%m-%d')}\n"
            f"T = {worst['T_days']}d{interp_flag}\n"
            f"IV-RMSE = {worst['iv_rmse']*100:.2f}%\n"
            f"rho = {worst['rho']:+.3f},  psi = {worst['psi']:.4f}\n"
            f"theta = {worst['theta']:.5f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(facecolor="white", edgecolor="0.8", boxstyle="round,pad=0.3"),
        )
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.3, lw=0.4)
        plt.show()

    # %%
    # ---- Surface-level RMSE (SW / MW / LW) for comparison with other models ----
    # Build per-date param lookup from Corbetta CSV
    calib_by_date = {}
    for date, group in calib.groupby("date"):
        calib_by_date[date] = {
            float(row["T_v"]): (float(row["theta"]), float(row["rho"]), float(row["psi"]))
            for _, row in group.iterrows()
        }

    print("\nComputing surface-level RMSE for 1DTE / SW / MW / LW windows...")
    sd7 = load_surfaces_dte7()
    window_specs = [
        ("1DTE",       sd7,                   1),
        ("SW (DTE<=7)",  sd7,                 7),
        ("MW (DTE<=30)", load_surfaces_dte30(), 30),
        ("LW (DTE<=90)", load_surfaces_dte90(), 90),
    ]

    surface_results = {}
    for window_label, sd, t_max in window_specs:
        df_w = _surface_rmse(sd, calib_by_date, t_days_max=t_max)
        surface_results[window_label] = df_w
    del sd7

    # Summary table
    rows_summary = []
    for window_label, df_w in surface_results.items():
        rows_summary.append({
            "window": window_label,
            "n_days": len(df_w),
            "iv_rmse_mean":  df_w["iv_rmse"].mean()  * 100,
            "iv_rmse_50":    df_w["iv_rmse"].median() * 100,
            "iv_rmse_95":    df_w["iv_rmse"].quantile(0.95) * 100,
            "iv_rmse_max":   df_w["iv_rmse"].max()   * 100,
            "prc_rmse_mean": df_w["price_rmse"].mean()  * 100,
            "prc_rmse_50":   df_w["price_rmse"].median() * 100,
            "prc_rmse_95":   df_w["price_rmse"].quantile(0.95) * 100,
            "prc_rmse_max":  df_w["price_rmse"].max()   * 100,
        })

    df_surf = pd.DataFrame(rows_summary).round(4)
    print()
    print("=== Corbetta eSSVI — surface-level IV-RMSE and price-RMSE by window ===")
    print(df_surf.to_string(index=False))

    # %%
    # Comparison with SVI (per-slice, same window buckets)
    svi = pd.read_csv("data/calibration/lsc/lsc_raw.csv")
    svi["date"] = pd.to_datetime(svi["date"])
    svi["T_days"] = (svi["T"] * 252).round().astype(int)
    svi["bucket"] = pd.cut(
        svi["T_days"],
        bins=[0, 7, 30, 90, np.inf],
        labels=["1-7", "8-30", "31-90", "91+"],
        right=True,
    )
    svi_rmse = (
        svi.groupby("bucket")
        .agg(
            svi_n=("iv_rmse", "count"),
            svi_rmse_50=("iv_rmse", lambda x: np.percentile(x, 50) * 100),
            svi_rmse_95=("iv_rmse", lambda x: np.percentile(x, 95) * 100),
            svi_max=("iv_rmse", lambda x: x.max() * 100),
        )
        .reset_index()
    )
    corb_rmse = (
        calib.groupby("bucket")
        .agg(
            corb_n=("iv_rmse", "count"),
            corb_pct_interp=("interpolated", lambda x: x.mean() * 100),
            corb_rmse_50=("iv_rmse", lambda x: np.nanpercentile(x, 50) * 100),
            corb_rmse_95=("iv_rmse", lambda x: np.nanpercentile(x, 95) * 100),
            corb_max=("iv_rmse", lambda x: np.nanmax(x) * 100),
        )
        .reset_index()
    )
    comparison = svi_rmse.merge(corb_rmse, on="bucket")
    print()
    print("=== SVI vs Corbetta eSSVI — per-slice normalised IV-RMSE (%) ===")
    print(comparison.to_string(index=False))

# %%

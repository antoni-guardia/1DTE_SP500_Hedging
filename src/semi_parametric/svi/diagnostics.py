# %%
import numpy as np
import pandas as pd
from src.utils.market_data import (
    load_surfaces_dte7,
    load_surfaces_dte30,
    load_surfaces_dte90,
)
from src.semi_parametric.svi.svi import _svi_g, _svi_iv
from src.semi_parametric.essvi.model import essvi_sigma, _g_on_grid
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
            abs_err = p_model[price_valid] - p_v[price_valid]
            price_rmse_val = float(np.sqrt(np.dot(w2_n, abs_err ** 2)))
        else:
            price_rmse_val = np.nan

        rows.append({"date": date, "iv_rmse": iv_rmse_val, "price_rmse": price_rmse_val})

    return pd.DataFrame(rows)

def _essvi_arb_summary(path, k_lo=-0.4, k_hi=0.2, ngrid=1000):
    """
    Per-slice Gatheral g(k) arbitrage stats for an eSSVI CSV
    (columns: date, T_v, theta, rho, psi, rmse_iv).
    Returns a summary DataFrame grouped by maturity_cat.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[df["T_v"] * 252 <= 90]
    df["maturity_cat"] = pd.cut(
        df["T_v"] * 252,
        bins=[0, 1, 7, 30, 90],
        labels=["1", "2-7", "8-30", "31-90"],
        right=True,
    )

    k_grid = np.linspace(k_lo, k_hi, ngrid)
    dk = (k_hi - k_lo) / (ngrid - 1)

    min_g_vals, arb_w_vals = [], []
    for _, row in df.iterrows():
        theta = row["theta"]
        rho   = row["rho"]
        psi   = row["psi"]
        if pd.isna(theta) or pd.isna(rho) or pd.isna(psi):
            min_g_vals.append(np.nan)
            arb_w_vals.append(0.0)
            continue
        phi = float(psi) / max(float(theta), 1e-15)
        g = _g_on_grid(float(theta), float(rho), phi, k_grid)
        min_g_vals.append(float(g.min()))
        arb_w_vals.append(float(np.sum(g < 0) * dk))

    df["min_g"]      = min_g_vals
    df["arb_width_k"] = arb_w_vals
    df["has_arb"]    = df["min_g"] < 0

    has_arb_by_date = df.groupby("date")["has_arb"].any().to_dict()
    rho1_by_date    = df.groupby("date")["rho"].apply(
        lambda x: (x.abs().round(3) == 1).any()
    ).to_dict()

    summary = (
        df.groupby("maturity_cat")
        .agg(
            bucket_size=("maturity_cat", "size"),
            count_has_arb=("has_arb", lambda x: x.sum()),
            pct_has_arb=("has_arb", lambda x: x.mean() * 100),
            min_g=("min_g", "min"),
            g_05=("min_g", lambda x: np.nanpercentile(x, 5)),
            g_50=("min_g", lambda x: np.nanpercentile(x, 50)),
            g_95=("min_g", lambda x: np.nanpercentile(x, 95)),
            max_g=("min_g", "max"),
            arb_width_k_50=("arb_width_k", lambda x: np.nanpercentile(x, 50)),
            arb_width_k_95=("arb_width_k", lambda x: np.nanpercentile(x, 95)),
            max_arb_width=("arb_width_k", "max"),
        )
        .round(4)
        .reset_index()
    )
    return summary, has_arb_by_date, rho1_by_date


def _surface_rmse_essvi(surface_dict, essvi_by_date, t_days_max=None):
    """
    Per-day weighted IV-RMSE and relative price-RMSE for eSSVI-family models
    (Corbetta or Mingone).  essvi_by_date: {date: {T_v_float: (theta, rho, psi)}}.
    """
    rows = []
    for date, surface in surface_dict.items():
        if date not in essvi_by_date:
            continue
        params_day = essvi_by_date[date]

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
            abs_err = p_model[price_valid] - p_v[price_valid]
            price_rmse_val = float(np.sqrt(np.dot(w2_n, abs_err ** 2)))
        else:
            price_rmse_val = np.nan

        rows.append({"date": date, "iv_rmse": iv_rmse_val, "price_rmse": price_rmse_val})

    return pd.DataFrame(rows)


def _load_essvi_by_date(path):
    """Load an eSSVI-format CSV (columns: date, T_v, theta, rho, psi) into
    {date: {T_v_float: (theta, rho, psi)}}."""
    df = pd.read_csv(path, parse_dates=["date"])
    result = {}
    for date, grp in df.groupby("date"):
        result[date] = {
            float(row["T_v"]): (float(row["theta"]), float(row["rho"]), float(row["psi"]))
            for _, row in grp.iterrows()
        }
    return result


# %%
if __name__ == "__main__":
    calib = pd.read_csv("data/calibration/svi/svi.csv")
    calib["date"] = pd.to_datetime(calib["date"])
    calib["T_days"] = (calib["T"] * 252).round().astype(int)

    # iv_rmse = sqrt(dot(w_norm, (iv_pred - iv_mkt)^2)) with per-slice
    # inverse-spread weights normalised to sum to 1 (weighted RMSE).

    calib = calib[calib["T"] * 252 <= 90]
    calib["maturity_cat"] = pd.cut(
        calib["T"] * 252,
        bins=[0, 1, 7, 30, 90],
        labels=["1", "2-7", "8-30", "31-90"],
        right=True,
    )

    # %%
    summary = (
        calib.groupby("maturity_cat")
        .agg(
            bucket_size=("maturity_cat", "size"),
            count_rho_1=("rho", lambda x: (abs(x).round(3) == 1).sum()),
            pct_rho_1=("rho", lambda x: (abs(x).round(3) == 1).mean() * 100),
            count_has_arb=("has_arb", lambda x: x.sum()),
            pct_has_arb=("has_arb", lambda x: x.mean() * 100),
            min_g=("min_g", "min"),
            g_05=("min_g", lambda x: np.nanpercentile(x, 5)),
            g_50=("min_g", lambda x: np.nanpercentile(x, 50)),
            g_95=("min_g", lambda x: np.nanpercentile(x, 95)),
            max_g=("min_g", "max"),
            min_delta_k=("arb_width_k", "min"),
            delta_k_05=("arb_width_k", lambda x: np.nanpercentile(x, 5)),
            delta_k_50=("arb_width_k", lambda x: np.nanpercentile(x, 50)),
            delta_k_95=("arb_width_k", lambda x: np.nanpercentile(x, 95)),
            max_delta_k=("arb_width_k", "max"),
        )
        .round(3)
        .reset_index()
    )

    summary_conditional = (
        calib[calib["has_arb"]]
        .groupby("maturity_cat")
        .agg(
            bucket_size=("maturity_cat", "size"),
            pct_rho_1=("rho", lambda x: (abs(x).round(3) == 1).mean() * 100),
            min_g=("min_g", "min"),
            g_05=("min_g", lambda x: np.nanpercentile(x, 5)),
            g_50=("min_g", lambda x: np.nanpercentile(x, 50)),
            g_95=("min_g", lambda x: np.nanpercentile(x, 95)),
            max_g=("min_g", "max"),
            min_delta_k=("arb_width_k", "min"),
            delta_k_05=("arb_width_k", lambda x: np.nanpercentile(x, 5)),
            delta_k_50=("arb_width_k", lambda x: np.nanpercentile(x, 50)),
            delta_k_95=("arb_width_k", lambda x: np.nanpercentile(x, 95)),
            max_delta_k=("arb_width_k", "max"),
        )
        .round(3)
        .reset_index()
    )
    # %%
    # ========================= ARBITRAGE TESTS =========================
    print("=== SVI — Gatheral g(k) arbitrage check ===")
    print(summary.to_string(index=False))
    print()
    print(summary_conditional.to_string(index=False))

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
    print()
    print(svi_param_summary.to_string(index=False))

    arb_dates  = {}
    rho1_dates = {}
    for _label, _path in [
        ("Mingone (dte7)",  "data/calibration/essvi/dte7.csv"),
        ("Mingone (dte30)", "data/calibration/essvi/dte30.csv"),
        ("Mingone (dte90)", "data/calibration/essvi/dte90.csv"),
        ("Corbetta",        "data/calibration/corbetta/full.csv"),
    ]:
        _summary, _arb_by_date, _rho1_by_date = _essvi_arb_summary(_path)
        arb_dates[_label]  = _arb_by_date
        rho1_dates[_label] = _rho1_by_date
        print(f"\n=== {_label} — Gatheral g(k) arbitrage check ===")
        print(_summary.to_string(index=False))

    # %%
    # ========================= MODEL FITTING =========================
    # ---- Surface-level RMSE: SVI / Corbetta / Mingone ----
    svi_has_arb_by_date = calib.groupby("date")["has_arb"].any().to_dict()
    svi_rho1_by_date    = calib.groupby("date")["rho"].apply(
        lambda x: (x.abs().round(3) == 1).any()
    ).to_dict()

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

    print("\nLoading surfaces for 1DTE / 1-7DTE / 1-30DTE / 1-90DTE windows...")
    sd7  = load_surfaces_dte7()
    sd30 = load_surfaces_dte30()
    sd90 = load_surfaces_dte90()

    corbetta_by_date = _load_essvi_by_date("data/calibration/corbetta/full.csv")
    ming_dte7  = _load_essvi_by_date("data/calibration/essvi/dte7.csv")
    ming_dte30 = _load_essvi_by_date("data/calibration/essvi/dte30.csv")
    ming_dte90 = _load_essvi_by_date("data/calibration/essvi/dte90.csv")

    def _summarise(df_w, window, has_arb_by_date=None, rho1_by_date=None):
        if df_w.empty:
            return None
        arb_mask = (
            df_w["date"].map(has_arb_by_date).fillna(False)
            if has_arb_by_date is not None
            else pd.Series(False, index=df_w.index)
        )
        sub_arb = df_w.loc[arb_mask]
        return {
            "window":        window,
            "n_days":        len(df_w),
            "pct_rho1":      df_w["date"].map(rho1_by_date).fillna(False).mean() * 100
                             if rho1_by_date is not None else np.nan,
            "iv_rmse_gt2pct": (df_w["iv_rmse"] > 0.02).mean()   * 100,
            "iv_rmse_gt2_garb": (sub_arb["iv_rmse"] > 0.02).mean() * 100 if len(sub_arb) else np.nan,
            "iv_rmse_mean":  df_w["iv_rmse"].mean()           * 100,
            "iv_rmse_std":   df_w["iv_rmse"].std()            * 100,
            "iv_rmse_50":    df_w["iv_rmse"].median()          * 100,
            "iv_rmse_95":    df_w["iv_rmse"].quantile(0.95)    * 100,
            "iv_rmse_max":   df_w["iv_rmse"].max()             * 100,
            "prc_rmse_mean": df_w["price_rmse"].mean(),
            "prc_rmse_std":  df_w["price_rmse"].std(),
            "prc_rmse_50":   df_w["price_rmse"].median(),
            "prc_rmse_95":   df_w["price_rmse"].quantile(0.95),
            "prc_rmse_max":  df_w["price_rmse"].max(),
        }

    # SVI: single model across all 4 windows
    svi_rows = []
    for window_label, sd, t_max in [
        ("1DTE",    sd7,  1),
        ("1-7DTE",  sd7,  7),
        ("1-30DTE", sd30, 30),
        ("1-90DTE", sd90, 90),
    ]:
        df_w = _surface_rmse_svi(sd, svi_by_date, t_days_max=t_max)
        row = _summarise(df_w, window_label, svi_has_arb_by_date, svi_rho1_by_date)
        if row:
            svi_rows.append(row)

    # Corbetta: single model across all 4 windows
    corb_rows = []
    for window_label, sd, t_max in [
        ("1DTE",    sd7,  1),
        ("1-7DTE",  sd7,  7),
        ("1-30DTE", sd30, 30),
        ("1-90DTE", sd90, 90),
    ]:
        df_w = _surface_rmse_essvi(sd, corbetta_by_date, t_days_max=t_max)
        row = _summarise(df_w, window_label, arb_dates["Corbetta"], rho1_dates["Corbetta"])
        if row:
            corb_rows.append(row)

    # Mingone: 3 models for 1DTE; corresponding model for 1-7/1-30/1-90
    ming_rows = []
    for model_label, ming_params, ming_arb in [
        ("dte7",  ming_dte7,  arb_dates["Mingone (dte7)"]),
        ("dte30", ming_dte30, arb_dates["Mingone (dte30)"]),
        ("dte90", ming_dte90, arb_dates["Mingone (dte90)"]),
    ]:
        df_w = _surface_rmse_essvi(sd7, ming_params, t_days_max=1)
        row = _summarise(df_w, f"1DTE ({model_label})", ming_arb, rho1_dates[f"Mingone ({model_label})"])
        if row:
            ming_rows.append(row)
    for window_label, sd, t_max, ming_params, ming_label in [
        ("1-7DTE",  sd7,  7,  ming_dte7,  "Mingone (dte7)"),
        ("1-30DTE", sd30, 30, ming_dte30, "Mingone (dte30)"),
        ("1-90DTE", sd90, 90, ming_dte90, "Mingone (dte90)"),
    ]:
        df_w = _surface_rmse_essvi(sd, ming_params, t_days_max=t_max)
        row = _summarise(df_w, window_label, arb_dates[ming_label], rho1_dates[ming_label])
        if row:
            ming_rows.append(row)

    del sd7, sd30, sd90

    print("\n=== SVI — surface-level IV-RMSE and price-RMSE by window ===")
    print(pd.DataFrame(svi_rows).round(4).to_string(index=False))

    print("\n=== Corbetta eSSVI — surface-level IV-RMSE and price-RMSE by window ===")
    print(pd.DataFrame(corb_rows).round(4).to_string(index=False))

    print("\n=== Mingone eSSVI — surface-level IV-RMSE and price-RMSE by window ===")
    print(pd.DataFrame(ming_rows).round(4).to_string(index=False))

# %%

import numpy as np
import pandas as pd
from src.utils.market_data import load_model_params, load_surfaces
import os
from src.stochastic_models.black_scholes.peter_jackel_iv_inverter import (
    peter_jackel_iv_inverter_vec as iv_from_price_vec,
)
from src.stochastic_models.black_scholes.pricer import bs_price
from src.stochastic_models.heston.cos_pricer import sv_pricer_surface
from src.stochastic_models.merton.pricer import jd_pricer_surface
from src.stochastic_models.bates.cos_greeks import svj_pricer_surface
from src.semi_parametric.essvi.model import essvi_sigma
from src.semi_parametric.svi.svi import _svi_iv
from src.utils.calibration_utils import spread_weights as _sw

_SEMI_MODELS = {"essvi", "corbetta", "svi"}
_NO_CALIB_MODELS = {"bs_ss"}

_MODEL_CSV_PATH = {
    "bs": lambda dte: f"data/calibration/bs/dte{dte}.csv",
    "heston": lambda dte: f"data/calibration/heston/dte{dte}.csv",
    "merton": lambda dte: f"data/calibration/merton/dte{dte}.csv",
    "bates": lambda dte: f"data/calibration/bates/dte{dte}.csv",
    "essvi": lambda dte: f"data/calibration/essvi/dte{dte}.csv",
    "corbetta": lambda _: "data/calibration/corbetta/full.csv",
    "svi": lambda _: "data/calibration/svi/svi.csv",
}


def _bs_pricer_surface(groups, sigma):
    total_size = sum(len(g.idx) for g in groups)
    results = np.full(total_size, np.nan)
    for g in groups:
        results[g.idx] = bs_price(
            g.F_flat, g.K_flat, g.t_val, g.r_val, sigma, g.option_type
        )
    return results


def _iv_to_prices(surface, iv_model):
    """Convert per-observation IV to Black-Scholes prices (NaN/non-positive IV → NaN price)."""
    T_arr = np.asarray(surface.T_v)
    F_arr = np.asarray(surface.F)
    K_arr = np.asarray(surface.K)
    r_arr = np.asarray(surface.r)
    ot_arr = np.asarray(surface.option_type)
    prices = np.full(len(T_arr), np.nan)
    valid_iv = np.isfinite(iv_model) & (iv_model > 0)
    for ot in ("call", "put"):
        for T_u in np.unique(T_arr):
            tm = (ot_arr == ot) & (T_arr == T_u) & valid_iv
            if not tm.any():
                continue
            prices[tm] = bs_price(
                F_arr[tm], K_arr[tm], float(T_u), r_arr[tm], iv_model[tm], ot
            )
    return prices


def _model_prices_and_iv(surface, params_dict, model, N_cos=None):
    g = surface.groups

    if model == "bs":
        prices = _bs_pricer_surface(g, params_dict["sigma"])
    elif model == "bs_ss":
        iv_model = np.asarray(surface.sigma_mkt)
        return _iv_to_prices(surface, iv_model), iv_model
    elif model == "heston":
        p = params_dict
        kw = {"N": N_cos} if N_cos is not None else {}
        prices = sv_pricer_surface(
            g, p["sigma"], p["kappa"], p["theta"], p["rho"], p["v0"], **kw
        )
    elif model == "merton":
        p = params_dict
        prices = jd_pricer_surface(
            g, p["sigma"], p["lambda_j"], p["mu_j"], p["delta_j"]
        )
    elif model == "bates":
        p = params_dict
        kw = {"N": N_cos} if N_cos is not None else {}
        prices = svj_pricer_surface(
            g,
            p["v0"],
            p["kappa"],
            p["theta"],
            p["sigma"],
            p["rho"],
            p["lambda_j"],
            p["mu_j"],
            p["delta_j"],
            **kw,
        )

    elif model in ("essvi", "corbetta"):
        T_arr = np.asarray(surface.T_v)
        k_arr = np.asarray(surface.k)
        iv_model = np.full(len(T_arr), np.nan)
        for T_v, (theta, rho, psi) in params_dict.items():
            mask = np.isclose(T_arr, T_v, rtol=0, atol=1e-9)
            if mask.any():
                iv_model[mask] = essvi_sigma(T_v, k_arr[mask], theta, rho, psi)
        return _iv_to_prices(surface, iv_model), iv_model

    elif model == "svi":
        T_arr = np.asarray(surface.T_v)
        k_arr = np.asarray(surface.k)
        iv_model = np.full(len(T_arr), np.nan)
        for T_v, (a, b, rho, m, sigma) in params_dict.items():
            mask = np.isclose(T_arr, T_v, rtol=0, atol=1e-9)
            if mask.any():
                iv_model[mask] = _svi_iv(k_arr[mask], a, b, rho, m, sigma, T_v)
        return _iv_to_prices(surface, iv_model), iv_model

    ivs, _ = iv_from_price_vec(
        prices, surface.F, surface.K, surface.T_v, surface.r, surface.option_type
    )
    return prices, ivs


def _load_semi_params(model, dte):
    """
    Load all per-slice calibration parameters for a semi-parametric model.
    """
    if model == "essvi":
        path, col_T, pcols = (
            f"data/calibration/essvi/dte{dte}.csv",
            "T_v",
            ("theta", "rho", "psi"),
        )
    elif model == "corbetta":
        path, col_T, pcols = (
            "data/calibration/corbetta/full.csv",
            "T_v",
            ("theta", "rho", "psi"),
        )
    elif model == "svi":
        path, col_T, pcols = (
            "data/calibration/svi/svi.csv",
            "T",
            ("a", "b", "rho", "m", "sigma"),
        )
    else:
        raise ValueError(f"Not a semi-parametric model: {model}")

    if not os.path.exists(path):
        return {}

    df = pd.read_csv(path, parse_dates=["date"])
    if model == "svi" and "success" in df.columns:
        df = df[df["success"]]

    result = {}
    for date, grp in df.groupby("date"):
        T_vals = grp[col_T].astype(float).values
        p_vals = grp[list(pcols)].astype(float).values
        result[date] = {float(T): tuple(p) for T, p in zip(T_vals, p_vals)}
    return result


def fit_summary_sw(surfaces, model, dte, dte1=False, dates=None, N_cos=None):
    """
    Spread-weighted per-slice IV-RMSE summary — the ONLY function used for table generation.
    """
    t_cutoff = 1 / 252 if dte1 else None
    semi_params = _load_semi_params(model, dte) if model in _SEMI_MODELS else None

    daily_iv_rmse, daily_pr_rmse = [], []
    rel_pr_err = []
    n_opt_total = 0
    n_opt_iv_ok = 0
    n_days = 0

    day_iter = dates if dates is not None else surfaces.keys()

    for day in day_iter:
        if day not in surfaces:
            continue
        if semi_params is not None:
            if day not in semi_params:
                continue
            params = semi_params[day]
        elif model in _NO_CALIB_MODELS:
            params = {}
        else:
            try:
                params = load_model_params(day, model, dte)
            except (KeyError, FileNotFoundError):
                continue

        surface = surfaces[day]
        mp, miv = _model_prices_and_iv(surface, params, model, N_cos=N_cos)
        T_arr = np.asarray(surface.T_v)
        mkt_iv = np.asarray(surface.sigma_mkt)
        mkt_pr = np.asarray(surface.market_prices)
        iv_sp = np.asarray(surface.iv_spread)

        t_mask = (
            (T_arr <= t_cutoff + 1e-9)
            if t_cutoff is not None
            else np.ones(len(T_arr), dtype=bool)
        )
        if not t_mask.any():
            continue

        slice_iv_rmses = []
        for T_u in np.unique(T_arr[t_mask]):
            s_mask = t_mask & (np.abs(T_arr - T_u) < 1e-9)
            eiv = (miv - mkt_iv)[s_mask]
            iv_ok = np.isfinite(eiv)
            if not iv_ok.any():
                continue
            w = _sw(iv_sp[s_mask][iv_ok])
            slice_iv_rmses.append(float(np.sqrt(np.dot(w, eiv[iv_ok] ** 2))))

        if not slice_iv_rmses:
            continue

        mkt_pr_t = mkt_pr[t_mask]
        epr = (mp - mkt_pr)[t_mask]
        pr_ok = np.isfinite(epr)
        if not pr_ok.any():
            continue

        daily_iv_rmse.append(float(np.mean(slice_iv_rmses)))
        daily_pr_rmse.append(float(np.sqrt(np.mean(epr[pr_ok] ** 2))))

        rel_ok = pr_ok & (mkt_pr_t > 0)
        if rel_ok.any():
            rel_pr_err.append(np.abs(epr[rel_ok]) / mkt_pr_t[rel_ok])

        iv_ok_all = np.isfinite((miv - mkt_iv)[t_mask])
        n_opt_total += int(t_mask.sum())
        n_opt_iv_ok += int(iv_ok_all.sum())
        n_days += 1

    if not daily_iv_rmse:
        path = _MODEL_CSV_PATH.get(
            model, lambda d: f"data/calibration/{model}/dte{d}.csv"
        )(dte)
        raise RuntimeError(
            f"No valid observations for model='{model}', dte={dte}, dte1={dte1}. "
            f"Check that {path} exists."
        )

    def _dist(lst):
        a = np.asarray(lst, dtype=float)
        a = a[np.isfinite(a)]
        return (
            float(np.mean(a)),
            float(np.percentile(a, 50)),
            float(np.percentile(a, 95)),
            float(np.max(a)),
            float(np.std(a, ddof=1)),
        )

    iv_mean, iv_p50, iv_p95, iv_max, iv_std = _dist(daily_iv_rmse)
    pr_mean, pr_p50, pr_p95, pr_max, pr_std = _dist(daily_pr_rmse)
    cov = 100.0 * n_opt_iv_ok / n_opt_total if n_opt_total > 0 else np.nan

    rel_arr = np.concatenate(rel_pr_err) if rel_pr_err else np.array([])
    if rel_arr.size:
        rel_err_mean = float(np.mean(rel_arr))
        rel_err_p50 = float(np.median(rel_arr))
        rel_err_p95 = float(np.percentile(rel_arr, 95))
    else:
        rel_err_mean = rel_err_p50 = rel_err_p95 = np.nan

    global_ = pd.DataFrame(
        [
            {
                "n_days": n_days,
                "iv_rmse_mean": iv_mean,
                "iv_rmse_p50": iv_p50,
                "iv_rmse_p95": iv_p95,
                "iv_rmse_max": iv_max,
                "iv_rmse_std": iv_std,
                "pr_rmse_mean": pr_mean,
                "pr_rmse_p50": pr_p50,
                "pr_rmse_p95": pr_p95,
                "pr_rmse_max": pr_max,
                "pr_rmse_std": pr_std,
                "rel_err_mean": rel_err_mean,
                "rel_err_p50": rel_err_p50,
                "rel_err_p95": rel_err_p95,
                "iv_coverage": cov,
            }
        ]
    )
    return global_


def _print_table(rows, label):
    df = pd.DataFrame(rows)
    print(f"\n\n{'='*80}\n{label}\n{'='*80}")
    for dte in DTES:
        sub = df[df["dte"] == dte].set_index("model").reindex(ORDER).dropna(how="all")
        print(f"\nDTE={dte}:")
        print(
            f"  {'Model':<10} {'iv_mean':>7} {'iv_p50':>7} {'iv_p95':>7} {'iv_max':>7} {'iv_std':>7}"
            f" | {'pr_mean':>7} {'pr_p50':>7} {'pr_p95':>7} {'pr_max':>7} {'pr_std':>7}"
            f" | {'rel_mean':>8} {'rel_p50':>8} {'rel_p95':>8} | {'cov':>6}"
        )
        for m in ORDER:
            if m not in sub.index:
                continue
            r = sub.loc[m]

            def f(v):
                return f"{float(v):.2f}"

            print(
                f"  {m:<10} {f(r['iv_mean']):>7} {f(r['iv_p50']):>7} {f(r['iv_p95']):>7}"
                f" {f(r['iv_max']):>7} {f(r['iv_std']):>7}"
                f" | {f(r['pr_mean']):>7} {f(r['pr_p50']):>7} {f(r['pr_p95']):>7}"
                f" {f(r['pr_max']):>7} {f(r['pr_std']):>7}"
                f" | {f(r['rel_mean']):>8} {f(r['rel_p50']):>8} {f(r['rel_p95']):>8} | {float(r['cov']):>6.2f}"
            )


# %%
def _calibrate_bs(surfaces_dict, dte):
    """
    Analytical BS calibration: minimize spread-weighted IV-RMSE over a single flat sigma per day.
    The solution is the spread-weighted mean of market IVs (same objective as other models).
    """
    os.makedirs("data/calibration/bs", exist_ok=True)
    rows = []
    for day, surface in surfaces_dict.items():
        w = surface.weights
        iv = surface.sigma_mkt
        valid = np.isfinite(iv) & (iv > 0)
        w_v = w[valid]
        sigma = float(np.dot(w_v / w_v.sum(), iv[valid]))
        rows.append({"date": day, "sigma": sigma})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    path = f"data/calibration/bs/dte{dte}.csv"
    df.to_csv(path, index=False)
    return path


_MODEL_DISPLAY = {
    "bs": "BS",
    "bs_ss": "BS_SS",
    "merton": "Merton",
    "heston": "Heston",
    "bates": "Bates",
    "essvi": "Mingone",
    "corbetta": "Corbetta",
    "svi": "SVI",
}

if __name__ == "__main__":
    MODELS = ["bs", "bs_ss", "merton", "heston", "bates", "svi", "corbetta", "essvi"]
    DTES = [1, 7, 30]
    DISP = {**_MODEL_DISPLAY, "essvi": "Mingone"}

    rows_full, rows_1dte = [], []

    for dte in DTES:
        surfaces = load_surfaces(f"data/surfaces/surface_dict_dte{dte}.pkl")
        print(f"\n--- DTE={dte}  ({len(surfaces)} days) ---", flush=True)

        bs_path = f"data/calibration/bs/dte{dte}.csv"
        if not os.path.exists(bs_path):
            _calibrate_bs(surfaces, dte)

        # shared dates: intersection of all parametric models
        all_dates = {}
        for m in MODELS:
            if m in _NO_CALIB_MODELS:
                all_dates[m] = set(surfaces.keys())
                continue
            path = _MODEL_CSV_PATH.get(m, lambda _: "")(dte)
            all_dates[m] = (
                set(pd.to_datetime(pd.read_csv(path, usecols=["date"])["date"]))
                if path and os.path.exists(path)
                else set()
            )
        parametric = [m for m in ["bs", "merton", "heston", "bates"] if all_dates[m]]
        shared = (
            set.intersection(*[all_dates[m] for m in parametric])
            if parametric
            else set()
        )

        for model in MODELS:
            if not all_dates[model]:
                print(
                    f"  {DISP.get(model, model)}: skipped (no calibration)", flush=True
                )
                continue
            dates_use = (
                shared
                if (model not in _SEMI_MODELS and model not in _NO_CALIB_MODELS)
                else None
            )
            for dte1, bucket in [(False, rows_full), (True, rows_1dte)]:
                try:
                    g = fit_summary_sw(surfaces, model, dte, dte1=dte1, dates=dates_use)
                except RuntimeError as e:
                    print(f"  {DISP.get(model, model)} dte1={dte1}: {e}", flush=True)
                    continue
                r = g.iloc[0]
                bucket.append(
                    {
                        "dte": dte,
                        "model": DISP.get(model, model),
                        "iv_mean": round(r["iv_rmse_mean"] * 100, 2),
                        "iv_p50": round(r["iv_rmse_p50"] * 100, 2),
                        "iv_p95": round(r["iv_rmse_p95"] * 100, 2),
                        "iv_max": round(r["iv_rmse_max"] * 100, 2),
                        "iv_std": round(r["iv_rmse_std"] * 100, 2),
                        "pr_mean": round(r["pr_rmse_mean"], 2),
                        "pr_p50": round(r["pr_rmse_p50"], 2),
                        "pr_p95": round(r["pr_rmse_p95"], 2),
                        "pr_max": round(r["pr_rmse_max"], 2),
                        "pr_std": round(r["pr_rmse_std"], 2),
                        "rel_mean": round(r["rel_err_mean"] * 100, 2),
                        "rel_p50": round(r["rel_err_p50"] * 100, 2),
                        "rel_p95": round(r["rel_err_p95"] * 100, 2),
                        "cov": round(r["iv_coverage"], 2),
                    }
                )
            print(f"  {DISP.get(model, model)} done", flush=True)

    ORDER = ["BS", "BS_SS", "Merton", "Heston", "Bates", "SVI", "Corbetta", "Mingone"]

    _print_table(rows_full, "FULL SURFACE (spread-weighted per-slice IV-RMSE)")
    _print_table(rows_1dte, "1DTE ONLY   (spread-weighted per-slice IV-RMSE)")

    os.makedirs("data/diagnostics/tables", exist_ok=True)
    pd.DataFrame(rows_full).to_csv(
        "data/diagnostics/tables/fit_summary_surface_sw.csv", index=False
    )
    pd.DataFrame(rows_1dte).to_csv(
        "data/diagnostics/tables/fit_summary_1dte_sw.csv", index=False
    )
    print(
        "\nTables written to data/diagnostics/tables/fit_summary_{surface,1dte}_sw.csv"
    )

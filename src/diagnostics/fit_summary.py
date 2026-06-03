# %%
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

_SEMI_MODELS = {"essvi", "corbetta", "svi"}

_MODEL_CSV_PATH = {
    "bs":       lambda dte: f"data/calibration/bs/dte{dte}.csv",
    "heston":   lambda dte: f"data/calibration/heston/dte{dte}.csv",
    "merton":   lambda dte: f"data/calibration/merton/dte{dte}.csv",
    "bates":    lambda dte: f"data/calibration/bates/dte{dte}.csv",
    "essvi":    lambda dte: f"data/calibration/essvi/dte{dte}.csv",
    "corbetta": lambda _:   "data/calibration/corbetta/full.csv",
    "svi":      lambda _:   "data/calibration/lsc/lsc_raw.csv",
}


def _bs_pricer_surface(groups, sigma):
    total_size = sum(len(g.idx) for g in groups)
    results = np.full(total_size, np.nan)
    for g in groups:
        results[g.idx] = bs_price(g.F_flat, g.K_flat, g.t_val, g.r_val, sigma, g.option_type)
    return results


def _iv_to_prices(surface, iv_model):
    """Convert per-observation IV to Black-Scholes prices (NaN/non-positive IV → NaN price)."""
    T_arr  = np.asarray(surface.T_v)
    F_arr  = np.asarray(surface.F)
    K_arr  = np.asarray(surface.K)
    r_arr  = np.asarray(surface.r)
    ot_arr = np.asarray(surface.option_type)
    prices  = np.full(len(T_arr), np.nan)
    valid_iv = np.isfinite(iv_model) & (iv_model > 0)
    for ot in ("call", "put"):
        for T_u in np.unique(T_arr):
            tm = (ot_arr == ot) & (T_arr == T_u) & valid_iv
            if not tm.any():
                continue
            prices[tm] = bs_price(F_arr[tm], K_arr[tm], float(T_u), r_arr[tm], iv_model[tm], ot)
    return prices


def _model_prices_and_iv(surface, params_dict, model):
    g = surface.groups

    if model == "bs":
        prices = _bs_pricer_surface(g, params_dict["sigma"])
    elif model == "heston":
        p = params_dict
        prices = sv_pricer_surface(
            g, p["sigma"], p["kappa"], p["theta"], p["rho"], p["v0"]
        )
    elif model == "merton":
        p = params_dict
        prices = jd_pricer_surface(
            g, p["sigma"], p["lambda_j"], p["mu_j"], p["delta_j"]
        )
    elif model == "bates":
        p = params_dict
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


def common_dates(models, dte):
    """Return the set of dates calibrated for ALL models at a given dte."""
    date_sets = []
    for model in models:
        if model not in _MODEL_CSV_PATH:
            return set()
        path = _MODEL_CSV_PATH[model](dte)
        if not os.path.exists(path):
            return set()
        dates = set(pd.to_datetime(pd.read_csv(path, usecols=["date"])["date"]))
        date_sets.append(dates)
    return set.intersection(*date_sets)


def _load_semi_params(model, dte):
    """
    Load all per-slice calibration parameters for a semi-parametric model.
    Returns {date: {T_v: params_tuple}}.

    essvi/corbetta: params_tuple = (theta, rho, psi)
    svi:           params_tuple = (a, b, rho, m, sigma)
    """
    if model == "essvi":
        path, col_T, pcols = (
            f"data/calibration/essvi/dte{dte}.csv", "T_v", ("theta", "rho", "psi")
        )
    elif model == "corbetta":
        path, col_T, pcols = (
            "data/calibration/corbetta/full.csv", "T_v", ("theta", "rho", "psi")
        )
    elif model == "svi":
        path, col_T, pcols = (
            "data/calibration/lsc/lsc_raw.csv", "T", ("a", "b", "rho", "m", "sigma")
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


def fit_summary(surfaces, model, dte, dte1=False, dates=None):
    """
    surfaces : {date: Surface}
    model    : "bs" | "heston" | "merton" | "bates" | "essvi" | "corbetta" | "svi"
    dte      : 7 | 30 | 90
    dte1     : if True evaluate only T_v <= 1/252 options

    Returns
    -------
    by_bucket : DataFrame  [moneyness_cat,
                            iv_rmse_{mean,p50,p95}, iv_std (pooled),
                            pr_rmse_{mean,p50,p95}, pr_std (pooled),
                            iv_coverage, pct_n]
    global_   : DataFrame  [n_days,
                            iv_rmse_{mean,p50,p95,max}, iv_std (pooled),
                            pr_rmse_{mean,p50,p95,max}, pr_std (pooled),
                            iv_coverage]
    RMSE distribution stats are over per-day values; std is pooled across all observations.
    """
    bins   = [0, 0.95, 0.98, 1.02, 1.05, np.inf]
    labels = ["deep_otm_put", "otm_put", "atm", "otm_call", "deep_otm_call"]
    t_cutoff = 1 / 252 if dte1 else None

    semi_params = _load_semi_params(model, dte) if model in _SEMI_MODELS else None

    all_err_iv, all_err_price, all_cat = [], [], []
    daily_rmse_iv, daily_rmse_price = [], []
    daily_bucket_iv = {lbl: [] for lbl in labels}   # per-bucket daily IV-RMSE
    daily_bucket_pr = {lbl: [] for lbl in labels}   # per-bucket daily price RMSE
    n_days = 0

    day_iter = dates if dates is not None else surfaces.keys()

    for day in day_iter:
        if day not in surfaces:
            continue

        if semi_params is not None:
            if day not in semi_params:
                continue
            params = semi_params[day]
        else:
            try:
                params = load_model_params(day, model, dte)
            except (KeyError, FileNotFoundError):
                continue

        surface = surfaces[day]
        model_prices, model_iv = _model_prices_and_iv(surface, params, model)

        err_iv    = model_iv - surface.sigma_mkt
        err_price = model_prices - surface.market_prices

        t_mask = (
            surface.T_v <= t_cutoff + 1e-9
            if t_cutoff is not None
            else np.ones(len(surface.F), dtype=bool)
        )
        valid_price = np.isfinite(err_price) & t_mask
        if not valid_price.any():
            continue

        n_days += 1
        day_iv    = err_iv[valid_price]
        day_price = err_price[valid_price]
        iv_ok_day = np.isfinite(day_iv)
        if iv_ok_day.any():
            daily_rmse_iv.append(float(np.sqrt(np.mean(day_iv[iv_ok_day] ** 2))))
        daily_rmse_price.append(float(np.sqrt(np.mean(day_price ** 2))))

        cat_day = np.asarray(pd.cut(surface.K / surface.F, bins=bins, labels=labels), dtype=str)[valid_price]
        for lbl in labels:
            lbl_mask  = cat_day == lbl
            if not lbl_mask.any():
                continue
            e_iv_lbl  = day_iv[lbl_mask]
            e_pr_lbl  = day_price[lbl_mask]
            iv_ok_lbl = np.isfinite(e_iv_lbl)
            if iv_ok_lbl.any():
                daily_bucket_iv[lbl].append(float(np.sqrt(np.mean(e_iv_lbl[iv_ok_lbl] ** 2))))
            daily_bucket_pr[lbl].append(float(np.sqrt(np.mean(e_pr_lbl ** 2))))

        all_err_iv.append(day_iv)
        all_err_price.append(day_price)
        all_cat.append(cat_day)

    if not all_err_iv:
        path = _MODEL_CSV_PATH.get(model, lambda d: f"data/calibration/{model}/dte{d}.csv")(dte)
        raise RuntimeError(
            f"No valid observations for model='{model}', dte={dte}, dte1={dte1}. "
            f"Check that {path} exists."
        )

    err_iv    = np.concatenate(all_err_iv)
    err_price = np.concatenate(all_err_price)
    cat       = np.concatenate(all_cat)
    total_n   = len(err_iv)

    def _dist(lst):
        a = np.asarray(lst, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) == 0:
            return np.nan, np.nan, np.nan, np.nan
        return (float(np.mean(a)), float(np.percentile(a, 50)),
                float(np.percentile(a, 95)), float(np.max(a)))

    iv_ok = np.isfinite(err_iv)
    iv_mean, iv_p50, iv_p95, iv_max = _dist(daily_rmse_iv)
    pr_mean, pr_p50, pr_p95, pr_max = _dist(daily_rmse_price)

    global_ = pd.DataFrame([{
        "n_days":       n_days,
        "iv_rmse_mean": iv_mean, "iv_rmse_p50": iv_p50,
        "iv_rmse_p95":  iv_p95,  "iv_rmse_max":  iv_max,
        "iv_std":       float(np.std(err_iv[iv_ok])) if iv_ok.any() else np.nan,
        "pr_rmse_mean": pr_mean, "pr_rmse_p50": pr_p50,
        "pr_rmse_p95":  pr_p95,  "pr_rmse_max":  pr_max,
        "pr_std":       float(np.std(err_price)),
        "iv_coverage":  100.0 * iv_ok.sum() / total_n,
    }])

    rows = []
    for lbl in labels:
        mask    = cat == lbl
        if not mask.any():
            continue
        e_iv    = err_iv[mask]
        e_p     = err_price[mask]
        iv_ok_b = np.isfinite(e_iv)
        iv_mean, iv_p50, iv_p95, _ = _dist(daily_bucket_iv[lbl])
        pr_mean, pr_p50, pr_p95, _ = _dist(daily_bucket_pr[lbl])
        rows.append({
            "moneyness_cat": lbl,
            "iv_rmse_mean":  iv_mean, "iv_rmse_p50": iv_p50, "iv_rmse_p95": iv_p95,
            "iv_std":        float(np.std(e_iv[iv_ok_b])) if iv_ok_b.any() else np.nan,
            "pr_rmse_mean":  pr_mean, "pr_rmse_p50": pr_p50, "pr_rmse_p95": pr_p95,
            "pr_std":        float(np.std(e_p)),
            "iv_coverage":   100.0 * iv_ok_b.sum() / mask.sum(),
            "pct_n":         mask.sum() / total_n,
        })

    return pd.DataFrame(rows), global_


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


# ---------------------------------------------------------------------------
# Per-model corner attractor documentation and detection
#
# A "corner attractor" is a local optimum where one or more parameters are
# pressed against their bounds, producing a degenerate model that is nearly
# indistinguishable from a simpler baseline on the observed surface. DE and
# L-BFGS-B can both converge here; once reached they propagate via warm-start.
# ---------------------------------------------------------------------------

CORNER_ATTRACTORS = {
    "bs": [],  # single parameter -- no degenerate corners possible

    "merton": [
        {
            "name": "near_bs",
            "label": "near-BS approximation",
            "description": (
                "lambda near lower bound, mu_J near lower bound (<= -0.80 + 5% range), "
                "sigma_J near upper bound (>= 0.80 - 5% range). Jump block adds zero "
                "net skew; model collapses to a shifted BS. Identified empirically "
                "in Nov-Dec 2022 low-vol 0DTE cluster. DE finds this attractor from "
                "random initialization on flat surfaces regardless of iteration count."
            ),
        },
    ],

    "heston": [
        {
            "name": "constant_vol",
            "label": "constant-vol degeneracy",
            "description": (
                "kappa -> upper bound (>= 19.6 for bounds [0.1, 20]): mean-reversion so "
                "fast that variance snaps to theta instantly; stochastic vol reduces to "
                "a constant. CONFIRMED STRUCTURAL at SW window -- cold-start DE "
                "converges here with ratio ~= 1.00 vs warm-start."
            ),
        },
        {
            "name": "vanishing_variance",
            "label": "vanishing variance",
            "description": (
                "v0 and theta both near lower bound (~= 5e-4): near-zero variance "
                "state. Model produces near-zero option prices. Less common than "
                "constant-vol; typically seen when surface has very short maturity "
                "and unusually low realized vol."
            ),
        },
    ],

    "bates": [
        {
            "name": "jump_absent",
            "label": "jump-absent (Heston limit)",
            "description": (
                "lambda near lower bound (~= 0) with mu_J or sigma_J at any bound: jump "
                "intensity so low the jump block is irrelevant; Bates reduces to "
                "Heston. Mirror of Merton near-BS corner. Identified in LW window "
                "diagnostics (warm-start trap, ratio <= 0.465 vs cold-start)."
            ),
        },
        {
            "name": "saturated_jump",
            "label": "saturated-jump (diffusion limit)",
            "description": (
                "lambda near upper bound (~= 5 jumps/yr) with sigma_J near lower bound and "
                "|mu_J| < 0.01: very frequent near-zero jumps approximate a "
                "continuous diffusion -- adds variance but no skew or kurtosis. "
                "Identified in LW window diagnostics (ratio <= 0.748 vs cold-start)."
            ),
        },
        {
            "name": "heston_component",
            "label": "Heston-component degeneracy",
            "description": (
                "kappa within Bates SV block -> upper bound, or v0 and theta both -> lower "
                "bound, while jump block is otherwise healthy. Less critical in "
                "practice but can co-occur with jump-absent corner and propagate "
                "via warm-start."
            ),
        },
    ],
}


def flag_corners(df, model, eps=0.02):
    """
    Annotate a calibration DataFrame with corner-basin boolean columns.

    One column per known corner: ``corner_{name}``. Columns are added only for
    the relevant model; other models return the DataFrame unchanged.

    Parameters
    ----------
    df : pd.DataFrame
        One row per calibration day, columns matching the model's param names.
    model : str
        ``"bs"`` | ``"merton"`` | ``"heston"`` | ``"bates"``.
    eps : float
        Fractional tolerance for near-bound detection (default 0.02 = 2%).

    Returns
    -------
    pd.DataFrame
        Copy of *df* with added corner flag columns.
    """
    from src.global_variables import MERTON_BOUNDS, HESTON_BOUNDS, BATES_BOUNDS

    def _near_lo(col, lo, hi):
        return (df[col] - lo) < eps * (hi - lo)

    def _near_hi(col, lo, hi):
        return (hi - df[col]) < eps * (hi - lo)

    def _near_bd(col, lo, hi):
        return _near_lo(col, lo, hi) | _near_hi(col, lo, hi)

    df = df.copy()

    if model == "merton":
        lam_lo, lam_hi = MERTON_BOUNDS[1]
        mu_lo,  mu_hi  = MERTON_BOUNDS[2]
        dlt_lo, dlt_hi = MERTON_BOUNDS[3]
        df["corner_near_bs"] = (
            _near_lo("lambda_j", lam_lo, lam_hi)
            & _near_lo("mu_j",    mu_lo,  mu_hi)
            & _near_hi("delta_j", dlt_lo, dlt_hi)
        )

    elif model == "heston":
        kap_lo, kap_hi = HESTON_BOUNDS[1]
        v0_lo,  v0_hi  = HESTON_BOUNDS[4]
        th_lo,  th_hi  = HESTON_BOUNDS[2]
        df["corner_constant_vol"] = _near_hi("kappa", kap_lo, kap_hi)
        df["corner_vanishing_variance"] = (
            _near_lo("v0",    v0_lo, v0_hi)
            & _near_lo("theta", th_lo, th_hi)
        )

    elif model == "bates":
        lam_lo, lam_hi = BATES_BOUNDS[5]
        mu_lo,  mu_hi  = BATES_BOUNDS[6]
        dlt_lo, dlt_hi = BATES_BOUNDS[7]
        kap_lo, kap_hi = BATES_BOUNDS[1]
        v0_lo,  v0_hi  = BATES_BOUNDS[0]
        th_lo,  th_hi  = BATES_BOUNDS[2]
        df["corner_jump_absent"] = (
            _near_lo("lambda_j", lam_lo, lam_hi)
            & (
                _near_bd("mu_j",    mu_lo,  mu_hi)
                | _near_bd("delta_j", dlt_lo, dlt_hi)
            )
        )
        df["corner_saturated_jump"] = (
            _near_hi("lambda_j", lam_lo, lam_hi)
            & _near_lo("delta_j", dlt_lo, dlt_hi)
            & (df["mu_j"].abs() < 0.01)
        )
        df["corner_heston_component"] = (
            _near_hi("kappa", kap_lo, kap_hi)
            | (
                _near_lo("v0",    v0_lo, v0_hi)
                & _near_lo("theta", th_lo, th_hi)
            )
        )

    return df


_MODEL_DISPLAY = {
    "bs": "BS", "merton": "Merton", "heston": "Heston", "bates": "Bates",
    "essvi": "Mingone", "corbetta": "Corbetta", "svi": "SVI",
}

if __name__ == "__main__":
    models = ["bs", "merton", "heston", "bates", "essvi", "corbetta", "svi"]
    for dte in [7, 30, 90]:
        surfaces = load_surfaces(f"data/surfaces/surface_dict_dte{dte}.pkl")
        n_opts = sum(len(s.F) for s in surfaces.values())
        print(f"\n=== DTE={dte}  days={len(surfaces)}  options={n_opts:,} ===")

        bs_path = f"data/calibration/bs/dte{dte}.csv"
        if not os.path.exists(bs_path):
            bs_path = _calibrate_bs(surfaces, dte)
            print(f"  BS calibrated -> {bs_path}")

        all_dates = {}
        for model in models:
            path = _MODEL_CSV_PATH.get(model, lambda _: "")(dte)
            if path and os.path.exists(path):
                all_dates[model] = set(
                    pd.to_datetime(pd.read_csv(path, usecols=["date"])["date"])
                )
            else:
                all_dates[model] = set()

        parametric = [m for m in ["bs", "merton", "heston", "bates"] if all_dates[m]]
        shared = set.intersection(*[all_dates[m] for m in parametric]) if parametric else set()

        for model in models:
            if not all_dates[model]:
                print(f"\n  [{_MODEL_DISPLAY.get(model, model)}] skipped — no calibration file for dte={dte}")
                continue
            model_shared = shared & all_dates[model] if model in _SEMI_MODELS else shared
            for dte1, label in [(False, "full"), (True, "1DTE")]:
                try:
                    bucket, glob = fit_summary(surfaces, model, dte, dte1=dte1, dates=model_shared)
                except RuntimeError as e:
                    print(f"\n  [{_MODEL_DISPLAY.get(model, model)}] {label}: {e}")
                    continue
                name = _MODEL_DISPLAY.get(model, model)
                print(f"\nmodel={name}  dte={dte}  sample={label}  n_days={glob['n_days'].iloc[0]}")
                print(glob.to_string(index=False))
                print(bucket.to_string(index=False))
# %%

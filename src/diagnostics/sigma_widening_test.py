"""
Item 4 (extended): σ_v upper-bound widening test — Heston Win B.

Two modes:
  --mode warm   L-BFGS-B warm start from the existing DE solution (fast).
  --mode de     Full DE under σ_ub=5.0 on bound-saturating days (definitive).

The warm-start mode already ran and showed frac_at_bound=0% with σ_ub=5.0,
mean ΔRMSE=+0.18pp (widening makes things slightly worse). But it was
susceptible to local-minima traps (L-BFGS-B misses the basin found by DE).

The DE mode runs the same global search that the production calibrator uses,
so if σ would genuinely want to exceed 4.0, DE will find it.

Run from project root:
    python -m src.diagnostics.sigma_widening_test --mode warm
    python -m src.diagnostics.sigma_widening_test --mode de
"""

import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.utils.market_data import load_surfaces_dte30
from src.stochastic_models.heston.calibration import HestonCalibrator
from src.global_variables import HESTON_BOUNDS, HESTON_OPTI_MAX_ITER, HESTON_OPTI_TOL

TABLES = "data/diagnostics/tables"
SIGMA_UBS = [4.0, 5.0, 7.0]
N_DAYS = 8


def _rmse_iv(cal, params, surface):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model_iv = cal.price_surface(params, surface.groups, IV=True)
    resid = model_iv - surface.sigma_mkt
    finite = np.isfinite(resid)
    return float(np.sqrt(np.mean(resid[finite] ** 2)))


# ── warm-start mode ───────────────────────────────────────────────────────────

def _warm_calibrate(cal, x0, args, sigma_ub):
    new_bounds = list(HESTON_BOUNDS)
    new_bounds[0] = (new_bounds[0][0], sigma_ub)
    x0_clipped = np.clip(x0, [b[0] for b in new_bounds], [b[1] for b in new_bounds])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(
            cal.objective, x0_clipped, args=args, method="L-BFGS-B",
            bounds=new_bounds,
            options={"maxiter": HESTON_OPTI_MAX_ITER, "ftol": HESTON_OPTI_TOL},
        )
    return res.x, float(res.fun)


def run_warm(test_dates, surfaces, params_df):
    cal = HestonCalibrator()
    rows = []
    for date in test_dates:
        if date not in surfaces:
            continue
        surface = surfaces[date]
        base_row = params_df.loc[date]
        x0 = np.array([base_row.sigma, base_row.kappa, base_row.theta, base_row.rho, base_row.v0])
        args = cal._surface_data(surface)

        print(f"\n  {date.date()}  original σ={base_row.sigma:.4f}  κ={base_row.kappa:.3f}  rmse_iv={base_row.rmse_iv*100:.3f}pp")
        for ub in SIGMA_UBS:
            params_opt, _ = _warm_calibrate(cal, x0, args, ub)
            rmse_iv = _rmse_iv(cal, params_opt, surface)
            at_bound = params_opt[0] >= ub * (1 - 0.01)
            print(f"    σ_ub={ub:.1f} → σ={params_opt[0]:.4f}  κ={params_opt[1]:.3f}"
                  f"  RMSE_iv={rmse_iv*100:.3f}pp  {'[AT BOUND]' if at_bound else '[interior]'}")
            rows.append({"date": date, "mode": "warm", "sigma_ub": ub,
                         "sigma": float(params_opt[0]), "kappa": float(params_opt[1]),
                         "rmse_iv_pp": rmse_iv * 100, "at_bound": bool(at_bound)})
    return pd.DataFrame(rows)


# ── DE mode ───────────────────────────────────────────────────────────────────

def _de_calibrate(cal, args, sigma_ub, x0_hint=None):
    """Full DE with σ_ub, using production DE logic."""
    new_bounds = list(HESTON_BOUNDS)
    new_bounds[0] = (new_bounds[0][0], sigma_ub)
    # Temporarily override bounds on the calibrator
    orig_bounds = cal.bounds
    cal.bounds = new_bounds
    try:
        de_x, de_rmse = cal._de_batch(args, x0=x0_hint)
        # Polish with L-BFGS-B
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(cal.objective, de_x, args=args, method="L-BFGS-B",
                           bounds=new_bounds,
                           options={"maxiter": HESTON_OPTI_MAX_ITER, "ftol": HESTON_OPTI_TOL})
        if res.fun < de_rmse:
            de_x = res.x
    finally:
        cal.bounds = orig_bounds
    return de_x


def run_de(test_dates, surfaces, params_df):
    cal = HestonCalibrator()
    rows = []
    for date in test_dates:
        if date not in surfaces:
            continue
        surface = surfaces[date]
        base_row = params_df.loc[date]
        x0_hint = np.array([base_row.sigma, base_row.kappa, base_row.theta, base_row.rho, base_row.v0])
        args = cal._surface_data(surface)

        print(f"\n  {date.date()}  original σ={base_row.sigma:.4f}  κ={base_row.kappa:.3f}  rmse_iv={base_row.rmse_iv*100:.3f}pp")

        for ub in [4.0, 5.0]:
            params_opt = _de_calibrate(cal, args, sigma_ub=ub, x0_hint=x0_hint)
            rmse_iv = _rmse_iv(cal, params_opt, surface)
            at_bound = params_opt[0] >= ub * (1 - 0.01)
            print(f"    σ_ub={ub:.1f} [DE] → σ={params_opt[0]:.4f}  κ={params_opt[1]:.3f}"
                  f"  RMSE_iv={rmse_iv*100:.3f}pp  {'[AT BOUND]' if at_bound else '[interior]'}")
            rows.append({"date": date, "mode": "de", "sigma_ub": ub,
                         "sigma": float(params_opt[0]), "kappa": float(params_opt[1]),
                         "rmse_iv_pp": rmse_iv * 100, "at_bound": bool(at_bound)})
    return pd.DataFrame(rows)


# ── shared setup ──────────────────────────────────────────────────────────────

def _select_test_dates(params_df):
    sigma_ub = HESTON_BOUNDS[0][1]
    saturated = params_df[params_df["sigma"] >= sigma_ub * 0.98].sort_index()
    print(f"  {len(saturated)} bound-saturating days (σ ≥ {sigma_ub*0.98:.2f})")
    n = len(saturated)
    if n <= N_DAYS:
        return saturated.index.tolist()
    idx = np.linspace(0, n - 1, N_DAYS, dtype=int)
    return saturated.index[idx].tolist()


def _print_summary(df, label):
    print(f"\n── Summary ({label}) ──────────────────────────────────────────")
    for ub in df["sigma_ub"].unique():
        sub = df[df["sigma_ub"] == ub]
        print(f"  σ_ub={ub:.1f}  frac_at_bound={sub['at_bound'].mean():.2f}"
              f"  mean_RMSE={sub['rmse_iv_pp'].mean():.3f}pp"
              f"  mean_σ={sub['sigma'].mean():.4f}")
    ref = df[df["sigma_ub"] == 4.0][["date", "rmse_iv_pp"]].rename(columns={"rmse_iv_pp": "ref"})
    for ub in [5.0, 7.0]:
        sub_u = df[df["sigma_ub"] == ub]
        if sub_u.empty:
            continue
        merged = ref.merge(sub_u[["date", "rmse_iv_pp"]], on="date")
        delta = (merged["rmse_iv_pp"] - merged["ref"]).mean()
        print(f"  Mean ΔRMSE (σ_ub={ub:.1f} − 4.0): {delta:+.4f}pp")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["warm", "de"], default="warm")
    args = parser.parse_args()

    print("Loading Win B calibration results...")
    params_df = pd.read_csv("data/calibration/heston/dte30.csv")
    params_df["date"] = pd.to_datetime(params_df["date"])
    params_df = params_df.set_index("date")

    test_dates = _select_test_dates(params_df)
    print(f"  Test dates: {[d.date() for d in test_dates]}")

    print("\nLoading dte30 surface pickle (~261 MB)...")
    surfaces = load_surfaces_dte30()

    if args.mode == "warm":
        df = run_warm(test_dates, surfaces, params_df)
        tag = "warm"
    else:
        df = run_de(test_dates, surfaces, params_df)
        tag = "de"

    out = f"{TABLES}/sigma_widening_{tag}.csv"
    df.to_csv(out, index=False)
    _print_summary(df, label=args.mode)
    print(f"\n  Full table → {out}")

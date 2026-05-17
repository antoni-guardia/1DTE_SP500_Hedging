"""
Tier-1 diagnostics for N=4096 Heston calibration.

Tasks
-----
1. Headline fit quality   — IV-RMSE by (window, DTE bucket)
2. Parameter stability    — median day-to-day % change per parameter
3. Bounds-hitting         — fraction of days within 1% of each bound
4. 1DTE fit quality       — Win B: mean/std residual + time-series plot
5. Provenance             — written as # comment header in every CSV

Run from project root:
    python -m src.diagnostics.tier1_heston

Task 1 requires residuals_heston_dte{7,30,90}.csv (re-pricing output).
Run residuals_diagnostics for windows A and C first if not yet available:
    python -m src.diagnostics.residuals_diagnostics --model heston --window A
    python -m src.diagnostics.residuals_diagnostics --model heston --window C
Window B (dte30) is assumed already present.
"""

import os
import datetime
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.market_data import load_vix_data
from src.global_variables import (
    HESTON_BOUNDS, HESTON_N_SUM, HESTON_L,
    HESTON_OPTI_MAX_ITER, HESTON_OPTI_TOL,
)

TABLES = "data/diagnostics/tables/heston"
FIGS   = "figures/heston"
os.makedirs(TABLES, exist_ok=True)
os.makedirs(FIGS,   exist_ok=True)

# ── provenance ────────────────────────────────────────────────────────────────

RUN_DATE  = datetime.date.today().isoformat()
OBJ       = "IV-RMSE (vol units)"
PARAM_NAMES = ["sigma", "kappa", "theta", "rho", "v0"]
BOUNDS_STR  = (
    "sigma=[0.01,4.0] kappa=[0.10,20.0] theta=[5e-4,0.5] "
    "rho=[-0.95,0.95] v0=[5e-4,1.0]"
)

def _prov(*source_csvs):
    return (
        f"# generated: {RUN_DATE}\n"
        f"# source: {', '.join(source_csvs)}\n"
        f"# N={HESTON_N_SUM}  L={HESTON_L}\n"
        f"# bounds: {BOUNDS_STR}\n"
        f"# objective: {OBJ}\n"
    )

def _write(path, df, *source_csvs):
    prov = _prov(*source_csvs)
    with open(path, "w") as f:
        f.write(prov)
        df.to_csv(f, index=False)
    print(f"  saved {path}")


# ── helpers ───────────────────────────────────────────────────────────────────

WINDOWS = [("A", 7), ("B", 30), ("C", 90)]
BOUNDS_DICT = dict(zip(PARAM_NAMES, HESTON_BOUNDS))


def _load_params(dte):
    df = pd.read_csv(f"data/calibration/heston/dte{dte}.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def _strip(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.4)


# ══════════════════════════════════════════════════════════════════════════════
# Task 1 — Headline fit quality
# ══════════════════════════════════════════════════════════════════════════════

DTE_BUCKETS = [(1, 1, "1DTE"), (2, 7, "2-7DTE"), (8, 30, "8-30DTE")]


def task1_rmse_by_dte():
    print("\n[Task 1] Headline fit quality — IV-RMSE by (window, DTE bucket)")
    rows = []
    available = []

    for label, dte in WINDOWS:
        csv = f"data/diagnostics/tables/residuals_heston_dte{dte}.csv"
        if not os.path.exists(csv):
            print(f"  SKIP Win {label}: {csv} not found — run residuals_diagnostics first")
            continue
        available.append(f"data/calibration/heston/dte{dte}.csv")
        res = pd.read_csv(csv)
        for lo, hi, bname in DTE_BUCKETS:
            mask = (res["dte_approx"] >= lo) & (res["dte_approx"] <= hi)
            sub  = res.loc[mask, "resid"]
            if len(sub) == 0:
                continue
            rows.append({
                "window":            label,
                "dte_bucket":        bname,
                "n_obs":             len(sub),
                "rmse_pp":           round(float(np.sqrt(np.mean(sub**2))) * 100, 4),
                "median_residual_pp":round(float(np.median(sub)) * 100, 4),
            })

    if not rows:
        print("  No residuals found — skipping Task 1.")
        return

    tbl = pd.DataFrame(rows)
    _write(f"{TABLES}/heston_rmse_by_dte.csv", tbl, *available)
    print("\n[Task 1] Results:")
    print(tbl.to_string(index=False))
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# Task 2 — Parameter stability
# ══════════════════════════════════════════════════════════════════════════════

def task2_param_stability():
    print("\n[Task 2] Parameter stability — median day-to-day % change")
    rows = []
    for label, dte in WINDOWS:
        df = _load_params(dte)
        src = f"data/calibration/heston/dte{dte}.csv"
        for p in PARAM_NAMES:
            x = df[p].values.astype(float)
            pct = np.abs(np.diff(x)) / (np.abs(x[:-1]) + 1e-12)
            median_pct = float(np.nanmedian(pct)) * 100
            p95_pct    = float(np.nanpercentile(pct, 95)) * 100
            rows.append({
                "window":           label,
                "dte_max":          dte,
                "param":            p,
                "median_daily_pct": round(median_pct, 3),
                "p95_daily_pct":    round(p95_pct, 3),
                "flag_gt10pct":     median_pct > 10.0,
            })

    tbl = pd.DataFrame(rows)
    src_csvs = [f"data/calibration/heston/dte{d}.csv" for _, d in WINDOWS]
    _write(f"{TABLES}/heston_param_stability.csv", tbl, *src_csvs)

    flagged = tbl[tbl["flag_gt10pct"]]
    print(f"\n[Task 2] {len(flagged)} / {len(tbl)} (param, window) combos with median daily change > 10%:")
    if len(flagged):
        print(flagged[["window", "param", "median_daily_pct", "p95_daily_pct"]].to_string(index=False))
    else:
        print("  None flagged.")
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# Task 3 — Bounds-hitting
# ══════════════════════════════════════════════════════════════════════════════

def task3_bounds_hitting():
    print("\n[Task 3] Bounds-hitting — fraction within 1% of each bound")
    rows = []
    for label, dte in WINDOWS:
        df = _load_params(dte)
        n  = len(df)
        for p in PARAM_NAMES:
            lb, ub = BOUNDS_DICT[p]
            tol    = 0.01 * (ub - lb)
            fl = float((df[p] <= lb + tol).sum()) / n
            fu = float((df[p] >= ub - tol).sum()) / n
            rows.append({
                "window":  label,
                "dte_max": dte,
                "param":   p,
                "lb":      lb,
                "ub":      ub,
                "frac_lb": round(fl, 4),
                "frac_ub": round(fu, 4),
                "flagged": fl > 0.05 or fu > 0.05,
            })

    tbl = pd.DataFrame(rows)
    src_csvs = [f"data/calibration/heston/dte{d}.csv" for _, d in WINDOWS]
    _write(f"{TABLES}/heston_bounds_hitting.csv", tbl, *src_csvs)

    flagged = tbl[tbl["flagged"]]
    print(f"\n[Task 3] {len(flagged)} / {len(tbl)} combos flagged (>5%):")
    if len(flagged):
        print(flagged[["window", "param", "frac_lb", "frac_ub"]].to_string(index=False))
    else:
        print("  None flagged.")
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# Task 4 — 1DTE fit quality (Win B)
# ══════════════════════════════════════════════════════════════════════════════

def task4_1dte_quality():
    print("\n[Task 4] 1DTE fit quality — Window B")

    opts_csv  = "data/diagnostics/tables/per_option_1dte_residuals.csv"
    daily_csv = "data/diagnostics/tables/daily_1dte_residuals.csv"
    src       = "data/calibration/heston/dte30.csv"

    if not os.path.exists(opts_csv):
        print(f"  SKIP: {opts_csv} not found — run run_items_3_1 first")
        return

    opts  = pd.read_csv(opts_csv,  parse_dates=["date"])
    daily = pd.read_csv(daily_csv, parse_dates=["date"])

    # Merge VIX
    vix = load_vix_data()[["date", "vix"]].set_index("date")
    daily = daily.set_index("date")
    daily["vix_level"] = vix["vix"]
    daily = daily.reset_index()

    # Per-day: std from per-option residuals
    std_by_day = (
        opts.groupby("date")["resid_pp"]
        .std()
        .rename("std_residual_pp")
        .reset_index()
    )
    daily = daily.merge(std_by_day, on="date", how="left")

    out_daily = daily[["date", "n_opts", "mean_resid_pp", "std_residual_pp", "rmse_pp", "vix_level"]].copy()
    _write(f"{TABLES}/heston_1dte_quality_B.csv", out_daily, src)

    # Summary
    m  = daily["mean_resid_pp"]
    frac_within_2pp = float(((m > -2) & (m < 2)).mean())

    summary = pd.DataFrame([{
        "stat":              "N=4096",
        "n_days":            len(daily),
        "mean_pp":           round(float(m.mean()), 3),
        "median_pp":         round(float(m.median()), 3),
        "std_pp":            round(float(m.std()), 3),
        "p5_pp":             round(float(m.quantile(0.05)), 3),
        "p95_pp":            round(float(m.quantile(0.95)), 3),
        "frac_negative":     round(float((m < 0).mean()), 3),
        "frac_within_2pp":   round(frac_within_2pp, 3),
    }])
    _write(f"{TABLES}/heston_1dte_bias_summary.csv", summary, src)

    print(f"\n[Task 4] Summary ({len(daily)} days):")
    print(f"  mean      = {m.mean():+.3f} pp")
    print(f"  median    = {m.median():+.3f} pp")
    print(f"  std       = {m.std():.3f} pp")
    print(f"  p5 / p95  = {m.quantile(0.05):+.3f} / {m.quantile(0.95):+.3f} pp")
    print(f"  frac < 0  = {(m < 0).mean():.3f}")
    print(f"  frac |mean| < 2pp = {frac_within_2pp:.3f}")

    # Time-series plot with VIX overlay
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)

    ax = axes[0]
    ax.axhline(0,  color="k", lw=0.6, ls="--")
    ax.axhline(2,  color="grey", lw=0.5, ls=":")
    ax.axhline(-2, color="grey", lw=0.5, ls=":")
    ax.plot(daily["date"], daily["mean_resid_pp"], color="C0", lw=0.8, alpha=0.85)
    ax.fill_between(daily["date"], daily["mean_resid_pp"], 0,
                    where=(daily["mean_resid_pp"] < 0), color="C3", alpha=0.15)
    ax.fill_between(daily["date"], daily["mean_resid_pp"], 0,
                    where=(daily["mean_resid_pp"] > 0), color="C0", alpha=0.15)
    ax.set_ylabel("Mean 1DTE residual (pp)")
    ax.set_title("Heston Win B — daily mean 1DTE residual  (model − market IV)")
    _strip(ax)

    ax2 = axes[1]
    ax2.plot(daily["date"], daily["vix_level"], color="C1", lw=0.8, alpha=0.85)
    ax2.set_ylabel("VIX")
    ax2.set_xlabel("Date")
    _strip(ax2)

    fig.tight_layout()
    fname = f"{FIGS}/heston_1dte_residual_ts_B.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}")

    # Skew decomposition: resid_pp ~ α + β·k per day
    slopes, intercepts, dates_out = [], [], []
    for date, grp in opts.groupby("date"):
        if len(grp) < 10:
            continue
        k   = grp["k"].values
        r   = grp["resid_pp"].values
        k_c = k - k.mean()
        beta  = np.dot(k_c, r) / (np.dot(k_c, k_c) + 1e-12)
        alpha = r.mean() - beta * k.mean()
        slopes.append(beta)
        intercepts.append(alpha)
        dates_out.append(date)

    beta_arr  = np.array(slopes)
    alpha_arr = np.array(intercepts)

    skew_daily = pd.DataFrame({
        "date":          dates_out,
        "alpha_pp":      alpha_arr.round(4),
        "beta_pp_per_k": beta_arr.round(4),
    })
    _write(f"{TABLES}/heston_1dte_skew_decomp_daily.csv", skew_daily, src)

    skew_summary = pd.DataFrame([{
        "n_days":          len(beta_arr),
        "alpha_mean_pp":   round(float(alpha_arr.mean()), 3),
        "alpha_median_pp": round(float(np.median(alpha_arr)), 3),
        "alpha_std_pp":    round(float(alpha_arr.std()), 3),
        "frac_alpha_gt0":  round(float((alpha_arr > 0).mean()), 3),
        "beta_mean":       round(float(beta_arr.mean()), 3),
        "beta_median":     round(float(np.median(beta_arr)), 3),
        "beta_std":        round(float(beta_arr.std()), 3),
        "frac_beta_gt0":   round(float((beta_arr > 0).mean()), 3),
    }])
    _write(f"{TABLES}/heston_1dte_skew_summary.csv", skew_summary, src)

    print(f"\n[Task 4 skew]  α: mean={alpha_arr.mean():+.3f}  median={np.median(alpha_arr):+.3f}  frac>0={(alpha_arr>0).mean():.3f}")
    print(f"               β: mean={beta_arr.mean():+.3f}  median={np.median(beta_arr):+.3f}  frac>0={(beta_arr>0).mean():.3f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(beta_arr, bins=50, color="C0", alpha=0.75, edgecolor="white")
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.axvline(float(np.median(beta_arr)), color="C3", lw=1.5,
               label=f"median β = {np.median(beta_arr):+.1f}")
    ax.set_xlabel(r"$\hat\beta$ (pp per unit $k$)  —  N=4096")
    ax.set_ylabel("Days")
    ax.set_title("Heston Win B — per-day 1DTE residual slope β (N=4096)")
    ax.legend(frameon=False)
    _strip(ax)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/heston_1dte_beta_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIGS}/heston_1dte_beta_hist.png")

    return daily, skew_summary


# ══════════════════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== Tier-1 Heston diagnostics (N=4096) ===")
    print(f"    N={HESTON_N_SUM}  L={HESTON_L}  obj={OBJ}")
    print(f"    bounds: {BOUNDS_STR}")

    task1_rmse_by_dte()
    task2_param_stability()
    task3_bounds_hitting()
    task4_1dte_quality()

    print("\n=== DONE ===")
    print(f"Tables → {TABLES}/")
    print(f"Figs   → {FIGS}/")
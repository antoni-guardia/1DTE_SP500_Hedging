"""
Calibration sanity-check suite — Sections 1-9 (no re-pricing required).

Covers:
  1a. Parameter time-series plots (6 model×window combos)
  1b. Bounds-hitting table
  1c. Day-to-day relative jumps
  1d. Cross-window theta consistency (Heston)
  2.  Feller condition  2κθ − σ² daily + by VIX regime
  3.  Merton pathologies (jump-vanish / BS-collapse)
  4.  In-sample IV-RMSE distributions (histograms + time series)
  5.  IV-RMSE by VIX tercile
  6.  Required plot: ρ time series, Heston Window B
  7.  Filter waterfall (re-applies filter steps to raw merged data)
  8.  Forward-price cross-sectional dispersion
  9.  Qualifying maturities and option counts per day

Run from project root:
    python -m src.diagnostics.calibration_diagnostics

Residuals-by-moneyness (requires re-pricing):
    python -m src.diagnostics.residuals_diagnostics
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.utils.market_data import load_vix_data
from src.global_variables import HESTON_BOUNDS, MERTON_BOUNDS

TABLES      = "data/diagnostics/tables"
FIGS        = "figures"
FIGS_HESTON = "figures/heston"
FIGS_MERTON = "figures/merton"
for _d in (TABLES, FIGS, FIGS_HESTON, FIGS_MERTON):
    os.makedirs(_d, exist_ok=True)

WINDOWS = [("A", 7), ("B", 30), ("C", 90)]

HESTON_PARAMS = ["sigma", "kappa", "theta", "rho", "v0"]
MERTON_PARAMS = ["sigma", "lambda_j", "mu_j", "delta_j"]

HESTON_BOUNDS_DICT = dict(zip(HESTON_PARAMS, HESTON_BOUNDS))
MERTON_BOUNDS_DICT = dict(zip(MERTON_PARAMS, MERTON_BOUNDS))

PARAM_LABELS = {
    "sigma":    r"$\nu$ (vol-of-vol)",
    "kappa":    r"$\kappa$ (mean-reversion)",
    "theta":    r"$\theta$ (long-run var)",
    "rho":      r"$\rho$ (correlation)",
    "v0":       r"$v_0$ (initial var)",
    "lambda_j": r"$\lambda$ (jump intensity)",
    "mu_j":     r"$\mu_J$ (mean jump)",
    "delta_j":  r"$\delta_J$ (jump vol)",
}


# ── data loading ──────────────────────────────────────────────────────────────

def load_all():
    vix = load_vix_data()[["date", "vix", "vix_cat"]]
    dfs = {}
    for model in ["heston", "merton"]:
        for label, dte in WINDOWS:
            df = pd.read_csv(f"data/calibration/{model}/dte{dte}.csv")
            df["date"] = pd.to_datetime(df["date"])
            df = df.merge(vix, on="date", how="left")
            df["window"] = label
            df["dte_max"] = dte
            dfs[(model, label)] = df
    return dfs


# ── plot helpers ──────────────────────────────────────────────────────────────

def _fmt_date_axis(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.figure.autofmt_xdate(rotation=0, ha="center")


def _strip(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.4)


# ══════════════════════════════════════════════════════════════════════════════
# 1a. Parameter time-series
# ══════════════════════════════════════════════════════════════════════════════

def plot_param_timeseries(dfs):
    for model, params, bounds_dict in [
        ("heston", HESTON_PARAMS, HESTON_BOUNDS_DICT),
        ("merton", MERTON_PARAMS, MERTON_BOUNDS_DICT),
    ]:
        for label, dte in WINDOWS:
            df = dfs[(model, label)].sort_values("date")
            n = len(params)
            fig, axes = plt.subplots(n, 1, figsize=(10, 2.2 * n), sharex=True)
            fig.suptitle(
                f"{model.capitalize()} — Window {label} (DTE ≤ {dte})",
                fontsize=11,
            )
            for ax, p in zip(axes, params):
                lb, ub = bounds_dict[p]
                tol = 0.01 * (ub - lb)
                ax.plot(df["date"], df[p], lw=0.8, color="C0")
                ax.axhline(lb, color="r", lw=0.6, ls="--", alpha=0.5)
                ax.axhline(ub, color="r", lw=0.6, ls="--", alpha=0.5)
                ax.axhspan(lb, lb + tol, color="r", alpha=0.12)
                ax.axhspan(ub - tol, ub, color="r", alpha=0.12)
                ax.set_ylabel(PARAM_LABELS[p], fontsize=8)
                _strip(ax)
                _fmt_date_axis(ax)
            axes[-1].set_xlabel("Date")
            fig.tight_layout()
            fig_dir = FIGS_HESTON if model == "heston" else FIGS_MERTON
            fig.savefig(
                f"{fig_dir}/param_ts_{model}_dte{dte}.png", dpi=150, bbox_inches="tight"
            )
            plt.close(fig)
            print(f"  saved {fig_dir}/param_ts_{model}_dte{dte}.png")


# ══════════════════════════════════════════════════════════════════════════════
# 1b. Bounds-hitting table
# ══════════════════════════════════════════════════════════════════════════════

def compute_bounds_hitting(dfs):
    rows = []
    for model, params, bounds_dict in [
        ("heston", HESTON_PARAMS, HESTON_BOUNDS_DICT),
        ("merton", MERTON_PARAMS, MERTON_BOUNDS_DICT),
    ]:
        for label, dte in WINDOWS:
            df = dfs[(model, label)]
            for p in params:
                lb, ub = bounds_dict[p]
                tol = 0.01 * (ub - lb)
                n = len(df)
                frac_lb = (df[p] <= lb + tol).sum() / n
                frac_ub = (df[p] >= ub - tol).sum() / n
                rows.append({
                    "model":    model,
                    "window":   label,
                    "dte_max":  dte,
                    "param":    p,
                    "lb":       lb,
                    "ub":       ub,
                    "frac_lb":  round(frac_lb, 4),
                    "frac_ub":  round(frac_ub, 4),
                    "flagged":  frac_lb > 0.05 or frac_ub > 0.05,
                })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(f"{TABLES}/bounds_hitting.csv", index=False)
    flagged = tbl[tbl["flagged"]]
    print(f"\n[1b] Bounds-hitting: {len(flagged)} / {len(tbl)} combos flagged (>5%)")
    if len(flagged):
        print(flagged[["model", "window", "param", "frac_lb", "frac_ub"]].to_string(index=False))
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# 1c. Day-to-day relative jumps
# ══════════════════════════════════════════════════════════════════════════════

def compute_daily_jumps(dfs):
    rows = []
    for model, params in [("heston", HESTON_PARAMS), ("merton", MERTON_PARAMS)]:
        for label, dte in WINDOWS:
            df = dfs[(model, label)].sort_values("date")
            for p in params:
                x = df[p].values.astype(float)
                jump = np.abs(np.diff(x)) / (np.abs(x[:-1]) + 1e-12)
                rows.append({
                    "model":       model,
                    "window":      label,
                    "dte_max":     dte,
                    "param":       p,
                    "median_pct":  round(float(np.nanmedian(jump)) * 100, 2),
                    "p95_pct":     round(float(np.nanpercentile(jump, 95)) * 100, 2),
                    "p99_pct":     round(float(np.nanpercentile(jump, 99)) * 100, 2),
                    "noisy":       float(np.nanmedian(jump)) > 0.05,
                })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(f"{TABLES}/daily_jumps.csv", index=False)
    noisy = tbl[tbl["noisy"]]
    print(f"\n[1c] Daily jumps: {len(noisy)} combos with median daily jump > 5%")
    if len(noisy):
        print(noisy[["model", "window", "param", "median_pct", "p95_pct"]].to_string(index=False))
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# 1d. Cross-window theta consistency
# ══════════════════════════════════════════════════════════════════════════════

def plot_theta_cross_window(dfs):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    colors = {"A": "C0", "B": "C1", "C": "C2"}
    for label, dte in WINDOWS:
        df = dfs[("heston", label)].sort_values("date")
        ax.plot(df["date"], df["theta"], lw=0.9, color=colors[label],
                label=f"Window {label} (DTE≤{dte})")
    ax.set_ylabel(r"$\theta$ (long-run variance)")
    ax.set_xlabel("Date")
    ax.legend(frameon=False)
    _strip(ax)
    _fmt_date_axis(ax)
    fig.tight_layout()
    fig.savefig(f"{FIGS_HESTON}/theta_cross_window.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIGS_HESTON}/theta_cross_window.png")

    base = dfs[("heston", "A")][["date", "theta"]].rename(columns={"theta": "theta_A"})
    mid  = dfs[("heston", "B")][["date", "theta"]].rename(columns={"theta": "theta_B"})
    wide = dfs[("heston", "C")][["date", "theta"]].rename(columns={"theta": "theta_C"})
    m = base.merge(mid, on="date").merge(wide, on="date")
    cols = ["theta_A", "theta_B", "theta_C"]
    m["theta_range"] = m[cols].max(axis=1) - m[cols].min(axis=1)
    pct_severe = (m["theta_range"] > 0.05).mean()
    print(f"\n[1d] θ cross-window: {pct_severe:.1%} of days have θ_max − θ_min > 0.05")
    m.to_csv(f"{TABLES}/theta_cross_window.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Feller condition  2κθ − σ²
# ══════════════════════════════════════════════════════════════════════════════

def compute_feller(dfs):
    rows = []
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    fig.suptitle(r"Feller condition: $2\kappa\theta - \nu^2$", fontsize=11)

    for ax, (label, dte) in zip(axes, WINDOWS):
        df = dfs[("heston", label)].sort_values("date").copy()
        df["feller"] = 2 * df["kappa"] * df["theta"] - df["sigma"] ** 2
        df["holds"] = df["feller"] > 0

        ax.plot(df["date"], df["feller"], lw=0.7, color="C0")
        ax.axhline(0, color="r", lw=0.9, ls="--")
        ax.fill_between(df["date"], df["feller"], 0,
                        where=(~df["holds"]), color="r", alpha=0.18, label="Violated")
        ax.set_ylabel(f"Win {label}", fontsize=9)
        _strip(ax)
        _fmt_date_axis(ax)

        row = {"window": label, "dte_max": dte,
               "frac_holds_all": round(df["holds"].mean(), 4)}
        for cat in ["low", "normal", "high"]:
            sub = df[df["vix_cat"] == cat]["holds"]
            row[f"frac_holds_{cat}"] = round(sub.mean(), 4) if len(sub) else float("nan")
        rows.append(row)
        print(f"\n[2] Feller Window {label}: holds {df['holds'].mean():.1%} overall  "
              f"| low={row.get('frac_holds_low', float('nan')):.1%}  "
              f"normal={row.get('frac_holds_normal', float('nan')):.1%}  "
              f"high={row.get('frac_holds_high', float('nan')):.1%}")

    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(f"{FIGS_HESTON}/feller_timeseries.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIGS_HESTON}/feller_timeseries.png")

    tbl = pd.DataFrame(rows)
    tbl.to_csv(f"{TABLES}/feller_condition.csv", index=False)
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# 3. Merton pathologies
# ══════════════════════════════════════════════════════════════════════════════

def compute_merton_pathologies(dfs):
    rows = []
    fig, axes = plt.subplots(3, 3, figsize=(14, 7), sharex=True)
    param_cols = ["lambda_j", "mu_j", "delta_j"]
    col_titles = [r"$\lambda$ (intensity)", r"$\mu_J$ (mean jump)", r"$\delta_J$ (jump vol)"]

    for row_i, (label, dte) in enumerate(WINDOWS):
        df = dfs[("merton", label)].sort_values("date").copy()

        # Pathology 1: λ→0 with exploding jump size — jump effectively vanishes
        p1 = (df["lambda_j"] < 0.05) & (
            (df["mu_j"].abs() > 0.15) | (df["delta_j"] > 0.20)
        )
        # Pathology 2: λ→large with tiny jumps — collapses to BS
        p2 = (df["lambda_j"] > 5.0) & (df["delta_j"] < 0.05)

        rows.append({
            "window": label, "dte_max": dte,
            "frac_jump_vanish": round(float(p1.mean()), 4),
            "frac_bs_collapse":  round(float(p2.mean()), 4),
            "frac_lambda_lt005": round(float((df["lambda_j"] < 0.05).mean()), 4),
            "frac_lambda_gt5":   round(float((df["lambda_j"] > 5.0).mean()), 4),
        })
        print(f"\n[3] Merton Win {label}: "
              f"jump_vanish={p1.mean():.1%}  bs_collapse={p2.mean():.1%}")

        for col_i, p in enumerate(param_cols):
            ax = axes[row_i, col_i]
            ax.plot(df["date"], df[p], lw=0.7, color="C0")
            if row_i == 0:
                ax.set_title(col_titles[col_i], fontsize=9)
            ax.set_ylabel(f"Win {label}", fontsize=8)
            _strip(ax)
            _fmt_date_axis(ax)

    fig.suptitle("Merton jump parameters — daily time series", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{FIGS_MERTON}/merton_pathologies.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIGS_MERTON}/merton_pathologies.png")

    tbl = pd.DataFrame(rows)
    tbl.to_csv(f"{TABLES}/merton_pathologies.csv", index=False)
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# 4. IV-RMSE distributions
# ══════════════════════════════════════════════════════════════════════════════

def plot_rmse_distributions(dfs):
    fig, axes = plt.subplots(2, 3, figsize=(14, 6), sharey=False)
    model_colors = {"heston": "C0", "merton": "C1"}

    for row_i, model in enumerate(["heston", "merton"]):
        for col_i, (label, dte) in enumerate(WINDOWS):
            ax = axes[row_i, col_i]
            rmse_pct = dfs[(model, label)]["rmse_iv"] * 100
            ax.hist(rmse_pct, bins=40, color=model_colors[model], alpha=0.7, edgecolor="none")
            med = rmse_pct.median()
            ax.axvline(med, color="k", lw=1.2, ls="--", label=f"med={med:.2f}%")
            ax.set_title(f"{model.capitalize()} Win {label} (DTE≤{dte})", fontsize=9)
            ax.set_xlabel("IV-RMSE (%)")
            ax.legend(frameon=False, fontsize=8)
            _strip(ax)

    fig.suptitle("In-sample IV-RMSE distribution", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/rmse_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIGS}/rmse_hist.png")

    # Required: Heston Window B time series
    df = dfs[("heston", "B")].sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(df["date"], df["rmse_iv"] * 100, lw=0.8, color="C0")
    ax.set_ylabel("IV-RMSE (%)")
    ax.set_xlabel("Date")
    ax.set_title("Heston — Window B (DTE≤30) — daily IV-RMSE")
    _strip(ax)
    _fmt_date_axis(ax)
    fig.tight_layout()
    fig.savefig(f"{FIGS_HESTON}/rmse_ts_heston_dte30.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIGS_HESTON}/rmse_ts_heston_dte30.png")


# ══════════════════════════════════════════════════════════════════════════════
# 5. RMSE by VIX tercile
# ══════════════════════════════════════════════════════════════════════════════

def compute_rmse_by_regime(dfs):
    rows = []
    for model in ["heston", "merton"]:
        for label, dte in WINDOWS:
            df = dfs[(model, label)]
            for cat in ["low", "normal", "high"]:
                sub = df[df["vix_cat"] == cat]["rmse_iv"] * 100
                if len(sub) == 0:
                    continue
                rows.append({
                    "model":       model,
                    "window":      label,
                    "dte_max":     dte,
                    "vix_cat":     cat,
                    "n_days":      len(sub),
                    "median_rmse": round(float(sub.median()), 4),
                    "mean_rmse":   round(float(sub.mean()), 4),
                    "p95_rmse":    round(float(sub.quantile(0.95)), 4),
                })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(f"{TABLES}/rmse_by_regime.csv", index=False)
    print(f"\n[5] RMSE by regime:")
    print(tbl[["model", "window", "vix_cat", "median_rmse", "p95_rmse"]].to_string(index=False))
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# 6. Required: ρ time series, Heston Window B
# ══════════════════════════════════════════════════════════════════════════════

def plot_rho_timeseries(dfs):
    df = dfs[("heston", "B")].sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(df["date"], df["rho"], lw=0.8, color="C0")
    ax.axhline(-0.95, color="r", lw=0.6, ls="--", alpha=0.6, label="bound (±0.95)")
    ax.axhline(0.95,  color="r", lw=0.6, ls="--", alpha=0.6)
    ax.set_ylabel(r"$\rho$")
    ax.set_xlabel("Date")
    ax.set_title(r"Heston — Window B (DTE≤30) — $\rho$ time series")
    ax.legend(frameon=False, fontsize=8)
    _strip(ax)
    _fmt_date_axis(ax)
    fig.tight_layout()
    fig.savefig(f"{FIGS_HESTON}/rho_ts_heston_dte30.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIGS_HESTON}/rho_ts_heston_dte30.png")

    lb_hits = (df["rho"] <= -0.95 + 0.01 * 1.90).mean()
    ub_hits = (df["rho"] >= 0.95 - 0.01 * 1.90).mean()
    print(f"\n[6] ρ bounds: lb_hits={lb_hits:.1%}  ub_hits={ub_hits:.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. Filter waterfall (from raw merged data)
# ══════════════════════════════════════════════════════════════════════════════

def _load_merged():
    """Load and return (op, n_raw) from the raw merged parquet — shared by
    sections 7 (filter waterfall) and 8 (forward stability)."""
    from src.data_preprocessing.cleaning import load_data
    print("\n  Loading data/merged/spx_options.parquet (~454 MB)...")
    op, n_raw = load_data()
    return op, n_raw


def compute_filter_waterfall(op, n_raw):
    from src.data_preprocessing.cleaning import (
        apply_basic_filters,
        compute_features,
        filter_otm,
        filter_intrinsic,
    )
    steps = [("1_raw", n_raw, op["date"].nunique())]

    op = apply_basic_filters(op)
    steps.append(("2_basic_filters", len(op), op["date"].nunique()))

    op = compute_features(op)
    op = filter_otm(op)
    steps.append(("3_otm_filter", len(op), op["date"].nunique()))

    op = filter_intrinsic(op)
    steps.append(("4_intrinsic_filter", len(op), op["date"].nunique()))

    wf = pd.DataFrame(steps, columns=["step", "n_records", "n_days"])
    wf["pct_retained"] = wf["n_records"] / n_raw

    per_day = (
        op.groupby(["date", "dte_bucket"])
        .size()
        .reset_index(name="n_opts")
    )
    bucket_summary = (
        per_day.groupby("dte_bucket")["n_opts"]
        .agg(
            n_days="count",
            median_opts="median",
            p5_opts=lambda x: x.quantile(0.05),
            p95_opts=lambda x: x.quantile(0.95),
            frac_lt30=lambda x: (x < 30).mean(),
        )
        .round(1)
        .reset_index()
    )

    wf.to_csv(f"{TABLES}/filter_waterfall.csv", index=False)
    bucket_summary.to_csv(f"{TABLES}/filter_dte_counts.csv", index=False)
    print("\n  Filter waterfall:")
    print(wf.to_string(index=False))
    print("\n  Options per day by DTE bucket (after all filters):")
    print(bucket_summary.to_string(index=False))
    return wf, bucket_summary


# ══════════════════════════════════════════════════════════════════════════════
# 8. Forward-price candidate dispersion (corrected)
# ══════════════════════════════════════════════════════════════════════════════

def compute_forward_stability(op_merged):
    """Measure dispersion of PCP candidate forwards before the median is taken.

    F_cand = K + exp(r_OM * T_d) * (C_mid - P_mid)  for each matched pair.
    std(F_cand) within a (date, exdate) slice is the meaningful signal.
    The cleaned surface stores only the final median F, so we need the raw
    merged data here.
    """
    print("\n[8] Computing PCP forward candidate dispersion...")
    calls = op_merged[op_merged["option_type"] == "call"][
        ["date", "exdate", "K", "mid_price", "best_bid", "r_OM", "T_d"]
    ].rename(columns={"mid_price": "C_mid", "best_bid": "C_bid"})

    puts = op_merged[op_merged["option_type"] == "put"][
        ["date", "exdate", "K", "mid_price", "best_bid"]
    ].rename(columns={"mid_price": "P_mid", "best_bid": "P_bid"})

    pairs = calls.merge(puts, on=["date", "exdate", "K"])
    pairs = pairs[(pairs["C_bid"] > 0) & (pairs["P_bid"] > 0)]
    pairs["F_cand"] = (
        pairs["K"]
        + np.exp(pairs["r_OM"] * pairs["T_d"]) * (pairs["C_mid"] - pairs["P_mid"])
    )

    disp = (
        pairs.groupby(["date", "exdate"])["F_cand"]
        .agg(n_pairs="count", F_median="median", F_std="std")
        .reset_index()
    )
    disp["rel_std_pct"] = disp["F_std"] / disp["F_median"].clip(lower=1.0) * 100

    summary = (
        disp.groupby("date")
        .agg(
            n_maturities=("exdate", "count"),
            median_F_std=("F_std", "median"),
            p95_F_std=("F_std", lambda x: x.quantile(0.95)),
            median_rel_std_pct=("rel_std_pct", "median"),
            p95_rel_std_pct=("rel_std_pct", lambda x: x.quantile(0.95)),
        )
        .reset_index()
    )

    print(f"  median daily σ(F_cand): {summary['median_F_std'].median():.3f}")
    print(f"  median daily σ/F:       {summary['median_rel_std_pct'].median():.4f}%")

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(summary["date"], summary["median_F_std"], lw=0.8, color="C0",
                 label="median σ(F_cand)")
    axes[0].plot(summary["date"], summary["p95_F_std"], lw=0.6, color="C1",
                 alpha=0.6, label="p95 σ(F_cand)")
    axes[0].set_ylabel("σ(F_cand) across PCP pairs ($)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("PCP forward candidate dispersion per maturity per day")
    _strip(axes[0])

    axes[1].plot(summary["date"], summary["median_rel_std_pct"], lw=0.8, color="C0")
    axes[1].set_ylabel("σ(F_cand) / F  (%)")
    axes[1].set_xlabel("Date")
    _strip(axes[1])
    _fmt_date_axis(axes[1])

    fig.tight_layout()
    fig.savefig(f"{FIGS}/forward_stability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    summary.to_csv(f"{TABLES}/forward_stability.csv", index=False)
    print(f"  saved {FIGS}/forward_stability.png")


# ══════════════════════════════════════════════════════════════════════════════
# 9. Qualifying maturities and option counts per day
# ══════════════════════════════════════════════════════════════════════════════

def compute_qualifying_maturities():
    print("\n[9] Qualifying maturities / option counts per day...")
    df = pd.read_parquet("data/cleaned/calibration_surface.parquet")
    df["date"] = pd.to_datetime(df["date"])

    rows = []
    for label, dte in WINDOWS:
        sub = df[df["dte"] <= dte]
        mats_per_day  = sub.groupby("date")["exdate"].nunique()
        opts_per_day  = sub.groupby("date").size()
        rows.append({
            "window":           label,
            "dte_max":          dte,
            "n_trading_days":   len(opts_per_day),
            "median_maturities":round(float(mats_per_day.median()), 1),
            "median_options":   round(float(opts_per_day.median()), 0),
            "p5_options":       round(float(opts_per_day.quantile(0.05)), 0),
            "p95_options":      round(float(opts_per_day.quantile(0.95)), 0),
            "frac_days_lt30":   round(float((opts_per_day < 30).mean()), 4),
        })

    tbl = pd.DataFrame(rows)
    tbl.to_csv(f"{TABLES}/qualifying_maturities.csv", index=False)
    print(tbl.to_string(index=False))
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# 10. IV-RMSE by DTE bucket — Heston Win B (sampled re-pricing)
# ══════════════════════════════════════════════════════════════════════════════

def compute_rmse_by_dte(dfs, sample_every=10):
    """Sample every `sample_every` trading days from Window B, re-price with
    calibrated Heston params, and report IV-RMSE broken down by DTE bucket.

    Loads the dte30 surface pickle once (~261 MB); ~90 days sampled over
    2022-2024 takes roughly 2-4 minutes.
    """
    import warnings
    from src.utils.market_data import load_surfaces_dte30
    from src.stochastic_models.heston.calibration import HestonCalibrator

    print(f"\n[10] RMSE by DTE bucket — Heston Win B (every {sample_every}th day)...")
    print("     Loading dte30 surface pickle (~261 MB)...")
    surfaces = load_surfaces_dte30()
    calibrator = HestonCalibrator()

    params_df = dfs[("heston", "B")].copy()
    params_df["date"] = pd.to_datetime(params_df["date"])
    params_df = params_df.set_index("date")

    dates = sorted(set(surfaces.keys()) & set(params_df.index))
    sampled = dates[::sample_every]
    print(f"     Pricing {len(sampled)} sampled days...")

    records = []
    for i, date in enumerate(sampled):
        surface = surfaces[date]
        row = params_df.loc[date]
        params = [row.sigma, row.kappa, row.theta, row.rho, row.v0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model_iv = calibrator.price_surface(params, surface.groups, IV=True)
        except Exception:
            continue

        resid = model_iv - surface.sigma_mkt
        dte_arr = np.round(surface.T_v * 252).astype(int)

        for j in range(len(resid)):
            if np.isfinite(resid[j]):
                records.append({
                    "date":       date,
                    "dte_approx": int(dte_arr[j]),
                    "resid":      float(resid[j]),
                })
        print(f"     {i + 1}/{len(sampled)}", end="\r", flush=True)

    print()
    df = pd.DataFrame(records)

    dte_cuts = [0, 1, 3, 7, 14, 30]
    dte_labs = ["1DTE", "2-3DTE", "4-7DTE", "8-14DTE", "15-30DTE"]
    df["dte_bucket"] = pd.cut(df["dte_approx"], bins=dte_cuts, labels=dte_labs, right=True)

    tbl = (
        df.groupby("dte_bucket", observed=True)["resid"]
        .agg(
            n_opts="count",
            rmse_pp=lambda x: round(float(np.sqrt(np.mean(x**2))) * 100, 3),
            median_pp=lambda x: round(float(np.median(x)) * 100, 3),
            p5_pp=lambda x: round(float(np.percentile(x, 5)) * 100, 3),
            p95_pp=lambda x: round(float(np.percentile(x, 95)) * 100, 3),
        )
        .reset_index()
    )
    tbl.to_csv(f"{TABLES}/rmse_by_dte_bucket.csv", index=False)
    print("\n[10] Heston Win B — IV-RMSE by DTE bucket (vol pp):")
    print(tbl.to_string(index=False))

    # bar chart: RMSE height, median as error-bar centre
    fig, ax = plt.subplots(figsize=(8, 4))
    pos = np.arange(len(tbl))
    ax.bar(pos, tbl["rmse_pp"], color="C0", alpha=0.7, zorder=3, label="RMSE")
    ax.errorbar(
        pos, tbl["median_pp"],
        yerr=[tbl["median_pp"] - tbl["p5_pp"], tbl["p95_pp"] - tbl["median_pp"]],
        fmt="D", color="k", ms=4, capsize=4, zorder=4, label="median ± [p5,p95]",
    )
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(pos)
    ax.set_xticklabels(tbl["dte_bucket"])
    ax.set_ylabel("IV-RMSE / residual (vol pp)")
    ax.set_title(f"Heston Win B — IV-RMSE by DTE bucket  (~{len(sampled)} sampled days)")
    ax.legend(frameon=False, fontsize=8)
    _strip(ax)
    fig.tight_layout()
    fig.savefig(f"{FIGS_HESTON}/rmse_by_dte_bucket.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {FIGS_HESTON}/rmse_by_dte_bucket.png")
    return tbl


# ══════════════════════════════════════════════════════════════════════════════
# 11. Daily signed-mean-residual at 1DTE — Heston Win B (all days)
# ══════════════════════════════════════════════════════════════════════════════

def compute_daily_1dte_residuals(dfs):
    """Re-price every day in Win B; extract 1DTE options only and record the
    per-day signed mean residual (model_iv − market_iv).  Uses ALL available
    days (no sampling) so the time series is complete.  Takes ~15-25 min.
    """
    import warnings
    from src.utils.market_data import load_surfaces_dte30
    from src.stochastic_models.heston.calibration import HestonCalibrator

    print("\n[11] Daily 1DTE signed-mean-residual — Heston Win B (all days)...")
    print("     Loading dte30 surface pickle (~261 MB)...")
    surfaces = load_surfaces_dte30()
    calibrator = HestonCalibrator()

    params_df = dfs[("heston", "B")].copy()
    params_df["date"] = pd.to_datetime(params_df["date"])
    params_df = params_df.set_index("date")

    dates = sorted(set(surfaces.keys()) & set(params_df.index))
    print(f"     Pricing {len(dates)} days...")

    daily = []
    per_opt = []  # per-option (date, k, resid) for skew analysis
    n = len(dates)
    for i, date in enumerate(dates):
        surface = surfaces[date]
        row = params_df.loc[date]
        params = [row.sigma, row.kappa, row.theta, row.rho, row.v0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model_iv = calibrator.price_surface(params, surface.groups, IV=True)
        except Exception:
            continue

        resid   = model_iv - surface.sigma_mkt
        dte_arr = np.round(surface.T_v * 252).astype(int)
        mask_1  = dte_arr == 1

        if mask_1.sum() < 5:
            continue

        r1 = resid[mask_1]
        k1 = surface.k[mask_1]
        fin = np.isfinite(r1) & np.isfinite(k1)
        r1, k1 = r1[fin], k1[fin]
        if len(r1) == 0:
            continue

        daily.append({
            "date":          date,
            "mean_resid_pp": float(np.mean(r1)) * 100,
            "rmse_pp":       float(np.sqrt(np.mean(r1**2))) * 100,
            "n_opts":        int(len(r1)),
        })
        for kv, rv in zip(k1, r1):
            per_opt.append({"date": date, "k": float(kv), "resid_pp": float(rv) * 100})

        if (i + 1) % 100 == 0 or (i + 1) == n:
            print(f"     {i+1}/{n}", flush=True)

    df_d = pd.DataFrame(daily).sort_values("date")
    df_opts = pd.DataFrame(per_opt)
    df_d.to_csv(f"{TABLES}/daily_1dte_residuals.csv", index=False)
    df_opts.to_csv(f"{TABLES}/per_option_1dte_residuals.csv", index=False)

    print(f"\n[11] Summary over {len(df_d)} days:")
    print(f"     mean of daily-mean-resid : {df_d['mean_resid_pp'].mean():+.3f} pp")
    print(f"     std of daily-mean-resid  : {df_d['mean_resid_pp'].std():.3f} pp")
    print(f"     median                   : {df_d['mean_resid_pp'].median():+.3f} pp")
    print(f"     p5 / p95                 : {df_d['mean_resid_pp'].quantile(.05):+.3f} / {df_d['mean_resid_pp'].quantile(.95):+.3f} pp")
    print(f"     frac days mean > 0       : {(df_d['mean_resid_pp'] > 0).mean():.3f}")

    # time-series plot
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    ax = axes[0]
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.plot(df_d["date"], df_d["mean_resid_pp"], color="C0", lw=0.7, alpha=0.8)
    ax.set_ylabel("Mean 1DTE residual (pp)")
    ax.set_title("Heston Win B — daily signed-mean-residual at 1DTE  (model − market IV)")
    _strip(ax)
    _fmt_date_axis(ax)

    ax = axes[1]
    ax.plot(df_d["date"], df_d["rmse_pp"], color="C3", lw=0.7, alpha=0.8)
    ax.set_ylabel("1DTE RMSE (pp)")
    ax.set_xlabel("Date")
    _strip(ax)
    _fmt_date_axis(ax)

    fig.tight_layout()
    fname = f"{FIGS_HESTON}/daily_1dte_residuals.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}")
    return df_d, df_opts


# ══════════════════════════════════════════════════════════════════════════════
# 12. 1DTE residual slope vs log-moneyness k — skew vs level bias
# ══════════════════════════════════════════════════════════════════════════════

def compute_1dte_skew_analysis(df_opts=None):
    """Determine whether the 1DTE underpricing is uniform (level) or
    concentrated in the wings (skew).

    Per-day: regress resid ~ α + β·k.
      β ≈ 0  → pure level bias (model misses the ATM vol level at 1DTE)
      β < 0  → skew bias (model underprices OTM puts disproportionately)
      β > 0  → inverse skew (model underprices OTM calls)

    Aggregate across all days: median residual by k-bin.
    """
    print("\n[12] 1DTE residual slope vs log-moneyness (skew vs level)...")

    if df_opts is None:
        csv = f"{TABLES}/per_option_1dte_residuals.csv"
        print(f"     Loading {csv}...")
        df_opts = pd.read_csv(csv, parse_dates=["date"])

    # ── per-day linear regression β ──────────────────────────────────────────
    slopes = []
    intercepts = []
    for date, grp in df_opts.groupby("date"):
        if len(grp) < 10:
            continue
        k = grp["k"].values
        r = grp["resid_pp"].values
        # OLS manually (fast, no overhead)
        k_c = k - k.mean()
        beta = np.dot(k_c, r) / (np.dot(k_c, k_c) + 1e-12)
        alpha = r.mean() - beta * k.mean()
        slopes.append(beta)
        intercepts.append(alpha)

    slopes = np.array(slopes)
    intercepts = np.array(intercepts)

    print(f"\n[12] Per-day OLS  resid_pp ~ α + β·k  ({len(slopes)} days):")
    print(f"     β  mean={slopes.mean():+.3f}  median={np.median(slopes):+.3f}"
          f"  std={slopes.std():.3f}  p5={np.percentile(slopes,5):+.3f}  p95={np.percentile(slopes,95):+.3f}")
    print(f"     α  mean={intercepts.mean():+.3f}  median={np.median(intercepts):+.3f}"
          f"  (level-shift, pp)")
    print(f"     frac β < 0 : {(slopes < 0).mean():.3f}   frac |β| < 5 pp/unit : {(np.abs(slopes) < 5).mean():.3f}")

    # ── aggregate residual by k-bin ───────────────────────────────────────────
    bins = np.linspace(-0.20, 0.10, 31)
    df_opts = df_opts.copy()
    df_opts["k_bin"] = pd.cut(df_opts["k"], bins=bins)
    agg = (
        df_opts.groupby("k_bin", observed=True)["resid_pp"]
        .agg(med="median", q25=lambda x: x.quantile(0.25),
             q75=lambda x: x.quantile(0.75), n="count")
        .reset_index()
    )
    agg["k_mid"] = agg["k_bin"].apply(lambda b: b.mid).astype(float)
    agg = agg[agg["n"] >= 10].dropna(subset=["k_mid"])

    # ── figures ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # left: median residual vs k
    ax = axes[0]
    ax.fill_between(agg["k_mid"], agg["q25"], agg["q75"], alpha=0.2, color="C0")
    ax.plot(agg["k_mid"], agg["med"], color="C0", lw=1.5)
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set_xlabel(r"$k = \log(K/F)$")
    ax.set_ylabel("Median residual (pp)")
    ax.set_title("Heston Win B — 1DTE: median residual vs moneyness")
    _strip(ax)

    # right: histogram of per-day slopes β
    ax = axes[1]
    ax.hist(slopes, bins=40, color="C0", alpha=0.7, edgecolor="white")
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.axvline(np.median(slopes), color="C3", lw=1.5, ls="-", label=f"median β={np.median(slopes):+.2f}")
    ax.set_xlabel(r"$\hat\beta$ (pp per unit $k$)")
    ax.set_ylabel("Days")
    ax.set_title("Distribution of per-day 1DTE residual slope")
    ax.legend(frameon=False, fontsize=8)
    _strip(ax)

    fig.tight_layout()
    fname = f"{FIGS_HESTON}/1dte_skew_analysis.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}")

    agg.to_csv(f"{TABLES}/1dte_residual_by_k.csv", index=False)
    pd.DataFrame({"slope_beta_pp": slopes, "intercept_alpha_pp": intercepts}).to_csv(
        f"{TABLES}/1dte_daily_slopes.csv", index=False
    )
    return agg, slopes


# ══════════════════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading calibration data + VIX...")
    dfs = load_all()

    print("\n=== Section 1a: Parameter time-series ===")
    plot_param_timeseries(dfs)

    print("\n=== Section 1b: Bounds-hitting ===")
    compute_bounds_hitting(dfs)

    print("\n=== Section 1c: Day-to-day jumps ===")
    compute_daily_jumps(dfs)

    print("\n=== Section 1d: Cross-window θ ===")
    plot_theta_cross_window(dfs)

    print("\n=== Section 2: Feller condition ===")
    compute_feller(dfs)

    print("\n=== Section 3: Merton pathologies ===")
    compute_merton_pathologies(dfs)

    print("\n=== Section 4: IV-RMSE distributions ===")
    plot_rmse_distributions(dfs)

    print("\n=== Section 5: RMSE by VIX regime ===")
    compute_rmse_by_regime(dfs)

    print("\n=== Section 6: ρ time series (Heston Win B) ===")
    plot_rho_timeseries(dfs)

    # Sections 7 and 8 share one merged-data load (~454 MB)
    print("\n=== Sections 7 & 8: loading merged data once ===")
    op_merged, n_raw = _load_merged()

    print("\n=== Section 7: Filter waterfall ===")
    compute_filter_waterfall(op_merged, n_raw)

    print("\n=== Section 8: Forward stability ===")
    compute_forward_stability(op_merged)
    del op_merged  # free ~454 MB before loading surface pickle

    print("\n=== Section 9: Qualifying maturities ===")
    compute_qualifying_maturities()

    print("\n=== Section 10: RMSE by DTE bucket (re-pricing) ===")
    compute_rmse_by_dte(dfs)

    print("\n=== Section 11: Daily 1DTE signed-mean-residual ===")
    _, df_1dte_opts = compute_daily_1dte_residuals(dfs)

    print("\n=== Section 12: 1DTE skew vs level analysis ===")
    compute_1dte_skew_analysis(df_1dte_opts)

    print("\n=== DONE ===")
    print(f"Tables  → {TABLES}/")
    print(f"Figures → {FIGS}/  (heston/ and merton/ subdirs)")

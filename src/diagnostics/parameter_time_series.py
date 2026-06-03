# %%
"""
T2 — Parameter time series for Merton, Heston, Bates.

One figure per model; each figure is a vertical stack of subplots (one per
parameter, shared x-axis).  Three lines per subplot = SW / MW / LW window.
Dashed horizontal lines mark parameter bounds.  Background shading marks VIX
regime (high=red, low=green, normal=white).  Nov-Dec 2022 Merton corner cluster
is marked with vertical lines on the lambda subplot.

Also produces a companion bound pile-up table (% at lower, % at upper,
% corner-flagged) for every (model x window x parameter) combination.

Outputs saved to data/diagnostics/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.utils.market_data import load_surfaces
from src.global_variables import MERTON_BOUNDS, HESTON_BOUNDS, BATES_BOUNDS

OUTPUT_DIR = "data/diagnostics"
os.makedirs(OUTPUT_DIR, exist_ok=True)

WINDOWS = [7, 30, 90]
WINDOW_LABELS  = {7: "SW", 30: "MW", 90: "LW"}
WINDOW_COLORS  = {7: "#1f77b4", 30: "#ff7f0e", 90: "#2ca02c"}

VIX_COLOR  = {"low": "#c8e6c9", "normal": "#ffffff", "high": "#ffcdd2"}
VIX_ALPHA  = {"low": 0.45,      "normal": 0.0,       "high": 0.40}


# ---------------------------------------------------------------------------
# VIX regime helpers
# ---------------------------------------------------------------------------

def _load_vix_map():
    surfaces = load_surfaces("data/surfaces/surface_dict_dte7.pkl")
    return {pd.Timestamp(d): s.vix_cat for d, s in surfaces.items()}


def _shade_vix(ax, vix_series):
    if vix_series.empty:
        return
    dates = vix_series.index.sort_values()
    cat0  = vix_series.loc[dates[0]]
    t0    = dates[0]
    for d in dates[1:]:
        cat = vix_series.loc[d]
        if cat != cat0:
            if VIX_ALPHA[cat0] > 0:
                ax.axvspan(t0, d, color=VIX_COLOR[cat0], alpha=VIX_ALPHA[cat0], lw=0, zorder=0)
            cat0, t0 = cat, d
    if VIX_ALPHA[cat0] > 0:
        ax.axvspan(t0, dates[-1], color=VIX_COLOR[cat0], alpha=VIX_ALPHA[cat0], lw=0, zorder=0)


# ---------------------------------------------------------------------------
# Core plot function
# ---------------------------------------------------------------------------

def plot_model(model, params_info, bounds_list, vix_map,
               corner_mark_col=None, corner_dates=None):
    """
    Parameters
    ----------
    model : str
    params_info : list of (csv_col, display_label)
    bounds_list : list of (lo, hi) matching params_info order
    vix_map : dict[Timestamp, str]
    corner_mark_col : str or None
        csv_col on whose subplot to mark corner_dates with vertical lines.
    corner_dates : iterable of Timestamps or None
    """
    n = len(params_info)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.0 * n), sharex=True)
    if n == 1:
        axes = [axes]

    dfs = {}
    for dte in WINDOWS:
        path = f"data/calibration/{model}/dte{dte}.csv"
        if os.path.exists(path):
            dfs[dte] = pd.read_csv(path, parse_dates=["date"]).sort_values("date")

    if not dfs:
        print(f"  No calibration data for {model}")
        return None

    all_dates = sorted(set().union(*[set(df["date"]) for df in dfs.values()]))
    vix_series = pd.Series({d: vix_map.get(d, "normal") for d in all_dates})

    for ax, (col, label), (lo, hi) in zip(axes, params_info, bounds_list):
        _shade_vix(ax, vix_series)

        for dte in WINDOWS:
            if dte not in dfs:
                continue
            df = dfs[dte]
            ax.plot(df["date"], df[col],
                    color=WINDOW_COLORS[dte], lw=0.55, alpha=0.80,
                    label=WINDOW_LABELS[dte])

        ax.axhline(lo, color="black", lw=0.9, ls="--", alpha=0.55)
        ax.axhline(hi, color="black", lw=0.9, ls="--", alpha=0.55)

        if col == corner_mark_col and corner_dates:
            for cd in corner_dates:
                ax.axvline(cd, color="#d32f2f", lw=0.4, alpha=0.35, zorder=1)

        ax.set_ylabel(label, fontsize=9, rotation=0, labelpad=50, va="center")
        ax.tick_params(labelsize=8)
        ax.margins(x=0.005)

    # Legend (first subplot)
    window_handles = [
        mpatches.Patch(color=WINDOW_COLORS[dte], label=WINDOW_LABELS[dte])
        for dte in WINDOWS if dte in dfs
    ]
    regime_handles = [
        mpatches.Patch(color=VIX_COLOR["high"], alpha=0.7, label="High VIX"),
        mpatches.Patch(color=VIX_COLOR["low"],  alpha=0.7, label="Low VIX"),
        mpatches.Patch(facecolor="white", edgecolor="grey", label="Normal VIX"),
    ]
    axes[0].legend(
        handles=window_handles + regime_handles,
        loc="upper right", fontsize=7, framealpha=0.85, ncol=3
    )

    axes[-1].tick_params(axis="x", labelsize=8, rotation=25)
    fig.suptitle(
        f"{model.capitalize()} — calibrated parameters over time  "
        f"(SW / MW / LW)\n"
        "Dashed = bounds  |  Shading = VIX regime (red=high, green=low)"
        + ("  |  Red verticals = Nov-Dec 2022 corner cluster" if corner_dates else ""),
        fontsize=9, y=1.01
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Companion table: bound pile-up and corner flags
# ---------------------------------------------------------------------------

def _near_lower(val, lo, hi, eps=0.02):
    return (val - lo) < eps * (hi - lo)

def _near_upper(val, lo, hi, eps=0.02):
    return (hi - val) < eps * (hi - lo)

def bound_pileup_table():
    """
    Returns a DataFrame with columns:
        model, window, param, pct_at_lower, pct_at_upper, pct_corner
    """
    rows = []

    model_spec = {
        "merton": {
            "params": [
                ("sigma",    "sigma",    MERTON_BOUNDS[0]),
                ("lambda_j", "lambda",   MERTON_BOUNDS[1]),
                ("mu_j",     "mu_J",     MERTON_BOUNDS[2]),
                ("delta_j",  "sigma_J",  MERTON_BOUNDS[3]),
            ]
        },
        "heston": {
            "params": [
                ("v0",    "v0",    HESTON_BOUNDS[4]),
                ("kappa", "kappa", HESTON_BOUNDS[1]),
                ("theta", "theta", HESTON_BOUNDS[2]),
                ("sigma", "nu",    HESTON_BOUNDS[0]),
                ("rho",   "rho",   HESTON_BOUNDS[3]),
            ]
        },
        "bates": {
            "params": [
                ("v0",       "v0",      BATES_BOUNDS[0]),
                ("kappa",    "kappa",   BATES_BOUNDS[1]),
                ("theta",    "theta",   BATES_BOUNDS[2]),
                ("sigma",    "nu",      BATES_BOUNDS[3]),
                ("rho",      "rho",     BATES_BOUNDS[4]),
                ("lambda_j", "lambda",  BATES_BOUNDS[5]),
                ("mu_j",     "mu_J",    BATES_BOUNDS[6]),
                ("delta_j",  "sigma_J", BATES_BOUNDS[7]),
            ]
        },
    }

    for model, spec in model_spec.items():
        for dte in WINDOWS:
            path = f"data/calibration/{model}/dte{dte}.csv"
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path, parse_dates=["date"])
            n  = len(df)

            # Corner flag
            if model == "merton":
                lam_lo, lam_hi = MERTON_BOUNDS[1]
                mu_lo,  mu_hi  = MERTON_BOUNDS[2]
                dlt_lo, dlt_hi = MERTON_BOUNDS[3]
                corner = (
                    _near_lower(df["lambda_j"], lam_lo, lam_hi) &
                    (
                        _near_lower(df["mu_j"],    mu_lo,  mu_hi)  |
                        _near_upper(df["mu_j"],    mu_lo,  mu_hi)  |
                        _near_lower(df["delta_j"], dlt_lo, dlt_hi) |
                        _near_upper(df["delta_j"], dlt_lo, dlt_hi)
                    )
                )
            elif model == "bates":
                lam_lo, lam_hi = BATES_BOUNDS[5]
                mu_lo,  mu_hi  = BATES_BOUNDS[6]
                dlt_lo, dlt_hi = BATES_BOUNDS[7]
                lam = df["lambda_j"]; mu = df["mu_j"]; dlt = df["delta_j"]
                case1 = _near_lower(lam, lam_lo, lam_hi) & (
                    _near_lower(mu,  mu_lo,  mu_hi)  | _near_upper(mu,  mu_lo,  mu_hi)  |
                    _near_lower(dlt, dlt_lo, dlt_hi) | _near_upper(dlt, dlt_lo, dlt_hi)
                )
                case2 = _near_upper(lam, lam_lo, lam_hi) & (
                    _near_lower(dlt, dlt_lo, dlt_hi) | (mu.abs() < 0.01)
                )
                corner = case1 | case2
            else:
                corner = pd.Series(False, index=df.index)

            pct_corner = 100.0 * corner.mean()

            for col, label, (lo, hi) in spec["params"]:
                if col not in df.columns:
                    continue
                pct_lo = 100.0 * _near_lower(df[col], lo, hi).mean()
                pct_hi = 100.0 * _near_upper(df[col], lo, hi).mean()
                rows.append({
                    "model":       model,
                    "window":      WINDOW_LABELS[dte],
                    "param":       label,
                    "n_days":      n,
                    "pct_at_lower": round(pct_lo, 1),
                    "pct_at_upper": round(pct_hi, 1),
                    "pct_corner":   round(pct_corner, 1),
                })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading VIX map...")
    vix_map = _load_vix_map()

    # Merton Nov-Dec 2022 corner cluster
    m7 = pd.read_csv("data/calibration/merton/dte7.csv", parse_dates=["date"])
    corner_cluster = {
        d for d in m7.loc[m7["de_reason"] == "degeneracy", "date"]
        if d.year == 2022 and d.month in (11, 12)
    }
    print(f"Merton Nov-Dec 2022 corner cluster: {len(corner_cluster)} days")

    # ---- Merton ----
    print("Plotting Merton...")
    fig_m = plot_model(
        "merton",
        [("lambda_j","lambda"), ("mu_j","mu_J"), ("delta_j","sigma_J")],
        [MERTON_BOUNDS[1], MERTON_BOUNDS[2], MERTON_BOUNDS[3]],
        vix_map,
        corner_mark_col="lambda_j",
        corner_dates=corner_cluster,
    )
    if fig_m:
        fig_m.savefig(f"{OUTPUT_DIR}/T2_merton_params.png", dpi=150, bbox_inches="tight")
        print(f"  Saved T2_merton_params.png")

    # ---- Heston ----
    print("Plotting Heston...")
    fig_h = plot_model(
        "heston",
        [("v0","v0"),("kappa","kappa"),("theta","theta"),("sigma","nu"),("rho","rho")],
        [HESTON_BOUNDS[4], HESTON_BOUNDS[1], HESTON_BOUNDS[2], HESTON_BOUNDS[0], HESTON_BOUNDS[3]],
        vix_map,
    )
    if fig_h:
        fig_h.savefig(f"{OUTPUT_DIR}/T2_heston_params.png", dpi=150, bbox_inches="tight")
        print(f"  Saved T2_heston_params.png")

    # ---- Bates ----
    print("Plotting Bates...")
    fig_b = plot_model(
        "bates",
        [
            ("v0","v0"), ("kappa","kappa"), ("theta","theta"), ("sigma","nu"), ("rho","rho"),
            ("lambda_j","lambda"), ("mu_j","mu_J"), ("delta_j","sigma_J"),
        ],
        [
            BATES_BOUNDS[0], BATES_BOUNDS[1], BATES_BOUNDS[2], BATES_BOUNDS[3],
            BATES_BOUNDS[4], BATES_BOUNDS[5], BATES_BOUNDS[6], BATES_BOUNDS[7],
        ],
        vix_map,
    )
    if fig_b:
        fig_b.savefig(f"{OUTPUT_DIR}/T2_bates_params.png", dpi=150, bbox_inches="tight")
        print(f"  Saved T2_bates_params.png")

    # ---- Companion table ----
    print("\nBuilding bound pile-up table...")
    tbl = bound_pileup_table()
    print(tbl.to_string(index=False))
    tbl.to_csv(f"{OUTPUT_DIR}/T2_bound_pileup.csv", index=False)
    print(f"  Saved T2_bound_pileup.csv")
# %%

# %%
"""
T3 — Bates parameter correlation matrix (identification diagnostic).

Tests whether the SV block (v0, kappa, theta, nu, rho) and the jump block
(lambda, mu_J, sigma_J) are confounded — the BCC97 identification problem.

Primary output: interior-days Pearson correlation (8x8), one heatmap per
calibration window (SW, MW, LW).  Interior-days = exclude any day where a
parameter is corner-flagged or within 2% of either bound.

Secondary output (appendix): full-sample heatmaps showing how bound pile-up
and corner-attractor days corrupt the correlation structure.

Parameter ordering: SV block first (v0, kappa, theta, nu, rho), then jump
block (lambda, mu_J, sigma_J).  The dashed separator makes the cross-block
(SV x jump) rectangle immediately visible — this is the identification region.

Interpretation threshold (stated ex-ante):
  |r| > 0.6  strong confound
  0.3-0.6    moderate
  < 0.3      parameters separately identified

Outputs saved to data/diagnostics/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.market_data import load_surfaces
from src.global_variables import BATES_BOUNDS

OUTPUT_DIR = "data/diagnostics"
os.makedirs(OUTPUT_DIR, exist_ok=True)

WINDOWS = [7, 30, 90]
WINDOW_LABELS = {7: "SW (DTE<=7)", 30: "MW (DTE<=30)", 90: "LW (DTE<=90)"}

# SV block then jump block
SV_PARAMS   = ["v0", "kappa", "theta", "sigma", "rho"]
JUMP_PARAMS = ["lambda_j", "mu_j", "delta_j"]
PARAM_ORDER = SV_PARAMS + JUMP_PARAMS

PARAM_LABELS = {
    "v0": "v0", "kappa": "kappa", "theta": "theta",
    "sigma": "nu", "rho": "rho",
    "lambda_j": "lambda", "mu_j": "mu_J", "delta_j": "sigma_J",
}
AXIS_LABELS = [PARAM_LABELS[p] for p in PARAM_ORDER]

BATES_PARAM_BOUNDS = {
    "v0":       BATES_BOUNDS[0],
    "kappa":    BATES_BOUNDS[1],
    "theta":    BATES_BOUNDS[2],
    "sigma":    BATES_BOUNDS[3],
    "rho":      BATES_BOUNDS[4],
    "lambda_j": BATES_BOUNDS[5],
    "mu_j":     BATES_BOUNDS[6],
    "delta_j":  BATES_BOUNDS[7],
}


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def _near_bound_any(df, eps=0.02):
    mask = pd.Series(False, index=df.index)
    for col, (lo, hi) in BATES_PARAM_BOUNDS.items():
        if col not in df.columns:
            continue
        r = hi - lo
        mask |= ((df[col] - lo) < eps * r) | ((hi - df[col]) < eps * r)
    return mask


def _corner_flag(df, eps=0.02):
    lam_lo, lam_hi = BATES_BOUNDS[5]
    mu_lo,  mu_hi  = BATES_BOUNDS[6]
    dlt_lo, dlt_hi = BATES_BOUNDS[7]
    lam = df["lambda_j"]; mu = df["mu_j"]; dlt = df["delta_j"]
    r_lam = lam_hi - lam_lo; r_mu = mu_hi - mu_lo; r_dlt = dlt_hi - dlt_lo
    case1 = ((lam - lam_lo) < eps*r_lam) & (
        ((mu  - mu_lo)  < eps*r_mu)  | ((mu_hi  - mu)  < eps*r_mu)  |
        ((dlt - dlt_lo) < eps*r_dlt) | ((dlt_hi - dlt) < eps*r_dlt)
    )
    case2 = ((lam_hi - lam) < eps*r_lam) & (
        ((dlt - dlt_lo) < eps*r_dlt) | (mu.abs() < 0.01)
    )
    return case1 | case2


def interior_mask(df, eps=0.02):
    return ~_near_bound_any(df, eps) & ~_corner_flag(df, eps)


# ---------------------------------------------------------------------------
# Heatmap drawing
# ---------------------------------------------------------------------------

def _draw_heatmap(ax, corr, title, n_days):
    cmap = plt.cm.RdBu_r
    im   = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    for i in range(len(corr)):
        for j in range(len(corr.columns)):
            v     = corr.iloc[i, j]
            color = "white" if abs(v) > 0.65 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=6.5, color=color)

    ax.set_xticks(range(len(AXIS_LABELS)))
    ax.set_yticks(range(len(AXIS_LABELS)))
    ax.set_xticklabels(AXIS_LABELS, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(AXIS_LABELS, fontsize=8)

    # SV / jump block separator
    sep = len(SV_PARAMS) - 0.5
    ax.axhline(sep, color="black", lw=1.8, ls="--")
    ax.axvline(sep, color="black", lw=1.8, ls="--")

    suffix = f"n={n_days}" if n_days is not None else ""
    ax.set_title(f"{title}\n({suffix})", fontsize=9)
    return im


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # ------------------------------------------------------------------ #
    # Primary: interior-days heatmaps
    # SW is the primary identification evidence (n=95, usable).
    # MW is shown with prominent sample-size annotation (n=29, indicative).
    # LW is dropped: 96.5% of days have lambda at lower bound — the jump
    # block has no variation to correlate. One sentence in text suffices.
    # ------------------------------------------------------------------ #

    # Only SW and MW get an interior heatmap
    WINDOWS_T3    = [7, 30]
    fig_int,  axes_int  = plt.subplots(1, 2, figsize=(12, 5.8))
    fig_full, axes_full = plt.subplots(1, 3, figsize=(16, 5.8))

    last_im_int  = None
    last_im_full = None
    MIN_INTERIOR = 20

    print("=" * 70)
    print("BATES PARAMETER CORRELATIONS — INTERIOR DAYS ONLY")
    print("SW is primary evidence (n=95). MW shown as indicative (n=29,")
    print("selected subsample — interpret with caution). LW dropped.")
    print("=" * 70)

    # --- Interior heatmaps: SW and MW only ---
    for ax_i, dte in zip(axes_int, WINDOWS_T3):
        df = pd.read_csv(
            f"data/calibration/bates/dte{dte}.csv", parse_dates=["date"]
        ).sort_values("date").reset_index(drop=True)

        interior = interior_mask(df)
        df_int   = df.loc[interior, PARAM_ORDER]
        n_int    = len(df_int)
        n_full   = len(df)

        if n_int < MIN_INTERIOR:
            ax_i.set_facecolor("#eeeeee")
            ax_i.text(0.5, 0.5, f"{WINDOW_LABELS[dte]}\nn={n_int} — unreliable",
                      ha="center", va="center", transform=ax_i.transAxes, fontsize=10)
            ax_i.set_xticks([]); ax_i.set_yticks([])
            print(f"\n{WINDOW_LABELS[dte]}: n={n_int} < {MIN_INTERIOR} — SKIPPED")
            continue

        corr_int    = df_int.corr(method="pearson")
        last_im_int = _draw_heatmap(ax_i, corr_int, WINDOW_LABELS[dte], n_int)

        # MW: add prominent selection-caveat subtitle
        if dte == 30:
            ax_i.set_title(
                f"{WINDOW_LABELS[dte]}  (interior n={n_int} / full n={n_full})\n"
                r"$\bf{Indicative\ only}$"
                " — small, selected subsample;\n"
                "days where both SV and jump blocks are interior are atypical.",
                fontsize=7.5
            )

        print(f"\n{WINDOW_LABELS[dte]}  (interior n={n_int}  /  full n={n_full})")
        if dte == 30:
            print("  NOTE: n=29 is a selected subsample (days where neither block degenerates).")
            print("  Correlations are indicative. Magnitudes, not significance, are the signal.")
        print("  Cross-block correlations (SV x jump) — magnitude interpretation:")
        print("    |r| > 0.6: strong  |  0.3-0.6: moderate  |  < 0.3: weak")
        for sv in SV_PARAMS:
            for jmp in JUMP_PARAMS:
                v    = corr_int.loc[sv, jmp]
                mag  = "strong" if abs(v) > 0.6 else ("moderate" if abs(v) > 0.3 else "weak")
                if abs(v) > 0.3:
                    print(f"    corr({PARAM_LABELS[sv]:6s}, {PARAM_LABELS[jmp]:7s}) = {v:+.3f}  [{mag}]")

    # LW: one line of explanation in console
    df_lw = pd.read_csv("data/calibration/bates/dte90.csv", parse_dates=["date"])
    n_lw_interior = interior_mask(df_lw).sum()
    print(f"\nLW (DTE<=90): n_interior={n_lw_interior} — NOT PLOTTED.")
    print("  96.5% of LW days have lambda at lower bound (Heston structural limit).")
    print("  The jump block has no variation to correlate; interior-day matrix is unreliable.")

    fig_int.suptitle(
        "Bates parameter correlation matrix — interior days only\n"
        "(corner-flagged and near-bound days excluded per eps=0.02)\n"
        "SV block (v0, kappa, theta, nu, rho) | jump block (lambda, mu_J, sigma_J). "
        "Dashed line separates blocks.\n"
        "LW omitted: 96.5% of LW days have lambda pinned at lower bound — jump block not identified.",
        fontsize=8.5, y=1.03,
    )
    fig_int.subplots_adjust(right=0.88, wspace=0.38)
    if last_im_int is not None:
        cbar_ax = fig_int.add_axes([0.91, 0.15, 0.015, 0.68])
        fig_int.colorbar(last_im_int, cax=cbar_ax)

    fig_int.savefig(f"{OUTPUT_DIR}/T3_bates_corr_interior.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved T3_bates_corr_interior.png")

    # --- Full-sample heatmaps: all 3 windows (appendix) ---
    for ax_f, dte in zip(axes_full, WINDOWS):
        df      = pd.read_csv(
            f"data/calibration/bates/dte{dte}.csv", parse_dates=["date"]
        ).sort_values("date").reset_index(drop=True)
        corr_full    = df[PARAM_ORDER].corr(method="pearson")
        last_im_full = _draw_heatmap(ax_f, corr_full, WINDOW_LABELS[dte], len(df))

    fig_full.suptitle(
        "Bates parameter correlation matrix — full sample (appendix)\n"
        "Bound pile-up and corner-attractor days included — structure is contaminated.",
        fontsize=9, y=1.02,
    )
    fig_full.subplots_adjust(right=0.87, wspace=0.35)
    if last_im_full is not None:
        cbar_ax = fig_full.add_axes([0.90, 0.15, 0.015, 0.68])
        fig_full.colorbar(last_im_full, cax=cbar_ax)

    fig_full.savefig(f"{OUTPUT_DIR}/T3_bates_corr_full.png", dpi=150, bbox_inches="tight")
    print(f"Saved T3_bates_corr_full.png")

    # ------------------------------------------------------------------ #
    # Regime-split check (calm vs stressed, interior days)
    # ------------------------------------------------------------------ #
    surfaces7 = load_surfaces("data/surfaces/surface_dict_dte7.pkl")
    vix_map   = {pd.Timestamp(d): s.vix_cat for d, s in surfaces7.items()}

    print("\n" + "=" * 70)
    print("REGIME-SPLIT CHECK — interior-day cross-block correlations")
    print("=" * 70)

    MIN_N = 30
    for dte in WINDOWS:
        df = pd.read_csv(
            f"data/calibration/bates/dte{dte}.csv", parse_dates=["date"]
        ).sort_values("date").reset_index(drop=True)
        df["vix_cat"] = df["date"].map(vix_map)
        interior = interior_mask(df)

        print(f"\n{WINDOW_LABELS[dte]}:")
        stable = True
        for regime in ["low", "normal", "high"]:
            mask = interior & (df["vix_cat"] == regime)
            n    = mask.sum()
            if n < MIN_N:
                print(f"  {regime:8s}: n={n}  (< {MIN_N}, skipped)")
                continue
            corr = df.loc[mask, PARAM_ORDER].corr()
            strong = [
                f"corr({PARAM_LABELS[sv]},{PARAM_LABELS[jmp]})={corr.loc[sv,jmp]:+.2f}"
                for sv in SV_PARAMS for jmp in JUMP_PARAMS
                if abs(corr.loc[sv, jmp]) > 0.30
            ]
            if strong:
                stable = False
                print(f"  {regime:8s} (n={n:3d}): {', '.join(strong)}")
            else:
                print(f"  {regime:8s} (n={n:3d}): no cross-block |r| > 0.30")
        if stable:
            print("  -> Cross-block correlation structure is approximately stable across VIX regimes.")
# %%

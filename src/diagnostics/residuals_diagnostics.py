"""
Residuals-by-moneyness and residuals-by-maturity diagnostics.

Re-prices each calibrated day against its surface and computes
model_iv − market_iv as a function of log-moneyness k and DTE bucket.

Run from project root (one model × window at a time — loading dte90 is ~435 MB):

    python -m src.diagnostics.residuals_diagnostics --model heston --window B
    python -m src.diagnostics.residuals_diagnostics --model merton --window B
    python -m src.diagnostics.residuals_diagnostics --model heston --window A
    ...

Optional: --max-days N  to limit to the first N dates (fast smoke-test).
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.market_data import load_vix_data

TABLES = "data/diagnostics/tables"
FIGS   = "figures"
for _d in (TABLES, f"{FIGS}/heston", f"{FIGS}/merton"):
    os.makedirs(_d, exist_ok=True)

WINDOW_DTE = {"A": 7, "B": 30, "C": 90}

_SURFACE_LOADERS = None


def _get_loaders():
    global _SURFACE_LOADERS
    if _SURFACE_LOADERS is None:
        from src.utils.market_data import (
            load_surfaces_dte7,
            load_surfaces_dte30,
            load_surfaces_dte90,
        )
        _SURFACE_LOADERS = {7: load_surfaces_dte7, 30: load_surfaces_dte30, 90: load_surfaces_dte90}
    return _SURFACE_LOADERS


def _get_calibrator(model_name):
    if model_name == "heston":
        from src.stochastic_models.heston.calibration import HestonCalibrator
        return HestonCalibrator()
    from src.stochastic_models.merton.calibration import MertonCalibrator
    return MertonCalibrator()


def _params_from_row(model_name, row):
    if model_name == "heston":
        return [row["sigma"], row["kappa"], row["theta"], row["rho"], row["v0"]]
    return [row["sigma"], row["lambda_j"], row["mu_j"], row["delta_j"]]


# ── helpers ───────────────────────────────────────────────────────────────────

def _strip(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.4)


# ══════════════════════════════════════════════════════════════════════════════
# compute residuals
# ══════════════════════════════════════════════════════════════════════════════

def compute_residuals(model_name, dte, max_days=None):
    print(f"\nLoading surfaces for dte≤{dte}...")
    loaders = _get_loaders()
    surfaces = loaders[dte]()

    params_df = pd.read_csv(f"data/calibration/{model_name}/dte{dte}.csv")
    params_df["date"] = pd.to_datetime(params_df["date"])
    params_df = params_df.set_index("date")

    vix = load_vix_data()[["date", "vix_cat"]].set_index("date")

    calibrator = _get_calibrator(model_name)

    dates = sorted(set(surfaces.keys()) & set(params_df.index))
    if max_days:
        dates = dates[:max_days]

    records = []
    n = len(dates)
    for i, date in enumerate(dates):
        surface = surfaces[date]
        row = params_df.loc[date]
        params = _params_from_row(model_name, row)
        vix_cat = vix.at[date, "vix_cat"] if date in vix.index else "unknown"

        try:
            model_iv = calibrator.price_surface(params, surface.groups, IV=True)
        except Exception:
            continue

        residual  = model_iv - surface.sigma_mkt
        dte_arr   = np.round(surface.T_v * 252).astype(int)

        for j in range(len(residual)):
            if np.isfinite(residual[j]) and np.isfinite(surface.k[j]):
                records.append({
                    "date":    date,
                    "k":       float(surface.k[j]),
                    "resid":   float(residual[j]),
                    "mkt_iv":  float(surface.sigma_mkt[j]),
                    "dte_approx": int(dte_arr[j]),
                    "vix_cat": vix_cat,
                })

        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"  {i+1}/{n} days", flush=True)

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# plot: residuals vs log-moneyness
# ══════════════════════════════════════════════════════════════════════════════

def plot_residuals_moneyness(df, model_name, dte, label):
    bins = np.linspace(-0.25, 0.25, 51)
    df = df.copy()
    df["k_bin"] = pd.cut(df["k"], bins=bins)

    # pooled median ± IQR
    agg = (
        df.groupby("k_bin", observed=True)["resid"]
        .agg(
            med="median",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
            n="count",
        )
        .reset_index()
    )
    agg["k_mid"] = agg["k_bin"].apply(lambda b: b.mid).astype(float)
    agg = agg[agg["n"] >= 5].dropna(subset=["k_mid"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # left: pooled
    ax = axes[0]
    ax.fill_between(agg["k_mid"], agg["q25"] * 100, agg["q75"] * 100,
                    alpha=0.25, color="C0", label="IQR")
    ax.plot(agg["k_mid"], agg["med"] * 100, color="C0", lw=1.5, label="Pooled median")
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set_xlabel(r"$k = \log(K/F)$")
    ax.set_ylabel("Model − Market IV (pp)")
    ax.set_title(f"{model_name.capitalize()} Win {label}: residuals vs moneyness (pooled)")
    ax.legend(frameon=False, fontsize=8)
    _strip(ax)

    # right: by VIX regime
    ax = axes[1]
    colors_vix = {"low": "C2", "normal": "C0", "high": "C3"}
    for cat, col in colors_vix.items():
        sub = df[df["vix_cat"] == cat].copy()
        if len(sub) < 10:
            continue
        sub["k_bin"] = pd.cut(sub["k"], bins=bins)
        a2 = (
            sub.groupby("k_bin", observed=True)["resid"]
            .agg(med="median", n="count")
            .reset_index()
        )
        a2["k_mid"] = a2["k_bin"].apply(lambda b: b.mid).astype(float)
        a2 = a2[a2["n"] >= 5].dropna(subset=["k_mid"])
        ax.plot(a2["k_mid"], a2["med"] * 100, color=col, lw=1.2, label=cat)
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set_xlabel(r"$k = \log(K/F)$")
    ax.set_title("Residuals by VIX regime")
    ax.legend(frameon=False, fontsize=8)
    _strip(ax)

    fig.tight_layout()
    fname = f"{FIGS}/{model_name}/residuals_moneyness_{model_name}_dte{dte}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}")


# ══════════════════════════════════════════════════════════════════════════════
# plot: residuals by DTE bucket
# ══════════════════════════════════════════════════════════════════════════════

def plot_residuals_maturity(df, model_name, dte, label):
    dte_cuts  = [0, 1, 7, 30, 90, 999]
    dte_labs  = ["1DTE", "2-7DTE", "8-30DTE", "31-90DTE", "91+DTE"]
    df = df.copy()
    df["dte_bucket"] = pd.cut(df["dte_approx"], bins=dte_cuts,
                              labels=dte_labs, right=True)

    present = [l for l in dte_labs if (df["dte_bucket"] == l).any()]
    pos = np.arange(len(present))
    medians = [df[df["dte_bucket"] == l]["resid"].median() * 100 for l in present]
    q25     = [df[df["dte_bucket"] == l]["resid"].quantile(0.25) * 100 for l in present]
    q75     = [df[df["dte_bucket"] == l]["resid"].quantile(0.75) * 100 for l in present]

    err_lo = np.array(medians) - np.array(q25)
    err_hi = np.array(q75) - np.array(medians)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(pos, medians, color="C0", alpha=0.7, zorder=3)
    ax.errorbar(pos, medians, yerr=[err_lo, err_hi],
                fmt="none", color="k", capsize=4, zorder=4)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(pos)
    ax.set_xticklabels(present)
    ax.set_ylabel("Model − Market IV (pp)")
    ax.set_title(f"{model_name.capitalize()} Win {label}: residuals by DTE bucket")
    _strip(ax)
    ax.grid(alpha=0.25, lw=0.4, axis="y")

    fig.tight_layout()
    fname = f"{FIGS}/{model_name}/residuals_maturity_{model_name}_dte{dte}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}")


# ══════════════════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute and plot model residuals vs market IV."
    )
    parser.add_argument("--model",    default="heston", choices=["heston", "merton"])
    parser.add_argument("--window",   default="B",      choices=["A", "B", "C"])
    parser.add_argument("--max-days", type=int,         default=None,
                        help="Limit to first N dates (smoke-test mode)")
    args = parser.parse_args()

    dte = WINDOW_DTE[args.window]

    df = compute_residuals(args.model, dte, max_days=args.max_days)
    csv_path = f"{TABLES}/residuals_{args.model}_dte{dte}.csv"
    df.to_csv(csv_path, index=False)
    print(f"  {len(df):,} residual records → {csv_path}")

    plot_residuals_moneyness(df, args.model, dte, args.window)
    plot_residuals_maturity( df, args.model, dte, args.window)

    print("\nDone.")

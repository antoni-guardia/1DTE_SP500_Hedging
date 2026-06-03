# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.global_variables import ESSVI_BOUNDS_A_BY_DTE, ESSVI_BOUNDS_C, ESSVI_EPS

_DTE_WINDOWS = {7: "SW (DTE≤7)", 30: "MW (DTE≤30)", 90: "LW (DTE≤90)"}
_PERCENTILES = [1, 5, 25, 50, 75, 95, 99, 99.9]


def _compute_a(df: pd.DataFrame) -> pd.Series:
    """
    Recover Mignone `a` increments from stored (theta, rho) per date.

    For consecutive maturities (T_{i-1}, T_i):
        p_i   = max((1+rho_{i-1})/(1+rho_i),  (1-rho_{i-1})/(1-rho_i))
        a_i   = theta_i  -  theta_{i-1} * p_i

    Returns a flat Series of all a values (one per consecutive pair per date).
    """
    a_vals = []
    for _, grp in df.groupby("date"):
        grp = grp.sort_values("T_v")
        theta = grp["theta"].values
        rho = grp["rho"].values
        for i in range(1, len(theta)):
            p = max(
                (1.0 + rho[i - 1]) / (1.0 + rho[i]),
                (1.0 - rho[i - 1]) / (1.0 - rho[i]),
            )
            a_vals.append(theta[i] - theta[i - 1] * p)
    return pd.Series(a_vals, name="a")


def _compute_c(df: pd.DataFrame) -> pd.Series:
    """
    Recover Mignone `c` fractions from stored (theta, rho, psi) per date.

    c_i = (psi_i - A_psi_i) / (C_psi_i - A_psi_i)

    where C_psi and A_psi are computed by replaying the forward Mignone sweep.
    Returns a flat Series of all c values (one per maturity per date).
    """
    c_vals = []
    for _, grp in df.groupby("date"):
        grp = grp.sort_values("T_v")
        theta = grp["theta"].values
        rho   = grp["rho"].values
        psi   = grp["psi"].values
        N = len(theta)
        if N < 2:
            continue

        p = np.array([
            max((1.0 + rho[i - 1]) / (1.0 + rho[i]),
                (1.0 - rho[i - 1]) / (1.0 - rho[i]))
            for i in range(1, N)
        ])
        f = np.minimum(4.0 / (1.0 + np.abs(rho)),
                       2.0 * np.sqrt(theta / (1.0 + np.abs(rho))))

        # slice 0
        C0 = min([f[0]] + [f[j] / np.prod(p[:j]) for j in range(1, N)])
        A0 = 0.0
        c_vals.append((psi[0] - A0) / (C0 - A0) if C0 > A0 else 0.5)

        for i in range(1, N):
            backward_ceil = psi[i - 1] * theta[i] / theta[i - 1]
            Ci = min([backward_ceil, f[i]]
                     + [f[j] / np.prod(p[i:j]) for j in range(i + 1, N)])
            Ai = psi[i - 1] * p[i - 1]
            c_vals.append((psi[i] - Ai) / (Ci - Ai) if Ci > Ai else 0.5)

    return pd.Series(c_vals, name="c")


# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

summary_rows = []

for ax, (dte, label) in zip(axes, _DTE_WINDOWS.items()):
    path = f"data/calibration/essvi/dte{dte}.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    a = _compute_a(df)

    lo_bound, hi_bound = ESSVI_BOUNDS_A_BY_DTE[dte]

    # Clip extreme outliers for display (beyond 200% of current upper bound)
    clip_hi = hi_bound * 3
    a_plot = a.clip(upper=clip_hi)

    ax.hist(
        a_plot, bins=80, density=True, color="steelblue", alpha=0.75, edgecolor="none"
    )
    ax.axvline(
        hi_bound, color="red", lw=1.5, ls="--", label=f"current upper ({hi_bound:.4f})"
    )
    ax.axvline(
        lo_bound,
        color="orange",
        lw=1.5,
        ls="--",
        label=f"current lower ({lo_bound:.2e})",
    )

    pcts = np.percentile(a, _PERCENTILES)
    ax.axvline(pcts[-2], color="green", lw=1.2, ls=":", label=f"p99 ({pcts[-2]:.5f})")

    ax.set_title(f"{label}  (n={len(a):,})")
    ax.set_xlabel("a")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)

    pct_above = float((a > hi_bound).mean() * 100)
    pct_below = float((a < lo_bound).mean() * 100)
    summary_rows.append(
        {
            "window": label,
            "dte": dte,
            "n": len(a),
            "min": float(a.min()),
            "p1": float(pcts[0]),
            "p5": float(pcts[1]),
            "p25": float(pcts[2]),
            "p50": float(pcts[3]),
            "p75": float(pcts[4]),
            "p95": float(pcts[5]),
            "p99": float(pcts[6]),
            "p99.9": float(pcts[7]),
            "max": float(a.max()),
            "current_lo": lo_bound,
            "current_hi": hi_bound,
            "pct_clipped_lo (%)": round(pct_below, 3),
            "pct_clipped_hi (%)": round(pct_above, 3),
        }
    )

plt.suptitle(
    "Mignone eSSVI — `a` parameter empirical distribution vs current bounds", y=1.01
)
plt.tight_layout()
plt.show()

# %%
summary = pd.DataFrame(summary_rows).set_index("window")
print("\n=== a-parameter percentile summary ===")
print(summary.to_string())

# %%
print("\n=== Bound adequacy ===")
for row in summary_rows:
    w = row["window"]
    pct_lo = row["pct_clipped_lo (%)"]
    pct_hi = row["pct_clipped_hi (%)"]
    status_hi = "OK" if pct_hi < 1.0 else f"TIGHT ({pct_hi:.2f}% clipped)"
    print(f"  {w}: lower {pct_lo:.3f}% clipped | upper {status_hi}")
    if pct_hi >= 1.0:
        suggested = round(row["p99.9"] * 1.2, 5)
        print(f"    → suggested upper bound: {suggested:.5f}  (1.2 × p99.9)")

# %%
# ------------------------------------------------------------------
# c parameter distribution
# ------------------------------------------------------------------
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

c_lo, c_hi = ESSVI_BOUNDS_C
c_summary_rows = []

for ax, (dte, label) in zip(axes2, _DTE_WINDOWS.items()):
    path = f"data/calibration/essvi/dte{dte}.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    c = _compute_c(df).clip(0, 1)

    ax.hist(c, bins=80, density=True, color="darkorange", alpha=0.75, edgecolor="none")
    ax.axvline(c_lo, color="red",   lw=1.5, ls="--", label=f"bound lo ({c_lo:.2e})")
    ax.axvline(c_hi, color="red",   lw=1.5, ls="--", label=f"bound hi ({c_hi:.4f})")

    pcts = np.percentile(c, _PERCENTILES)
    ax.axvline(pcts[0],  color="green", lw=1.2, ls=":", label=f"p1  ({pcts[0]:.3f})")
    ax.axvline(pcts[-1], color="green", lw=1.2, ls=":",  label=f"p99.9 ({pcts[-1]:.3f})")

    ax.set_title(f"{label}  (n={len(c):,})")
    ax.set_xlabel("c")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)

    c_summary_rows.append({
        "window": label,
        "dte":    dte,
        "n":      len(c),
        "p1":     float(pcts[0]),
        "p5":     float(pcts[1]),
        "p25":    float(pcts[2]),
        "p50":    float(pcts[3]),
        "p75":    float(pcts[4]),
        "p95":    float(pcts[5]),
        "p99":    float(pcts[6]),
        "p99.9":  float(pcts[7]),
        "pct_at_lo (%)": round(float((c <= c_lo + ESSVI_EPS).mean() * 100), 3),
        "pct_at_hi (%)": round(float((c >= c_hi - ESSVI_EPS).mean() * 100), 3),
    })

plt.suptitle("Mignone eSSVI — `c` parameter empirical distribution", y=1.01)
plt.tight_layout()
plt.show()

# %%
c_summary = pd.DataFrame(c_summary_rows).set_index("window")
print("\n=== c-parameter percentile summary ===")
print(c_summary.to_string())
print(f"\n  Bounds: c ∈ ({c_lo:.2e}, {c_hi:.4f})")
print("  (c near 0 → psi at lower feasibility bound; c near 1 → psi at butterfly ceiling)")
# %%

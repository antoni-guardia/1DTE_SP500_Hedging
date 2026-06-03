# %%
"""
eSSVI binding diagnostic — Step 3.

Reconstructs C_ψ, A_ψ, and implied c from stored (theta, rho, psi) using the
CORRECTED formula (including the backward calendar-spread ceiling
psi_{i-1} * theta_i / theta_{i-1}).

If c_reconstructed > 1 the stored psi exceeded the corrected ceiling, meaning
the calibration bug was actively exercised on that slice-day.
"""
import numpy as np
import pandas as pd


def _psi_bounds_from_params(theta, rho, psi):
    """
    Given per-slice (theta, rho, psi) arrays (sorted short→long), compute
    C_psi and A_psi under the corrected Mingone formula and back out c.

    Returns C_psi, A_psi, c_implied arrays of the same length.
    """
    N = len(theta)
    if N < 2:
        return np.array([np.nan]), np.array([0.0]), np.array([np.nan])

    p = np.array([
        max(
            (1.0 + rho[i - 1]) / (1.0 + rho[i]),
            (1.0 - rho[i - 1]) / (1.0 - rho[i]),
        )
        for i in range(1, N)
    ])
    f = 4.0 * theta / (1.0 + np.abs(rho))

    # First slice: no backward ceiling
    C_psi_list = [min([f[0]] + [f[j] / np.prod(p[:j]) for j in range(1, N)])]
    A_psi_list = [0.0]

    for i in range(1, N):
        backward_ceil = psi[i - 1] * theta[i] / theta[i - 1]
        fwd = [f[j] / np.prod(p[i:j]) for j in range(i + 1, N)]
        C_psi_list.append(min([backward_ceil, f[i]] + fwd))
        A_psi_list.append(psi[i - 1] * p[i - 1])

    C_psi = np.array(C_psi_list)
    A_psi = np.array(A_psi_list)

    denom = C_psi - A_psi
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(denom > 1e-12, (psi - A_psi) / denom, np.nan)

    return C_psi, A_psi, c


def _run(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["date"])

    records = []
    for date, grp in df.groupby("date"):
        grp = grp.sort_values("T_v").reset_index(drop=True)
        theta = grp["theta"].values
        rho   = grp["rho"].values
        psi   = grp["psi"].values
        N = len(theta)

        C_psi, A_psi, c = _psi_bounds_from_params(theta, rho, psi)
        f_gj = 4.0 * theta / (1.0 + np.abs(rho))

        for i in range(N):
            backward_ceil = (psi[i - 1] * theta[i] / theta[i - 1]) if i > 0 else np.nan
            records.append({
                "date":          date,
                "slice":         i,
                "T_days":        round(grp["T_v"].iloc[i] * 252),
                "theta":         theta[i],
                "rho":           rho[i],
                "psi":           psi[i],
                "f_GJ":          f_gj[i],
                "backward_ceil": backward_ceil,
                "A_psi":         A_psi[i],
                "C_psi":         C_psi[i],
                "c":             c[i],
                # key flags
                "bug_active":    bool(psi[i] > C_psi[i] + 1e-10),   # ψ violated corrected ceiling
                "c_at_ceil":     bool(c[i] > 0.95) if not np.isnan(c[i]) else False,
                "c_at_floor":    bool(c[i] < 0.05) if not np.isnan(c[i]) else False,
                "backward_binds": (
                    (i > 0) and (not np.isnan(backward_ceil)) and
                    (backward_ceil <= f_gj[i] - 1e-10) and
                    (backward_ceil <= min([f_gj[j] / np.prod(
                        np.array([max((1+rho[k-1])/(1+rho[k]), (1-rho[k-1])/(1-rho[k]))
                                  for k in range(1, len(theta))])[i:j]
                    ) for j in range(i+1, len(theta))] or [np.inf]))
                ),
            })

    diag = pd.DataFrame(records)

    # ---- global summary -----------------------------------------------
    print("\n=== eSSVI ψ Binding Diagnostic ===")
    print(f"CSV: {csv_path}")
    print(f"Slice-days: {len(diag)}  |  Days: {diag['date'].nunique()}")

    n_bug = diag["bug_active"].sum()
    print(f"\nBug exercised (ψ > corrected C_ψ): "
          f"{n_bug} / {len(diag)} slice-days  "
          f"({100*n_bug/len(diag):.1f}%)")

    # ---- per-slice breakdown -------------------------------------------
    print()
    for sl_i in sorted(diag["slice"].unique()):
        sl = diag[diag["slice"] == sl_i]
        t_label = f"~{int(sl['T_days'].median())}DTE"
        n = len(sl)
        n_bug_sl   = sl["bug_active"].sum()
        n_ceil_sl  = sl["c_at_ceil"].sum()
        n_floor_sl = sl["c_at_floor"].sum()
        c_vals = sl["c"].dropna()
        print(
            f"Slice {sl_i} ({t_label})  n={n}\n"
            f"  ψ > corrected C_ψ (bug active): {n_bug_sl} ({100*n_bug_sl/n:.0f}%)\n"
            f"  c near ceiling (≥0.95):          {n_ceil_sl} ({100*n_ceil_sl/n:.0f}%)\n"
            f"  c near floor   (≤0.05):          {n_floor_sl} ({100*n_floor_sl/n:.0f}%)\n"
            f"  c: median={c_vals.median():.3f}  mean={c_vals.mean():.3f}  "
            f"std={c_vals.std():.3f}  p5={c_vals.quantile(.05):.3f}  p95={c_vals.quantile(.95):.3f}"
        )
        # breakdown by whether backward_ceil was the binding term
        n_back = sl["backward_binds"].sum()
        print(f"  backward_ceil is binding term:   {n_back} ({100*n_back/n:.0f}%)\n")

    # ---- binding term distribution (when bug is active) ----------------
    bug_df = diag[diag["bug_active"] & (diag["slice"] > 0)].copy()
    if len(bug_df) > 0:
        ratio = bug_df["psi"] / bug_df["C_psi"]
        print(f"When bug active: ψ/C_ψ(corrected)  "
              f"median={ratio.median():.3f}  max={ratio.max():.3f}")

    return diag


# %%
if __name__ == "__main__":
    import os
    for dte in [7]:
        csv = f"data/calibration/essvi/dte{dte}.csv"
        if os.path.exists(csv):
            diag = _run(csv)
        else:
            print(f"Not found: {csv}")
# %%
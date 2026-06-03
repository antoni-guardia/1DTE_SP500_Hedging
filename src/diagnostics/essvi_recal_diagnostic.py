"""
Recalibrate eSSVI (DTE7) with the corrected C_ψ formula and report:
  1. New RMSE vs old baseline
  2. Distribution of cᵢ per slice
  3. Interval width C_ψ,ᵢ − A_ψ,ᵢ per slice
"""
import os
import time
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.utils.market_data import load_surfaces_dte7
from src.global_variables import ESSVI_BOUNDS_A_BY_DTE


# ---------------------------------------------------------------------------
# Worker (runs in subprocess — no shared state)
# ---------------------------------------------------------------------------

def _calibrate_day(packed):
    date, surface, a_bound = packed
    from src.semi_parametric.essvi.mingone_calibration import MingoneESSVI
    import numpy as np

    model = MingoneESSVI(surface)
    theta, rho, psi, rmse, _c = model.calibration(a_bound=a_bound, use_de=False)
    N = len(model.T)

    # Reconstruct C_ψ, A_ψ, c from corrected formula (same logic as calibration.py)
    rho_a  = np.array(rho)
    theta_a = np.array(theta)
    psi_a   = np.array(psi)

    if N >= 2:
        p = np.array([
            max((1 + rho_a[k-1]) / (1 + rho_a[k]),
                (1 - rho_a[k-1]) / (1 - rho_a[k]))
            for k in range(1, N)
        ])
        f = 4 * theta_a / (1 + np.abs(rho_a))
        C_list = [min([f[0]] + [f[j] / np.prod(p[:j]) for j in range(1, N)])]
        A_list = [0.0]
        for k in range(1, N):
            bc  = psi_a[k-1] * theta_a[k] / theta_a[k-1]
            fwd = [f[j] / np.prod(p[k:j]) for j in range(k+1, N)]
            C_list.append(min([bc, f[k]] + fwd))
            A_list.append(psi_a[k-1] * p[k-1])
        C_arr = np.array(C_list)
        A_arr = np.array(A_list)
    else:
        C_arr = A_arr = np.full(N, np.nan)

    denom = C_arr - A_arr
    c_arr = np.where(denom > 1e-12, (psi_a - A_arr) / denom, np.nan)

    rows = []
    for i, T in enumerate(model.T):
        rows.append({
            "date":           date,
            "T_v":            T,
            "dte":            round(T * 252),
            "theta":          theta_a[i],
            "rho":            rho_a[i],
            "psi":            psi_a[i],
            "rmse_iv":        rmse,
            "c":              float(c_arr[i]),
            "C_psi":          float(C_arr[i]),
            "A_psi":          float(A_arr[i]),
            "interval_width": float(denom[i]),
        })
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(out_csv="data/calibration/essvi/dte7_fixed.csv", n_workers=None):
    print("Loading DTE7 surfaces…")
    sd = load_surfaces_dte7()
    dates = sorted(sd.keys())
    n = len(dates)
    a_bound = ESSVI_BOUNDS_A_BY_DTE[7]

    if n_workers is None:
        n_workers = max(1, os.cpu_count())
    n_workers = min(n_workers, n)

    packed = [(d, sd[d], a_bound) for d in dates]
    all_rows = []
    t0 = time.perf_counter()
    done = 0

    print(f"Calibrating {n} days with {n_workers} workers…")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_calibrate_day, p): p[0] for p in packed}
        for fut in as_completed(futs):
            rows = fut.result()
            all_rows.extend(rows)
            done += 1
            if done % 100 == 0 or done == n:
                elapsed = time.perf_counter() - t0
                print(f"  {done}/{n}  {elapsed:.0f}s elapsed")

    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "T_v"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    elapsed = time.perf_counter() - t0
    print(f"Saved {len(df)} rows → {out_csv}  ({elapsed:.1f}s)")
    return df


def diagnostics(df, old_rmse_mean=0.0178, old_rmse_median=None):
    # ---- 1. RMSE -------------------------------------------------------
    rmse_by_day = df.groupby("date")["rmse_iv"].first()
    new_mean   = rmse_by_day.mean()
    new_median = rmse_by_day.median()
    print("\n=== 1. RMSE ===")
    print(f"Old mean RMSE:    {old_rmse_mean*100:.2f}pp")
    print(f"New mean RMSE:    {new_mean*100:.2f}pp  (Δ = {(new_mean-old_rmse_mean)*100:+.2f}pp)")
    print(f"New median RMSE:  {new_median*100:.2f}pp")

    # ---- 2. c distribution per slice ----------------------------------
    print("\n=== 2. c distribution per slice ===")
    eps = 1e-4  # ESSVI_BOUNDS_C lower bound
    for sl in sorted(df["dte"].dropna().unique()):
        sl_df = df[df["dte"] == sl]["c"].dropna()
        if len(sl_df) == 0:
            continue
        n_ceil  = (sl_df > 1 - 2*eps).sum()
        n_floor = (sl_df < 2*eps).sum()
        print(
            f"  DTE~{int(sl):2d}  n={len(sl_df):4d}  "
            f"median={sl_df.median():.3f}  mean={sl_df.mean():.3f}  "
            f"p5={sl_df.quantile(.05):.3f}  p95={sl_df.quantile(.95):.3f}  "
            f"pinned_ceil={n_ceil} ({100*n_ceil/len(sl_df):.0f}%)  "
            f"pinned_floor={n_floor} ({100*n_floor/len(sl_df):.0f}%)"
        )

    # ---- 3. Interval width per slice ----------------------------------
    print("\n=== 3. Interval width C_ψ − A_ψ per slice ===")
    for sl in sorted(df["dte"].dropna().unique()):
        sl_df = df[df["dte"] == sl]["interval_width"].dropna()
        if len(sl_df) == 0:
            continue
        n_collapsed = (sl_df < 1e-6).sum()
        print(
            f"  DTE~{int(sl):2d}  n={len(sl_df):4d}  "
            f"median={sl_df.median():.4e}  p5={sl_df.quantile(.05):.4e}  "
            f"p1={sl_df.quantile(.01):.4e}  "
            f"collapsed(<1e-6)={n_collapsed} ({100*n_collapsed/len(sl_df):.0f}%)"
        )


if __name__ == "__main__":
    old_df = pd.read_csv("data/calibration/essvi/dte7.csv", parse_dates=["date"])
    old_mean = old_df.groupby("date")["rmse_iv"].first().mean()
    print(f"Old calibration mean RMSE: {old_mean*100:.2f}pp")

    df = run()
    diagnostics(df, old_rmse_mean=old_mean)
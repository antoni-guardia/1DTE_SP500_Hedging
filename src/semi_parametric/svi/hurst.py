import pandas as pd
import numpy as np
from scipy.stats import linregress

if __name__ == "__main__":

    df = pd.read_csv("data/calibration/lsc/lsc_raw.csv")

    short_only = df[(df["T_v"] >= 7 / 365) & (df["T_v"] <= 365 / 365)]

    hurst_rows = []
    for date, grp in short_only.groupby("date"):
        log_T = np.log(grp["T_v"].values)
        eps = 1e-6
        log_abs_skew = np.log(np.abs(grp["skew"].values) + eps)
        valid = np.isfinite(log_T) & np.isfinite(log_abs_skew)
        n = int(valid.sum())
        if n < 2:
            continue
        slope, _, r, _, se = linregress(log_T[valid], log_abs_skew[valid])
        hurst_rows.append(
            {
                "date": date,
                "H": slope + 0.5,
                "slope": slope,
                "r2": r**2,
                "se": se,
                "n_maturities": n,
            }
        )

    hurst = pd.DataFrame(hurst_rows)

    print("\n=== Empirical Hurst exponent  log|skew| ~ (H-0.5)·log(T) ===")
    print(f"  Days fitted           : {len(hurst)}  (≥2 maturities with clean skew)")
    print(f"  Median maturities/day : {hurst['n_maturities'].median():.0f}")
    print()
    print(
        hurst["H"]
        .describe(percentiles=[0.05, 0.25, 0.50, 0.75, 0.95])
        .round(3)
        .to_string()
    )
    print()
    print(f"  Median R²  : {hurst['r2'].median():.3f}  (log-log linearity)")
    print(f"  Gatheral et al. (2018) SPX reference: H ≈ 0.10")

    hurst_hq = hurst[(hurst["n_maturities"] >= 3) & (hurst["r2"] >= 0.95)]
    if len(hurst_hq) > 0:
        print(f"\n  High-quality subset (n≥3, R²≥0.8): {len(hurst_hq)} days")
        print(
            f"  Median H = {hurst_hq['H'].median():.3f}  "
            f"IQR [{hurst_hq['H'].quantile(.25):.3f}, {hurst_hq['H'].quantile(.75):.3f}]"
        )

    print("\n  H by VIX regime (median):")
    print(
        hurst_hq.merge(
            short_only[["date", "vix_cat"]].drop_duplicates(), on="date", how="left"
        )
        .groupby("vix_cat")["H"]
        .median()
        .round(3)
        .to_string()
    )

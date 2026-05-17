"""
Standalone runner for Items 1, 3, 12 (skew analysis).
Run AFTER re-calibration with N=4096.

    python -m src.diagnostics.run_items_3_1
"""
from src.diagnostics.calibration_diagnostics import (
    load_all,
    compute_rmse_by_dte,
    compute_daily_1dte_residuals,
    compute_1dte_skew_analysis,
)

if __name__ == "__main__":
    print("Loading calibration data + VIX...")
    dfs = load_all()

    print("\n=== Item 3: RMSE by DTE bucket ===")
    compute_rmse_by_dte(dfs, sample_every=10)

    print("\n=== Item 1 + 12: Daily 1DTE residuals + skew analysis ===")
    _, df_opts = compute_daily_1dte_residuals(dfs)
    compute_1dte_skew_analysis(df_opts)

    print("\nDone.")

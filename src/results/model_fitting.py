import pandas as pd

pd.set_option("display.width", 200)

_COLS = ["iv_mean", "iv_p50", "iv_p95", "pr_mean", "pr_p50", "pr_p95", "cov"]


def _print_fit_table(path, title, models):
    df = pd.read_csv(path)
    print(f"\n{title}")
    for dte, g in df.groupby("dte"):
        g = g.set_index("model")[_COLS].reindex(
            [m for m in models if m in g.set_index("model").index]
        )
        print(f"\n  DTE={dte}")
        print(g.to_string())


def fit_summary_all():
    """Full-surface IV-RMSE (%) / Price-RMSE ($) by calibration window and model."""
    _print_fit_table(
        "data/diagnostics/tables/fit_summary_surface_sw.csv",
        "Global model fit summary (full sample surface)",
        models=[
            "BS",
            "BS_SS",
            "Merton",
            "Heston",
            "Bates",
            "SVI",
            "Corbetta",
            "Mingone",
        ],
    )


def fit_summary_1dte():
    """Same metrics restricted to 1DTE options only, wide calibration windows."""
    _print_fit_table(
        "data/diagnostics/tables/fit_summary_1dte_sw.csv",
        "1DTE model fit summary",
        models=["BS", "BS_SS", "Merton", "Heston", "Bates", "Mingone"],
    )


if __name__ == "__main__":
    fit_summary_all()
    fit_summary_1dte()

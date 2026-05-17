import pandas as pd


def summary_stats():
    df = pd.read_parquet("data/cleaned/calibration_surface.parquet")

    summary = (
        df.groupby(["dte_bucket", "moneyness_cat"], observed=True)
        .agg(
            count=("mid_price", "size"),
            avg_mid=("mid_price", "mean"),
            avg_iv=("iv_mid", "mean"),
            avg_rel_spread=("rel_spread", "mean"),
        )
        .round(4)
    )

    summary_table = summary.unstack("dte_bucket")
    print(summary_table.to_string())

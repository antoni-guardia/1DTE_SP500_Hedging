import argparse

import pandas as pd

from src.utils.market_data import load_hedge_data
from src.hedging.strategy import run_all, _CAL_PATHS

_ALL_WINDOWS = ["dte1", "dte7", "dte30"]


def _run_window(df: pd.DataFrame, window: str) -> None:
    print(f"\n{'='*60}")
    print(f"  Window: {window}")
    print(f"{'='*60}")
    run_all(
        df=df,
        ladder_path=f"data/hedging/ladder_{window}.csv",
        portfolios_path=f"data/hedging/portfolio_{window}.csv",
        window=window,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 1DTE hedging experiment")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument(
        "--window", choices=_ALL_WINDOWS, help="Run a single calibration window"
    )
    grp.add_argument(
        "--all-windows",
        action="store_true",
        help="Run all three windows sequentially (needed for window selection)",
    )
    args = parser.parse_args()

    df_all = load_hedge_data()
    d1 = df_all[df_all["bday_dte"] == 1].copy()
    end_date = d1["date"].max()
    start_date = end_date - pd.Timedelta(days=365)
    df_year = d1[d1["date"] >= start_date].copy()
    print(
        f"Loaded {df_year['date'].nunique()} dates "
        f"({start_date.date()} to {end_date.date()}, trailing 365 days)."
    )

    if args.all_windows:
        for w in _ALL_WINDOWS:
            _run_window(df_year, w)
    else:
        _run_window(df_year, args.window)

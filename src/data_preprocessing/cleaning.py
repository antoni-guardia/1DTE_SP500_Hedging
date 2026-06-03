# %%
import pandas as pd
import numpy as np


# %%


def _log_day_drops(dates_before, dates_after, dte1_before, dte1_after):
    dropped_days = sorted(dates_before - dates_after)
    all_dropped_1dte = dte1_before - dte1_after
    dropped_1dte_only = sorted(all_dropped_1dte - (dates_before - dates_after))
    print(
        f"    Days: {len(dates_after):,} remaining  ({len(dropped_days):,} dropped)"
        f"  |  1DTE days: {len(dte1_after):,} remaining  ({len(all_dropped_1dte):,} dropped)"
    )
    for d in dropped_days:
        mark = "  [had 1DTE]" if d in dte1_before else ""
        print(f"      - {d.date()}{mark}")
    for d in dropped_1dte_only:
        print(f"      - {d.date()}  [1DTE contracts lost, day survives]")


def load_data(path="data/merged/spx_options.parquet"):
    op = pd.read_parquet(path)
    op["date"] = pd.to_datetime(op["date"])
    op["exdate"] = pd.to_datetime(op["exdate"])

    n_raw = len(op)
    n_days = op["date"].nunique()
    n_1dte_days = op.loc[op["T_v"] <= 1 / 252 + 1e-9, "date"].nunique()
    print(
        f"  Raw records: {n_raw:,}  |  Days: {n_days:,}  |  1DTE days: {n_1dte_days:,}"
    )
    return op, n_raw


def apply_basic_filters(op):
    def _snap(op):
        return set(op["date"].unique()), set(op.loc[op["T_v"] <= 1 / 252 + 1e-9, "date"].unique())

    n_before = len(op)
    d0, d1_0 = _snap(op)

    op = op[op["dte"] >= 1].copy()
    d, d1 = _snap(op)
    print(
        f"  After DTE >= 1:              {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(d0, d, d1_0, d1)
    n_before, d0, d1_0 = len(op), d, d1

    op = op[op["best_bid"].notna() & (op["best_bid"] > 0)].copy()
    d, d1 = _snap(op)
    print(
        f"  After bid > 0:               {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(d0, d, d1_0, d1)
    n_before, d0, d1_0 = len(op), d, d1

    op = op[op["r_eff"].notna()].copy()
    d, d1 = _snap(op)
    print(
        f"  After rf_rate filter:        {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(d0, d, d1_0, d1)
    n_before, d0, d1_0 = len(op), d, d1

    op = op[op["mid_price"] >= 0.10].copy()
    d, d1 = _snap(op)
    print(
        f"  After mid >= $0.10:          {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(d0, d, d1_0, d1)
    n_before, d0, d1_0 = len(op), d, d1

    op["rel_spread"] = (op["best_offer"] - op["best_bid"]) / op["mid_price"]
    op = op[op["rel_spread"] <= 0.50].copy()
    d, d1 = _snap(op)
    print(
        f"  After rel_spread <= 0.50:    {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(d0, d, d1_0, d1)

    return op


def filter_otm(op):
    n_before = len(op)
    d0 = set(op["date"].unique())
    d1_0 = set(op.loc[op["T_v"] <= 1 / 252 + 1e-9, "date"].unique())
    # ATM (k == 0) kept as put only, matching BCC97 convention.
    otm = ((op["option_type"] == "call") & (op["k"] > 0)) | (
        (op["option_type"] == "put") & (op["k"] <= 0)
    )
    op = op[otm].copy()
    print(
        f"  After OTM filter:            {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(
        d0, set(op["date"].unique()), d1_0, set(op.loc[op["T_v"] <= 1 / 252 + 1e-9, "date"].unique())
    )
    return op


def filter_intrinsic(op):
    n_before = len(op)
    d0 = set(op["date"].unique())
    d1_0 = set(op.loc[op["T_v"] <= 1 / 252 + 1e-9, "date"].unique())
    df = np.exp(-op["r_eff"] * op["T_v"])
    call_violation = (op["option_type"] == "call") & (op["mid_price"] > op["F"] * df)
    put_violation = (op["option_type"] == "put") & (op["mid_price"] > op["K"] * df)
    op = op[~(call_violation | put_violation)].copy()
    print(
        f"  After intrinsic bounds:      {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(
        d0, set(op["date"].unique()), d1_0, set(op.loc[op["T_v"] <= 1 / 252 + 1e-9, "date"].unique())
    )
    return op


def compute_features(op):
    # Log-moneyness and K/F ratio
    op["k"] = np.log(op["K"] / op["F"])
    op["KF"] = op["K"] / op["F"]

    # Total implied variance w = iv_mid^2 * T_v  (SSVI notation)
    op["w"] = op["iv_mid"] ** 2 * op["T_v"]

    # Moneyness buckets (K/F breakpoints matching BCC97 S/K convention)
    op["moneyness_cat"] = pd.cut(
        op["KF"],
        bins=[0, 0.95, 0.98, 1.02, 1.05, np.inf],
        labels=["deep_otm_put", "otm_put", "atm", "otm_call", "deep_otm_call"],
        right=True,
    )

    op["dte_bucket"] = pd.cut(
        op["dte"],
        bins=[0, 1, 7, 30, 90, np.inf],
        labels=["1", "2-7", "8-30", "31-90", "91+"],
        right=True,
    )

    return op


def split_datasets(op):
    calibration = op.copy()
    hedge = op[op["T_v"] <= 1 / 252 + 1e-9].copy()
    return calibration, hedge


def print_diagnostics(op, calibration, hedge, n_raw):
    print("\n" + "=" * 65)
    print("CLEANING SUMMARY")
    print("=" * 65)
    print(f"  Raw records:                 {n_raw:>10,}")
    print(
        f"  After all filters:           {len(op):>10,}  ({len(op)/n_raw:.1%} retained)"
    )
    print(f"  Calibration surface:         {len(calibration):>10,}")
    print(f"  Hedge universe (1DTE):       {len(hedge):>10,}")
    print(f"\n  Date range: {op['date'].min().date()} to {op['date'].max().date()}")
    print(f"  Trading days: {op['date'].nunique()}")

    print(f"\n  DTE distribution in calibration surface:")
    dte_counts = calibration.groupby("dte").size()
    for d in [1, 2, 3, 5, 7, 14, 30, 60, 90, 180, 365]:
        if d in dte_counts.index:
            print(f"    DTE = {d:>4d}: {dte_counts[d]:>8,} contracts")
    print(f"    ({len(dte_counts)} unique DTE values total)")

    if not hedge.empty:
        print(f"\n  Hedge universe (1DTE):")
        print(f"    Trading days: {hedge['date'].nunique()}")
        print(
            f"    Avg contracts/day: {len(hedge) / max(hedge['date'].nunique(), 1):.0f}"
        )
        print(f"    K/F range: [{hedge['KF'].min():.4f}, {hedge['KF'].max():.4f}]")
        print(f"    k range:   [{hedge['k'].min():.4f}, {hedge['k'].max():.4f}]")
        print(
            f"    iv_mid range: [{hedge['iv_mid'].min():.4f}, {hedge['iv_mid'].max():.4f}]"
        )
        print(f"\n    Moneyness distribution:")
        for cat, count in hedge["moneyness_cat"].value_counts().sort_index().items():
            print(f"      {cat:>15s}: {count:>6,}  ({count/len(hedge):.1%})")

    iv_by_date = op.groupby("date")["iv_mid"].median()
    print(f"\n  Median iv_mid by date ({len(iv_by_date):,} dates):")
    if len(iv_by_date) > 0:
        print(f"    Mean:         {iv_by_date.mean():.4f}")
        print(f"    Median:       {iv_by_date.median():.4f}")
        print(
            f"    5th–95th:     [{iv_by_date.quantile(0.05):.4f}, {iv_by_date.quantile(0.95):.4f}]"
        )


def execute_cleaning():
    op, n_raw = load_data("data/merged/spx_options.parquet")
    op = apply_basic_filters(op)
    op = compute_features(op)   # adds k, KF, w, moneyness_cat, dte_bucket
    op = filter_otm(op)
    op = filter_intrinsic(op)

    calibration, hedge = split_datasets(op)
    print_diagnostics(op, calibration, hedge, n_raw)

    output_cols = [
        "date",
        "exdate",
        "dte",
        "dte_bucket",
        "option_type",
        "K",
        "F",
        "T_d",
        "T_v",
        "r_OM",
        "r_eff",
        "iv_mid",
        "iv_bid",
        "iv_ask",
        "iv_spread",
        "k",
        "KF",
        "w",
        "mid_price",
        "best_bid",
        "best_offer",
        "rel_spread",
        "moneyness_cat",
        "volume",
        "open_interest",
        "vix",
        "vix_cat",
    ]
    output_cols = [c for c in output_cols if c in calibration.columns]

    calibration[output_cols].to_parquet(
        "data/cleaned/calibration_surface.parquet", index=False
    )
    hedge[output_cols].to_parquet("data/cleaned/hedge_universe.parquet", index=False)
    print("\nSaved calibration_surface.parquet and hedge_universe.parquet")
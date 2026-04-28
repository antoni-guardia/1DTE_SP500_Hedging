# %%
import pandas as pd
import numpy as np
from src.stochastic_models.black_scholes.peter_jackel_iv_inverter import (
    peter_jackel_iv_inverter_vec as iv_from_price_vec,
)
from src.stochastic_models.black_scholes.pricer import bs_vega

# %%


_FSYNTH_FAILURES = {
    "no_common_strikes": 0,
    "bad_prices": 0,
    "missing_inputs": 0,
}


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


def compute_synthetic_forward(group):
    """
    F via ATM put-call parity at the strike closest to the q=0
    forward prior. Returns NaN on failure.
    """
    _nan = pd.Series({"F": np.nan})

    if group.empty:
        return _nan

    T = group["T"].iloc[0]
    r = group["r"].iloc[0]
    S0 = group["S"].iloc[0]
    if np.isnan(T) or T <= 0 or np.isnan(r) or np.isnan(S0) or S0 <= 0:
        _FSYNTH_FAILURES["missing_inputs"] += 1
        return _nan

    calls = group[group["option_type"] == "call"]
    puts = group[group["option_type"] == "put"]
    if calls.empty or puts.empty:
        _FSYNTH_FAILURES["no_common_strikes"] += 1
        return _nan

    common_strikes = np.intersect1d(calls["K"].values, puts["K"].values)
    if len(common_strikes) == 0:
        _FSYNTH_FAILURES["no_common_strikes"] += 1
        return _nan

    f_approx = S0 * np.exp(r * T)
    K_star = common_strikes[np.argmin(np.abs(common_strikes - f_approx))]

    C_star = calls.loc[calls["K"] == K_star, "mid_price"].values
    P_star = puts.loc[puts["K"] == K_star, "mid_price"].values
    if len(C_star) == 0 or len(P_star) == 0:
        _FSYNTH_FAILURES["bad_prices"] += 1
        return _nan

    C_star, P_star = C_star[0], P_star[0]
    if not (np.isfinite(C_star) and np.isfinite(P_star)):
        _FSYNTH_FAILURES["bad_prices"] += 1
        return _nan

    F = K_star + (C_star - P_star) * np.exp(r * T)
    if not np.isfinite(F) or F <= 0:
        _FSYNTH_FAILURES["bad_prices"] += 1
        return _nan

    return pd.Series({"F": F})


def compute_daily_q(daily_group, target_dte=30, min_dte=14, max_dte=60):
    """
    One q per date, estimated from the maturity closest to target_dte.
    Short maturities are avoided because 1/T amplifies parity noise into q.
    """
    valid = daily_group.dropna(subset=["F"])
    if valid.empty:
        return np.nan

    dte = valid["T"].values * 365.0
    mask = (dte >= min_dte) & (dte <= max_dte)
    if not mask.any():
        return np.nan

    candidates = valid.loc[mask].copy()
    candidates["_dist"] = np.abs(candidates["T"].values * 365.0 - target_dte)
    row = candidates.loc[candidates["_dist"].idxmin()]

    F, S0, r, T = row["F"], row["S"], row["r"], row["T"]
    if S0 <= 0 or T <= 0 or not np.isfinite(F) or F <= 0:
        return np.nan

    return r - np.log(F / S0) / T


def load_data(path="data/merged/spx_options.parquet"):
    op = pd.read_parquet(path)
    op["date"] = pd.to_datetime(op["date"])
    op["exdate"] = pd.to_datetime(op["exdate"])

    n_raw = len(op)
    n_days = op["date"].nunique()
    n_1dte_days = op.loc[op["dte"] == 1, "date"].nunique()
    print(
        f"  Raw records: {n_raw:,}  |  Days: {n_days:,}  |  1DTE days: {n_1dte_days:,}"
    )
    return op, n_raw


def apply_basic_filters(op):
    def _snap(op):
        return set(op["date"].unique()), set(op.loc[op["dte"] == 1, "date"].unique())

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

    op = op[op["r"].notna()].copy()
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


def compute_forwards(op):
    """
    Step 1: F per (date, exdate) via ATM parity.
    Step 2: q per date, from the maturity closest to 30DTE.
    Broadcast both back to the row-level frame.
    """
    n_before = len(op)

    # ---- F ----
    fwd_map = (
        op.groupby(["date", "exdate"])
        .apply(compute_synthetic_forward, include_groups=False)
        .reset_index()
    )
    n_fsynth_failed = fwd_map["F"].isna().sum()
    if n_fsynth_failed > 0:
        print(
            f"  WARNING: {n_fsynth_failed:,} (date, exdate) groups dropped — F failed"
        )
        total = sum(_FSYNTH_FAILURES.values())
        if total > 0:
            print(f"    F failure breakdown ({total:,} total):")
            for cat, cnt in _FSYNTH_FAILURES.items():
                if cnt > 0:
                    print(f"      {cat:>20s}: {cnt:>6,}  ({cnt/total:.1%})")
    fwd_map = fwd_map.dropna(subset=["F"])

    # ---- q per date (needs S and r per group → merge them in temporarily) ----
    meta = (
        op.groupby(["date", "exdate"])
        .agg(S=("S", "first"), r=("r", "first"), T=("T", "first"))
        .reset_index()
    )
    fwd_meta = fwd_map.merge(meta, on=["date", "exdate"], how="left")

    q_by_date = (
        fwd_meta.groupby("date")
        .apply(compute_daily_q, include_groups=False)
        .rename("q")
        .reset_index()
    )
    n_q_failed = q_by_date["q"].isna().sum()
    if n_q_failed > 0:
        print(
            f"  WARNING: {n_q_failed:,} dates dropped — no maturity in [14, 60] DTE for q"
        )
    q_by_date = q_by_date.dropna(subset=["q"])

    def _snap(op):
        return set(op["date"].unique()), set(op.loc[op["dte"] == 1, "date"].unique())

    # ---- merge both back ----
    d0, d1_0 = _snap(op)
    op = op.merge(fwd_map[["date", "exdate", "F"]], on=["date", "exdate"], how="inner")
    d, d1 = _snap(op)
    print(
        f"  After forward filter:        {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(d0, d, d1_0, d1)
    n_before_iv, d0, d1_0 = len(op), d, d1

    sigma_vals, below_intrinsic = iv_from_price_vec(
        prices=op["mid_price"].values,
        F=op["F"].values,
        K=op["K"].values,
        r=op["r"].values,
        T=op["T"].values,
        option_types=op["option_type"],
    )
    op["sigma"] = sigma_vals

    moneyness_bucket = pd.cut(
        op["K"].values / op["F"].values,
        bins=[0, 0.95, 0.98, 1.02, 1.05, np.inf],
        labels=["deep_otm_put", "otm_put", "atm", "otm_call", "deep_otm_call"],
        right=True,
    )
    print(f"  Price ≤ intrinsic:           {below_intrinsic.mean():.3%} of options")
    print(
        pd.Series(below_intrinsic, dtype=float)
        .groupby(moneyness_bucket)
        .mean()
        .rename("below_intrinsic_rate")
        .to_string()
    )

    op = op[op["sigma"].notna() & (op["sigma"] > 0)].copy()
    d, d1 = _snap(op)
    print(
        f"  After IV inversion:          {len(op):>10,}  (dropped {n_before_iv - len(op):,}"
        f", of which {int(below_intrinsic.sum()):,} price ≤ intrinsic)"
    )
    _log_day_drops(d0, d, d1_0, d1)
    d0, d1_0 = d, d1

    op = op.merge(q_by_date, on="date", how="inner")
    d, d1 = _snap(op)
    print(
        f"  After forward + q:           {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(d0, d, d1_0, d1)

    op["k"] = np.log(op["K"] / op["F"])
    return op


def filter_q(op, q_low=-0.01, q_high=0.05):
    """
    Filter dates (not rows) where q is implausible for SPX.
    Typical SPX q ~ 1-2%. Anything outside [-1%, 5%] is a data problem.
    """
    n_before = len(op)
    d0 = set(op["date"].unique())
    d1_0 = set(op.loc[op["dte"] == 1, "date"].unique())
    bad_dates = op.loc[(op["q"] < q_low) | (op["q"] > q_high), "date"].unique()
    if len(bad_dates) > 0:
        print(
            f"  WARNING: {len(bad_dates):,} dates with q outside [{q_low:.2%}, {q_high:.2%}]"
        )
    op = op[~op["date"].isin(bad_dates)].copy()
    print(
        f"  After q filter:              {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(
        d0, set(op["date"].unique()), d1_0, set(op.loc[op["dte"] == 1, "date"].unique())
    )
    return op


def filter_otm(op):
    n_before = len(op)
    d0 = set(op["date"].unique())
    d1_0 = set(op.loc[op["dte"] == 1, "date"].unique())
    # ATM (k == 0) kept as put only, matching BCC97 convention.
    otm = ((op["option_type"] == "call") & (op["k"] > 0)) | (
        (op["option_type"] == "put") & (op["k"] <= 0)
    )
    op = op[otm].copy()
    print(
        f"  After OTM filter:            {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(
        d0, set(op["date"].unique()), d1_0, set(op.loc[op["dte"] == 1, "date"].unique())
    )
    return op


def filter_intrinsic(op):
    n_before = len(op)
    d0 = set(op["date"].unique())
    d1_0 = set(op.loc[op["dte"] == 1, "date"].unique())
    df = np.exp(-op["r"] * op["T"])
    call_violation = (op["option_type"] == "call") & (op["mid_price"] > op["F"] * df)
    put_violation = (op["option_type"] == "put") & (op["mid_price"] > op["K"] * df)
    op = op[~(call_violation | put_violation)].copy()
    print(
        f"  After intrinsic bounds:      {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    _log_day_drops(
        d0, set(op["date"].unique()), d1_0, set(op.loc[op["dte"] == 1, "date"].unique())
    )
    return op


def compute_features(op):
    # Total implied variance w = sigma^2 * T  (SSVI notation)
    op["w"] = op["sigma"] ** 2 * op["T"]

    # BS vega
    valid = (op["T"] > 0) & (op["sigma"] > 0)
    op["vega"] = 0.0
    op.loc[valid, "vega"] = bs_vega(
        op.loc[valid, "F"].values,
        op.loc[valid, "K"].values,
        op.loc[valid, "T"].values,
        op.loc[valid, "sigma"].values,
        op.loc[valid, "r"].values,
    )

    # BCC97 moneyness buckets (S/K in the paper → equivalent K/F breakpoints)
    op["KF"] = op["K"] / op["F"]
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
    hedge = op[op["dte"] == 1].copy()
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
            f"    sigma range: [{hedge['sigma'].min():.4f}, {hedge['sigma'].max():.4f}]"
        )
        print(f"    S range:   [{hedge['S'].min():.1f}, {hedge['S'].max():.1f}]")
        print(f"\n    Moneyness distribution:")
        for cat, count in hedge["moneyness_cat"].value_counts().sort_index().items():
            print(f"      {cat:>15s}: {count:>6,}  ({count/len(hedge):.1%})")

    q_by_date = op.drop_duplicates("date")["q"].dropna()
    print(f"\n  Implied dividend yield q ({len(q_by_date):,} dates):")
    if len(q_by_date) > 0:
        print(f"    Mean:         {q_by_date.mean():.4%}")
        print(f"    Median:       {q_by_date.median():.4%}")
        print(
            f"    5th–95th:     [{q_by_date.quantile(0.05):.4%}, {q_by_date.quantile(0.95):.4%}]"
        )


def execute_cleaning():
    op, n_raw = load_data("data/merged/spx_options.parquet")
    op = apply_basic_filters(op)
    op = compute_forwards(op)
    op = filter_otm(op)
    op = filter_intrinsic(op)
    op = compute_features(op)

    calibration, hedge = split_datasets(op)
    print_diagnostics(op, calibration, hedge, n_raw)

    output_cols = [
        "secid",
        "date",
        "exdate",
        "option_type",
        "K",
        "S",
        "F",
        "r",
        "q",
        "T",
        "dte",
        "dte_bucket",
        "sigma",
        "k",
        "KF",
        "w",
        "vega",
        "mid_price",
        "best_bid",
        "best_offer",
        "rel_spread",
        "moneyness_cat",
        "volume",
        "open_interest",
        "optionid",
        "vix",
        "vix_cat",
    ]
    output_cols = [c for c in output_cols if c in calibration.columns]

    calibration[output_cols].to_parquet(
        "data/cleaned/calibration_surface.parquet", index=False
    )
    hedge[output_cols].to_parquet("data/cleaned/hedge_universe.parquet", index=False)
    print("\nSaved calibration_surface.parquet and hedge_universe.parquet")

# %%
import pandas as pd
import numpy as np
from scipy.stats import norm


def bs_vega_vec(F, K, T, sigma, r):
    sqrt_T = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * sqrt_T)
    return F * np.exp(-r * T) * norm.pdf(d1) * sqrt_T


def compute_synthetic_forward(group):
    """
    Compute synthetic forward F_synth and implied dividend yield q for a
    (date, exdate) group via put-call parity.

    F_synth : ATM put-call parity at K_star.
    q       : Implied continuously compounded dividend yield

    Returns pd.Series({"F_synth": ..., "q": ...}), with NaN on failure.
    """
    _nan = pd.Series({"F_synth": np.nan, "q": np.nan})

    if group.empty:
        return _nan

    f_om = group["F"].iloc[0]
    if np.isnan(f_om):
        return _nan

    T = group["T"].iloc[0]
    r = group["r"].iloc[0]
    S0 = group["S"].iloc[0]
    if np.isnan(T) or T <= 0 or np.isnan(r) or np.isnan(S0) or S0 <= 0:
        return _nan

    calls = group[group["option_type"] == "call"]
    puts = group[group["option_type"] == "put"]

    if calls.empty or puts.empty:
        return _nan

    common_strikes = np.intersect1d(calls["K"].values, puts["K"].values)
    if len(common_strikes) == 0:
        return _nan

    # ----- F_synth via ATM put-call parity -----
    K_star = common_strikes[np.argmin(np.abs(common_strikes - f_om))]

    C_star = calls.loc[calls["K"] == K_star, "mid_price"].values
    P_star = puts.loc[puts["K"] == K_star, "mid_price"].values

    if len(C_star) == 0 or len(P_star) == 0:
        return _nan

    C_star, P_star = C_star[0], P_star[0]
    if C_star <= 0 or P_star <= 0:
        return _nan

    F_synth = K_star + (C_star - P_star) * np.exp(r * T)

    if F_synth <= 0:
        return _nan
    if abs(F_synth - f_om) / f_om > 0.10:
        return _nan

    # ----- q from forward -----
    q = np.nan
    if len(common_strikes) >= 3:
        c_mid = calls.set_index("K")["mid_price"].reindex(common_strikes).values
        p_mid = puts.set_index("K")["mid_price"].reindex(common_strikes).values
        valid = ~(np.isnan(c_mid) | np.isnan(p_mid))
        if valid.sum() >= 3:
            q = r - np.log(F_synth / S0) / T

    return pd.Series({"F_synth": F_synth, "q": q})


def load_data(path="data/merged/spx_options.parquet"):
    op = pd.read_parquet(path)

    op["date"] = pd.to_datetime(op["date"])
    op["exdate"] = pd.to_datetime(op["exdate"])
    op["F"] = op["S"] * np.exp(op["r"] * op["T"])

    n_raw = len(op)
    print(f"  Raw records: {n_raw:,}")
    return op, n_raw


def apply_basic_filters(op):
    n_before = len(op)

    op = op[op["dte"] >= 1].copy()
    print(
        f"  After DTE >= 1:              {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    n_before = len(op)

    op = op[op["sigma"].notna() & (op["sigma"] > 0)].copy()
    print(
        f"  After IV filter:             {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    n_before = len(op)

    op = op[op["best_bid"].notna() & (op["best_bid"] > 0)].copy()
    print(
        f"  After bid > 0:               {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    n_before = len(op)

    op = op[op["r"].notna()].copy()
    print(
        f"  After rf_rate filter:        {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    n_before = len(op)

    op = op[op["mid_price"] >= 0.10].copy()
    print(
        f"  After mid >= $0.10:          {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    n_before = len(op)

    op["rel_spread"] = (op["best_offer"] - op["best_bid"]) / op["mid_price"]
    op = op[op["rel_spread"] <= 0.50].copy()
    print(
        f"  After rel_spread <= 0.50:    {len(op):>10,}  (dropped {n_before - len(op):,})"
    )

    return op


def compute_forwards(op):
    n_before = len(op)

    fwd_map = (
        op.groupby(["date", "exdate"])
        .apply(compute_synthetic_forward, include_groups=False)
        .reset_index()
    )

    # ---- drop failed forward groups ----
    n_failed = fwd_map["F_synth"].isna().sum()
    if n_failed > 0:
        print(
            f"  WARNING: {n_failed:,} (date, exdate) groups dropped — synthetic forward failed"
        )

    fwd_map = fwd_map[fwd_map["F_synth"].notna()]

    n_q_nan = fwd_map["q"].isna().sum()
    if n_q_nan > 0:
        print(f"  WARNING: {n_q_nan:,} groups with NaN q (dropping entire groups)")

    fwd_map = fwd_map[fwd_map["q"].notna()]

    # ---- merge cleaned map ----
    op = op.merge(fwd_map, on=["date", "exdate"], how="inner")

    has_om = op["F"].notna() & (op["F"] > 0)
    op["fwd_deviation"] = np.nan
    op.loc[has_om, "fwd_deviation"] = (
        np.abs(op.loc[has_om, "F_synth"] - op.loc[has_om, "F"]) / op.loc[has_om, "F"]
    )

    big_dev = op[op["fwd_deviation"] > 0.02]
    if len(big_dev) > 0:
        print(f"  WARNING: {len(big_dev):,} records with |F_synth - F_OM| / F_OM > 2%")

    print(
        f"  After forward computation:   {len(op):>10,}  (dropped {n_before - len(op):,})"
    )

    op["k"] = np.log(op["K"] / op["F_synth"])

    return op


def filter_q(op):
    n_before = len(op)

    q_low, q_high = -0.02, 0.15

    # Identify bad q
    bad_q = op["q"].notna() & ((op["q"] < q_low) | (op["q"] > q_high))
    n_bad = bad_q.sum()

    if n_bad > 0:
        print(
            f"  WARNING: {n_bad:,} records with q outside "
            f"[{q_low:.2%}, {q_high:.2%}]"
        )

        # Helpful breakdown (very useful in practice)
        by_dte = op.loc[bad_q].groupby("dte").size().sort_index()
        print("    Distribution by DTE (first 10):")
        for dte, cnt in by_dte.head(10).items():
            print(f"      DTE = {dte:>4d}: {cnt:>6,}")

    # Drop them
    op = op[~bad_q].copy()

    print(
        f"  After q filter:              {len(op):>10,}  (dropped {n_before - len(op):,})"
    )

    return op


def filter_otm(op):
    n_before = len(op)
    # ATM (k == 0) kept as put only, matching BCC97 convention.
    # Avoids double-counting ATM in calibration weighting.
    otm = ((op["option_type"] == "call") & (op["k"] > 0)) | (
        (op["option_type"] == "put") & (op["k"] <= 0)
    )
    op = op[otm].copy()
    print(
        f"  After OTM filter:            {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    return op


def filter_intrinsic(op):
    n_before = len(op)
    df = np.exp(-op["r"] * op["T"])
    call_violation = (op["option_type"] == "call") & (
        op["mid_price"] > op["F_synth"] * df
    )
    put_violation = (op["option_type"] == "put") & (op["mid_price"] > op["K"] * df)
    op = op[~(call_violation | put_violation)].copy()
    print(
        f"  After intrinsic bounds:      {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    return op


def filter_wings(op):
    n_before = len(op)
    op = op[np.abs(op["k"]) <= 3.0 * np.sqrt(op["T"])].copy()
    print(
        f"  After wing bound:            {len(op):>10,}  (dropped {n_before - len(op):,})"
    )
    return op


def compute_features(op):
    # Total implied variance w = sigma^2 * T  (SSVI notation)
    op["w"] = op["sigma"] ** 2 * op["T"]

    # BS vega
    valid = (op["T"] > 0) & (op["sigma"] > 0)
    op["vega"] = 0.0
    op.loc[valid, "vega"] = bs_vega_vec(
        op.loc[valid, "F_synth"].values,
        op.loc[valid, "K"].values,
        op.loc[valid, "T"].values,
        op.loc[valid, "sigma"].values,
        op.loc[valid, "r"].values,
    )

    # Moneyness ratio K/F for BCC97 bucket assignment
    op["KF"] = op["K"] / op["F_synth"]
    op["moneyness_cat"] = pd.cut(
        op["KF"],
        bins=[0, 0.95, 0.98, 1.02, 1.05, np.inf],
        labels=["deep_otm_put", "otm_put", "atm", "otm_call", "deep_otm_call"],
        right=True,
    )

    # Drop near-zero vega
    n_before = len(op)
    op = op[op["vega"] > 1e-10].copy()
    n_dropped = n_before - len(op)
    if n_dropped > 0:
        print(f"  Dropped {n_dropped:,} near-zero vega contracts")

    # Overwrite S to be consistent with F_synth (diagnostic only, same caveats as merging_df)
    op["S"] = op["F_synth"] * np.exp(-op["r"] * op["T"])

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

    dev = op["fwd_deviation"].dropna()
    print(f"\n  Synthetic vs OptionMetrics forward ({len(dev):,} records):")
    if len(dev) > 0:
        print(f"    Mean |dev|:   {dev.mean():.4%}")
        print(f"    Median:       {dev.median():.4%}")
        print(f"    95th pctl:    {dev.quantile(0.95):.4%}")
        print(f"    Max:          {dev.max():.4%}")

    q_vals = op["q"].dropna()
    print(f"\n  Implied dividend yield q ({len(q_vals):,} records with valid q):")
    if len(q_vals) > 0:
        print(f"    Mean:         {q_vals.mean():.4%}")
        print(f"    Median:       {q_vals.median():.4%}")
        print(
            f"    5th–95th:     [{q_vals.quantile(0.05):.4%}, {q_vals.quantile(0.95):.4%}]"
        )


# %%
if __name__ == "__main__":

    op, n_raw = load_data("data/merged/spx_options.parquet")
    op = apply_basic_filters(op)
    op = compute_forwards(op)
    # op = filter_q(op)
    op = filter_otm(op)
    op = filter_intrinsic(op)
    op = filter_wings(op)
    op = compute_features(op)

    calibration, hedge = split_datasets(op)
    print_diagnostics(op, calibration, hedge, n_raw)

    output_cols = [
        "secid",
        "date",
        "exdate",
        "option_type",  # 'call' / 'put'
        "K",  # strike
        "S",  # spot
        "F_synth",  # synthetic forward
        "r",  # risk-free rate
        "q",  # implied dividend yield
        "T",  # time to expiry (years)
        "dte",  # days to expiry
        "sigma",  # implied volatility
        "k",  # log-moneyness log(K/F)
        "KF",  # moneyness ratio K/F
        "w",  # total implied variance sigma^2 * T
        "vega",  # BS vega
        "mid_price",
        "best_bid",
        "best_offer",
        "rel_spread",
        "fwd_deviation",
        "moneyness_cat",
        "volume",
        "open_interest",
        "optionid",
    ]
    output_cols = [c for c in output_cols if c in calibration.columns]

    calibration[output_cols].to_parquet(
        "data/cleaned/calibration_surface.parquet", index=False
    )
    hedge[output_cols].to_parquet("data/cleaned/hedge_universe.parquet", index=False)
    print("\nSaved calibration_surface.parquet and hedge_universe.parquet")

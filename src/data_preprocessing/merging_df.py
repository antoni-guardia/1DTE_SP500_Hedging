import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

import exchange_calendars as xcals

from src.utils.market_data import load_vix_data
from src.stochastic_models.black_scholes.peter_jackel_iv_inverter import (
    peter_jackel_iv_inverter_vec,
)


def _build_tv(op: pd.DataFrame) -> pd.DataFrame:
    """
    Add T_v (NYSE business-day fraction) to op.

    Counts trading sessions strictly after the EOD observation date up to and
    including exdate, using the XNYS (NYSE) calendar from exchange_calendars.
    Rows with T_v <= 0 (same-day expiry) are dropped.

    Does NOT use pandas BDay — that calendar ignores NYSE holidays.
    """
    nyse = xcals.get_calendar("XNYS")

    pairs = op[["date", "exdate"]].drop_duplicates().copy()
    bday_counts = []
    for d, e in zip(pairs["date"], pairs["exdate"]):
        start = d + pd.Timedelta(days=1)
        if e < start:
            bday_counts.append(0)
        else:
            bday_counts.append(len(nyse.sessions_in_range(start, e)))
    pairs["bdays"] = bday_counts

    op = op.merge(pairs, on=["date", "exdate"])
    op["T_v"] = op["bdays"] / 252.0
    op.drop(columns=["bdays"], inplace=True)

    n_drop = (op["T_v"] <= 0).sum()
    if n_drop:
        print(f"  [T_v] Dropping {n_drop:,} rows with T_v <= 0 (same-day expiry)")
    return op[op["T_v"] > 0].copy()


def _interpolate_r_om(zc: pd.DataFrame, date_dte: pd.DataFrame) -> pd.DataFrame:
    """
    Interpolate OM zero rate for each (date, dte) pair.
    """
    results = []

    for dt, grp in zc.groupby("date"):
        days = grp["days"].values.astype(float)
        rates = grp["rate"].values.astype(float)
        valid = ~np.isnan(rates)

        if valid.sum() == 0:
            continue

        if valid.sum() == 1:
            # Only one node: constant extrapolation everywhere
            r_const = rates[valid][0]
            dtes = date_dte.loc[date_dte["date"] == dt, "dte"].values
            for d in dtes:
                results.append({"date": dt, "dte": int(d), "r_OM": r_const})
            continue

        idx = np.argsort(days[valid])
        s_days = days[valid][idx]
        s_rates = rates[valid][idx]

        # Linear interpolation / extrapolation above longest node
        f_lin = interp1d(s_days, s_rates, kind="linear", fill_value="extrapolate")

        dtes = date_dte.loc[date_dte["date"] == dt, "dte"].values
        for d in dtes:
            if d < s_days[0]:
                # Flat left: do not linearly extrapolate below the short end
                r = float(s_rates[0])
            else:
                r = float(f_lin(d))
            results.append({"date": dt, "dte": int(d), "r_OM": r})

    rf = pd.DataFrame(results)
    rf["r_OM"] = rf["r_OM"] / 100.0  # percentage points → decimal

    return rf


def _compute_forward_pcp(op: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate the forward price per (date, exdate) slice via put-call parity.

        F_candidate = K + exp(r_OM * T_d) * (C_mid − P_mid)
    """
    calls = op[op["option_type"] == "call"][
        ["date", "exdate", "K", "mid_price", "best_bid", "r_OM", "T_d"]
    ].rename(columns={"mid_price": "C_mid", "best_bid": "C_bid"})

    puts = op[op["option_type"] == "put"][
        ["date", "exdate", "K", "mid_price", "best_bid"]
    ].rename(columns={"mid_price": "P_mid", "best_bid": "P_bid"})

    pairs = calls.merge(puts, on=["date", "exdate", "K"])
    pairs = pairs[(pairs["C_bid"] > 0) & (pairs["P_bid"] > 0)]

    pairs["F_cand"] = pairs["K"] + np.exp(pairs["r_OM"] * pairs["T_d"]) * (
        pairs["C_mid"] - pairs["P_mid"]
    )

    fwd = (
        pairs.groupby(["date", "exdate"])["F_cand"]
        .median()
        .reset_index()
        .rename(columns={"F_cand": "F"})
    )

    n_slices_total = op[["date", "exdate"]].drop_duplicates().shape[0]
    n_slices_fwd = len(fwd)
    n_missing = n_slices_total - n_slices_fwd
    if n_missing:
        print(
            f"  [forward] {n_missing} slices had no qualifying PCP pairs — rows will be dropped"
        )

    op = op.merge(fwd, on=["date", "exdate"], how="left")
    n_no_fwd = op["F"].isna().sum()
    if n_no_fwd:
        print(f"  [forward] Dropping {n_no_fwd:,} rows with no forward estimate")
    return op.dropna(subset=["F"]).copy()


def _invert_ivs(op: pd.DataFrame) -> pd.DataFrame:
    """
    Invert iv_mid, iv_bid, iv_ask via Let's Be Rational under (F, r_eff, T_v).

    Rows where iv_mid is NaN (inversion failed on mid price) are dropped.
    iv_bid / iv_ask NaN rows are retained; iv_spread is NaN for those rows.

    OM impl_volatility is not used — it was computed under the calendar-day
    convention and is not comparable.
    """
    F = op["F"].values
    K = op["K"].values
    T_v = op["T_v"].values
    r_eff = op["r_eff"].values
    types = op["option_type"].values

    iv_mid, _ = peter_jackel_iv_inverter_vec(
        op["mid_price"].values, F, K, T_v, r_eff, types
    )
    iv_bid, _ = peter_jackel_iv_inverter_vec(
        op["best_bid"].values, F, K, T_v, r_eff, types
    )
    iv_ask, _ = peter_jackel_iv_inverter_vec(
        op["best_offer"].values, F, K, T_v, r_eff, types
    )

    op = op.copy()
    op["iv_mid"] = iv_mid
    op["iv_bid"] = iv_bid
    op["iv_ask"] = iv_ask
    op["iv_spread"] = iv_ask - iv_bid  # NaN where either leg failed

    n_failed_mid = int(np.isnan(iv_mid).sum())
    n_failed_bid = int(np.isnan(iv_bid).sum())
    n_failed_ask = int(np.isnan(iv_ask).sum())
    print(
        f"  [IV] LBR failures — mid: {n_failed_mid:,}  bid: {n_failed_bid:,}  "
        f"ask: {n_failed_ask:,}  (bid/ask NaN rows retained)"
    )

    return op.dropna(subset=["iv_mid"]).copy()


def validate_merged_dataset(df: pd.DataFrame) -> None:

    errors = []

    calls_pcp = df[df["option_type"] == "call"][
        [
            "date",
            "exdate",
            "K",
            "mid_price",
            "best_bid",
            "best_offer",
            "r_OM",
            "T_d",
            "F",
        ]
    ].rename(columns={"mid_price": "C_mid", "best_bid": "C_bid", "best_offer": "C_ask"})
    puts_pcp = df[df["option_type"] == "put"][
        ["date", "exdate", "K", "mid_price", "best_bid", "best_offer"]
    ].rename(columns={"mid_price": "P_mid", "best_bid": "P_bid", "best_offer": "P_ask"})

    cp_pairs = calls_pcp.merge(puts_pcp, on=["date", "exdate", "K"])
    cp_pairs = cp_pairs[(cp_pairs["C_bid"] > 0) & (cp_pairs["P_bid"] > 0)]

    cp_pairs = cp_pairs[np.abs(cp_pairs["K"] / cp_pairs["F"] - 1.0) < 0.05].copy()

    if len(cp_pairs) == 0:
        print("  [validate] PCP check: no near-ATM call-put pairs found")
    else:
        disc = np.exp(-cp_pairs["r_OM"] * cp_pairs["T_d"])
        pcp_lhs = cp_pairs["C_mid"] - cp_pairs["P_mid"]
        pcp_rhs = disc * (cp_pairs["F"] - cp_pairs["K"])
        pcp_err = np.abs(pcp_lhs - pcp_rhs)
        avg_half_spread = 0.5 * (
            (cp_pairs["C_ask"] - cp_pairs["C_bid"])
            + (cp_pairs["P_ask"] - cp_pairs["P_bid"])
        ).clip(lower=1e-4)
        cp_pairs["violated"] = pcp_err > 3.0 * avg_half_spread
        cp_pairs["pcp_err"] = pcp_err
        per_date_frac = cp_pairs.groupby("date")["violated"].mean()
        bad_dates = per_date_frac[per_date_frac > 0.10]
        if len(bad_dates):
            worst = cp_pairs.groupby("date")["pcp_err"].max().nlargest(3)
            print(
                f"  [validate] PCP check WARNING: {len(bad_dates)} dates have >10% "
                f"near-ATM pair violations (informational only — pipeline continues)\n"
                f"    worst (max PCP error per date):\n{worst.to_string()}"
            )
        else:
            print(
                f"  [validate] PCP check: OK  "
                f"({len(cp_pairs):,} near-ATM call-put pairs checked, "
                f"max error {pcp_err.max():.4f})"
            )

    bad_tv = int((df["T_v"] <= 0).sum())
    if bad_tv:
        errors.append(f"T_v <= 0 in {bad_tv} rows")
    else:
        print("  [validate] T_v > 0: OK")

    iv = df["iv_mid"].dropna()
    in_range = (iv >= 0.01) & (iv <= 5.0)
    frac = in_range.mean()
    p01 = float(iv.quantile(0.01))
    p99 = float(iv.quantile(0.99))
    print(
        f"  [validate] iv_mid in [0.01, 5.0]: {frac:.4%}  "
        f"(p1={p01:.4f}, p99={p99:.4f})"
    )
    if frac < 0.99:
        errors.append(
            f"iv_mid out of [0.01, 5.0] in {(~in_range).sum()} rows ({1 - frac:.2%})"
        )

    tol = 1e-6
    bid_col = df["iv_bid"].fillna(df["iv_mid"])
    ask_col = df["iv_ask"].fillna(df["iv_mid"])
    bad_order = ((df["iv_mid"] - ask_col) > tol) | ((bid_col - df["iv_mid"]) > tol)
    n_bad = int(bad_order.sum())
    if n_bad:
        worst = ((df["iv_mid"] - ask_col).clip(lower=0)).max()
        errors.append(
            f"iv_bid ≤ iv_mid ≤ iv_ask violated in {n_bad} rows (worst: {worst:.2e})"
        )
    else:
        print("  [validate] iv ordering: OK")

    bad_f = int((~((df["F"] > 0) & np.isfinite(df["F"]))).sum())
    if bad_f:
        errors.append(f"F not positive/finite in {bad_f} rows")
    else:
        print("  [validate] F > 0 and finite: OK")

    for col in ("S", "q"):
        if col in df.columns:
            errors.append(f"Column '{col}' present — must be absent downstream")
        else:
            print(f"  [validate] '{col}' absent: OK")

    if errors:
        raise AssertionError(
            "validate_merged_dataset FAILED:\n" + "\n".join(f"  - {e}" for e in errors)
        )

    print("  [validate] All checks passed.")


def merging() -> None:
    """
    Produce data/merged/spx_options.parquet under the (T_v, r_eff) convention.
    """
    DATE = "2022-01-01"

    cols = [
        "secid",
        "date",
        "exdate",
        "cp_flag",
        "strike_price",
        "best_bid",
        "best_offer",
        "impl_volatility",
        "volume",
        "open_interest",
        "optionid",
        "am_settlement",
        "ss_flag",
    ]
    chunks = []
    for chunk in pd.read_csv(
        "data/raw/df_options.csv", usecols=cols, chunksize=500_000
    ):
        chunk["date"] = pd.to_datetime(chunk["date"])
        chunk["exdate"] = pd.to_datetime(chunk["exdate"])
        chunk = chunk[chunk["date"] >= DATE]
        if not chunk.empty:
            chunks.append(chunk)

    op = pd.concat(chunks, ignore_index=True)
    op["strike_price"] = op["strike_price"] / 1000
    op["dte"] = (op["exdate"] - op["date"]).dt.days
    op = op[op["am_settlement"] == 0].copy()
    op = op[op["ss_flag"] == 0].copy()

    op.drop(
        columns=["impl_volatility", "am_settlement", "ss_flag", "secid", "optionid"],
        inplace=True,
    )
    print(f"Loaded {len(op):,} options after AM/ss filters")

    op["K"] = op["strike_price"]
    op["option_type"] = op["cp_flag"].map({"C": "call", "P": "put"})
    op["mid_price"] = (op["best_bid"] + op["best_offer"]) / 2
    op.drop(columns=["strike_price", "cp_flag"], inplace=True)

    n_crossed = int((op["best_bid"] > op["best_offer"]).sum())
    if n_crossed:
        print(
            f"  [filter] Dropping {n_crossed:,} crossed-market rows (best_bid > best_offer)"
        )
    op = op[op["best_bid"] <= op["best_offer"]].copy()

    op["T_d"] = op["dte"] / 365.0

    print("Computing NYSE business-day counts ...")
    op = _build_tv(op)

    print("Interpolating OM zero rates ...")
    zc = pd.read_csv("data/raw/df_zcb.csv")
    zc["date"] = pd.to_datetime(zc["date"])
    zc = zc[zc["date"] >= DATE].copy()

    date_dte = op[["date", "dte"]].drop_duplicates()
    rf_df = _interpolate_r_om(zc, date_dte)

    op = op.merge(rf_df, on=["date", "dte"], how="left")
    n_missing_r = int(op["r_OM"].isna().sum())
    assert n_missing_r == 0, f"Missing r_OM for {n_missing_r} rows"

    op["r_eff"] = op["r_OM"] * op["T_d"] / op["T_v"]
    print("Computing PCP forwards ...")
    op = _compute_forward_pcp(op)
    print("Inverting IVs via Let's Be Rational ...")
    op = _invert_ivs(op)
    vix = load_vix_data()
    op = op.merge(vix[["date", "vix", "vix_cat"]], on="date", how="left")
    for col in ("S", "q"):
        if col in op.columns:
            op.drop(columns=[col], inplace=True)

    keep = [
        "date",
        "exdate",
        "dte",
        "K",
        "option_type",
        "best_bid",
        "best_offer",
        "mid_price",
        "volume",
        "open_interest",
        "T_d",
        "T_v",
        "r_OM",
        "r_eff",
        "F",
        "iv_mid",
        "iv_bid",
        "iv_ask",
        "iv_spread",
        "vix",
        "vix_cat",
    ]
    op = op[[c for c in keep if c in op.columns]]

    print("Running validation ...")
    validate_merged_dataset(op)

    op.to_parquet("data/merged/spx_options.parquet", index=False)
    print(f"\nSaved: {len(op):,} rows | {op['date'].nunique()} trading days")
    print(f"Columns: {op.columns.tolist()}")
    n_1bday = int((op["T_v"] <= 1 / 252 + 1e-9).sum())
    print(f"1-business-day rows: {n_1bday:,}")

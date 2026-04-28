import pandas as pd
import numpy as np
from scipy.interpolate import interp1d


def merging():
    DATE = "2022-01-01"

    # load options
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

    # load underlying prices
    sp500 = pd.read_csv("data/raw/df_sp500.csv")
    sp500["date"] = pd.to_datetime(sp500["date"])
    sp500 = sp500[sp500["date"] >= DATE]
    sp500["S"] = sp500["close"]

    # load ZCB
    zc = pd.read_csv("data/raw/df_zcb.csv")
    zc["date"] = pd.to_datetime(zc["date"])
    zc = zc[zc["date"] >= DATE].copy()

    # merge sp500 into option dataset
    op = op.merge(sp500[["date", "S"]], on=["date"], how="left")
    assert op["S"].isna().sum() == 0, f"Missing S: {op['S'].isna().sum()} rows"

    # Risk free rate interpolation
    date_dte = op[["date", "dte"]].drop_duplicates()

    results = []
    for dt, group in zc.groupby("date"):
        days = group["days"].values.astype(float)
        rates = group["rate"].values
        mask = ~np.isnan(rates)
        if mask.sum() < 2:
            continue
        f = interp1d(days[mask], rates[mask], kind="linear", fill_value="extrapolate")
        dtes = date_dte.loc[date_dte["date"] == dt, "dte"].values
        if len(dtes) == 0:
            continue
        results.extend(
            {"date": dt, "dte": d, "rf_rate": r} for d, r in zip(dtes, f(dtes))
        )

    rf_df = pd.DataFrame(results)
    rf_df["rf_rate"] = rf_df["rf_rate"] / 100.0

    op = op.merge(rf_df, on=["date", "dte"], how="left")
    assert (
        op["rf_rate"].isna().sum() == 0
    ), f"Missing rf rates: {op['rf_rate'].isna().sum()} rows"

    # define usefull variables
    op["T"] = op["dte"] / 365.0
    op["K"] = op["strike_price"]
    op["r"] = op["rf_rate"]
    op["option_type"] = op["cp_flag"].map({"C": "call", "P": "put"})
    op["mid_price"] = (op["best_bid"] + op["best_offer"]) / 2

    vix = pd.read_csv("data/raw/df_vix.csv")
    vix["date"] = pd.to_datetime(vix["DATE"])
    q1 = np.percentile(vix["CLOSE"], 25)
    q2 = np.percentile(vix["CLOSE"], 75)
    vix["vix_cat"] = pd.cut(
        vix["CLOSE"],
        bins=[-np.inf, q1, q2, np.inf],
        labels=["low", "normal", "high"],
    )
    vix["vix"] = vix["CLOSE"]
    op = op.merge(vix[["date", "vix", "vix_cat"]], on=["date", "date"], how="left")

    # drop unnecessary columns
    drop_cols = [
        "strike_price",
        "rf_rate",
        "impl_volatility",
        "cp_flag",
        "am_settlement",
        "ss_flag",
        "secid",
        "optionid",
    ]
    op.drop(columns=drop_cols, inplace=True)

    # Save
    op.to_parquet("data/merged/spx_options.parquet", index=False)

    print(f"Saved: {len(op):,} rows | {op['date'].nunique()} trading days")
    print(f"Columns: {op.columns.tolist()}")
    print(f"1DTE rows: {(op['dte'] == 1).sum():,}")
    print(f"S range: [{op['S'].min():.1f}, {op['S'].max():.1f}]")

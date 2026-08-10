import numpy as np
import pandas as pd

from src.results._dm_test import dm_stat, stars_one_sided

pd.set_option("display.width", 200)

BANDS = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
WINDOWS = ("dte1", "dte7", "dte30")
WIN_LABEL = {"dte1": "1", "dte7": "7", "dte30": "30"}
VARYING = ["BS", "JD", "SV", "SVJ", "eSSVI"]


_MODEL_MAP = {
    "bs_ss": "BSss",
    "bs": "BS",
    "svi": "SVI",
    "mingone": "eSSVI",
    "heston": "SV",
    "merton": "JD",
    "bates": "SVJ",
}


def _load_ladder_dg(window):
    df = pd.read_csv(f"data/hedging/ladder_{window}.csv", parse_dates=["date"])
    df["model"] = df["model"].map(_MODEL_MAP)
    df = df.dropna(subset=["model", "h_err_dg", "V_t"])
    df = df[df["V_t"] > 0]
    df = df.assign(mahe=df["h_err_dg"].abs() / df["V_t"])
    return df[df["m_target"].isin(BANDS)]


def _get_stats(df, models):
    sub = df[df["model"].isin(models)]
    g = sub.groupby(["model", "m_target"])["mahe"]
    return g.mean().unstack("m_target"), g.std(ddof=1).unstack("m_target")


def _dm_vs_bsss(df, bsss_df, model, band):
    if model == "BSss":
        return ""
    a = df[(df["model"] == model) & (df["m_target"] == band)][["date", "mahe"]]
    b = bsss_df[bsss_df["m_target"] == band][["date", "mahe"]]
    merged = pd.merge(
        a.rename(columns={"mahe": "mahe_m"}),
        b.rename(columns={"mahe": "mahe_b"}),
        on="date",
    )
    if len(merged) < 4:
        return ""
    _, t, _ = dm_stat(merged["mahe_m"].values - merged["mahe_b"].values)
    return stars_one_sided(t, thresholds=(1.645, 1.960, 2.576))


def delta_gamma_horse_race():
    """Mean MAHE (delta-gamma hedge) by model x window x moneyness band, stars vs BSss."""
    frames = {w: _load_ladder_dg(w) for w in WINDOWS}
    bsss_df = frames["dte1"][frames["dte1"]["model"] == "BSss"][
        ["date", "m_target", "mahe"]
    ]

    rows = []
    for w in WINDOWS:
        mean_df, std_df = _get_stats(frames[w], VARYING)
        for model in VARYING:
            for b in BANDS:
                try:
                    mu, sig = mean_df.at[model, b], std_df.at[model, b]
                except KeyError:
                    continue
                if not (np.isfinite(mu) and np.isfinite(sig)):
                    continue
                stars = _dm_vs_bsss(frames[w], bsss_df, model, b)
                rows.append(
                    {
                        "dte": WIN_LABEL[w],
                        "model": model,
                        "m_target": b,
                        "mahe_mean": mu,
                        "mahe_std": sig,
                        "stars": stars,
                    }
                )

    bsss_mean, bsss_std = _get_stats(frames["dte1"], ["BSss"])
    for b in BANDS:
        try:
            mu, sig = bsss_mean.at["BSss", b], bsss_std.at["BSss", b]
        except KeyError:
            continue
        if np.isfinite(mu):
            rows.append(
                {
                    "dte": "Ind.",
                    "model": "BSss",
                    "m_target": b,
                    "mahe_mean": mu,
                    "mahe_std": sig,
                    "stars": "",
                }
            )

    print(
        "\nFull model 1DTE delta-gamma horse race across calibration windows and moneyness ladder"
    )
    print(
        "(mean MAHE, fraction of premium; stars = one-sided DM vs BSss, *p<.10 **p<.05 ***p<.01)"
    )
    print(
        pd.DataFrame(rows).set_index(["dte", "model", "m_target"]).round(3).to_string()
    )


_MODEL_MAP_PORTFOLIO = {
    "bs_ss": "BSss",
    "bs": "BS",
    "mingone": "eSSVI",
    "heston": "SV",
    "merton": "JD",
    "bates": "SVJ",
}
PORTFOLIOS = ("P1", "P2", "P3")


def _load_portfolio(window):
    df = pd.read_csv(f"data/hedging/portfolio_{window}.csv", parse_dates=["date"])
    df["model"] = df["model"].map(_MODEL_MAP_PORTFOLIO)
    return df.dropna(subset=["model"])


def _daily_mahe(df, model, portfolio, hedge_col):
    sub = df[(df["model"] == model) & (df["portfolio"] == portfolio)].dropna(
        subset=[hedge_col, "V_t"]
    )
    sub = sub[sub["V_t"] > 0]
    sub = sub.assign(mahe=sub[hedge_col].abs() / sub["V_t"])
    return sub.groupby(sub["date"].dt.date)["mahe"].mean()


def portfolio_mahe():
    """p5/mean/p95 of daily MAHE by portfolio, model, calibration window and hedge strategy.

    P1: ATM straddle. P2: OTM put + ATM put. P3: deep-OTM put + OTM put + ATM put.
    """
    frames = {w: _load_portfolio(w) for w in WINDOWS}
    bsss_df = frames["dte1"][frames["dte1"]["model"] == "BSss"]

    rows = []
    for w in WINDOWS:
        for model in VARYING:
            for p in PORTFOLIOS:
                for hedge_col, hedge_label in (
                    ("h_err_delta", "delta"),
                    ("h_err_dg", "delta_gamma"),
                ):
                    daily = _daily_mahe(frames[w], model, p, hedge_col)
                    if daily.empty:
                        continue
                    rows.append(
                        {
                            "dte": WIN_LABEL[w],
                            "model": model,
                            "portfolio": p,
                            "hedge": hedge_label,
                            "p5": daily.quantile(0.05),
                            "mean": daily.mean(),
                            "p95": daily.quantile(0.95),
                        }
                    )
    for p in PORTFOLIOS:
        for hedge_col, hedge_label in (
            ("h_err_delta", "delta"),
            ("h_err_dg", "delta_gamma"),
        ):
            daily = _daily_mahe(bsss_df, "BSss", p, hedge_col)
            if daily.empty:
                continue
            rows.append(
                {
                    "dte": "Ind.",
                    "model": "BSss",
                    "portfolio": p,
                    "hedge": hedge_label,
                    "p5": daily.quantile(0.05),
                    "mean": daily.mean(),
                    "p95": daily.quantile(0.95),
                }
            )

    print(
        "\nPortfolio MAHE distribution across calibration windows and hedging strategies"
    )
    print(
        pd.DataFrame(rows)
        .set_index(["dte", "model", "portfolio", "hedge"])
        .round(3)
        .to_string()
    )


_MODEL_MAP_HEATMAP = {
    "bs_ss": "BSss",
    "bs": "BS",
    "svi": "SVI",
    "corbetta": "eSSVI",
    "heston": "SV",
    "merton": "JD",
    "bates": "SVJ",
}
_INVARIANT = {"BSss", "eSSVI", "SVI"}
_HEATMAP_WINDOWS = ("dte7", "dte30", "dte90")


def mahe_heatmap():
    """Median MAHE (delta hedge) by model x moneyness band, one block per window."""
    win_data, inv_stats = {}, None
    for w in _HEATMAP_WINDOWS:
        df = pd.read_csv(f"data/hedging/ladder_{w}.csv")
        df["model"] = df["model"].map(_MODEL_MAP_HEATMAP)
        df = df.dropna(subset=["model", "h_err_delta", "V_t"])
        df = df[df["V_t"] > 0]
        df = df.assign(mahe=df["h_err_delta"].abs() / df["V_t"])
        df = df[df["m_target"].isin(BANDS)]
        med = (
            df.groupby(["model", "m_target"])["mahe"]
            .median()
            .unstack("m_target")
            .reindex(columns=BANDS)
        )
        if w == "dte7":
            inv_stats = med.loc[med.index.isin(_INVARIANT)]
        win_data[w] = med.loc[~med.index.isin(_INVARIANT)]
    for w in _HEATMAP_WINDOWS:
        win_data[w] = pd.concat([win_data[w], inv_stats])

    order = (
        pd.concat(win_data.values())
        .groupby(level=0)
        .mean()
        .mean(axis=1)
        .sort_values()
        .index.tolist()
    )
    for w in _HEATMAP_WINDOWS:
        print(
            f"\nMedian MAHE heatmap, calibration window {w} (best to worst by mean median-MAHE)"
        )
        print(win_data[w].reindex(index=order, columns=BANDS).round(3).to_string())


if __name__ == "__main__":
    delta_gamma_horse_race()
    portfolio_mahe()
    mahe_heatmap()

import numpy as np
import pandas as pd

from src.results._dm_test import dm_stat, stars_one_sided, two_sided_p, holm_bonferroni

pd.set_option("display.width", 200)

BANDS = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
WINDOWS = ("dte1", "dte7", "dte30")
WIN_LABEL = {"dte1": "1", "dte7": "7", "dte30": "30"}


_MODEL_MAP = {
    "bs_ss": "BSss",
    "bs": "BS",
    "svi": "SVI",
    "mingone": "eSSVI",
    "heston": "SV",
    "merton": "JD",
    "bates": "SVJ",
}
VARYING = ["BS", "JD", "SV", "SVJ", "eSSVI"]


def _load_ladder(window):
    df = pd.read_csv(f"data/hedging/ladder_{window}.csv", parse_dates=["date"])
    df["model"] = df["model"].map(_MODEL_MAP)
    df = df.dropna(subset=["model", "h_err_delta", "V_t"])
    df = df[df["V_t"] > 0]
    df = df.assign(mahe=df["h_err_delta"].abs() / df["V_t"])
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


def full_horse_race():
    """Mean MAHE (delta hedge) by model x window x moneyness band, stars vs BSss."""
    frames = {w: _load_ladder(w) for w in WINDOWS}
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
        "\nFull model 1DTE delta-hedge horse race across calibration windows and moneyness ladder"
    )
    print(
        "(mean MAHE, fraction of premium; stars = one-sided DM vs BSss, *p<.10 **p<.05 ***p<.01)"
    )
    print(
        pd.DataFrame(rows).set_index(["dte", "model", "m_target"]).round(3).to_string()
    )


_MODEL_MAP_SIG = {"merton": "JD", "heston": "SV", "bates": "SVJ", "mingone": "eSSVI"}
OTM_BANDS = [-3.0, -2.5, -2.0, -1.5, -1.0]
PAIRS = [("JD", "SVJ"), ("JD", "eSSVI"), ("SVJ", "eSSVI")]
POOL_MODELS = ["JD", "SV", "SVJ", "eSSVI"]


def _load_sig(window):
    df = pd.read_csv(f"data/hedging/ladder_{window}.csv", parse_dates=["date"])
    df["model"] = df["model"].map(_MODEL_MAP_SIG)
    df = df.dropna(subset=["model", "h_err_delta", "V_t"])
    df = df[df["V_t"] > 0]
    return df.assign(mahe=df["h_err_delta"].abs() / df["V_t"])


def _paired_daily(df, model_a, model_b, band):
    a = df[(df["model"] == model_a) & (df["m_target"] == band)][["date", "mahe"]]
    b = df[(df["model"] == model_b) & (df["m_target"] == band)][["date", "mahe"]]
    merged = pd.merge(
        a.rename(columns={"mahe": "mahe_a"}),
        b.rename(columns={"mahe": "mahe_b"}),
        on="date",
    )
    return merged["mahe_a"].values - merged["mahe_b"].values


def pairwise_dm_tests():
    """One-sided pairwise DM tests (JD vs SVJ, JD vs eSSVI, SVJ vs eSSVI), per window/OTM band."""
    frames = {w: _load_sig(w) for w in WINDOWS}
    rows = []
    for a, b in PAIRS:
        for w in WINDOWS:
            for band in OTM_BANDS:
                diff = _paired_daily(frames[w], a, b, band)
                mean_, t_, S = dm_stat(diff)
                stars = stars_one_sided(t_, thresholds=(1.282, 1.645, 2.326))
                rows.append(
                    {
                        "pair": f"{a} vs {b}",
                        "dte": WIN_LABEL[w],
                        "m_target": band,
                        "mean_gap": mean_,
                        "t": t_,
                        "n": S,
                        "stars": stars,
                    }
                )
    print(
        "\nPairwise DM tests (delta hedge). Negative t = row (first) model outperforms."
    )
    print(
        pd.DataFrame(rows).set_index(["pair", "dte", "m_target"]).round(3).to_string()
    )


def holm_pairwise_matrix():
    """Holm-Bonferroni-corrected pairwise DM matrix (JD/SV/SVJ/eSSVI), one block per window."""
    frames = {w: _load_sig(w) for w in WINDOWS}
    for w in WINDOWS:
        df = frames[w]
        pooled = {}
        for m in POOL_MODELS:
            sub = df[(df["model"] == m) & (df["m_target"].isin(BANDS))]
            counts = sub.groupby("date")["m_target"].nunique()
            complete_days = counts[counts == len(BANDS)].index
            pooled[m] = (
                sub[sub["date"].isin(complete_days)].groupby("date")["mahe"].mean()
            )
        common = sorted(set.intersection(*(set(s.index) for s in pooled.values())))
        wide = pd.DataFrame({m: pooled[m].reindex(common) for m in POOL_MODELS})

        pairs = [(i, j) for i in range(4) for j in range(4) if i < j]
        tstats, pvals = {}, []
        for i, j in pairs:
            diff = (wide[POOL_MODELS[j]] - wide[POOL_MODELS[i]]).values
            _, t_, _ = dm_stat(diff)
            tstats[(i, j)] = t_
            pvals.append(two_sided_p(t_))
        adj = dict(zip(pairs, holm_bonferroni(pvals)))

        mat = pd.DataFrame(index=POOL_MODELS, columns=POOL_MODELS, dtype=object)
        for i, mi in enumerate(POOL_MODELS):
            for j, mj in enumerate(POOL_MODELS):
                if i == j:
                    mat.loc[mi, mj] = f"({wide[mi].mean():.3f})"
                elif i < j:
                    mat.loc[mi, mj] = f"p={adj[(i, j)]:.3f}"
                else:
                    mat.loc[mi, mj] = f"t={-tstats[(j, i)]:.2f}"

        print(
            f"\nHolm-corrected pairwise DM matrix, DTE={WIN_LABEL[w]} (N={len(common)} days)"
        )
        print(
            "Upper triangle: Holm-adjusted p-value. Lower triangle: DM t (column - row). Diagonal: mean MAHE."
        )
        print(mat.to_string())


if __name__ == "__main__":
    full_horse_race()
    pairwise_dm_tests()
    holm_pairwise_matrix()

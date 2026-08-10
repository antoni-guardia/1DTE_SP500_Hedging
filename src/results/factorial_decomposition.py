import numpy as np
import pandas as pd

from src.results.hedge_tables import (
    load_real_panel,
    prepare,
    _aligned_on,
    _contrast,
    _stars,
    _dm_from_daily,
)
from src.results.fit_summary import _model_prices_and_iv, load_model_params
from src.utils.market_data import load_surfaces
from src.utils.calibration_utils import spread_weights

WINDOWS = ["dte1", "dte7", "dte30"]
WIN_LABEL = {"dte1": "1-1DTE", "dte7": "1-7DTE", "dte30": "1-30DTE"}
PARAM4 = ["BS", "Merton", "Heston", "Bates"]

CONTRASTS = {
    "JD": {"BS": 0.5, "Merton": -0.5, "Heston": 0.5, "Bates": -0.5},
    "SV": {"BS": 0.5, "Heston": -0.5, "Merton": 0.5, "Bates": -0.5},
    "SVJ": {"Bates": 1.0, "BS": 1.0, "Merton": -1.0, "Heston": -1.0},
}


# ── contributions (contrasts) ───────────────────────────────────────────────
def _mahe_contrasts(panel):
    out = {}
    for w in WINDOWS:
        sub = panel[
            (panel.dte == 1)
            & (panel.cal_window == w)
            & (panel.instrument.isin(["atm_put", "ladder_put"]))
            & (panel.rebal == "1d")
        ]
        aw, dts = _aligned_on(sub, "model", PARAM4, "abs_err")
        out[w] = {
            name: _contrast(aw, dts, wts, min_lag=1) for name, wts in CONTRASTS.items()
        }
    return out


def _daily_1dte_put_metrics(surfaces, model, dte):
    rows = []
    for day, surface in surfaces.items():
        try:
            params = load_model_params(day, model, dte)
        except (KeyError, FileNotFoundError):
            continue
        mp, miv = _model_prices_and_iv(surface, params, model)
        T_arr = np.asarray(surface.T_v)
        ot_arr = np.asarray(surface.option_type)
        mask = (np.abs(T_arr - 1 / 252) < 1e-9) & (ot_arr == "put")
        if not mask.any():
            continue
        mkt_iv = np.asarray(surface.sigma_mkt)[mask]
        mkt_pr = np.asarray(surface.market_prices)[mask]
        iv_sp = np.asarray(surface.iv_spread)[mask]
        eiv = miv[mask] - mkt_iv
        epr = mp[mask] - mkt_pr
        iv_ok = np.isfinite(eiv)
        pr_ok = np.isfinite(epr)
        if not iv_ok.any() or not pr_ok.any():
            continue
        w = spread_weights(iv_sp[iv_ok])
        rows.append(
            {
                "date": day,
                "iv_rmse": float(np.sqrt(np.dot(w, eiv[iv_ok] ** 2))),
                "pr_rmse": float(np.sqrt(np.mean(epr[pr_ok] ** 2))),
            }
        )
    return (
        pd.DataFrame(rows).set_index("date")
        if rows
        else pd.DataFrame(columns=["iv_rmse", "pr_rmse"])
    )


def _fit_contrast(wide, value_col, weights):
    s = sum(w * wide[f"{k}_{value_col}"] for k, w in weights.items())
    daily = s.dropna().groupby(level=0).mean()
    lag = max(1, int(np.floor(4.0 * (len(daily) / 100.0) ** (2.0 / 9.0))))
    out = _dm_from_daily(daily.values, min_lag=lag)
    out["weights"] = weights
    return out


def _fit_contrasts():
    out = {}
    for w in WINDOWS:
        dte = int(w.replace("dte", ""))
        surfaces = load_surfaces(f"data/surfaces/surface_dict_{w}.pkl")
        per_model = {
            m: _daily_1dte_put_metrics(surfaces, m.lower(), dte) for m in PARAM4
        }
        cols = {}
        for m in PARAM4:
            cols[f"{m}_iv_rmse"] = per_model[m]["iv_rmse"]
            cols[f"{m}_pr_rmse"] = per_model[m]["pr_rmse"]
        wide = pd.DataFrame(cols)
        out[w] = {
            "iv_rmse": {
                name: _fit_contrast(wide, "iv_rmse", wts)
                for name, wts in CONTRASTS.items()
            },
            "pr_rmse": {
                name: _fit_contrast(wide, "pr_rmse", wts)
                for name, wts in CONTRASTS.items()
            },
        }
    return out


def factorial_contributions():
    """JD/SV/SVJ marginal contributions to MAHE, 1DTE IV-RMSE and Price-RMSE."""
    print("Loading hedge panel (dte1/dte7/dte30)...")
    panel = prepare(load_real_panel(windows=tuple(WINDOWS)))
    mahe = _mahe_contrasts(panel)

    print("Computing 1DTE-smile put-only IV-RMSE / Price-RMSE contrasts...")
    fitc = _fit_contrasts()

    rows = []
    for w in WINDOWS:
        for name in ("JD", "SV", "SVJ"):
            m, iv, pr = (
                mahe[w][name],
                fitc[w]["iv_rmse"][name],
                fitc[w]["pr_rmse"][name],
            )
            rows.append(
                {
                    "window": WIN_LABEL[w],
                    "contrib": name,
                    "mahe": m["est"],
                    "mahe_se": m["se"],
                    "mahe_stars": _stars(m["t"]),
                    "iv_rmse_pp": iv["est"] * 100,
                    "iv_se_pp": iv["se"] * 100,
                    "iv_stars": _stars(iv["t"]),
                    "pr_rmse": pr["est"],
                    "pr_se": pr["se"],
                    "pr_stars": _stars(pr["t"]),
                }
            )
    print("\nJD/SV/SVJ marginal contributions (positive = model beats BS)")
    print(pd.DataFrame(rows).set_index(["window", "contrib"]).round(3).to_string())

    def _pt(name, metric, w):
        if metric == "mahe":
            return mahe[w][name]["est"]
        return fitc[w][metric][name]["est"] * (100.0 if metric == "iv_rmse" else 1.0)

    summary = []
    for w in WINDOWS:
        for metric in ("mahe", "iv_rmse", "pr_rmse"):
            total = sum(_pt(n, metric, w) for n in ("JD", "SV", "SVJ"))
            svj_vs_bs = _pt("JD", metric, w) + _pt("SV", metric, w)
            pct = 100.0 * svj_vs_bs / total if total else np.nan
            summary.append(
                {
                    "window": WIN_LABEL[w],
                    "metric": metric,
                    "sv_and_jd_vs_bs": total,
                    "svj_vs_bs": svj_vs_bs,
                    "svj_pct_captured": pct,
                }
            )
    print(
        "\nSummary: total SV & JD contribution vs BS, SVJ contribution vs BS, % of total captured by SVJ"
    )
    print(pd.DataFrame(summary).set_index(["window", "metric"]).round(3).to_string())


# ── raw factorial across windows ────────────────────────────────────────────
_MODEL_MAP_HEDGE = {
    "bs": "BS",
    "bs_ss": "BS_SS",
    "mingone": "eSSVI",
    "heston": "Heston",
    "merton": "Merton",
    "bates": "Bates",
}
MODELS4 = ["BS", "Merton", "Heston", "Bates"]
DISP4 = {"BS": "BS", "Merton": "JD", "Heston": "SV", "Bates": "SVJ"}
_WIN_DTE = {"dte1": 1, "dte7": 7, "dte30": 30}


def _load_put_ladder(window):
    df = pd.read_csv(f"data/hedging/ladder_{window}.csv", parse_dates=["date"])
    df["model"] = df["model"].map(_MODEL_MAP_HEDGE)
    df = df.dropna(subset=["model", "h_err_delta", "V_t"])
    df = df[(df["option_type"] == "put") & (df["V_t"] > 0)]
    df["position_id"] = (
        df["date"].dt.date.astype(str) + "_" + df["m_target"].map(lambda m: f"{m:.1f}")
    )
    df["abs_err"] = df["h_err_delta"].abs() / df["V_t"]
    return df


def _pricing_rank(dte):
    fs = pd.read_csv("data/diagnostics/tables/fit_summary_1dte_sw.csv")
    fsw = fs[fs["dte"] == dte].set_index("model")["iv_mean"]
    order = sorted(MODELS4, key=lambda m: fsw[m])
    return {m: i + 1 for i, m in enumerate(order)}


def factorial_windows():
    """Raw MAHE (not contrasts) for BS/JD/SV/SVJ, put ladder, across windows."""
    rows = []
    bs_ss_mahe = {}
    for w in WINDOWS:
        prk = _pricing_rank(_WIN_DTE[w])
        df = _load_put_ladder(w)
        aw, dts = _aligned_on(df, "model", MODELS4, "abs_err")
        mahe = {m: float(aw[m].mean()) for m in MODELS4}
        hrank = {
            m: r
            for m, r in zip(
                sorted(MODELS4, key=lambda m: mahe[m]), range(1, len(MODELS4) + 1)
            )
        }
        for m in MODELS4:
            stars = ""
            if m != "BS":
                dm = _contrast(aw, dts, {m: 1.0, "BS": -1.0}, min_lag=1)
                stars = "***" if (np.isfinite(dm["p"]) and dm["p"] < 0.001) else ""
            rows.append(
                {
                    "window": WIN_LABEL[w],
                    "model": DISP4[m],
                    "pricing_rank": prk[m],
                    "mahe": mahe[m],
                    "hedge_rank": hrank[m],
                    "stars": stars,
                }
            )
        aw_bs_ss, _ = _aligned_on(df, "model", MODELS4 + ["BS_SS"], "abs_err")
        bs_ss_mahe[w] = float(aw_bs_ss["BS_SS"].mean())

    print("\n1DTE put hedging factorial across calibration windows (BS/JD/SV/SVJ)")
    print(pd.DataFrame(rows).set_index(["window", "model"]).round(3).to_string())
    print(
        f"\nBS_SS (window-invariant benchmark, outside the 2x2 design): MAHE = {bs_ss_mahe['dte1']:.3f}"
    )


if __name__ == "__main__":
    factorial_contributions()
    factorial_windows()

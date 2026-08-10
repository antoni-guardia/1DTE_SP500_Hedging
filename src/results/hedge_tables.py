import math
import os
import numpy as np
import pandas as pd
from scipy import stats as _stats
from src.utils.market_data import load_hedge_data
from src.hedging.derivative_computation import (
    compute_eta_bs,
    find_optimal_h_delta,
    find_optimal_h_gamma,
)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

PARAM4 = ["BS", "Merton", "Heston", "Bates"]

# Thesis window labels: A = dte7 (shortest lookback), B = dte30, C = dte90
_WINDOW_LABEL = {"dte7": "A", "dte30": "B", "dte90": "C"}


def _nw_auto_lag(S: int) -> int:

    return max(0, int(np.floor(4.0 * (S / 100.0) ** (2.0 / 9.0))))


def _nw_var_of_mean(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    S = x.size
    if S < 2:
        return np.nan
    xc = x - x.mean()
    g0 = float(xc @ xc) / S
    var = g0
    for j in range(1, min(lag, S - 1) + 1):
        gj = float(xc[j:] @ xc[:-j]) / S
        w = 1.0 - j / (lag + 1.0)
        var += 2.0 * w * gj
    var = var / S  # variance of the MEAN
    return var if var > 0 else np.nan


def _dm_from_daily(daily: np.ndarray, min_lag: int = 1) -> dict:
    """DM test on an already daily-collapsed loss-differential series."""
    daily = np.asarray(daily, float)
    daily = daily[~np.isnan(daily)]
    S = daily.size
    if S < 2:
        return dict(est=np.nan, se=np.nan, t=np.nan, p=np.nan, S=S, lag=0)
    est = float(daily.mean())
    lag = max(min_lag, _nw_auto_lag(S))
    var = _nw_var_of_mean(daily, lag)
    se = math.sqrt(var) if (var == var and var > 0) else np.nan
    t = est / se if (se == se and se > 0) else np.nan
    p = math.erfc(abs(t) / math.sqrt(2.0)) if np.isfinite(t) else np.nan
    return dict(est=est, se=se, t=t, p=p, S=S, lag=lag)


def _stars(t: float) -> str:
    if not np.isfinite(t):
        return ""
    a = abs(t)
    return "***" if a > 3.29 else "**" if a > 2.58 else "*" if a > 1.96 else ""


def _aligned_on(df: pd.DataFrame, col: str, levels, value_col: str):
    """Wide |error| (or signed) frame indexed by position_id, columns = `levels`
    of `col`. Inner join: positions present for ALL levels are kept (paired)."""
    sub = df[df[col].isin(levels)]
    wide = sub.pivot_table(
        index="position_id", columns=col, values=value_col, aggfunc="first"
    )
    missing = [lv for lv in levels if lv not in wide.columns]
    if missing:
        raise KeyError(f"{col} levels absent from data: {missing}")
    wide = wide.dropna(subset=list(levels))
    dates = (
        sub.drop_duplicates("position_id")
        .set_index("position_id")["date"]
        .reindex(wide.index)
    )
    return wide[list(levels)], dates


def _contrast(
    wide: pd.DataFrame, dates: pd.Series, weights: dict, min_lag: int = 1
) -> dict:
    """Daily-collapsed NW inference for sum_k w_k * column_k (paired)."""
    s = sum(w * wide[k] for k, w in weights.items())
    daily = s.groupby(dates).mean()
    out = _dm_from_daily(daily.values, min_lag)
    out["weights"] = weights
    return out


def prepare(
    df: pd.DataFrame, normalize: bool = True, premium_floor: float = 1e-8
) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    if "err_norm" not in df.columns:
        if normalize:
            den = df["premium0"].abs().clip(lower=premium_floor)
            df["err_norm"] = df["hedge_error"] / den
        else:
            df["err_norm"] = df["hedge_error"]
    df["abs_err"] = df["err_norm"].abs()
    df["signed_err"] = df["err_norm"]
    return df


def _monthly_mahe_std(df: pd.DataFrame, model: str, idx) -> float:
    s = df[(df["model"] == model) & (df["position_id"].isin(idx))].copy()
    if s.empty:
        return np.nan
    s["ym"] = s["date"].dt.to_period("M")
    return s.groupby("ym")["abs_err"].mean().std(ddof=1)


def model_summary(
    df: pd.DataFrame,
    models,
    baseline: str = None,
    ratio_to: str = "baseline",
    min_lag: int = 1,
) -> pd.DataFrame:
    """One row per model: N, MAHE, ratio, mean signed, P&L var, monthly-MAHE std,
    and DM (t / stars / p) vs `baseline`. All models aligned on a common position
    set (inner join) so comparisons are paired."""
    abs_w, dates = _aligned_on(df, "model", models, "abs_err")
    sgn_w, _ = _aligned_on(df, "model", models, "signed_err")
    idx = abs_w.index

    mahe = {m: float(abs_w[m].mean()) for m in models}
    if ratio_to == "best":
        ref = min(mahe.values())
    elif baseline is not None:
        ref = mahe[baseline]
    else:
        ref = np.nan

    rows = []
    for m in models:
        dm = (
            _contrast(abs_w, dates, {m: 1.0, baseline: -1.0}, min_lag)
            if (baseline and m != baseline)
            else dict(t=np.nan, p=np.nan, S=len(idx), lag=min_lag)
        )
        rows.append(
            {
                "model": m,
                "N_pos": int(abs_w[m].notna().sum()),
                "MAHE": mahe[m],
                "MAHE_ratio": mahe[m] / ref if ref == ref else np.nan,
                "MeanSigned": float(sgn_w[m].mean()),
                "PnL_Var": float(sgn_w[m].var(ddof=1)),
                "MonthStd": _monthly_mahe_std(df, m, idx),
                "DM_t": dm.get("t", np.nan),
                "sig": _stars(dm.get("t", np.nan)),
                "DM_p": dm.get("p", np.nan),
            }
        )
    out = pd.DataFrame(rows).set_index("model")
    out.attrs["n_positions"] = len(idx)
    return out


def _show(title: str, obj):
    print("\n" + "=" * 100)
    print(title)
    print("-" * 100)
    if isinstance(obj, pd.DataFrame):
        print(obj.to_string())
        if "n_positions" in obj.attrs:
            print(
                f"  [paired positions (inner join across models): "
                f"{obj.attrs['n_positions']}]"
            )
    else:
        print(obj)


def table_window_selection(
    df,
    models=("BS", "Merton", "Heston", "Bates"),
    instrument="atm_put",
    windows=("dte7", "dte30", "dte90"),
):
    """Training input to the horse race: 1DTE MAHE per (model x window) on TRAIN,
    argmin window, and DM between the selected window and the runner-up.
    eSSVI is window-invariant (Corbetta@full) and is handled separately via
    _invariant_sel, it does not appear here.
    `windows` uses internal names (dte7/dte30/dte90), output columns show A/B/C."""
    sub = df[
        (df.split == "train")
        & (df.dte == 1)
        & (df.instrument == instrument)
        & (df.rebal == "1d")
    ]
    rows = []
    selected = {}
    for m in models:
        ms = sub[sub.model == m]
        mahe = {w: ms.loc[ms.cal_window == w, "abs_err"].mean() for w in windows}
        order = sorted(windows, key=lambda w: mahe[w])
        sel_w, runner_w = order[0], order[1]
        selected[m] = sel_w  # keep internal name for downstream filtering
        sel_l = _WINDOW_LABEL.get(sel_w, sel_w)
        runner_l = _WINDOW_LABEL.get(runner_w, runner_w)
        aw, dts = _aligned_on(ms, "cal_window", [sel_w, runner_w], "abs_err")
        dm = _contrast(aw, dts, {sel_w: 1.0, runner_w: -1.0}, min_lag=1)
        row = {
            "model": m,
            **{f"MAHE_{_WINDOW_LABEL.get(w, w)}": mahe[w] for w in windows},
            "Selected": sel_l,
            "Runner": runner_l,
            "DM_t_sel_v_runner": dm["t"],
            "sig": _stars(dm["t"]),
            "DM_p": dm["p"],
        }
        rows.append(row)
    res = pd.DataFrame(rows).set_index("model")
    _show(
        "Window selection (TRAIN, 1DTE, 1-day, ATM put). "
        "A = dte7, B = dte30, C = dte90. argmin MAHE frozen for the horse race. "
        "MAHE as fraction of option premium. DM = selected vs runner-up; "
        "non-significant => fragile choice (see the robustness check).",
        res,
    )
    return res, selected


def table_hedging_factorial(
    df, window="dte30", instrument="atm_put", pricing: dict = None
):
    """Core hedging factorial: 2x2 {BS,Merton,Heston,Bates}, TEST, window B (dte30), 1DTE, 1-day.
    Adjacent pricing-rank and hedging-rank reveal the BCC97 inversion.
    `window` is the internal name (dte7/dte30/dte90), B=dte30 is the thesis default."""
    wl = _WINDOW_LABEL.get(window, window)
    sub = df[
        (df.split == "test")
        & (df.dte == 1)
        & (df.cal_window == window)
        & (df.instrument == instrument)
        & (df.rebal == "1d")
    ]
    s = model_summary(sub, PARAM4, baseline="BS", ratio_to="baseline", min_lag=1)
    s.insert(0, "SV", ["no", "no", "yes", "yes"])
    s.insert(1, "Jumps", ["no", "yes", "no", "yes"])
    s["HedgeRank"] = s["MAHE"].rank().astype(int)
    if pricing is not None:
        s["Pricing_IVRMSE"] = [pricing.get(m, np.nan) for m in PARAM4]
        s["PriceRank"] = s["Pricing_IVRMSE"].rank().astype("Int64")
    _show(
        f"Hedging factorial (TEST, window {wl} [{window}], 1DTE, 1-day). "
        "MAHE and DM/stars as fraction of option premium vs BS. "
        "Pricing_IVRMSE in pp (NaN for BS: flat-vol, no per-slice IV error). "
        "BCC97 inversion: better pricers hedge worse. See the delta/gamma "
        "dispersion table for the mechanism.",
        s,
    )
    return s


def table_marginal_effects(df, window="dte30", instrument="atm_put"):
    """Factorial main effects + interaction on MAHE, the hedging factorial's
    literal question, with paired NW inference (delta-method-free; exact linear contrasts).
    `window` is the internal name (dte7/dte30/dte90), B=dte30 is the thesis default."""
    wl = _WINDOW_LABEL.get(window, window)
    sub = df[
        (df.split == "test")
        & (df.dte == 1)
        & (df.cal_window == window)
        & (df.instrument == instrument)
        & (df.rebal == "1d")
    ]
    aw, dts = _aligned_on(sub, "model", PARAM4, "abs_err")
    contrasts = {
        "Jump main effect   (1/2[(Mer-BS)+(Bat-Hes)])": {
            "Merton": 0.5,
            "BS": -0.5,
            "Bates": 0.5,
            "Heston": -0.5,
        },
        "SV main effect     (1/2[(Hes-BS)+(Bat-Mer)])": {
            "Heston": 0.5,
            "BS": -0.5,
            "Bates": 0.5,
            "Merton": -0.5,
        },
        "Interaction        (Bat-Hes-Mer+BS)": {
            "Bates": 1.0,
            "Heston": -1.0,
            "Merton": -1.0,
            "BS": 1.0,
        },
    }
    rows = []
    for name, w in contrasts.items():
        dm = _contrast(aw, dts, w, min_lag=1)
        rows.append(
            {
                "effect": name,
                "dMAHE": dm["est"],
                "SE": dm["se"],
                "t": dm["t"],
                "sig": _stars(dm["t"]),
                "p": dm["p"],
            }
        )
    res = pd.DataFrame(rows).set_index("effect")
    _show(
        f"Hedging marginal effects on MAHE (TEST, window {wl} [{window}], 1DTE, "
        "1-day, fraction of option premium). Negative dMAHE = factor improves hedging. "
        "Paired, day-collapsed, NW-HAC.",
        res,
    )
    return res


def table_horse_race(
    df, selected_windows: dict, instrument="atm_put", include_hullwhite=True
):
    """Each model on its FROZEN window, TEST, 1DTE, 1-day, vs the best model
    and vs the Hull-White MV-delta benchmark (the only dsigma/dS-aware anchor)."""
    base = df[
        (df.split == "test")
        & (df.dte == 1)
        & (df.instrument == instrument)
        & (df.rebal == "1d")
    ]
    parts, models = [], []
    for m, w in selected_windows.items():
        parts.append(base[(base.model == m) & (base.cal_window == w)])
        models.append(m)
    if include_hullwhite and "HullWhite" in base.model.unique():
        parts.append(base[base.model == "HullWhite"])
        models.append("HullWhite")
    sub = pd.concat(parts, ignore_index=True)
    s = model_summary(sub, models, baseline=None, ratio_to="best", min_lag=1)
    # DM vs the best model:
    best = s["MAHE"].idxmin()
    aw, dts = _aligned_on(sub, "model", models, "abs_err")
    for m in models:
        if m == best:
            s.loc[m, ["DM_t", "sig", "DM_p"]] = [np.nan, "", np.nan]
        else:
            dm = _contrast(aw, dts, {m: 1.0, best: -1.0}, min_lag=1)
            s.loc[m, ["DM_t", "sig", "DM_p"]] = [dm["t"], _stars(dm["t"]), dm["p"]]
    s.insert(0, "Window", [selected_windows.get(m, "NA") for m in models])
    _show(
        f"Horse race (TEST, frozen windows from window selection, 1DTE, 1-day, "
        "MAHE as fraction of option premium). "
        f"MAHE_ratio vs best model ('{best}'). DM/stars vs best. "
        "MonthStd = monthly MAHE s.d. (temporal stability). "
        "HullWhite MV-delta floor not computed (requires ∂σ/∂S).",
        s,
    )
    return s


def table_conditional_performance(df, selected_windows: dict, instrument="atm_put"):
    """MAHE by model x {moneyness, VIX tercile}, TEST, frozen windows.
    DM stars vs BS within each cell."""
    base = df[(df.split == "test") & (df.dte == 1) & (df.instrument == instrument)]
    parts = [
        base[(base.model == m) & (base.cal_window == w)]
        for m, w in selected_windows.items()
    ]
    if "HullWhite" in base.model.unique():
        parts.append(base[base.model == "HullWhite"])
    sub = pd.concat(parts, ignore_index=True)
    models = [m for m in selected_windows] + (
        ["HullWhite"] if "HullWhite" in sub.model.unique() else []
    )

    def panel(dim, levels):
        out = {}
        for lv in levels:
            dl = sub[sub[dim] == lv]
            try:
                aw, dts = _aligned_on(dl, "model", models, "abs_err")
            except KeyError:
                continue
            cell = {}
            for m in models:
                mahe = float(aw[m].mean())
                if m == "BS":
                    cell[m] = f"{mahe:.3f}"
                else:
                    dm = _contrast(aw, dts, {m: 1.0, "BS": -1.0}, 1)
                    cell[m] = f"{mahe:.3f}{_stars(dm['t'])}"
            out[lv] = cell
        return pd.DataFrame(out).T  # rows = levels, cols = models

    mny = sorted(sub.moneyness_bucket.dropna().unique())
    vix = ["calm", "normal", "stressed"]
    _show(
        "Conditional performance by moneyness bucket (TEST, frozen windows, 1-day, "
        "fraction of option premium; stars=DM vs BS). "
        "otm_call absent: instrument filter 'atm_put' covers only put-side ladder. "
        "Calls are in the 'otm_call' instrument sub-panel (not shown here).",
        panel("moneyness_bucket", mny),
    )
    _show(
        "Conditional performance by VIX tercile (TEST, frozen windows, 1-day, "
        "fraction of option premium; stars=DM vs BS). "
        "Tercile thresholds fixed on train split.",
        panel("vix_tercile", [v for v in vix if v in sub.vix_tercile.unique()]),
    )


def table_delta_gamma_dispersion(
    greeks: pd.DataFrame, eta_delta: float = None, eta_gamma: float = None
):
    """Interpretive bridge for the hedging factorial and horse race tables:
    cross-model delta/gamma dispersion at fixed moneyness."""
    grp = [
        g for g in ["Merton", "Heston", "Bates"] if g in greeks.model.unique()
    ]  # scale-invariant + curvature group
    rows = []
    for b, gb in greeks.groupby("moneyness_bucket"):
        means = {m: gb.loc[gb.model == m, "delta"].mean() for m in grp}
        gmeans = {m: gb.loc[gb.model == m, "gamma"].mean() for m in grp}
        dvals = [
            abs(means[a] - means[c]) for i, a in enumerate(grp) for c in grp[i + 1 :]
        ]
        gvals = [
            abs(gmeans[a] - gmeans[c]) for i, a in enumerate(grp) for c in grp[i + 1 :]
        ]
        row = {
            "moneyness": b,
            "param_delta_disp": np.mean(dvals) if dvals else np.nan,
            "param_gamma_disp": np.mean(gvals) if gvals else np.nan,
        }
        if "eSSVI" in greeks.model.unique():
            ess = gb.loc[gb.model == "eSSVI", "delta"].mean()
            row["eSSVI_delta"] = ess
            row["eSSVI_vs_param"] = abs(ess - np.mean(list(means.values())))
        rows.append(row)
    res = pd.DataFrame(rows).set_index("moneyness")
    _show(
        "Cross-model delta/gamma dispersion at fixed moneyness "
        "(parametric group = Merton/Heston/Bates). Small param dispersion + "
        "large eSSVI gap = scale-invariance mechanism made visible (explains "
        "why the hedging factorial and horse race MAHE cluster).",
        res,
    )

    min_disp = res["param_delta_disp"].min()
    print("-" * 100)
    if eta_delta is None:
        print(
            "  ETA: eta_delta NOT PROVIDED. Verdict cannot be computed.\n"
            "  Run fd_greeks_parametric on the BS price and compare to the\n"
            "  closed-form BS delta at production h; pass eta_delta=max_abs_err.\n"
            "  Until then, this table may be reporting FD/quadrature noise as dispersion."
        )
    else:
        ratio = min_disp / eta_delta if eta_delta > 0 else np.inf
        verdict = (
            "CLEAN (margin > 2 orders)"
            if ratio > 100
            else (
                "MARGINAL (~1 order) -- interpret with caution / report eta in caption"
                if ratio > 10
                else "ARTEFACT RISK -- min dispersion <= 10x eta_delta; this table may "
                "measure FD noise. Demote it or differentiate COS analytically."
            )
        )
        print(
            f"  ETA: min param delta dispersion = {min_disp:.3e}; "
            f"eta_delta = {eta_delta:.3e}; ratio = {ratio:.1f}x -> {verdict}"
        )
    if eta_gamma is not None:
        print(
            f"  (gamma is FD-noisier by 1/h: eta_gamma = {eta_gamma:.3e}; the "
            "day-to-day gamma-stability diagnostic must sit above this floor.)"
        )
    return res


def table_window_matrix(
    df,
    models=("BS", "Merton", "Heston", "Bates"),
    instrument="atm_put",
    windows=("dte7", "dte30", "dte90"),
):
    """Full (model x window) MAHE matrix on TEST — did the train-selected window
    survive out of sample?  eSSVI excluded (window-invariant).
    """
    sub = df[(df.split == "test") & (df.dte == 1) & (df.instrument == instrument)]
    mat = {
        _WINDOW_LABEL.get(w, w): {
            m: sub[(sub.model == m) & (sub.cal_window == w)]["abs_err"].mean()
            for m in models
        }
        for w in windows
    }
    res = pd.DataFrame(mat)  # rows = models, cols = A/B/C
    res["argmin_test"] = res.idxmin(axis=1)
    _show(
        "Full (model x window) MAHE matrix (TEST, 1DTE, 1-day, "
        "fraction of option premium). "
        "Compare argmin_test (out-of-sample) to the window-selection frozen "
        "choice (in-sample). A = dte7, B = dte30, C = dte90.",
        res,
    )
    return res


def table_factorial_by_window(df, instrument="atm_put", pricing: dict = None):
    """Hedging factorial replicated at windows A (dte7) and C (dte90)."""
    for w in ("dte7", "dte90"):
        wl = _WINDOW_LABEL.get(w, w)
        sub = df[
            (df.split == "test")
            & (df.dte == 1)
            & (df.cal_window == w)
            & (df.instrument == instrument)
            & (df.rebal == "1d")
        ]
        if sub.empty:
            print(f"\nHedging factorial by window {wl} [{w}]: no data — skipping")
            continue
        s = model_summary(sub, PARAM4, baseline="BS", ratio_to="baseline", min_lag=1)
        s.insert(0, "SV", ["no", "no", "yes", "yes"])
        s.insert(1, "Jumps", ["no", "yes", "no", "yes"])
        s["HedgeRank"] = s["MAHE"].rank().astype(int)
        if pricing is not None:
            s["Pricing_IVRMSE"] = [pricing.get(m, np.nan) for m in PARAM4]
        _show(
            f"Hedging factorial at window {wl} [{w}] (TEST, 1DTE, 1-day, "
            "fraction of option premium). Cf. the window B/dte30 hedging "
            "factorial. DM/stars vs BS.",
            s,
        )


def table_robustness_check(
    df,
    models_window=("BS", "Bates"),
    instrument="atm_put",
):
    """Two-panel robustness table."""
    param_windows = [
        w for w in ("dte7", "dte30", "dte90") if w in df["cal_window"].unique()
    ]

    def _daily_mahe(sub_):
        return sub_.groupby("date")["abs_err"].mean().sort_index()

    def _dm(a, b, min_lag=1):
        d = a.values - b.values
        n = len(d)
        lag = max(min_lag, int(np.floor(4 * (n / 100) ** (2 / 9))))
        dd = d - d.mean()
        nw = np.dot(dd, dd) / n
        for j in range(1, lag + 1):
            nw += 2 * (1 - j / (lag + 1)) * np.dot(dd[j:], dd[:-j]) / n
        se = np.sqrt(max(nw, 1e-16) / n)
        t_ = d.mean() / se
        p_ = 2 * _stats.t.sf(abs(t_), df=n - 1)
        return float(d.mean()), float(t_), float(p_)

    def _sig(p):
        return "**" if p < 0.01 else ("*" if p < 0.05 else ("†" if p < 0.10 else ""))

    proto_rows = []
    for split in ("train", "test"):
        base = df[
            (df["split"] == split) & (df["dte"] == 1) & (df["instrument"] == instrument)
        ]
        essvi = _daily_mahe(base[base["model"] == "eSSVI"])
        for w in param_windows:
            wl = _WINDOW_LABEL.get(w, w)
            ming = _daily_mahe(
                base[(base["model"] == "Mingone") & (base["cal_window"] == w)]
            )
            common = essvi.index.intersection(ming.index)
            dm_d, t_, p_ = _dm(ming[common], essvi[common])
            proto_rows.append(
                {
                    "split": split,
                    "protocol": f"Mingone@{wl}",
                    "MAHE": float(ming.mean()),
                    "MAHE_eSSVI": float(essvi.mean()),
                    "Δ": dm_d,
                    "t": t_,
                    "p": p_,
                    "sig": _sig(p_),
                }
            )
        proto_rows.append(
            {
                "split": split,
                "protocol": "eSSVI (Corbetta@full)",
                "MAHE": float(essvi.mean()),
                "MAHE_eSSVI": float(essvi.mean()),
                "Δ": 0.0,
                "t": np.nan,
                "p": np.nan,
                "sig": "—",
            }
        )

    proto_df = pd.DataFrame(proto_rows)
    for split in ("train", "test"):
        sub_p = proto_df[proto_df["split"] == split].set_index("protocol")
        _show(
            f"Robustness, Panel A: eSSVI protocol selection — {split.upper()} "
            f"(1DTE, atm_put, 1d rebal, MAHE as fraction of option premium). "
            f"DM tests vs Corbetta@full (NW-HAC, lag=3). "
            f"SW=A (dte7), MW=B (dte30), LW=C (dte90). "
            f"LW non-significant: protocol advantage not robust at long window.",
            sub_p[["MAHE", "Δ", "t", "p", "sig"]],
        )

    base_test = df[
        (df["split"] == "test") & (df["dte"] == 1) & (df["instrument"] == instrument)
    ]
    b_rows = []
    for m in models_window:
        if m not in df["model"].unique():
            continue
        row = {"model": m}
        vals = []
        for w in param_windows:
            wl = _WINDOW_LABEL.get(w, w)
            ms_w = base_test[(base_test["model"] == m) & (base_test["cal_window"] == w)]
            v = float(ms_w["abs_err"].mean()) if not ms_w.empty else np.nan
            row[f"MAHE_{wl}"] = v
            if np.isfinite(v):
                vals.append(v)
        if len(vals) >= 2:
            row["spread"] = max(vals) - min(vals)
            row["ratio"] = max(vals) / min(vals)
        b_rows.append(row)
    b_res = pd.DataFrame(b_rows).set_index("model")
    _show(
        "Robustness, Panel B: window robustness — TEST MAHE at all three "
        "calibration windows. Window-selection TRAIN DM p-values: "
        "BS=0.075 (†), Bates=0.303 (n.s.). "
        "spread = max−min; ratio = max/min. "
        "Small spread => window choice immaterial for out-of-sample hedging. "
        "MAHE as fraction of option premium.",
        b_res,
    )
    return proto_df, b_res


def table_portfolio_breakdown(
    df,
    selected_windows: dict,
    portfolios=("atm_put", "straddle", "risk_reversal", "put_spread"),
):
    """MAHE by model x portfolio (TEST, frozen windows, 1-day)."""
    base = df[(df.split == "test") & (df.dte == 1) & (df.rebal == "1d")]
    parts = [
        base[(base.model == m) & (base.cal_window == w)]
        for m, w in selected_windows.items()
    ]
    sub = pd.concat(parts, ignore_index=True)
    models = list(selected_windows)
    out = {}
    for p in portfolios:
        dp = sub[sub.instrument == p]
        if dp.empty:
            continue
        try:
            aw, _ = _aligned_on(dp, "model", models, "abs_err")
            out[p] = {m: float(aw[m].mean()) for m in models}
        except KeyError:
            continue
    if not out:
        print(
            "\nPortfolio breakdown: no portfolio data found — run engine to "
            "generate portfolio files."
        )
        return pd.DataFrame()
    res = pd.DataFrame(out).T
    _show(
        f"Portfolio breakdown: MAHE by model x portfolio (TEST, frozen windows, "
        "1-day, fraction of option premium). "
        "Portfolios: " + ", ".join(res.index.tolist()) + ". "
        "risk_reversal isolates skew: where jumps-vs-SV should diverge most.",
        res,
    )
    return res


_MODEL_MAP = {
    "bs_ss": "BS_ss",
    "bs": "BS",
    "svi": "SVI",
    "corbetta": "eSSVI",
    "mingone": "Mingone",
    "heston": "Heston",
    "merton": "Merton",
    "bates": "Bates",
}

_MODEL_WINDOW = {
    "BS_ss": "spot",
    "BS": "dte7",
    "SVI": "full",
    "eSSVI": "full",
    "Heston": "dte7",
    "Merton": "dte7",
    "Bates": "dte7",
}


PRICING_IVRMSE = {
    "BS": np.nan,
    "Merton": 1.2476,
    "Heston": 1.2623,
    "Bates": 0.6495,
    "SVI": 0.3500,
    "eSSVI": 0.9423,
}


def _moneyness_bucket(m: float) -> str:
    if m <= -3.0:
        return "deep_otm_put"
    elif m <= -1.0:
        return "otm_put"
    elif m <= 0.5:
        return "atm"
    else:
        return "otm_call"


def load_real_panel(
    data_dir: str = "data/hedging",
    vix_path: str = "data/raw/df_vix.csv",
    split_date: str = "2025-05-02",
    hedge: str = "delta",
    windows: tuple = ("dte7", "dte30", "dte90"),
) -> pd.DataFrame:
    """
    ETL from per-window engine outputs to the hedge_tables.py schema.

    Reads ladder_{w}.csv and portfolio_{w}.csv for each w in `windows`
    (produced by `python -m src.hedging.engine --all-windows`).


    hedge = "delta"  ->  h_err_delta   (pure delta)
    hedge = "dg"     ->  h_err_dg      (delta-gamma)

    Instrument labels
    -----------------
    "atm_put"   : put rows with m_target == 0.0.
    "otm_call"  : call rows (m_target > 0.0).
    "ladder_put": put rows with m_target < 0.0 (OTM puts; diagnostic ladder only).
    Portfolio instruments: "straddle", "put_spread", "butterfly", "risk_reversal".
    """
    err_col = "h_err_delta" if hedge == "delta" else "h_err_dg"
    split_dt = pd.Timestamp(split_date)

    vix_df = pd.read_csv(vix_path, parse_dates=["DATE"])
    vix_ser = vix_df.set_index("DATE")["CLOSE"]

    _PORT = {
        "P1": "straddle",
        "P2": "put_spread",
        "P3": "butterfly",
        "P4": "risk_reversal",
    }
    _INVARIANT = {"BS_ss", "eSSVI"}
    cols = [
        "position_id",
        "date",
        "model",
        "cal_window",
        "instrument",
        "rebal",
        "split",
        "hedge_error",
        "premium0",
        "moneyness_bucket",
        "vix",
        "dte",
    ]

    parts = []
    for w in windows:
        lad_path = f"{data_dir}/ladder_{w}.csv"
        port_path = f"{data_dir}/portfolio_{w}.csv"

        if not (os.path.exists(lad_path) and os.path.exists(port_path)):
            print(
                f"[load_real_panel] {w} incomplete — skipping "
                f"(run: python -m src.hedging.engine --window {w})"
            )
            continue

        lad = pd.read_csv(lad_path, parse_dates=["date"])
        lad["model"] = lad["model"].map(_MODEL_MAP)
        lad = lad.dropna(subset=["model", err_col])

        if w != "dte7":
            lad = lad[~lad["model"].isin(_INVARIANT)]

        lad["position_id"] = (
            lad["date"].dt.date.astype(str)
            + "_"
            + lad["m_target"].map(lambda m: f"{m:.1f}")
        )
        lad["instrument"] = np.where(
            (lad["option_type"] == "put") & (lad["m_target"] == 0.0),
            "atm_put",
            np.where(lad["option_type"] == "call", "otm_call", "ladder_put"),
        )
        lad["moneyness_bucket"] = lad["m_target"].map(_moneyness_bucket)
        lad["cal_window"] = lad["model"].map(
            lambda m: _MODEL_WINDOW[m] if m in _INVARIANT else w
        )
        lad["rebal"] = "1d"
        lad["split"] = np.where(lad["date"] < split_dt, "train", "test")
        lad["hedge_error"] = lad[err_col]
        lad["premium0"] = lad["V_t"]
        lad["dte"] = 1
        lad["vix"] = lad["date"].map(vix_ser)
        parts.append(lad[cols])

        port = pd.read_csv(port_path, parse_dates=["date"])
        port["model"] = port["model"].map(_MODEL_MAP)
        port = port.dropna(subset=["model", err_col])

        if w != "dte7":
            port = port[~port["model"].isin(_INVARIANT)]

        port["position_id"] = port["date"].dt.date.astype(str) + "_" + port["portfolio"]
        port["instrument"] = port["portfolio"].map(_PORT)
        port["moneyness_bucket"] = "atm"
        port["cal_window"] = port["model"].map(
            lambda m: _MODEL_WINDOW[m] if m in _INVARIANT else w
        )
        port["rebal"] = "1d"
        port["split"] = np.where(port["date"] < split_dt, "train", "test")
        port["hedge_error"] = port[err_col]
        port["premium0"] = port["V_t"]
        port["dte"] = 1
        port["vix"] = port["date"].map(vix_ser)
        parts.append(port[cols])

    if not parts:
        raise FileNotFoundError(
            f"No window files found in {data_dir}. "
            "Run: python -m src.hedging.engine --all-windows"
        )

    df = pd.concat(parts, ignore_index=True)

    train_vix = df.loc[df["split"] == "train", "vix"].dropna()
    p33, p67 = train_vix.quantile(1 / 3), train_vix.quantile(2 / 3)
    df["vix_tercile"] = pd.cut(
        df["vix"],
        bins=[-np.inf, p33, p67, np.inf],
        labels=["calm", "normal", "stressed"],
    ).astype(str)
    return df.drop(columns=["vix"])


def load_greeks(
    data_dir: str = "data/hedging",
    window: str = "dte7",
    split_date: str = "2025-05-02",
) -> pd.DataFrame:
    """
    Delta and gamma per (date, model, moneyness_bucket.
    """
    lad = pd.read_csv(f"{data_dir}/ladder_{window}.csv", parse_dates=["date"])
    lad["model"] = lad["model"].map(_MODEL_MAP)
    lad = lad.dropna(subset=["model"])
    lad = lad[lad["date"] >= split_date].copy()
    lad["moneyness_bucket"] = lad["m_target"].map(_moneyness_bucket)
    return lad[["date", "model", "moneyness_bucket", "delta", "gamma"]].reset_index(
        drop=True
    )


def main():
    df = load_real_panel()
    df = prepare(df, normalize=True)

    try:
        hd = load_hedge_data()
        hd1 = hd[hd["bday_dte"] == 1].copy()
        smp = hd1.sample(min(5000, len(hd1)), random_state=42)
        ic = (smp["option_type"] == "call").values
        args = (
            smp["F"].values,
            smp["K"].values,
            smp["T_v"].values,
            smp["r_eff"].values,
            smp["iv_mid"].values,
            ic,
        )
        h_d = find_optimal_h_delta(*args)
        h_g = find_optimal_h_gamma(*args)
        eta_d, eta_g = compute_eta_bs(*args, h_d, h_g)
        print(
            f"[eta]  h_delta={h_d:.2e}  h_gamma={h_g:.2e}  "
            f"eta_delta={eta_d:.3e}  eta_gamma={eta_g:.3e}"
        )
    except Exception as exc:
        print(
            f"[eta]  could not compute ({exc}); the dispersion table will print an ETA GATE warning"
        )
        eta_d, eta_g = None, None

    all_windows = sorted(df["cal_window"].unique())
    param_windows = [w for w in ("dte7", "dte30", "dte90") if w in all_windows]
    multi_window = len(param_windows) > 1

    _invariant_sel = {
        m: _MODEL_WINDOW[m] for m in ("BS_ss", "eSSVI") if m in df["model"].unique()
    }

    _WINDOW_SELECTION_MODELS = [
        m for m in ("BS", "Heston", "Merton", "Bates") if m in df["model"].unique()
    ]

    if multi_window:
        _, window_selected = table_window_selection(
            df,
            models=_WINDOW_SELECTION_MODELS,
            windows=tuple(param_windows),
        )
        selected = {**window_selected, **_invariant_sel}
    else:
        print("\n" + "=" * 100)
        print("Window selection  SKIPPED — only one calibration window in data.")
        print("    Run:  python -m src.hedging.engine --all-windows")
        print(
            "    Then re-run this script to unlock window selection and the window matrix."
        )
        print("=" * 100)
        w0 = param_windows[0] if param_windows else "dte7"
        selected = {
            m: (w0 if m not in _invariant_sel else _MODEL_WINDOW[m])
            for m in df["model"].unique()
            if m in _MODEL_WINDOW and m != "SVI"
        }

    factorial_window = "dte30"

    greeks = load_greeks(window=factorial_window)

    table_hedging_factorial(df, window=factorial_window, pricing=PRICING_IVRMSE)
    table_marginal_effects(df, window=factorial_window)
    table_horse_race(df, selected_windows=selected, include_hullwhite=True)
    table_conditional_performance(df, selected_windows=selected)
    table_delta_gamma_dispersion(greeks, eta_delta=eta_d, eta_gamma=eta_g)

    if multi_window:
        table_window_matrix(
            df,
            models=_WINDOW_SELECTION_MODELS,
            windows=tuple(param_windows),
        )
        table_factorial_by_window(df, pricing=PRICING_IVRMSE)
        table_robustness_check(df, models_window=["BS", "Bates"])
    else:
        print("\n" + "=" * 100)
        print(
            "Window matrix / factorial-by-window / robustness check  SKIPPED — "
            "single calibration window (same reason as window selection)."
        )
        print("=" * 100)

    table_portfolio_breakdown(
        df,
        selected_windows=selected,
        portfolios=("atm_put", "straddle", "risk_reversal", "put_spread"),
    )


if __name__ == "__main__":
    main()

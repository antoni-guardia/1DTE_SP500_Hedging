import numpy as np
import pandas as pd

from src.utils.market_data import load_hedge_data
from src.stochastic_models.black_scholes.pricer import bs_price
from src.semi_parametric.svi.svi import _svi_iv
from src.semi_parametric.essvi.model import essvi_sigma
from src.stochastic_models.heston.cos_pricer import sv_pricer
from src.stochastic_models.merton.pricer import jd_pricer
from src.stochastic_models.bates.cos_greeks import svj_pricer
from src.hedging.derivative_computation import (
    find_optimal_h_delta,
    find_optimal_h_gamma,
    fd_greeks_parametric,
    fd_greeks_semiparametric,
)

# variables setup

_T_1DTE = 1.0 / 252

_LADDER_TARGETS = np.arange(-3.0, 2.0, 0.5)  # m in [-3, 1.5], inclusive

_PORTFOLIOS = {
    "P1": [(0.0, "call", +1), (0.0, "put", +1)],  # ATM straddle
    "P2": [(0.0, "put", +1), (-1.5, "put", -1)],  # put spread (vertical)
    "P3": [(0.0, "put", +1), (-1.5, "put", -2), (-3.0, "put", +1)],  # put butterfly
    "P4": [
        (-1.0, "put", -1),
        (1.0, "call", +1),
    ],  # risk reversal (short OTM put, long OTM call)
}

_CAL_PATHS = {
    "dte1": dict(
        bs="data/calibration/bs/dte1.csv",
        svi="data/calibration/svi/dte1.csv",
        mingone="data/calibration/essvi/dte1.csv",
        heston="data/calibration/heston/dte1.csv",
        merton="data/calibration/merton/dte1.csv",
        bates="data/calibration/bates/dte1.csv",
    ),
    "dte7": dict(
        bs="data/calibration/bs/dte7.csv",
        svi="data/calibration/svi/dte7.csv",
        mingone="data/calibration/essvi/dte7.csv",
        heston="data/calibration/heston/dte7.csv",
        merton="data/calibration/merton/dte7.csv",
        bates="data/calibration/bates/dte7.csv",
    ),
    "dte30": dict(
        bs="data/calibration/bs/dte30.csv",
        svi="data/calibration/svi/dte30.csv",
        mingone="data/calibration/essvi/dte30.csv",
        heston="data/calibration/heston/dte30.csv",
        merton="data/calibration/merton/dte30.csv",
        bates="data/calibration/bates/dte30.csv",
    ),
    "dte90": dict(
        bs="data/calibration/bs/dte90.csv",
        svi="data/calibration/svi/dte90.csv",
        mingone="data/calibration/essvi/dte90.csv",
        heston="data/calibration/heston/dte90.csv",
        merton="data/calibration/merton/dte90.csv",
        bates="data/calibration/bates/dte90.csv",
    ),
}
_CORBETTA_PATH = "data/calibration/corbetta/full.csv"


# data loading


def _load_model_params(window: str = "dte7"):
    paths = _CAL_PATHS[window]
    bs = pd.read_csv(paths["bs"], parse_dates=["date"])
    svi = pd.read_csv(paths["svi"], parse_dates=["date"])
    corb = pd.read_csv(_CORBETTA_PATH, parse_dates=["date"])
    ming = pd.read_csv(paths["mingone"], parse_dates=["date"])
    heston = pd.read_csv(paths["heston"], parse_dates=["date"])
    merton = pd.read_csv(paths["merton"], parse_dates=["date"])
    bates = pd.read_csv(paths["bates"], parse_dates=["date"])

    svi_1 = svi[svi["success"] & (np.abs(svi["T_v"] - _T_1DTE) < 1e-5)]
    corb_1 = corb[np.abs(corb["T_v"] - _T_1DTE) < 1e-5]
    ming_1 = ming[np.abs(ming["T_v"] - _T_1DTE) < 1e-5]

    def _dict(df, keys):
        return {r["date"]: {k: r[k] for k in keys} for _, r in df.iterrows()}

    return {
        "bs": bs.set_index("date")["sigma"].to_dict(),
        "svi": {
            r["date"]: (r["a"], r["b"], r["rho"], r["m"], r["sigma"])
            for _, r in svi_1.iterrows()
        },
        "corbetta": {
            r["date"]: (r["theta"], r["rho"], r["psi"]) for _, r in corb_1.iterrows()
        },
        "mingone": {
            r["date"]: (r["theta"], r["rho"], r["psi"]) for _, r in ming_1.iterrows()
        },
        "heston": _dict(heston, ["v0", "kappa", "theta", "sigma", "rho"]),
        "merton": _dict(merton, ["sigma", "lambda_j", "mu_j", "delta_j"]),
        "bates": _dict(
            bates,
            ["v0", "kappa", "theta", "sigma", "rho", "lambda_j", "mu_j", "delta_j"],
        ),
    }


def _params_for_date(date, all_params):
    return {k: v[date] for k, v in all_params.items() if date in v}


def _settlement_map(df_1dte):
    daily_F = df_1dte.groupby("date")["F"].first()
    exdate_of = df_1dte.groupby("date")["exdate"].first()
    return {d: daily_F[ex] for d, ex in exdate_of.items() if ex in daily_F.index}


def _optimal_h(df_1dte):
    """Return (h_delta, h_gamma) optimised separately on a BS grid."""
    sample = df_1dte.sample(min(5000, len(df_1dte)), random_state=42)
    args = (
        sample["F"].values,
        sample["K"].values,
        sample["T_v"].values,
        sample["r_eff"].values,
        sample["iv_mid"].values,
        (sample["option_type"] == "call").values,
    )
    h_d = find_optimal_h_delta(*args)
    h_g = find_optimal_h_gamma(*args)
    print(f"h_delta = {h_d:.2e}  |  h_gamma = {h_g:.2e}")
    return h_d, h_g


# Greeks


def _fd_p(price_func, F, h_delta, h_gamma):
    """Parametric FD: delta at h_delta, gamma at h_gamma."""
    d, _ = fd_greeks_parametric(price_func, F, h_delta)
    _, g = fd_greeks_parametric(price_func, F, h_gamma)
    return d, g


def _fd_sp(iv_func, F, K, r, T, ot, h_delta, h_gamma):
    """Semi-parametric FD: delta at h_delta, gamma at h_gamma."""
    d, _ = fd_greeks_semiparametric(iv_func, F, K, r, T, ot, h_delta)
    _, g = fd_greeks_semiparametric(iv_func, F, K, r, T, ot, h_gamma)
    return d, g


def _greeks(row, h_delta, h_gamma, params):
    """
    Compute (delta, gamma) for every available model for one option row.
    """
    F = float(row["F"])
    K = float(row["K"])
    T = float(row["T_v"])
    r = float(row["r_eff"])
    ot = str(row["option_type"])
    iv = float(row["iv_mid"])

    out = {}

    out["bs_ss"] = _fd_p(
        lambda Fb, K=K, T=T, r=r, iv=iv, ot=ot: bs_price(Fb, K, T, r, iv, ot),
        F,
        h_delta,
        h_gamma,
    )

    if "bs" in params:
        s = params["bs"]
        out["bs"] = _fd_p(
            lambda Fb, K=K, T=T, r=r, s=s, ot=ot: bs_price(Fb, K, T, r, s, ot),
            F,
            h_delta,
            h_gamma,
        )

    if "svi" in params:
        a, b, rho, m_s, sig_s = params["svi"]
        out["svi"] = _fd_sp(
            lambda k, a=a, b=b, rho=rho, m=m_s, s=sig_s, T=T: _svi_iv(
                k, a, b, rho, m, s, T
            ),
            F,
            K,
            r,
            T,
            ot,
            h_delta,
            h_gamma,
        )

    if "corbetta" in params:
        th, rh, ps = params["corbetta"]
        out["corbetta"] = _fd_sp(
            lambda k, T=T, th=th, rh=rh, ps=ps: max(
                essvi_sigma(T, k, th, rh, ps), 1e-8
            ),
            F,
            K,
            r,
            T,
            ot,
            h_delta,
            h_gamma,
        )

    if "mingone" in params:
        th, rh, ps = params["mingone"]
        out["mingone"] = _fd_sp(
            lambda k, T=T, th=th, rh=rh, ps=ps: max(
                essvi_sigma(T, k, th, rh, ps), 1e-8
            ),
            F,
            K,
            r,
            T,
            ot,
            h_delta,
            h_gamma,
        )

    if "heston" in params:
        p = params["heston"]
        out["heston"] = _fd_p(
            lambda Fb, K=K, r=r, T=T, p=p, ot=ot: sv_pricer(
                Fb, K, r, T, p["v0"], p["kappa"], p["theta"], p["sigma"], p["rho"], ot
            ),
            F,
            h_delta,
            h_gamma,
        )

    if "merton" in params:
        p = params["merton"]
        out["merton"] = _fd_p(
            lambda Fb, K=K, T=T, r=r, p=p, ot=ot: jd_pricer(
                Fb, K, T, r, p["sigma"], ot, p["lambda_j"], p["mu_j"], p["delta_j"]
            ),
            F,
            h_delta,
            h_gamma,
        )

    if "bates" in params:
        p = params["bates"]
        out["bates"] = _fd_p(
            lambda Fb, K=K, r=r, T=T, p=p, ot=ot: svj_pricer(
                Fb,
                K,
                r,
                T,
                p["v0"],
                p["kappa"],
                p["theta"],
                p["sigma"],
                p["rho"],
                p["lambda_j"],
                p["mu_j"],
                p["delta_j"],
                ot,
            ),
            F,
            h_delta,
            h_gamma,
        )

    return out


def _payoff(K, F_t1, option_type):
    return max(K - F_t1, 0.0) if option_type == "put" else max(F_t1 - K, 0.0)


def _hedge_error(V_t, V_t1, F_t, F_t1, delta_t, disc, gamma_t=0.0, O_t=0.0, O_t1=0.0):
    return (V_t1 - V_t * disc) - delta_t * (F_t1 - F_t) - gamma_t * (O_t1 - O_t * disc)


def _delta_gamma_ratios(delta_V, gamma_V, delta_O, gamma_O):
    """Return (hedge_delta, gamma_ratio) for the delta-gamma strategy."""
    if abs(gamma_O) < 1e-12:
        return delta_V, 0.0
    gamma_ratio = gamma_V / gamma_O
    return delta_V - gamma_ratio * delta_O, gamma_ratio


# Ladder


def run_ladder(
    h_delta=None, h_gamma=None, df=None, save_path=None, window: str = "dte7"
):
    """
    Hedge each ladder target individually for every date.

    Parameters
    ----------
    h_delta, h_gamma : float or None
        Relative bump sizes for delta and gamma. Both computed from data if None.
    df : pd.DataFrame or None
        Pre-filtered 1DTE hedge universe. Loaded from disk if None.
    save_path : str or None
        If given, save the results to this CSV path.
    window : str
        Calibration window — "dte7", "dte30", or "dte90".

    Returns
    -------
    pd.DataFrame
        One row per (date, m_target, model) with hedging errors.
    """
    if df is None:
        df_all = load_hedge_data()
        df = df_all[df_all["bday_dte"] == 1].copy()
    settle = _settlement_map(df)
    all_params = _load_model_params(window)

    if h_delta is None or h_gamma is None:
        h_delta, h_gamma = _optimal_h(df)

    rows = []
    n_dates = df["date"].nunique()
    for i, (date, day) in enumerate(df.groupby("date"), 1):
        if date not in settle:
            continue
        if i % 100 == 0:
            print(f"  {i}/{n_dates} dates processed")

        F_t = float(day["F"].iloc[0])
        F_t1 = float(settle[date])
        r = float(day["r_eff"].iloc[0])
        T_d = float(day["T_d"].iloc[0])
        disc = float(np.exp(r * T_d))
        params = _params_for_date(date, all_params)

        # Sort puts by |m| once; used to find gamma instrument
        puts = (
            day[day["option_type"] == "put"]
            .assign(m_abs=lambda d: d["m"].abs())
            .sort_values("m_abs")
        )

        # Cache Greeks by K to avoid recomputing when multiple ladder points
        # share the same gamma instrument
        greeks_cache = {}

        def _cached_greeks(opt_row):
            K = float(opt_row["K"])
            if K not in greeks_cache:
                greeks_cache[K] = _greeks(opt_row, h_delta, h_gamma, params)
            return greeks_cache[K]

        for m_tgt in _LADDER_TARGETS:
            otype = "put" if m_tgt <= 0 else "call"
            sub = day[day["option_type"] == otype]
            if sub.empty:
                continue

            opt = sub.loc[(sub["m"] - m_tgt).abs().idxmin()]
            K_V = float(opt["K"])
            V_t = float(opt["mid_price"])
            V_t1 = _payoff(K_V, F_t1, otype)
            g_V = _cached_greeks(opt)

            # Gamma instrument O: nearest ATM put with different K than V
            O_cands = puts[puts["K"] != K_V]
            if not O_cands.empty:
                O_row = O_cands.iloc[0]
                O_t = float(O_row["mid_price"])
                O_t1 = _payoff(float(O_row["K"]), F_t1, "put")
                g_O = _cached_greeks(O_row)
            else:
                O_t = O_t1 = 0.0
                g_O = {}

            for model, (delta, gamma) in g_V.items():
                err_delta = _hedge_error(V_t, V_t1, F_t, F_t1, delta, disc)

                if model in g_O:
                    O_d, O_g = g_O[model]
                    dg_delta, gamma_ratio = _delta_gamma_ratios(delta, gamma, O_d, O_g)
                    err_dg = _hedge_error(
                        V_t, V_t1, F_t, F_t1, dg_delta, disc, gamma_ratio, O_t, O_t1
                    )
                else:
                    gamma_ratio, err_dg = 0.0, np.nan

                rows.append(
                    {
                        "date": date,
                        "m_target": m_tgt,
                        "m_realized": float(opt["m"]),
                        "K": K_V,
                        "option_type": otype,
                        "F_t": F_t,
                        "F_t1": F_t1,
                        "V_t": V_t,
                        "V_t1": V_t1,
                        "model": model,
                        "delta": delta,
                        "gamma": gamma,
                        "h_err_delta": err_delta,
                        "h_err_dg": err_dg,
                    }
                )

    result = pd.DataFrame(rows)
    if save_path:
        result.to_csv(save_path, index=False)
        print(f"Saved to {save_path}")
    return result


# Portfolios


def run_portfolios(
    h_delta=None, h_gamma=None, df=None, save_path=None, window: str = "dte7"
):
    """
    Hedge P1 (ATM straddle), P2 (put vertical), P3 (put butterfly) for every date.

    Parameters
    ----------
    h_delta, h_gamma : float or None
        Relative bump sizes for delta and gamma. Both computed from data if None.
    df : pd.DataFrame or None
        Pre-filtered 1DTE hedge universe. Loaded from disk if None.
    save_path : str or None
        If given, save the results to this CSV path.
    window : str
        Calibration window — "dte7", "dte30", or "dte90".

    Returns
    -------
    pd.DataFrame
        One row per (date, portfolio, model) with hedging errors.
    """
    if df is None:
        df_all = load_hedge_data()
        df = df_all[df_all["bday_dte"] == 1].copy()
    settle = _settlement_map(df)
    all_params = _load_model_params(window)

    if h_delta is None or h_gamma is None:
        h_delta, h_gamma = _optimal_h(df)

    rows = []
    n_dates = df["date"].nunique()
    for i, (date, day) in enumerate(df.groupby("date"), 1):
        if date not in settle:
            continue
        if i % 100 == 0:
            print(f"  {i}/{n_dates} dates processed")

        F_t = float(day["F"].iloc[0])
        F_t1 = float(settle[date])
        r = float(day["r_eff"].iloc[0])
        T_d = float(day["T_d"].iloc[0])
        disc = float(np.exp(r * T_d))
        params = _params_for_date(date, all_params)

        for port_name, spec in _PORTFOLIOS.items():
            # Select each leg: (row, weight)
            legs = []
            held_Ks: set = set()
            for m_tgt, otype, w in spec:
                sub = day[day["option_type"] == otype]
                if sub.empty:
                    break
                leg = sub.loc[(sub["m"] - m_tgt).abs().idxmin()]
                legs.append((leg, w))
                held_Ks.add(float(leg["K"]))
            if len(legs) != len(spec):
                continue

            # Portfolio values
            V_t = sum(w * float(leg["mid_price"]) for leg, w in legs)
            V_t1 = sum(
                w * _payoff(float(leg["K"]), F_t1, str(leg["option_type"]))
                for leg, w in legs
            )

            # Greeks per leg; only keep models present for ALL legs
            leg_greeks = [
                (w, _greeks(leg, h_delta, h_gamma, params)) for leg, w in legs
            ]
            common_models = set.intersection(*(set(g.keys()) for _, g in leg_greeks))
            if not common_models:
                continue

            # Gamma instrument: nearest ATM put NOT in this portfolio
            puts = day[day["option_type"] == "put"]
            O_cands = (
                puts[~puts["K"].isin(held_Ks)]
                .assign(m_abs=lambda d: d["m"].abs())
                .sort_values("m_abs")
            )
            if not O_cands.empty:
                O_row = O_cands.iloc[0]
                O_t = float(O_row["mid_price"])
                O_t1 = _payoff(float(O_row["K"]), F_t1, "put")
                g_O = _greeks(O_row, h_delta, h_gamma, params)
            else:
                O_t = O_t1 = 0.0
                g_O = {}

            for model in common_models:
                delta_port = sum(w * g[model][0] for w, g in leg_greeks)
                gamma_port = sum(w * g[model][1] for w, g in leg_greeks)

                err_delta = _hedge_error(V_t, V_t1, F_t, F_t1, delta_port, disc)

                if model in g_O:
                    O_d, O_g = g_O[model]
                    dg_delta, gamma_ratio = _delta_gamma_ratios(
                        delta_port, gamma_port, O_d, O_g
                    )
                    err_dg = _hedge_error(
                        V_t, V_t1, F_t, F_t1, dg_delta, disc, gamma_ratio, O_t, O_t1
                    )
                else:
                    err_dg = np.nan

                rows.append(
                    {
                        "date": date,
                        "portfolio": port_name,
                        "F_t": F_t,
                        "F_t1": F_t1,
                        "V_t": V_t,
                        "V_t1": V_t1,
                        "model": model,
                        "delta": delta_port,
                        "gamma": gamma_port,
                        "h_err_delta": err_delta,
                        "h_err_dg": err_dg,
                    }
                )

    result = pd.DataFrame(rows)
    if save_path:
        result.to_csv(save_path, index=False)
        print(f"Saved to {save_path}")
    return result


def run_all(df=None, ladder_path=None, portfolios_path=None, window: str = "dte7"):
    """
    Run ladder and portfolios in one pass, sharing data load and h values.

    Parameters
    ----------
    df : pd.DataFrame or None
        Pre-filtered 1DTE hedge universe (e.g. 2025 only). Loaded from disk if None.
    window : str
        Calibration window — "dte7", "dte30", or "dte90".

    Returns
    -------
    (ladder_df, portfolios_df)
    """
    if df is None:
        df_all = load_hedge_data()
        df = df_all[df_all["bday_dte"] == 1].copy()

    h_delta, h_gamma = _optimal_h(df)

    ladder = run_ladder(
        h_delta=h_delta, h_gamma=h_gamma, df=df, save_path=ladder_path, window=window
    )
    portfolios = run_portfolios(
        h_delta=h_delta,
        h_gamma=h_gamma,
        df=df,
        save_path=portfolios_path,
        window=window,
    )
    return ladder, portfolios

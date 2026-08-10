import time

import numpy as np
import pandas as pd
import pickle

from src.stochastic_models.merton.calibration import MertonCalibrator
from src.stochastic_models.merton.pricer import _jd_sum_params
from src.stochastic_models.black_scholes.pricer import bs_price as _bsp
from src.stochastic_models.black_scholes.peter_jackel_iv_inverter import (
    peter_jackel_iv_inverter as _bsiv,
)
from src.stochastic_models.heston.calibration import HestonCalibrator
from src.stochastic_models.bates.calibration import BatesCalibrator
from src.semi_parametric.essvi.corbetta_calibration import CorbettaESSVI
from src.semi_parametric.essvi.mingone_calibration import MingoneESSVI
import src.global_variables as _gv
from src.global_variables import (
    MERTON_N_SUM,
    HESTON_N_SUM,
    BATES_N_SUM,
    ESSVI_DE_POPSIZE,
    ESSVI_DE_MAX_ITER,
    ESSVI_BOUNDS_A_SW,
)


def moneyness_distribution_1dte():
    """Daily mean/min contract count per 0.5-wide moneyness bin, 2025 1DTE options."""
    hd = pd.read_parquet("data/cleaned/hedge_universe.parquet")
    hd = hd[hd["date"].dt.year == 2025].copy()
    n_days = hd["date"].nunique()

    bins = np.arange(-5.25, 5.25 + 0.5, 0.5)
    centers = 0.5 * (bins[:-1] + bins[1:])
    hd["m_bin"] = pd.cut(hd["m"], bins=bins, labels=False, include_lowest=True)

    daily_counts = (
        hd.groupby(["date", "m_bin"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=range(len(centers)), fill_value=0)
    )
    summary = pd.DataFrame(
        {
            "m": centers,
            "daily_mean": daily_counts.mean(axis=0).values,
            "daily_min": daily_counts.min(axis=0).values,
        }
    ).set_index("m")

    print(f"\n1DTE contract count by moneyness bin ({n_days} trading days, 2025)")
    print(summary.round(1).to_string())


RNG_SEED = 42
N_DAYS = 30
PRICER_REPS = 20


def _load_sd():
    with open("data/surfaces/surface_dict_dte7.pkl", "rb") as f:
        return pickle.load(f)


def _sample_dates(available_dates, n=N_DAYS):
    rng = np.random.default_rng(RNG_SEED)
    arr = sorted(available_dates)
    idx = rng.choice(len(arr), size=min(n, len(arr)), replace=False)
    return [arr[i] for i in sorted(idx)]


def _weighted_rmse(model_iv, mkt_iv, weights):
    valid = np.isfinite(model_iv) & (model_iv >= 0)
    w = weights[valid]
    w = w / w.sum()
    return float(np.sqrt(np.sum(w * (model_iv[valid] - mkt_iv[valid]) ** 2)))


def _hdr(cols):
    print("  " + "  ".join(f"{c:>{w}}" for c, w in cols))
    print("  " + "  ".join("-" * w for _, w in cols))


def merton_n_sweep(sd):

    N_GRID = [5, 8, 10, 12, 15, 20, 30, MERTON_N_SUM]

    df_ref = pd.read_csv("data/calibration/merton/dte7.csv", parse_dates=["date"])
    dates_avail = set(df_ref["date"]) & set(sd.keys())
    dates = _sample_dates(dates_avail)
    print(
        f"\n── Merton Poisson sum  (reference N={MERTON_N_SUM}) ────────────────────────"
    )
    print(f"  Using {len(dates)} days from data/calibration/merton/dte7.csv")

    def _prices_at_n(groups, params, N):
        sigma, lam, mu_j, delta_j = params
        total = sum(len(g.idx) for g in groups)
        out = np.full(total, np.nan)
        for g in groups:
            if g.t_val <= 0:
                out[list(g.idx)] = (
                    np.maximum(g.F_flat - g.K_flat, 0.0)
                    if g.option_type == "call"
                    else np.maximum(g.K_flat - g.F_flat, 0.0)
                )
            else:
                r_n, s_n, w_n = _jd_sum_params(
                    g.t_val, g.r_val, sigma, lam, mu_j, delta_j, N
                )
                Fn = g.F_flat[:, None] * np.exp((r_n - g.r_val) * g.t_val)[None, :]
                out[list(g.idx)] = (
                    _bsp(
                        Fn,
                        g.K_flat[:, None],
                        g.t_val,
                        r_n[None, :],
                        s_n[None, :],
                        g.option_type,
                    )
                    @ w_n
                )
        return out

    ref_rmses, surf_data, all_params = {}, {}, {}
    for date in dates:
        row = df_ref[df_ref["date"] == date].iloc[0]
        params = (row["sigma"], row["lambda_j"], row["mu_j"], row["delta_j"])
        all_params[date] = params
        cal = MertonCalibrator()
        surface = sd[date]
        groups, _, mkt_iv, weights = cal._surface_data(surface)
        surf_data[date] = (groups, mkt_iv, weights)
        prices_ref = _prices_at_n(groups, params, MERTON_N_SUM)
        iv_ref = np.array(
            [
                _bsiv(
                    prices_ref[i],
                    surface.F[i],
                    surface.K[i],
                    surface.T_v[i],
                    surface.r[i],
                    surface.option_type[i],
                )
                for i in range(len(prices_ref))
            ]
        )
        ref_rmses[date] = _weighted_rmse(iv_ref, mkt_iv, weights)

    print(f"  Ref median RMSE = {np.median(list(ref_rmses.values())) * 100:.3f} pp")
    print()
    _hdr(
        [
            ("N", 5),
            ("med_Δpp", 9),
            ("max_Δpp", 9),
            ("p95_Δpp", 9),
            ("pricer_ms", 10),
            ("note", 15),
        ]
    )

    for N in N_GRID:
        diffs, t_list = [], []
        for date in dates:
            groups, mkt_iv, weights = surf_data[date]
            params = all_params[date]
            surface = sd[date]

            t0 = time.perf_counter()
            for _ in range(PRICER_REPS):
                prices_N = _prices_at_n(groups, params, N)
            t_list.append((time.perf_counter() - t0) / PRICER_REPS * 1000)

            iv_N = np.array(
                [
                    _bsiv(
                        prices_N[i],
                        surface.F[i],
                        surface.K[i],
                        surface.T_v[i],
                        surface.r[i],
                        surface.option_type[i],
                    )
                    for i in range(len(prices_N))
                ]
            )
            diffs.append(
                (_weighted_rmse(iv_N, mkt_iv, weights) - ref_rmses[date]) * 100
            )

        note = "<-- reference" if N == MERTON_N_SUM else ""
        print(
            f"  {N:>5}  {np.median(diffs):>+9.5f}  {np.max(diffs):>+9.5f}  "
            f"{np.percentile(diffs, 95):>+9.5f}  {np.median(t_list):>10.3f}  {note}"
        )


def cos_n_sweep(sd, model="heston"):
    if model == "heston":
        Cal = HestonCalibrator
        N_REF = HESTON_N_SUM
        param_cols = ["sigma", "kappa", "theta", "rho", "v0"]
    else:
        Cal = BatesCalibrator
        N_REF = BATES_N_SUM
        param_cols = [
            "v0",
            "kappa",
            "theta",
            "nu",
            "rho",
            "lambda_j",
            "mu_j",
            "sigma_j",
        ]

    N_GRID = [64, 128, 256, 512, 1024, 2048, N_REF]

    df_ref = pd.read_csv(f"data/calibration/{model}/dte7.csv", parse_dates=["date"])
    dates_avail = set(df_ref["date"]) & set(sd.keys())
    dates = _sample_dates(dates_avail)

    print(
        f"\n── {model.capitalize()} COS N  (reference N={N_REF}) ────────────────────────"
    )
    print(f"  Using {len(dates)} days from data/calibration/{model}/dte7.csv")

    ref_rmses, surf_data, all_params = {}, {}, {}
    for date in dates:
        row = df_ref[df_ref["date"] == date].iloc[0]
        params = row[param_cols].values.astype(float)
        all_params[date] = params
        cal = Cal()
        cal.n_sum = N_REF
        surface = sd[date]
        groups, _, mkt_iv, weights = cal._surface_data(surface)
        surf_data[date] = (groups, mkt_iv, weights)
        model_iv = cal.price_surface(params, groups, IV=True)
        ref_rmses[date] = _weighted_rmse(model_iv, mkt_iv, weights)

    print(f"  Ref median RMSE = {np.median(list(ref_rmses.values())) * 100:.3f} pp")
    print()
    _hdr(
        [
            ("N", 6),
            ("med_Δpp", 9),
            ("max_Δpp", 9),
            ("p95_Δpp", 9),
            ("pricer_ms", 10),
            ("note", 15),
        ]
    )

    for N in N_GRID:
        diffs, t_list = [], []
        for date in dates:
            cal = Cal()
            cal.n_sum = N
            groups, mkt_iv, weights = surf_data[date]
            params = all_params[date]

            t0 = time.perf_counter()
            for _ in range(PRICER_REPS):
                cal.price_surface(params, groups, IV=False)
            t_list.append((time.perf_counter() - t0) / PRICER_REPS * 1000)

            model_iv = cal.price_surface(params, groups, IV=True)
            diffs.append(
                (_weighted_rmse(model_iv, mkt_iv, weights) - ref_rmses[date]) * 100
            )

        note = "<-- reference" if N == N_REF else ""
        print(
            f"  {N:>6}  {np.median(diffs):>+9.5f}  {np.max(diffs):>+9.5f}  "
            f"{np.percentile(diffs, 95):>+9.5f}  {np.median(t_list):>10.3f}  {note}"
        )


def essvi_popsize_sweep(sd):
    POPSIZE_GRID = [5, 8, 10, 12, ESSVI_DE_POPSIZE, 20]

    df_ref = pd.read_csv("data/calibration/essvi/dte7.csv", parse_dates=["date"])
    dates_avail = set(df_ref["date"]) & set(sd.keys())
    dates = _sample_dates(dates_avail, n=20)

    print(
        f"\n── Mingone eSSVI DE popsize  (reference={ESSVI_DE_POPSIZE}×n_params"
        f"  max_iter={ESSVI_DE_MAX_ITER}) ───"
    )
    print(f"  Each level re-runs full DE on {len(dates)} days (use_de=True)")

    print("  Building Corbetta seeds ... ", end="", flush=True)
    corbetta_seeds = {}
    for date in dates:
        c = CorbettaESSVI(sd[date])
        theta_c, rho_c, psi_c, _ = c.calibrate()
        corbetta_seeds[date] = (theta_c, rho_c, psi_c)
    print("done")

    orig_pop = _gv.ESSVI_DE_POPSIZE
    print()
    _hdr(
        [
            ("pop", 5),
            ("med_rmse_pp", 12),
            ("max_rmse_pp", 12),
            ("med_wall_s", 11),
            ("note", 15),
        ]
    )

    for pop in POPSIZE_GRID:
        _gv.ESSVI_DE_POPSIZE = pop
        rmses, walls = [], []
        for date in dates:
            model = MingoneESSVI(sd[date])
            t0 = time.perf_counter()

            _, _, _, rmse, _ = model.calibration(
                a_bound=ESSVI_BOUNDS_A_SW,
                use_de=True,
                corbetta_seed=corbetta_seeds[date],
            )
            walls.append(time.perf_counter() - t0)
            rmses.append(rmse * 100)

        _gv.ESSVI_DE_POPSIZE = orig_pop
        note = "<-- reference" if pop == orig_pop else ""
        print(
            f"  {pop:>5}  {np.median(rmses):>12.3f}  {np.max(rmses):>12.3f}  "
            f"{np.median(walls):>11.3f}  {note}"
        )

    _gv.ESSVI_DE_POPSIZE = orig_pop


if __name__ == "__main__":
    moneyness_distribution_1dte()

    sd = _load_sd()
    print(f"\nLoaded SW surface  ({len(sd)} days)")
    merton_n_sweep(sd)
    cos_n_sweep(sd, model="heston")
    cos_n_sweep(sd, model="bates")
    essvi_popsize_sweep(sd)

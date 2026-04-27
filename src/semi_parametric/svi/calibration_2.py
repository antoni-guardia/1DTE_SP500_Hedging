"""
Raw-SVI calibration following Zeliade (Martini & De Marco, 2012).

Fixes vs. the prior version:
  - Smooth SLSQP constraints (no abs() inside fun).
  - m-seed bounds = data range (not 2x).
  - Latin Hypercube + heuristic ATM-centered seed.
  - Restarts sorted by objective; agreement check on relative SSE gap AND
    parameter-space distance (catches reflection-symmetric local minima).
  - Outer optimizer (Nelder-Mead) uses real bounds, not a 1e10 penalty.
  - Strict positivity epsilons in feasibility check (avoids σ→0, b→0 corners).
  - Durrleman density positivity diagnostic over data range (NGRID=2000).
  - Explicit IV-RMSE alongside total-variance RMSE.
"""

import os
import time
from datetime import timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from src.global_variables import (
    SVI_SIGMA_MIN,
    SVI_SIGMA_MAX,
    N_SEED,
    SVI_RESTARTS_INIT,
    SVI_RESTARTS_EXTRA,
    SVI_AGREE_TOL,
    SVI_MAX_ITER,
    SVI_N_JOBS,
)


# Durrleman grid resolution for arbitrage diagnostic (over data range).
DURRLEMAN_NGRID = 2000

# Strict positivity epsilon to avoid σ→0 / b→0 degenerate boundary fits.
EPS_BOUND = 1e-10

# Parameter-space agreement tolerance for solution-uniqueness check.
PARAM_AGREE_TOL = 1e-3


# ---------- helpers ----------


def _n_workers():
    n = os.cpu_count() or 1
    return n if SVI_N_JOBS == -1 else min(SVI_N_JOBS, n)


def _svi_w(k, a, b, rho, m, sigma):

    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma**2))


def _svi_g(k, a, b, rho, m, sigma):

    w = _svi_w(k, a, b, rho, m, sigma)
    z = k - m
    r = np.sqrt(z**2 + sigma**2)
    wp = b * (rho + z / r)
    wpp = b * sigma**2 / r**3
    return (
        (1.0 - k * wp / (2.0 * w)) ** 2 - (wp**2 / 4.0) * (1.0 / w + 0.25) + wpp / 2.0
    )


def _durrleman_stats(a_T, b_T, rho, m, sigma, k_data):
    """
    (min_g, arb_width_k, has_arb) over data range [k_min, k_max].
    Inputs are TOTAL-variance parameters: a_T = a*T, b_T = b*T.
    Wing-extrapolation arbitrage excluded — irrelevant for hedging within strikes.
    """
    k_lo, k_hi = float(k_data.min()), float(k_data.max())
    k_grid = np.linspace(k_lo, k_hi, DURRLEMAN_NGRID)
    dk = (k_hi - k_lo) / (DURRLEMAN_NGRID - 1)
    g = _svi_g(k_grid, a_T, b_T, rho, m, sigma)
    min_g = float(np.min(g))
    arb_width_k = float(np.sum(g < 0) * dk)
    return min_g, arb_width_k, min_g < 0


def _nan_result():
    return {
        "a": np.nan,
        "b": np.nan,
        "rho": np.nan,
        "m": np.nan,
        "sigma": np.nan,
        "rmse_w": np.nan,
        "iv_rmse": np.nan,
        "success": False,
        "fun": np.nan,
        "min_g": np.nan,
        "arb_width_k": np.nan,
        "has_arb": False,
    }


# ---------- inner solver: linear-in-(ã, d, c) for fixed (m, σ) ----------


def _inner_solve(m, sigma, k, w):
    """
    Solve for (ã, d, c) at fixed (m, σ). Zeliade reduction:
        w(k) = ã + d·y + c·√(y² + 1),   y = (k - m)/σ
    Smooth, separable constraints:
        ε ≤ ã ≤ max(w) - ε
        ε ≤ c ≤ 4σ - ε
        c ≥  d   ;   c ≥ -d
       (4σ - c) ≥  d  ;  (4σ - c) ≥ -d
    Returns (β, sse) or (None, ∞).
    """
    y = (k - m) / sigma
    X = np.column_stack([np.ones_like(y), y, np.sqrt(y * y + 1.0)])

    XtX = X.T @ X
    Xtw = X.T @ w
    try:
        beta_unc = np.linalg.solve(XtX, Xtw)
    except np.linalg.LinAlgError:
        return None, np.inf

    a_tilde, d, c = beta_unc
    w_max = float(np.max(w))
    c_max = 4.0 * sigma

    feasible = (
        EPS_BOUND <= a_tilde <= w_max - EPS_BOUND
        and EPS_BOUND <= c <= c_max - EPS_BOUND
        and (c - d) >= EPS_BOUND
        and (c + d) >= EPS_BOUND
        and (c_max - c - d) >= EPS_BOUND
        and (c_max - c + d) >= EPS_BOUND
    )

    if feasible:
        r = X @ beta_unc - w
        return beta_unc, float(r @ r)

    # Constrained QP via SLSQP with smooth linear constraints.
    def obj(b):
        r = X @ b - w
        return float(r @ r)

    def grad(b):
        r = X @ b - w
        return 2.0 * (X.T @ r)

    cons = [
        {"type": "ineq", "fun": lambda b: b[0] - EPS_BOUND},  # ã ≥ ε
        {"type": "ineq", "fun": lambda b: w_max - b[0] - EPS_BOUND},  # ã ≤ w_max - ε
        {"type": "ineq", "fun": lambda b: b[2] - EPS_BOUND},  # c  ≥ ε
        {"type": "ineq", "fun": lambda b: c_max - b[2] - EPS_BOUND},  # c  ≤ 4σ - ε
        {"type": "ineq", "fun": lambda b: b[2] - b[1] - EPS_BOUND},  # c ≥  d
        {"type": "ineq", "fun": lambda b: b[2] + b[1] - EPS_BOUND},  # c ≥ -d
        {
            "type": "ineq",
            "fun": lambda b: (c_max - b[2]) - b[1] - EPS_BOUND,
        },  # 4σ-c ≥  d
        {
            "type": "ineq",
            "fun": lambda b: (c_max - b[2]) + b[1] - EPS_BOUND,
        },  # 4σ-c ≥ -d
    ]
    beta0 = np.clip(
        beta_unc,
        [EPS_BOUND, -c_max + EPS_BOUND, EPS_BOUND],
        [w_max - EPS_BOUND, c_max - EPS_BOUND, c_max - EPS_BOUND],
    )
    res = minimize(
        obj,
        beta0,
        jac=grad,
        method="SLSQP",
        constraints=cons,
        options={"ftol": 1e-14, "maxiter": SVI_MAX_ITER},
    )
    if not res.success or not np.isfinite(res.fun):
        return None, np.inf
    return res.x, float(res.fun)


# ---------- outer: search over (m, σ) ----------


def _outer_objective(params, k, w):
    m0, sigma0 = params
    _, sse = _inner_solve(m0, sigma0, k, w)
    return sse if np.isfinite(sse) else 1e20


def _seed_grid(k, n_init, rng):
    """LHS seeds over (m, σ) ∈ [k_min, k_max] × [σ_min, σ_max] + heuristic ATM seed."""
    m_low, m_high = float(k.min()), float(k.max())  # data range, not 2x
    s_low, s_high = SVI_SIGMA_MIN, SVI_SIGMA_MAX
    n_lhs = max(n_init - 1, 1)
    lhs = qmc.LatinHypercube(d=2, seed=rng).random(n=n_lhs)
    seeds = qmc.scale(lhs, [m_low, s_low], [m_high, s_high])
    seeds = np.vstack([[0.5 * (m_low + m_high), 0.5 * (s_low + s_high)], seeds])
    return seeds, (m_low, m_high, s_low, s_high)


# ---------- per-slice driver ----------


def _calibrate_slice(k, iv, T, seed, n_init, n_extra, agree_tol):
    rng = np.random.default_rng(seed)
    w = iv**2 * T

    seeds, (m_lo, m_hi, s_lo, s_hi) = _seed_grid(k, n_init, rng)
    bounds = [(m_lo, m_hi), (s_lo, s_hi)]

    def _one_restart(seed_pt):
        try:
            res = minimize(
                _outer_objective,
                x0=seed_pt,
                args=(k, w),
                method="Nelder-Mead",
                bounds=bounds,
                options={"maxiter": SVI_MAX_ITER, "xatol": 1e-8, "fatol": 1e-12},
            )
            return res if np.isfinite(res.fun) else None
        except Exception:
            return None

    restarts = [r for s in seeds if (r := _one_restart(s)) is not None]
    restarts.sort(key=lambda r: r.fun)

    # Agreement: relative SSE gap AND parameter-space distance.
    agreed = False
    if len(restarts) >= 2:
        f1, f2 = restarts[0].fun, restarts[1].fun
        rel_gap = abs(f2 - f1) / max(abs(f1), 1e-16)
        dx = float(np.linalg.norm(restarts[0].x - restarts[1].x))
        agreed = (rel_gap <= agree_tol) and (dx <= PARAM_AGREE_TOL)

    if not agreed:
        extra_seeds, _ = _seed_grid(k, n_extra, rng)
        restarts += [r for s in extra_seeds if (r := _one_restart(s)) is not None]
        restarts.sort(key=lambda r: r.fun)

    if not restarts:
        return _nan_result()

    best = restarts[0]
    m_opt, sigma_opt = best.x
    beta, sse = _inner_solve(m_opt, sigma_opt, k, w)
    if beta is None or not np.isfinite(sse):
        return _nan_result()

    a_tilde, d, c = beta
    if c > EPS_BOUND:
        b_param = c / (sigma_opt * T)
        rho = d / c
    else:
        b_param, rho = 0.0, 0.0
    a_param = a_tilde / T

    rmse_w = float(np.sqrt(sse / len(k)))

    # Total-variance params for diagnostics: a_T = a*T, b_T = b*T.
    a_T = a_param * T
    b_T = b_param * T

    iv_pred = np.sqrt(np.maximum(_svi_w(k, a_T, b_T, rho, m_opt, sigma_opt), 0.0) / T)
    iv_rmse = float(np.sqrt(np.mean((iv_pred - iv) ** 2)))

    min_g, arb_width_k, has_arb = _durrleman_stats(a_T, b_T, rho, m_opt, sigma_opt, k)

    return {
        "a": a_param,
        "b": b_param,
        "rho": rho,
        "m": m_opt,
        "sigma": sigma_opt,
        "rmse_w": rmse_w,
        "iv_rmse": iv_rmse,
        "success": True,
        "fun": float(sse),
        "min_g": min_g,
        "arb_width_k": arb_width_k,
        "has_arb": has_arb,
    }


# ---------- per-day worker ----------


def _calibrate_day(day_args):
    date, slice_data, n_init, n_extra, agree_tol = day_args
    results = []
    for T, k, iv, n_obs, slice_seed in slice_data:
        result = _calibrate_slice(k, iv, T, slice_seed, n_init, n_extra, agree_tol)
        result["date"] = date
        result["T"] = T
        result["n_obs"] = n_obs
        result["underdetermined"] = n_obs < 5
        results.append(result)
    return date, results


# ---------- top-level ----------


def calibrate(
    surface_dict,
    n_restarts_init=SVI_RESTARTS_INIT,
    n_restarts_extra=SVI_RESTARTS_EXTRA,
    agree_tol=SVI_AGREE_TOL,
    seed=N_SEED,
):
    n_workers = _n_workers()
    ss = np.random.SeedSequence(seed)
    dates = list(surface_dict.keys())
    day_seeds = ss.spawn(len(dates))

    tasks = []
    for (date, surface), day_ss in zip(surface_dict.items(), day_seeds):
        maturities = np.unique(surface.T)
        slice_seeds = day_ss.spawn(len(maturities))
        slice_data = []
        for T, slice_ss in zip(maturities, slice_seeds):
            mask = surface.T == T
            k = surface.k[mask]
            iv = surface.sigma_mkt[mask]
            n_obs = int(mask.sum())
            slice_seed = int(slice_ss.generate_state(1)[0])
            slice_data.append((T, k, iv, n_obs, slice_seed))
        tasks.append((date, slice_data, n_restarts_init, n_restarts_extra, agree_tol))

    n_days = len(tasks)
    t_start = time.perf_counter()
    n_done = 0
    all_results = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_calibrate_day, t): t[0] for t in tasks}
        for future in as_completed(futures):
            date, day_results = future.result()
            all_results.extend(day_results)
            n_done += 1

            n_slices = len(day_results)
            n_underdet = sum(r["underdetermined"] for r in day_results)
            n_failed = sum(not np.isfinite(r["rmse_w"]) for r in day_results)

            rmse_vals = [r["rmse_w"] for r in day_results if np.isfinite(r["rmse_w"])]
            rmse_str = f"{np.median(rmse_vals):.2e}" if rmse_vals else "nan"
            iv_rmse_vals = [
                r["iv_rmse"] for r in day_results if np.isfinite(r["iv_rmse"])
            ]
            iv_rmse_str = f"{np.median(iv_rmse_vals):.2e}" if iv_rmse_vals else "nan"

            n_success = sum(r["success"] for r in day_results)
            n_arb = sum(r["has_arb"] for r in day_results if r["success"])
            arb_frac = n_arb / n_success if n_success else 0.0
            min_g_vals = [
                r["min_g"]
                for r in day_results
                if r["success"] and np.isfinite(r["min_g"])
            ]
            min_g_str = f"{min(min_g_vals):.3f}" if min_g_vals else "nan"

            t_elapsed = time.perf_counter() - t_start
            avg_per_day = t_elapsed / n_done
            eta_str = str(timedelta(seconds=int(avg_per_day * (n_days - n_done))))

            print(
                f"[SVI] {n_done}/{n_days}  {date}  "
                f"slices={n_slices:>3d}  underdet={n_underdet:>2d}  failed={n_failed:>2d}  "
                f"arb={arb_frac:.0%}  min_g={min_g_str}  "
                f"rmse_w(med)={rmse_str}  iv_rmse(med)={iv_rmse_str}  "
                f"eta={eta_str}  workers={n_workers}"
            )

    elapsed_str = str(timedelta(seconds=int(time.perf_counter() - t_start)))
    print(f"[SVI] done in {elapsed_str}")

    all_results.sort(key=lambda r: (r["date"], r["T"]))
    return all_results


if __name__ == "__main__":
    import pandas as pd
    from src.utils.market_data import load_surfaces

    surface_dict = load_surfaces()
    res = calibrate(surface_dict)
    df = pd.DataFrame(res)
    df.to_csv("data/calibration/svi_calibration.csv", index=False)

import os
import time
from datetime import timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src.semi_parametric.svi.svi import _svi_w, _durrleman_stats
from src.utils.calibration_utils import spread_weights
from src.utils.market_data import load_surfaces
from scipy.stats import qmc
from src.global_variables import (
    SVI_SIGMA_MIN,
    SVI_SIGMA_MAX,
    N_SEED,
    SVI_AGREE_TOL,
    SVI_MAX_ITER,
    SVI_N_JOBS,
    SVI_EPS_BOUND,
    SVI_PARAM_AGREE_TOL,
)


def _n_workers():
    n = os.cpu_count() or 1
    return n if SVI_N_JOBS == -1 else min(SVI_N_JOBS, n)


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


def _inner_solve(m, sigma, k, w, weights):
    """
    Solve for (a_tilde, d, c) at fixed (m, sigma). Zeliade weighted reduction:

    Minimises  Σ_i weights_i · (X_i @ β − w_i)²  subject to:
        epsilon ≤ a_tilde ≤ max(w) - ε
        epsilon ≤ c ≤ 2sigma - epsilon          # Lee cap: b_T(1+|ρ|) ≤ 2 → c+|d| ≤ 2σ
        c ≥  d   ;   c ≥ -d
       (2 * sigma - c) ≥  d  ;  (2 * sigma - c) ≥ -d

    weights must be non-negative and sum to 1 (normalised within the slice).

    Returns (parameters, weighted_sse) or (None, ∞).
    """
    y = (k - m) / sigma
    X = np.column_stack([np.ones_like(y), y, np.sqrt(y * y + 1.0)])

    # Weighted normal equations
    Xw = X * weights[:, None]
    XtWX = Xw.T @ X
    XtWw = Xw.T @ w
    try:
        beta_unc = np.linalg.solve(XtWX, XtWw)
    except np.linalg.LinAlgError:
        return None, np.inf

    a_tilde, d, c = beta_unc
    w_max = float(np.max(w))
    c_max = 2.0 * sigma

    feasible = (
        SVI_EPS_BOUND <= a_tilde <= w_max - SVI_EPS_BOUND
        and SVI_EPS_BOUND <= c <= c_max - SVI_EPS_BOUND
        and (c - d) >= SVI_EPS_BOUND
        and (c + d) >= SVI_EPS_BOUND
        and (c_max - c - d) >= SVI_EPS_BOUND
        and (c_max - c + d) >= SVI_EPS_BOUND
    )

    if feasible:
        r = X @ beta_unc - w
        return beta_unc, float(np.dot(weights, r**2))

    # Constrained QP via SLSQP with smooth linear constraints.
    def obj(b):
        r = X @ b - w
        return float(np.dot(weights, r**2))

    def grad(b):
        r = X @ b - w
        return 2.0 * (X.T @ (weights * r))

    cons = [
        {"type": "ineq", "fun": lambda b: b[0] - SVI_EPS_BOUND},  # ã ≥ ε
        {
            "type": "ineq",
            "fun": lambda b: w_max - b[0] - SVI_EPS_BOUND,
        },  # ã ≤ w_max - ε
        {"type": "ineq", "fun": lambda b: b[2] - SVI_EPS_BOUND},  # c  ≥ ε
        {"type": "ineq", "fun": lambda b: c_max - b[2] - SVI_EPS_BOUND},  # c  ≤ 2σ - ε
        {"type": "ineq", "fun": lambda b: b[2] - b[1] - SVI_EPS_BOUND},  # c ≥  d
        {"type": "ineq", "fun": lambda b: b[2] + b[1] - SVI_EPS_BOUND},  # c ≥ -d
        {
            "type": "ineq",
            "fun": lambda b: (c_max - b[2]) - b[1] - SVI_EPS_BOUND,
        },  # 2σ-c ≥  d
        {
            "type": "ineq",
            "fun": lambda b: (c_max - b[2]) + b[1] - SVI_EPS_BOUND,
        },  # 2σ-c ≥ -d
    ]
    beta0 = np.clip(
        beta_unc,
        [SVI_EPS_BOUND, -c_max + SVI_EPS_BOUND, SVI_EPS_BOUND],
        [w_max - SVI_EPS_BOUND, c_max - SVI_EPS_BOUND, c_max - SVI_EPS_BOUND],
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


def _outer_objective(params, k, w, weights):
    m0, sigma0 = params
    _, sse = _inner_solve(m0, sigma0, k, w, weights)
    return sse if np.isfinite(sse) else 1e20



def _seed_grid(k, n_init, rng):
    m_low, m_high = float(k.min()), float(k.max())
    s_low, s_high = SVI_SIGMA_MIN, SVI_SIGMA_MAX
    n_lhs = max(n_init - 1, 1)
    lhs = qmc.LatinHypercube(d=2, seed=rng).random(n=n_lhs)
    seeds = qmc.scale(lhs, [m_low, s_low], [m_high, s_high])
    seeds = np.vstack([[0.5 * (m_low + m_high), 0.5 * (s_low + s_high)], seeds])
    return seeds, (m_low, m_high, s_low, s_high)


def _polish_slice(a0, b0, rho0, m0, sigma0, k, iv_mkt, T_v, weights):
    """
    5-parameter L-BFGS-B polish of the Zeliade seed in spread-weighted IV space.

    Minimises  Σ weights_i · (σ_SVI(k_i) - σ_mkt_i)²  with loose box bounds
    only — no no-arbitrage constraints are imposed. Durrleman violations are
    measured diagnostically after the fact, not prevented here.
    Returns polished (a, b, rho, m, sigma) or the input if polish fails/worsens.
    """
    x0 = np.array([a0, b0, rho0, m0, sigma0])

    def obj(x):
        a, b, rho, m, sigma = x
        w_pred = _svi_w(k, a * T_v, b * T_v, rho, m, sigma)
        w_pred = np.maximum(w_pred, 1e-16)
        iv_pred = np.sqrt(w_pred / T_v)
        return float(np.dot(weights, (iv_pred - iv_mkt) ** 2))

    bounds = [
        (None, None),
        (0.0, 4.0 / T_v),
        (-1.0 + SVI_EPS_BOUND, 1.0 - SVI_EPS_BOUND),
        (None, None),
        (SVI_SIGMA_MIN, SVI_SIGMA_MAX),
    ]

    f0 = obj(x0)
    res = minimize(
        obj, x0, method="L-BFGS-B", bounds=bounds,
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 75},
    )
    if res.success and np.isfinite(res.fun) and res.fun < f0:
        return tuple(res.x)
    return (a0, b0, rho0, m0, sigma0)


def _calibrate_slice(k, iv, T_v, iv_spread, seed, n_init, n_extra, agree_tol):
    rng = np.random.default_rng(seed)
    w = iv**2 * T_v
    weights = spread_weights(iv_spread)

    seeds, (m_lo, m_hi, s_lo, s_hi) = _seed_grid(k, n_init, rng)
    bounds = [(m_lo, m_hi), (s_lo, s_hi)]

    def _one_restart(seed_pt):
        try:
            res = minimize(
                _outer_objective,
                x0=seed_pt,
                args=(k, w, weights),
                method="Nelder-Mead",
                bounds=bounds,
                options={"maxiter": SVI_MAX_ITER, "xatol": 1e-8, "fatol": 1e-12},
            )
            return res if np.isfinite(res.fun) else None
        except Exception:
            return None

    restarts = [r for s in seeds if (r := _one_restart(s)) is not None]
    restarts.sort(key=lambda r: r.fun)

    agreed = False
    if len(restarts) >= 2:
        f1, f2 = restarts[0].fun, restarts[1].fun
        rel_gap = abs(f2 - f1) / max(abs(f1), 1e-16)
        dx = float(np.linalg.norm(restarts[0].x - restarts[1].x))
        agreed = (rel_gap <= agree_tol) and (dx <= SVI_PARAM_AGREE_TOL)

    if not agreed:
        extra_seeds, _ = _seed_grid(k, n_extra, rng)
        restarts += [r for s in extra_seeds if (r := _one_restart(s)) is not None]
        restarts.sort(key=lambda r: r.fun)

    if not restarts:
        return _nan_result()

    best = restarts[0]
    m_opt, sigma_opt = best.x
    beta, sse = _inner_solve(m_opt, sigma_opt, k, w, weights)
    if beta is None or not np.isfinite(sse):
        return _nan_result()

    a_tilde, d, c = beta
    if c > SVI_EPS_BOUND:
        b_param = c / (sigma_opt * T_v)
        rho = d / c
    else:
        b_param, rho = 0.0, 0.0
    a_param = a_tilde / T_v

    # Zeliade w-space RMSE (pre-polish, kept for diagnostics)
    rmse_w = float(np.sqrt(sse))

    # Polish: 5-parameter L-BFGS-B refinement in spread-weighted IV space
    a_param, b_param, rho, m_opt, sigma_opt = _polish_slice(
        a_param, b_param, rho, m_opt, sigma_opt, k, iv, T_v, weights
    )

    a_T = a_param * T_v
    b_T = b_param * T_v

    iv_pred = np.sqrt(np.maximum(_svi_w(k, a_T, b_T, rho, m_opt, sigma_opt), 0.0) / T_v)
    iv_rmse = float(np.sqrt(np.dot(weights, (iv_pred - iv) ** 2)))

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
        "fun": iv_rmse ** 2,
        "min_g": min_g,
        "arb_width_k": arb_width_k,
        "has_arb": has_arb,
    }


def _calibrate_day(day_args):
    date, slice_data, vix, vix_cat, n_init, n_extra, agree_tol = day_args
    results = []
    for T_v, k, iv, iv_spread, n_obs, slice_seed in slice_data:
        result = _calibrate_slice(k, iv, T_v, iv_spread, slice_seed, n_init, n_extra, agree_tol)
        result["date"] = date
        result["T_v"] = T_v
        result["n_obs"] = n_obs
        result["underdetermined"] = n_obs < 5
        result["vix"] = vix
        result["vix_cat"] = vix_cat
        results.append(result)
    return date, results


def calibrate(surface_dict, agree_tol=SVI_AGREE_TOL, seed=N_SEED):
    n_workers = _n_workers()
    ss = np.random.SeedSequence(seed)
    dates = list(surface_dict.keys())
    day_seeds = ss.spawn(len(dates))

    tasks = []
    for (date, surface), day_ss in zip(surface_dict.items(), day_seeds):
        maturities = np.unique(surface.T_v)
        slice_seeds = day_ss.spawn(len(maturities))
        slice_data = []
        for T_v, slice_ss in zip(maturities, slice_seeds):
            mask = surface.T_v == T_v
            k = surface.k[mask]
            iv = surface.sigma_mkt[mask]
            iv_spread = surface.iv_spread[mask]
            n_obs = int(mask.sum())
            slice_seed = int(slice_ss.generate_state(1)[0])
            slice_data.append((T_v, k, iv, iv_spread, n_obs, slice_seed))
        tasks.append((date, slice_data, surface.vix, surface.vix_cat, 1, 1, agree_tol))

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

    all_results.sort(key=lambda r: (r["date"], r["T_v"]))
    return all_results


if __name__ == "__main__":
    surface_dict = load_surfaces()
    res = calibrate(surface_dict)
    df = pd.DataFrame(res)
    df.to_csv("data/calibration/svi_calibration.csv", index=False)

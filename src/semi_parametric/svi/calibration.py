import os
import time
from datetime import timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.optimize import minimize
import numpy as np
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


DURRLEMAN_NGRID = 400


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


def _durrleman_stats(a, b, rho, m, sigma, k_data):
    k_lo, k_hi = float(k_data.min()), float(k_data.max())
    k_grid = np.linspace(k_lo, k_hi, DURRLEMAN_NGRID)
    dk = (k_hi - k_lo) / (DURRLEMAN_NGRID - 1)
    g = _svi_g(k_grid, a, b, rho, m, sigma)
    min_g = float(np.min(g))
    arb_width_k = float(np.sum(g < 0) * dk)
    return min_g, arb_width_k, min_g < 0


def _inner_solve(m, sigma, k, w):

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
        0.0 <= a_tilde <= w_max
        and 0.0 <= c <= c_max
        and abs(d) <= c
        and abs(d) <= c_max - c
    )

    if feasible:
        r = X @ beta_unc - w
        return beta_unc, float(r @ r)

    def obj(b):
        r = X @ b - w
        return float(r @ r)

    def grad(b):
        return 2.0 * (X.T @ (X @ b - w))

    cons = [
        {"type": "ineq", "fun": lambda b: b[0]},
        {"type": "ineq", "fun": lambda b: w_max - b[0]},
        {"type": "ineq", "fun": lambda b: b[2]},
        {"type": "ineq", "fun": lambda b: c_max - b[2]},
        {"type": "ineq", "fun": lambda b: b[2] - abs(b[1])},
        {"type": "ineq", "fun": lambda b: (c_max - b[2]) - abs(b[1])},
    ]
    beta0 = np.clip(beta_unc, [0, -c_max, 0], [w_max, c_max, c_max])
    res = minimize(
        obj,
        beta0,
        jac=grad,
        method="SLSQP",
        constraints=cons,
        options={"ftol": 1e-12, "maxiter": SVI_MAX_ITER},
    )
    return res.x, float(res.fun)


def _outer_objective(params, k, w):
    m0, sigma0 = params
    if sigma0 <= 1e-5:
        return 1e10
    _, sse = _inner_solve(m0, sigma0, k, w)
    return sse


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


def _calibrate_slice(k, iv, T, seed, n_init, n_extra, agree_tol):
    """Calibrate raw SVI to a single maturity slice.

    Runs n_init restarts. If the two best agree within agree_tol, stops early;
    otherwise runs n_extra additional restarts.
    """
    rng = np.random.default_rng(seed)
    w = iv**2 * T
    m_low, m_high = 2 * k.min(), 2 * k.max()

    def _one_restart():
        m0 = rng.uniform(m_low, m_high)
        sigma0 = rng.uniform(SVI_SIGMA_MIN, SVI_SIGMA_MAX)
        try:
            res = minimize(
                _outer_objective,
                x0=np.array([m0, sigma0]),
                args=(k, w),
                method="Nelder-Mead",
                options={"maxiter": SVI_MAX_ITER},
            )
            return res if np.isfinite(res.fun) else None
        except Exception:
            return None

    restarts = [r for _ in range(n_init) if (r := _one_restart()) is not None]

    # If fewer than 2 valid results, or the two disagree, run extra restarts
    agreed = (
        len(restarts) >= 2
        and np.linalg.norm(restarts[0].x - restarts[1].x) <= agree_tol
    )
    if not agreed:
        restarts += [r for _ in range(n_extra) if (r := _one_restart()) is not None]

    if not restarts:
        return _nan_result()

    best_res = min(restarts, key=lambda r: r.fun)
    m_opt, sigma_opt = best_res.x

    beta, sse = _inner_solve(m_opt, sigma_opt, k, w)
    if beta is None or not np.isfinite(sse):
        return _nan_result()

    a_tilde, d, c = beta

    if c > 1e-12:
        b = c / (sigma_opt * T)
        rho = d / c
    else:
        b, rho = 0.0, 0.0

    a = a_tilde / T
    rmse_w = np.sqrt(sse / len(k))

    iv_pred = np.sqrt(
        np.maximum(_svi_w(k, a_tilde, c / sigma_opt, rho, m_opt, sigma_opt), 0) / T
    )
    iv_rmse = float(np.sqrt(np.mean((iv_pred - iv) ** 2)))

    min_g, arb_width_k, has_arb = _durrleman_stats(
        a_tilde, c / sigma_opt, rho, m_opt, sigma_opt, k
    )

    return {
        "a": a,
        "b": b,
        "rho": rho,
        "m": m_opt,
        "sigma": sigma_opt,
        "rmse_w": rmse_w,
        "iv_rmse": iv_rmse,
        "success": best_res.success,
        "fun": best_res.fun,
        "min_g": min_g,
        "arb_width_k": arb_width_k,
        "has_arb": has_arb,
    }


def _calibrate_day(day_args):
    """Process all slices for one day. Runs in a worker process."""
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

    # Build one task per day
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

            t_elapsed = time.perf_counter() - t_start
            avg_per_day = t_elapsed / n_done
            eta_str = str(timedelta(seconds=int(avg_per_day * (n_days - n_done))))

            print(
                f"[SVI] {n_done}/{n_days}  {date}  "
                f"slices={n_slices:>3d}  underdet={n_underdet:>2d}  failed={n_failed:>2d}  "
                f"rmse_w(med)={rmse_str}  eta={eta_str}  workers={n_workers}"
            )

    t_total = time.perf_counter() - t_start
    print(f"[SVI] done in {str(timedelta(seconds=int(t_total)))}")

    all_results.sort(key=lambda r: (r["date"], r["T"]))
    return all_results


if __name__ == "__main__":
    import pandas as pd
    from src.utils.market_data import load_surfaces

    surface_dict = load_surfaces()
    # day = list(surface_dict.keys())[0]
    # sample = dict()
    # sample[day] = surface_dict[day]
    res = calibrate(surface_dict)
    results_df = pd.DataFrame(res)
    print(results_df)
    results_df.to_csv("data/calibration/smile/svi_calibration.csv", index=False)

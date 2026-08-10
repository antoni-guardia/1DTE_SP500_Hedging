import argparse
import functools
import multiprocessing
import os
import sys
import threading
import time
import warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.global_variables import (
    ESSVI_BOUNDS_RHO,
    CORBETTA_PSI_MIN,
    ESSVI_DE_RMSE_THRESHOLD,
    HESTON_N_SUM,
    HESTON_L,
    HESTON_N_DE,
    BATES_N_SUM,
    BATES_L,
    BATES_N_DE,
    ESSVI_BOUNDS_A_BY_DTE,
    ESSVI_OPTI_MAX_ITER,
    ESSVI_OPTI_TOL,
)
from src.utils.calibration_utils import store_calibration_result, iv_rmse
from src.utils.market_data import (
    load_surfaces,
    load_surfaces_dte1,
    load_surfaces_dte7,
    load_surfaces_dte30,
    load_surfaces_dte90,
)
from src.stochastic_models.heston.calibration import HestonCalibrator
from src.stochastic_models.merton.calibration import MertonCalibrator
from src.stochastic_models.bates.calibration import BatesCalibrator
from src.semi_parametric.essvi.mingone_calibration import MingoneESSVI
from src.semi_parametric.essvi.corbetta_calibration import CorbettaESSVI
from src.semi_parametric.essvi.model import essvi_sigma
from src.semi_parametric.svi.calibration import calibrate as svi_calibrate

_PROGRESS_QUEUE = None


def _nearest_key(params_dict: dict, T: float) -> tuple:
    """Nearest-key float lookup with 1e-10 absolute tolerance."""
    if not params_dict:
        return (np.nan, np.nan, np.nan)
    key = min(params_dict, key=lambda k: abs(k - T))
    return params_dict[key] if abs(key - T) <= 1e-10 else (np.nan, np.nan, np.nan)


def _worker_init(progress_q=None):
    global _PROGRESS_QUEUE
    _PROGRESS_QUEUE = progress_q
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    if progress_q is not None:
        sys.stdout = open(os.devnull, "w")


def identify_segments(surface_dict):
    """Return list-of-lists of dates; a new segment starts on every vix_cat change."""
    dates = sorted(surface_dict.keys())
    if not dates:
        return []
    segments = []
    current = [dates[0]]
    prev_cat = surface_dict[dates[0]].vix_cat
    for date in dates[1:]:
        cat = surface_dict[date].vix_cat
        if cat != prev_cat:
            segments.append(current)
            current = []
        current.append(date)
        prev_cat = cat
    segments.append(current)
    return segments


_VIX_COLOR = {"low": "\033[32m", "normal": "\033[36m", "high": "\033[33m"}
_RESET = "\033[0m"
_GREEN = "\033[32m"


def _bar(done, total, width=14):
    filled = round(width * done / max(total, 1))
    return "█" * filled + "░" * (width - filled)


def _live_display(q, n_segs, stop_event):
    """
    Background thread: reads the progress queue and renders a live status board.
    """
    active = {}
    n_drawn = 0

    def _erase():
        nonlocal n_drawn
        if n_drawn:
            sys.stdout.write(f"\033[{n_drawn}A")
            for _ in range(n_drawn):
                sys.stdout.write("\033[2K\n")
            sys.stdout.write(f"\033[{n_drawn}A")
            n_drawn = 0

    def _draw():
        nonlocal n_drawn
        for seg_id, m in sorted(active.items()):
            col = _VIX_COLOR.get(m.get("vix_cat", ""), _RESET)
            de = "  [DE]" if m.get("de_triggered") else ""
            rmse = (
                f"{m['rmse_iv']*100:.2f}pp"
                if m.get("rmse_iv") is not None
                else "  ---  "
            )
            vcat = m.get("vix_cat", "?")[:6]
            sys.stdout.write(
                f"  {col}[seg{seg_id+1:02d}/{n_segs}|{vcat:6s}]{_RESET} "
                f"{_bar(m['day_i'] + 1, m['n_days'])} "
                f"{m['day_i']+1:2d}/{m['n_days']:2d}d  "
                f"{str(m.get('date', ''))[:10]}  {rmse}{de}\n"
            )
        n_drawn = len(active)
        sys.stdout.flush()

    while not (stop_event.is_set() and q.empty()):
        try:
            msg = q.get(timeout=0.1)
        except Exception:
            continue

        seg_id = msg["seg_id"]
        _erase()

        if msg.get("type") == "done":
            col = _VIX_COLOR.get(msg.get("vix_cat", ""), _RESET)
            vcat = msg.get("vix_cat", "?")[:6]
            mean_rmse = msg.get("mean_rmse_iv", 0.0) * 100
            print(
                f"  {_GREEN}✓{_RESET} seg{seg_id+1:02d}/{n_segs}"
                f"  {msg['n_days']:2d}d"
                f"  {msg['date_start']}→{msg['date_end']}"
                f"  {col}{vcat:6s}{_RESET}"
                f"  avg={mean_rmse:.2f}pp"
            )
            active.pop(seg_id, None)
        else:
            active[seg_id] = msg

        _draw()


def _calibrate_segment(packed):
    """
    Calibrate one VIX-stable segment sequentially.
    Returns list of result dicts.
    """
    seg_id, n_segs, calibrator_cls, sub_dict, IV = packed

    calibrator = calibrator_cls()
    results = []
    x0 = None
    dates = sorted(sub_dict.keys())
    n = len(dates)
    rmse_ivs = []

    for i, date in enumerate(dates):
        surface = sub_dict[date]
        force_de = i == 0

        groups, market_prices, sigma_mkt, weights = calibrator._surface_data(surface)
        opt_args = (groups, market_prices, sigma_mkt, weights, IV)

        if _PROGRESS_QUEUE is not None:
            _PROGRESS_QUEUE.put(
                {
                    "type": "day",
                    "seg_id": seg_id,
                    "n_segs": n_segs,
                    "day_i": i,
                    "n_days": n,
                    "date": str(date.date()),
                    "rmse_iv": None,
                    "de_triggered": force_de,
                    "vix_cat": getattr(surface, "vix_cat", "?"),
                }
            )

        if hasattr(calibrator, "set_date"):
            calibrator.set_date(date)

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x0, rmse, de_info = calibrator.calibrate_day(
                opt_args, x0, force_de=force_de
            )
        wall_sec = time.perf_counter() - t0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            iv_args = (groups, market_prices, sigma_mkt, weights, True)
            rmse_iv = calibrator.objective(x0, *iv_args)
            rmse_price = (
                calibrator.objective(
                    x0, groups, market_prices, sigma_mkt, weights, False
                )
                if IV
                else rmse
            )

        results.append(
            store_calibration_result(
                date=date,
                params=calibrator.param_dict(x0),
                rmse_price=rmse_price,
                rmse_iv=rmse_iv,
                model_name=calibrator.model_name(),
                de_triggered=de_info["de_triggered"],
                de_reason=de_info["de_reason"],
                warm_rmse=de_info["warm_rmse"],
                wall_sec=wall_sec,
            )
        )
        rmse_ivs.append(rmse_iv)

        if _PROGRESS_QUEUE is not None:
            _PROGRESS_QUEUE.put(
                {
                    "type": "day",
                    "seg_id": seg_id,
                    "n_segs": n_segs,
                    "day_i": i,
                    "n_days": n,
                    "date": str(date.date()),
                    "rmse_iv": rmse_iv,
                    "de_triggered": de_info["de_triggered"],
                    "vix_cat": getattr(surface, "vix_cat", "?"),
                }
            )

    if _PROGRESS_QUEUE is not None:
        _PROGRESS_QUEUE.put(
            {
                "type": "done",
                "seg_id": seg_id,
                "n_segs": n_segs,
                "n_days": n,
                "date_start": str(dates[0].date()),
                "date_end": str(dates[-1].date()),
                "vix_cat": getattr(sub_dict[dates[0]], "vix_cat", "?"),
                "mean_rmse_iv": float(np.mean(rmse_ivs)),
            }
        )

    return results


def calibrate_parallel(
    calibrator_cls, surface_dict, IV=True, n_workers=None, sort_largest_first=False
):
    """
    Calibrate all days in surface_dict using parallel VIX-segment workers.

    Returns a sorted DataFrame of calibration results.
    """
    segments = identify_segments(surface_dict)
    n_segs = len(segments)

    if n_workers is None:
        n_workers = max(1, os.cpu_count())  # use all available cores
    n_workers = min(n_workers, n_segs)

    print(f"  {n_segs} VIX segments → {n_workers} workers")

    packed_args = [
        (seg_id, n_segs, calibrator_cls, {d: surface_dict[d] for d in seg}, IV)
        for seg_id, seg in enumerate(segments)
    ]
    if sort_largest_first:
        packed_args = sorted(packed_args, key=lambda a: len(a[3]), reverse=True)

    progress_q = multiprocessing.Queue()
    stop_event = threading.Event()
    display_thr = threading.Thread(
        target=_live_display,
        args=(progress_q, n_segs, stop_event),
        daemon=True,
    )
    display_thr.start()

    all_results = []
    t0 = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_worker_init,
        initargs=(progress_q,),
    ) as pool:
        futures = {
            pool.submit(_calibrate_segment, args): args[0] for args in packed_args
        }
        for fut in as_completed(futures):
            all_results.extend(fut.result())

    stop_event.set()
    display_thr.join(timeout=3.0)

    elapsed = time.perf_counter() - t0
    print(
        f"  Parallel calibration complete: {len(all_results)} days in {elapsed/60:.1f} min"
    )

    df = pd.DataFrame(all_results)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


WINDOW_DTE = {"D1": 1, "SW": 7, "MW": 30, "LW": 90}


def _get_loaders():
    return {
        1: load_surfaces_dte1,
        7: load_surfaces_dte7,
        30: load_surfaces_dte30,
        90: load_surfaces_dte90,
    }


def _get_calibrator_cls(model_name):
    if model_name == "heston":
        return HestonCalibrator
    if model_name == "merton":
        return MertonCalibrator
    if model_name == "bates":
        return BatesCalibrator
    raise ValueError(f"Unknown model: {model_name}")


def _calibrate_essvi_chunk(packed):

    chunk_dates, surfaces, corbetta_by_date, a_bound, use_de_flag, rmse_threshold = (
        packed
    )

    warnings.filterwarnings("ignore", category=RuntimeWarning)

    all_rows = []
    prev_day_params = None

    for day_idx, date in enumerate(chunk_dates):
        surface = surfaces[date]
        t0 = time.perf_counter()
        model = MingoneESSVI(surface)

        def _build_seed(params, label="seed"):
            if params is None:
                return None
            theta_arr = np.array([_nearest_key(params, T)[0] for T in model.T])
            rho_arr = np.array([_nearest_key(params, T)[1] for T in model.T])
            psi_arr = np.array([_nearest_key(params, T)[2] for T in model.T])
            n_miss = int(np.sum(~np.isfinite(theta_arr)))
            if n_miss > 0:
                print(
                    f"[WARN] _build_seed({label}) {date}: {n_miss}/{len(model.T)} T_v slices "
                    f"had no matching warm-start key (gap > 1e-10) — warm-start disabled.",
                    file=sys.stderr,
                )
                return None
            return (theta_arr, rho_arr, psi_arr)

        corbetta_seed = _build_seed(corbetta_by_date.get(date), label="corbetta")
        prev_day_seed = _build_seed(prev_day_params, label="prev_day")

        run_de = use_de_flag or (day_idx == 0)
        if corbetta_seed is not None:
            rho_c, psi_c = corbetta_seed[1], corbetta_seed[2]
            if np.any(np.abs(rho_c) > 0.95 * ESSVI_BOUNDS_RHO[1]) or np.any(
                psi_c <= CORBETTA_PSI_MIN * 10
            ):
                run_de = True

        theta, rho, psi, rmse, _c = model.calibration(
            a_bound=a_bound,
            use_de=run_de,
            corbetta_seed=corbetta_seed,
            prev_day_seed=prev_day_seed,
            rmse_de_threshold=rmse_threshold,
        )
        wall_sec = time.perf_counter() - t0

        prev_day_params = {
            float(T): (float(theta[i]), float(rho[i]), float(psi[i]))
            for i, T in enumerate(model.T)
        }

        rows = [
            {
                "date": date,
                "T_v": float(T),
                "theta": float(theta[i]),
                "rho": float(rho[i]),
                "psi": float(psi[i]),
                "rmse_iv": rmse,
                "wall_sec": wall_sec,
            }
            for i, T in enumerate(model.T)
        ]
        all_rows.extend(rows)

        if _PROGRESS_QUEUE is not None:
            _PROGRESS_QUEUE.put(
                {
                    "date": date,
                    "rmse_iv": rmse,
                    "vix_cat": getattr(surface, "vix_cat", "normal"),
                }
            )

    return all_rows


def _run_svi(surface_dict, out_path, n_workers):
    print(f"  {len(surface_dict)} days  (SVI uses its own internal parallelism)")
    t0 = time.perf_counter()
    results = svi_calibrate(surface_dict)
    elapsed = time.perf_counter() - t0

    df = pd.DataFrame(results)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "T_v"]).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"  Done in {elapsed/60:.1f} min  →  {out_path}  ({len(df)} rows)")


def _calibrate_corbetta_day(packed):
    """calibrate one day with Corbetta eSSVI. Returns list of per-maturity dicts."""
    date, surface = packed

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.perf_counter()
    model = CorbettaESSVI(surface)
    theta_atm, rho, psi, interp_mask = model.calibrate()
    wall_sec = time.perf_counter() - t0

    rows = []
    for i, T in enumerate(model.T):
        mask = model.raw_T == T
        model_iv = essvi_sigma(
            model.raw_T[mask], model.k[mask], theta_atm[i], rho[i], psi[i]
        )
        rmse = float(iv_rmse(model_iv, model.mkt_iv[mask], model.weights[mask]))
        rows.append(
            {
                "date": date,
                "T_v": T,
                "theta": theta_atm[i],
                "rho": rho[i],
                "psi": psi[i],
                "rmse_iv": rmse,
                "interpolated": bool(interp_mask[i]),
                "wall_sec": wall_sec,
            }
        )
    return rows


def _run_days_parallel(worker_fn, packed, surface_dict, out_path, n_workers):
    """
    Run worker_fn on each packed element in parallel, one element per day.
    worker_fn(packed_element) must return a list of row dicts, each with
    keys 'date', 'rmse_iv', and optionally 'vix_cat'.
    """
    n_days = len(packed)
    if n_workers is None:
        n_workers = max(1, os.cpu_count())
    n_workers = min(n_workers, n_days)
    print(f"  {n_days} days  ->  {n_workers} workers")

    all_rows = []
    t0 = time.perf_counter()
    progress_q = multiprocessing.Queue()
    stop_event = threading.Event()

    def _display(q, n_total, stop_ev):
        done = 0
        while not (stop_ev.is_set() and q.empty()):
            try:
                msg = q.get(timeout=0.1)
            except Exception:
                continue
            done += 1
            elapsed = time.perf_counter() - t0
            eta = (elapsed / done) * (n_total - done) if done else 0
            eta_m, eta_s = divmod(int(eta), 60)
            col = _VIX_COLOR.get(msg.get("vix_cat", ""), _RESET)
            rmse_str = (
                f"{msg['rmse_iv']*100:.2f}pp"
                if msg.get("rmse_iv") is not None
                else "---"
            )
            print(
                f"  {_GREEN}✓{_RESET} {done:4d}/{n_total}"
                f"  {col}{str(msg.get('date', ''))[:10]}{_RESET}"
                f"  {rmse_str}"
                f"  ETA {eta_m}m{eta_s:02d}s"
            )

    display_thr = threading.Thread(
        target=_display, args=(progress_q, n_days, stop_event), daemon=True
    )
    display_thr.start()

    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_worker_init, initargs=(None,)
    ) as pool:
        futures = {pool.submit(worker_fn, p): p[0] for p in packed}
        for fut in as_completed(futures):
            rows = fut.result()
            all_rows.extend(rows)
            if rows:
                progress_q.put(
                    {
                        "date": rows[0]["date"],
                        "rmse_iv": rows[0]["rmse_iv"],
                        "vix_cat": getattr(
                            surface_dict.get(rows[0]["date"]), "vix_cat", "normal"
                        ),
                    }
                )

    stop_event.set()
    display_thr.join(timeout=3.0)

    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "T_v"]).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"\n  Done in {elapsed/60:.1f} min  ->  {out_path}  ({len(df)} rows)")


def _run_corbetta(surface_dict, out_path, n_workers):
    dates = sorted(surface_dict.keys())
    packed = [(d, surface_dict[d]) for d in dates]
    _run_days_parallel(
        _calibrate_corbetta_day, packed, surface_dict, out_path, n_workers
    )


def _run_essvi(
    surface_dict, out_path, a_bound, n_workers, use_de=False, rmse_threshold=None
):
    def _load_params(path):
        if not os.path.exists(path):
            return {}
        df = pd.read_csv(path, parse_dates=["date"])
        by_date = {}
        for date, grp in df.groupby("date"):
            by_date[date] = {
                float(row["T_v"]): (
                    float(row["theta"]),
                    float(row["rho"]),
                    float(row["psi"]),
                )
                for _, row in grp.iterrows()
            }
        return by_date

    corbetta_path = "data/calibration/corbetta/full.csv"
    corbetta_by_date = _load_params(corbetta_path)
    if corbetta_by_date:
        print(f"  Corbetta warm-start: {len(corbetta_by_date)} days")
    else:
        print(f"  No corbetta warm-start found at {corbetta_path} — grid init only")

    dates = sorted(surface_dict.keys())
    n_w = min(n_workers or os.cpu_count() or 1, len(dates))

    base_sz = len(dates) // n_w
    extra = len(dates) % n_w
    chunks, start = [], 0
    for i in range(n_w):
        end = start + base_sz + (1 if i < extra else 0)
        chunks.append(dates[start:end])
        start = end

    print(
        f"  {len(dates)} days → {n_w} chunks (~{base_sz}–{base_sz + 1} days each)"
        f"  |  first day of each chunk uses DE to bootstrap"
    )

    packed = [
        (
            chunk,
            {d: surface_dict[d] for d in chunk},
            corbetta_by_date,
            a_bound,
            use_de,
            rmse_threshold,
        )
        for chunk in chunks
    ]

    progress_q = multiprocessing.Queue()
    stop_event = threading.Event()
    t0 = time.perf_counter()
    n_days = len(dates)

    def _display(q, n_total, stop_ev):
        done = 0
        while not (stop_ev.is_set() and q.empty()):
            try:
                msg = q.get(timeout=0.1)
            except Exception:
                continue
            done += 1
            elapsed = time.perf_counter() - t0
            eta = (elapsed / done) * (n_total - done) if done else 0
            eta_m, eta_s = divmod(int(eta), 60)
            col = _VIX_COLOR.get(msg.get("vix_cat", ""), _RESET)
            rmse_str = (
                f"{msg['rmse_iv']*100:.2f}pp"
                if msg.get("rmse_iv") is not None
                else "---"
            )
            print(
                f"  {_GREEN}✓{_RESET} {done:4d}/{n_total}"
                f"  {col}{str(msg.get('date', ''))[:10]}{_RESET}"
                f"  {rmse_str}"
                f"  ETA {eta_m}m{eta_s:02d}s"
            )

    display_thr = threading.Thread(
        target=_display, args=(progress_q, n_days, stop_event), daemon=True
    )
    display_thr.start()

    all_rows = []
    with ProcessPoolExecutor(
        max_workers=n_w, initializer=_worker_init, initargs=(progress_q,)
    ) as pool:
        futures = [pool.submit(_calibrate_essvi_chunk, p) for p in packed]
        for fut in as_completed(futures):
            all_rows.extend(fut.result())

    stop_event.set()
    display_thr.join(timeout=3.0)

    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "T_v"]).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"\n  Done in {elapsed/60:.1f} min  →  {out_path}  ({len(df)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallel calibration runner.")
    parser.add_argument(
        "--model",
        required=True,
        choices=["heston", "merton", "bates", "svi", "essvi", "corbetta"],
    )
    parser.add_argument(
        "--window",
        nargs="+",
        choices=["D1", "SW", "MW", "LW"],
        help="One or more windows (D1=dte1 single smile, A=dte7, B=dte30, C=dte90)",
    )
    parser.add_argument("--all", action="store_true", help="Run all three windows")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Max parallel workers (default: all logical cores)",
    )
    parser.add_argument(
        "--no-iv", action="store_true", help="Minimize price RMSE instead of IV RMSE"
    )
    parser.add_argument(
        "--de", action="store_true", help="Seed L-BFGS-B with a DE run (eSSVI only)"
    )
    args = parser.parse_args()

    if args.model == "corbetta":
        out_path = "data/calibration/corbetta/full.csv"
        os.makedirs("data/calibration/corbetta", exist_ok=True)
        print(f"\n{'='*65}")
        print(f"Corbetta calibration — full term structure")
        print(f"{'='*65}")
        print(f"  Loading full surface...")
        t_load = time.perf_counter()
        surface_dict = load_surfaces()
        print(f"  Loaded {len(surface_dict)} days in {time.perf_counter()-t_load:.1f}s")
        _run_corbetta(surface_dict, out_path, args.workers)
        sys.exit(0)

    windows = []
    if args.all:
        windows = ["SW", "MW", "LW"]
    elif args.window:
        windows = args.window
    else:
        parser.error("Specify --window SW MW LW or --all")

    loaders = _get_loaders()
    IV = not args.no_iv

    os.makedirs(f"data/calibration/{args.model}", exist_ok=True)

    for label in windows:
        dte = WINDOW_DTE[label]
        out_path = f"data/calibration/{args.model}/dte{dte}.csv"

        print(f"\n{'='*65}")
        print(f"{args.model.capitalize()} calibration — Window {label} (DTE <= {dte})")

        if args.model in ("svi", "essvi"):
            print(f"{'='*65}")
            print(f"  Loading surface pickle for dte<={dte}...")
            t_load = time.perf_counter()
            surface_dict = loaders[dte]()
            print(
                f"  Loaded {len(surface_dict)} days in {time.perf_counter()-t_load:.1f}s"
            )

            if args.model == "svi":
                _run_svi(surface_dict, out_path, args.workers)
            else:
                a_bound = ESSVI_BOUNDS_A_BY_DTE[dte]
                rmse_thr = ESSVI_DE_RMSE_THRESHOLD.get(dte)
                print(
                    f"  a_bound={a_bound}  max_iter={ESSVI_OPTI_MAX_ITER}  tol={ESSVI_OPTI_TOL}"
                    f"  de={args.de}  rmse_de_threshold={rmse_thr}"
                )
                _run_essvi(
                    surface_dict,
                    out_path,
                    a_bound,
                    args.workers,
                    use_de=args.de,
                    rmse_threshold=rmse_thr,
                )

            del surface_dict
            continue

        base_calibrator_cls = _get_calibrator_cls(args.model)

        if args.model == "bates":
            print(f"  IV={IV}  N_full={BATES_N_SUM}  N_de={BATES_N_DE}  L={BATES_L}")

            heston_csv = f"data/calibration/heston/dte{dte}.csv"
            merton_csv = f"data/calibration/merton/dte{dte}.csv"
            heston_df = (
                pd.read_csv(heston_csv, parse_dates=["date"])
                if os.path.exists(heston_csv)
                else None
            )
            merton_df = (
                pd.read_csv(merton_csv, parse_dates=["date"])
                if os.path.exists(merton_csv)
                else None
            )
            if heston_df is not None:
                print(f"  Heston seed: {heston_csv} ({len(heston_df)} rows)")
            if merton_df is not None:
                print(f"  Merton seed: {merton_csv} ({len(merton_df)} rows)")
            calibrator_cls = functools.partial(
                base_calibrator_cls, heston_df=heston_df, merton_df=merton_df
            )
        else:

            print(f"  IV={IV}  N_full={HESTON_N_SUM}  N_de={HESTON_N_DE}  L={HESTON_L}")
            calibrator_cls = base_calibrator_cls
        print(f"{'='*65}")

        print(f"  Loading surface pickle for dte<={dte}...")
        t_load = time.perf_counter()
        surface_dict = loaders[dte]()
        print(f"  Loaded {len(surface_dict)} days in {time.perf_counter()-t_load:.1f}s")

        df = calibrate_parallel(
            calibrator_cls,
            surface_dict,
            IV=IV,
            n_workers=args.workers,
            sort_largest_first=(args.model == "bates"),
        )
        df.to_csv(out_path, index=False)
        print(f"  Saved → {out_path}  ({len(df)} rows)")

        del surface_dict

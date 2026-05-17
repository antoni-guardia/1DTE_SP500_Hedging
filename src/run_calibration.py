"""
Parallel calibration runner — splits at VIX regime breaks.

Within a VIX-stable segment, days are warm-started sequentially (path-dependent).
Between segments, the chain is independent (DE always fires on the first day of a
new regime), so segments run concurrently.

Usage (from project root):
    python -m src.run_calibration --model heston --window B
    python -m src.run_calibration --model heston --window A B C
    python -m src.run_calibration --model heston --all
    python -m src.run_calibration --model merton --all

Workers: defaults to all logical cores, overridable with --workers N.
"""

import argparse
import multiprocessing
import os
import sys
import threading
import time
import warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed


# ── module-level queue (injected into each worker by the pool initializer) ────

_PROGRESS_QUEUE = None


# ── worker initialiser ────────────────────────────────────────────────────────

def _worker_init(progress_q=None):
    global _PROGRESS_QUEUE
    _PROGRESS_QUEUE = progress_q
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    # Suppress worker stdout — all useful output goes through the progress queue
    if progress_q is not None:
        sys.stdout = open(os.devnull, "w")


# ── segment identification ────────────────────────────────────────────────────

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


# ── live display ──────────────────────────────────────────────────────────────

_VIX_COLOR = {"low": "\033[32m", "normal": "\033[36m", "high": "\033[33m"}
_RESET = "\033[0m"
_GREEN = "\033[32m"


def _bar(done, total, width=14):
    filled = round(width * done / max(total, 1))
    return "█" * filled + "░" * (width - filled)


def _live_display(q, n_segs, stop_event):
    """
    Background thread: reads the progress queue and renders a live status board.

    Completed segments print as static lines that scroll up normally.
    Active segments are shown as live bars below, updated in-place via ANSI codes.
    """
    active  = {}   # seg_id → last progress message
    n_drawn = 0    # live lines currently on screen

    def _erase():
        nonlocal n_drawn
        if n_drawn:
            sys.stdout.write(f"\033[{n_drawn}A")   # cursor up n_drawn lines
            for _ in range(n_drawn):
                sys.stdout.write("\033[2K\n")       # erase line, move down
            sys.stdout.write(f"\033[{n_drawn}A")   # back to top of live area
            n_drawn = 0

    def _draw():
        nonlocal n_drawn
        for seg_id, m in sorted(active.items()):
            col  = _VIX_COLOR.get(m.get("vix_cat", ""), _RESET)
            de   = "  [DE]" if m.get("de_triggered") else ""
            rmse = f"{m['rmse_iv']*100:.2f}pp" if m.get("rmse_iv") is not None else "  ---  "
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
            col  = _VIX_COLOR.get(msg.get("vix_cat", ""), _RESET)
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


# ── per-segment worker ────────────────────────────────────────────────────────

def _calibrate_segment(packed):
    """
    Calibrate one VIX-stable segment sequentially.

    packed = (seg_id, n_segs, calibrator_cls, sub_dict, IV)
    Returns list of result dicts.
    """
    seg_id, n_segs, calibrator_cls, sub_dict, IV = packed

    from src.utils.calibration_utils import store_calibration_result

    calibrator = calibrator_cls()
    results    = []
    x0         = None
    dates      = sorted(sub_dict.keys())
    n          = len(dates)
    rmse_ivs   = []

    for i, date in enumerate(dates):
        surface  = sub_dict[date]
        force_de = (i == 0)

        groups, market_prices, sigma_mkt, weights = calibrator._surface_data(surface)
        opt_args = (groups, market_prices, sigma_mkt, weights, IV)

        # announce day start immediately so the live bar appears before DE finishes
        if _PROGRESS_QUEUE is not None:
            _PROGRESS_QUEUE.put({
                "type":         "day",
                "seg_id":       seg_id,
                "n_segs":       n_segs,
                "day_i":        i,
                "n_days":       n,
                "date":         str(date.date()),
                "rmse_iv":      None,
                "de_triggered": force_de,
                "vix_cat":      getattr(surface, "vix_cat", "?"),
            })

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x0, rmse, de_info = calibrator.calibrate_day(opt_args, x0, force_de=force_de)
        wall_sec = time.perf_counter() - t0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            iv_args    = (groups, market_prices, sigma_mkt, weights, True)
            rmse_iv    = calibrator.objective(x0, *iv_args)
            rmse_price = (
                calibrator.objective(x0, groups, market_prices, sigma_mkt, weights, False)
                if IV else rmse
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
            _PROGRESS_QUEUE.put({
                "type":         "day",
                "seg_id":       seg_id,
                "n_segs":       n_segs,
                "day_i":        i,
                "n_days":       n,
                "date":         str(date.date()),
                "rmse_iv":      rmse_iv,
                "de_triggered": de_info["de_triggered"],
                "vix_cat":      getattr(surface, "vix_cat", "?"),
            })

    if _PROGRESS_QUEUE is not None:
        _PROGRESS_QUEUE.put({
            "type":         "done",
            "seg_id":       seg_id,
            "n_segs":       n_segs,
            "n_days":       n,
            "date_start":   str(dates[0].date()),
            "date_end":     str(dates[-1].date()),
            "vix_cat":      getattr(sub_dict[dates[0]], "vix_cat", "?"),
            "mean_rmse_iv": float(np.mean(rmse_ivs)),
        })

    return results


# ── parallel calibrate ────────────────────────────────────────────────────────

def calibrate_parallel(calibrator_cls, surface_dict, IV=True, n_workers=None):
    """
    Calibrate all days in surface_dict using parallel VIX-segment workers.

    Returns a sorted DataFrame of calibration results.
    """
    segments = identify_segments(surface_dict)
    n_segs   = len(segments)

    if n_workers is None:
        n_workers = max(1, os.cpu_count())   # use all available cores
    n_workers = min(n_workers, n_segs)

    print(f"  {n_segs} VIX segments → {n_workers} workers")

    packed_args = [
        (seg_id, n_segs, calibrator_cls, {d: surface_dict[d] for d in seg}, IV)
        for seg_id, seg in enumerate(segments)
    ]

    progress_q  = multiprocessing.Queue()
    stop_event  = threading.Event()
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
        futures = {pool.submit(_calibrate_segment, args): args[0] for args in packed_args}
        for fut in as_completed(futures):
            all_results.extend(fut.result())

    stop_event.set()
    display_thr.join(timeout=3.0)

    elapsed = time.perf_counter() - t0
    print(f"  Parallel calibration complete: {len(all_results)} days in {elapsed/60:.1f} min")

    df = pd.DataFrame(all_results)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ── main ──────────────────────────────────────────────────────────────────────

WINDOW_DTE = {"A": 7, "B": 30, "C": 90}


def _get_loaders():
    from src.utils.market_data import (
        load_surfaces_dte7,
        load_surfaces_dte30,
        load_surfaces_dte90,
    )
    return {7: load_surfaces_dte7, 30: load_surfaces_dte30, 90: load_surfaces_dte90}


def _get_calibrator_cls(model_name):
    if model_name == "heston":
        from src.stochastic_models.heston.calibration import HestonCalibrator
        return HestonCalibrator
    if model_name == "merton":
        from src.stochastic_models.merton.calibration import MertonCalibrator
        return MertonCalibrator
    raise ValueError(f"Unknown model: {model_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallel calibration runner.")
    parser.add_argument("--model",   required=True, choices=["heston", "merton"])
    parser.add_argument("--window",  nargs="+", choices=["A", "B", "C"],
                        help="One or more windows (A=dte7, B=dte30, C=dte90)")
    parser.add_argument("--all",     action="store_true", help="Run all three windows")
    parser.add_argument("--workers", type=int, default=None,
                        help="Max parallel workers (default: all logical cores)")
    parser.add_argument("--no-iv",   action="store_true",
                        help="Minimise price RMSE instead of IV RMSE")
    args = parser.parse_args()

    if args.model == "merton":
        print("NOTE: Merton uses a direct sum pricer (not COS). N change is Heston-only.")

    windows = []
    if args.all:
        windows = ["A", "B", "C"]
    elif args.window:
        windows = args.window
    else:
        parser.error("Specify --window A B C or --all")

    loaders        = _get_loaders()
    calibrator_cls = _get_calibrator_cls(args.model)
    IV             = not args.no_iv

    os.makedirs(f"data/calibration/{args.model}", exist_ok=True)

    for label in windows:
        dte      = WINDOW_DTE[label]
        out_path = f"data/calibration/{args.model}/dte{dte}.csv"

        print(f"\n{'='*65}")
        print(f"{args.model.capitalize()} calibration — Window {label} (DTE ≤ {dte})")
        from src.global_variables import HESTON_N_SUM, HESTON_L, HESTON_N_DE
        print(f"  IV={IV}  N_full={HESTON_N_SUM}  N_de={HESTON_N_DE}  L={HESTON_L}")
        print(f"{'='*65}")

        print(f"  Loading surface pickle for dte≤{dte}...")
        t_load = time.perf_counter()
        surface_dict = loaders[dte]()
        print(f"  Loaded {len(surface_dict)} days in {time.perf_counter()-t_load:.1f}s")

        df = calibrate_parallel(calibrator_cls, surface_dict, IV=IV, n_workers=args.workers)
        df.to_csv(out_path, index=False)
        print(f"  Saved → {out_path}  ({len(df)} rows)")

        del surface_dict

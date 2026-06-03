#!/usr/bin/env python3
"""
Pipeline: eSSVI Mignone LW calibration → fit_summary (all windows) → report → notify → shutdown.

Usage (from project root):
    python scripts/run_lw_pipeline.py

Phone notifications via ntfy.sh (no account needed):
    1. Install the ntfy app on your phone (https://ntfy.sh)
    2. Subscribe to the topic set in NTFY_TOPIC below
    3. Done — notifications arrive instantly

Passwordless shutdown:
    echo "$USER ALL=(ALL) NOPASSWD: /sbin/shutdown" | sudo tee /etc/sudoers.d/shutdown
"""

import contextlib
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime
from io import StringIO

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
NTFY_TOPIC  = "thesis-0dte-guerrer"   # subscribe to this in the ntfy app
NTFY_URL    = f"https://ntfy.sh/{NTFY_TOPIC}"

REPORT_PATH    = "results/essvi_lw_report.txt"
SHUTDOWN_DELAY = 20   # seconds before poweroff

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
sys.path.insert(0, _ROOT)


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def banner(title, width=65):
    bar = "=" * width
    return f"\n{bar}\n{title}\n{bar}\n"


def write(f, text):
    print(text, end="", flush=True)
    f.write(text)


# ---------------------------------------------------------------------------
# Step 1 — Calibration (LW)
# ---------------------------------------------------------------------------
def run_calibration(f):
    write(f, banner(f"STEP 1 — eSSVI Mignone LW (DTE≤90)   [{ts()}]"))

    venv_python = os.path.join(_ROOT, ".venv", "bin", "python")
    proc = subprocess.run(
        [venv_python, "-m", "src.run_calibration",
         "--model", "essvi", "--window", "LW"],
        text=True, capture_output=True,
    )

    write(f, proc.stdout or "")
    if proc.stderr:
        write(f, proc.stderr)

    if proc.returncode != 0:
        write(f, f"\n[ERROR] Calibration exited with code {proc.returncode}\n")
        return False

    write(f, f"\nCalibration finished OK   [{ts()}]\n")
    return True


# ---------------------------------------------------------------------------
# Step 2 — Fit summary (DTE = 7, 30, 90)
# ---------------------------------------------------------------------------
def run_fit_summary(f):
    write(f, banner(f"STEP 2 — Fit Summary (all windows)   [{ts()}]"))

    buf = StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            import pandas as pd
            from src.diagnostics.fit_summary import (
                _MODEL_CSV_PATH, _SEMI_MODELS, fit_summary,
            )
            from src.utils.market_data import load_surfaces

            models = ["bs", "merton", "heston", "bates", "essvi", "corbetta", "svi"]

            for dte in [7, 30, 90]:
                surfaces = load_surfaces(f"data/surfaces/surface_dict_dte{dte}.pkl")
                n_opts = sum(len(s.F) for s in surfaces.values())
                print(f"\n{'='*65}")
                print(f"DTE={dte}  days={len(surfaces)}  options={n_opts:,}")
                print(f"{'='*65}")

                all_dates = {}
                for model in models:
                    path = _MODEL_CSV_PATH.get(model, lambda _: "")(dte)
                    if path and os.path.exists(path):
                        all_dates[model] = set(
                            pd.to_datetime(pd.read_csv(path, usecols=["date"])["date"])
                        )
                    else:
                        all_dates[model] = set()

                stochastic = [m for m in ["bs", "merton", "heston", "bates"] if all_dates[m]]
                shared = (
                    set.intersection(*[all_dates[m] for m in stochastic])
                    if stochastic else set()
                )

                for model in models:
                    if not all_dates[model]:
                        print(f"\n  [{model}] skipped — no calibration file for dte={dte}")
                        continue
                    dates = shared & all_dates[model] if model in _SEMI_MODELS else shared
                    for dte1, label in [(False, "full"), (True, "1DTE")]:
                        try:
                            bucket, glob = fit_summary(
                                surfaces, model, dte, dte1=dte1, dates=dates
                            )
                        except RuntimeError as e:
                            print(f"\n  [{model}] {label}: {e}")
                            continue
                        n_days = glob["n_days"].iloc[0]
                        print(f"\nmodel={model}  dte={dte}  sample={label}  n_days={n_days}")
                        print(glob.to_string(index=False))
                        print(bucket.to_string(index=False))

                del surfaces

    except Exception as exc:
        import traceback
        buf.write(f"\n[ERROR] fit_summary: {exc}\n")
        buf.write(traceback.format_exc())

    write(f, buf.getvalue())
    write(f, f"\nFit summary finished   [{ts()}]\n")


# ---------------------------------------------------------------------------
# Step 3 — Phone notification via ntfy.sh
# ---------------------------------------------------------------------------
def notify(title, message):
    try:
        req = urllib.request.Request(
            NTFY_URL,
            data=message.encode(),
            headers={"Title": title, "Priority": "high", "Tags": "white_check_mark"},
        )
        urllib.request.urlopen(req, timeout=10)
        print(f"Notification sent → ntfy.sh/{NTFY_TOPIC}")
    except urllib.error.URLError as exc:
        print(f"[WARNING] ntfy notification failed: {exc}")


# ---------------------------------------------------------------------------
# Step 4 — Shutdown
# ---------------------------------------------------------------------------
def poweroff():
    print(f"\nAll done [{ts()}]. Shutting down in {SHUTDOWN_DELAY} s ...")
    time.sleep(SHUTDOWN_DELAY)
    for cmd in (["systemctl", "poweroff"], ["sudo", "shutdown", "-h", "now"]):
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode == 0:
            return
    print("[ERROR] Shutdown failed — power off manually.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    with open(REPORT_PATH, "w") as f:
        write(f, f"Pipeline started: {ts()}\n")
        ok = run_calibration(f)
        run_fit_summary(f)
        write(f, f"\nPipeline finished: {ts()}\n")

    print(f"\nReport saved → {REPORT_PATH}")

    status = "finished OK" if ok else "finished with errors"
    notify(
        title=f"thesis-0DTE eSSVI LW {status}",
        message=f"Calibration {status} at {ts()}. Report at {REPORT_PATH}.",
    )

    poweroff()
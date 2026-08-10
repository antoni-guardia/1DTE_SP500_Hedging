# 1DTE Thesis — Code

## Packadges Installation

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

1. **Data processing** (`src/data_preprocessing/`): merge raw sources, clean,
   summarize, build the surface dicts used everywhere downstream.
   ```
   python -m src.data_preprocessing.main_data
   ```

2. **Calibration** (`src/stochastic_models/`, `src/semi_parametric/`): fit
   Black-Scholes, Merton (JD), Heston (SV), Bates (SVJ), SVI and eSSVI
   (Corbetta / Mingone) to each day's surface, per calibration window
   (`dte1`/`dte7`/`dte30`/`dte90`). Writes `data/calibration/<model>/dte*.csv`.
   ```
   python -m src.run_calibration --model MODEL_NAME --window A|B|C|all
   ```

3. **Hedging engine** (`src/hedging/`): replays the calibrated models through
   delta and delta-gamma hedging strategies over the moneyness ladder and
   fixed portfolios, writing `data/hedging/{ladder,portfolio}_dte*.csv`.

4. **Diagnostics** (`src/diagnostics/fit_summary.py`, `src/semi_parametric/svi/diagnostics.py`):
   spread-weighted fit-quality summaries and SVI/eSSVI arbitrage diagnostics.
   Writes to `data/diagnostics/`.

5. **Results** (`src/results/`): read the calibration/hedging/diagnostics
   output and print the thesis result tables to the terminal — see below.

## src/results/

Print-only terminal reports, one file per `thesis/results/` subsection, plus
the appendix tables that belong with each. No LaTeX is generated here.

| File | Thesis section(s) |
|---|---|
| `model_fitting.py` | `results/model_fiting.tex` (`tab:fit_summary_all`, `tab:fit_summary_1DTE`) |
| `factorial_decomposition.py` | `results/factorial_decompostion.tex` (`tab:AH2_factorial`, `tab:AH2_factorial_windows`) |
| `horse_race.py` | `results/horse_race.tex` (`tab:H4_ladder`) + `appendix/results/significance_tests.tex` (`tab:pairwise_dm`, `tab:holm_pairwise_*`) |
| `conditional_performance.py` | `results/cond_perf.tex` (`tab:H4_dg_ladder`, `tab:H5_portfolio_pctiles`) + a supporting MAHE heatmap diagnostic |
| `diagnostics.py` | 1DTE moneyness-count distribution (data chapter) and the N-parameter convergence sweeps (Merton Poisson sum, Heston/Bates COS terms, eSSVI DE popsize) used to justify the truncation constants in `src/global_variables.py` |
| `_dm_test.py` | shared NW-HAC Diebold-Mariano helpers, used by `horse_race.py` and `conditional_performance.py` |
| `main_results.py` | runs every table above in thesis order |

Run everything:
```
python -m src.results.main_results
```
or any table individually, e.g.:
```
python -m src.results.horse_race
```
`diagnostics.py` is not wired into `main_results` (the N-convergence sweeps
recalibrate/reprice and are slow) — run it directly:
```
python -m src.results.diagnostics
```

## Tests

```
pytest
```
`pytest.ini` points `testpaths` at `tests/`, mirroring `src/stochastic_models/`
and `src/semi_parametric/` structure per model.

## Layout

```
src/
  data_preprocessing/   merge, clean, summarize, build surface dicts
  stochastic_models/    Black-Scholes, Merton, Heston, Bates: pricers, characteristic
                         functions, COS pricing, calibration
  semi_parametric/      SVI, eSSVI (Corbetta, Mingone): fitting, diagnostics
  hedging/               delta/delta-gamma hedge engine, strategies, tables
  diagnostics/            fit_summary.py: spread-weighted fit-quality tables
  results/                terminal result reports
  utils/                  shared calibration/surface/market-data helpers
  run_calibration.py      CLI entry point for calibration
  global_variables.py     shared constants (COS/Poisson truncation N, DE settings, dates)
data/                     raw -> merged -> cleaned -> surfaces -> calibration -> hedging -> diagnostics
figures/                  source copies of figures embedded in the thesis
tests/                    pytest suite, mirrors src/ structure
```

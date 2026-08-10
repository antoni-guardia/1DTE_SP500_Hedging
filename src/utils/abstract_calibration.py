from abc import ABC, abstractmethod
import time
import warnings
import numpy as np
from scipy.optimize import minimize
from src.utils.calibration_utils import iv_rmse, store_calibration_result


class BaseModelCalibrator(ABC):
    """
    Abstract base class for option surface calibrators.

    Subclasses must implement:
        price_surface, price_surface_batch, param_dict and model_name.
    """

    def __init__(
        self,
        bounds,
        max_iter,
        tol,
        poor_fit_threshold,
        seed,
        de_max_iter=None,
        de_tol=None,
    ):
        self.bounds = bounds
        self.max_iter = max_iter
        self.de_max_iter = de_max_iter if de_max_iter is not None else max_iter
        self.tol = tol
        self.de_tol = de_tol if de_tol is not None else tol
        self.poor_fit_threshold = poor_fit_threshold
        self.seed = seed
        self._current_date = None

    def set_date(self, date):
        self._current_date = date

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def price_surface(self, params, groups, IV=True):
        """Return (n_options,) model prices (IV=False) or IVs (IV=True)."""
        pass

    @abstractmethod
    def price_surface_batch(self, params_batch, groups, IV=True):
        """Return (P, n_options) model prices (IV=False) or IVs (IV=True)."""
        pass

    @abstractmethod
    def param_dict(self, params):
        pass

    @abstractmethod
    def model_name(self):
        pass

    # ------------------------------------------------------------------
    # Surface data hook (override for model-specific filters)
    # ------------------------------------------------------------------

    def _surface_data(self, surface):
        """Return (groups, market_prices, sigma_mkt, weights) for calibration."""
        return (
            surface.groups,
            surface.market_prices,
            surface.sigma_mkt,
            surface.weights,
        )

    # ------------------------------------------------------------------
    # Objective functions
    # ------------------------------------------------------------------

    def objective(self, params, groups, market_prices, market_iv, weights, IV=True):
        """
        Computes the objective function of the options

        Parameters
        ----------
        params: np.ndarray
            Model parameter vector
        groups : list[SurfaceGroup]
            Expiry * option-type slices for the day's surface.
        market_prices: np.ndarray
            Observed mid prices.
        market_iv: np.ndarray
            BS computed IV.
        weights: np.ndarray
            Observation weight.
        IV: bool
            If True RMSE computed using IV, else computed using prices.
        """
        try:
            if IV:
                model_vals = self.price_surface(params, groups, IV=True)
                target = market_iv
            else:
                model_vals = self.price_surface(params, groups, IV=False)
                target = market_prices
        except (ValueError, FloatingPointError):
            return np.inf

        valid = np.isfinite(model_vals) & (model_vals >= 0)
        if not IV:
            valid &= target > 0
        if not valid.any():
            return np.inf
        w = weights[valid]
        w = w / w.sum()
        if IV:
            return iv_rmse(model_vals[valid], target[valid], w)
        diff = (model_vals[valid] - target[valid]) / target[valid]
        return float(np.sqrt(np.sum(w * diff**2)))

    def objective_batch(
        self, params_batch, groups, market_prices, market_iv, weights, IV=False
    ):
        """
        Computes the batched objective function of the options for all P candidates

        Parameters
        ----------
        params: np.ndarray
            Model parameter vector
        groups : list[SurfaceGroup]
            Expiry * option-type slices for the day's surface.
        market_prices: np.ndarray
            Observed mid prices.
        market_iv: np.ndarray
            BS computed IV.
        weights: np.ndarray
            Observation weight.
        IV: bool
            If True RMSE computed using IV, else computed using prices.
        """
        if IV:
            model_vals = self.price_surface_batch(params_batch, groups, IV=True)
            target = market_iv
        else:
            model_vals = self.price_surface_batch(params_batch, groups, IV=False)
            target = market_prices

        valid = np.isfinite(model_vals) & (model_vals >= 0)
        if not IV:
            valid &= target[None, :] > 0
            safe_target = np.where(target > 0, target, 1.0)
            diff = np.where(
                valid, (model_vals - target[None, :]) / safe_target[None, :], 0.0
            )
        else:
            diff = np.where(valid, model_vals - target[None, :], 0.0)
        w_masked = np.where(valid, weights[None, :], 0.0)
        w_sum = w_masked.sum(axis=1, keepdims=True)
        w_norm = np.where(w_sum > 0, w_masked / w_sum, 0.0)
        rmses = np.sqrt((w_norm * diff**2).sum(axis=1))
        rmses[~valid.any(axis=1)] = np.inf
        return rmses

    # ------------------------------------------------------------------
    # Custom batched DE
    # ------------------------------------------------------------------

    def _de_batch(self, args, x0=None, seeds=None, popsize_factor=8):
        """
        Differential evolution with full-population batched evaluation.

        Each generation evaluates all P candidates in a single
        price_surface_batch call instead of one-by-one.

        Parameters
        ----------
        args : tuple
            Passed to objective_batch.
        x0 : ndarray, optional
            Primary warm-start point, injected at pop[0].
        seeds : list[ndarray], optional
            Additional warm-start points, injected at pop[1], pop[2], … in
            order (up to P-1 extras). Useful for multi-model seeds.
        popsize_factor : int, optional
            Population size = popsize_factor * n_params. Default 8.
        """
        n_params = len(self.bounds)
        P = popsize_factor * n_params
        lbs = np.array([b[0] for b in self.bounds])
        ubs = np.array([b[1] for b in self.bounds])

        rng = np.random.default_rng(self.seed)
        pop = rng.uniform(lbs, ubs, size=(P, n_params))
        all_seeds = []
        if x0 is not None:
            all_seeds.append(x0)
        if seeds:
            all_seeds.extend(seeds)
        for i, s in enumerate(all_seeds[:P]):
            pop[i] = np.clip(s, lbs, ubs)

        warn_count = 0

        with warnings.catch_warnings(record=True) as _w:
            warnings.simplefilter("always")
            fitness = self.objective_batch(pop, *args)
        warn_count += len(_w)

        F_mut = 0.8
        CR = 0.9

        for gen in range(self.de_max_iter):
            a = rng.integers(P, size=P)
            b = rng.integers(P, size=P)
            c = rng.integers(P, size=P)

            mutant = np.clip(pop[a] + F_mut * (pop[b] - pop[c]), lbs, ubs)

            cross_mask = rng.random((P, n_params)) < CR
            cross_mask[np.arange(P), rng.integers(n_params, size=P)] = True
            trial = np.where(cross_mask, mutant, pop)

            with warnings.catch_warnings(record=True) as _w:
                warnings.simplefilter("always")
                trial_fitness = self.objective_batch(trial, *args)
            warn_count += len(_w)

            improved = trial_fitness < fitness
            pop[improved] = trial[improved]
            fitness[improved] = trial_fitness[improved]

            best_f, std_f = fitness.min(), fitness.std()
            print(
                f"  DE gen {gen + 1:3d}/{self.de_max_iter} -- best={best_f:.5f}  std={std_f:.2e}  warns={warn_count}",
                end="\r",
                flush=True,
            )
            if std_f <= self.de_tol * (abs(fitness.mean()) + 1e-12):
                break

        print(flush=True)
        best = np.argmin(fitness)
        return pop[best], float(fitness[best])

    # ------------------------------------------------------------------
    # Day-level calibration
    # ------------------------------------------------------------------

    def calibrate_day(self, args, x0, force_de=False, force_de_reason=None):
        """
        Calibrate for a single day.

        Runs L-BFGS-B from x0 first (warm start), falls back to the batched
        DE if x0 is None or the local fit exceeds poor_fit_threshold, or
        force_de is True.

        Parameters
        ----------
        force_de_reason : str, optional
            If force_de is True and this is provided, it overrides the default
            "vix_regime" label in de_info["de_reason"].

        Returns
        -------
        params : np.ndarray
        rmse : float
        de_info : dict
            de_triggered (bool), de_reason (str), warm_rmse (float)
        """
        de_triggered = False
        de_reason = "warm_start"
        warm_rmse = float("nan")
        rmse = np.inf

        if x0 is not None and not force_de:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = minimize(
                    self.objective,
                    x0,
                    args=args,
                    method="L-BFGS-B",
                    bounds=self.bounds,
                    options={"maxiter": self.max_iter, "ftol": self.tol},
                )
            warm_rmse = float(res.fun)
            rmse = warm_rmse
            x0 = res.x

        if force_de or x0 is None or rmse > self.poor_fit_threshold:
            de_triggered = True
            if x0 is None:
                de_reason = "cold_start"
            elif force_de:
                de_reason = force_de_reason or "vix_regime"
            else:
                de_reason = "poor_fit"
            de_x, de_rmse = self._de_batch(args, x0=x0)
            if x0 is None or de_rmse < rmse:
                x0, rmse = de_x, de_rmse

            # L-BFGS-B polish at full N (n_sum already restored by _de_batch)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = minimize(
                    self.objective,
                    x0,
                    args=args,
                    method="L-BFGS-B",
                    bounds=self.bounds,
                    options={"maxiter": self.max_iter, "ftol": self.tol},
                )
            if res.fun < rmse:
                x0, rmse = res.x, float(res.fun)

        de_info = {
            "de_triggered": de_triggered,
            "de_reason": de_reason,
            "warm_rmse": warm_rmse,
        }
        return x0, rmse, de_info

    # ------------------------------------------------------------------
    # Full dataset calibration
    # ------------------------------------------------------------------

    def calibrate(self, surface_dict, IV=True):
        """
        Calibrate day-by-day over the full surface dictionary.

        Parameters
        ----------
        surface_dict : dict[date, Surface]
        IV : bool, optional
            If True, minimize IV RMSE.
            If False, minimize relative price RMSE (vega weighted).
        """
        results = []
        x0 = None
        prev_vix_cat = None

        dates = sorted(surface_dict.keys())
        n_total = len(dates)
        t_start = time.perf_counter()

        for i, date in enumerate(dates):
            surface = surface_dict[date]
            vix_cat = getattr(surface, "vix_cat", None)
            force_de = prev_vix_cat is not None and vix_cat != prev_vix_cat
            prev_vix_cat = vix_cat

            groups, market_prices, sigma_mkt, weights = self._surface_data(surface)
            args = (groups, market_prices, sigma_mkt, weights, IV)
            t_day = time.perf_counter()
            x0, rmse, de_info = self.calibrate_day(args, x0, force_de=force_de)
            wall_sec = time.perf_counter() - t_day

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                iv_args = (groups, market_prices, sigma_mkt, weights, True)
                rmse_iv = self.objective(x0, *iv_args)
                if IV:
                    rmse_price = self.objective(
                        x0, groups, market_prices, sigma_mkt, weights, False
                    )
                else:
                    rmse_price = rmse

            results.append(
                store_calibration_result(
                    date=date,
                    params=self.param_dict(x0),
                    rmse_price=rmse_price,
                    rmse_iv=rmse_iv,
                    model_name=self.model_name(),
                    de_triggered=de_info["de_triggered"],
                    de_reason=de_info["de_reason"],
                    warm_rmse=de_info["warm_rmse"],
                    wall_sec=wall_sec,
                )
            )

            n_done = i + 1
            pct = 100.0 * n_done / n_total
            elapsed = time.perf_counter() - t_start
            eta = (elapsed / n_done) * (n_total - n_done)
            eta_min, eta_sec = divmod(int(eta), 60)
            regime_flag = "  [VIX regime change -> DE]" if force_de else ""
            print(
                f"[{self.model_name()}] {n_done}/{n_total} ({pct:.1f}%) -- "
                f"rmse_price={rmse_price:.4f}  rmse_iv={rmse_iv:.4f} -- ETA {eta_min}m{eta_sec:02d}s"
                + regime_flag,
                flush=True,
            )

        return results

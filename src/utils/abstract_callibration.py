from abc import ABC, abstractmethod
import time
import numpy as np
from scipy.optimize import minimize
from src.utils.calibration_utils import iv_rmse, store_calibration_result


class BaseModelCalibrator(ABC):
    """
    Abstract base class for option surface calibrators.

    Subclasses must implement price_surface, price_surface_batch, param_dict,
    and model_name.
    """

    def __init__(self, bounds, max_iter, tol, poor_fit_threshold, seed):
        self.bounds = bounds
        self.max_iter = max_iter
        self.tol = tol
        self.poor_fit_threshold = poor_fit_threshold
        self.seed = seed

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def price_surface(self, params, groups, IV=False):
        """Return (n_options,) model prices (IV=False) or IVs (IV=True)."""
        pass

    @abstractmethod
    def price_surface_batch(self, params_batch, groups, IV=False):
        """Return (P, n_options) model prices (IV=False) or IVs (IV=True)."""
        pass

    @abstractmethod
    def param_dict(self, params):
        pass

    @abstractmethod
    def model_name(self):
        pass

    # ------------------------------------------------------------------
    # Objective functions
    # ------------------------------------------------------------------

    def objective(self, params, groups, market_prices, market_iv, weights, IV=False):
        if IV:
            model_vals = self.price_surface(params, groups, IV=True)
            target = market_iv
        else:
            model_vals = self.price_surface(params, groups, IV=False)
            target = market_prices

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
        Vectorised RMSE for all P candidates at once.

        Returns (P,) array of RMSE values.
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

    def _de_batch(self, args, x0=None):
        """
        Differential evolution with full-population batched evaluation.

        Each generation evaluates all P candidates in a single
        price_surface_batch call instead of one-by-one.
        """
        n_params = len(self.bounds)
        P = 8 * n_params
        lbs = np.array([b[0] for b in self.bounds])
        ubs = np.array([b[1] for b in self.bounds])

        rng = np.random.default_rng(self.seed)
        pop = rng.uniform(lbs, ubs, size=(P, n_params))
        if x0 is not None:
            pop[0] = np.clip(x0, lbs, ubs)

        fitness = self.objective_batch(pop, *args)

        F_mut = 0.8
        CR = 0.9

        for gen in range(self.max_iter):
            a = rng.integers(P, size=P)
            b = rng.integers(P, size=P)
            c = rng.integers(P, size=P)

            mutant = np.clip(pop[a] + F_mut * (pop[b] - pop[c]), lbs, ubs)

            cross_mask = rng.random((P, n_params)) < CR
            cross_mask[np.arange(P), rng.integers(n_params, size=P)] = True
            trial = np.where(cross_mask, mutant, pop)

            trial_fitness = self.objective_batch(trial, *args)
            improved = trial_fitness < fitness
            pop[improved] = trial[improved]
            fitness[improved] = trial_fitness[improved]

            best_f, std_f = fitness.min(), fitness.std()
            print(
                f"  DE gen {gen + 1:3d}/{self.max_iter} — best={best_f:.5f}  std={std_f:.2e}",
                end="\r",
                flush=True,
            )
            if std_f <= self.tol * (abs(fitness.mean()) + 1e-12):
                break

        print(flush=True)
        best = np.argmin(fitness)
        return pop[best], float(fitness[best])

    # ------------------------------------------------------------------
    # Day-level calibration
    # ------------------------------------------------------------------

    def calibrate_day(self, args, x0):
        """
        Calibrate for a single day.

        Runs L-BFGS-B from x0 first (warm start); falls back to the batched
        DE if x0 is None or the local fit exceeds poor_fit_threshold.
        """
        rmse = np.inf

        if x0 is not None:
            res = minimize(
                self.objective,
                x0,
                args=args,
                method="L-BFGS-B",
                bounds=self.bounds,
                options={"maxiter": self.max_iter, "ftol": self.tol},
            )
            rmse = res.fun
            x0 = res.x

        if x0 is None or rmse > self.poor_fit_threshold:
            de_x, de_rmse = self._de_batch(args, x0=x0)
            if x0 is None or de_rmse < rmse:
                x0, rmse = de_x, de_rmse

        return x0, rmse

    # ------------------------------------------------------------------
    # Full dataset calibration
    # ------------------------------------------------------------------

    def calibrate(self, surface_dict, IV=False):
        """
        Calibrate day-by-day over the full surface dictionary.

        Parameters
        ----------
        surface_dict : dict[date, Surface]
        IV : bool, optional
            If True, minimise IV RMSE (slower, requires IV inversion per evaluation).
            If False (default), minimise relative price RMSE weighted by vega.
        """
        results = []
        x0 = None
        dates = sorted(surface_dict.keys())
        n_total = len(dates)
        t_start = time.perf_counter()

        for i, date in enumerate(dates):
            surface = surface_dict[date]
            args = (
                surface.groups,
                surface.market_prices,
                surface.sigma_mkt,
                surface.weights,
                IV,
            )
            x0, rmse = self.calibrate_day(args, x0)

            iv_args = (
                surface.groups,
                surface.market_prices,
                surface.sigma_mkt,
                surface.weights,
                True,
            )
            rmse_iv = self.objective(x0, *iv_args)
            if IV:
                price_args = (
                    surface.groups,
                    surface.market_prices,
                    surface.sigma_mkt,
                    surface.weights,
                    False,
                )
                rmse_price = self.objective(x0, *price_args)
            else:
                rmse_price = rmse

            results.append(
                store_calibration_result(
                    date=date,
                    params=self.param_dict(x0),
                    rmse_price=rmse_price,
                    rmse_iv=rmse_iv,
                    model_name=self.model_name(),
                )
            )

            n_done = i + 1
            pct = 100.0 * n_done / n_total
            elapsed = time.perf_counter() - t_start
            eta = (elapsed / n_done) * (n_total - n_done)
            eta_min, eta_sec = divmod(int(eta), 60)
            print(
                f"[{self.model_name()}] {n_done}/{n_total} ({pct:.1f}%) — "
                f"rmse_price={rmse_price:.4f}  rmse_iv={rmse_iv:.4f} — ETA {eta_min}m{eta_sec:02d}s",
                flush=True,
            )

        return results

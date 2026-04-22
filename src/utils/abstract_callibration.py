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
    def price_surface(self, params, groups):
        """Return (n_options,) IV array for a single parameter vector."""
        pass

    @abstractmethod
    def price_surface_batch(self, params_batch, groups):
        """
        Return (P, n_options) IV array for a population of P parameter vectors.

        Parameters
        ----------
        params_batch : (P, n_params) array
        groups : list of SurfaceGroup
        """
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

    def objective(self, params, groups, market_iv, weights):
        model_ivs = self.price_surface(params, groups)
        valid = ~np.isnan(model_ivs)
        if not valid.any():
            return np.inf
        w = weights[valid]
        w /= w.sum()
        return iv_rmse(model_ivs[valid], market_iv[valid], w)

    def objective_batch(self, params_batch, groups, market_iv, weights):
        """
        Vectorised RMSE for all P candidates at once.

        Returns (P,) array of RMSE values.
        """
        model_ivs = self.price_surface_batch(params_batch, groups)  # (P, n_options)

        valid = ~np.isnan(model_ivs)
        diff = model_ivs - market_iv[None, :]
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
            pop = np.where(improved[:, None], trial, pop)
            fitness = np.where(improved, trial_fitness, fitness)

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

    def calibrate(self, surface_dict):
        """
        Calibrate day-by-day over the full surface dictionary.

        Parameters
        ----------
        surface_dict : dict[date, Surface]
        """
        results = []
        x0 = None
        dates = sorted(surface_dict.keys())
        n_total = len(dates)
        t_start = time.perf_counter()

        for i, date in enumerate(dates):
            surface = surface_dict[date]
            args = (surface.groups, surface.sigma_mkt, surface.weights)
            x0, rmse = self.calibrate_day(args, x0)

            results.append(
                store_calibration_result(
                    date=date,
                    params=self.param_dict(x0),
                    rmse=rmse,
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
                f"rmse={rmse:.4f} — ETA {eta_min}m{eta_sec:02d}s",
                flush=True,
            )

        return results

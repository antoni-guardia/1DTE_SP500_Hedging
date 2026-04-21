from abc import ABC, abstractmethod
import numpy as np
from scipy.optimize import differential_evolution, minimize
from src.utils.calibration_utils import iv_rmse, store_calibration_result
from src.utils.surface import Surface


class BaseModelCalibrator(ABC):
    """
    Abstract base class for option surface calibrators.

    Subclasses must implement price_surface, param_dict, and model_name.
    """

    def __init__(self, bounds, max_iter, tol, poor_fit_threshold, seed):
        """
        Parameters
        ----------
        bounds : sequence of (min, max) pairs
            Parameter bounds for the optimizer.
        max_iter : int
            Maximum number of optimizer iterations.
        tol : float
            Convergence tolerance for the optimizer.
        poor_fit_threshold : float
            RMSE threshold above which global search is triggered.
        seed : int
            Random seed for differential evolution.
        """
        self.bounds = bounds
        self.max_iter = max_iter
        self.tol = tol
        self.poor_fit_threshold = poor_fit_threshold
        self.seed = seed

    @abstractmethod
    def price_surface(self, params, surface):
        """
        Computes model IVs (or prices) for the full option surface.

        Parameters
        ----------
        params : array-like
            Model parameter vector.
        surface : Surface
            Precomputed surface.

        Returns
        -------
        np.ndarray
            Model implied volatilities aligned with dataset indices.
        """
        pass

    @abstractmethod
    def param_dict(self, params):
        """
        Maps parameter vector to a named dictionary.

        Parameters
        ----------
        params : array-like
            Model parameter vector.

        Returns
        -------
        dict
            Parameter names mapped to their values.
        """
        pass

    @abstractmethod
    def model_name(self):
        """
        Returns the model name string.

        Returns
        -------
        str
            Model name (e.g. "Merton", "Heston").
        """
        pass

    def objective(self, params, groups, market_iv, weights):
        """
        Computes weighted IV RMSE between model and market.

        Parameters
        ----------
        params : array-like
            Model parameter vector.
        groups : list of SurfaceGroup
            Precomputed surface groups.
        market_iv : np.ndarray
            Market implied volatilities.
        weights : np.ndarray
            Per-option weights (e.g. vega-based).

        Returns
        -------
        float
            Weighted RMSE, or np.inf if all model IVs are NaN.
        """
        model_ivs = self.price_surface(params, groups)

        valid = ~np.isnan(model_ivs)
        if not valid.any():
            return np.inf

        w_valid = weights[valid]
        w_valid /= w_valid.sum()

        return iv_rmse(model_ivs[valid], market_iv[valid], w_valid)

    def calibrate_day(self, args, x0):
        """
        Calibrates model parameters for a single trading day.

        Runs L-BFGS-B from x0 first; falls back to differential evolution
        if x0 is None or the local fit exceeds poor_fit_threshold.

        Parameters
        ----------
        args : tuple
            Arguments passed to objective: (groups, market_iv, weights).
        x0 : np.ndarray or None
            Initial parameter guess. None triggers global search directly.

        Returns
        -------
        x0 : np.ndarray
            Best-found parameter vector.
        rmse : float
            Corresponding objective value.
        """
        rmse = np.inf

        if x0 is not None:
            res_local = minimize(
                self.objective,
                x0,
                args=args,
                method="L-BFGS-B",
                bounds=self.bounds,
                options={"maxiter": self.max_iter, "ftol": self.tol},
            )
            rmse = res_local.fun
            x0 = res_local.x

        if x0 is None or rmse > self.poor_fit_threshold:
            res_global = differential_evolution(
                self.objective,
                bounds=self.bounds,
                args=args,
                maxiter=self.max_iter,
                tol=self.tol,
                seed=self.seed,
            )

            if x0 is None or res_global.fun < rmse:
                rmse = res_global.fun
                x0 = res_global.x

        return x0, rmse

    def calibrate(self, surface_dict):
        """
        Calibrates model parameters day-by-day over a dataset.

        Parameters
        ----------
        surface_dict : dict[Surface]
            dictionnary of dataset surfaces

        Returns
        -------
        list of dict
            One result dict per trading day with date, params, rmse, model_name.
        """

        results = []
        x0 = None

        for date in sorted(surface_dict.keys()):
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

        return results

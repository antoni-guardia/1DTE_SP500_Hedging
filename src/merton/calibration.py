import numpy as np
from src.utils.abstract_callibration import BaseModelCalibrator
from src.merton.pricer import jd_pricer_surface
from src.black_scholes.implied_volatility_inverter import iv_from_price
from src.global_variables import (
    N_SEED,
    POOR_FIT_THRESHOLD,
    MERTON_BOUNDS,
    MERTON_OPTI_MAX_ITER,
    MERTON_OPTI_TOL,
)


class MertonCalibrator(BaseModelCalibrator):
    """
    Calibrator for the Merton jump-diffusion model.

    Fits four parameters: sigma (diffusion vol), lambda_j (jump intensity),
    mu_j (mean jump size), delta_j (jump size volatility).
    """

    def __init__(self):
        super().__init__(
            bounds=MERTON_BOUNDS,
            max_iter=MERTON_OPTI_MAX_ITER,
            tol=MERTON_OPTI_TOL,
            poor_fit_threshold=POOR_FIT_THRESHOLD,
            seed=N_SEED,
        )

    def model_name(self):
        """
        Returns
        -------
        str
            "Merton"
        """
        return "Merton"

    def param_dict(self, params):
        """
        Maps Merton parameter vector to a named dictionary.

        Parameters
        ----------
        params : array-like
            [sigma, lambda_j, mu_j, delta_j]

        Returns
        -------
        dict
            Keys: sigma, lambda_j, mu_j, delta_j.
        """
        return {
            "sigma": params[0],
            "lambda_j": params[1],
            "mu_j": params[2],
            "delta_j": params[3],
        }

    def price_surface(self, params, groups):
        """
        Computes model IVs for the full option surface using Merton pricing.

        Parameters
        ----------
        params : array-like
            [sigma, lambda_j, mu_j, delta_j]
        groups : list of SurfaceGroup
            Precomputed surface groups from precompute_surface_groups.

        Returns
        -------
        np.ndarray
            Model implied volatilities aligned with dataset indices.
        """
        sigma, lambda_j, mu_j, delta_j = params

        prices = jd_pricer_surface(
            groups,
            sigma,
            lambda_j,
            mu_j,
            delta_j,
        )

        ivs = np.full_like(prices, np.nan)

        for g in groups:
            for j, i in enumerate(g.idx):
                ivs[i] = iv_from_price(
                    prices[i],
                    g.F_flat[j],
                    g.K_flat[j],
                    g.t_val,
                    g.r_val,
                    g.opt_type,
                )

        return ivs

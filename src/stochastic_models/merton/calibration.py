import numpy as np
from src.utils.abstract_calibration import BaseModelCalibrator
from src.utils.degeneracy import merton_is_degenerate
from src.stochastic_models.merton.pricer import (
    jd_pricer_surface,
    jd_pricer_surface_batch,
)
from src.stochastic_models.black_scholes.peter_jackel_iv_inverter import (
    peter_jackel_iv_inverter as iv_from_price,
    peter_jackel_iv_inverter_vec as iv_from_price_vec,
)
from src.global_variables import (
    N_SEED,
    POOR_FIT_THRESHOLD,
    MERTON_BOUNDS,
    MERTON_OPTI_MAX_ITER,
    MERTON_OPTI_TOL,
    MERTON_DE_MAX_ITER,
    MERTON_DE_TOL,
    DEGENERACY_DE_POPSIZE_FACTOR,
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
            de_max_iter=MERTON_DE_MAX_ITER,
            de_tol=MERTON_DE_TOL,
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

    def calibrate_day(self, args, x0, force_de=False, force_de_reason=None):
        self._degeneracy_de = False
        if x0 is not None and not force_de:
            if merton_is_degenerate(self.param_dict(x0), self.bounds):
                force_de = True
                force_de_reason = "degeneracy"
                self._degeneracy_de = True
        return super().calibrate_day(
            args, x0, force_de=force_de, force_de_reason=force_de_reason
        )

    def _de_batch(self, args, x0=None):
        if x0 is not None and merton_is_degenerate(self.param_dict(x0), self.bounds):
            x0 = None
        popsize_factor = DEGENERACY_DE_POPSIZE_FACTOR if getattr(self, "_degeneracy_de", False) else 8
        return super()._de_batch(args, x0=x0, popsize_factor=popsize_factor)

    def price_surface(self, params, groups, IV=False):
        sigma, lambda_j, mu_j, delta_j = params
        prices = jd_pricer_surface(groups, sigma, lambda_j, mu_j, delta_j)

        if IV:
            ivs = np.full_like(prices, np.nan)
            for g in groups:
                for j, i in enumerate(g.idx):
                    ivs[i] = iv_from_price(
                        prices[i],
                        g.F_flat[j],
                        g.K_flat[j],
                        g.t_val,
                        g.r_val,
                        g.option_type,
                    )
            return ivs

        return prices

    def price_surface_batch(self, params_batch, groups, IV=False):
        prices_batch = jd_pricer_surface_batch(groups, params_batch)

        if not IV:
            return prices_batch

        P, total_size = prices_batch.shape

        F_all = np.empty(total_size)
        K_all = np.empty(total_size)
        T_all = np.empty(total_size)
        r_all = np.empty(total_size)
        types_all = np.empty(total_size, dtype=object)
        for g in groups:
            F_all[g.idx] = g.F_flat
            K_all[g.idx] = g.K_flat
            T_all[g.idx] = g.t_val
            r_all[g.idx] = g.r_val
            types_all[g.idx] = g.option_type

        ivs_flat, _ = iv_from_price_vec(
            prices_batch.ravel(),
            np.tile(F_all, P),
            np.tile(K_all, P),
            np.tile(T_all, P),
            np.tile(r_all, P),
            np.tile(types_all, P),
        )
        return ivs_flat.reshape(P, total_size)

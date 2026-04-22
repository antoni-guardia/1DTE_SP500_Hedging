import numpy as np
from src.utils.abstract_callibration import BaseModelCalibrator
from src.stochastic_models.heston.cos_pricer import sv_pricer_surface
from src.stochastic_models.black_scholes.implied_volatility_inverter import (
    iv_from_price,
)
from src.global_variables import (
    N_SEED,
    POOR_FIT_THRESHOLD,
    HESTON_BOUNDS,
    HESTON_OPTI_MAX_ITER,
    HESTON_OPTI_TOL,
)


class HestonCalibrator(BaseModelCalibrator):

    def __init__(self):
        super().__init__(
            bounds=HESTON_BOUNDS,
            max_iter=HESTON_OPTI_MAX_ITER,
            tol=HESTON_OPTI_TOL,
            poor_fit_threshold=POOR_FIT_THRESHOLD,
            seed=N_SEED,
        )

    def model_name(self):
        """
        Returns
        -------
        str
            "Heston"
        """
        return "Heston"

    def param_dict(self, params):
        return {
            "sigma": params[0],
            "kappa": params[1],
            "theta": params[2],
            "rho": params[3],
            "v0": params[4],
        }

    def price_surface(self, params, groups):
        sigma, kappa, theta, rho, v0 = params
        prices = sv_pricer_surface(groups, sigma, kappa, theta, rho, v0)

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

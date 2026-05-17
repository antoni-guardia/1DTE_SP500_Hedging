import numpy as np
from src.utils.abstract_callibration import BaseModelCalibrator
from src.stochastic_models.heston.cos_pricer import sv_pricer_surface
from src.stochastic_models.black_scholes.peter_jackel_iv_inverter import (
    peter_jackel_iv_inverter as iv_from_price,
    peter_jackel_iv_inverter_vec as iv_from_price_vec,
)
from src.global_variables import (
    N_SEED,
    POOR_FIT_THRESHOLD,
    HESTON_BOUNDS,
    HESTON_OPTI_MAX_ITER,
    HESTON_DE_MAX_ITER,
    HESTON_OPTI_TOL,
    HESTON_DE_TOL,
    HESTON_N_SUM,
    HESTON_N_DE,
)


class HestonCalibrator(BaseModelCalibrator):

    def __init__(self):
        super().__init__(
            bounds=HESTON_BOUNDS,
            max_iter=HESTON_OPTI_MAX_ITER,
            tol=HESTON_OPTI_TOL,
            poor_fit_threshold=POOR_FIT_THRESHOLD,
            seed=N_SEED,
            de_max_iter=HESTON_DE_MAX_ITER,
            de_tol=HESTON_DE_TOL,
        )
        self.n_sum = HESTON_N_SUM  # used by price_surface / L-BFGS-B polish
        self.n_de  = HESTON_N_DE   # used only during DE candidate evaluation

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

    def price_surface(self, params, groups, IV=False):
        sigma, kappa, theta, rho, v0 = params
        prices = sv_pricer_surface(groups, sigma, kappa, theta, rho, v0, N=self.n_sum)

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
        P = params_batch.shape[0]
        total_size = sum(len(g.idx) for g in groups)
        prices_batch = np.full((P, total_size), np.nan)

        for p, params in enumerate(params_batch):
            try:
                prices_batch[p] = self.price_surface(params, groups, IV=False)
            except (ValueError, FloatingPointError):
                pass  # leave as nan; objective_batch handles via valid mask

        if not IV:
            return prices_batch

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

    def _de_batch(self, args, x0=None):
        self.n_sum = self.n_de
        try:
            return super()._de_batch(args, x0=x0)
        finally:
            self.n_sum = HESTON_N_SUM

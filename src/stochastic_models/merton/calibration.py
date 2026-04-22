import numpy as np
from src.utils.abstract_callibration import BaseModelCalibrator
from src.stochastic_models.merton.pricer import (
    jd_pricer_surface,
    jd_pricer_surface_batch,
)
from src.stochastic_models.black_scholes.implied_volatility_inverter import (
    iv_from_price,
    iv_from_price_vec,
)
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
                    g.option_type,
                )

        return ivs

    def price_surface_batch(self, params_batch, groups):
        """
        Evaluate Merton IVs for a population of P parameter vectors.

        Parameters
        ----------
        params_batch : (P, 4) array — [sigma, lambda_j, mu_j, delta_j]
        groups : list of SurfaceGroup

        Returns
        -------
        (P, total_size) numpy array of implied volatilities
        """
        prices_batch = jd_pricer_surface_batch(groups, params_batch)

        P, total_size = prices_batch.shape

        # Build flat surface arrays once for vectorised IV inversion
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

        # Tile surface data P times and invert all prices in one vectorised call
        ivs_flat = iv_from_price_vec(
            prices_batch.ravel(),
            np.tile(F_all, P),
            np.tile(K_all, P),
            np.tile(T_all, P),
            np.tile(r_all, P),
            np.tile(types_all, P),
        )
        return ivs_flat.reshape(P, total_size)


if __name__ == "__main__":
    import pandas as pd
    from src.utils.market_data import load_surfaces

    surface_dict = load_surfaces()

    calibrator = MertonCalibrator()
    results = calibrator.calibrate(surface_dict)

    results_df = pd.DataFrame(results)
    print(results_df)
    results_df.to_csv("data/calibration/merton_calibration.csv", index=False)

import numpy as np
from src.utils.abstract_calibration import BaseModelCalibrator
from src.utils.degeneracy import (
    bates_is_degenerate,
    heston_is_at_bounds,
    merton_is_degenerate,
)
from src.stochastic_models.bates.cos_greeks import svj_pricer_surface
from src.stochastic_models.black_scholes.peter_jackel_iv_inverter import (
    peter_jackel_iv_inverter as iv_from_price,
    peter_jackel_iv_inverter_vec as iv_from_price_vec,
)
from src.global_variables import (
    N_SEED,
    POOR_FIT_THRESHOLD,
    BATES_BOUNDS,
    BATES_OPTI_MAX_ITER,
    BATES_DE_MAX_ITER,
    BATES_OPTI_TOL,
    BATES_DE_TOL,
    BATES_N_SUM,
    BATES_N_DE,
    HESTON_BOUNDS,
    MERTON_BOUNDS,
    DEGENERACY_DE_POPSIZE_FACTOR,
    BATES_DEGENERACY_DE_MAX_ITER,
)


class BatesCalibrator(BaseModelCalibrator):
    """
    Calibrator for the Bates SVJ model via the COS method.

    Parameters
    ----------
    heston_df : pd.DataFrame or None
        Previously calibrated Heston results for the same DTE window.
        Must have columns: date, v0, kappa, theta, sigma, rho.
    merton_df : pd.DataFrame or None
        Previously calibrated Merton results for the same DTE window.
        Must have columns: date, sigma, lambda_j, mu_j, delta_j.

    When DE is triggered, the initial population is seeded with up to two
    validated warm-start points:
      pop[0] -- previous day's Bates parameters, only if not degenerate
      pop[1] -- combined (Heston SV + Merton jump) seed, only if the Heston
                marginal has no parameters at bounds AND the Merton marginal
                is not degenerate
    Degenerate seeds are skipped; quasi-random sampling fills the remaining population rows.
    """

    def __init__(self, heston_df=None, merton_df=None):
        super().__init__(
            bounds=BATES_BOUNDS,
            max_iter=BATES_OPTI_MAX_ITER,
            tol=BATES_OPTI_TOL,
            poor_fit_threshold=POOR_FIT_THRESHOLD,
            seed=N_SEED,
            de_max_iter=BATES_DE_MAX_ITER,
            de_tol=BATES_DE_TOL,
        )
        self.n_sum = BATES_N_SUM
        self.n_de = BATES_N_DE
        self._current_date = None

        # Index DataFrames by date for O(1) lookup.
        self._heston_by_date = (
            heston_df.set_index("date") if heston_df is not None else None
        )
        self._merton_by_date = (
            merton_df.set_index("date") if merton_df is not None else None
        )

    # ------------------------------------------------------------------
    # BaseModelCalibrator interface
    # ------------------------------------------------------------------

    def model_name(self):
        return "Bates"

    def param_dict(self, params):
        # Order matches BATES_BOUNDS: (v0, kappa, theta, sigma, rho, lambda_j, mu_j, delta_j)
        return {
            "v0": params[0],
            "kappa": params[1],
            "theta": params[2],
            "sigma": params[3],
            "rho": params[4],
            "lambda_j": params[5],
            "mu_j": params[6],
            "delta_j": params[7],
        }

    def price_surface(self, params, groups, IV=False):
        v0, kappa, theta, sigma, rho, lambda_j, mu_j, delta_j = params
        prices = svj_pricer_surface(
            groups,
            v0,
            kappa,
            theta,
            sigma,
            rho,
            lambda_j,
            mu_j,
            delta_j,
            N=self.n_sum,
        )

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
                pass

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

    # ------------------------------------------------------------------
    # Date tracking (called by _calibrate_segment before each day)
    # ------------------------------------------------------------------

    def set_date(self, date):
        self._current_date = date

    # ------------------------------------------------------------------
    # Warm-start seed builders
    # ------------------------------------------------------------------

    def _clip(self, params):
        lbs = np.array([b[0] for b in self.bounds])
        ubs = np.array([b[1] for b in self.bounds])
        return np.clip(params, lbs, ubs)

    def _combined_seed_validated(self, date):
        """
        Combined (Heston SV + Merton jump) seed, only if both components are valid.

        Returns None when:
        - Heston or Merton reference data is missing for this date.
        - Any Heston parameter is within 2% of its bounds.
        - The Merton marginal is in a degenerate basin.
        """
        if self._heston_by_date is None or self._merton_by_date is None:
            return None
        if (
            date not in self._heston_by_date.index
            or date not in self._merton_by_date.index
        ):
            return None

        h = self._heston_by_date.loc[date]
        m = self._merton_by_date.loc[date]

        h_params = {
            "sigma": float(h["sigma"]),
            "kappa": float(h["kappa"]),
            "theta": float(h["theta"]),
            "rho":   float(h["rho"]),
            "v0":    float(h["v0"]),
        }
        m_params = {
            "sigma":    float(m["sigma"]),
            "lambda_j": float(m["lambda_j"]),
            "mu_j":     float(m["mu_j"]),
            "delta_j":  float(m["delta_j"]),
        }

        if heston_is_at_bounds(h_params, HESTON_BOUNDS):
            return None
        if merton_is_degenerate(m_params, MERTON_BOUNDS):
            return None

        return self._clip(
            np.array(
                [
                    h_params["v0"],
                    h_params["kappa"],
                    h_params["theta"],
                    h_params["sigma"],
                    h_params["rho"],
                    m_params["lambda_j"],
                    m_params["mu_j"],
                    m_params["delta_j"],
                ],
                dtype=float,
            )
        )

    # ------------------------------------------------------------------
    # Degeneracy-aware calibrate_day
    # ------------------------------------------------------------------

    def calibrate_day(self, args, x0, force_de=False, force_de_reason=None):
        self._degeneracy_de = False
        if x0 is not None and not force_de:
            if bates_is_degenerate(self.param_dict(x0), self.bounds):
                force_de = True
                force_de_reason = "degeneracy"
                self._degeneracy_de = True
        return super().calibrate_day(
            args, x0, force_de=force_de, force_de_reason=force_de_reason
        )

    # ------------------------------------------------------------------
    # DE override: validated seeds + n_sum swap
    # ------------------------------------------------------------------

    def _de_batch(self, args, x0=None):
        valid_seeds = []

        # Seed 1: previous day Bates params, only if not degenerate.
        if x0 is not None:
            if not bates_is_degenerate(self.param_dict(x0), self.bounds):
                valid_seeds.append(x0)

        # Seed 2: combined (Heston SV + Merton jump), only if both pass validation.
        if self._current_date is not None:
            combined = self._combined_seed_validated(self._current_date)
            if combined is not None:
                valid_seeds.append(combined)

        degeneracy_active = getattr(self, "_degeneracy_de", False)
        popsize_factor = DEGENERACY_DE_POPSIZE_FACTOR if degeneracy_active else 8

        self.n_sum = self.n_de
        if degeneracy_active:
            orig_de_max_iter = self.de_max_iter
            self.de_max_iter = BATES_DEGENERACY_DE_MAX_ITER
        try:
            return super()._de_batch(
                args,
                x0=None,
                seeds=valid_seeds if valid_seeds else None,
                popsize_factor=popsize_factor,
            )
        finally:
            self.n_sum = BATES_N_SUM
            if degeneracy_active:
                self.de_max_iter = orig_de_max_iter

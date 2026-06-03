import numpy as np
import scipy.optimize
from src.semi_parametric.essvi.model import essvi_sigma
from src.utils.calibration_utils import iv_rmse
from src.global_variables import (
    CORBETTA_ANCHOR_T_MIN,
    CORBETTA_K_TOL,
    CORBETTA_PRECISION,
    CORBETTA_PSI_MIN,
    CORBETTA_RHO_DENSITY_RATIO,
    CORBETTA_RHO_SAMPLE_A,
    CORBETTA_RHO_SAMPLE_B,
    CORBETTA_RHO_SAMPLE_N,
)


class CorbettaESSVI:

    def __init__(self, surface, K_TOL: float = CORBETTA_K_TOL):
        self.T = sorted(set(surface.T_v))
        self.N = len(self.T)
        self.raw_T = np.asarray(surface.T_v)
        self.k = np.asarray(surface.k)
        self.mkt_iv = np.asarray(surface.sigma_mkt)
        self.weights = np.asarray(surface.weights)
        self.K_TOL = K_TOL

        # T_order and k_star are set inside iv_atm_approximation after subsetting.
        self.T_order = None
        self.k_star = None

        self.theta_raw_approx, self.k_star, self.anchor_idx, self.valid_mask = (
            self.iv_atm_approximation()
        )

    # ------------------------------------------------------------------
    # ATM total-variance seed — Option A: nearest actual strike
    # ------------------------------------------------------------------

    def _interpolate_atm_variance(self):
        """
        For each maturity find k* = nearest actual strike to k=0 and
        theta* = iv(k*)^2 * T. Valid when |k*| <= K_TOL.
        Returns (theta_raw, k_star_raw, valid_mask) indexed by sorted-T order.
        """
        theta_raw = np.full(self.N, np.nan)
        k_star_raw = np.full(self.N, np.nan)
        valid_mask = np.zeros(self.N, dtype=bool)

        for i, T in enumerate(self.T):
            mask = self.raw_T == T
            k = self.k[mask]
            iv = self.mkt_iv[mask]

            idx = int(np.argmin(np.abs(k)))
            k_star = float(k[idx])

            if abs(k_star) > self.K_TOL:
                continue  # nearest strike too far from forward — leave NaN

            theta_raw[i] = float(iv[idx]) ** 2 * T
            k_star_raw[i] = k_star
            valid_mask[i] = True

        return theta_raw, k_star_raw, valid_mask

    def _pivot_monotone_clamp(self, theta: np.ndarray, anchor_idx: int) -> np.ndarray:
        """
        Monotone projection pivoted on anchor_idx. Not PAVA — anchor value held fixed.
        Forward (i > anchor): theta[i] = max(theta[i], theta[i-1]).
        Backward (i < anchor): theta[i] = min(theta[i], theta[i+1]).
        """
        assert not np.any(np.isnan(theta)), "NaN reached _pivot_monotone_clamp"
        theta = theta.copy()
        for i in range(anchor_idx + 1, len(theta)):
            theta[i] = max(theta[i], theta[i - 1])
        for i in range(anchor_idx - 1, -1, -1):
            theta[i] = min(theta[i], theta[i + 1])
        return theta

    def iv_atm_approximation(self):
        """
        Compute per-maturity anchor total variance theta* and anchor strike k*,
        projected non-decreasing in T (pivot on anchor slice).

        Returns (theta, k_star, anchor_idx, valid_mask).
        """
        theta_raw, k_star_raw, valid_mask = self._interpolate_atm_variance()

        # --- subset instance to valid maturities only ---
        valid_T_set = {T for T, v in zip(self.T, valid_mask) if v}
        theta_valid = theta_raw[valid_mask]
        k_star_valid = k_star_raw[valid_mask]

        self.T = [T for T in self.T if T in valid_T_set]
        self.N = len(self.T)

        raw_keep = np.isin(self.raw_T, list(valid_T_set))
        self.raw_T = self.raw_T[raw_keep]
        self.k = self.k[raw_keep]
        self.mkt_iv = self.mkt_iv[raw_keep]
        self.weights = self.weights[raw_keep]

        T_dict = {t: i for i, t in enumerate(self.T)}
        self.T_order = np.array([T_dict[t] for t in self.raw_T])

        anchor_idx = next(
            (i for i, T in enumerate(self.T) if T >= CORBETTA_ANCHOR_T_MIN),
            None,
        )
        if anchor_idx is None:
            raise ValueError(
                f"No valid slice with T >= {CORBETTA_ANCHOR_T_MIN:.4f} after subsetting — data problem upstream."
            )

        theta = self._pivot_monotone_clamp(theta_valid, anchor_idx)
        return theta, k_star_valid, anchor_idx, valid_mask

    # ------------------------------------------------------------------
    # Anchor inversion: exact ATM total variance from (theta*, k*, rho, psi)
    # ------------------------------------------------------------------

    def _theta_from_anchor(
        self, theta_star: float, k_star: float, rho: float, psi: float
    ) -> float:
        """
        Exact ATM total variance given anchor (k*, theta*) and candidate (rho, psi).

        Derived by solving essvi_w(k*, theta_atm, rho, psi) = theta_star for theta_atm:
            theta_atm = theta* - rho*psi*k* - psi^2*k*^2*(1-rho^2) / (4*theta*)
        """
        return (
            theta_star
            - rho * psi * k_star
            - psi**2 * k_star**2 * (1.0 - rho**2) / (4.0 * theta_star)
        )

    # ------------------------------------------------------------------
    # Arbitrage constraints
    # ------------------------------------------------------------------

    def butterfly_constraint(self, k_star, theta_star, rho, psi):
        psi_plus = -(2 * rho * k_star) / (1 + abs(rho)) + np.sqrt(
            (4 * rho**2 * k_star**2) / (1 + abs(rho)) ** 2
            + (4 * theta_star) / (1 + abs(rho))
        )
        return 0 < psi and psi < min(psi_plus, 4 / (1 + abs(rho)))

    def calendar_constraint_next(
        self,
        theta_star,
        theta_previous,
        psi,
        psi_previous,
        rho,
        rho_previous,
        k_star,
    ):
        psi_minus = max(
            (psi_previous - psi_previous * rho_previous) / (1 - rho),
            (psi_previous + psi_previous * rho_previous) / (1 + rho),
        )
        calendar_AF = psi >= psi_minus

        if rho * k_star != 0.0:
            psi_hat = (theta_star - theta_previous) / (rho * k_star)
            if rho * k_star > 0:
                calendar_AF = calendar_AF and (psi < psi_hat)
            else:
                calendar_AF = calendar_AF and (psi > psi_hat)
        else:
            calendar_AF = calendar_AF and (theta_star > theta_previous)

        return calendar_AF

    def calendar_constraint_prev(
        self,
        theta_star,
        theta_next,
        psi,
        psi_next,
        rho,
        rho_next,
        k_star,
    ):
        if psi <= 0:
            return False

        psi_plus = min(
            psi_next * (1 - rho_next) / (1 - rho),
            psi_next * (1 + rho_next) / (1 + rho),
        )
        calendar_AF = psi <= psi_plus

        if rho * k_star != 0.0:
            psi_hat = (theta_star - theta_next) / (rho * k_star)
            if rho * k_star > 0:
                calendar_AF = calendar_AF and (psi > psi_hat)
            else:
                calendar_AF = calendar_AF and (psi < psi_hat)
        else:
            calendar_AF = calendar_AF and (theta_star < theta_next)

        return calendar_AF

    # ------------------------------------------------------------------
    # Calibration helpers
    # ------------------------------------------------------------------

    def unbalanced_rho_sample(
        self,
        n=CORBETTA_RHO_SAMPLE_N,
        a=CORBETTA_RHO_SAMPLE_A,
        b=CORBETTA_RHO_SAMPLE_B,
        density_ratio=CORBETTA_RHO_DENSITY_RATIO,
    ):
        total_len = 2  # [-1, 1] interval length
        inside_len = b - a
        outside_len = total_len - inside_len
        d_out = 1.0 / (outside_len + density_ratio * inside_len)
        d_in = density_ratio * d_out
        p_left = d_out * (a - (-1))
        p_mid = d_in * (b - a)
        u = np.random.uniform(0, 1, n)
        x = np.empty(n)
        mask_left = u < p_left
        x[mask_left] = -1 + u[mask_left] / d_out
        mask_mid = (u >= p_left) & (u < p_left + p_mid)
        x[mask_mid] = a + (u[mask_mid] - p_left) / d_in
        mask_right = u >= p_left + p_mid
        x[mask_right] = b + (u[mask_right] - p_left - p_mid) / d_out
        return x

    def _psi_upper_bound(self, rho: float, k_star: float, theta_star: float) -> float:
        """Butterfly upper bound: min(psi_plus, 4/(1+|rho|)) from Corbetta sec 2."""
        psi_plus = (
            -(2.0 * rho * k_star) / (1.0 + abs(rho))
            + np.sqrt(
                (4.0 * rho**2 * k_star**2) / (1.0 + abs(rho)) ** 2
                + 4.0 * theta_star / (1.0 + abs(rho))
            )
        )
        return min(psi_plus, 4.0 / (1.0 + abs(rho)))

    def _make_psi_objective(self, t, k, theta_star, k_star, rho, mkt_iv, weights):
        """
        Factory: returns the weighted IV-RMSE as a callable f(psi).
        theta_atm is recovered from the anchor (k*, theta*) at each psi evaluation,
        so the model always passes through the anchor data point.
        """
        def f(psi):
            theta_atm = self._theta_from_anchor(theta_star, k_star, rho, psi)
            model_iv  = essvi_sigma(t, k, theta_atm, rho, psi)
            return iv_rmse(model_iv, mkt_iv, weights)
        return f

    def _slice_data(self, i):
        mask = self.raw_T == self.T[i]
        return (
            self.raw_T[mask],
            self.k[mask],
            float(self.theta_raw_approx[i]),
            float(self.k_star[i]),
            self.mkt_iv[mask],
            self.weights[mask],
        )

    def _solve_psi(self, rho, slice_data, precision, psi_min=CORBETTA_PSI_MIN, psi_max=None):
        """
        Inner bounded Brent over psi for a fixed rho.
        slice_data = (t, k, theta_star, k_star, mkt_iv, weights)
        psi_max defaults to the butterfly upper bound; pass a tighter value to
        add the calendar upper bound for non-anchor forward/backward slices.
        Returns optimal weighted IV-RMSE, or +inf if the feasible interval is empty.
        """
        t, k, theta_star, k_star, mkt_iv, weights = slice_data
        butterfly_max = self._psi_upper_bound(rho, k_star, theta_star)
        psi_max = butterfly_max if psi_max is None else min(psi_max, butterfly_max)
        if psi_max <= psi_min:
            return np.inf
        res = scipy.optimize.minimize_scalar(
            self._make_psi_objective(t, k, theta_star, k_star, rho, mkt_iv, weights),
            method="bounded",
            bounds=(psi_min, psi_max),
            options={"xatol": precision},
        )
        return res.fun

    def _coarse_refine_rho(self, g, precision):
        """
        Coarse rho grid + outer bounded Brent refinement.
        g(rho) must return +inf for infeasible rho values.
        Returns rho_opt, or None if the entire grid is infeasible.
        """
        rho_grid = np.sort(self.unbalanced_rho_sample())
        grid_obj = np.array([g(r) for r in rho_grid])

        if not np.isfinite(grid_obj).any():
            return None  # no feasible rho in the grid

        best_idx = int(np.argmin(grid_obj))

        if best_idx == 0:
            rho_lo, rho_hi = rho_grid[0], rho_grid[1]
        elif best_idx == len(rho_grid) - 1:
            rho_lo, rho_hi = rho_grid[-2], rho_grid[-1]
        else:
            rho_lo, rho_hi = rho_grid[best_idx - 1], rho_grid[best_idx + 1]

        return float(scipy.optimize.minimize_scalar(
            g, method="bounded", bounds=(rho_lo, rho_hi),
            options={"xatol": precision},
        ).x)

    def _recover_psi(self, rho_opt, slice_data, precision, psi_min=CORBETTA_PSI_MIN, psi_max=None):
        """Run the inner psi Brent at rho_opt to recover the optimal psi value.
        Returns (None, inf) if the interval has collapsed at the refined rho."""
        t, k, theta_star, k_star, mkt_iv, weights = slice_data
        butterfly_max = self._psi_upper_bound(rho_opt, k_star, theta_star)
        psi_max = butterfly_max if psi_max is None else min(psi_max, butterfly_max)
        if psi_max <= psi_min:
            return None, np.inf
        res = scipy.optimize.minimize_scalar(
            self._make_psi_objective(t, k, theta_star, k_star, rho_opt, mkt_iv, weights),
            method="bounded",
            bounds=(psi_min, psi_max),
            options={"xatol": precision},
        )
        return float(res.x), float(res.fun)

    # ------------------------------------------------------------------
    # Sequential calibration
    # ------------------------------------------------------------------

    def calibrate_anchor(self, precision=CORBETTA_PRECISION):
        """Calibrate the anchor slice (no calendar constraints, butterfly only)."""
        slice_data = self._slice_data(self.anchor_idx)
        _g = lambda rho: self._solve_psi(rho, slice_data, precision)
        rho_opt = self._coarse_refine_rho(_g, precision)
        psi_opt, rmse = self._recover_psi(rho_opt, slice_data, precision)
        return rho_opt, psi_opt, rmse

    def calibrate_next(self, i, rho_prev, psi_prev, theta_prev_atm, precision=CORBETTA_PRECISION):
        """
        Calibrate forward slice i (i > anchor) given the calibrated slice i-1.
        theta_prev_atm is the ATM total variance of the already-calibrated slice i-1.
        """
        slice_data = self._slice_data(i)
        theta_star, k_star = slice_data[2], slice_data[3]

        def g(rho):
            psi_min = max(
                CORBETTA_PSI_MIN,
                psi_prev * (1.0 - rho_prev) / (1.0 - rho),
                psi_prev * (1.0 + rho_prev) / (1.0 + rho),
            )
            psi_max = None
            rk = rho * k_star
            if rk != 0.0:
                psi_hat = (theta_star - theta_prev_atm) / rk
                if rk > 0:
                    psi_max = psi_hat   # theta-monotonicity: psi < psi_hat
                else:
                    psi_min = max(psi_min, psi_hat)  # theta-monotonicity: psi > psi_hat
            elif theta_star <= theta_prev_atm:
                return np.inf  # theta-monotonicity violated at rho=0
            return self._solve_psi(rho, slice_data, precision, psi_min, psi_max)

        rho_opt = self._coarse_refine_rho(g, precision)
        if rho_opt is None:
            return None, None, np.inf

        psi_min_f = max(
            CORBETTA_PSI_MIN,
            psi_prev * (1.0 - rho_prev) / (1.0 - rho_opt),
            psi_prev * (1.0 + rho_prev) / (1.0 + rho_opt),
        )
        psi_max_f = None
        rk = rho_opt * k_star
        if rk != 0.0:
            psi_hat = (theta_star - theta_prev_atm) / rk
            if rk > 0:
                psi_max_f = psi_hat
            else:
                psi_min_f = max(psi_min_f, psi_hat)

        psi_opt, rmse = self._recover_psi(rho_opt, slice_data, precision, psi_min_f, psi_max_f)
        if psi_opt is None:
            return None, None, np.inf
        return rho_opt, psi_opt, rmse

    def calibrate_previous(self, i, rho_next, psi_next, theta_next_atm, precision=CORBETTA_PRECISION):
        """
        Calibrate backward slice i (i < anchor) given the calibrated slice i+1.
        theta_next_atm is the ATM total variance of the already-calibrated slice i+1.
        """
        slice_data = self._slice_data(i)
        theta_star, k_star = slice_data[2], slice_data[3]

        def g(rho):
            psi_max = min(
                psi_next * (1.0 - rho_next) / (1.0 - rho),
                psi_next * (1.0 + rho_next) / (1.0 + rho),
            )
            psi_min = CORBETTA_PSI_MIN
            rk = rho * k_star
            if rk != 0.0:
                psi_hat = (theta_star - theta_next_atm) / rk
                if rk > 0:
                    psi_min = max(psi_min, psi_hat)  # theta-monotonicity: psi > psi_hat
                else:
                    psi_max = min(psi_max, psi_hat)  # theta-monotonicity: psi < psi_hat
            elif theta_star >= theta_next_atm:
                return np.inf  # theta-monotonicity violated at rho=0
            return self._solve_psi(rho, slice_data, precision, psi_min, psi_max)

        rho_opt = self._coarse_refine_rho(g, precision)
        if rho_opt is None:
            return None, None, np.inf

        psi_max_f = min(
            psi_next * (1.0 - rho_next) / (1.0 - rho_opt),
            psi_next * (1.0 + rho_next) / (1.0 + rho_opt),
        )
        psi_min_f = CORBETTA_PSI_MIN
        rk = rho_opt * k_star
        if rk != 0.0:
            psi_hat = (theta_star - theta_next_atm) / rk
            if rk > 0:
                psi_min_f = max(psi_min_f, psi_hat)
            else:
                psi_max_f = min(psi_max_f, psi_hat)

        psi_opt, rmse = self._recover_psi(rho_opt, slice_data, precision, psi_min_f, psi_max_f)
        if psi_opt is None:
            return None, None, np.inf
        return rho_opt, psi_opt, rmse

    def _interpolate_infeasible(self, theta_atm, rho, psi):
        """Linear interpolation in T for slices that had no feasible (rho, psi) interval."""
        T_arr = np.array(self.T)
        valid = np.isfinite(rho)
        if not valid.any():
            raise ValueError("No slice was feasibly calibrated — cannot interpolate.")
        if (~valid).any():
            for arr in (theta_atm, rho, psi):
                arr[~valid] = np.interp(T_arr[~valid], T_arr[valid], arr[valid])
        return theta_atm, rho, psi

    def calibrate(self, precision=CORBETTA_PRECISION):
        """
        Full sequential surface calibration (Corbetta 2019).
        Infeasible slices (empty psi interval for all rho) are left as NaN during
        the sweep and filled by linear interpolation in T at the end.
        Returns (theta_atm, rho, psi) arrays indexed by self.T order.
        """
        rho       = np.full(self.N, np.nan)
        psi       = np.full(self.N, np.nan)
        theta_atm = np.full(self.N, np.nan)

        a = self.anchor_idx
        rho[a], psi[a], _ = self.calibrate_anchor(precision)
        theta_atm[a] = self._theta_from_anchor(
            float(self.theta_raw_approx[a]), float(self.k_star[a]), rho[a], psi[a]
        )

        last = a
        for i in range(a + 1, self.N):
            r, p, _ = self.calibrate_next(
                i, rho[last], psi[last], theta_atm[last], precision
            )
            if r is not None:
                rho[i], psi[i] = r, p
                theta_atm[i] = self._theta_from_anchor(
                    float(self.theta_raw_approx[i]), float(self.k_star[i]), r, p
                )
                last = i

        last = a
        for i in range(a - 1, -1, -1):
            r, p, _ = self.calibrate_previous(
                i, rho[last], psi[last], theta_atm[last], precision
            )
            if r is not None:
                rho[i], psi[i] = r, p
                theta_atm[i] = self._theta_from_anchor(
                    float(self.theta_raw_approx[i]), float(self.k_star[i]), r, p
                )
                last = i

        # Record which slices were infeasible before filling them
        interpolated_mask = np.isnan(rho)

        # Fill infeasible slices via linear interpolation in T
        theta_atm, rho, psi = self._interpolate_infeasible(theta_atm, rho, psi)

        return theta_atm, rho, psi, interpolated_mask
import numpy as np
from scipy.optimize import minimize, differential_evolution

from src.utils.calibration_utils import iv_rmse
from src.semi_parametric.essvi.model import essvi_sigma
from src.global_variables import (
    ESSVI_EPS,
    ESSVI_BOUNDS_RHO,
    ESSVI_BOUNDS_THETA,
    ESSVI_BOUNDS_A,
    ESSVI_BOUNDS_C,
    ESSVI_OPTI_MAX_ITER,
    ESSVI_OPTI_TOL,
    ESSVI_DE_MAX_ITER,
    ESSVI_DE_POPSIZE,
    ESSVI_DE_TOL,
)


def adaptive_upper_bound(a_init, base_bound=ESSVI_BOUNDS_A[1]):
    if len(a_init) == 0:
        return base_bound
    return max(base_bound, 2.0 * a_init.max())


class MingoneESSVI:

    def __init__(self, surface):
        self.T = sorted(set(surface.T_v))
        self.N = len(self.T)
        self.raw_T = surface.T_v
        self.k = surface.k
        self.mkt_iv = surface.sigma_mkt
        self.weights = surface.weights

        T_dict = {t: i for i, t in enumerate(self.T)}
        self.T_order = np.array([T_dict[t] for t in self.raw_T])

        self.theta_raw_approx = self.iv_atm_approximation()

    # ------------------------------------------------------------------
    # ATM total-variance seed
    # ------------------------------------------------------------------

    def iv_atm_approximation(self):
        """
        Estimate theta_i = sigma_ATM^2 * T using the nearest k<0 and
        nearest k>0 strikes (explicit bracket, robust to one-sided surfaces).
        """
        theta = []
        for T in self.T:
            mask = self.raw_T == T
            k = self.k[mask]
            iv = self.mkt_iv[mask]
            order = np.argsort(k)
            k, iv = k[order], iv[order]

            neg = k < 0
            pos = k > 0

            if neg.any() and pos.any():
                k_left = k[neg][-1]
                iv_left = iv[neg][-1]
                k_right = k[pos][0]
                iv_right = iv[pos][0]
                alpha = (0.0 - k_left) / (k_right - k_left)
                sigma_atm = iv_left + alpha * (iv_right - iv_left)
            elif neg.any():
                sigma_atm = iv[neg][-1]
            else:
                sigma_atm = iv[pos][0]

            theta.append(float(sigma_atm) ** 2 * T)

        # isotonic regression (PAV) to enforce non-decreasing theta over T
        groups = [[t] for t in theta]
        i = 0
        while i < len(groups) - 1:
            if np.mean(groups[i]) > np.mean(groups[i + 1]):
                groups[i] += groups[i + 1]
                groups.pop(i + 1)
                i = max(i - 1, 0)
            else:
                i += 1
        return np.array([np.mean(g) for g in groups for _ in g])

    # ------------------------------------------------------------------
    # Mignone (2022) global eSSVI parametrization
    # ------------------------------------------------------------------

    def mignone_parametrization_inv(self, rho, theta_1, a, c):

        # 2_ with rho compute p2, ... p_N
        p = np.array(
            [
                max(
                    (1 + rho[i - 1]) / (1 + rho[i]),
                    (1 - rho[i - 1]) / (1 - rho[i]),
                )
                for i in range(1, self.N)
            ]
        )

        # 3_ with theta_1 and {a_i} compute {theta_i}  (N values)
        theta = [theta_1]
        for ai, pi in zip(a, p):
            theta.append(ai + theta[-1] * pi)
        theta = np.array(theta)

        # 4_ from {theta_i} and {rho_i} compute {f_i}
        # Butterfly ceiling: f_i = min( 4/(1+|rho|), 2*sqrt(theta/(1+|rho|)) )
        # First term: GJ phi-cap in psi space. Second term: exact eSSVI no-butterfly at k*=0.
        # Second term dominates for all practical theta (e.g. 0DTE theta ~ 1e-4).
        f = np.minimum(4 / (1 + np.abs(rho)), 2 * np.sqrt(theta / (1 + np.abs(rho))))

        # 5_ Compute C_psi_1 (no backward term for the first slice)
        C_psi = [min([f[0]] + [f[j] / np.prod(p[:j]) for j in range(1, self.N)])]

        # 6_ Compute psi_1
        A_psi = [0.0]
        psi = [c[0] * (C_psi[-1] - A_psi[-1]) + A_psi[-1]]

        # 7_ Compute {C_psi_i}, {A_psi_i} and {psi_i}
        for i in range(1, self.N):
            # Backward calendar-spread ceiling: phi non-increasing ⟺ psi_i ≤ psi_{i-1}·theta_i/theta_{i-1}
            backward_ceil = psi[-1] * theta[i] / theta[i - 1]
            C_psi.append(
                min(
                    [backward_ceil, f[i]]
                    + [f[j] / np.prod(p[i:j]) for j in range(i + 1, self.N)]
                )
            )
            A_psi.append(psi[-1] * p[i - 1])
            psi.append(c[i] * (C_psi[-1] - A_psi[-1]) + A_psi[-1])

        return theta, rho, np.array(psi)

    def psi_bounds(self, rho, theta_1, a, c):
        """Return C_psi, A_psi, psi arrays for diagnostic use after calibration."""
        p = np.array(
            [
                max((1 + rho[i - 1]) / (1 + rho[i]), (1 - rho[i - 1]) / (1 - rho[i]))
                for i in range(1, self.N)
            ]
        )
        theta = [theta_1]
        for ai, pi in zip(a, p):
            theta.append(ai + theta[-1] * pi)
        theta = np.array(theta)
        f = np.minimum(4 / (1 + np.abs(rho)), 2 * np.sqrt(theta / (1 + np.abs(rho))))

        C_psi = [min([f[0]] + [f[j] / np.prod(p[:j]) for j in range(1, self.N)])]
        A_psi = [0.0]
        psi = [c[0] * (C_psi[-1] - A_psi[-1]) + A_psi[-1]]
        for i in range(1, self.N):
            backward_ceil = psi[-1] * theta[i] / theta[i - 1]
            C_psi.append(
                min(
                    [backward_ceil, f[i]]
                    + [f[j] / np.prod(p[i:j]) for j in range(i + 1, self.N)]
                )
            )
            A_psi.append(psi[-1] * p[i - 1])
            psi.append(c[i] * (C_psi[-1] - A_psi[-1]) + A_psi[-1])

        return np.array(C_psi), np.array(A_psi), np.array(psi)

    # ------------------------------------------------------------------
    # Objective
    # ------------------------------------------------------------------

    def _unpack(self, x):
        return (
            x[: self.N],
            x[self.N],
            x[self.N + 1 : 2 * self.N],
            x[2 * self.N : 3 * self.N],
        )

    def essvi_iv(self, rho, theta_1, a, c):
        theta, rho, psi = self.mignone_parametrization_inv(rho, theta_1, a, c)
        data_theta = np.array(theta)[self.T_order]
        data_rho = np.array(rho)[self.T_order]
        data_psi = np.array(psi)[self.T_order]
        return (
            essvi_sigma(self.raw_T, self.k, data_theta, data_rho, data_psi),
            data_theta,
            data_rho,
            data_psi,
        )

    def essvi_iv_rmse(self, x):
        rho, theta_1, a, c = self._unpack(x)
        model_iv, _, _, _ = self.essvi_iv(rho, theta_1, a, c)
        return iv_rmse(model_iv, self.mkt_iv, self.weights)

    # ------------------------------------------------------------------
    # Warm-start grid
    # ------------------------------------------------------------------

    # (rho_lo, rho_hi, c_init) — c_init informed by essvi_bounds.py:
    #   SW p50=0.20, MW/LW p50=0.08; high-c cases (butterfly-pinned) need c≈0.40+
    _STARTS = [
        (-0.5, -0.3, 0.20),
        (-0.7, -0.4, 0.08),
        (-0.3, -0.1, 0.05),
        (-0.6, -0.5, 0.40),
        ( 0.0,  0.3, 0.10),
    ]

    # ------------------------------------------------------------------
    # Corbetta warm-start conversion
    # ------------------------------------------------------------------

    def _corbetta_to_x0(
        self,
        corbetta_theta: np.ndarray,
        corbetta_rho: np.ndarray,
        corbetta_psi: np.ndarray,
        a_bound,
    ) -> np.ndarray:
        """
        Convert Corbetta (theta_atm, rho, psi) — one value per slice in self.T
        order — into a Mignone x0 = [rho, theta_1, a_2..a_N, c_1..c_N].

        c_i is recovered via the iterative C_psi/A_psi inversion of the Mignone
        parametrization. Values that land outside [eps, 1-eps] are clipped.
        """
        rho = np.clip(corbetta_rho, ESSVI_BOUNDS_RHO[0], ESSVI_BOUNDS_RHO[1])
        theta = corbetta_theta.copy()

        p = np.array([
            max(
                (1.0 + rho[i - 1]) / (1.0 + rho[i]),
                (1.0 - rho[i - 1]) / (1.0 - rho[i]),
            )
            for i in range(1, self.N)
        ])

        theta_1 = float(np.clip(theta[0], ESSVI_BOUNDS_THETA[0], ESSVI_BOUNDS_THETA[1]))
        a = np.maximum(theta[1:] - theta[:-1] * p, a_bound[0])

        f_bf = np.minimum(4.0 / (1.0 + np.abs(rho)), 2.0 * np.sqrt(theta / (1.0 + np.abs(rho))))

        # Iterative inversion: recover c_i from Corbetta psi_i
        c = np.empty(self.N)
        C0 = min([f_bf[0]] + [f_bf[j] / np.prod(p[:j]) for j in range(1, self.N)])
        A0 = 0.0
        if C0 > A0:
            c[0] = float(np.clip((corbetta_psi[0] - A0) / (C0 - A0), ESSVI_EPS, 1.0 - ESSVI_EPS))
        else:
            c[0] = 0.5
        psi_prev = [c[0] * (C0 - A0) + A0]

        for i in range(1, self.N):
            backward_ceil = psi_prev[-1] * theta[i] / theta[i - 1]
            Ci = min(
                [backward_ceil, f_bf[i]]
                + [f_bf[j] / np.prod(p[i:j]) for j in range(i + 1, self.N)]
            )
            Ai = psi_prev[-1] * p[i - 1]
            if Ci > Ai:
                c[i] = float(np.clip(
                    (corbetta_psi[i] - Ai) / (Ci - Ai), ESSVI_EPS, 1.0 - ESSVI_EPS
                ))
            else:
                c[i] = 0.5
            psi_prev.append(c[i] * (Ci - Ai) + Ai)

        return np.concatenate([rho, [theta_1], a, c])

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibration(self, a_bound=ESSVI_BOUNDS_A, use_de=False,
                    corbetta_seed=None, prev_day_seed=None,
                    rmse_de_threshold=None):
        theta_1 = self.theta_raw_approx[0]
        p_init = np.ones(self.N - 1)
        a = np.maximum(
            self.theta_raw_approx[1:] - self.theta_raw_approx[:-1] * p_init,
            a_bound[0],
        )
        a_upper = adaptive_upper_bound(a, base_bound=a_bound[1])
        bounds = (
            [ESSVI_BOUNDS_RHO] * self.N
            + [ESSVI_BOUNDS_THETA]
            + [(a_bound[0], a_upper)] * (self.N - 1)
            + [ESSVI_BOUNDS_C] * self.N
        )

        best_res = None

        def _opt(x0):
            return minimize(
                self.essvi_iv_rmse,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": ESSVI_OPTI_MAX_ITER, "ftol": ESSVI_OPTI_TOL},
            )

        def _update(res):
            nonlocal best_res
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        # 1. Corbetta warm start
        if corbetta_seed is not None:
            _update(_opt(self._corbetta_to_x0(*corbetta_seed, a_bound)))

        # 2. Previous-day warm start (same conversion)
        if prev_day_seed is not None:
            _update(_opt(self._corbetta_to_x0(*prev_day_seed, a_bound)))

        # 3. Fixed grid starts
        for rho_lo, rho_hi, c_init in self._STARTS:
            rho = np.linspace(rho_lo, rho_hi, self.N)
            c = np.full(self.N, c_init)
            x0 = np.concatenate([rho, [theta_1], a, c])
            _update(_opt(x0))

        # 4. DE as last fallback — triggered explicitly or when fit exceeds threshold
        if (rmse_de_threshold is not None
                and best_res is not None
                and best_res.fun > rmse_de_threshold):
            use_de = True

        if use_de:
            de_res = differential_evolution(
                self.essvi_iv_rmse,
                bounds,
                maxiter=ESSVI_DE_MAX_ITER,
                popsize=ESSVI_DE_POPSIZE,
                tol=ESSVI_DE_TOL,
                seed=42,
                workers=1,
            )
            _update(_opt(de_res.x))

        rho_opt, theta_1_opt, a_opt, c_opt = self._unpack(best_res.x)
        theta, rho, psi = self.mignone_parametrization_inv(
            rho_opt, theta_1_opt, a_opt, c_opt
        )
        return theta, rho, psi, float(best_res.fun), c_opt

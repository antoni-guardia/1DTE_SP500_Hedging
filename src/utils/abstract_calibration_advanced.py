import numpy as np
from scipy.optimize import minimize, differential_evolution


class RegimeCalibrator:
    def __init__(
        self,
        objective,
        bounds,
        max_iter=100,
        tol=1e-6,
        poor_fit_threshold=1e-2,
        seed=None,
        n_days_check=None,
        global_tol=1e-4,
        param_tol=0.05,
        lookback=10,
        binary_steps=4,
    ):
        self.objective = objective
        self.bounds = bounds
        self.max_iter = max_iter
        self.tol = tol
        self.poor_fit_threshold = poor_fit_threshold
        self.seed = seed

        # DE logic
        self.n_days_check = n_days_check
        self.global_tol = global_tol
        self.param_tol = param_tol

        # regime detection
        self.lookback = lookback
        self.binary_steps = binary_steps

    # --------------------------------------------------
    # Core calibration (one day)
    # --------------------------------------------------
    def calibrate_day(self, args, x0, day):
        rmse = np.inf

        # --- Local optimization ---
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
            x_local = res_local.x
        else:
            x_local = None

        # --- Decide whether to run DE ---
        run_global = x0 is None or rmse > self.poor_fit_threshold

        if self.n_days_check is not None and day % self.n_days_check == 0:
            run_global = True

        if not run_global:
            return x_local, rmse, False  # no DE triggered

        # --- DE optimization ---
        res_global = differential_evolution(
            self.objective,
            bounds=self.bounds,
            args=args,
            maxiter=self.max_iter,
            tol=self.tol,
            seed=self.seed,
        )

        if x_local is None:
            return res_global.x, res_global.fun, True

        # --- Compare solutions ---
        denom = np.maximum(np.abs(x_local), 1e-8)
        rel_dist = np.linalg.norm((res_global.x - x_local) / denom)
        rmse_improvement = rmse - res_global.fun

        accept_DE = (rmse_improvement > self.global_tol) and (rel_dist > self.param_tol)

        if accept_DE:
            return res_global.x, res_global.fun, True
        else:
            return x_local, rmse, False

    # --------------------------------------------------
    # Binary search for regime switch
    # --------------------------------------------------
    def find_regime_switch(self, args_by_day, x_by_day, day_start, day_end):
        left = day_start
        right = day_end
        best_day = day_end

        # Use final DE solution as reference (more stable)
        x_ref = x_by_day[day_end]

        for _ in range(self.binary_steps):
            if right - left <= 1:
                break

            mid = (left + right) // 2
            args = args_by_day[mid]
            x0 = x_by_day[mid]

            # --- local ---
            res_local = minimize(
                self.objective,
                x0,
                args=args,
                method="L-BFGS-B",
                bounds=self.bounds,
                options={"maxiter": self.max_iter, "ftol": self.tol},
            )

            rmse_local = res_local.fun

            # --- evaluate reference (DE solution from end) ---
            rmse_ref = self.objective(x_ref, *args)

            denom = np.maximum(np.abs(res_local.x), 1e-8)
            rel_dist = np.linalg.norm((x_ref - res_local.x) / denom)
            rmse_improvement = rmse_local - rmse_ref

            accept_DE = (rmse_improvement > self.global_tol) and (
                rel_dist > self.param_tol
            )

            if accept_DE:
                best_day = mid
                right = mid
            else:
                left = mid

        return best_day

    # --------------------------------------------------
    # Full calibration over time
    # --------------------------------------------------
    def fit(self, args_by_day, x0_init):
        n_days = len(args_by_day)

        x_by_day = [None] * n_days
        rmse_by_day = [None] * n_days

        x_prev = x0_init

        for day in range(n_days):
            args = args_by_day[day]

            x_new, rmse, used_DE = self.calibrate_day(args, x_prev, day)

            x_by_day[day] = x_new
            rmse_by_day[day] = rmse

            # --- Case A: DE accepted → possible regime change ---
            if used_DE and day > 0:
                day_start = max(0, day - self.lookback)

                switch_day = self.find_regime_switch(
                    args_by_day,
                    x_by_day,
                    day_start,
                    day,
                )

                # --- Recompute forward from switch_day ---
                x_prev = x_by_day[switch_day]

                for t in range(switch_day, day + 1):
                    x_prev, rmse, _ = self.calibrate_day(args_by_day[t], x_prev, t)
                    x_by_day[t] = x_prev
                    rmse_by_day[t] = rmse

            else:
                x_prev = x_new

        return x_by_day, rmse_by_day

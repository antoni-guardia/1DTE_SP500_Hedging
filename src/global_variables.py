import pandas as pd

# ---------------------------------------------
# SAMPLE
# ---------------------------------------------
# date whole sample
DATE_INIT = pd.to_datetime("2022-01-01")
DATE_END = pd.to_datetime("2025-08-29")

# dates for small sample (2 months)
DATE_INIT_SS = pd.to_datetime("2025-07-01")
DATE_END_SS = pd.to_datetime("2025-08-29")

# date init NSDE
DATE_INIT_NSDE = pd.to_datetime("2021-01-01")

# random seed
N_SEED = 1714

# ---------------------------------------------
# CALIBRATION PARAMETERS
# ---------------------------------------------
CAL_TOL = 1e-6  # error tolerance
CAL_MAX_ITER = 50  # NR maximum iterations
CAL_SIGMA_INIT = 0.2  # NR init IV point
CAL_MIN_IV = 1e-4  # minimum IV to be found
CAL_MAX_IV = 5.0  # maximum IV to be found
CAL_BIS_N = 100  # bisection maximum iteration
CAL_MIN_VEGA = 1e-10

POOR_FIT_THRESHOLD = 0.05

# ---------------------------------------------
# SVI MODEL
# ---------------------------------------------

SVI_SIGMA_MIN = 0.005
SVI_SIGMA_MAX = 1
SVI_RESTARTS_INIT = 2
SVI_RESTARTS_EXTRA = 3
SVI_AGREE_TOL = 1e-3
SVI_MAX_ITER = 300
SVI_N_JOBS = -1  # -1 = all cores
SVI_DURRLEMAN_NGRID = 2000
SVI_EPS_BOUND = 1e-10
SVI_PARAM_AGREE_TOL = 1e-3


# ---------------------------------------------
# MERTON MODEL
# ---------------------------------------------

# Merton pricing
MERTON_N_SUM = 50  # sum terms of merton pricing

# Merton parameter calibration
MERTON_BOUNDS = [
    (0.01, 1.0),  # sigma: diffusion vol
    (0.01, 10.0),  # lambda_j: jump intensity
    (-0.8, 0.2),  # mu_j: mean jump size
    (0.01, 0.8),  # delta_j: jump vol
]
MERTON_OPTI_MAX_ITER = 1000
MERTON_OPTI_TOL = 1e-6
MERTON_DE_MAX_ITER = 3000
MERTON_DE_TOL = 1e-6

# Shared budget for degeneracy-triggered DE (Merton and Bates)
DEGENERACY_DE_POPSIZE_FACTOR = 15
BATES_DEGENERACY_DE_MAX_ITER = 3000

# ---------------------------------------------
# HESTON MODEL
# ---------------------------------------------

# Heston pricing
HESTON_N_SUM = 4096
HESTON_N_DE = 512
HESTON_L = 16

# Heston Parameter Calibration
HESTON_BOUNDS = [
    (0.01, 4.0),  # sigma (vol-of-vol / nu)
    (0.10, 20.0),  # kappa (mean-reversion speed)
    (5e-4, 0.5),  # theta (long-run variance)
    (-0.95, 0.95),  # rho (correlation)
    (5e-4, 1.0),  # v0 (initial variance)
]
HESTON_OPTI_MAX_ITER = 500  # L-BFGS-B polish iterations
HESTON_DE_MAX_ITER = 500
HESTON_OPTI_TOL = 1e-8  # L-BFGS-B convergence tolerance
HESTON_DE_TOL = 1e-6  # DE early-stop: std_f <= tol * |mean_f|

# ---------------------------------------------
# BATES MODEL
# ---------------------------------------------

# Bates pricing
BATES_L = 16
BATES_N_SUM = 4096
BATES_N_DE = 512

# Bates Parameter Calibration
BATES_BOUNDS = [
    (1e-4, 0.25),  # v_0
    (0.1, 20.0),  # kappa  (per business time)
    (1e-4, 0.25),  # theta
    (0.01, 5.0),  # nu (vol-of-vol)
    (-0.99, 0.0),  # rho   (equity sign restriction)
    (0.0, 5.0),  # lambda (jumps/year, business time)
    (-0.5, 0.1),  # mu_J
    (1e-3, 0.5),  # sigma_J
]
BATES_OPTI_MAX_ITER = 500
BATES_OPTI_TOL = 1e-8
BATES_DE_MAX_ITER = 300
BATES_DE_TOL = 1e-6  # relative tolerance on population stdev
BATES_DE_POPSIZE = 20  # per-parameter
BATES_DE_MUTATION = (0.5, 1.5)  # dithered
BATES_DE_RECOMBINATION = 0.9
BATES_DE_POLISH = False  # do the L-BFGS-B polish yourself with BATES_OPTI_*
BATES_DE_WORKERS = -1  # parallel across population

# ---------------------------------------------
# ESSVI MODEL (Mingone parametrization)
# ---------------------------------------------

ESSVI_EPS       = 1e-4   # boundary tolerance for rho and c (range ~ [-1,1] and [0,1])
ESSVI_THETA_MIN = 1e-7   # minimum ATM total variance (sigma=0.10, T=1/252 ~ 4e-5)
ESSVI_A_MIN     = 1e-8   # a_i lower bound — near 0; must be > 0 for open interval

# rho: correlation per maturity slice, strictly inside (-1, 1)
ESSVI_BOUNDS_RHO = (-1 + ESSVI_EPS, 1 - ESSVI_EPS)
# theta_1: ATM total variance of the shortest maturity
ESSVI_BOUNDS_THETA = (ESSVI_THETA_MIN, 2.0)
# a_i: inter-slice calendar-spread increment; lower bound near 0 (true constraint is a >= 0)
# upper bounds are base values — adaptive_upper_bound doubles if initialisation exceeds them
# Set to ~2× the empirical max observed across 2022-2025 (essvi_a_bounds.py diagnostic):
#   SW max=0.00107, MW max=0.00154, LW max=0.039
ESSVI_BOUNDS_A_SW = (ESSVI_A_MIN, 0.002)  # SW (DTE <= 7)
ESSVI_BOUNDS_A_MW = (ESSVI_A_MIN, 0.003)  # MW (DTE <= 30)
ESSVI_BOUNDS_A_LW = (ESSVI_A_MIN, 0.05)   # LW (DTE <= 90) — kept; max observed 0.039
ESSVI_BOUNDS_A_BY_DTE = {
    7: ESSVI_BOUNDS_A_SW,
    30: ESSVI_BOUNDS_A_MW,
    90: ESSVI_BOUNDS_A_LW,
}
ESSVI_BOUNDS_A = ESSVI_BOUNDS_A_SW  # default (overridden by CLI per window)
# c_i: psi fraction, strictly inside (0, 1)
# Empirical distribution 2022-2025 (essvi_bounds.py diagnostic):
#   SW p50=0.198, p95=1.00 (8.5% at ceiling — psi pinned at butterfly bound, expected)
#   MW p50=0.080, p95=0.609
#   LW p50=0.077, p95=0.178
# Lower bound rarely binding (p1 ≈ 0.02 across all windows); upper is legitimate constraint.
ESSVI_BOUNDS_C = (ESSVI_EPS, 1 - ESSVI_EPS)

# IV-RMSE thresholds for automatic DE fallback (per DTE window)
ESSVI_DE_RMSE_THRESHOLD = {
    7:  0.020,   # SW: trigger DE if best L-BFGS-B RMSE > 2.0 pp
    30: 0.040,   # MW: > 4.0 pp
    90: 0.045,   # LW: > 4.5 pp
}

ESSVI_OPTI_MAX_ITER = 2000
ESSVI_OPTI_TOL = 1e-10

ESSVI_DE_MAX_ITER = 1000
ESSVI_DE_POPSIZE = 15     # per-parameter
ESSVI_DE_TOL = 1e-7       # relative std tolerance

# ---------------------------------------------
# CORBETTA eSSVI MODEL
# ---------------------------------------------
CORBETTA_ANCHOR_T_MIN      = 8 / 252   # smallest T eligible as anchor (8 business days)
CORBETTA_K_TOL             = 0.05      # maximum |k*| accepted as near-ATM anchor strike
CORBETTA_RHO_SAMPLE_N      = 50        # coarse rho grid size for outer Brent initialisation
CORBETTA_RHO_SAMPLE_A      = -0.8      # concentrated-region lower bound (typical SPX skew)
CORBETTA_RHO_SAMPLE_B      = -0.3      # concentrated-region upper bound
CORBETTA_RHO_DENSITY_RATIO = 5         # density ratio inside vs outside the concentrated region
CORBETTA_PSI_MIN           = 1e-8      # minimum psi for butterfly feasibility / Brent lower bound
CORBETTA_PRECISION         = 1e-6      # xatol for all Brent (inner psi + outer rho) solves

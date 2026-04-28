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
# CALLIBRATION PARAMETERS
# ---------------------------------------------
CAL_TOL = 1e-6  # error tolerance
CAL_MAX_ITER = 50  # NR maximum iterations
CAL_SIGMA_INIT = 0.2  # NR init IV point
CAL_MIN_IV = 1e-4  # minimum IV to be found
CAL_MAX_IV = 5.0  # maximum IV to be found
CAL_BIS_N = 100  # bisection maximum iteration
CAL_MIN_VEGA = 1e-10

POOR_FIT_THRESHOLD = 0.02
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
MERTON_N_SUM = 20  # sum terms of merton pricing

# Merton parameter calibration
MERTON_BOUNDS = [
    (0.01, 1.0),  # sigma: diffusion vol
    (0.01, 10.0),  # lambda_j: jump intensity
    (-0.8, 0.2),  # mu_j: mean jump size
    (0.01, 0.8),  # delta_j: jump vol
]
MERTON_OPTI_MAX_ITER = 1000
MERTON_OPTI_TOL = 1e-6

# ---------------------------------------------
# HESTON MODEL
# ---------------------------------------------

# Heston pricing
HESTON_N_SUM = 120
HESTON_L = 12

# Heston Parameter Calibration
HESTON_BOUNDS = None
HESTON_OPTI_MAX_ITER = None
HESTON_OPTI_TOL = None

from src.stochastic_models.merton.characteristic_function import jd_cf
from src.stochastic_models.heston.characteristic_function import sv_cf


def svj_cf(u, F, K, T, lambda_j, mu_j, delta_j, v0, kappa, theta, sigma, rho):

    return jd_cf(u, T, lambda_j, mu_j, delta_j) * sv_cf(
        u, F, K, T, v0, kappa, theta, sigma, rho
    )

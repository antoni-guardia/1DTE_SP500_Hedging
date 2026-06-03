import numpy as np

_DIAG_KGRID = np.linspace(-5, 5, 5000)


def essvi_w(k, theta, rho, psi):
    return 0.5 * (
        theta
        + rho * psi * k
        + np.sqrt((psi * k + theta * rho) ** 2 + theta**2 * (1 - rho**2))
    )


def essvi_sigma(T, k, theta, rho, psi):
    return np.sqrt(essvi_w(k, theta, rho, psi) / T)


# -----------------------------------------------------------------------
# Butterfly diagnostics (not used during calibration)
# -----------------------------------------------------------------------

def _g_on_grid(theta, rho, phi, k_grid):
    """Dupire g(k) with closed-form derivatives. phi = psi/theta."""
    S   = np.sqrt((phi * k_grid + rho) ** 2 + 1.0 - rho ** 2)
    w   = theta / 2.0 * (1.0 + rho * phi * k_grid + S)
    wp  = theta * phi / 2.0 * (rho + (phi * k_grid + rho) / S)
    wpp = theta * phi ** 2 * (1.0 - rho ** 2) / (2.0 * S ** 3)
    w   = np.maximum(w, 1e-15)
    return (1.0 - k_grid * wp / (2.0 * w)) ** 2 - wp ** 2 / 4.0 * (1.0 / w + 0.25) + wpp / 2.0


def g_min_essvi(theta, rho, phi, k_grid=_DIAG_KGRID):
    """Min of Dupire g(k) for one slice. phi = psi/theta."""
    return float(_g_on_grid(theta, rho, phi, k_grid).min())


def g_min_essvi_adaptive(theta, rho, phi):
    """g_min with adaptive grid dense near k* = -rho/phi."""
    k_star  = -rho / max(abs(phi), 1.0)
    k_local = k_star + np.linspace(-0.05, 0.05, 1000)
    k_grid  = np.unique(np.concatenate([k_local, np.linspace(-5.0, 5.0, 200)]))
    return float(_g_on_grid(theta, rho, phi, k_grid).min())
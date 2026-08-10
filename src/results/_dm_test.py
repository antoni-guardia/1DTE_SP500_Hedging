import math
import numpy as np

from src.results.hedge_tables import _nw_var_of_mean


def dm_stat(diff, min_lag=1):
    """Mean, one-sided NW-HAC DM t-stat, and N for a daily paired-difference series."""
    d = np.asarray(diff, float)
    d = d[~np.isnan(d)]
    S = d.size
    if S < 4:
        return np.nan, np.nan, S
    lag = max(min_lag, int(np.floor(4.0 * (S / 100.0) ** (2.0 / 9.0))))
    var = _nw_var_of_mean(d, lag)
    if not (var > 0):
        return float(d.mean()), np.nan, S
    return float(d.mean()), float(d.mean()) / math.sqrt(var), S


def stars_one_sided(t, thresholds=(1.645, 1.960, 2.576)):
    """Stars only when t < 0 (first/row series significantly lower)."""
    if not np.isfinite(t) or t >= 0:
        return ""
    a = abs(t)
    lo, mid, hi = thresholds
    return "***" if a > hi else "**" if a > mid else "*" if a > lo else ""


def two_sided_p(t):
    if not np.isfinite(t):
        return np.nan
    return math.erfc(abs(t) / math.sqrt(2.0))


def holm_bonferroni(pvals):
    """Holm-Bonferroni step-down correction, adjusted p-values in original order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [np.nan] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        raw = (m - rank) * pvals[i]
        running_max = max(running_max, raw)
        adj[i] = min(running_max, 1.0)
    return adj

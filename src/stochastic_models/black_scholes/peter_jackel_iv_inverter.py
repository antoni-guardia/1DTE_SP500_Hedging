from lets_be_rational import implied_volatility_from_a_transformed_rational_guess
import numpy as np


def peter_jackel_iv_inverter(
    price,
    F,
    K,
    T,
    r,
    option_type,
):
    """
    Implied volatility using Peter Jäckel's Let's Be Rational algorithm.
    Matches interface of iv_from_price.
    """
    if price <= 0 or T <= 0:
        return np.nan

    disc = np.exp(-r * T)

    intrinsic = (
        max(disc * (F - K), 0.0) if option_type == "call" else max(disc * (K - F), 0.0)
    )

    if price <= intrinsic + 1e-12:
        return np.nan

    try:
        undiscounted_price = price / disc
        flag = 1.0 if option_type == "call" else -1.0

        iv = implied_volatility_from_a_transformed_rational_guess(
            float(undiscounted_price),
            float(F),
            float(K),
            float(T),
            flag,
        )

        return iv if np.isfinite(iv) and iv > 0 else np.nan

    except Exception:
        return np.nan


def peter_jackel_iv_inverter_vec(prices, F, K, T, r, option_types):
    """
    Vectorized IV inversion using Let's Be Rational.

    Returns
    -------
    ivs : np.ndarray
        Implied volatilities; NaN where inversion failed.

    below_intrinsic : np.ndarray[bool]
        Vector Bools, True if value is inferior to intrinsic price.
    """
    prices = np.asarray(prices, dtype=float)
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    is_call = np.asarray(option_types) == "call"

    disc = np.exp(-r * T)

    intrinsic = np.where(
        is_call,
        np.maximum(disc * (F - K), 0.0),
        np.maximum(disc * (K - F), 0.0),
    )

    positive_finite = (prices > 0) & np.isfinite(prices)
    below_intrinsic = positive_finite & (prices <= intrinsic + 1e-12)
    valid = positive_finite & (prices > intrinsic + 1e-12)

    result = np.full(len(prices), np.nan, dtype=float)

    if not np.any(valid):
        return result, below_intrinsic

    idx = np.where(valid)[0]

    undisc_prices = prices[idx] / disc[idx]
    Fi = F[idx]
    Ki = K[idx]
    Ti = T[idx]
    flags = np.where(is_call[idx], 1.0, -1.0)

    for j, i in enumerate(idx):
        try:
            iv = implied_volatility_from_a_transformed_rational_guess(
                float(undisc_prices[j]),
                float(Fi[j]),
                float(Ki[j]),
                float(Ti[j]),
                flags[j],
            )

            if np.isfinite(iv) and iv > 0:
                result[i] = iv

        except Exception:
            pass

    return result, below_intrinsic

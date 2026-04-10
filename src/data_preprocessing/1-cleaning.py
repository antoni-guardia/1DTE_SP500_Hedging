# %%
import pandas as pd
import numpy as np
from scipy.stats import norm


def bs_vega_vec(F, K, tau, sigma, r):
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * tau) / (sigma * sqrt_tau)
    return F * np.exp(-r * tau) * norm.pdf(d1) * sqrt_tau

def compute_synthetic_forward(group):
    if group.empty:
        return np.nan

    # Use OptionMetrics forward as reference to find ATM strike
    f_om = group['fwd_price_table'].iloc[0]
    if np.isnan(f_om):
        return np.nan

    tau = group['tau'].iloc[0]
    r = group['rf_rate'].iloc[0]
    if np.isnan(tau) or tau <= 0 or np.isnan(r):
        return np.nan

    calls = group[group['cp_flag'] == 'C']
    puts = group[group['cp_flag'] == 'P']

    if calls.empty or puts.empty:
        return np.nan

    # Find available strikes that have both a call and a put
    common_strikes = np.intersect1d(calls['strike_price'].values,
                                     puts['strike_price'].values)
    if len(common_strikes) == 0:
        return np.nan

    # ATM strike: closest to OptionMetrics forward
    atm_idx = np.argmin(np.abs(common_strikes - f_om))
    K_star = common_strikes[atm_idx]

    C_star = calls.loc[calls['strike_price'] == K_star, 'mid_price'].values
    P_star = puts.loc[puts['strike_price'] == K_star, 'mid_price'].values

    if len(C_star) == 0 or len(P_star) == 0:
        return np.nan

    C_star, P_star = C_star[0], P_star[0]

    if C_star <= 0 or P_star <= 0:
        return np.nan

    F_synth = K_star + (C_star - P_star) * np.exp(r * tau)

    if F_synth <= 0:
        return np.nan
    if abs(F_synth - f_om) / f_om > 0.10:
        return np.nan

    return F_synth

def load_data(path='data/merged/spx_options.parquet'):

    op = pd.read_parquet(path)

    op['date'] = pd.to_datetime(op['date'])
    op['exdate'] = pd.to_datetime(op['exdate'])

    # Recompute to be safe
    op['dte'] = (op['exdate'] - op['date']).dt.days
    op['tau'] = op['dte'] / 365.0

    n_raw = len(op)
    print(f"  Raw records: {n_raw:,}")
    return op, n_raw

def apply_basic_filters(op):

    n_before = len(op)

    # DTE >= 1
    op = op[op['dte'] >= 1].copy()
    print(f"  After DTE >= 1:              {len(op):>10,}  (dropped {n_before - len(op):,})")
    n_before = len(op)

    # Drop missing / non-positive implied volatility
    op = op[op['impl_volatility'].notna() & (op['impl_volatility'] > 0)].copy()
    print(f"  After IV filter:             {len(op):>10,}  (dropped {n_before - len(op):,})")
    n_before = len(op)

    # Drop zero or missing bid
    op = op[op['best_bid'].notna() & (op['best_bid'] > 0)].copy()
    print(f"  After bid > 0:               {len(op):>10,}  (dropped {n_before - len(op):,})")
    n_before = len(op)

    # Drop missing risk-free rate
    op = op[op['rf_rate'].notna()].copy()
    print(f"  After rf_rate filter:        {len(op):>10,}  (dropped {n_before - len(op):,})")
    n_before = len(op)

    # Mid-price (recompute to be safe)
    op['mid_price'] = (op['best_bid'] + op['best_offer']) / 2.0

    # Absolute price floor
    op = op[op['mid_price'] >= 0.10].copy()
    print(f"  After mid >= $0.10:          {len(op):>10,}  (dropped {n_before - len(op):,})")
    n_before = len(op)

    # Relative bid-ask spread filter
    op['rel_spread'] = (op['best_offer'] - op['best_bid']) / op['mid_price']
    op = op[op['rel_spread'] <= 0.50].copy()
    print(f"  After rel_spread <= 0.50:    {len(op):>10,}  (dropped {n_before - len(op):,})")

    return op

def compute_forwards(op):

    n_before = len(op)

    fwd_map = (
        op.groupby(['date', 'exdate'])
        .apply(compute_synthetic_forward, include_groups=False)
        .rename('fwd_synth')
        .reset_index()
    )

    # Drop groups where forward computation failed
    n_failed = fwd_map['fwd_synth'].isna().sum()
    if n_failed > 0:
        print(f"  WARNING: {n_failed:,} (date, exdate) groups dropped — synthetic forward could not be computed")
    fwd_map = fwd_map[fwd_map['fwd_synth'].notna()]

    op = op.merge(fwd_map, on=['date', 'exdate'], how='inner')

    # Cross-check against OptionMetrics forward
    has_om_fwd = op['fwd_price_table'].notna() & (op['fwd_price_table'] > 0)
    op['fwd_deviation'] = np.nan
    op.loc[has_om_fwd, 'fwd_deviation'] = (
        np.abs(op.loc[has_om_fwd, 'fwd_synth'] - op.loc[has_om_fwd, 'fwd_price_table'])
        / op.loc[has_om_fwd, 'fwd_price_table']
    )
    big_dev = op[op['fwd_deviation'] > 0.02]
    n_large_dev = len(big_dev)
    if n_large_dev > 0:
        print(f"  WARNING: {n_large_dev:,} records with |F_synth - F_OM| / F_OM > 2%")
        by_dte = big_dev.groupby('dte').size().sort_index().head(20)
        for dte_val, cnt in by_dte.items():
            print(f"    DTE = {dte_val:>4d}: {cnt:>6,} records")
        by_date = big_dev.groupby('date').size()
        print(f"    Affected days — total: {by_date.shape[0]}, "
              f"mean/day: {by_date.mean():.1f}, max/day: {by_date.max()}")
    n_no_om = (~has_om_fwd).sum()
    if n_no_om > 0:
        print(f"  INFO: {n_no_om:,} records with no OM forward for cross-check")
    print(f"  After forward computation:   {len(op):>10,}  (dropped {n_before - len(op):,})")

    # Recompute log-moneyness with synthetic forward
    op['log_moneyness'] = np.log(op['strike_price'] / op['fwd_synth'])

    return op

def filter_otm(op):

    n_before = len(op)

    otm_calls = (op['cp_flag'] == 'C') & (op['log_moneyness'] >= 0)
    otm_puts = (op['cp_flag'] == 'P') & (op['log_moneyness'] <= 0)
    op = op[otm_calls | otm_puts].copy()

    print(f"  After OTM filter:            {len(op):>10,}  (dropped {n_before - len(op):,})")
    return op

def filter_intrinsic(op):
   
    n_before = len(op)

    df = np.exp(-op['rf_rate'] * op['tau'])
    call_mask = op['cp_flag'] == 'C'
    put_mask = op['cp_flag'] == 'P'

    call_violation = call_mask & (op['mid_price'] > op['fwd_synth'] * df)
    put_violation = put_mask & (op['mid_price'] > op['strike_price'] * df)

    op = op[~(call_violation | put_violation)].copy()
    print(f"  After intrinsic bounds:      {len(op):>10,}  (dropped {n_before - len(op):,})")
    return op

def filter_wings(op):
   
    n_before = len(op)

    wing_bound = 3.0 * np.sqrt(op['tau'])
    op = op[np.abs(op['log_moneyness']) <= wing_bound].copy()

    print(f"  After wing bound:            {len(op):>10,}  (dropped {n_before - len(op):,})")
    return op

def compute_features(op):
    
    # Total implied variance
    op['total_var'] = op['impl_volatility']**2 * op['tau']

    # BS vega
    valid = (op['tau'] > 0) & (op['impl_volatility'] > 0)
    op['bs_vega'] = 0.0
    op.loc[valid, 'bs_vega'] = bs_vega_vec(
        op.loc[valid, 'fwd_synth'].values,
        op.loc[valid, 'strike_price'].values,
        op.loc[valid, 'tau'].values,
        op.loc[valid, 'impl_volatility'].values,
        op.loc[valid, 'rf_rate'].values
    )

    # Moneyness categories
    op['moneyness_ratio'] = op['strike_price'] / op['fwd_synth']
    op['moneyness_cat'] = pd.cut(
        op['moneyness_ratio'],
        bins=[0, 0.95, 0.98, 1.02, 1.05, np.inf],
        labels=['deep_otm_put', 'otm_put', 'atm', 'otm_call', 'deep_otm_call'],
        right=True
    )

    n_before = len(op)
    op = op[op['bs_vega'] > 1e-10].copy()
    n_dropped = n_before - len(op)
    if n_dropped > 0:
        print(f"  Dropped {n_dropped:,} near-zero vega contracts")

    return op

def split_datasets(op):
    """
    calibration_surface: all DTE >= 1 (full surface, including 1DTE slice)
    hedge_universe:      DTE == 1 only
    """
    calibration = op.copy()
    hedge = op[op['dte'] == 1].copy()
    return calibration, hedge

def print_diagnostics(op, calibration, hedge, n_raw):
    print("\n" + "=" * 65)
    print("CLEANING SUMMARY")
    print("=" * 65)
    print(f"  Raw records:                 {n_raw:>10,}")
    print(f"  After all filters:           {len(op):>10,}  ({len(op)/n_raw:.1%} retained)")
    print(f"  Calibration surface:         {len(calibration):>10,}")
    print(f"  Hedge universe (1DTE):       {len(hedge):>10,}")

    print(f"\n  Date range: {op['date'].min().date()} to {op['date'].max().date()}")
    print(f"  Trading days: {op['date'].nunique()}")

    print(f"\n  DTE distribution in calibration surface:")
    dte_counts = calibration.groupby('dte').size()
    for dte_val in [1, 2, 3, 5, 7, 14, 30, 60, 90, 180, 365]:
        if dte_val in dte_counts.index:
            print(f"    DTE = {dte_val:>4d}: {dte_counts[dte_val]:>8,} contracts")
    print(f"    ({len(dte_counts)} unique DTE values total)")

    if not hedge.empty:
        print(f"\n  Hedge universe (1DTE):")
        print(f"    Trading days: {hedge['date'].nunique()}")
        print(f"    Avg contracts/day: {len(hedge) / max(hedge['date'].nunique(), 1):.0f}")
        print(f"    K/F range: [{hedge['moneyness_ratio'].min():.4f}, "
              f"{hedge['moneyness_ratio'].max():.4f}]")
        print(f"    IV range:  [{hedge['impl_volatility'].min():.4f}, "
              f"{hedge['impl_volatility'].max():.4f}]")

        cat_counts = hedge['moneyness_cat'].value_counts().sort_index()
        print(f"\n    Moneyness distribution:")
        for cat, count in cat_counts.items():
            print(f"      {cat:>15s}: {count:>6,}  ({count/len(hedge):.1%})")

    # Forward deviation
    dev = op['fwd_deviation'].dropna()
    print(f"\n  Synthetic vs OptionMetrics forward ({len(dev):,} comparable records):")
    if len(dev) > 0:
        print(f"    Mean |dev|:   {dev.mean():.4%}")
        print(f"    Median:       {dev.median():.4%}")
        print(f"    95th pctl:    {dev.quantile(0.95):.4%}")
        print(f"    Max:          {dev.max():.4%}")
    else:
        print(f"    No OM forward prices available for comparison")

    # Quality flags
    print(f"\n  Quality checks:")
    print(f"    Zero/negative total_var: {(calibration['total_var'] <= 0).sum()}")


# %%
if __name__ == '__main__':

    op, n_raw = load_data('data/merged/spx_options.parquet')

    op = apply_basic_filters(op)
    op = compute_forwards(op)
    op = filter_otm(op)
    op = filter_intrinsic(op)
    op = filter_wings(op)
    op = compute_features(op)

    calibration, hedge = split_datasets(op)

    print_diagnostics(op, calibration, hedge, n_raw)

    # Save
    output_cols = [
        'secid', 'date', 'exdate', 'cp_flag', 'strike_price',
        'best_bid', 'best_offer', 'mid_price', 'impl_volatility',
        'volume', 'open_interest', 'optionid',
        'fwd_synth', 'rf_rate',
        'dte', 'tau', 'log_moneyness', 'total_var',
        'bs_vega', 'moneyness_ratio', 'moneyness_cat',
        'rel_spread', 'fwd_deviation'
    ]
    output_cols = [c for c in output_cols if c in calibration.columns]

    calibration[output_cols].to_parquet('data/cleaned/calibration_surface.parquet', index=False)
    hedge[output_cols].to_parquet('data/cleaned/hedge_universe.parquet', index=False)

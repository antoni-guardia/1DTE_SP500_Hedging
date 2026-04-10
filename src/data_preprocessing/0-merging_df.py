#%%
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d

if __name__ == '__main__':
    DATE = '2022-01-01'
    
    cols = ['secid', 'date', 'exdate', 'cp_flag', 'strike_price', 
            'best_bid', 'best_offer', 'impl_volatility', 'volume', 
            'open_interest', 'optionid', 'am_settlement', 'ss_flag',
            'delta', 'gamma', 'vega', 'theta',
            'symbol', 'exercise_style']
    
    # load options
    chunks = []
    for chunk in pd.read_csv('data/raw/df_options.csv', usecols=cols, chunksize=500_000):
        chunk['date'] = pd.to_datetime(chunk['date'])
        chunk['exdate'] = pd.to_datetime(chunk['exdate'])
        chunk = chunk[chunk['date'] >= DATE]
        if not chunk.empty:
            chunks.append(chunk)

    op = pd.concat(chunks, ignore_index=True)

    op['strike_price'] = op['strike_price'] / 1000
    op['dte'] = (op['exdate'] - op['date']).dt.days

    op = op[op['am_settlement'] == 0].copy()

    # load forward
    fwd = pd.read_csv('data/raw/df_forward.csv')
    fwd['date'] = pd.to_datetime(fwd['date'])
    fwd['expiration'] = pd.to_datetime(fwd['expiration'])

    fwd = fwd[fwd['date'] >= DATE]
    fwd = fwd[fwd['AMSettlement'] == 0].copy()

    fwd.rename(columns={
        'expiration': 'exdate',
        'ForwardPrice': 'fwd_price_table'
    }, inplace=True)

    # load zero coupond bond
    zc = pd.read_csv('data/raw/df_zcb.csv')
    zc['date'] = pd.to_datetime(zc['date'])
    zc = zc[zc['date'] >= DATE].copy()

    # merge forward & options
    op = op.merge(
        fwd[['date', 'exdate', 'fwd_price_table']],
        on=['date', 'exdate'],
        how='left'
    )
    date_dte = op[['date', 'dte']].drop_duplicates()

    # Interest rate interpolation
    results = []
    for dt, group in zc.groupby('date'):
        days = group['days'].values.astype(float)
        rates = group['rate'].values

        mask = ~np.isnan(rates)
        if mask.sum() < 2:
            continue

        f = interp1d(days[mask], rates[mask], kind='linear', fill_value='extrapolate')

        dtes = date_dte.loc[date_dte['date'] == dt, 'dte'].values.astype(float)
        if len(dtes) == 0:
            continue

        interp_rates = f(dtes)

        results.extend([
            {'date': dt, 'dte': d, 'rf_rate': r}
            for d, r in zip(dtes, interp_rates)
        ])

    rf_df = pd.DataFrame(results)

    # Merge options and forward with zero-coupond-bond
    op = op.merge(rf_df, on=['date', 'dte'], how='left')

    # compute mid price
    op['mid_price'] = (op['best_bid'] + op['best_offer']) / 2

    op.to_parquet('data/merged/spx_options.parquet', index=False)

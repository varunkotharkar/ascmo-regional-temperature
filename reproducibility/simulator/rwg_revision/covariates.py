"""Publication-aware covariate alignment and training-only standardization.

Without an explicit available_date, date + release_lag_days is an ASSUMPTION,
not proof of vintage-correct climate indices. No future value is backfilled.
"""
from pathlib import Path
import numpy as np
import pandas as pd


def load_covariates(csv_path, dates, names=None, release_lag_days=62,
                    availability_column='available_date'):
    frame = pd.read_csv(Path(csv_path))
    date_col = next((c for c in ('date', 'Date', 'DATE', 'time', 'month') if c in frame), None)
    if date_col is None:
        raise ValueError('Covariate CSV requires a date column (YYYY-MM-DD).')
    event = pd.to_datetime(frame[date_col], errors='raise', utc=True).dt.tz_localize(None)
    explicit = availability_column in frame
    if explicit:
        available = pd.to_datetime(frame[availability_column], errors='raise', utc=True).dt.tz_localize(None)
        if available.isna().any():
            raise ValueError('available_date must be populated for every CSV row.')
    else:
        if int(release_lag_days) < 0:
            raise ValueError('release_lag_days cannot be negative.')
        available = event + pd.to_timedelta(int(release_lag_days), unit='D')
    if event.isna().any():
        raise ValueError('Covariate dates cannot be missing.')
    reserved = {date_col, availability_column, 'region', 'year', 'month', 'vintage', 'vintage_date'}
    if names is None:
        names = [str(c) for c in frame.columns if c not in reserved and pd.api.types.is_numeric_dtype(frame[c])]
    names = list(names)
    if not names or len(set(names)) != len(names):
        raise ValueError('Select at least one uniquely named numeric covariate column.')
    missing = set(names) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing covariate columns: {sorted(missing)}')
    work = pd.DataFrame({c: pd.to_numeric(frame[c], errors='raise') for c in names})
    work['_available'] = available
    work['_event'] = event
    work = work.sort_values(['_available', '_event'], kind='stable')
    # Forward-fill only in publication chronology; never backfill leading gaps.
    work[names] = work[names].ffill()
    work = work.drop_duplicates('_available', keep='last')
    times = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).tz_localize(None)
    publish = work['_available'].to_numpy(dtype='datetime64[ns]')
    ix = np.searchsorted(publish, times.to_numpy(dtype='datetime64[ns]'), side='right') - 1
    raw = np.full((len(times), len(names)), np.nan, dtype=np.float64)
    valid = ix >= 0
    raw[valid] = work[names].to_numpy(dtype=np.float64)[ix[valid]]
    if np.isinf(raw).any():
        raise ValueError('Covariate CSV contains infinite values.')
    metadata = {
        'csv_path': str(Path(csv_path).resolve()), 'date_column': date_col,
        'availability_column': availability_column if explicit else None,
        'alignment': 'last published value with available_date <= observation date; no backfill',
        'release_lag_days_assumed': None if explicit else int(release_lag_days),
        'vintage_caveat': 'Availability alignment cannot remove historical revisions in a final-vintage series.',
        'names': names, 'missing_count_aligned': np.isnan(raw).sum(axis=0).tolist(),
        'first_available': str(publish[0]) if len(publish) else None,
        'leading_missing_handling': 'training mean imputation and training-selected missing indicators',
    }
    return raw, names, metadata


def standardize_training_covariates(raw, train_idx, names):
    """Return standardized columns, with missing indicators learned on train only.

    Entirely absent TRAIN columns are neutral zeros for the complete fold. This
    avoids exploiting a feature that did not exist when coefficients were fit.
    """
    raw = np.asarray(raw, dtype=np.float64)
    tr = np.asarray(train_idx, dtype=int)
    names = list(names)
    if raw.ndim != 2 or raw.shape[1] != len(names):
        raise ValueError('Covariate names and (T,q) values must agree.')
    missing = ~np.isfinite(raw)
    count = (~missing[tr]).sum(axis=0)
    mu = np.divide(np.where(missing[tr], 0., raw[tr]).sum(axis=0), count,
                   out=np.zeros(raw.shape[1]), where=count > 0)
    filled = np.where(missing, mu[None, :], raw)
    sd = np.std(filled[tr], axis=0)
    active = (count > 0) & (sd > 1e-10)
    sd = np.where(active, sd, 1.)
    scaled = (filled - mu) / sd
    scaled[:, ~active] = 0.
    indicators = np.where(missing[tr].any(axis=0) & (~missing[tr]).any(axis=0))[0]
    if len(indicators):
        ind = missing[:, indicators].astype(float)
        im = ind[tr].mean(axis=0)
        isc = np.maximum(ind[tr].std(axis=0), 1e-10)
        scaled = np.column_stack([scaled, (ind - im) / isc])
    else:
        im, isc = np.empty(0), np.empty(0)
    fitted_names = names + [names[j] + '__missing' for j in indicators]
    meta = {'raw_names': names, 'names': fitted_names, 'mean': mu.tolist(),
            'sd': sd.tolist(), 'active': active.tolist(), 'observed_train_count': count.tolist(),
            'missing_indicator_columns': indicators.tolist(),
            'indicator_mean': im.tolist(), 'indicator_sd': isc.tolist()}
    return scaled.astype(np.float32), fitted_names, meta

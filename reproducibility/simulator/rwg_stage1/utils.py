import os, json, datetime
import numpy as np
import pandas as pd


def mkdirp(path: str):
    os.makedirs(path, exist_ok=True)


def ts_tag():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_name(s: str):
    return "".join([c if c.isalnum() or c in ("-", "_") else "_" for c in str(s)])


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def df_to_latex(df: pd.DataFrame, path: str, index=False):
    try:
        latex = df.to_latex(index=index, float_format="%.4g")
        with open(path, "w") as f:
            f.write(latex)
    except Exception:
        # don't hard fail on LaTeX formatting issues
        pass

def make_expanding_year_splits(
    years: np.ndarray,
    first_test_year: int,
    end_year: int,
    test_years: int = 1,
    step_years: int = 1,
    min_train: int = 365 * 3,
):
    """
    Rolling-origin (expanding window) CV in calendar-year blocks.

    Fold with test-start year y:
      TRAIN = { t : year(t) <= y-1 }
      TEST  = { t : year(t) in [y, ..., y+test_years-1] }

    step_years: how far forward to move the origin each fold (usually 1 year)
    min_train: minimum number of observations in TRAIN (daily data => ~days)
    """
    years = np.asarray(years).astype(int)
    splits = []

    y = int(first_test_year)
    end_year = int(end_year)
    test_years = int(test_years)
    step_years = int(step_years)

    while (y + test_years - 1) <= end_year:
        y_te0 = y
        y_te1 = y + test_years - 1

        te_idx = np.where((years >= y_te0) & (years <= y_te1))[0]
        tr_idx = np.where(years <= (y_te0 - 1))[0]

        if len(tr_idx) >= int(min_train) and len(te_idx) > 0:
            splits.append((tr_idx, te_idx))

        y += step_years

    return splits

def make_rolling_prefix_splits(
    years: np.ndarray,
    train_years: int,
    test_years: int,
    start_year: int,
    end_year: int,
    min_train: int = 365 * 3
):
    """
    Rolling window CV:
      train = [y, ..., y+train_years-1]
      test  = [y+train_years, ..., y+train_years+test_years-1]
    """
    years = np.asarray(years).astype(int)
    uniq = np.sort(np.unique(years))

    splits = []
    for y0 in uniq:
        y_tr0 = y0
        y_tr1 = y0 + train_years - 1
        y_te0 = y0 + train_years
        y_te1 = y0 + train_years + test_years - 1
        if y_tr0 < start_year:
            continue
        if y_te1 > end_year:
            continue

        tr_idx = np.where((years >= y_tr0) & (years <= y_tr1))[0]
        te_idx = np.where((years >= y_te0) & (years <= y_te1))[0]

        if len(tr_idx) < min_train or len(te_idx) == 0:
            continue

        splits.append((tr_idx, te_idx))

    return splits


def pick_pixel_subset(D: int, m: int, seed: int = 0):
    m = min(int(m), int(D))
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(D, size=m, replace=False))


# ---------------------------
# Bootstrap utilities (year-block resampling)
# ---------------------------
def year_blocks(years: np.ndarray, idx: np.ndarray):
    years = np.asarray(years, dtype=int)
    idx = np.asarray(idx, dtype=int)
    yuniq = np.unique(years[idx])
    blocks = [idx[years[idx] == y] for y in yuniq]
    return yuniq, blocks

def bootstrap_year_blocks_stat(years: np.ndarray, idx: np.ndarray, B: int, seed: int, stat_fn):
    """Resample whole years (blocks) with replacement; return stats list."""
    rng = np.random.default_rng(int(seed))
    yuniq, blocks = year_blocks(years, idx)
    if len(blocks) == 0:
        return []
    stats = []
    for b in range(int(B)):
        pick = rng.integers(0, len(blocks), size=len(blocks))
        samp_idx = np.concatenate([blocks[i] for i in pick])
        stats.append(stat_fn(samp_idx))
    return stats

def ci_from_bootstrap(samples: np.ndarray, level: float = 0.95):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.size == 0:
        return (np.nan, np.nan, np.nan)
    lo = np.quantile(samples, (1.0 - level) / 2.0)
    hi = np.quantile(samples, 1.0 - (1.0 - level) / 2.0)
    return (float(np.mean(samples)), float(lo), float(hi))

import numpy as np


# ------------------------------------------------------------
# Coverage from ensemble
# ------------------------------------------------------------
def coverage_from_ensemble(ens: np.ndarray, y_true: np.ndarray, levels=(0.5, 0.8, 0.9, 0.95)):
    """
    ens: (n_mc, D)
    y_true: (D,)
    Returns dict: cov_50, cov_80, ...
    """
    out = {}
    for a in levels:
        lo = np.quantile(ens, (1 - a) / 2, axis=0)
        hi = np.quantile(ens, 1 - (1 - a) / 2, axis=0)
        out[f"cov_{int(100 * a)}"] = float(np.mean((y_true >= lo) & (y_true <= hi)))
    return out


# ------------------------------------------------------------
# Energy score (subset)
# ------------------------------------------------------------
def energy_score_subset(ens: np.ndarray, y_true: np.ndarray):
    """
    ens: (n_mc, d)
    y_true: (d,)
    """
    n = ens.shape[0]
    term1 = np.mean(np.linalg.norm(ens - y_true[None, :], axis=1))
    # pairwise distances
    diffs = ens[:, None, :] - ens[None, :, :]
    term2 = 0.5 * np.mean(np.linalg.norm(diffs, axis=2))
    return float(term1 - term2)


# ------------------------------------------------------------
# Variogram score (subset)
# ------------------------------------------------------------
def variogram_score_subset(ens: np.ndarray, y_true: np.ndarray, p=0.5):
    """
    Simple isotropic variogram score on subset.
    ens: (n_mc, d)
    y_true: (d,)
    """
    d = y_true.shape[0]
    score = 0.0
    cnt = 0
    for i in range(d):
        for j in range(i + 1, d):
            g_true = np.abs(y_true[i] - y_true[j]) ** p
            g_ens = np.mean(np.abs(ens[:, i] - ens[:, j]) ** p)
            score += (g_ens - g_true) ** 2
            cnt += 1
    if cnt == 0:
        return np.nan
    return float(score / cnt)


# ------------------------------------------------------------
# Persistence MSE ratio
# ------------------------------------------------------------
def persistence_mse_ratio(ens: np.ndarray, y_true: np.ndarray, y0: np.ndarray):
    """
    Compare forecast vs persistence baseline y0.
    """
    mse_fore = np.mean((ens.mean(axis=0) - y_true) ** 2)
    mse_pers = np.mean((y0 - y_true) ** 2)
    if mse_pers <= 0:
        return np.nan
    return float(mse_fore / mse_pers)


# ---------------------------
# 1D ensemble scores (extremes diagnostics)
# ---------------------------

def crps_ensemble_1d(ens: np.ndarray, y: float) -> float:
    """CRPS for a scalar observation with an ensemble forecast.

    Uses the energy-score identity in 1D:
      CRPS(F, y) = E|X - y| - 0.5 E|X - X'|.

    ens: (S,) array
    y  : scalar
    """
    x = np.asarray(ens, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float('nan')
    y = float(y)
    term1 = np.mean(np.abs(x - y))
    # Efficient pairwise absolute difference: sort trick
    xs = np.sort(x)
    n = xs.size
    # sum_{i<j} (x_j - x_i) = sum_j x_j*(2j-n-1)
    idx = np.arange(n, dtype=np.float64)
    pair_sum = np.sum(xs * (2.0*idx - n + 1.0))
    term2 = pair_sum / (n*n)
    return float(term1 - term2)


def interval_coverage_1d(ens: np.ndarray, y: float, level: float) -> float:
    """Indicator that y lies inside central (level) ensemble interval."""
    x = np.asarray(ens, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float('nan')
    alpha = 1.0 - float(level)
    lo = float(np.quantile(x, alpha/2.0))
    hi = float(np.quantile(x, 1.0 - alpha/2.0))
    return 1.0 if (float(y) >= lo and float(y) <= hi) else 0.0

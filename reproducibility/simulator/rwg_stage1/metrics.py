import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
try:
    from scipy.stats import chi2
except Exception:  # pragma: no cover
    chi2 = None


def _as_lag_list(lags):
    """Coerce lags into a list of positive ints."""
    if lags is None:
        return []
    if np.isscalar(lags):
        return [int(lags)]
    out = []
    for L in lags:
        if L is None:
            continue
        out.append(int(L))
    return out


def _ensure_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return x


def whiteness_table(x: np.ndarray, prefix: str, lb_lags, arch_lags):
    """
    Returns a single-row dataframe with Ljung-Box p-values and ARCH p-values
    averaged across dimensions. Also includes min p-values.
    """
    x = _ensure_2d(x)
    _, K = x.shape

    lb_lags = _as_lag_list(lb_lags)
    arch_lags = _as_lag_list(arch_lags)

    out = {}

    for L in lb_lags:
        pvals = []
        for k in range(K):
            try:
                r = acorr_ljungbox(x[:, k], lags=[int(L)], return_df=True)
                pvals.append(float(r["lb_pvalue"].iloc[0]))
            except Exception:
                pvals.append(np.nan)
        out[f"{prefix}LB_mean_L{L}"] = np.nanmean(pvals)
        out[f"{prefix}LB_min_L{L}"] = np.nanmin(pvals)

    for L in arch_lags:
        pvals = []
        for k in range(K):
            try:
                r = het_arch(x[:, k], nlags=int(L))
                pvals.append(float(r[1]))
            except Exception:
                pvals.append(np.nan)
        out[f"{prefix}ARCH_mean_L{L}"] = np.nanmean(pvals)
        out[f"{prefix}ARCH_min_L{L}"] = np.nanmin(pvals)

    return pd.DataFrame([out])


def whiteness_table_by_dim(x: np.ndarray, prefix: str, lb_lags, arch_lags) -> pd.DataFrame:
    """
    Long-form whiteness diagnostics by dimension/PC.
    Columns: dim, stat, lag, pvalue.
    """
    x = _ensure_2d(x)
    _, K = x.shape
    lb_lags = _as_lag_list(lb_lags)
    arch_lags = _as_lag_list(arch_lags)

    rows = []
    for k in range(K):
        for L in lb_lags:
            try:
                r = acorr_ljungbox(x[:, k], lags=[int(L)], return_df=True)
                pval = float(r["lb_pvalue"].iloc[0])
            except Exception:
                pval = np.nan
            rows.append({"dim": int(k + 1), "block": str(prefix).rstrip("_"), "stat": "LB", "lag": int(L), "pvalue": pval})
        for L in arch_lags:
            try:
                r = het_arch(x[:, k], nlags=int(L))
                pval = float(r[1])
            except Exception:
                pval = np.nan
            rows.append({"dim": int(k + 1), "block": str(prefix).rstrip("_"), "stat": "ARCH", "lag": int(L), "pvalue": pval})
    return pd.DataFrame(rows)


def pass_rates(whiteness_df: pd.DataFrame, alpha=0.05):
    """
    Compute pass rate per block using ONLY mean p-values.
    Min p-values are diagnostics, not pass/fail criteria.
    """
    cols = whiteness_df.columns.tolist()
    blocks = [
        "u_", "z_", "zw_", "zEW_", "zEWw_", "zGRU_", "zGRUw_",
        "zm2g_", "zm2gw_",
    ]

    rows = []
    for b in blocks:
        bcols = [c for c in cols if c.startswith(b) and "_mean_" in c]
        if not bcols:
            continue

        vals = whiteness_df[bcols].values.flatten()
        vals = vals[np.isfinite(vals)]
        pr = float(np.mean(vals >= alpha)) if len(vals) else np.nan
        rows.append({"block": b.replace("_", ""), "pass_rate": pr, "n_stats": int(len(vals))})

    return pd.DataFrame(rows)


def cross_correlation_summary(x: np.ndarray) -> dict:
    """
    Summary of contemporaneous cross-correlation magnitude across columns.
    """
    x = _ensure_2d(x)
    if x.shape[0] < 3 or x.shape[1] < 2:
        return {
            "offdiag_mean_abs": np.nan,
            "offdiag_median_abs": np.nan,
            "offdiag_max_abs": np.nan,
            "fro_to_I": np.nan,
        }

    mask = np.isfinite(x).all(axis=1)
    x = x[mask]
    if x.shape[0] < 3:
        return {
            "offdiag_mean_abs": np.nan,
            "offdiag_median_abs": np.nan,
            "offdiag_max_abs": np.nan,
            "fro_to_I": np.nan,
        }

    C = np.corrcoef(x, rowvar=False)
    if C.ndim != 2:
        return {
            "offdiag_mean_abs": np.nan,
            "offdiag_median_abs": np.nan,
            "offdiag_max_abs": np.nan,
            "fro_to_I": np.nan,
        }
    off = C - np.eye(C.shape[0])
    vals = np.abs(off[np.triu_indices(C.shape[0], k=1)])
    return {
        "offdiag_mean_abs": float(np.nanmean(vals)) if vals.size else np.nan,
        "offdiag_median_abs": float(np.nanmedian(vals)) if vals.size else np.nan,
        "offdiag_max_abs": float(np.nanmax(vals)) if vals.size else np.nan,
        "fro_to_I": float(np.linalg.norm(off, ord="fro")),
    }


def standardized_tail_summary(x: np.ndarray, quantiles=(0.9, 0.95, 0.99)) -> dict:
    """
    Tail summary for approximately standardized shocks.

    Uses standard-normal absolute quantile cutoffs and reports empirical
    in-interval coverage and error vs nominal.
    """
    x = _ensure_2d(x)
    vals = x[np.isfinite(x)]
    if vals.size == 0:
        out = {
            "mean": np.nan,
            "std": np.nan,
            "var": np.nan,
            "abs_mean": np.nan,
            "excess_kurtosis": np.nan,
        }
        for q in quantiles:
            tag = int(round(100 * float(q)))
            out[f"abs_cov_q{tag}"] = np.nan
            out[f"abs_cov_err_q{tag}"] = np.nan
        return out

    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    var = float(np.var(vals))
    cen = vals - mu
    if sd < 1e-12:
        kurt = np.nan
    else:
        kurt = float(np.mean((cen / sd) ** 4) - 3.0)

    out = {
        "mean": mu,
        "std": sd,
        "var": var,
        "abs_mean": float(np.mean(np.abs(vals))),
        "excess_kurtosis": kurt,
    }

    zcut = {
        0.90: 1.6448536269514722,
        0.95: 1.959963984540054,
        0.99: 2.5758293035489004,
    }
    for q in quantiles:
        qf = float(q)
        tag = int(round(100 * qf))
        c = zcut.get(qf, None)
        if c is None:
            c = zcut[min(zcut.keys(), key=lambda t: abs(t - qf))]
        obs = float(np.mean(np.abs(vals) <= c))
        out[f"abs_cov_q{tag}"] = obs
        out[f"abs_cov_err_q{tag}"] = float(obs - qf)
    return out


# ---------------------------------------------------------------------
# Multivariate innovation diagnostics
# ---------------------------------------------------------------------

def _finite_rows(x: np.ndarray) -> np.ndarray:
    x = _ensure_2d(x)
    keep = np.isfinite(x).all(axis=1)
    return x[keep]


def _sample_autocov_mats(x: np.ndarray, lag: int):
    x = _finite_rows(x)
    n, k = x.shape
    if n <= lag + 1:
        return None, None, None
    xc = x - x.mean(axis=0, keepdims=True)
    c0 = (xc.T @ xc) / float(n)
    ck = (xc[lag:].T @ xc[:-lag]) / float(n - lag)
    return xc, c0, ck


def multivariate_portmanteau(x: np.ndarray, lag: int) -> dict:
    """
    Hosking-style multivariate portmanteau statistic using residual autocorrelation
    matrices up to the supplied lag. The p-value uses the usual chi-square
    approximation with df = K^2 * lag.
    """
    x = _finite_rows(x)
    if x.ndim != 2 or x.shape[0] < max(8, lag + 2):
        return {"stat": np.nan, "pvalue": np.nan, "df": np.nan, "n": int(x.shape[0] if x.ndim == 2 else 0)}

    n, k = x.shape
    xc = x - x.mean(axis=0, keepdims=True)
    c0 = (xc.T @ xc) / float(n)
    try:
        c0_inv = np.linalg.inv(c0 + 1e-10 * np.eye(k))
    except np.linalg.LinAlgError:
        c0_inv = np.linalg.pinv(c0 + 1e-8 * np.eye(k))

    q = 0.0
    for h in range(1, int(lag) + 1):
        ck = (xc[h:].T @ xc[:-h]) / float(n - h)
        term = ck.T @ c0_inv @ ck @ c0_inv
        q += np.trace(term) / max(n - h, 1)
    q *= n * n
    df = float((k * k) * int(lag))
    if chi2 is None or not np.isfinite(df) or df <= 0:
        pval = np.nan
    else:
        pval = float(1.0 - chi2.cdf(q, df))
    return {"stat": float(q), "pvalue": pval, "df": df, "n": int(n)}


def multivariate_whiteness_table(x: np.ndarray, prefix: str, lb_lags, squared: bool = False) -> pd.DataFrame:
    arr = _ensure_2d(x)
    if squared:
        arr = arr * arr
    out = {}
    for L in _as_lag_list(lb_lags):
        res = multivariate_portmanteau(arr, int(L))
        tag = f"{prefix}MVLBsq" if squared else f"{prefix}MVLB"
        out[f"{tag}_stat_L{int(L)}"] = res["stat"]
        out[f"{tag}_p_L{int(L)}"] = res["pvalue"]
        out[f"{tag}_df_L{int(L)}"] = res["df"]
    return pd.DataFrame([out])


def gaussian_innovation_scores(u: np.ndarray, Sigma: np.ndarray) -> pd.DataFrame:
    """Return per-row Gaussian innovation scores for time-varying covariance.

    Parameters
    ----------
    u : (n, K) array
        Realized innovations.
    Sigma : (n, K, K) array
        Predicted covariance matrices.
    """
    u = _ensure_2d(u).astype(np.float64)
    Sigma = np.asarray(Sigma, dtype=np.float64)
    if Sigma.ndim == 2:
        Sigma = np.broadcast_to(Sigma[None, :, :], (u.shape[0],) + Sigma.shape)
    n, k = u.shape
    out = np.full((n, 4), np.nan, dtype=np.float64)
    const = k * np.log(2.0 * np.pi)
    for i in range(n):
        ui = u[i]
        Si = Sigma[i]
        if (not np.isfinite(ui).all()) or (not np.isfinite(Si).all()):
            continue
        try:
            sign, logdet = np.linalg.slogdet(Si)
            if sign <= 0:
                raise np.linalg.LinAlgError('non-pos-def')
            sol = np.linalg.solve(Si, ui)
        except np.linalg.LinAlgError:
            Sreg = Si + 1e-8 * np.eye(k)
            sign, logdet = np.linalg.slogdet(Sreg)
            sol = np.linalg.solve(Sreg, ui)
        mahal = float(ui @ sol)
        dss = float(logdet + mahal)
        nll = float(0.5 * (const + dss))
        out[i] = [nll, dss, mahal, logdet]
    return pd.DataFrame(out, columns=["nll", "dss", "mahal", "logdet"])


def mahalanobis_coverage(mahal: np.ndarray, dim: int, levels=(0.50, 0.80, 0.90, 0.95, 0.99)) -> dict:
    mahal = np.asarray(mahal, dtype=np.float64).reshape(-1)
    out = {"mahal_mean": float(np.nanmean(mahal)), "mahal_median": float(np.nanmedian(mahal))}
    if chi2 is None or dim <= 0:
        for lev in levels:
            tag = int(round(100 * float(lev)))
            out[f"cov_q{tag}"] = np.nan
            out[f"cov_err_q{tag}"] = np.nan
        return out
    for lev in levels:
        q = float(chi2.ppf(float(lev), int(dim)))
        obs = float(np.nanmean(mahal <= q))
        tag = int(round(100 * float(lev)))
        out[f"cov_q{tag}"] = obs
        out[f"cov_err_q{tag}"] = float(obs - float(lev))
    return out

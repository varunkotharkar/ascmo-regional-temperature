# rwg_stage1/core.py
import numpy as np
import pandas as pd
from scipy.stats import theilslopes
from typing import Optional, Tuple


try:
    from sklearn.covariance import LedoitWolf
    SKLEARN_LW_OK = True
except Exception:
    LedoitWolf = None
    SKLEARN_LW_OK = False
    
# ---------------------------
# Seasons (doy -> DJF/MAM/JJA/SON)
# ---------------------------
def season_id_from_doy(doy: np.ndarray) -> np.ndarray:
    """Map day-of-year (1..366) to season id in {0,1,2,3} for DJF,MAM,JJA,SON.

    Uses fixed doy cutoffs (approx):
      DJF: doy >= 335 or doy <= 59
      MAM: 60..151
      JJA: 152..243
      SON: 244..334
    """
    d = np.asarray(doy, dtype=int)
    sid = np.zeros_like(d, dtype=int)
    sid[(d >= 60) & (d <= 151)] = 1
    sid[(d >= 152) & (d <= 243)] = 2
    sid[(d >= 244) & (d <= 334)] = 3
    # DJF remains 0
    return sid


def season_names():
    return ["DJF", "MAM", "JJA", "SON"]

def doy_fourier_features(doy: np.ndarray, n_harm: int) -> np.ndarray:
    """Fourier DOY features, shape (T, 2*n_harm)."""
    n_harm = int(n_harm)
    if n_harm <= 0:
        return np.zeros((len(doy), 0), dtype=np.float32)
    d = np.asarray(doy, dtype=np.float64).reshape(-1)
    ang = 2.0 * np.pi * (d / 366.0)
    cols = []
    for k in range(1, n_harm + 1):
        cols.append(np.sin(k * ang))
        cols.append(np.cos(k * ang))
    return np.vstack(cols).T.astype(np.float32)


def _circular_doy_distance(a: np.ndarray, b: int, period: int = 366) -> np.ndarray:
    a = np.asarray(a, dtype=int).reshape(-1)
    d = np.abs(a - int(b))
    return np.minimum(d, period - d)


def whiten_rows_by_Lcorr(z: np.ndarray, Lcorr, doy_for_rows: np.ndarray = None) -> np.ndarray:
    """Row-wise whitening: z_w = L^{-1} z (global / seasonal-4 / smooth-DOY).

    Lcorr can be:
      - ndarray (K,K): global Cholesky
      - dict with keys {"seasonal":True, "L_by_season":[(K,K)*4]}  (DJF/MAM/JJA/SON)
      - dict with keys {"smooth":True, "knots":[...], "L_by_knot":[(K,K)*M]} (circular DOY smoothing)
    """
    z = np.asarray(z, np.float64)
    if isinstance(Lcorr, dict):
        if doy_for_rows is None:
            raise ValueError("doy_for_rows required for seasonal/smooth whitening.")
        drows = np.asarray(doy_for_rows, dtype=int).reshape(-1)
        K = z.shape[1]

        if bool(Lcorr.get("seasonal", False)):
            sid = season_id_from_doy(drows).astype(int)
            Linv_by_s = []
            for s in range(4):
                Ls = np.asarray(Lcorr["L_by_season"][s], np.float64)
                Linv_by_s.append(np.linalg.solve(Ls, np.eye(K, dtype=np.float64)))
            out = np.empty_like(z)
            for s in range(4):
                idx = np.where(sid == s)[0]
                if idx.size:
                    out[idx] = (Linv_by_s[s] @ z[idx].T).T
            return out.astype(np.float32)

        if bool(Lcorr.get("smooth", False)):
            knots = np.asarray(Lcorr["knots"], dtype=int).reshape(-1)
            L_by = Lcorr["L_by_knot"]
            # precompute Linv per knot
            Linv_by = []
            for Lk in L_by:
                Lk = np.asarray(Lk, np.float64)
                Linv_by.append(np.linalg.solve(Lk, np.eye(K, dtype=np.float64)))
            Linv_by = np.stack(Linv_by, axis=0)  # (M,K,K)

            # nearest knot on circle (fast, robust)
            # compute circular distances (T,M)
            dist = np.stack([_circular_doy_distance(drows, int(k)) for k in knots], axis=1)
            kk = np.argmin(dist, axis=1)  # (T,)
            out = np.empty_like(z)
            for m in range(len(knots)):
                idx = np.where(kk == m)[0]
                if idx.size:
                    out[idx] = (Linv_by[m] @ z[idx].T).T
            return out.astype(np.float32)

        raise ValueError("Unknown Lcorr dict format (expected seasonal or smooth).")

    L = np.asarray(Lcorr, np.float64)
    K = L.shape[0]
    Linv = np.linalg.solve(L, np.eye(K, dtype=np.float64))
    return ((Linv @ z.T).T).astype(np.float32)


TORCH_OK = True
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception:
    TORCH_OK = False


# ---------------------------
# Covariates (external only!)
# ---------------------------
def load_covariates_aligned(doy: np.ndarray, t_years: np.ndarray, cfg):
    """
    If you DO NOT have external covariates (ENSO/CO2/etc), do NOT call this.
    Seasonal harmonics + drift are handled inside the ABCD mean/scale model.
    """
    raise RuntimeError(
        "load_covariates_aligned is reserved for EXTERNAL covariates only. "
        "Seasonal + drift are handled inside seasonal_eps_with_ABCD_and_drift()."
    )


def standardize_covariates_train_only(X: np.ndarray, train_idx: np.ndarray, eps=1e-8):
    """
    TRAIN-only standardization that is NaN-safe and avoids silently zeroing covariates.

    - Computes mu/sd using nanmean/nanstd on TRAIN.
    - Fills NaNs in X with TRAIN mu (constant extrapolation).
    - If a covariate has near-zero TRAIN sd, it is left as all-zeros after centering.
    """
    X = np.asarray(X, np.float64)
    tr = X[train_idx]

    mu = np.nanmean(tr, axis=0, keepdims=True)
    sd = np.nanstd(tr, axis=0, keepdims=True)

    # avoid degenerate columns
    sd = np.where(sd < eps, 1.0, sd)

    # fill NaNs with TRAIN mean
    X_filled = np.where(np.isnan(X), mu, X)

    Xs = (X_filled - mu) / sd
    return Xs.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)



# ---------------------------
# Helpers
# ---------------------------
def _ridge_solve(Ztr: np.ndarray, ytr: np.ndarray, ridge: float):
    Ztr = np.asarray(Ztr, np.float64)
    ytr = np.asarray(ytr, np.float64)
    G = Ztr.T @ Ztr
    p = G.shape[0]
    diag_mean = float(np.mean(np.diag(G))) if p > 0 else 1.0
    lam = float(ridge) * max(diag_mean, 1.0)
    lam = max(lam, 1e-10)
    A = G + lam * np.eye(p)
    b = Ztr.T @ ytr
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A) @ b


def _harmonics(doy: np.ndarray, n_harm: int):
    doy = np.asarray(doy, np.float64)
    ang = 2.0 * np.pi * (doy / 366.0)
    cols = []
    for k in range(1, int(n_harm) + 1):
        cols.append(np.sin(k * ang))
        cols.append(np.cos(k * ang))
    return np.vstack(cols).T if len(cols) else np.zeros((len(doy), 0), np.float64)


def _theilsen_drift(t_years: np.ndarray, y: np.ndarray, alpha: float, max_points=None):
    """
    y ~ a + b t. Return (a, b, lo_b, hi_b) where [lo_b, hi_b] is CI for slope.
    """
    t = np.asarray(t_years, np.float64)
    y = np.asarray(y, np.float64)
    if max_points is not None and int(max_points) > 0 and len(t) > int(max_points):
        if int(max_points) < 2:
            raise ValueError("Theil-Sen screening requires at least two points")
        # Screening only: all training observations remain in the subsequent regression.
        indices = np.linspace(0, len(t) - 1, int(max_points), dtype=int)
        t, y = t[indices], y[indices]
    slope, intercept, lo, hi = theilslopes(y, t, alpha=alpha)
    return float(intercept), float(slope), float(lo), float(hi)


def _ts_ar1_mse(resid_tr: np.ndarray):
    """
    Paper-friendly criterion: fit AR(1) on train residuals via OLS and compute 1-step MSE.
    """
    r = np.asarray(resid_tr, np.float64)
    if r.size < 5:
        return np.inf
    x = r[:-1]
    y = r[1:]
    denom = float(x @ x) + 1e-12
    phi = float((x @ y) / denom)
    pred = phi * x
    mse = float(np.mean((y - pred) ** 2))
    return mse


def _aic_bic_gaussian(resid_tr: np.ndarray, k_params: int):
    """
    Gaussian AIC/BIC using residual variance (up to additive const).
    """
    r = np.asarray(resid_tr, np.float64)
    n = max(int(r.size), 1)
    s2 = float(np.mean(r**2)) + 1e-12
    ll = -0.5 * n * (np.log(2*np.pi*s2) + 1.0)  # Gaussian loglik
    aic = 2*k_params - 2*ll
    bic = np.log(n)*k_params - 2*ll
    return float(aic), float(bic)


# ------------------------------------------------------------
# Mean + scale model: A/B/C/D + drift CI gating
# ------------------------------------------------------------
def seasonal_eps_with_ABCD_and_drift(
    PCs: np.ndarray,
    doy: np.ndarray,
    t_years: np.ndarray,
    train_idx: np.ndarray,
    cfg,
    Xcov: np.ndarray = None,
    Xcov_names=None,
):

    """
    For each PC j:

    Candidate mean models:
      A: 1 + Harm(doy)
      B: 1 + Harm(doy) + Xcov
      C: 1 + Harm(doy) + drift(t)   (drift by Theil–Sen, optionally CI-gated)
      D: 1 + Harm(doy) + Xcov + drift(t)

    Select per cfg.mean_select_criterion over TRAIN only.

    Then scale model:
      log(resid^2 + eps) ~ 1 + Harm(doy) (+ Xcov if present in chosen mean)
    produce scale_hat(t) = sqrt(exp(pred)), floored at cfg.min_scale.

    Return:
      eps_std: (T,K) standardized residuals
      mean_hat: (T,K) mean in PC space
      scale_hat: (T,K) scale in PC space
      fit_info_df: per-PC diagnostics/selection
    """
    PCs = np.asarray(PCs, np.float64)
    doy = np.asarray(doy, np.float64)
    t_years = np.asarray(t_years, np.float64)
    train_idx = np.asarray(train_idx, dtype=int)
    # robustness: allow callers to pass TRAIN indices from original timeline
    if train_idx.size>0 and int(train_idx.max()) >= int(PCs.shape[0]):
        train_idx = np.arange(PCs.shape[0], dtype=int)


    T, K = PCs.shape
    H = _harmonics(doy, cfg.n_harm)  # (T, 2*n_harm)
    # center time (years) on TRAIN mean for numerical stability
    t_center = t_years - float(np.mean(t_years[train_idx]))

    if Xcov is not None:
        Xcov = np.asarray(Xcov, np.float64)
        if Xcov.shape[0] != T:
            raise ValueError("Xcov must have same T as PCs.")
        q = Xcov.shape[1]
    else:
        q = 0

    # which PCs allow drift?
    drift_allow = np.ones(K, dtype=bool)
    if getattr(cfg, "drift_pcs", None) is not None:
        allow_list = set(int(x) - 1 for x in cfg.drift_pcs)  # 1-indexed -> 0
        drift_allow = np.array([(j in allow_list) for j in range(K)], dtype=bool)

    # storage
    mean_hat = np.zeros((T, K), np.float64)
    scale_hat = np.ones((T, K), np.float64)
    eps_std = np.zeros((T, K), np.float64)
    info_rows = []
    mean_coef_rows = []
    scale_coef_rows = []


    crit = str(getattr(cfg, "mean_select_criterion", "ts_ar1_mse")).lower()

    for j in range(K):
        y = PCs[:, j]
        ytr = y[train_idx]

        # drift piece (Theil–Sen) on TRAIN only
        use_drift = bool(getattr(cfg, "drift_enable", True) and drift_allow[j])
        drift_force = False
        drift_intercept = 0.0
        drift_slope = 0.0
        drift_lo = np.nan
        drift_hi = np.nan
        drift_screen_max_points = getattr(cfg, "drift_screen_max_points", 2000)
        drift_screen_n = 0
        if use_drift and str(getattr(cfg, "drift_kind", "theilsen_linear")) == "theilsen_linear":
            ci_level = float(getattr(cfg, "drift_ci_level", 0.95))
            alpha_sig = 1.0 - ci_level
            a, b, lo, hi = _theilsen_drift(t_years[train_idx], ytr, alpha=alpha_sig,
                                           max_points=drift_screen_max_points)
            drift_screen_n = min(len(train_idx), int(drift_screen_max_points)) if drift_screen_max_points is not None and int(drift_screen_max_points) > 0 else len(train_idx)
            drift_intercept, drift_slope, drift_lo, drift_hi = a, b, lo, hi
            if bool(getattr(cfg, "drift_require_significant", True)):
                if (lo <= 0.0 <= hi):
                    use_drift = False
                    drift_intercept = 0.0
                    drift_slope = 0.0

        # If drift is significant and user wants CI-gated drift to be enforced,
        # restrict model search to drift-including candidates (C/D).
        drift_force = bool(getattr(cfg, "drift_force_if_significant", False))

        def design(include_cov: bool, include_drift: bool):
            cols = [np.ones((T, 1), np.float64), H]
            names = ["intercept"]
            for kk in range(1, int(cfg.n_harm) + 1):
                names += [f"sin_{kk}", f"cos_{kk}"]

        
            if include_cov and Xcov is not None and q > 0:
                cols.append(Xcov)
                if Xcov_names is None:
                    names += [f"cov_{k+1}" for k in range(q)]
                else:
                    if len(Xcov_names) != q:
                        raise ValueError("Xcov_names length must match Xcov.shape[1].")
                    names += [f"cov:{str(n)}" for n in Xcov_names]

        
            if include_drift:
                cols.append(t_center[:, None])
                names += ["drift"]
        
            Z = np.concatenate(cols, axis=1)
            return Z, names



        candidates = []
        # (name, include_cov, include_drift)
        base = [("A", False, False), ("B", True, False), ("C", False, True), ("D", True, True)]
        model_set = set(getattr(cfg, "mean_models", ["A","B","C","D"]))
        for nm, ic, idr in base:
            if nm not in model_set:
                continue
            if drift_force and use_drift and (not idr):
                continue
            if idr and (not use_drift):
                continue
            if ic and (q == 0):
                continue
            candidates.append((nm, ic, idr))

        if len(candidates) == 0:
            candidates = [("A", False, False)]

        best = None
        best_score = np.inf
        best_beta = None
        best_Z = None
        best_k = None

        for nm, ic, idr in candidates:
            Z, names = design(ic, idr)
            Ztr = Z[train_idx]
            beta = _ridge_solve(Ztr, ytr, ridge=float(cfg.ridge_mean))
            mu = Z @ beta
            resid = y - mu
            resid_tr = resid[train_idx]

            # criterion
            if crit == "ts_ar1_mse":
                score = _ts_ar1_mse(resid_tr)
            else:
                k_params = int(Z.shape[1])
                aic, bic = _aic_bic_gaussian(resid_tr, k_params=k_params)
                score = aic if crit == "aic" else bic

            if score < best_score:
                best_score = score
                best = nm
                best_beta = beta
                best_Z = Z
                best_names = names
                best_k = int(Z.shape[1])

        # finalize mean
        mu = best_Z @ best_beta
        mean_hat[:, j] = mu
        resid = y - mu
        for name, coef in zip(best_names, best_beta):
            mean_coef_rows.append({
                "pc": int(j+1),
                "selected_model": str(best),
                "term": str(name),
                "coef": float(coef),
                "uses_covariates": bool(best in ["B","D"]),
                "uses_drift": bool(best in ["C","D"]),
            })


        # scale model on TRAIN: log(resid^2) ~ 1 + Harm (+ cov if chosen had cov)
        eps2 = 1e-8
        target = np.log(resid**2 + eps2)

        include_cov_for_scale = (best in ["B","D"]) and (q > 0)
        cols_sc = [np.ones((T, 1), np.float64), H]
        if include_cov_for_scale:
            cols_sc.append(Xcov)
        Zs = np.concatenate(cols_sc, axis=1)

        Zs_tr = Zs[train_idx]
        beta_s = _ridge_solve(Zs_tr, target[train_idx], ridge=float(cfg.ridge_scale))
        # ---- log scale model coefficients ----
        sc_names = ["intercept"]
        for kk in range(1, int(cfg.n_harm) + 1):
            sc_names += [f"sin_{kk}", f"cos_{kk}"]

        if include_cov_for_scale:
            if Xcov_names is None:
                sc_names += [f"cov_{k+1}" for k in range(q)]
            else:
                sc_names += [f"cov:{str(n)}" for n in Xcov_names]


        for name, coef in zip(sc_names, beta_s):
            scale_coef_rows.append({
                "pc": int(j+1),
                "term": str(name),
                "coef": float(coef),
                "scale_cov_used": bool(include_cov_for_scale),
                "mean_selected_model": str(best),
            })

        log_s2 = np.clip(Zs @ beta_s, -80.0, 80.0)
        s = np.sqrt(np.exp(log_s2))
        s = np.maximum(s, float(cfg.min_scale))
        scale_hat[:, j] = s

        eps_std[:, j] = resid / s

        info_rows.append({
            "pc": int(j+1),
            "chosen": best,
            "criterion": crit,
            "score": float(best_score),
            "k_params": int(best_k),
            "drift_used": bool(best in ["C","D"]) and bool(use_drift),
            "drift_slope": float(drift_slope),
            "drift_ci_lo": float(drift_lo) if np.isfinite(drift_lo) else np.nan,
            "drift_ci_hi": float(drift_hi) if np.isfinite(drift_hi) else np.nan,
            "drift_screen_n": int(drift_screen_n),
            "drift_screen_method": "theilsen_evenly_spaced_daily" if drift_screen_n and drift_screen_n < len(train_idx) else "theilsen_all_daily",
            "mean_regression_n": int(len(train_idx)),
            "cov_used": bool(best in ["B","D"]),
        })

    fit_info_df = pd.DataFrame(info_rows)
    mean_coef_df = pd.DataFrame(mean_coef_rows)
    scale_coef_df = pd.DataFrame(scale_coef_rows)

    return (
        eps_std.astype(np.float32),
        mean_hat.astype(np.float32),
        scale_hat.astype(np.float32),
        fit_info_df,
        mean_coef_df,
        scale_coef_df,
    )


def select_var_lag(eps_all, X, train_idx, p_grid, ridge, criterion="bic", exog_mode="t-1",
                   ridge_target_mode="flat", ridge_target_strength=1.0,
                   target_max_lag_enable=False, target_max_lag_rule="flat", target_max_lag_min=1):
    """
    Select p by minimizing (logdet Sigma_u) + penalty, using TRAIN-only residuals.
    Uses fit_varx_train() (the actual fitter in this repo).
    """
    best_p, best_score = None, np.inf

    eps_all = np.asarray(eps_all, np.float64)
    train_idx = np.asarray(train_idx, dtype=int)

    for p in p_grid:
        fit = fit_varx_train(
            eps_all=eps_all,
            X=X,
            train_idx=train_idx,
            p=p,
            ridge=ridge,
            exog_mode=exog_mode,
            ridge_target_mode=ridge_target_mode,
            ridge_target_strength=ridge_target_strength,
            target_max_lag_enable=target_max_lag_enable,
            target_max_lag_rule=target_max_lag_rule,
            target_max_lag_min=target_max_lag_min,
        )
        resid = np.asarray(fit["u_train"], np.float64)
        if resid.shape[0] < 10:
            continue

        Sigma = np.cov(resid.T, bias=True)
        Sigma = Sigma + 1e-12 * np.eye(Sigma.shape[0])

        sign, logdet = np.linalg.slogdet(Sigma)
        if sign <= 0:
            continue

        K = Sigma.shape[0]
        q = 0 if (X is None) else int(np.asarray(X).shape[1])
        max_lags = np.asarray(fit.get("target_max_lag", np.full((K,), int(p))), dtype=int)
        k_params = int(np.sum(1 + K * max_lags + q))

        n = resid.shape[0]
        if criterion == "aic":
            score = logdet + 2.0 * k_params / n
        else:
            score = logdet + np.log(n) * k_params / n

        if score < best_score:
            best_p, best_score = p, score

    return int(best_p) if best_p is not None else int(p_grid[-1])


# ---------------------------
# VARX (TRAIN-only) with exog mode
# ---------------------------

def _target_ridge_scales(Y: np.ndarray, mode: str = "flat", strength: float = 1.0) -> np.ndarray:
    Y = np.asarray(Y, np.float64)
    if Y.ndim != 2:
        raise ValueError("Y must be 2D")
    K = int(Y.shape[1])
    idx = np.arange(1, K + 1, dtype=np.float64)
    mode = str(mode).lower().strip()
    if mode == "linear":
        scales = idx
    elif mode in ("inv_var", "inv_variance", "inv_eig", "inverse_variance"):
        var = np.var(Y, axis=0, ddof=1)
        ref = np.nanmedian(var[np.isfinite(var)]) if np.any(np.isfinite(var)) else 1.0
        ref = float(ref) if np.isfinite(ref) and ref > 0 else 1.0
        scales = ref / np.maximum(var, 1e-10)
    else:
        scales = np.ones((K,), dtype=np.float64)
    scales = np.maximum(scales, 1e-8)
    return np.asarray(scales * float(max(strength, 0.0)), dtype=np.float64)


def _target_max_lag_schedule(
    p: int,
    K: int,
    enable: bool = False,
    rule: str = "flat",
    min_lag: int = 1,
) -> np.ndarray:
    p = int(max(1, p))
    K = int(max(1, K))
    min_lag = int(max(1, min_lag))

    if not bool(enable):
        return np.full((K,), p, dtype=int)

    rule = str(rule).lower().strip()

    if rule == "flat":
        return np.full((K,), p, dtype=int)

    if rule == "descending":
        # Manuscript rule: mode k (one-indexed) retains max(p-k+1, min_lag).
        return np.clip(p - np.arange(K), min(min_lag, p), p).astype(int)

    if rule == "pc1_only":
        # Explicit name for the historical implementation.
        arr = np.full(K, min(min_lag, p), dtype=int)
        arr[0] = p
        return arr

    raise ValueError(f"Unknown target max-lag rule: {rule}")


def fit_varx_train(eps_all: np.ndarray, X: np.ndarray, train_idx: np.ndarray, p: int, ridge=1e-6, exog_mode="t-1",
                   ridge_target_mode: str = "flat", ridge_target_strength: float = 1.0,
                   target_max_lag_enable: bool = False, target_max_lag_rule: str = "flat", target_max_lag_min: int = 1):
    """
    eps_t = sum_{i=1..p} A_i eps_{t-i} + B x_{t*} + c + u_t

    exog_mode:
      - "t":   use x_t
      - "t-1": use x_{t-1} (recommended for strict forecasting)
    If X is None: VAR(p).

    Supports target-specific ridge shrinkage and target-specific effective lag caps.
    """
    eps_all = np.asarray(eps_all, np.float64)
    train_idx = np.asarray(train_idx, dtype=int)
    if train_idx.size > 0 and int(train_idx.max()) >= int(eps_all.shape[0]):
        train_idx = np.arange(eps_all.shape[0], dtype=int)

    T, K = eps_all.shape
    if X is None:
        X = np.zeros((T, 0), np.float64)
    else:
        X = np.asarray(X, np.float64)
        if X.shape[0] != T:
            raise ValueError("X must have same T as eps_all.")
    q = X.shape[1]

    rows = []
    targets = []
    for t in train_idx:
        if t < p:
            continue
        xt = X[t] if exog_mode == "t" else X[t - 1]
        phi = [np.array([1.0], np.float64)]
        for i in range(1, p + 1):
            phi.append(eps_all[t - i])
        if q > 0:
            phi.append(xt)
        rows.append(np.concatenate(phi, axis=0))
        targets.append(eps_all[t])

    R = np.stack(rows, axis=0)
    Y = np.stack(targets, axis=0)
    n_feat = int(R.shape[1])
    target_ridge = np.maximum(float(ridge), 0.0) * _target_ridge_scales(Y, ridge_target_mode, ridge_target_strength)
    target_max_lag = _target_max_lag_schedule(p, K, enable=target_max_lag_enable, rule=target_max_lag_rule, min_lag=target_max_lag_min)

    beta = np.zeros((n_feat, K), dtype=np.float64)
    for k in range(K):
        keep = np.zeros((n_feat,), dtype=bool)
        keep[0] = True
        maxlag_k = int(target_max_lag[k])
        if maxlag_k > 0:
            keep[1:1 + maxlag_k * K] = True
        if q > 0:
            keep[1 + p * K:] = True
        cols = np.where(keep)[0]
        Rk = R[:, cols]
        RtR = Rk.T @ Rk
        RtR.flat[::RtR.shape[0] + 1] += float(target_ridge[k])
        RtY = Rk.T @ Y[:, k]
        beta[cols, k] = np.linalg.solve(RtR, RtY)

    beta = beta.astype(np.float32)
    U = (Y - (R @ beta)).astype(np.float32)

    return {
        "p": int(p),
        "beta": beta,
        "K": int(K),
        "q": int(q),
        "exog_mode": str(exog_mode),
        "u_train": U,
        "n_train_eff": int(U.shape[0]),
        "target_ridge": target_ridge.astype(np.float32),
        "target_max_lag": target_max_lag.astype(int),
        "ridge_target_mode": str(ridge_target_mode),
        "target_max_lag_rule": str(target_max_lag_rule),
    }


def fit_varx_train_seasonal(eps_all: np.ndarray, X: np.ndarray, train_idx: np.ndarray,
                            doy: np.ndarray, p: int, ridge=1e-6, exog_mode="t-1",
                            ridge_target_mode: str = "flat", ridge_target_strength: float = 1.0,
                            target_max_lag_enable: bool = False, target_max_lag_rule: str = "flat", target_max_lag_min: int = 1):
    """Fit 4 separate VARX(p) models by season (DJF/MAM/JJA/SON) using TRAIN indices only."""
    doy = np.asarray(doy)
    sid = season_id_from_doy(doy)
    betas = []
    counts = []
    target_ridges = []
    target_max_lags = []
    base = {"p": int(p), "K": int(np.asarray(eps_all).shape[1]), "exog_mode": str(exog_mode)}
    for s in range(4):
        tr_s = np.asarray([t for t in train_idx if sid[t] == s], dtype=int)
        if tr_s.size < max(50, 5 * p):
            tr_s = np.asarray(train_idx, dtype=int)
        varx_s = fit_varx_train(
            eps_all, X, tr_s, p=p, ridge=ridge, exog_mode=exog_mode,
            ridge_target_mode=ridge_target_mode, ridge_target_strength=ridge_target_strength,
            target_max_lag_enable=target_max_lag_enable, target_max_lag_rule=target_max_lag_rule,
            target_max_lag_min=target_max_lag_min,
        )
        betas.append(varx_s["beta"])
        counts.append(int(tr_s.size))
        target_ridges.append(np.asarray(varx_s.get("target_ridge", []), dtype=np.float32))
        target_max_lags.append(np.asarray(varx_s.get("target_max_lag", []), dtype=int))
        base["q"] = int(varx_s.get("q", 0))
    base.update({
        "seasonal": True,
        "beta_by_season": betas,
        "season_counts": counts,
        "target_ridge_by_season": target_ridges,
        "target_max_lag_by_season": target_max_lags,
    })
    return base


def one_step_innovations_all_times(varx, eps_all: np.ndarray, X: np.ndarray):
    """
    Teacher-forced u_t for all t>=p:
      u_t = eps_t - E[eps_t | eps_{t-1..t-p}, x_{t*}]
    """
    beta = np.asarray(varx["beta"], np.float64)
    p = int(varx["p"])
    exog_mode = str(varx.get("exog_mode", "t-1"))

    eps_all = np.asarray(eps_all, np.float64)
    T, K = eps_all.shape

    if X is None:
        X = np.zeros((T, 0), np.float64)
    else:
        X = np.asarray(X, np.float64)
    q = X.shape[1]

    u = np.zeros((T, K), np.float32)

    for t in range(T):
        if t < p:
            continue
        xt = X[t] if exog_mode == "t" else X[t-1]
        phi = [np.array([1.0], np.float64)]
        for i in range(1, p+1):
            phi.append(eps_all[t-i])
        if q > 0:
            phi.append(xt)
        r = np.concatenate(phi, axis=0)
        pred = r @ beta
        u[t] = (eps_all[t] - pred).astype(np.float32)

    return u


def one_step_innovations_all_times_seasonal(varx, eps_all: np.ndarray, X: np.ndarray, doy: np.ndarray):
    """Teacher-forced u_t for seasonal VARX."""
    if not bool(varx.get("seasonal", False)):
        return one_step_innovations_all_times(varx, eps_all, X)
    p = int(varx["p"])
    exog_mode = str(varx.get("exog_mode", "t-1"))
    eps_all = np.asarray(eps_all, np.float64)
    T, K = eps_all.shape
    if X is None:
        X = np.zeros((T, 0), np.float64)
    else:
        X = np.asarray(X, np.float64)
    q = X.shape[1]
    sid = season_id_from_doy(np.asarray(doy))

    betas = [np.asarray(b, np.float64) for b in varx["beta_by_season"]]
    u = np.zeros((T, K), np.float32)
    for t in range(T):
        if t < p:
            continue
        b = betas[int(sid[t])]
        xt = X[t] if exog_mode == "t" else X[t-1]
        phi = [np.array([1.0], np.float64)]
        for i in range(1, p+1):
            phi.append(eps_all[t-i])
        if q > 0:
            phi.append(xt)
        r = np.concatenate(phi, axis=0)
        pred = r @ b
        u[t] = (eps_all[t] - pred).astype(np.float32)
    return u


# ---------------------------
# EWMA vol + calibration + correlation
# ---------------------------
def ewma_sigma_from_u(u_all: np.ndarray, lam=0.97, eps=1e-6):
    u = np.asarray(u_all, np.float64)
    T, K = u.shape
    sig2 = np.zeros((T, K), np.float64)
    init = np.var(u[:min(200, T)], axis=0) + float(eps)
    sig2[0] = init
    for t in range(1, T):
        sig2[t] = lam*sig2[t-1] + (1-lam)*(u[t-1]**2)
        sig2[t] = np.maximum(sig2[t], float(eps))
    return np.sqrt(sig2).astype(np.float32)



def calibrate_gamma_by_coverage(u: np.ndarray, sigma: np.ndarray, level: float = 0.90, eps: float = 1e-12):
    """Per-component gamma calibration to match central-interval coverage for z = u/(gamma*sigma).

    We choose gamma_k so that the empirical (level) central interval for z matches standard normal.
    Implementation:
        Let r = |u|/sigma. For central level L, the corresponding z-threshold is zL = Phi^{-1}((1+L)/2).
        We set gamma_k = quantile(r_k, L) / zL.
    This is TRAIN-only and stabilizes under/over-dispersion more directly than median(|u|/sigma).

    Args:
        u: (T,K) innovations
        sigma: (T,K) predicted scale (positive)
        level: e.g. 0.90 or 0.95
    Returns:
        gamma: (K,) positive
    """
    u = np.asarray(u, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    r = np.abs(u) / np.maximum(sigma, eps)
    # z-threshold for standard normal central interval
    from scipy.stats import norm
    zL = float(norm.ppf((1.0 + level) / 2.0))
    if not 0.0 < float(level) < 1.0:
        raise ValueError("level must be strictly between zero and one")
    q = float(level)
    gamma = np.quantile(r, q, axis=0) / max(zL, 1e-6)
    gamma = np.maximum(gamma, 1e-6)
    return gamma

def calibrate_gamma_train(
    u_tr: np.ndarray,
    sigma_tr: np.ndarray,
    mode: str = "median",
    level: float = 0.90,
    levels: tuple = (0.8, 0.9, 0.95),
    eps: float = 1e-12,
):
    """Per-component gamma calibration on TRAIN.

    Supported modes:
      - "median": gamma_k = median(|u|/sigma) / 0.67449   (robust)
      - "mean":   gamma_k = mean(|u|/sigma) / E|N(0,1)|   (less robust)
      - "coverage"/"level"/"levels": choose gamma_k so that central-interval coverage
        of z = u/(gamma*sigma) matches standard normal.

        * If mode is "coverage" or "level": uses single `level`.
        * If mode is "levels": computes gamma for each entry in `levels` and takes
          the median across levels (robust multi-level calibration).
    """
    u = np.asarray(u_tr, dtype=np.float64)
    sigma = np.asarray(sigma_tr, dtype=np.float64)

    m = str(mode).lower().strip()

    if m in ("coverage", "level", "levels"):
        # coverage-based calibration using existing helper
        if m == "levels":
            levs = tuple(float(x) for x in levels)
            gammas = []
            for L in levs:
                gammas.append(calibrate_gamma_by_coverage(u, sigma, level=float(L), eps=eps))
            gamma = np.median(np.stack(gammas, axis=0), axis=0)
        else:
            gamma = calibrate_gamma_by_coverage(u, sigma, level=float(level), eps=eps)

        gamma = np.asarray(gamma, dtype=np.float64)
        gamma = np.nan_to_num(gamma, nan=1.0, posinf=1.0, neginf=1.0)
        gamma = np.maximum(gamma, 1e-6)
        return gamma

    # legacy modes
    r = np.abs(u) / np.maximum(sigma, eps)

    if m == "mean":
        # E|N(0,1)| = sqrt(2/pi)
        gamma = np.mean(r, axis=0) / np.sqrt(2.0 / np.pi)
    else:
        # default robust: median(|Z|) = 0.67449 for Z~N(0,1)
        gamma = np.median(r, axis=0) / 0.6744897501960817

    gamma = np.nan_to_num(gamma, nan=1.0, posinf=1.0, neginf=1.0)
    gamma = np.maximum(gamma, 1e-6)
    return gamma

def _corr_from_cov(C: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    C = np.asarray(C, dtype=np.float64)
    d = np.sqrt(np.maximum(np.diag(C), eps))
    R = C / np.maximum(d[:, None] * d[None, :], eps)
    R = (R + R.T) / 2.0
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(R, 1.0)
    return R


def _ledoit_wolf_corr_from_standardized(z: np.ndarray, alpha_override: float = -1.0) -> np.ndarray:
    """
    z should already be column-standardized approximately.
    We estimate a shrunk covariance, then convert to correlation.
    """
    z = np.asarray(z, dtype=np.float64)
    z = z - np.mean(z, axis=0, keepdims=True)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    if z.shape[0] <= 2:
        K = z.shape[1]
        return np.eye(K, dtype=np.float64)

    if alpha_override is not None and float(alpha_override) > 0.0:
        S = np.cov(z, rowvar=False, ddof=1)
        K = S.shape[0]
        Tgt = np.eye(K, dtype=np.float64)
        a = float(np.clip(alpha_override, 0.0, 1.0))
        C = (1.0 - a) * S + a * Tgt
        return _corr_from_cov(C)

    if SKLEARN_LW_OK:
        lw = LedoitWolf(store_precision=False, assume_centered=False)
        lw.fit(z)
        C = np.asarray(lw.covariance_, dtype=np.float64)
        return _corr_from_cov(C)

    # safe fallback if sklearn is unavailable
    S = np.cov(z, rowvar=False, ddof=1)
    K = S.shape[0]
    a = 0.15
    C = (1.0 - a) * S + a * np.eye(K, dtype=np.float64)
    return _corr_from_cov(C)


def calibrate_gamma_train_seasonal_shrunk(
    u_tr: np.ndarray,
    sigma_tr: np.ndarray,
    doy_tr: np.ndarray,
    mode: str = "levels",
    level: float = 0.90,
    levels: tuple = (0.5, 0.8, 0.9, 0.95, 0.99),
    min_n: int = 180,
    shrink: float = 0.60,
    bounds: tuple = (0.85, 1.20),
    eps: float = 1e-12,
):
    """
    Returns:
        gamma_global: (K,)
        gamma_by_season: (4,K)
    """
    u_tr = np.asarray(u_tr, dtype=np.float64)
    sigma_tr = np.asarray(sigma_tr, dtype=np.float64)
    doy_tr = np.asarray(doy_tr, dtype=int).reshape(-1)

    gamma_global = calibrate_gamma_train(
        u_tr, sigma_tr, mode=mode, level=level, levels=levels, eps=eps
    ).astype(np.float64)

    sid = season_id_from_doy(doy_tr).astype(int)
    K = u_tr.shape[1]
    gamma_by_season = np.tile(gamma_global[None, :], (4, 1)).astype(np.float64)

    lo_rel, hi_rel = float(bounds[0]), float(bounds[1])
    lam = float(np.clip(shrink, 0.0, 1.0))

    for s in range(4):
        idx = np.where(sid == s)[0]
        if idx.size < int(min_n):
            continue

        g_s = calibrate_gamma_train(
            u_tr[idx], sigma_tr[idx],
            mode=mode, level=level, levels=levels, eps=eps
        ).astype(np.float64)

        rel = g_s / np.maximum(gamma_global, eps)
        rel = np.clip(rel, lo_rel, hi_rel)
        gamma_by_season[s] = gamma_global * (1.0 + lam * (rel - 1.0))

    gamma_by_season = np.maximum(gamma_by_season, 1e-6)
    return gamma_global.astype(np.float32), gamma_by_season.astype(np.float32)


def gamma_for_doy(gamma_global: np.ndarray, gamma_by_season, doy_t: int) -> np.ndarray:
    gamma_global = np.asarray(gamma_global, dtype=np.float64).reshape(-1)
    if gamma_by_season is None:
        return gamma_global
    sid = int(season_id_from_doy(np.asarray([doy_t], dtype=int))[0])
    G = np.asarray(gamma_by_season, dtype=np.float64)
    return G[sid].reshape(-1)

def corr_cholesky_from_train(
    z_tr: np.ndarray,
    jitter=1e-6,
    shrink_enable: bool = True,
    shrink_method: str = "ledoit_wolf",
    shrink_alpha_override: float = -1.0,
):
    """
    Robust correlation/Cholesky with optional covariance shrinkage.
    """
    z = np.asarray(z_tr, np.float64)

    # center
    z = z - np.mean(z, axis=0, keepdims=True)

    # std with floor
    sd = np.std(z, axis=0, ddof=1)
    sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)

    # normalized series
    zn = z / sd[None, :]
    zn = np.nan_to_num(zn, nan=0.0, posinf=0.0, neginf=0.0)

    shrink_enable = bool(shrink_enable)
    shrink_method = str(shrink_method).lower().strip()

    if shrink_enable and shrink_method in ("ledoit_wolf", "lw"):
        C = _ledoit_wolf_corr_from_standardized(
            zn,
            alpha_override=float(shrink_alpha_override),
        )
    else:
        C = (zn.T @ zn) / max(zn.shape[0] - 1, 1)
        C = (C + C.T) / 2.0
        C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(C, 1.0)

    C = C + float(jitter) * np.eye(C.shape[0])

    try:
        L = np.linalg.cholesky(C).astype(np.float32)
        return C.astype(np.float32), L
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(C)
        w = np.maximum(w, float(jitter))
        C2 = (V * w) @ V.T
        C2 = (C2 + C2.T) / 2.0
        C2 = np.nan_to_num(C2, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(C2, 1.0)
        L = np.linalg.cholesky(C2).astype(np.float32)
        return C2.astype(np.float32), L



def corr_cholesky_from_train_seasonal(
    z_all: np.ndarray,
    train_idx: np.ndarray,
    doy: np.ndarray,
    jitter=1e-6,
    shrink_enable: bool = True,
    shrink_method: str = "ledoit_wolf",
    shrink_alpha_override: float = -1.0,
):
    z_all = np.asarray(z_all, np.float64)
    train_idx = np.asarray(train_idx, dtype=int)
    if train_idx.size > 0 and int(train_idx.max()) >= int(z_all.shape[0]):
        train_idx = np.arange(z_all.shape[0], dtype=int)

    sid = season_id_from_doy(np.asarray(doy))
    Corrs, Ls, counts = [], [], []
    for s in range(4):
        tr_s = train_idx[sid[train_idx] == s]
        if tr_s.size < 50:
            tr_s = train_idx
        C, L = corr_cholesky_from_train(
            z_all[tr_s],
            jitter=jitter,
            shrink_enable=shrink_enable,
            shrink_method=shrink_method,
            shrink_alpha_override=shrink_alpha_override,
        )
        Corrs.append(C)
        Ls.append(L)
        counts.append(int(tr_s.size))
    return {"seasonal": True, "Corr_by_season": Corrs, "L_by_season": Ls, "season_counts": counts}


def corr_cholesky_from_train_smooth(z_all: np.ndarray,
                                   train_idx: np.ndarray,
                                   doy: np.ndarray,
                                   knots: np.ndarray,
                                   bandwidth: float = 20.0,
                                   jitter: float = 1e-6,
                                   min_eff_n: int = 200):
    """Smooth-in-DOY correlation/Cholesky on TRAIN via circular-kernel weighting.

    For each knot day k, we compute a weighted correlation on TRAIN:
        w_t(k) = exp( -dist(doy_t, k)^2 / (2*h^2) )
    using circular distance on [1..366]. If the effective sample size is small,
    we fall back to unweighted TRAIN correlation.

    Returns dict:
      {"smooth":True, "knots":[...], "bandwidth":h,
       "Corr_by_knot":[(K,K)*M], "L_by_knot":[(K,K)*M], "eff_n":[...]}
    """
    z_all = np.asarray(z_all, np.float64)
    train_idx = np.asarray(train_idx, dtype=int)
    doy = np.asarray(doy, dtype=int).reshape(-1)
    knots = np.asarray(knots, dtype=int).reshape(-1)
    h = float(max(bandwidth, 1.0))

    if train_idx.size > 0 and int(train_idx.max()) >= int(z_all.shape[0]):
        train_idx = np.arange(z_all.shape[0], dtype=int)

    z_tr = z_all[train_idx]
    doy_tr = doy[train_idx]

    # center (weighted later)
    K = z_tr.shape[1]
    Corrs, Ls, eff_ns = [], [], []

    # precompute global fallback
    C_f, L_f = corr_cholesky_from_train(
        z_tr,
        jitter=jitter,
        shrink_enable=True,
        shrink_method="ledoit_wolf",
        shrink_alpha_override=-1.0,
    )

    for k in knots:
        dist = _circular_doy_distance(doy_tr, int(k))
        w = np.exp(-(dist.astype(np.float64) ** 2) / (2.0 * h * h))
        w = np.maximum(w, 0.0)
        sw = float(np.sum(w))
        if sw <= 1e-12:
            Corrs.append(C_f); Ls.append(L_f); eff_ns.append(0.0)
            continue
        # effective sample size
        eff_n = (sw ** 2) / float(np.sum(w ** 2) + 1e-12)
        eff_ns.append(float(eff_n))
        if eff_n < float(min_eff_n):
            Corrs.append(C_f); Ls.append(L_f)
            continue

        wm = (w[:, None] * z_tr).sum(axis=0) / sw
        zc = z_tr - wm[None, :]
        v = (w[:, None] * (zc ** 2)).sum(axis=0) / sw
        sd = np.sqrt(np.maximum(v, 1e-12))
        zn = zc / sd[None, :]
        zn = np.sqrt(w[:, None] / sw) * zn

        C, L = corr_cholesky_from_train(
            zn,
            jitter=jitter,
            shrink_enable=True,
            shrink_method="ledoit_wolf",
            shrink_alpha_override=-1.0,
        )
        Corrs.append(C)
        Ls.append(L)

    return {"smooth": True, "knots": knots.tolist(), "bandwidth": float(h),
            "Corr_by_knot": Corrs, "L_by_knot": Ls, "eff_n": eff_ns}

def estimate_student_t_df(x: np.ndarray, mode: str = "shared", df_min: float = 4.5, df_max: float = 80.0):
    """Estimate Student-t df from samples assumed roughly zero-mean unit-variance.

    Uses excess kurtosis relation for t with df>4: excess = 6/(df-4).
    For nonpositive excess, returns large df (Gaussian-like).
    """
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    # center
    x = x - np.mean(x, axis=0, keepdims=True)
    v = np.var(x, axis=0, ddof=1)
    x = x / np.sqrt(np.maximum(v, 1e-12))

    def _df_from_col(col):
        m4 = np.mean(col**4)
        ex = m4 - 3.0
        if ex <= 1e-6:
            return float(df_max)
        df = 6.0 / ex + 4.0
        return float(np.clip(df, df_min, df_max))

    if str(mode) == "per_pc":
        dfs = np.array([_df_from_col(x[:, j]) for j in range(x.shape[1])], dtype=np.float32)
        return dfs
    # shared
    df = _df_from_col(x.reshape(-1))
    return float(df)

def varx_extract_A_mats(varx):
    """Return list [A1..Ap], each (K,K), from varx['beta']."""
    beta = np.asarray(varx["beta"], np.float64)
    p = int(varx["p"]); K = int(varx["K"])
    # beta rows: [1, eps_{t-1} (K), ..., eps_{t-p} (K), X (q)]
    A = []
    for i in range(p):
        block = beta[1 + i*K : 1 + (i+1)*K, :]  # (K,K)
        A.append(block.T.copy())  # because pred = r @ beta, r contains eps row-vectors
    return A

def var_companion_matrix(A_list):
    p = len(A_list)
    K = A_list[0].shape[0]
    C = np.zeros((K*p, K*p), np.float64)
    C[:K, :K*p] = np.concatenate(A_list, axis=1)
    if p > 1:
        C[K:, :-K] = np.eye(K*(p-1))
    return C

def var_spectral_radius(A_list):
    C = var_companion_matrix(A_list)
    eig = np.linalg.eigvals(C)
    return float(np.max(np.abs(eig)))

def enforce_var_stability(varx, target_radius=0.98):
    """Contract companion roots by scaling lag-i coefficients by s**i.

    A common multiplier on every lag does not contract VAR(p) roots by that
    multiplier. Lag-power scaling does: the new companion is similar to s*C.
    Intercept and exogenous coefficients are preserved.
    """
    target = float(target_radius)
    if not np.isfinite(target) or not 0.0 < target < 1.0:
        raise ValueError("target_radius must lie strictly between zero and one")
    rho = var_spectral_radius(varx_extract_A_mats(varx))
    if not np.isfinite(rho):
        raise ValueError("Nonfinite companion spectral radius")
    out = dict(varx)
    out["stability_rho_pre"] = rho
    if rho <= target:
        out.update(stability_scale=1.0, stability_rho_post=rho)
        return out
    # Small margin absorbs float32 coefficient roundoff.
    scale = target * (1.0 - 1e-6) / rho
    original = np.asarray(varx["beta"], dtype=np.float64)
    p, K = int(varx["p"]), int(varx["K"])
    for _ in range(8):
        beta = original.copy()
        for i in range(p):
            beta[1 + i*K:1 + (i+1)*K, :] *= scale ** (i + 1)
        out["beta"] = beta.astype(np.float32)
        post = var_spectral_radius(varx_extract_A_mats(out))
        if np.isfinite(post) and post <= target:
            out.update(stability_scale=float(scale), stability_rho_post=float(post),
                       stability_method="lag_power")
            return out
        scale *= 0.99
    raise RuntimeError("Unable to enforce VAR companion stability after contraction")


# ---------------------------
# Torch models (unchanged from your existing)
# ---------------------------

if TORCH_OK:

    class GRUVol(nn.Module):
        """Predict log sigma_t (K dims) from last Lw steps of [u_scaled, doy_features]."""

        def __init__(self, K: int, hidden: int, F: int = 0):
            super().__init__()
            self.K = int(K)
            self.F = int(F)
            self.hidden = int(hidden)
            self.gru = nn.GRU(input_size=self.K + self.F, hidden_size=self.hidden, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(self.hidden, self.hidden),
                nn.ReLU(),
                nn.Linear(self.hidden, self.K),
            )
            self._train_scale = None   # (K,) on CPU
            self._doy_n_harm = 0       # int

        def forward(self, x: "torch.Tensor", h0: "torch.Tensor" = None):
            out, h = self.gru(x, h0)
            last = out[:, -1, :]
            log_sigma = self.head(last)
            return log_sigma, h


    def train_gru_vol(
        u_tr: np.ndarray,
        doy_tr: np.ndarray,
        Lw: int,
        hidden: int,
        epochs: int,
        lr: float,
        weight_decay: float,
        device: str = "cpu",
        seed: int = 0,
        doy_n_harm: int = 2,
        bs: int = 256,
    ) -> "GRUVol":
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        u_np = np.asarray(u_tr, dtype=np.float32)
        doy_tr = np.asarray(doy_tr, dtype=np.float32).reshape(-1)
        if u_np.shape[0] != doy_tr.shape[0]:
            raise ValueError("u_tr and doy_tr must align in length.")

        # robust scale (ON)
        scale = np.median(np.abs(u_np), axis=0).astype(np.float32)
        scale = np.maximum(scale, 1e-6)
        u_np_s = u_np / scale[None, :]

        F_np = doy_fourier_features(doy_tr, int(doy_n_harm))  # (T,F)
        F = int(F_np.shape[1])

        # keep base arrays on CPU; batch to device
        u_cpu = torch.from_numpy(u_np_s)   # (T,K)
        f_cpu = torch.from_numpy(F_np)     # (T,F)

        T, K = u_cpu.shape
        if T <= Lw + 10:
            raise ValueError(f"Not enough points to train GRUVol: T={T}, Lw={Lw}")

        model = GRUVol(K=K, hidden=hidden, F=F).to(device)
        opt = optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

        t_idx = np.arange(Lw, T, dtype=int)
        n = int(t_idx.size)

        model.train()
        for _ in range(int(epochs)):
            perm = np.random.permutation(n)
            for i in range(0, n, int(bs)):
                sel = t_idx[perm[i:i+int(bs)]]

                xb_list = []
                yb_list = []
                for t in sel:
                    u_win = u_cpu[t-Lw:t]         # (Lw,K)
                    f_win = f_cpu[t-Lw:t]         # (Lw,F)
                    xb_list.append(torch.cat([u_win, f_win], dim=1))
                    yb_list.append(u_cpu[t])      # (K,)
                xb = torch.stack(xb_list, dim=0).to(device)
                yb = torch.stack(yb_list, dim=0).to(device)

                opt.zero_grad(set_to_none=True)
                log_sigma, _ = model(xb)
                log_sigma = torch.clamp(log_sigma, min=-8.0, max=8.0)
                sigma = torch.exp(log_sigma)
                loss = 0.5 * torch.mean((yb / sigma) ** 2 + 2.0 * log_sigma)
                loss.backward()
                opt.step()

        model.eval()
        model._train_scale = torch.tensor(scale, dtype=torch.float32)  # CPU
        model._doy_n_harm = int(doy_n_harm)
        return model


    def gru_init_state_from_history(
        gru_model: "GRUVol",
        u_hist: np.ndarray,
        doy_hist: np.ndarray,
        device: str = "cpu",
    ):
        """Initialize hidden state from (Lw,K) u_hist and (Lw,) doy_hist."""
        u_hist = np.asarray(u_hist, np.float32)
        doy_hist = np.asarray(doy_hist, np.float32).reshape(-1)
        if u_hist.shape[0] != doy_hist.shape[0]:
            raise ValueError("u_hist and doy_hist must align.")
        K = u_hist.shape[1]

        # scale inputs (ON)
        sc = gru_model._train_scale.detach().cpu().numpy().reshape(-1).astype(np.float32)
        u_s = u_hist / np.maximum(sc[None, :], 1e-6)

        F_np = doy_fourier_features(doy_hist, int(getattr(gru_model, "_doy_n_harm", 0)))
        x = np.concatenate([u_s, F_np], axis=1)  # (Lw, K+F)

        x_t = torch.tensor(x[None, :, :], dtype=torch.float32, device=device)
        _, h = gru_model.gru(x_t)
        return h


    def gru_sigma_from_state(
        gru_model: "GRUVol",
        h,
    ):
        """
        Compute sigma from the CURRENT hidden state h (which already summarizes history up to t-1).
        This matches the batch-trained semantics: sigma_t is a function of the last-step hidden.
        Returns sigma in RAW units (same units as u_t).
        """
        import torch
        sc = gru_model._train_scale.detach().cpu().numpy().reshape(-1).astype(np.float32)
    
        # PyTorch GRU: h has shape (num_layers, batch, hidden). Last layer is h[-1].
        last = h[-1]  # (batch, hidden)
        log_sigma = torch.clamp(gru_model.head(last), min=-8.0, max=8.0)
        sigma_scaled = torch.exp(log_sigma).detach().cpu().numpy().reshape(-1).astype(np.float64)
    
        sigma = sigma_scaled * sc.astype(np.float64)
        return sigma
    
    
    def gru_advance_state(
        gru_model: "GRUVol",
        h,
        u_new: np.ndarray,
        doy_new: float,
        device: str = "cpu",
    ):
        """
        Advance hidden state by feeding the *newly realized* u_t (and doy_t).
        """
        import torch
    
        u_new = np.asarray(u_new, np.float32).reshape(1, -1)  # (1,K)
        sc = gru_model._train_scale.detach().cpu().numpy().reshape(-1).astype(np.float32)
        u_s = u_new / np.maximum(sc[None, :], 1e-6)
    
        F_np = doy_fourier_features(
            np.array([doy_new], np.float32),
            int(getattr(gru_model, "_doy_n_harm", 0))
        )
        x = np.concatenate([u_s, F_np], axis=1)  # (1, K+F)
        x_t = torch.tensor(x[None, :, :], dtype=torch.float32, device=device)  # (1,1,K+F)
    
        _, h2 = gru_model.gru(x_t, h)
        return h2



    def gru_predict_sigma_series(
        gru_model: "GRUVol",
        u_all: np.ndarray,
        doy_all: np.ndarray,
        Lw: int,
        device: str = "cpu",
        bs: int = 512,
    ) -> np.ndarray:
        """Predict sigma_hat[t] (RAW units) for all t; NaN for t<Lw. Memory-safe."""
        u_all = np.asarray(u_all, np.float32)
        doy_all = np.asarray(doy_all, np.float32).reshape(-1)
        if u_all.shape[0] != doy_all.shape[0]:
            raise ValueError("u_all and doy_all must align.")

        T, K = u_all.shape
        sig = np.full((T, K), np.nan, dtype=np.float32)
        if T <= Lw:
            return sig

        sc = gru_model._train_scale.detach().cpu().numpy().reshape(-1).astype(np.float32)
        u_s = u_all / np.maximum(sc[None, :], 1e-6)

        F_np = doy_fourier_features(doy_all, int(getattr(gru_model, "_doy_n_harm", 0)))
        u_cpu = torch.from_numpy(u_s)
        f_cpu = torch.from_numpy(F_np)

        t_list = np.arange(Lw, T, dtype=int)

        gru_model.eval()
        with torch.no_grad():
            for i in range(0, t_list.size, int(bs)):
                sel = t_list[i:i+int(bs)]
                xb_list = []
                for t in sel:
                    u_win = u_cpu[t-Lw:t]
                    f_win = f_cpu[t-Lw:t]
                    xb_list.append(torch.cat([u_win, f_win], dim=1))
                xb = torch.stack(xb_list, dim=0).to(device)

                log_sigma, _ = gru_model(xb)
                log_sigma = torch.clamp(log_sigma, min=-8.0, max=8.0)
                sigma_scaled = torch.exp(log_sigma)
                sigma = sigma_scaled * torch.from_numpy(sc).to(sigma_scaled.device)[None, :]
                sig[sel] = sigma.detach().cpu().numpy().astype(np.float32)

        return sig
        
    def gru_forward_sigma_series(
        gru_model: "GRUVol",
        u_all: np.ndarray,
        doy_all: np.ndarray,
        Lw: int,
        device: str = "cpu",
    ) -> np.ndarray:
        """
        Forward (stateful) sigma series:
          - initialize hidden state from the first Lw observations
          - then step through time sequentially using *true* u_{t-1}
        This matches how simulation uses gru_step_sigma for the active GRU sigma path.
    
        Returns:
          sig: (T,K) float32 with NaN for t < Lw
        """
        u_all = np.asarray(u_all, np.float32)
        doy_all = np.asarray(doy_all, np.float32).reshape(-1)
        if u_all.shape[0] != doy_all.shape[0]:
            raise ValueError("u_all and doy_all must align.")
        T, K = u_all.shape
    
        sig = np.full((T, K), np.nan, dtype=np.float32)
        if T <= Lw:
            return sig
    
        # state summarizes history up to t=Lw-1
        h = gru_init_state_from_history(gru_model, u_all[:Lw], doy_all[:Lw], device=device)
        
        for t in range(Lw, T):
            # sigma_t depends on history up to t-1 (already in h)
            s = gru_sigma_from_state(gru_model, h)
            sig[t] = np.asarray(s, np.float32)
        
            # now ingest the newly observed u_t to prepare for sigma_{t+1}
            h = gru_advance_state(gru_model, h, u_all[t], float(doy_all[t]), device=device)

    
        return sig
        
    def gru_forward_logcorr_series(
        gru_model: "GRUVol",
        u_all: np.ndarray,
        base_sigma_all: np.ndarray,
        doy_all: np.ndarray,
        Lw: int,
        device: str = "cpu",
    ) -> np.ndarray:
        """
        Forward (stateful) log-correction series for GRU correction model.
        Returns (T,K) with NaN for t < Lw.
        """
        import numpy as np
        import torch
    
        u_all = np.asarray(u_all, np.float32)
        base_sigma_all = np.asarray(base_sigma_all, np.float32)
        doy_all = np.asarray(doy_all, np.float32).reshape(-1)
        if u_all.shape != base_sigma_all.shape:
            raise ValueError("u_all and base_sigma_all must have same shape.")
        if u_all.shape[0] != doy_all.shape[0]:
            raise ValueError("u_all and doy_all must align.")
        T, K = u_all.shape
    
        out = np.full((T, K), np.nan, dtype=np.float32)
        if T <= Lw:
            return out
    
        # correction GRU uses z=u/base as input
        z_all = u_all / np.maximum(base_sigma_all, 1e-6)
    
        h = gru_init_state_from_history(gru_model, z_all[:Lw], doy_all[:Lw], device=device)
    
        for t in range(Lw, T):
            # predict logcorr from current state (same as gru_sigma_from_state but output is logcorr)
            last = h[-1]
            logcorr = torch.clamp(gru_model.head(last), min=-8.0, max=8.0)
            out[t] = logcorr.detach().cpu().numpy().reshape(-1).astype(np.float32)
    
            # advance using z_t (not u_t)
            h = gru_advance_state(gru_model, h, z_all[t], float(doy_all[t]), device=device)
    
        return out



    def train_gru_vol_correction(
        u_tr: np.ndarray,
        base_sigma_tr: np.ndarray,
        doy_tr: np.ndarray,
        Lw: int,
        hidden: int,
        epochs: int,
        lr: float,
        weight_decay: float,
        device: str = "cpu",
        seed: int = 0,
        doy_n_harm: int = 2,
        bs: int = 256,
        eps: float = 1e-8,
        clip_logcorr: float = 1.5,
        ) -> "GRUVol":
        """
        Train GRU to predict a *log-variance correction* on top of a base sigma(t).

        Target per time t:
            y_t = 0.5 * log( (u_t^2 + eps) / (base_sigma_t^2 + eps) )
        so exp(y_t) is a multiplicative correction on sigma.

        Inputs:
            x_win = [ (u/base_sigma) history , doy_fourier ] over last Lw steps
        Model outputs:
            logcorr_t (K,) which should be near 0 if base_sigma already perfect.
        """
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        u = np.asarray(u_tr, dtype=np.float32)
        base = np.asarray(base_sigma_tr, dtype=np.float32)
        doy_tr = np.asarray(doy_tr, dtype=np.float32).reshape(-1)

        if u.shape != base.shape:
            raise ValueError(f"u_tr and base_sigma_tr must have same shape, got {u.shape} vs {base.shape}")
        if u.shape[0] != doy_tr.shape[0]:
            raise ValueError("u_tr and doy_tr must align in length.")

        T, K = u.shape
        if T <= Lw + 10:
            raise ValueError(f"Not enough points to train GRU correction: T={T}, Lw={Lw}")

        # input: z = u/base
        z = u / np.maximum(base, 1e-6)

        # target: log sigma-correction (per component)
        y = 0.5 * (np.log(u**2 + eps) - np.log(base**2 + eps))
        y = np.clip(y, -float(clip_logcorr), float(clip_logcorr)).astype(np.float32)

        F_np = doy_fourier_features(doy_tr, int(doy_n_harm))
        F = int(F_np.shape[1])

        z_cpu = torch.from_numpy(z)        # (T,K)
        y_cpu = torch.from_numpy(y)        # (T,K)
        f_cpu = torch.from_numpy(F_np)     # (T,F)

        model = GRUVol(K=K, hidden=hidden, F=F).to(device)
        opt = optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

        t_idx = np.arange(Lw, T, dtype=int)
        n = int(t_idx.size)

        model.train()
        for _ in range(int(epochs)):
            perm = np.random.permutation(n)
            for i in range(0, n, int(bs)):
                sel = t_idx[perm[i:i+int(bs)]]

                xb_list = []
                yb_list = []
                for t in sel:
                    z_win = z_cpu[t-Lw:t]     # (Lw,K)
                    f_win = f_cpu[t-Lw:t]     # (Lw,F)
                    xb_list.append(torch.cat([z_win, f_win], dim=1))
                    yb_list.append(y_cpu[t])  # (K,)

                xb = torch.stack(xb_list, dim=0).to(device)
                yb = torch.stack(yb_list, dim=0).to(device)

                opt.zero_grad(set_to_none=True)
                pred, _ = model(xb)  # pred is "log_sigma" head, we interpret as logcorr
                pred = torch.clamp(pred, min=-float(clip_logcorr), max=float(clip_logcorr))

                # simple regression loss (robust + stable)
                loss = torch.mean((pred - yb) ** 2)
                loss.backward()
                opt.step()

        model.eval()
        # store "train scale" = 1 so existing step/predict code isn't used
        model._train_scale = torch.ones((K,), dtype=torch.float32)
        model._doy_n_harm = int(doy_n_harm)
        return model


    def gru_predict_logcorr_series(
        gru_model: "GRUVol",
        u_all: np.ndarray,
        base_sigma_all: np.ndarray,
        doy_all: np.ndarray,
        Lw: int,
        device: str = "cpu",
        bs: int = 512,
        clip_logcorr: float = 1.5,
        ) -> np.ndarray:
        """
        Predict logcorr[t] (K dims), NaN for t<Lw.
        Uses z = u/base as the input history.
        """
        u_all = np.asarray(u_all, np.float32)
        base = np.asarray(base_sigma_all, np.float32)
        doy_all = np.asarray(doy_all, np.float32).reshape(-1)
        if u_all.shape != base.shape:
            raise ValueError("u_all and base_sigma_all must have same shape.")
        if u_all.shape[0] != doy_all.shape[0]:
            raise ValueError("u_all and doy_all must align.")

        T, K = u_all.shape
        out = np.full((T, K), np.nan, dtype=np.float32)
        if T <= Lw:
            return out

        z = u_all / np.maximum(base, 1e-6)
        F_np = doy_fourier_features(doy_all, int(getattr(gru_model, "_doy_n_harm", 0)))

        z_cpu = torch.from_numpy(z)
        f_cpu = torch.from_numpy(F_np)

        t_list = np.arange(Lw, T, dtype=int)
        gru_model.eval()
        with torch.no_grad():
            for i in range(0, t_list.size, int(bs)):
                sel = t_list[i:i+int(bs)]
                xb_list = []
                for t in sel:
                    z_win = z_cpu[t-Lw:t]
                    f_win = f_cpu[t-Lw:t]
                    xb_list.append(torch.cat([z_win, f_win], dim=1))
                xb = torch.stack(xb_list, dim=0).to(device)

                pred, _ = gru_model(xb)
                pred = torch.clamp(pred, min=-float(clip_logcorr), max=float(clip_logcorr))
                out[sel] = pred.detach().cpu().numpy().astype(np.float32)

        return out


    






if not TORCH_OK:
    def _torch_required(*args, **kwargs):
        raise ImportError("PyTorch is required for GRU training and simulation; install torch or select M1/M2.")

    # Keep the Gaussian/Student-t VAR kernels importable without optional torch.
    train_gru_vol = _torch_required
    gru_init_state_from_history = _torch_required
    gru_sigma_from_state = _torch_required
    gru_advance_state = _torch_required
    gru_predict_sigma_series = _torch_required
    gru_forward_sigma_series = _torch_required
    gru_forward_logcorr_series = _torch_required
    train_gru_vol_correction = _torch_required
    gru_predict_logcorr_series = _torch_required

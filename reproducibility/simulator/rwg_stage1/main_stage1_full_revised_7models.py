#!/usr/bin/env python3
# main_stage1.py
#
# RWG Stage-1 (paper-facing):
#   - TRAIN-only PCA -> K* by TRAIN explained variance
#   - Mean+Scale model on PCs: A/B/C/D selection + Theil–Sen drift (CI gated) + optional external covariates
#   - VARX(p) on STANDARDIZED residuals eps = (PC - mean_hat)/scale_hat (TRAIN-only)
#   - Teacher-forced innovations u_t
#   - EWMA vol -> per-component gamma calibration -> correlation/cholesky
#   - Whiteness diagnostics on TEST: u, z, z_w (and squared for ARCH tests inside whiteness_table)
#   - WG episode-based MC evaluation in LARGE-SCALE grid space:
#       * simulate in PC space ONLY (no grid-path tensors)
#       * evaluate month-scale trajectories using non-overlapping TEST episodes (see cfg.episode_*)

import os
import datetime
import math
import json
import time
import argparse
import traceback
import numpy as np
import pandas as pd
import copy


from rwg_stage1.config import CFG
from rwg_stage1.utils import (
    mkdirp, ts_tag, safe_name, save_json,
    make_expanding_year_splits, pick_pixel_subset,
    bootstrap_year_blocks_stat, ci_from_bootstrap
)

from rwg_stage1.simulation import simulate_paths_models_torch_mc_batched

from rwg_stage1.io import load_region_npz
from rwg_stage1.pca import (
    fit_train_pca_full_covariance,
    choose_K_train_explained_variance,
    project_pcs
)

from rwg_stage1.core import (whiten_rows_by_Lcorr,season_id_from_doy,
    enforce_var_stability, varx_extract_A_mats, var_spectral_radius,
    standardize_covariates_train_only,
    seasonal_eps_with_ABCD_and_drift,
    fit_varx_train,
    fit_varx_train_seasonal,
    one_step_innovations_all_times,
    one_step_innovations_all_times_seasonal,
    ewma_sigma_from_u,
    calibrate_gamma_train,
    calibrate_gamma_by_coverage,
    corr_cholesky_from_train,
    corr_cholesky_from_train_seasonal,
    corr_cholesky_from_train_smooth,
    estimate_student_t_df,
    select_var_lag,
    train_gru_vol,
    gru_predict_sigma_series,
    gru_forward_sigma_series,
    TORCH_OK
)

from rwg_stage1.eval_mc import eval_models_fold
from rwg_stage1.eigenspace import principal_angles, subspace_distance
from rwg_stage1.metrics import (
    whiteness_table, whiteness_table_by_dim, pass_rates, gaussian_innovation_scores, mahalanobis_coverage,
    cross_correlation_summary, standardized_tail_summary
)


# ============================================================
# Logging helpers (HPC-safe)
# ============================================================
def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def log_block(title: str):
    bar = "=" * (len(title) + 4)
    log(bar)
    log(f"| {title} |")
    log(bar)


def log_kv(d: dict):
    for k, v in d.items():
        log(f"  - {k}: {v}")

def apply_region_overrides(cfg: CFG, region: str) -> CFG:
    """Return a deep-copied cfg with region overrides applied (shallow key overwrite)."""
    out = copy.deepcopy(cfg)
    reg = str(region).lower()
    ov = getattr(out, "region_overrides", {}).get(reg, {})
    if not isinstance(ov, dict):
        return out
    for k, v in ov.items():
        setattr(out, k, v)
    return out


# ============================================================
# Small robustness helpers
# ============================================================


def _requested_model_set(cfg: CFG):
    bases = [str(s) for s in getattr(cfg, "base_models", ["M1", "M2", "M3"]) if str(s)]
    hybrids = [str(s) for s in getattr(cfg, "hybrid_bases", []) if str(s)] if bool(getattr(cfg, "hybrid_enable", False)) else []
    out = set(bases + hybrids)
    if not out:
        out = {"M1", "M2", "M3"}
    return out

def _lags_to_list(x):
    """whiteness_table expects iterables; cfg may pass ints."""
    if x is None:
        return []
    if isinstance(x, (int, np.integer)):
        return [int(x)]
    if isinstance(x, (list, tuple)):
        return [int(v) for v in x]
    if isinstance(x, np.ndarray):
        return [int(v) for v in x.reshape(-1).tolist()]
    try:
        return [int(v) for v in list(x)]
    except Exception:
        return [int(x)]


def _require_nonempty_split(tr, te, region, fold_id):
    if tr is None or te is None:
        raise ValueError(f"Split returned None for region={region} fold={fold_id}.")
    tr = np.asarray(tr, dtype=int)
    te = np.asarray(te, dtype=int)
    if tr.size == 0 or te.size == 0:
        raise ValueError(
            f"Empty train/test split for region={region} fold={fold_id}: |tr|={tr.size}, |te|={te.size}"
        )
    return tr, te



def _parse_int_list(s: str):
    if s is None:
        return []
    if isinstance(s, (list, tuple)):
        return [int(x) for x in s]
    s = str(s).strip()
    if not s:
        return []
    return [int(x) for x in s.split(",") if str(x).strip()]

def _season_name(sid: int) -> str:
    return ["DJF","MAM","JJA","SON"][int(sid)]


def _enforce_var_stability_if_enabled(varx_obj: dict, cfg: CFG, out_dir: str):
    """Optionally shrink VAR companion eigenvalues to lie inside target radius.

    Notes:
      - For non-seasonal VARX: directly shrink A_i blocks in varx['beta'].
      - For seasonal VARX: shrink each season's beta separately.
    """
    if not bool(getattr(cfg, "var_stability_enable", False)):
        return varx_obj

    target = float(getattr(cfg, "var_stability_target", 0.98))
    info = {"target": target}

    if bool(varx_obj.get("seasonal", False)):
        betas_new = []
        rho_pre, rho_post, scales = [], [], []
        for b in varx_obj["beta_by_season"]:
            tmp = {"beta": b, "p": int(varx_obj["p"]), "K": int(varx_obj["K"]), "q": int(varx_obj.get("q", 0))}
            tmp2 = enforce_var_stability(tmp, target_radius=target)
            betas_new.append(tmp2["beta"])
            rho_pre.append(float(tmp2.get("stability_rho_pre", np.nan)))
            rho_post.append(float(tmp2.get("stability_rho_post", np.nan)))
            scales.append(float(tmp2.get("stability_scale", 1.0)))
        varx_obj = dict(varx_obj)
        varx_obj["beta_by_season"] = betas_new
        info.update({"rho_pre_by_season": rho_pre, "rho_post_by_season": rho_post, "scale_by_season": scales})
    else:
        varx_obj = enforce_var_stability(varx_obj, target_radius=target)
        info.update({
            "rho_pre": float(varx_obj.get("stability_rho_pre", np.nan)),
            "rho_post": float(varx_obj.get("stability_rho_post", np.nan)),
            "scale": float(varx_obj.get("stability_scale", 1.0)),
        })

    save_json(os.path.join(out_dir, "var_stability.json"), info)
    return varx_obj


def _acf_pacf_1d(x: np.ndarray, max_lag: int = 60):
    """Compute ACF and (approx) PACF for a 1D series.

    PACF is computed via Yule--Walker / Durbin recursion on the autocovariances.
    This is deterministic, lightweight, and avoids optional statsmodels deps.
    """
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size < max(10, max_lag + 5):
        lags = np.arange(0, max_lag + 1)
        return lags, np.full_like(lags, np.nan, dtype=float), np.full_like(lags, np.nan, dtype=float)

    x = x - np.mean(x)
    n = x.size
    # autocov up to max_lag
    acov = np.array([np.dot(x[: n - k], x[k:]) / (n - k) for k in range(max_lag + 1)], dtype=np.float64)
    acf = acov / max(acov[0], 1e-12)

    # Durbin-Levinson recursion for PACF
    pacf = np.zeros(max_lag + 1, dtype=np.float64)
    pacf[0] = 1.0
    phi = np.zeros(max_lag + 1, dtype=np.float64)
    sig = acov[0]
    for k in range(1, max_lag + 1):
        if sig <= 1e-12:
            pacf[k:] = np.nan
            break
        num = acov[k] - np.dot(phi[1:k], acov[1:k][::-1])
        phi_k = num / sig
        phi_old = phi.copy()
        phi[k] = phi_k
        for j in range(1, k):
            phi[j] = phi_old[j] - phi_k * phi_old[k - j]
        sig = sig * (1.0 - phi_k ** 2)
        pacf[k] = phi_k

    lags = np.arange(0, max_lag + 1)
    return lags, acf, pacf
    
    
def _normalize_sigma_trainlevel(sig_all: np.ndarray,
                               train_idx: np.ndarray,
                               cfg: CFG,
                               *,
                               mode: str = "arith") -> np.ndarray:
    """
    Normalize each component's sigma path using TRAIN only so unconditional
    component scale is handled by gamma and sigma retains relative time variation.
    """
    sfloor = float(getattr(cfg, "sigma_floor", 1e-6))
    sig = np.maximum(np.asarray(sig_all, dtype=np.float64), sfloor)
    tr = np.asarray(train_idx, dtype=int).reshape(-1)
    if tr.size == 0:
        return sig.astype(np.float32)
    mode = str(mode).lower()
    if mode == "geom":
        denom = np.exp(np.nanmean(np.log(np.maximum(sig[tr], sfloor)), axis=0))
    else:
        denom = np.nanmean(sig[tr], axis=0)
    denom = np.nan_to_num(denom, nan=1.0, posinf=1.0, neginf=1.0)
    denom = np.maximum(denom, sfloor)
    out = sig / denom[None, :]
    return np.maximum(out, sfloor).astype(np.float32)


def _gamma_settings_for_model(cfg: CFG, model_name: str):
    name = str(model_name).upper()
    if name == "M1":
        mode = str(getattr(cfg, "m1_gamma_mode", getattr(cfg, "gamma_mode", "levels")))
        level = float(getattr(cfg, "m1_gamma_level", getattr(cfg, "gamma_level", 0.90)))
        levels = tuple(getattr(cfg, "gamma_levels", (0.5, 0.8, 0.9, 0.95, 0.99)))
    elif name == "M2":
        mode = str(getattr(cfg, "m2_gamma_mode", getattr(cfg, "gamma_mode", "levels")))
        level = float(getattr(cfg, "m2_gamma_level", getattr(cfg, "gamma_level", 0.90)))
        levels = tuple(getattr(cfg, "gamma_levels", (0.5, 0.8, 0.9, 0.95, 0.99)))
    else:
        mode = str(getattr(cfg, "gamma_mode", "levels"))
        level = float(getattr(cfg, "gamma_level", 0.90))
        levels = tuple(getattr(cfg, "gamma_levels", (0.5, 0.8, 0.9, 0.95, 0.99)))
    return mode, level, levels


def _cap_sigma_series(sig_all: np.ndarray, train_idx: np.ndarray, cfg: CFG, *, tag: str) -> np.ndarray:
    sig = np.asarray(sig_all, dtype=np.float64)
    if sig.size == 0:
        return sig.astype(np.float32)
    enable = bool(getattr(cfg, f"{tag}_sigma_cap_enable", False))
    mult = float(getattr(cfg, f"{tag}_sigma_cap_mult", 3.0))
    if (not enable) or mult <= 0:
        return sig.astype(np.float32)
    tr = np.asarray(train_idx, dtype=int).reshape(-1)
    if tr.size == 0:
        return sig.astype(np.float32)
    base = np.nanmean(sig[tr], axis=0)
    base = np.nan_to_num(base, nan=1.0, posinf=1.0, neginf=1.0)
    cap = np.maximum(base * mult, float(getattr(cfg, "sigma_floor", 1e-6)))
    return np.minimum(sig, cap[None, :]).astype(np.float32)


def _calibrate_m1_gamma(u_tr: np.ndarray, cfg: CFG) -> np.ndarray:
    K = int(np.asarray(u_tr).shape[1])
    if not bool(getattr(cfg, "m1_gamma_enable", True)):
        return np.ones((K,), dtype=np.float32)
    std_ref = np.std(np.asarray(u_tr, dtype=np.float64), axis=0, ddof=1)
    std_ref = np.maximum(std_ref, float(getattr(cfg, "sigma_floor", 1e-6)))
    sigma_ref = np.repeat(std_ref[None, :], repeats=int(np.asarray(u_tr).shape[0]), axis=0)
    mode, level, levels = _gamma_settings_for_model(cfg, "M1")
    gamma = calibrate_gamma_train(np.asarray(u_tr, dtype=np.float64), sigma_ref, mode=mode, level=level, levels=levels)
    gamma = np.asarray(gamma, dtype=np.float64)
    if bool(getattr(cfg, "m1_gamma_scalar", True)):
        g = float(np.nanmedian(gamma[np.isfinite(gamma)])) if np.any(np.isfinite(gamma)) else 1.0
        gamma = np.full((K,), g, dtype=np.float64)
    lo, hi = tuple(getattr(cfg, "m1_gamma_bounds", (0.9, 1.5)))
    gamma = np.clip(np.nan_to_num(gamma, nan=1.0, posinf=1.0, neginf=1.0), float(lo), float(hi))
    return gamma.astype(np.float32)


def _whiteness_rejection_rate(x: np.ndarray, prefix: str, lb_lags, arch_lags, alpha: float = 0.05):
    """Fraction of per-dimension LB/ARCH tests rejected at level alpha."""
    try:
        df = whiteness_table_by_dim(x, prefix, lb_lags, arch_lags)
    except Exception:
        return np.nan, 0
    if df is None or len(df) == 0 or "pvalue" not in df.columns:
        return np.nan, 0
    pvals = pd.to_numeric(df["pvalue"], errors="coerce").to_numpy(dtype=float)
    pvals = pvals[np.isfinite(pvals)]
    if pvals.size == 0:
        return np.nan, 0
    return float(np.mean(pvals < float(alpha))), int(pvals.size)


def _postprocess_sigma_series(sig_raw_all: np.ndarray,
                              base_sigma_all: np.ndarray,
                              cfg: CFG,
                              *,
                              tag: str = "gru") -> np.ndarray:
    """
    Post-process a predicted sigma series.

    For independent GRU-vol (paper-ready M3), we only sanitize and floor the
    GRU sigma path, then handle unconditional scale separately through TRAIN-only
    normalization and gamma calibration. This keeps M3 genuinely distinct from
    the EWMA backbone used by M2.

    If independent mode is disabled, fall back to the older anchored design:
      1) sanitize + floor
      2) ratio clip vs baseline sigma
      3) log-space blend with baseline

    Returns float32 array shaped (T,K).
    """
    sfloor = float(getattr(cfg, "sigma_floor", 1e-6))
    sig = np.asarray(sig_raw_all, dtype=np.float64)
    sig = np.nan_to_num(sig, nan=sfloor, posinf=sfloor, neginf=sfloor)
    sig = np.maximum(sig, sfloor)

    if bool(getattr(cfg, "gru_sigma_independent", False)) and str(tag).lower() == "gru":
        return sig.astype(np.float32)

    base = np.asarray(base_sigma_all, dtype=np.float64)
    base = np.nan_to_num(base, nan=sfloor, posinf=sfloor, neginf=sfloor)
    base = np.maximum(base, sfloor)

    ratio_clip = float(getattr(cfg, f"{tag}_sigma_clip", getattr(cfg, "gru_sigma_clip", 4.0)))
    ratio_clip = float(max(ratio_clip, 1.0))
    ratio = sig / base
    ratio = np.clip(ratio, 1.0 / ratio_clip, ratio_clip)
    sig_clip = base * ratio

    lam = float(getattr(cfg, f"{tag}_sigma_blend", getattr(cfg, "gru_sigma_blend", 0.65)))
    lam = float(np.clip(lam, 0.0, 1.0))
    out = np.exp((1.0 - lam) * np.log(base) + lam * np.log(np.maximum(sig_clip, sfloor)))
    return out.astype(np.float32)



def _build_corr_object_from_mode(z_tr: np.ndarray, doy_tr: np.ndarray, cfg: CFG, mode: str):
    mode = str(mode).lower()
    tr_local = np.arange(z_tr.shape[0], dtype=int)
    if mode == "seasonal":
        return corr_cholesky_from_train_seasonal(z_tr, train_idx=tr_local, doy=doy_tr, jitter=float(getattr(cfg, "corr_jitter", 1e-6)))
    if mode == "smooth":
        n_knots = int(getattr(cfg, "corr_smooth_n_knots", 24))
        knots = np.linspace(1, 366, num=max(4, n_knots), endpoint=False).astype(int)
        return corr_cholesky_from_train_smooth(
            z_tr, train_idx=tr_local, doy=doy_tr, knots=knots,
            bandwidth=float(getattr(cfg, "corr_smooth_bandwidth", 20.0)),
            jitter=float(getattr(cfg, "corr_jitter", 1e-6)),
            min_eff_n=int(getattr(cfg, "corr_smooth_min_eff_n", 200)),
        )
    return corr_cholesky_from_train(z_tr, jitter=float(getattr(cfg, "corr_jitter", 1e-6)))


def _save_corr_object(prefix_path: str, corr_obj):
    if isinstance(corr_obj, dict):
        if bool(corr_obj.get("seasonal", False)):
            np.savez(prefix_path + "_seasonal.npz", **{
                "Corr_by_season": np.stack(corr_obj["Corr_by_season"], axis=0),
                "L_by_season": np.stack(corr_obj["L_by_season"], axis=0),
                "season_counts": np.array(corr_obj["season_counts"], dtype=int),
            })
        elif bool(corr_obj.get("smooth", False)):
            np.savez(prefix_path + "_smooth.npz", **{
                "knots": np.array(corr_obj["knots"], dtype=int),
                "bandwidth": np.array([float(corr_obj.get("bandwidth", np.nan))], dtype=np.float32),
                "Corr_by_knot": np.stack(corr_obj["Corr_by_knot"], axis=0),
                "L_by_knot": np.stack(corr_obj["L_by_knot"], axis=0),
                "eff_n": np.array(corr_obj.get("eff_n", []), dtype=np.float32),
            })
        else:
            np.savez(prefix_path + "_dict.npz", **{"dummy": np.array([0])})
    else:
        np.save(prefix_path + "_Corr.npy", np.asarray(corr_obj, np.float32))


def _innovation_inner_split(n: int, cfg: CFG):
    n = int(n)
    val_days = int(getattr(cfg, "innovation_tune_val_days", 365 * 5))
    min_train = int(getattr(cfg, "innovation_tune_min_train_days", 365 * 8))
    if n < max(min_train + 120, 365 * 3):
        return None, None
    n_val = min(val_days, max(120, n // 3))
    n_train = n - n_val
    if n_train < min_train:
        n_train = min_train
        n_val = n - n_train
    if n_val < 120 or n_train < 365:
        return None, None
    return np.arange(n_train, dtype=int), np.arange(n_train, n, dtype=int)


def _corr_L_for_doy(corr_obj, doy_t: int):
    if isinstance(corr_obj, dict):
        if bool(corr_obj.get("seasonal", False)) or ("L_by_season" in corr_obj):
            sid = int(season_id_from_doy(np.asarray([int(doy_t)], dtype=float))[0])
            return np.asarray(corr_obj["L_by_season"][sid], dtype=np.float64)
        if bool(corr_obj.get("smooth", False)) or ("L_by_knot" in corr_obj):
            knots = np.asarray(corr_obj["knots"], dtype=int).reshape(-1)
            dist = np.abs(int(doy_t) - knots)
            dist = np.minimum(dist, 366 - dist)
            return np.asarray(corr_obj["L_by_knot"][int(np.argmin(dist))], dtype=np.float64)
        if "L" in corr_obj:
            return np.asarray(corr_obj["L"], dtype=np.float64)
        raise ValueError(f"Unrecognized corr object keys: {list(corr_obj.keys())}")
    return np.asarray(corr_obj, dtype=np.float64)


def _sigma_cov_stack(sig_eff: np.ndarray, corr_obj, doy_rows: np.ndarray) -> np.ndarray:
    sig_eff = np.asarray(sig_eff, dtype=np.float64)
    doy_rows = np.asarray(doy_rows, dtype=int).reshape(-1)
    n, K = sig_eff.shape
    Sig = np.zeros((n, K, K), dtype=np.float64)
    for i in range(n):
        L = _corr_L_for_doy(corr_obj, int(doy_rows[i]))
        R = L @ L.T
        d = np.diag(sig_eff[i])
        Sig[i] = d @ R @ d + 1e-8 * np.eye(K)
    return Sig


def _innovation_objective(u_val: np.ndarray, sig_eff_val: np.ndarray, corr_obj, doy_val: np.ndarray, cfg: CFG):
    u_val = np.asarray(u_val, dtype=np.float64)
    sig_eff_val = np.maximum(np.asarray(sig_eff_val, dtype=np.float64), float(getattr(cfg, "sigma_floor", 1e-6)))
    doy_val = np.asarray(doy_val, dtype=int)
    Sig = _sigma_cov_stack(sig_eff_val, corr_obj, doy_val)
    scores = gaussian_innovation_scores(u_val, Sig)
    z_val = u_val / np.maximum(sig_eff_val, 1e-12)
    zw_val = whiten_rows_by_Lcorr(z_val, corr_obj, doy_for_rows=doy_val if isinstance(corr_obj, dict) else None)
    cov = mahalanobis_coverage(scores["mahal"].to_numpy(), int(u_val.shape[1]), levels=tuple(getattr(cfg, "innovation_score_levels", (0.8,0.9,0.95))))
    levs = tuple(float(x) for x in getattr(cfg, "innovation_score_levels", (0.8,0.9,0.95)))
    cov_err = float(np.mean([abs(float(cov.get(f"cov_q{int(100*l)}", np.nan)) - l) for l in levs]))
    cc = cross_correlation_summary(zw_val)
    tail = standardized_tail_summary(zw_val, quantiles=(0.9, 0.95))
    alpha = float(getattr(cfg, "innovation_whiteness_alpha", 0.05))
    reject_frac, n_white_tests = _whiteness_rejection_rate(
        zw_val, "zw_", getattr(cfg, "lb_lags", [1,2,5,10]), getattr(cfg, "arch_lags", [1,2,5,10]), alpha=alpha
    )
    nll_mean = float(np.nanmean(scores["nll"]))
    zw_std = float(tail.get("std", np.nan))
    zw_offdiag = float(cc.get("offdiag_mean_abs", np.nan))
    sigma_logstd_mean = float(np.mean(np.std(np.log(np.maximum(sig_eff_val, 1e-12)), axis=0)))
    score = float(nll_mean)
    score += float(getattr(cfg, "innovation_weight_cov_err", 0.50)) * cov_err
    score += float(getattr(cfg, "innovation_weight_std", 0.20)) * abs(zw_std - 1.0)
    score += float(getattr(cfg, "innovation_weight_offdiag", 0.15)) * zw_offdiag
    score += float(getattr(cfg, "innovation_weight_whiteness", 0.25)) * float(0.0 if not np.isfinite(reject_frac) else reject_frac)
    score -= float(getattr(cfg, "innovation_weight_sigma_var", 0.05)) * sigma_logstd_mean
    details = {
        "score": float(score),
        "nll_mean": float(nll_mean),
        "cov_err": float(cov_err),
        "zw_std": float(zw_std),
        "zw_offdiag_mean_abs": float(zw_offdiag),
        "zw_whiteness_penalty": float(0.0 if not np.isfinite(reject_frac) else reject_frac),
        "zw_reject_frac": float(0.0 if not np.isfinite(reject_frac) else reject_frac),
        "zw_whiteness_n_tests": int(n_white_tests),
        "sigma_logstd_mean": float(sigma_logstd_mean),
    }
    return float(score), details


def _tune_m2_lambda(u_tr: np.ndarray, doy_tr: np.ndarray, cfg: CFG):
    tr_loc, va_loc = _innovation_inner_split(u_tr.shape[0], cfg)
    if tr_loc is None:
        return float(getattr(cfg, "ewma_lambda", 0.95)), pd.DataFrame()
    rows = []
    best = None
    mode = str(getattr(cfg, "corr_mode", "seasonal")).lower()
    for lam in tuple(getattr(cfg, "m2_lambda_grid", (0.85,0.90,0.93,0.95,0.97))):
        try:
            sig_all = ewma_sigma_from_u(u_tr, lam=float(lam), eps=float(getattr(cfg, "sigma_floor", 1e-6)))
            sig_all = _normalize_sigma_trainlevel(sig_all, tr_loc, cfg, mode=getattr(cfg, "sigma_normalize_mode", "arith"))
            sig_all = _cap_sigma_series(sig_all, tr_loc, cfg, tag="m2")
            mode_g, level_g, levels_g = _gamma_settings_for_model(cfg, "M2")
            gamma = calibrate_gamma_train(u_tr[tr_loc], sig_all[tr_loc], mode=mode_g, level=level_g, levels=levels_g)
            z_tr = u_tr[tr_loc] / np.maximum(sig_all[tr_loc] * gamma[None, :], 1e-12)
            corr_obj = _build_corr_object_from_mode(z_tr, np.asarray(doy_tr)[tr_loc], cfg, mode)
            score, det = _innovation_objective(u_tr[va_loc], sig_all[va_loc] * gamma[None, :], corr_obj, np.asarray(doy_tr)[va_loc], cfg)
            rows.append({"lambda": float(lam), **det})
        except Exception as e:
            rows.append({"lambda": float(lam), "score": np.nan, "error": str(e)})
    df = pd.DataFrame(rows)
    good = df[np.isfinite(df.get("score", np.nan))]
    if len(good):
        best = float(good.sort_values(["score", "lambda"], ascending=[True, True]).iloc[0]["lambda"])
    else:
        best = float(getattr(cfg, "ewma_lambda", 0.95))
    return best, df


def _tune_gru_hyperparameters(u_tr: np.ndarray, doy_tr: np.ndarray, base_sigma_all: np.ndarray, cfg: CFG):
    tr_loc, va_loc = _innovation_inner_split(u_tr.shape[0], cfg)
    if tr_loc is None or (not TORCH_OK) or (not bool(getattr(cfg, "gru_tune_enable", True))):
        return int(getattr(cfg, "gru_L", 30)), int(getattr(cfg, "gru_hidden", 128)), pd.DataFrame()
    rows = []
    best = None
    mode = str(getattr(cfg, "m3_corr_mode", "seasonal")).lower()
    val_epochs = int(getattr(cfg, "gru_tune_epochs", max(40, int(getattr(cfg, "gru_epochs", 200) // 2))))
    for Lw in tuple(getattr(cfg, "gru_L_grid", (15,30,45))):
        for hidden in tuple(getattr(cfg, "gru_hidden_grid", (64,128))):
            try:
                if int(tr_loc[-1]) <= int(Lw) + 20 or int(va_loc[0]) <= int(Lw):
                    continue
                gru = train_gru_vol(
                    u_tr=u_tr[tr_loc],
                    doy_tr=np.asarray(doy_tr)[tr_loc],
                    Lw=int(Lw),
                    hidden=int(hidden),
                    epochs=int(val_epochs),
                    lr=float(getattr(cfg, "gru_lr", 3e-4)),
                    weight_decay=float(getattr(cfg, "gru_wd", 5e-4)),
                    device=str(getattr(cfg, "torch_device", "cpu")),
                    seed=int(getattr(cfg, "seed", 0)),
                    doy_n_harm=int(getattr(cfg, "gru_doy_harm", 2)),
                    bs=int(getattr(cfg, "gru_bs", 256)),
                )
                sig_all = gru_forward_sigma_series(
                    gru_model=gru, u_all=u_tr, doy_all=doy_tr, Lw=int(Lw),
                    device=str(getattr(cfg, "torch_device", "cpu")),
                ).astype(np.float32)
                sig_all = _postprocess_sigma_series(sig_raw_all=sig_all, base_sigma_all=base_sigma_all, cfg=cfg, tag="gru")
                sig_all = _normalize_sigma_trainlevel(sig_all, tr_loc, cfg, mode=getattr(cfg, "sigma_normalize_mode", "arith"))
                sig_all = _cap_sigma_series(sig_all, tr_loc, cfg, tag="m3")
                avail_tr = tr_loc[tr_loc >= int(Lw)]
                avail_va = va_loc[va_loc >= int(Lw)]
                if avail_tr.size < 120 or avail_va.size < 60:
                    continue
                mode_g, level_g, levels_g = _gamma_settings_for_model(cfg, "M3")
                gamma = calibrate_gamma_train(u_tr[avail_tr], sig_all[avail_tr], mode=mode_g, level=level_g, levels=levels_g)
                z_tr = u_tr[avail_tr] / np.maximum(sig_all[avail_tr] * gamma[None, :], 1e-12)
                corr_obj = _build_corr_object_from_mode(z_tr, np.asarray(doy_tr)[avail_tr], cfg, mode)
                score, det = _innovation_objective(u_tr[avail_va], sig_all[avail_va] * gamma[None, :], corr_obj, np.asarray(doy_tr)[avail_va], cfg)
                rows.append({"gru_L": int(Lw), "gru_hidden": int(hidden), **det})
            except Exception as e:
                rows.append({"gru_L": int(Lw), "gru_hidden": int(hidden), "score": np.nan, "error": str(e)})
    df = pd.DataFrame(rows)
    good = df[np.isfinite(df.get("score", np.nan))]
    if len(good):
        best_row = good.sort_values(["score", "gru_L", "gru_hidden"], ascending=[True, True, True]).iloc[0]
        return int(best_row["gru_L"]), int(best_row["gru_hidden"]), df
    return int(getattr(cfg, "gru_L", 30)), int(getattr(cfg, "gru_hidden", 128)), df


def residual_temporal_byK_grid(Y: np.ndarray, mu_tr: np.ndarray, Vt_tr: np.ndarray, PCs_all: np.ndarray,
                               idx: np.ndarray, pix: np.ndarray, K_list, lags):
    """
    Compute mean pixel ACF of residual grid after removing top-K EOFs:
        R^{(K)} = Y - mu_tr - PCs[:, :K] @ Vt_tr[:K]
    evaluated on subset pix, for times in idx.
    Returns rows with columns: split, K, lag, acf_mean, acf_median, acf_p90_abs
    """
    Y = np.asarray(Y, np.float64)
    mu = np.asarray(mu_tr, np.float64).reshape(-1)
    Vt = np.asarray(Vt_tr, np.float64)         # (Kmax, D)
    PCs = np.asarray(PCs_all, np.float64)      # (T, Kmax)
    idx = np.asarray(idx, dtype=int)
    pix = np.asarray(pix, dtype=int)

    Yp = Y[np.ix_(idx, pix)]                   # (n, d_pix)
    mup = mu[pix][None, :]                     # (1, d_pix)

    rows = []
    for K in K_list:
        K = int(K)
        if K == 0:
            R = Yp - mup
        else:
            Vk = Vt[:K, :][:, pix]             # (K, d_pix)
            Pk = PCs[idx, :K]                  # (n, K)
            R = (Yp - mup) - (Pk @ Vk)         # (n, d_pix)

        # per-lag pixelwise autocorr
        for lag in lags:
            lag = int(lag)
            if R.shape[0] <= lag + 5:
                acfs = np.full((R.shape[1],), np.nan)
            else:
                a = R[:-lag, :]
                b = R[lag:, :]
                a = a - np.mean(a, axis=0, keepdims=True)
                b = b - np.mean(b, axis=0, keepdims=True)
                num = np.mean(a * b, axis=0)
                den = np.sqrt(np.mean(a * a, axis=0) * np.mean(b * b, axis=0)) + 1e-12
                acfs = num / den

            rows.append(dict(
                K=int(K),
                lag=int(lag),
                acf_mean=float(np.nanmean(acfs)),
                acf_median=float(np.nanmedian(acfs)),
                acf_p90_abs=float(np.nanquantile(np.abs(acfs), 0.90)),
            ))
    return pd.DataFrame(rows)
    
def plot_residual_temporal_byK(df: pd.DataFrame, out_png: str, title: str = ""):
    """
    Plot mean ACF vs lag for each K (PCs removed).
    df must have columns: K, lag, acf_mean, split
    """
    import matplotlib.pyplot as plt

    # prefer TRAIN curves in the plot, but include TEST dashed if present
    splits = sorted(df["split"].unique().tolist()) if "split" in df.columns else ["train"]

    plt.figure()
    for split in splits:
        d = df[df["split"] == split] if "split" in df.columns else df
        for K in sorted(d["K"].unique()):
            dk = d[d["K"] == K].sort_values("lag")
            if dk.empty:
                continue
            # solid for train, dashed for test
            ls = "-" if split == "train" else "--"
            plt.plot(dk["lag"].values, dk["acf_mean"].values, linestyle=ls, marker="o", label=f"{split}: K={K}")

    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Lag (days)")
    plt.ylabel("Mean pixel ACF of residual grid")
    if title:
        plt.title(title)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def eof_stability_diagnostics(Y: np.ndarray, years: np.ndarray, train_idx: np.ndarray, K_list, block_years: int, step_years: int, pca_device: str="cpu"):
    """Compute EOF subspace stability across decades using principal angles.

    We fit EOFs on successive TRAIN blocks of length `block_years` and compare to a reference EOF
    fit on all TRAIN. Results are summarized by max/mean principal angle (degrees).
    """
    Y = np.asarray(Y, np.float32)
    years = np.asarray(years, dtype=int)
    tr = np.asarray(train_idx, dtype=int)
    y_tr = years[tr]
    y0, y1 = int(y_tr.min()), int(y_tr.max())
    mu_ref, Vt_ref, s_ref = fit_train_pca_full_covariance(Y[tr], device=pca_device)


    rows = []
    for K in K_list:
        Vk_ref = Vt_ref[:K].T  # (D,K)
        start = y0
        while start + block_years - 1 <= y1:
            end = start + block_years - 1
            blk = tr[(y_tr >= start) & (y_tr <= end)]
            if blk.size < 365 * 3:
                start += step_years
                continue
            mu_blk, Vt_blk, s_blk = fit_train_pca_full_covariance(Y[blk], device=pca_device)
            Vk_blk = Vt_blk[:K].T

            ang = principal_angles(Vk_ref, Vk_blk) * 180.0 / np.pi
            rows.append(dict(K=int(K), start_year=int(start), end_year=int(end),
                             mean_angle_deg=float(np.mean(ang)), max_angle_deg=float(np.max(ang)),
                             proj_fro=float(subspace_distance(Vk_ref, Vk_blk, metric="proj_fro")),
                             n_days=int(blk.size)))
            start += step_years
    return pd.DataFrame(rows)



# ============================================================
# Residual (grid-scale) covariance add-on (optional)
# ============================================================
def _compute_resid_sd_train(Y: np.ndarray, mu_tr: np.ndarray, VtK: np.ndarray, PCsK_all: np.ndarray,
                           train_idx: np.ndarray, H: int, W: int, cfg: CFG, out_dir: str):
    """Compute residual diagnostics on TRAIN and save them.

    Residual field:
        R_t = Y_t - mu_tr - PCs_t @ VtK

    Outputs (written to out_dir):
      - resid_sd.npy : per-pixel std of residuals on TRAIN (original units)
      - resid_gp_params.json : seasonal adjacent-correlation + implied lengthscales for several kernels
      - resid_variogram_by_season.csv : simple radial semivariogram (diagnostic)
    Returns:
      resid_sd (D,), sigma_pix (float), resid_gp_ell_by_season (np.ndarray shape (4,))
    """
    mkdirp(out_dir)

    D = int(H * W)
    Ytr = np.asarray(Y[train_idx], np.float64)                      # (N,D)
    PCtr = np.asarray(PCsK_all[train_idx], np.float64)              # (N,K)
    VtK = np.asarray(VtK, np.float64)                               # (K,D)
    mu_tr = np.asarray(mu_tr, np.float64).reshape(D,)

    R = Ytr - (mu_tr[None, :] + PCtr @ VtK)                         # (N,D)
    sd = np.std(R, axis=0).astype(np.float32)                       # (D,)
    sd = np.nan_to_num(sd, nan=0.0, posinf=0.0, neginf=0.0)
    np.save(os.path.join(out_dir, "resid_sd.npy"), sd)

    # ---------- adjacent correlation diagnostics ----------
    # Standardize residuals by pixel sd to estimate spatial correlation in a scale-free way
    sdsafe = np.maximum(sd.astype(np.float64), 1e-8)
    Rz = (R / sdsafe[None, :]).reshape(R.shape[0], H, W)

    # season labels from cfg-provided dates/doy
    # We'll reconstruct doy from cfg if present via fold metadata; fallback to uniform season 0.
    # Caller should also store season-wise parameters into fold_pack.
    # Here: compute per-season corr using available 'train_doy' saved earlier if present on cfg at runtime.
    train_doy = getattr(cfg, "_train_doy_cache", None)
    if train_doy is None:
        # fallback: treat all as one season (DJF)
        sid = np.zeros((Rz.shape[0],), dtype=int)
    else:
        sid = season_id_from_doy(np.asarray(train_doy, dtype=float)).astype(int)

    # sample cap (speed)
    max_days = int(getattr(cfg, "resid_gp_est_n_days", 300))
    rng = np.random.default_rng(int(getattr(cfg, "seed", 0) + 2026))

    ell_by_season = np.zeros((4,), dtype=np.float32)
    corr_by_season = np.zeros((4,), dtype=np.float32)
    kern = str(getattr(cfg, "resid_gp_kernel", "matern32")).lower()

    # helper: compute implied ell for different kernels from corr at d=1
    def corr_to_ell(c, kernel):
        c = float(np.clip(c, 1e-6, 0.999999))
        if kernel in ("rbf", "se", "gaussian"):
            return float(1.0 / math.sqrt(max(-2.0*math.log(c), 1e-6)))
        if kernel in ("exp", "matern12", "matern_12"):
            return float(1.0 / max(-math.log(c), 1e-6))
        if kernel in ("matern32", "matern_32"):
                        # Solve c = (1 + a) exp(-a), a = sqrt(3)/ell
            a = max(1e-3, -math.log(c))
            for _ in range(50):
                f = (1.0 + a) * math.exp(-a) - c
                fp = -a * math.exp(-a)
                if abs(fp) < 1e-10:
                    break
                a_new = a - f / fp
                if a_new <= 1e-6:
                    a_new = 1e-6
                if abs(a_new - a) < 1e-10:
                    a = a_new
                    break
                a = a_new
            return float((math.sqrt(3.0)) / max(a, 1e-6))
        # default
                    # Solve c = (1 + a) exp(-a), a = sqrt(3)/ell
            a = max(1e-3, -math.log(c))
            for _ in range(50):
                f = (1.0 + a) * math.exp(-a) - c
                fp = -a * math.exp(-a)
                if abs(fp) < 1e-10:
                    break
                a_new = a - f / fp
                if a_new <= 1e-6:
                    a_new = 1e-6
                if abs(a_new - a) < 1e-10:
                    a = a_new
                    break
                a = a_new
            return float((math.sqrt(3.0)) / max(a, 1e-6))

    # radial semivariogram diagnostic (simple, small set of lags)
    lags = np.array([1,2,3,4,6,8,10], dtype=int)
    vario_rows = []

    for s in range(4):
        idx_s = np.where(sid == s)[0]
        if idx_s.size == 0:
            corr_s = 0.0
        else:
            take = idx_s if idx_s.size <= max_days else rng.choice(idx_s, size=max_days, replace=False)
            Rsz = Rz[take]  # (Ns,H,W)
            corr_s = _estimate_resid_adjacent_corr(Rsz)
        corr_by_season[s] = float(corr_s)
        ell_by_season[s] = float(corr_to_ell(corr_s, kern))

        # semivariogram approx on standardized residuals (scale-free)
        if idx_s.size > 0:
            take = idx_s if idx_s.size <= min(max_days, 150) else rng.choice(idx_s, size=min(max_days,150), replace=False)
            Rsz = Rz[take]  # (Ns,H,W)
            for hlag in lags:
                # horizontal + vertical increments
                dx = Rsz[:, :, :-hlag] - Rsz[:, :, hlag:]
                dy = Rsz[:, :-hlag, :] - Rsz[:, hlag:, :]
                g = 0.5 * float(np.mean(dx*dx) + np.mean(dy*dy))
                vario_rows.append({"season": int(s), "lag": int(hlag), "gamma": g})

    # baseline sigma_pix for gaussian smoothing (keep your previous heuristic)
    # from adjacent corr: for Gaussian smoothing corr ~ exp(-1/(4*sigma^2)) (rough heuristic)
    # invert with safety.
    try:
        cbar = float(np.clip(np.mean(corr_by_season), 1e-6, 0.999999))
        sigma_est = math.sqrt(1.0 / max(-4.0 * math.log(cbar), 1e-6))
    except Exception:
        sigma_est = float(getattr(cfg, "resid_smooth_sigma_pix", 1.5))

    # write diagnostics
    params = {
        "kernel": kern,
        "corr_adjacent_by_season": [float(x) for x in corr_by_season],
        "ell_by_season": [float(x) for x in ell_by_season],
        "sigma_pix_baseline": float(sigma_est),
        "lags_used": [int(x) for x in lags],
    }
    with open(os.path.join(out_dir, "resid_gp_params.json"), "w") as f:
        json.dump(params, f, indent=2)

    if len(vario_rows) > 0:
        pd.DataFrame(vario_rows).to_csv(os.path.join(out_dir, "resid_variogram_by_season.csv"), index=False)

    return sd, float(sigma_est), ell_by_season



# ============================================================
# External covariates loader (optional)
# ============================================================

def get_external_covariates(data: dict, train_idx: np.ndarray, cfg: CFG, region: str):
    """
    External covariates loader with TRAIN-only standardization.

    Supports:
      (i) NPZ-embedded Xcov (daily aligned already)
      (ii) CSV covariates, including *monthly* timestamps (e.g. "MM-YYYY", "YYYY-MM")

    Key design:
      - We align covariates to the daily target dates via an *as-of* merge (last observation carried forward).
      - We apply an optional causal lag (cov_lag_days) by shifting covariates forward in time.
      - Missing values are filled by forward-fill; any leading missing values are back-filled once
        (constant extrapolation at the start), so we never silently zero-out covariates.
    """
    # ------------------------------------------------------------
    # 1) Prefer NPZ-embedded covariates if present
    # ------------------------------------------------------------
    Xcov_raw = data.get("Xcov", None)
    if Xcov_raw is not None:
        Xcov_raw = np.asarray(Xcov_raw)
        if Xcov_raw.ndim != 2 or Xcov_raw.shape[0] != data["Y"].shape[0]:
            raise ValueError(f"Bad NPZ Xcov shape: {Xcov_raw.shape}")
        if Xcov_raw.shape[1] == 0:
            cfg._cov_names = list(data.get("Xcov_names", []))
            return None
        cfg._cov_names = list(data.get("Xcov_names", [f"cov_{i+1}" for i in range(Xcov_raw.shape[1])]))
        # Do NOT zero-fill: standardize with NaN-aware train-only stats.
        Xcov, _, _ = standardize_covariates_train_only(Xcov_raw, train_idx)
        return Xcov

    # ------------------------------------------------------------
    # 2) Otherwise load CSV if provided
    # ------------------------------------------------------------
    if not getattr(cfg, "cov_csv_path", ""):
        return None

    csv_path = str(cfg.cov_csv_path)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"cfg.cov_csv_path not found: {csv_path}")

    df = pd.read_csv(csv_path)

    date_col = str(getattr(cfg, "cov_date_col", "date"))
    if date_col not in df.columns:
        raise ValueError(f"Cov CSV missing date col '{date_col}'. cols={list(df.columns)}")

    # optional per-region filtering
    reg_col = str(getattr(cfg, "cov_region_col", "")).strip()
    if reg_col:
        if reg_col not in df.columns:
            raise ValueError(f"Cov CSV missing region col '{reg_col}'. cols={list(df.columns)}")
        df = df[df[reg_col].astype(str).str.lower() == str(region).lower()]

    # numeric covariate columns
    cov_cols = [c for c in df.columns
                if c not in {date_col, reg_col}
                and pd.api.types.is_numeric_dtype(df[c])]
    if len(cov_cols) == 0:
        return None
    cfg._cov_names = list(cov_cols)

    # -----------------------
    # Robust date parsing
    # -----------------------
    def _parse_monthly_like(x):
        if pd.isna(x):
            return pd.NaT
        s = str(x).strip()
        if not s:
            return pd.NaT
        # common formats: "MM-YYYY", "MM/YYYY", "YYYY-MM", "YYYY/MM", full ISO
        for fmt in ("%m-%Y", "%m/%Y", "%Y-%m", "%Y/%m", "%Y-%m-%d", "%m-%d-%Y", "%m/%d/%Y"):
            try:
                return pd.Timestamp(datetime.datetime.strptime(s, fmt))
            except Exception:
                pass
        # fallback: pandas parser
        try:
            return pd.to_datetime(s, errors="coerce")
        except Exception:
            return pd.NaT

    df[date_col] = df[date_col].apply(_parse_monthly_like)
    df = df.dropna(subset=[date_col]).sort_values(date_col)

    # If CSV is monthly, collapse to month by taking mean (or first) in case of duplicates
    # and align to month-start timestamps.
    df["__month__"] = df[date_col].dt.to_period("M")
    dfm = df.groupby("__month__", as_index=False)[cov_cols].mean()
    dfm["date"] = df["__month__"].drop_duplicates().sort_values().dt.to_timestamp(how="start").values
    dfm = dfm.sort_values("date").set_index("date")

    # Fill missing months (forward-fill), then allow a single back-fill for leading gaps
    dfm = dfm.ffill().bfill()

    # Target daily index aligned to data["dates"]
    dates = pd.to_datetime(data["dates"])
    idx_daily = pd.DatetimeIndex(dates).sort_values()

    # As-of merge: last observed month value carried forward (no lookahead)
    base = pd.DataFrame({"date": idx_daily})
    cov = dfm.reset_index().rename(columns={"index": "date"})
    merged = pd.merge_asof(base, cov, on="date", direction="backward")

    # Restore original order of dates in the dataset
    merged = merged.set_index("date").reindex(pd.DatetimeIndex(pd.to_datetime(data["dates"])))

    Xcov_raw = merged[cov_cols].to_numpy(dtype=np.float64)

    # Causal lag: shift forward by lag_days so X[t] uses info available at/before t
    lag = int(getattr(cfg, "cov_lag_days", 0))
    if lag > 0:
        Xs = np.full_like(Xcov_raw, np.nan, dtype=np.float64)
        Xs[lag:, :] = Xcov_raw[:-lag, :]
        Xcov_raw = Xs

    # Fill missing values by last observation (ffill), then bfill any initial NaNs.
    Xcov_raw = pd.DataFrame(Xcov_raw).ffill().bfill().to_numpy(dtype=np.float64)

    # TRAIN-only standardization (NaN-safe)
    Xcov, _, _ = standardize_covariates_train_only(Xcov_raw, train_idx)
    return Xcov

def covariate_effects_by_season(PCsK_all, doy, t_years, train_idx, Xcov, cfg, dates):
    from rwg_stage1.core import season_id_from_doy
    sid = season_id_from_doy(doy).astype(int)
    years = pd.to_datetime(dates).year.to_numpy()

    B = int(getattr(cfg, "bootstrap_B", 200))
    seed0 = int(getattr(cfg, "bootstrap_seed", 1234))
    ridge = float(getattr(cfg, "ridge_mean", 1e-3))

    rows = []
    K = PCsK_all.shape[1]
    q = Xcov.shape[1]

    # build "harmonics+drift only" design
    from rwg_stage1.core import _harmonics  # if not exported, copy harmonics code locally
    H = _harmonics(doy, int(cfg.n_harm))
    t_center = t_years - float(np.mean(t_years[train_idx]))

    Z0 = np.concatenate([np.ones((len(doy),1)), H, t_center[:,None]], axis=1)

    for j in range(K):
        y = PCsK_all[:, j]

        # fit baseline (no cov) on TRAIN
        Z0tr = Z0[train_idx]
        beta0 = np.linalg.lstsq(Z0tr, y[train_idx], rcond=None)[0]
        resid0 = y - (Z0 @ beta0)

        # now within-season: resid0 ~ cov
        for s in range(4):
            idx_s = train_idx[sid[train_idx] == s]
            if idx_s.size < 300:
                continue
            ys = resid0[idx_s]
            Xs = Xcov[idx_s]

            # ridge
            XtX = Xs.T @ Xs + ridge*np.eye(q)
            bhat = np.linalg.solve(XtX, Xs.T @ ys)

            # R2
            yhat = Xs @ bhat
            ssr = float(np.sum((ys - yhat)**2))
            sst = float(np.sum((ys - np.mean(ys))**2) + 1e-12)
            r2 = 1.0 - ssr/sst

            # bootstrap by year blocks
            def stat_fn(samp_idx):
                yb = resid0[samp_idx]
                Xb = Xcov[samp_idx]
                XtXb = Xb.T @ Xb + ridge*np.eye(q)
                return np.linalg.solve(XtXb, Xb.T @ yb)

            stats = bootstrap_year_blocks_stat(years, idx_s, B=B, seed=seed0 + 17*j + s, stat_fn=stat_fn)
            if len(stats) == 0:
                continue
            Bmat = np.vstack(stats)

            cov_names = getattr(cfg, "_cov_names", [f"cov_{i+1}" for i in range(q)])

            for qq in range(q):
                mean_b, lo_b, hi_b = ci_from_bootstrap(Bmat[:, qq], level=0.95)
                cov_name = str(cov_names[qq]) if qq < len(cov_names) else f"cov_{qq+1}"

                rows.append(dict(
                    pc=int(j + 1),
                    season=_season_name(s),
                    covariate=int(qq + 1),
                    covariate_name=cov_name,
                    beta=float(bhat[qq]),                 # point estimate from ridge fit
                    beta_boot_mean=float(mean_b),
                    beta_ci_lo=float(lo_b),
                    beta_ci_hi=float(hi_b),
                    r2=float(r2),
                    n=int(idx_s.size),
                ))



    return pd.DataFrame(rows)


# ============================================================
# One fold
# ============================================================
def region_one_fold(run_dir, region, fold_id, train_idx, test_idx, cfg: CFG):

    cfg = copy.deepcopy(cfg)
    log_block(f"{region.upper()} | Fold {fold_id:02d} START")

    reg_dir = os.path.join(run_dir, "regions", safe_name(region), f"fold_{fold_id:02d}")
    mkdirp(reg_dir)

    try:
        # --------------------------------------------------------
        # Load data
        # --------------------------------------------------------
        log("Loading region data")
        data = load_region_npz(cfg.data_root, region)

        Y = data["Y"]              # (T, D)
        dates = data["dates"]      # (T,)
        doy = data["doy"]          # (T,)
        t_years = data["t_years"]  # (T,)
        H, W, D = int(data["H"]), int(data["W"]), int(data["D"])
        T = int(Y.shape[0])

        train_idx, test_idx = _require_nonempty_split(train_idx, test_idx, region, fold_id)
        train_idx = np.asarray(train_idx, dtype=int)
        test_idx = np.asarray(test_idx, dtype=int)

        lb_lags = _lags_to_list(getattr(cfg, "lb_lags", None))
        arch_lags = _lags_to_list(getattr(cfg, "arch_lags", None))

        log_kv({
            "T": T,
            "D": D,
            "H": H,
            "W": W,
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "train_start": str(pd.to_datetime(dates[train_idx[0]]).date()),
            "train_end": str(pd.to_datetime(dates[train_idx[-1]]).date()),
            "test_start": str(pd.to_datetime(dates[test_idx[0]]).date()),
            "test_end": str(pd.to_datetime(dates[test_idx[-1]]).date()),
            "TORCH_OK": bool(TORCH_OK),
            "lb_lags": lb_lags,
            "arch_lags": arch_lags,
            "episode_length": int(getattr(cfg, "episode_length", cfg.episode_length)),
            "episode_stride": int(getattr(cfg, "episode_stride", getattr(cfg, "episode_length", cfg.episode_length))),
            "episode_jitter": int(getattr(cfg, "episode_jitter", 0)),
        })

        save_json(os.path.join(reg_dir, "split_meta.json"), {
            "region": region,
            "fold_id": int(fold_id),
            "train_start": str(pd.to_datetime(dates[train_idx[0]]).date()),
            "train_end": str(pd.to_datetime(dates[train_idx[-1]]).date()),
            "test_start": str(pd.to_datetime(dates[test_idx[0]]).date()),
            "test_end": str(pd.to_datetime(dates[test_idx[-1]]).date()),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "T": int(T), "D": int(D), "H": int(H), "W": int(W),
        })

        # --------------------------------------------------------
        # TRAIN-only PCA
        # --------------------------------------------------------
        log("Fitting TRAIN-only PCA (full covariance)")
        mu_tr, Vt_tr, s_tr = fit_train_pca_full_covariance(Y[train_idx], device=cfg.pca_device, K_max=int(getattr(cfg, "K_max", 20)))

        PCs_all = project_pcs(Y, mu_tr, Vt_tr)  # (T, D_pca)

        # --------------------------------------------------------
        # NEW: Grid residual temporal dependence vs K (EOF truncation diagnostic)
        # --------------------------------------------------------
        if bool(getattr(cfg, "resid_temporal_byK_enable", True)):
            try:
                diag_dir0 = os.path.join(reg_dir, "diagnostics")
                mkdirp(diag_dir0)

                pixK = pick_pixel_subset(D, int(getattr(cfg, "resid_temporal_byK_pixels", 1024)),
                                         seed=int(cfg.seed + 1000 + int(fold_id)))

                K_list = list(getattr(cfg, "resid_temporal_byK_K_list", [0,1,2,3,4,5,6,8,10]))
                Kmax_avail = int(Vt_tr.shape[0])
                K_list = [k for k in K_list if int(k) <= Kmax_avail]
                if 0 not in K_list: K_list = [0] + K_list


                lags = list(getattr(cfg, "resid_temporal_byK_lags", [1,2,3,5,7,14]))

                df_tr = residual_temporal_byK_grid(Y, mu_tr, Vt_tr, PCs_all, train_idx, pixK, K_list, lags)
                df_tr["split"] = "train"
                df_te = residual_temporal_byK_grid(Y, mu_tr, Vt_tr, PCs_all, test_idx, pixK, K_list, lags)
                df_te["split"] = "test"

                dfK = pd.concat([df_tr, df_te], axis=0, ignore_index=True)
                dfK.to_csv(os.path.join(diag_dir0, "residual_temporal_byK.csv"), index=False)
                plot_residual_temporal_byK(
                    dfK,
                    os.path.join(diag_dir0, "residual_temporal_byK.png"),
                    title=f"{region.upper()} fold {fold_id:02d}: grid residual ACF vs PCs removed"
                )

            except Exception as e:
                log(f"WARNING: residual_temporal_byK failed: {e}")


        log("Selecting K* via TRAIN explained variance")
        K_star, ev_info = choose_K_train_explained_variance(
            s_tr,
            n_train=len(train_idx),
            ev_thresh=cfg.pca_ev_thresh,
            K_max=cfg.K_max,
            K_grid=cfg.K_grid,
        )
        log_kv({"K_star": int(K_star), "cumEV@K": float(ev_info["cum_ev"][K_star - 1])})

        save_json(os.path.join(reg_dir, "pca_summary.json"), {
            "K_star": int(K_star),
            "pca_ev_thresh": float(cfg.pca_ev_thresh),
            **ev_info,
        })

        # --------------------------------------------------------
        # NEW: Sensitivity of EOF truncation to explained-variance threshold
        # --------------------------------------------------------
        if bool(getattr(cfg, "k_sensitivity_enable", True)):
            try:
                taus = list(getattr(cfg, "k_sensitivity_thresholds", [0.90, 0.95, 0.97, 0.99]))
                rows = []
                # Use a dense grid up to K_max to make this diagnostic interpretable
                K_grid_dense = list(range(1, int(getattr(cfg, "K_max", K_star)) + 1))
                for tau in taus:
                    K_tau, info_tau = choose_K_train_explained_variance(
                        s_tr,
                        n_train=len(train_idx),
                        ev_thresh=float(tau),
                        K_max=int(getattr(cfg, "K_max", K_star)),
                        K_grid=K_grid_dense,
                    )
                    rows.append({
                        "ev_thresh": float(tau),
                        "K_star": int(K_tau),
                        "cumEV_at_K": float(info_tau["cum_ev"][int(K_tau) - 1]),
                    })
                df_sens = pd.DataFrame(rows)
                df_sens.to_csv(os.path.join(reg_dir, "K_sensitivity.csv"), index=False)
            except Exception as e:
                log(f"WARNING: K_sensitivity diagnostic failed: {e}")

        # --------------------------------------------------------
        # EOF/PC subspace stability diagnostics (TRAIN-only blocks)
        # --------------------------------------------------------
        if bool(getattr(cfg, "eof_stability_enable", False)):
            try:
                years = pd.to_datetime(dates).year.to_numpy()
                K_list = list(getattr(cfg, "eof_stability_K_list", [int(K_star)]))
                block_years = int(getattr(cfg, "eof_stability_block_years", 10))
                step_years = int(getattr(cfg, "eof_stability_step_years", 5))
                df_eof = eof_stability_diagnostics(
                    Y=Y,
                    years=years,
                    train_idx=train_idx,
                    K_list=K_list,
                    block_years=block_years,
                    step_years=step_years,
                    pca_device=str(getattr(cfg, "pca_device", "cpu")),
                )
                df_eof.to_csv(os.path.join(reg_dir, "eof_stability.csv"), index=False)
            except Exception as e:
                log(f"WARNING: EOF stability diagnostics failed: {e}")

        VtK = Vt_tr[:K_star]              # (K, D)
        PCsK_all = PCs_all[:, :K_star]    # (T, K)

        # --------------------------------------------------------
        # Residual field model stats (TRAIN-only; optional)
        # --------------------------------------------------------
        resid_sd = None
        resid_sigma_pix = None
        resid_gp_ell_by_season = None   # <-- ADD THIS

        if bool(getattr(cfg, "resid_enable", False)):
            try:
                cfg._train_doy_cache = np.asarray(doy)[train_idx]
                resid_sd, resid_sigma_pix, resid_gp_ell_by_season = _compute_resid_sd_train(
                    Y=Y,
                    mu_tr=mu_tr,
                    VtK=VtK,
                    PCsK_all=PCsK_all,
                    train_idx=train_idx,
                    H=H,
                    W=W,
                    cfg=cfg,
                    out_dir=reg_dir,
                )
            except Exception as e:
                log(f"WARNING: residual stats computation failed: {e}")
                resid_sd, resid_sigma_pix, resid_gp_ell_by_season = None, None, None

        # IMPORTANT: DO NOT materialize Y_ls_all = (T,D).
        # LS projection is done on-demand in eval_mc.py as: y = mu_tr + PC @ VtK

        # --------------------------------------------------------
        # External covariates (optional)
        # --------------------------------------------------------
        log("External covariates (optional) -> Xcov")
        Xcov_all = get_external_covariates(data, train_idx, cfg, region=region)


        cov_mode = getattr(cfg, "cov_mode", "both")
        Xcov_mean = None if cov_mode in ("none", "varx") else Xcov_all
        Xcov_varx = None if cov_mode in ("none", "mean") else Xcov_all
        if Xcov_mean is not None and Xcov_mean.shape[1] > 0:
            df_cov = covariate_effects_by_season(
                PCsK_all, doy, t_years, train_idx, Xcov_mean, cfg, dates
            )
            df_cov.to_csv(
                os.path.join(reg_dir, "covariate_effects_by_season.csv"),
                index=False
            )

            # ----------------------------
            # Rank covariates by (PC, season) effect size and stability
            # ----------------------------
            df_rank = df_cov.copy()
            df_rank["ci_width"] = (df_rank["beta_ci_hi"] - df_rank["beta_ci_lo"]).abs()
            df_rank["effect_abs"] = df_rank["beta_boot_mean"].abs()
            df_rank["stability_score"] = df_rank["effect_abs"] / (df_rank["ci_width"] + 1e-12)

            q = int(Xcov_mean.shape[1])
            topN = min(int(getattr(cfg, "cov_rank_topN", 10)), q)


            df_rank = df_rank.sort_values(
                ["pc", "season", "stability_score", "effect_abs"],
                ascending=[True, True, False, False],
            )

            df_top = df_rank.groupby(["pc", "season"], as_index=False).head(topN)

            df_rank.to_csv(os.path.join(reg_dir, "covariate_rankings_full.csv"), index=False)
            df_top.to_csv(os.path.join(reg_dir, "covariate_rankings_top.csv"), index=False)



        # --------------------------------------------------------
        # Mean+Scale model in PC space (ABCD + drift CI gating)
        # --------------------------------------------------------
        log("Mean+Scale model on PCs: ABCD selection + drift")
        eps_all, mean_hat, scale_hat, fit_info, mean_coef_df, scale_coef_df = seasonal_eps_with_ABCD_and_drift(
            PCs=PCsK_all,
            doy=doy,
            t_years=t_years,
            train_idx=train_idx,
            cfg=cfg,
            Xcov=Xcov_mean,
        )
        fit_info.to_csv(os.path.join(reg_dir, "mean_model_fit_info.csv"), index=False)
        mean_coef_df.to_csv(os.path.join(reg_dir, "mean_model_coefs.csv"), index=False)
        scale_coef_df.to_csv(os.path.join(reg_dir, "scale_model_coefs.csv"), index=False)
        

        # ----------------------------
        # Covariate effect diagnostics by season (PC1 focus)
        # ----------------------------
        # ----------------------------
        # Covariate effect diagnostics by season & PC (TRAIN only)
        # Goal: quantify covariate association with PC residuals after removing
        #       seasonal harmonics + (optional) drift, but NOT subtracting covariate term.
        # ----------------------------
        if Xcov_mean is not None and Xcov_mean.shape[1] > 0 and bool(getattr(cfg, "cov_ablation_enable", False)):
            try:
                from rwg_stage1.core import season_id_from_doy
                sid = season_id_from_doy(doy).astype(int)
        
                years = pd.to_datetime(dates).year.to_numpy()
                B = int(getattr(cfg, "bootstrap_B", 200))
                seed0 = int(getattr(cfg, "bootstrap_seed", 1234))
                lam = float(getattr(cfg, "ridge_mean", 1e-3))
        
                rows = []
                # PCsK_all is (T,K_star)
                for pcj in range(min(3, PCsK_all.shape[1])):  # PC1-3
                    # Use eps_all * scale_hat to reconstruct the residual after chosen mean:
                    # residual = PC - mean_hat  (this includes removal of seasonal+drift+maybe cov)
                    # If you want "covariate effect", you should NOT remove cov first.
                    # With current codebase, the clean way is: run ablation modes and compare.
                    # Here: we quantify association of PC with cov within season using TRAIN only.
                    y_full = PCsK_all[:, pcj]
        
                    Xtr = Xcov_mean[train_idx]
                    ytr = y_full[train_idx]
        
                    for s in range(4):
                        mask = (sid[train_idx] == s)
                        if np.sum(mask) < 300:
                            continue
        
                        y_s = ytr[mask]
                        X_s = Xtr[mask]
        
                        # standardize within-season (TRAIN only)
                        Xm = X_s.mean(axis=0, keepdims=True)
                        Xsd = X_s.std(axis=0, keepdims=True) + 1e-8
                        Xs = (X_s - Xm) / Xsd
        
                        XtX = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
                        beta = np.linalg.solve(XtX, Xs.T @ y_s)
        
                        # year-block bootstrap CI
                        idx_season = train_idx[mask]
        
                        def stat_fn(samp_idx_local):
                            yb = PCsK_all[samp_idx_local, pcj]
                            Xb = Xcov_mean[samp_idx_local]
                            mb = Xb.mean(axis=0, keepdims=True)
                            sdb = Xb.std(axis=0, keepdims=True) + 1e-8
                            Xbn = (Xb - mb) / sdb
                            XtXb = Xbn.T @ Xbn + lam * np.eye(Xbn.shape[1])
                            bb = np.linalg.solve(XtXb, Xbn.T @ yb)
                            return bb
        
                        stats = bootstrap_year_blocks_stat(years, idx_season, B=B, seed=seed0 + 17*pcj + s, stat_fn=stat_fn)
                        if len(stats) == 0:
                            continue
                        Bmat = np.vstack(stats)
        
                        for qj in range(Bmat.shape[1]):
                            mean_b, lo_b, hi_b = ci_from_bootstrap(Bmat[:, qj], level=0.95)
                            rows.append(dict(
                                pc=int(pcj+1),
                                season=_season_name(s),
                                covariate=int(qj+1),
                                beta=float(beta[qj]),
                                beta_boot_mean=float(mean_b),
                                beta_ci_lo=float(lo_b),
                                beta_ci_hi=float(hi_b),
                                n=int(np.sum(mask))
                            ))
        
                pd.DataFrame(rows).to_csv(os.path.join(reg_dir, "covariate_effects_by_season_pc.csv"), index=False)

        
            except Exception as e:
                log(f"Covariate seasonal effect diagnostics failed: {e}")
                
        # choose p TRAIN-only
        if str(getattr(cfg, "var_lags_select", "fixed")).lower() in ("aic", "bic"):
            p_use = int(select_var_lag(
                eps_all=eps_all,
                X=Xcov_varx,
                train_idx=train_idx,
                p_grid=getattr(cfg, "var_lags_grid", [1,2,3,4,5,6,7,8,9,10]),
                ridge=float(getattr(cfg, "ridge_varx", 1e-4)),
                criterion=str(getattr(cfg, "var_lags_select", "bic")),
                exog_mode=str(getattr(cfg, "varx_exog_mode", "t-1")),
                ridge_target_mode=str(getattr(cfg, "ridge_varx_target_mode", "flat")),
                ridge_target_strength=float(getattr(cfg, "ridge_varx_target_strength", 1.0)),
                target_max_lag_enable=bool(getattr(cfg, "varx_target_max_lag_enable", False)),
                target_max_lag_rule=str(getattr(cfg, "varx_target_max_lag_rule", "flat")),
                target_max_lag_min=int(getattr(cfg, "varx_target_max_lag_min", 1)),
            ))
        else:
            p_use = int(getattr(cfg, "var_lags", 5))




        # --------------------------------------------------------
        # VARX on standardized residual eps (TRAIN-only)
        # --------------------------------------------------------
        log("Fitting VARX(p) on standardized eps (TRAIN-only)")
        if bool(getattr(cfg, "var_seasonal", False)):
            varx = fit_varx_train_seasonal(
                eps_all=eps_all,
                X=Xcov_varx,
                train_idx=train_idx,
                doy=doy,
                p=p_use,
                ridge=cfg.ridge_varx,
                exog_mode=getattr(cfg, "varx_exog_mode", "t-1"),
                ridge_target_mode=str(getattr(cfg, "ridge_varx_target_mode", "flat")),
                ridge_target_strength=float(getattr(cfg, "ridge_varx_target_strength", 1.0)),
                target_max_lag_enable=bool(getattr(cfg, "varx_target_max_lag_enable", False)),
                target_max_lag_rule=str(getattr(cfg, "varx_target_max_lag_rule", "flat")),
                target_max_lag_min=int(getattr(cfg, "varx_target_max_lag_min", 1)),
            )
        else:
            varx = fit_varx_train(
                eps_all=eps_all,
                X=Xcov_varx,
                train_idx=train_idx,
                p=p_use,
                ridge=cfg.ridge_varx,
                exog_mode=getattr(cfg, "varx_exog_mode", "t-1"),
                ridge_target_mode=str(getattr(cfg, "ridge_varx_target_mode", "flat")),
                ridge_target_strength=float(getattr(cfg, "ridge_varx_target_strength", 1.0)),
                target_max_lag_enable=bool(getattr(cfg, "varx_target_max_lag_enable", False)),
                target_max_lag_rule=str(getattr(cfg, "varx_target_max_lag_rule", "flat")),
                target_max_lag_min=int(getattr(cfg, "varx_target_max_lag_min", 1)),
            )

        # --------------------------------------------------------
        # VAR stability constraint (optional, TRAIN-only)
        # --------------------------------------------------------
        varx = _enforce_var_stability_if_enabled(varx, cfg=cfg, out_dir=reg_dir)

        log("Computing teacher-forced one-step innovations u_t (all times)")
        if bool(varx.get("seasonal", False)):
            u_all = one_step_innovations_all_times_seasonal(varx, eps_all, Xcov_varx, doy=doy)
        else:
            u_all = one_step_innovations_all_times(varx, eps_all, Xcov_varx)
        u_all_f = np.nan_to_num(u_all, nan=0.0)

        u_tr = u_all_f[train_idx]
        u_te = u_all_f[test_idx]
        gamma_m1 = _calibrate_m1_gamma(u_tr, cfg)

        # --------------------------------------------------------
        # Inner-fold tuning for innovation models (TRAIN only)
        # --------------------------------------------------------
        ewma_lambda_use = float(getattr(cfg, "ewma_lambda", 0.95))
        if bool(getattr(cfg, "m2_lambda_tune_enable", True)):
            ewma_lambda_use, tune_m2_df = _tune_m2_lambda(u_tr, doy[train_idx], cfg)
            cfg.ewma_lambda = float(ewma_lambda_use)
            if len(tune_m2_df):
                tune_m2_df.to_csv(os.path.join(reg_dir, "m2_lambda_tuning.csv"), index=False)
        save_json(os.path.join(reg_dir, "m2_lambda_selected.json"), {"ewma_lambda": float(ewma_lambda_use)})

        # preliminary EWMA baseline with tuned lambda, used by M2 and M3 tuning
        sig_ew_all = ewma_sigma_from_u(u_all_f, lam=ewma_lambda_use, eps=cfg.sigma_floor)
        sig_ew_all = _normalize_sigma_trainlevel(sig_ew_all, train_idx, cfg, mode=getattr(cfg, "sigma_normalize_mode", "arith"))
        sig_ew_all = _cap_sigma_series(sig_ew_all, train_idx, cfg, tag="m2")

        gru_L_use = int(getattr(cfg, "gru_L", 30))
        gru_hidden_use = int(getattr(cfg, "gru_hidden", 128))
        if bool(getattr(cfg, "gru_tune_enable", True)) and TORCH_OK:
            gru_L_use, gru_hidden_use, tune_gru_df = _tune_gru_hyperparameters(u_tr, doy[train_idx], sig_ew_all[train_idx], cfg)
            cfg.gru_L = int(gru_L_use)
            cfg.gru_hidden = int(gru_hidden_use)
            if len(tune_gru_df):
                tune_gru_df.to_csv(os.path.join(reg_dir, "m3_gru_tuning.csv"), index=False)
        save_json(os.path.join(reg_dir, "m3_gru_selected.json"), {"gru_L": int(gru_L_use), "gru_hidden": int(gru_hidden_use)})

        # --------------------------------------------------------
        # Time-series diagnostics on PCs/innovations (TRAIN): ACF/PACF
        # --------------------------------------------------------
        try:
            max_lag = int(getattr(cfg, "acf_max_lag", 60))
            pc_max = int(min(int(getattr(cfg, "acf_pcs", 5)), int(K_star)))
            rows_acf = []
            for j in range(pc_max):
                # standardized residual eps
                lags, acf, pacf = _acf_pacf_1d(eps_all[train_idx, j], max_lag=max_lag)
                for k in range(1, max_lag + 1):
                    rows_acf.append({"series": "eps", "pc": int(j+1), "lag": int(k), "acf": float(acf[k]), "pacf": float(pacf[k])})
                # teacher-forced innovations u
                lags, acf, pacf = _acf_pacf_1d(u_tr[:, j], max_lag=max_lag)
                for k in range(1, max_lag + 1):
                    rows_acf.append({"series": "u", "pc": int(j+1), "lag": int(k), "acf": float(acf[k]), "pacf": float(pacf[k])})
            if len(rows_acf) > 0:
                pd.DataFrame(rows_acf).to_csv(os.path.join(reg_dir, "acf_pacf_train.csv"), index=False)
        except Exception as e:
            log(f"WARNING: ACF/PACF diagnostics failed: {e}")

        # --------------------------------------------------------
        # EWMA volatility + gamma + correlation (TRAIN)
        # --------------------------------------------------------
        log(f"Computing EWMA volatility (all times) with lambda={ewma_lambda_use:.3f}")
        sig_ew_all = np.asarray(sig_ew_all, dtype=np.float32)
        sig_ew_tr = sig_ew_all[train_idx]
        sig_ew_te = sig_ew_all[test_idx]

        log("Calibrating gamma on TRAIN (per-component)")
        mode_m2, level_m2, levels_m2 = _gamma_settings_for_model(cfg, "M2")
        gamma_ew = calibrate_gamma_train(u_tr, sig_ew_tr, mode=mode_m2, level=level_m2, levels=levels_m2)
        lo_m2, hi_m2 = tuple(getattr(cfg, "m2_gamma_bounds", (0.85, 1.10)))
        gamma_ew = np.clip(np.asarray(gamma_ew, dtype=np.float64), float(lo_m2), float(hi_m2))
        np.save(os.path.join(reg_dir, "gamma_ew.npy"), np.asarray(gamma_ew, np.float32))

        log("Estimating correlation (TRAIN) and its Cholesky")
        z_ew_tr = u_tr / (np.maximum(sig_ew_tr, 1e-12) * np.maximum(gamma_ew[None, :], 1e-12))

        # correlation model (global / seasonal / smooth)
        corr_mode = str(getattr(cfg, "corr_mode", "seasonal" if bool(getattr(cfg, "corr_seasonal", False)) else "global")).lower()
        if corr_mode == "seasonal":
            doy_tr = doy[train_idx]
            tr_local = np.arange(z_ew_tr.shape[0], dtype=int)
            corr_ew_obj = corr_cholesky_from_train_seasonal(
                z_ew_tr, train_idx=tr_local, doy=doy_tr, jitter=cfg.corr_jitter
            )
            Corr_ew = corr_ew_obj
            Lcorr_ew = corr_ew_obj
        elif corr_mode == "smooth":
            # equally spaced knots on circular DOY
            n_knots = int(getattr(cfg, "corr_smooth_n_knots", 24))
            knots = np.linspace(1, 366, num=max(4, n_knots), endpoint=False).astype(int)
            doy_tr = doy[train_idx]
            tr_local = np.arange(z_ew_tr.shape[0], dtype=int)
            corr_ew_obj = corr_cholesky_from_train_smooth(
                z_ew_tr,
                train_idx=tr_local,
                doy=doy_tr,
                knots=knots,
                bandwidth=float(getattr(cfg, "corr_smooth_bandwidth", 20.0)),
                jitter=float(getattr(cfg, "corr_jitter", 1e-6)),
                min_eff_n=int(getattr(cfg, "corr_smooth_min_eff_n", 200)),
            )
            Corr_ew = corr_ew_obj
            Lcorr_ew = corr_ew_obj
        else:
            Corr_ew, Lcorr_ew = corr_cholesky_from_train(z_ew_tr, jitter=cfg.corr_jitter)

        # save correlation objects
        if isinstance(Corr_ew, dict):
            if bool(Corr_ew.get("seasonal", False)):
                np.savez(os.path.join(reg_dir, "corr_ew_seasonal.npz"), **{
                    "Corr_by_season": np.stack(Corr_ew["Corr_by_season"], axis=0),
                    "L_by_season": np.stack(Corr_ew["L_by_season"], axis=0),
                    "season_counts": np.array(Corr_ew["season_counts"], dtype=int)
                })
            elif bool(Corr_ew.get("smooth", False)):
                # store knots + stacked matrices
                np.savez(os.path.join(reg_dir, "corr_ew_smooth.npz"), **{
                    "knots": np.array(Corr_ew["knots"], dtype=int),
                    "bandwidth": np.array([float(Corr_ew.get("bandwidth", np.nan))], dtype=np.float32),
                    "Corr_by_knot": np.stack(Corr_ew["Corr_by_knot"], axis=0),
                    "L_by_knot": np.stack(Corr_ew["L_by_knot"], axis=0),
                    "eff_n": np.array(Corr_ew.get("eff_n", []), dtype=np.float32),
                })
            else:
                np.savez(os.path.join(reg_dir, "corr_ew_dict.npz"), **{"dummy": np.array([0])})
        else:
            np.save(os.path.join(reg_dir, "Corr_ew.npy"), Corr_ew)
            np.save(os.path.join(reg_dir, "Lcorr_ew.npy"), Lcorr_ew)

        # --------------------------------------------------------
        # Student-t df estimation on TRAIN whitened shocks (optional)
        # --------------------------------------------------------
        z_ew_w_tr = None
        t_df = None
        try:
            if isinstance(Lcorr_ew, dict):
                doy_tr = doy[train_idx]
                z_ew_w_tr = whiten_rows_by_Lcorr(z_ew_tr, Lcorr_ew, doy_for_rows=doy_tr)
            else:
                z_ew_w_tr = whiten_rows_by_Lcorr(z_ew_tr, Lcorr_ew)

            t_df = estimate_student_t_df(
                z_ew_w_tr,
                mode=getattr(cfg, "t_df_mode", "shared"),
                df_min=getattr(cfg, "t_df_min", 4.5),
                df_max=getattr(cfg, "t_df_max", 80.0),
            )
            save_json(os.path.join(reg_dir, "studentt_df.json"), {
                "t_df": float(t_df) if np.isscalar(t_df) else [float(x) for x in np.asarray(t_df).reshape(-1)]
            })
        except Exception as e:
            log(f"WARNING: t-df estimation failed; falling back to Gaussian. err={e}")
            t_df = None
            z_ew_w_tr = None


        # --------------------------------------------------------
        # Rolling/fold parameter stability snapshot (paper diagnostics)
        # --------------------------------------------------------
        try:
            stab = {
                "region": str(region),
                "fold_id": int(fold_id),
                "K_star": int(K_star),
                "p": int(varx.get("p", -1)),
                "var_seasonal": bool(varx.get("seasonal", False)),
                "corr_mode": str(corr_mode),
                "corr_is_dict": bool(isinstance(Corr_ew, dict)),
                "gamma_mode": str(getattr(cfg, "gamma_mode", "levels")),
            }

            # VAR spectral radius (companion) pre/post stability shrink
            if bool(varx.get("seasonal", False)):
                rhos = []
                for b in varx["beta_by_season"]:
                    tmp = {"beta": b, "p": int(varx["p"]), "K": int(varx["K"]), "q": int(varx.get("q", 0))}
                    As = varx_extract_A_mats(tmp)
                    rhos.append(float(var_spectral_radius(As)))
                stab["var_rho_by_season"] = rhos
                stab["var_rho_max"] = float(np.max(rhos)) if len(rhos) else np.nan
            else:
                As = varx_extract_A_mats(varx)
                stab["var_rho"] = float(var_spectral_radius(As))

            # gamma summary
            stab["gamma_mean"] = float(np.mean(gamma_ew))
            stab["gamma_max"] = float(np.max(gamma_ew))

            # corr summaries
            def _corr_summ(C):
                C = np.asarray(C, np.float64)
                off = C - np.eye(C.shape[0])
                return {
                    "corr_offdiag_mean_abs": float(np.mean(np.abs(off))),
                    "corr_offdiag_max_abs": float(np.max(np.abs(off))),
                    "corr_fro_to_I": float(np.linalg.norm(off, ord='fro')),
                }

            if isinstance(Corr_ew, dict):
                if bool(Corr_ew.get("seasonal", False)):
                    mats = Corr_ew["Corr_by_season"]
                    key = "corr_by_season"
                elif bool(Corr_ew.get("smooth", False)):
                    mats = Corr_ew["Corr_by_knot"]
                    key = "corr_by_knot"
                else:
                    mats = []
                    key = "corr_blocks"

                summ = [_corr_summ(C) for C in mats]
                stab[key] = summ

                if len(summ) > 0:
                    stab["corr_offdiag_mean_abs"] = float(
                        np.mean([s["corr_offdiag_mean_abs"] for s in summ])
                    )
                    stab["corr_offdiag_max_abs"] = float(
                        np.max([s["corr_offdiag_max_abs"] for s in summ])
                    )
                    stab["corr_fro_to_I_mean"] = float(
                        np.mean([s["corr_fro_to_I"] for s in summ])
                    )
                    stab["corr_fro_to_I_max"] = float(
                        np.max([s["corr_fro_to_I"] for s in summ])
                    )
            else:
                stab.update(_corr_summ(Corr_ew))

            # tail parameter
            if t_df is not None:
                stab["t_df"] = float(t_df) if np.isscalar(t_df) else float(np.median(np.asarray(t_df)))

            save_json(os.path.join(reg_dir, "param_stability.json"), stab)
        except Exception as e:
            log(f"WARNING: param stability snapshot failed: {e}")



        # --------------------------------------------------------
        # Lean GRU volatility block: M3 only
        # --------------------------------------------------------
        requested_models = _requested_model_set(cfg)
        want_m3 = ("M3" in requested_models)

        gru = None
        sig_gru_all = None
        gamma_gru = None
        gamma_gru_m3 = None
        Lcorr_gru = None
        Corr_gru = None
        Lcorr_gru_m3 = None
        Corr_gru_m3 = None

        if want_m3:
            if not TORCH_OK:
                log("TORCH not available; skipping GRU sigma model (M3).")
            else:
                try:
                    log("Training GRU sigma model on TRAIN innovations for M3")
                    gru = train_gru_vol(
                        u_tr=u_tr,
                        doy_tr=doy[train_idx],
                        Lw=int(gru_L_use),
                        hidden=int(gru_hidden_use),
                        epochs=int(cfg.gru_epochs),
                        lr=float(cfg.gru_lr),
                        weight_decay=float(cfg.gru_wd),
                        device=str(getattr(cfg, "torch_device", "cpu")),
                        seed=int(cfg.seed + int(fold_id)),
                        doy_n_harm=int(getattr(cfg, "gru_doy_harm", 2)),
                        bs=int(getattr(cfg, "gru_bs", 256)),
                    )

                    log("Predicting GRU sigma series for all times (M3)")
                    sig_gru_all = gru_forward_sigma_series(
                        gru_model=gru,
                        u_all=u_all_f,
                        doy_all=doy,
                        Lw=int(gru_L_use),
                        device=str(getattr(cfg, "torch_device", "cpu")),
                    ).astype(np.float32)
                    sig_gru_all = _postprocess_sigma_series(
                        sig_raw_all=sig_gru_all,
                        base_sigma_all=sig_ew_all,
                        cfg=cfg,
                        tag="gru",
                    )
                    sig_gru_all = _normalize_sigma_trainlevel(sig_gru_all, train_idx, cfg, mode=getattr(cfg, "sigma_normalize_mode", "arith"))
                    sig_gru_all = _cap_sigma_series(sig_gru_all, train_idx, cfg, tag="m3")
                    np.save(os.path.join(reg_dir, "sig_gru_all.npy"), sig_gru_all)

                    u_gru_tr = u_all_f[train_idx].astype(np.float64)
                    sig_gru_tr_m3 = sig_gru_all[train_idx].astype(np.float64)
                    log("Calibrating gamma_gru_m3 on TRAIN using teacher-forced GRU sigma")
                    mode_m3, level_m3, levels_m3 = _gamma_settings_for_model(cfg, "M3")
                    gamma_gru_m3 = calibrate_gamma_train(
                        u_gru_tr,
                        sig_gru_tr_m3,
                        mode=mode_m3,
                        level=level_m3,
                        levels=levels_m3,
                    )
                    gamma_gru = gamma_gru_m3
                    np.save(os.path.join(reg_dir, "gamma_gru.npy"), np.asarray(gamma_gru_m3, np.float32))
                    np.save(os.path.join(reg_dir, "gamma_gru_m3.npy"), np.asarray(gamma_gru_m3, np.float32))

                    doy_tr = doy[train_idx]
                    z_gru_tr_m3 = u_gru_tr / (np.maximum(sig_gru_tr_m3, 1e-12) * np.maximum(gamma_gru_m3[None, :], 1e-12))
                    m3_mode = str(getattr(cfg, "m3_corr_mode", "seasonal")).lower()
                    Corr_gru_m3 = _build_corr_object_from_mode(z_gru_tr_m3, doy_tr, cfg, m3_mode)
                    Lcorr_gru_m3 = Corr_gru_m3
                    Corr_gru = Corr_gru_m3
                    Lcorr_gru = Lcorr_gru_m3
                    _save_corr_object(os.path.join(reg_dir, "corr_gru_m3"), Corr_gru_m3)
                except Exception as e:
                    log(f"WARNING: GRU sigma model failed; M3 will fallback to M2. err={e}")
                    gru = None
                    sig_gru_all = None
                    gamma_gru = None
                    gamma_gru_m3 = None
                    Lcorr_gru = None
                    Corr_gru = None
                    Lcorr_gru_m3 = None
                    Corr_gru_m3 = None

        # --------------------------------------------------------
        # Whiteness diagnostics (TEST): u, z, z_w (dense TEST)
        # --------------------------------------------------------
        log("Running whiteness diagnostics (TEST)")
        diag_dir = os.path.join(reg_dir, "diagnostics")
        mkdirp(diag_dir)

        z_te = u_te / (np.maximum(sig_ew_te, 1e-12) * np.maximum(gamma_ew[None, :], 1e-12))

        # whitened z_w on TEST (global / seasonal / smooth handled centrally)
        z_w_te = whiten_rows_by_Lcorr(
            z_te,
            Lcorr_ew,
            doy_for_rows=doy[test_idx] if isinstance(Lcorr_ew, dict) else None,
        )

        wh_df = pd.concat([
            whiteness_table(u_te,   "u_",  lb_lags, arch_lags),
            whiteness_table(z_te,   "z_",  lb_lags, arch_lags),
            whiteness_table(z_w_te, "zw_", lb_lags, arch_lags),
        ], axis=1)

        wh_df.to_csv(os.path.join(diag_dir, "whiteness_test.csv"), index=False)
        pass_df = pass_rates(wh_df, alpha=cfg.pass_alpha)
        pass_df.to_csv(os.path.join(diag_dir, "whiteness_passrates.csv"), index=False)

        # --------------------------------------------------------
        # WG episode-based Monte Carlo evaluation
        # Revised evaluator now writes both downstream field-space scores
        # and primary latent-space diagnostics (eps / z / z_w).
        # --------------------------------------------------------
        log("WG episode-based Monte Carlo evaluation (LS projection on-demand)")
        fold_pack = dict(
            region=region,
            fold_id=int(fold_id),
            dates=dates,
            doy=doy,
            t_years=t_years,
            H=H, W=W, D=D, T=T,
            train_idx=train_idx,
            test_idx=test_idx,

            mu_tr=mu_tr,
            VtK=VtK,
            PCsK_all=PCsK_all,

            eps_all=eps_all,
            mean_hat=mean_hat,
            scale_hat=scale_hat,
            X=Xcov_varx,

            varx=varx,
            u_all=u_all_f,

            sig_ew_all=sig_ew_all,
            gamma_ew=gamma_ew,
            Lcorr_ew=Lcorr_ew,
            Corr_ew=Corr_ew,
            z_train=z_ew_w_tr,
            gamma_m1=gamma_m1,
            u_train_std=(np.std(u_tr, axis=0) + 1e-6).astype(np.float32),
            u_train_chol=np.linalg.cholesky(np.cov(u_tr.T) + 1e-6 * np.eye(u_tr.shape[1])).astype(np.float32),
            t_df=t_df,
            resid_sd=resid_sd,
            resid_sigma_pix=resid_sigma_pix,
            resid_gp_ell_by_season=resid_gp_ell_by_season,

        )
        
        fold_pack["gru"] = gru
        fold_pack["gamma_gru"] = gamma_gru
        fold_pack["gamma_gru_m3"] = gamma_gru_m3
        fold_pack["Lcorr_gru"] = Lcorr_gru
        fold_pack["Lcorr_gru_m3"] = Lcorr_gru_m3
        fold_pack["Corr_gru_m3"] = Corr_gru_m3
        # M3 sigma series (teacher-forced + blended + clipped)
        fold_pack["sig_gru_all"] = sig_gru_all
        fold_pack["selected_ewma_lambda"] = float(ewma_lambda_use)
        fold_pack["selected_gru_L"] = int(gru_L_use)
        fold_pack["selected_gru_hidden"] = int(gru_hidden_use)


        cover_df, trio_df, per_h_df = eval_models_fold(
            fold_pack,
            cfg,
            out_dir=reg_dir,
            pixel_subset=pick_pixel_subset(D, cfg.pixel_subset, seed=cfg.seed + int(fold_id)),
        )

        cover_df.to_csv(os.path.join(reg_dir, "coverage_table.csv"), index=False)
        trio_df.to_csv(os.path.join(reg_dir, "dependence_trio.csv"), index=False)
        if bool(getattr(cfg, "diagnostics_full_export", False)):
            per_h_df.to_csv(os.path.join(reg_dir, "per_horizon_scores.csv"), index=False)
        else:
            try:
                per_h_df.groupby(["model", "horizon"], as_index=False).mean(numeric_only=True).to_csv(
                    os.path.join(reg_dir, "per_horizon_summary.csv"), index=False
                )
            except Exception:
                pass

        log_block(f"{region.upper()} | Fold {fold_id:02d} COMPLETE")
        return {"region": region, "fold_id": int(fold_id), "K_star": int(K_star)}

    except Exception as e:
        err_path = os.path.join(reg_dir, "FOLD_ERROR.txt")
        with open(err_path, "w") as f:
            f.write(f"ERROR in region={region}, fold={fold_id}\n\n")
            f.write(str(e) + "\n\n")
            f.write(traceback.format_exc() + "\n")
        log(f"ERROR in {region} fold {fold_id:02d}: {e}")
        log(f"Wrote: {err_path}")
        raise


# ============================================================
# Run all folds for one region
# ============================================================
def run_region(run_dir, region, cfg: CFG):
    cfg = apply_region_overrides(cfg, region)

    log_block(f"Region {region.upper()} START")

    rdir = os.path.join(run_dir, "regions", safe_name(region))
    mkdirp(rdir)

    data = load_region_npz(cfg.data_root, region)
    years = pd.to_datetime(data["dates"]).year.to_numpy()

    cv_end_year = cfg.cv_end_year or int(years.max())
    cv_first_test_year = int(getattr(cfg, "cv_first_test_year", 2001))

    splits = make_expanding_year_splits(
        years,
        first_test_year=cv_first_test_year,
        end_year=cv_end_year,
        test_years=int(cfg.cv_test_years),
        step_years=int(cfg.cv_step_years),
        min_train=int(cfg.min_train),
    )

    if splits is None or len(splits) == 0:
        raise RuntimeError(
            f"No CV splits produced for region={region}. "
            f"Check cfg.cv_first_test_year/cv_end_year/min_train."
        )

    rows = []
    fold_summary_path = os.path.join(rdir, "fold_summary.csv")
    for i, (tr, te) in enumerate(splits):
        tr, te = _require_nonempty_split(tr, te, region, i)
        try:
            row = region_one_fold(run_dir, region, i, tr, te, cfg)
        except Exception as e:
            row = {"region": region, "fold_id": int(i), "K_star": -1, "error": str(e)}
        rows.append(row)
        try:
            pd.DataFrame(rows).to_csv(fold_summary_path, index=False)
        except Exception:
            pass

    df = pd.DataFrame(rows)
    df.to_csv(fold_summary_path, index=False)

    # --------------------------------------------------------
    # Rolling-window / fold stability aggregation (per region)
    # --------------------------------------------------------
    try:
        stab_rows = []
        for rid in df["fold_id"].tolist():
            fdir = os.path.join(rdir, f"fold_{int(rid):02d}")
            pth = os.path.join(fdir, "param_stability.json")
            if os.path.exists(pth):
                stab_rows.append(pd.read_json(pth, typ="series").to_dict())
        if len(stab_rows) > 0:
            stab_df = pd.DataFrame(stab_rows)
            stab_df.to_csv(os.path.join(rdir, "param_stability_table.csv"), index=False)
    except Exception as e:
        log(f"WARNING: region stability aggregation failed: {e}")

    log_block(f"Region {region.upper()} COMPLETE")
    return df


# ============================================================
# Main
# ============================================================
def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=".")
    ap.add_argument("--out_root", type=str, default="./runs")
    ap.add_argument("--regions", type=str, default="chicago,la,houston,denver,nyc")
    ap.add_argument("--cov_mode", type=str, default="both", choices=["both","none","mean","varx"])
    ap.add_argument("--cov_ablation", type=int, default=1)
    ap.add_argument("--cov_ablation_modes", type=str, default="none,mean,both")
    ap.add_argument("--cov_csv_path", type=str, default=None, help="Path to covariates CSV (optional). If set, used for mean/VARX covariates loading.")
    ap.add_argument("--H_max", type=int, default=None)
    ap.add_argument("--horizons", type=str, default=None, help="comma-separated horizons, e.g. 1,7,14,30,60,90")
    ap.add_argument("--episode_length", type=int, default=None)
    ap.add_argument("--episode_stride", type=int, default=None)
    ap.add_argument("--cv_test_years", type=int, default=None)
    ap.add_argument("--cv_step_years", type=int, default=None)
    ap.add_argument("--cv_first_test_year", type=int, default=None)
    ap.add_argument("--min_train_years", type=int, default=None)
    ap.add_argument("--eof_stability", type=int, default=1)

    ap.add_argument("--clim_enable", type=int, default=None, help="Enable anchor baseline CLIM (conditional climatology) in eval. 1=yes,0=no")
    ap.add_argument("--hybrid_enable", type=int, default=None, help="Enable trajectory-branching hybrid evaluation. 1=yes,0=no")
    ap.add_argument("--base_models", type=str, default=None, help="Comma-separated dynamic base models, e.g. M1,M2,M3")
    ap.add_argument("--hybrid_bases", type=str, default=None, help="Comma-separated base models for hybrid, e.g. M1,M2,M3")
    ap.add_argument("--hybrid_fit_tau_enable", type=int, default=None, help="Fit hybrid tau per season on TRAIN-only pseudo-origins. 1=yes,0=no")
    ap.add_argument("--hybrid_tau_mode", type=str, default=None, help="Hybrid tau mode: seasonal | doy_harm | doy_bins")
    ap.add_argument("--hybrid_tau_n_bins", type=int, default=None, help="If doy_bins: number of DOY bins (e.g., 24)")
    ap.add_argument("--hybrid_tau_smooth_lambda", type=float, default=None, help="If doy_bins: cyclic smoothness penalty on log(tau)")
    ap.add_argument("--hybrid_tau_default_ridge", type=float, default=None, help="If doy_bins: weak ridge toward tau_default (log-scale)")
    ap.add_argument("--hybrid_tau_interp", type=int, default=None, help="If doy_bins: interpolate between bins in log(tau). 1=yes,0=no")
    ap.add_argument("--hybrid_tau_horizon_weight", type=str, default=None, help="Horizon weights in tau objective: uniform | linear | sqrt")
    ap.add_argument("--hybrid_tau_fit_h_min", type=int, default=None, help="Min horizon (days) used in tau fitting objective (e.g., 14)")
    ap.add_argument("--hybrid_tau_fit_space", type=str, default=None, help="Tau objective space: pc (fast) | grid (subset pixels)")
    ap.add_argument("--hybrid_branch_min_lead", type=int, default=None, help="Minimum lead before branching to climatological continuation")
    ap.add_argument("--hybrid_branch_ramp", type=int, default=None, help="Ramp length (days) for blending dynamical and donor continuation")
    ap.add_argument("--hybrid_branch_offset_decay", type=int, default=None, help="Decay length (days) for handoff state offset correction")
    ap.add_argument("--hybrid_state_match_topk", type=int, default=None, help="Donor state matching pool size; use 1 for pure nearest-neighbor splicing")
    ap.add_argument("--hybrid_state_match_temperature", type=float, default=None, help="Distance temperature for weighted donor sampling when top-k > 1")
    ap.add_argument("--hybrid_build_legacy_compare", type=int, default=None, help="Also build legacy marginal hybrid for side-by-side diagnostics. 1=yes,0=no")
    ap.add_argument("--hybrid_legacy_name_prefix", type=str, default=None, help="Name prefix for legacy marginal hybrid comparison model")
    ap.add_argument(
    "--resid_enable",
    type=int,
    default=0,
    help="Enable residual grid modeling (0/1).",
    )
    ap.add_argument("--pixel_subset", type=int, default=None)
    ap.add_argument("--n_mc", type=int, default=None)
    ap.add_argument("--diagnostics_full_export", type=int, default=None, help="Save large raw by-origin/by-PC diagnostic CSVs. 1=yes,0=no")
    ap.add_argument("--m3_corr_mode", type=str, default=None, choices=["global","seasonal","smooth"])
    ap.add_argument("--ewma_lambda", type=float, default=None)
    ap.add_argument("--m2_lambda_grid", type=str, default=None, help="Comma-separated EWMA lambda grid for M2 tuning")
    ap.add_argument("--m2_lambda_tune_enable", type=int, default=None, help="Enable M2 lambda tuning. 1=yes,0=no")
    ap.add_argument("--gru_sigma_blend", type=float, default=None)
    ap.add_argument("--gru_sigma_clip", type=float, default=None)
    ap.add_argument("--gru_sigma_independent", type=int, default=None, help="Use standalone GRU sigma for M3 instead of anchoring to EWMA (1=yes,0=no)")
    ap.add_argument("--gru_tune_enable", type=int, default=None, help="Enable GRU hyperparameter tuning. 1=yes,0=no")
    ap.add_argument("--sigma_normalize_mode", type=str, default=None, choices=["arith","geom"])
    ap.add_argument("--lb_lags", type=str, default=None, help="Comma-separated Ljung-Box lags")
    ap.add_argument("--arch_lags", type=str, default=None, help="Comma-separated ARCH-test lags")
    ap.add_argument("--shock_dist", type=str, default=None, choices=["gaussian","studentt","tcopula"], help="Innovation shock distribution for simulation")
    ap.add_argument("--persistence_blend_enable", type=int, default=None, help="Enable innovation persistence blend in simulation. 1=yes,0=no")
    ap.add_argument("--persistence_blend_rho", type=float, default=None, help="Scalar AR(1)-style blend strength for innovations")
    ap.add_argument("--persistence_blend_rho_vec", type=str, default=None, help="Optional comma-separated PC-specific persistence blend strengths, e.g. 0.06,0,0,0")
    ap.add_argument("--persistence_blend_models", type=str, default=None, help="Comma-separated models for persistence blend, e.g. M2,M3")
    ap.add_argument("--sigma_inflate_m3", type=float, default=None, help="Additional multiplicative sigma inflation for M3")
    ap.add_argument("--ridge_varx_target_mode", type=str, default=None, choices=["flat","linear","inv_var"], help="Target-specific VARX ridge scaling across PCs")
    ap.add_argument("--ridge_varx_target_strength", type=float, default=None, help="Strength multiplier for target-specific VARX ridge scaling")
    ap.add_argument("--varx_target_max_lag_enable", type=int, default=None, help="Enable target-specific effective lag caps in VARX. 1=yes,0=no")
    ap.add_argument("--varx_target_max_lag_rule", type=str, default=None, choices=["flat","descending"], help="Rule for target-specific lag caps")
    ap.add_argument("--varx_target_max_lag_min", type=int, default=None, help="Minimum lag retained under target-specific lag caps")
    ap.add_argument("--m2_sigma_cap_enable", type=int, default=None, help="Cap EWMA sigma path by unconditional train scale. 1=yes,0=no")
    ap.add_argument("--m2_sigma_cap_mult", type=float, default=None, help="Multiplier for EWMA sigma cap relative to train mean sigma")
    ap.add_argument("--m2_gamma_lo", type=float, default=None, help="Lower clip for M2 gamma calibration")
    ap.add_argument("--m2_gamma_hi", type=float, default=None, help="Upper clip for M2 gamma calibration")
    ap.add_argument("--short_horizon_inflate_enable", type=int, default=None, help="Enable short-horizon innovation inflation. 1=yes,0=no")
    ap.add_argument("--short_horizon_inflate_h1", type=float, default=None, help="Inflation multiplier for lead 1 innovations")
    ap.add_argument("--short_horizon_inflate_h2", type=float, default=None, help="Inflation multiplier for lead 2 innovations")
    ap.add_argument("--short_horizon_inflate_h3", type=float, default=None, help="Inflation multiplier for lead 3 innovations")
    ap.add_argument("--m1_gamma_enable", type=int, default=None, help="Enable M1 dispersion calibration. 1=yes,0=no")
    ap.add_argument("--m1_gamma_scalar", type=int, default=None, help="Collapse M1 gamma to a scalar across PCs. 1=yes,0=no")
    ap.add_argument("--obs_noise_enable", type=int, default=None, help="Add small residual-scale observation noise in reconstructed field evaluation. 1=yes,0=no")
    ap.add_argument("--obs_noise_scale", type=float, default=None, help="Scale factor for residual-based observation noise in evaluation")
    ap.add_argument("--innovation_floor_enable", type=int, default=None, help="Enable per-model innovation scale floors. 1=yes,0=no")
    ap.add_argument("--innovation_floor_frac_m1", type=float, default=None)
    ap.add_argument("--innovation_floor_frac_m2", type=float, default=None)
    ap.add_argument("--innovation_floor_frac_m3", type=float, default=None)
    ap.add_argument("--gru_epochs", type=int, default=None, help="GRU training epochs for M3")
    ap.add_argument("--run_dir", type=str, default=None)
    args = ap.parse_args()

    cfg = CFG()
    cfg.data_root = args.data_dir
    cfg.cov_mode = args.cov_mode
    cfg.out_root = args.out_root or cfg.out_root
    if args.cov_csv_path is not None:
        cfg.cov_csv_path = str(args.cov_csv_path)

    # override key experiment knobs
    if args.H_max is not None:
        cfg.H_max = int(args.H_max)
    if args.horizons is not None:
        hh = _parse_int_list(args.horizons)
        if len(hh) > 0:
            cfg.horizons = hh
    if args.episode_length is not None:
        cfg.episode_length = int(args.episode_length)
    if args.episode_stride is not None:
        cfg.episode_stride = int(args.episode_stride)
    elif args.episode_length is not None:
        cfg.episode_stride = int(args.episode_length)
    if args.cv_test_years is not None:
        cfg.cv_test_years = int(args.cv_test_years)
    if args.cv_step_years is not None:
        cfg.cv_step_years = int(args.cv_step_years)
    if args.cv_first_test_year is not None:
        cfg.cv_first_test_year = int(args.cv_first_test_year)
    if args.min_train_years is not None:
        cfg.min_train = int(args.min_train_years) * 365

    cfg.eof_stability_enable = bool(args.eof_stability)

    # optional anchor baseline + hybrid toggles (evaluation-only)
    if args.clim_enable is not None:
        cfg.clim_enable = bool(int(args.clim_enable))
    if args.hybrid_enable is not None:
        cfg.hybrid_enable = bool(int(args.hybrid_enable))
    if args.base_models is not None:
        cfg.base_models = [s.strip() for s in str(args.base_models).split(",") if s.strip()]
    if args.hybrid_bases is not None:
        cfg.hybrid_bases = [s.strip() for s in str(args.hybrid_bases).split(",") if s.strip()]
    if args.hybrid_fit_tau_enable is not None:
        cfg.hybrid_fit_tau_enable = bool(int(args.hybrid_fit_tau_enable))
    if args.hybrid_tau_mode is not None:
        cfg.hybrid_tau_mode = str(args.hybrid_tau_mode).strip()
    if args.hybrid_tau_n_bins is not None:
        cfg.hybrid_tau_n_bins = int(args.hybrid_tau_n_bins)
    if args.hybrid_tau_smooth_lambda is not None:
        cfg.hybrid_tau_smooth_lambda = float(args.hybrid_tau_smooth_lambda)
    if args.hybrid_tau_default_ridge is not None:
        cfg.hybrid_tau_default_ridge = float(args.hybrid_tau_default_ridge)
    if args.hybrid_tau_interp is not None:
        cfg.hybrid_tau_interp = bool(int(args.hybrid_tau_interp))
    if args.hybrid_tau_horizon_weight is not None:
        cfg.hybrid_tau_horizon_weight = str(args.hybrid_tau_horizon_weight).strip()
    if args.hybrid_tau_fit_h_min is not None:
        cfg.hybrid_tau_fit_h_min = int(args.hybrid_tau_fit_h_min)
    if args.hybrid_tau_fit_space is not None:
        cfg.hybrid_tau_fit_space = str(args.hybrid_tau_fit_space).strip()
    if args.hybrid_branch_min_lead is not None:
        cfg.hybrid_branch_min_lead = int(args.hybrid_branch_min_lead)
    if args.hybrid_branch_ramp is not None:
        cfg.hybrid_branch_ramp = int(args.hybrid_branch_ramp)
    if args.hybrid_branch_offset_decay is not None:
        cfg.hybrid_branch_offset_decay = int(args.hybrid_branch_offset_decay)
    if args.hybrid_state_match_topk is not None:
        cfg.hybrid_state_match_topk = int(args.hybrid_state_match_topk)
    if args.hybrid_state_match_temperature is not None:
        cfg.hybrid_state_match_temperature = float(args.hybrid_state_match_temperature)
    if args.hybrid_build_legacy_compare is not None:
        cfg.hybrid_build_legacy_compare = bool(int(args.hybrid_build_legacy_compare))
    if args.hybrid_legacy_name_prefix is not None:
        cfg.hybrid_legacy_name_prefix = str(args.hybrid_legacy_name_prefix).strip()
    if args.pixel_subset is not None:
        cfg.pixel_subset = int(args.pixel_subset)
    cfg.resid_enable = bool(int(args.resid_enable))
    if args.n_mc is not None:
        cfg.n_mc = int(args.n_mc)
    if args.diagnostics_full_export is not None:
        cfg.diagnostics_full_export = bool(int(args.diagnostics_full_export))
    if args.m3_corr_mode is not None:
        cfg.m3_corr_mode = str(args.m3_corr_mode)
    if args.ewma_lambda is not None:
        cfg.ewma_lambda = float(args.ewma_lambda)
    if args.m2_lambda_grid is not None:
        cfg.m2_lambda_grid = tuple(float(x) for x in str(args.m2_lambda_grid).split(",") if str(x).strip())
    if args.m2_lambda_tune_enable is not None:
        cfg.m2_lambda_tune_enable = bool(int(args.m2_lambda_tune_enable))
    if args.gru_sigma_blend is not None:
        cfg.gru_sigma_blend = float(args.gru_sigma_blend)
    if args.gru_sigma_clip is not None:
        cfg.gru_sigma_clip = float(args.gru_sigma_clip)
    if args.gru_sigma_independent is not None:
        cfg.gru_sigma_independent = bool(int(args.gru_sigma_independent))
    if args.gru_tune_enable is not None:
        cfg.gru_tune_enable = bool(int(args.gru_tune_enable))
    if args.sigma_normalize_mode is not None:
        cfg.sigma_normalize_mode = str(args.sigma_normalize_mode)
    if args.lb_lags is not None:
        cfg.lb_lags = _parse_int_list(args.lb_lags)
    if args.arch_lags is not None:
        cfg.arch_lags = _parse_int_list(args.arch_lags)
    if args.shock_dist is not None:
        cfg.shock_dist = str(args.shock_dist).strip().lower()
    if args.persistence_blend_enable is not None:
        cfg.persistence_blend_enable = bool(int(args.persistence_blend_enable))
    if args.persistence_blend_rho is not None:
        cfg.persistence_blend_rho = float(args.persistence_blend_rho)
    if args.persistence_blend_rho_vec is not None:
        vals = [float(s.strip()) for s in str(args.persistence_blend_rho_vec).split(",") if s.strip()]
        cfg.persistence_blend_rho_vec = tuple(vals)
    if args.persistence_blend_models is not None:
        cfg.persistence_blend_models = [s.strip() for s in str(args.persistence_blend_models).split(",") if s.strip()]
    if args.sigma_inflate_m3 is not None:
        cfg.sigma_inflate_m3 = float(args.sigma_inflate_m3)
    if args.ridge_varx_target_mode is not None:
        cfg.ridge_varx_target_mode = str(args.ridge_varx_target_mode)
    if args.ridge_varx_target_strength is not None:
        cfg.ridge_varx_target_strength = float(args.ridge_varx_target_strength)
    if args.varx_target_max_lag_enable is not None:
        cfg.varx_target_max_lag_enable = bool(int(args.varx_target_max_lag_enable))
    if args.varx_target_max_lag_rule is not None:
        cfg.varx_target_max_lag_rule = str(args.varx_target_max_lag_rule)
    if args.varx_target_max_lag_min is not None:
        cfg.varx_target_max_lag_min = int(args.varx_target_max_lag_min)
    if args.m2_sigma_cap_enable is not None:
        cfg.m2_sigma_cap_enable = bool(int(args.m2_sigma_cap_enable))
    if args.m2_sigma_cap_mult is not None:
        cfg.m2_sigma_cap_mult = float(args.m2_sigma_cap_mult)
    if args.m2_gamma_lo is not None or args.m2_gamma_hi is not None:
        cur_lo, cur_hi = tuple(getattr(cfg, "m2_gamma_bounds", (0.85, 1.10)))
        cfg.m2_gamma_bounds = (float(args.m2_gamma_lo) if args.m2_gamma_lo is not None else float(cur_lo),
                               float(args.m2_gamma_hi) if args.m2_gamma_hi is not None else float(cur_hi))
    if args.short_horizon_inflate_enable is not None:
        cfg.short_horizon_inflate_enable = bool(int(args.short_horizon_inflate_enable))
    if args.short_horizon_inflate_h1 is not None:
        cfg.short_horizon_inflate_h1 = float(args.short_horizon_inflate_h1)
    if args.short_horizon_inflate_h2 is not None:
        cfg.short_horizon_inflate_h2 = float(args.short_horizon_inflate_h2)
    if args.short_horizon_inflate_h3 is not None:
        cfg.short_horizon_inflate_h3 = float(args.short_horizon_inflate_h3)
    if args.m1_gamma_enable is not None:
        cfg.m1_gamma_enable = bool(int(args.m1_gamma_enable))
    if args.m1_gamma_scalar is not None:
        cfg.m1_gamma_scalar = bool(int(args.m1_gamma_scalar))
    if args.obs_noise_enable is not None:
        cfg.obs_noise_enable = bool(int(args.obs_noise_enable))
    if args.obs_noise_scale is not None:
        cfg.obs_noise_scale = float(args.obs_noise_scale)
    if args.innovation_floor_enable is not None:
        cfg.innovation_floor_enable = bool(int(args.innovation_floor_enable))
    if args.innovation_floor_frac_m1 is not None:
        cfg.innovation_floor_frac_m1 = float(args.innovation_floor_frac_m1)
    if args.innovation_floor_frac_m2 is not None:
        cfg.innovation_floor_frac_m2 = float(args.innovation_floor_frac_m2)
    if args.innovation_floor_frac_m3 is not None:
        cfg.innovation_floor_frac_m3 = float(args.innovation_floor_frac_m3)
    if args.gru_epochs is not None:
        cfg.gru_epochs = int(args.gru_epochs)
    cfg.cov_ablation_enable = bool(args.cov_ablation)
    cfg.cov_ablation_modes = [s.strip() for s in str(args.cov_ablation_modes).split(",") if s.strip()]

    cfg.episode_length = max(1, int(cfg.episode_length))
    cfg.episode_stride = max(1, int(cfg.episode_stride))


    run_dir = args.run_dir or os.path.join(cfg.out_root, f"RUN_STAGE1_{ts_tag()}")
    mkdirp(run_dir)
    save_json(os.path.join(run_dir, "config_effective.json"), cfg.to_dict())


    regions = cfg.regions
    if args.regions:
        regions = [r.strip().lower() for r in args.regions.split(",") if r.strip()]

    log_block("RWG STAGE-1 START")
    log_kv({
        "data_root": cfg.data_root,
        "out_root": cfg.out_root,
        "run_dir": run_dir,
        "regions": regions,
        "TORCH_OK": TORCH_OK,
        "pca_device": cfg.pca_device,
        "torch_device": getattr(cfg, "torch_device", None),
        "cv_first_test_year": int(getattr(cfg, "cv_first_test_year", 2001)),
        "cv_test_years": int(cfg.cv_test_years),
        "cv_step_years": int(cfg.cv_step_years),
        "episode_length": int(getattr(cfg, "episode_length", cfg.episode_length)),
        "episode_stride": int(getattr(cfg, "episode_stride", getattr(cfg, "episode_length", cfg.episode_length))),
    })

    all_rows = []
    for r in regions:
        if bool(getattr(cfg, "cov_ablation_enable", False)):
            for cm in list(getattr(cfg, "cov_ablation_modes", [cfg.cov_mode])):
                cfg_local = copy.deepcopy(cfg)

                cfg_local.cov_mode = str(cm)
                sub_run_dir = os.path.join(run_dir, f"cov_{safe_name(cm)}")
                mkdirp(sub_run_dir)
                log(f"[Ablation] Region={r} cov_mode={cm} -> {sub_run_dir}")
                df = run_region(sub_run_dir, r, cfg_local)
                df["region"] = r
                df["cov_mode"] = str(cm)
                all_rows.append(df)
        else:
            df = run_region(run_dir, r, cfg)
            df["region"] = r
            df["cov_mode"] = str(getattr(cfg, "cov_mode", "both"))
            all_rows.append(df)

    all_df = pd.concat(all_rows, axis=0, ignore_index=True)
    mkdirp(os.path.join(run_dir, "SUMMARY"))
    all_df.to_csv(os.path.join(run_dir, "SUMMARY", "all_regions_all_folds.csv"), index=False)

    log_block("RWG STAGE-1 COMPLETE")
    log(f"Results written to: {run_dir}")


if __name__ == "__main__":
    main()

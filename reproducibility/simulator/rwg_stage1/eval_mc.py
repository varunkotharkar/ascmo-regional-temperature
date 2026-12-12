# rwg_stage1/eval_mc.py
"""
Monte Carlo evaluation for RWG Stage-1.

Lean 7-model version:
- Base dynamic models limited to: M1, M2, M3
- Optional CLIM baseline
- Optional trajectory-branching hybrids ONLY for bases in {M1, M2, M3}
- Torch simulator is used whenever possible for the Gaussian lean setup
- Explicitly passes model_names and Hmax_override into simulation to prevent model leakage
"""

from __future__ import annotations

import os
import json
import math
import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple

from rwg_stage1.metrics_field import (
    coverage_from_ensemble,
    energy_score_subset,
    variogram_score_subset,
    crps_ensemble_1d,
)
from rwg_stage1.core import season_id_from_doy, whiten_rows_by_Lcorr

from rwg_stage1.simulation import (
    simulate_paths_models as simulate_paths_models_numpy,
    simulate_paths_models_torch_mc_batched as simulate_paths_models_torch,
)

from rwg_stage1.metrics import (
    whiteness_table,
    pass_rates,
    whiteness_table_by_dim,
    cross_correlation_summary,
    standardized_tail_summary,
    multivariate_whiteness_table,
    gaussian_innovation_scores,
    mahalanobis_coverage,
)

# ---------------------------
# Constants / Model sets
# ---------------------------

BASE_MODELS_ALLOWED: List[str] = ["M1", "M2", "M3"]
HYBRID_ALLOWED_BASES: set = set(BASE_MODELS_ALLOWED)


def _base_models_from_cfg(cfg) -> List[str]:
    req = list(getattr(cfg, "base_models", ["M1", "M2", "M3"]))
    out = []
    for m in req:
        ms = str(m)
        if ms in HYBRID_ALLOWED_BASES and ms not in out:
            out.append(ms)
    return out or ["M1", "M2", "M3"]


# ---------------------------
# Small utilities
# ---------------------------

def _season_name(season_id: int) -> str:
    try:
        sid = int(season_id)
    except Exception:
        return str(season_id)
    return ["DJF", "MAM", "JJA", "SON"][sid] if 0 <= sid <= 3 else f"S{sid}"


def _sanitize_horizons(cfg) -> Tuple[int, List[int]]:
    """
    Returns (Hmax, h_list), where h_list is the list of horizons to score (1-indexed).
    """
    H_max_cfg = getattr(cfg, "H_max", None)
    hz = getattr(cfg, "horizons", None)

    if hz is None or (isinstance(hz, (list, tuple, np.ndarray)) and len(hz) == 0) or (isinstance(hz, str) and hz.strip() == ""):
        Hmax = int(H_max_cfg) if H_max_cfg is not None else 30
        return Hmax, list(range(1, Hmax + 1))

    if isinstance(hz, str):
        s = hz.strip()
        if ":" in s:
            a, b = s.split(":", 1)
            a, b = int(a.strip()), int(b.strip())
            if b < a:
                a, b = b, a
            h_list = list(range(a, b + 1))
        else:
            h_list = [int(p.strip()) for p in s.split(",") if p.strip()]
    else:
        h_list = [int(x) for x in list(hz)]

    h_list = sorted(set([h for h in h_list if h > 0]))
    if len(h_list) == 0:
        Hmax = int(H_max_cfg) if H_max_cfg is not None else 30
        return Hmax, list(range(1, Hmax + 1))

    if H_max_cfg is not None:
        ub = int(H_max_cfg)
        h_list = [h for h in h_list if h <= ub] or [ub]

    Hmax = int(max(h_list))
    if H_max_cfg is not None:
        Hmax = min(Hmax, int(H_max_cfg))

    return Hmax, h_list


def _conditioning_length(cfg, var_p: int, has_gru_series: bool) -> int:
    """
    Required history length L_need.

    NOTE: For evaluation, even if GRU *series* is available we do not require
    the full gru_L unless you explicitly want it. The VAR(p) lags are required.

    If cfg.L_need is set, it overrides.
    """
    L = int(max(1, int(var_p)))

    if hasattr(cfg, "L_need") and getattr(cfg, "L_need") is not None:
        try:
            L = max(L, int(getattr(cfg, "L_need")))
        except Exception:
            pass

    if bool(has_gru_series) and bool(getattr(cfg, "respect_gru_L_in_eval", False)):
        try:
            L = max(L, int(getattr(cfg, "gru_L", 0)))
        except Exception:
            pass

    return int(max(0, L))


def _make_episode_origins(
    test_idx: np.ndarray,
    T: int,
    L_need: int,
    W: int,
    stride: int = 1,
    jitter: int = 0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Construct valid episode origins from test indices.

    Valid origin t satisfies:
      t >= L_need and t + W < T

    Here t is the last observed origin index and W is the largest positive
    lead.  The final target index is t+W, so it must be strictly less than T.
    """
    test_idx = np.asarray(test_idx, dtype=int)
    test_idx = np.sort(test_idx)

    valid = [t for t in test_idx if (t >= L_need) and (t + W < T)]
    if len(valid) == 0:
        return np.array([], dtype=int)

    valid = np.array(valid, dtype=int)

    if stride is not None and int(stride) > 1:
        valid = valid[:: int(stride)]

    if jitter is not None and int(jitter) > 0:
        rng = np.random.default_rng(seed)
        jittered = []
        for t in valid:
            shift = int(rng.integers(-jitter, jitter + 1))
            t_new = int(t + shift)
            if (t_new >= L_need) and (t_new + W < T):
                # snap to nearest test index
                nearest = int(test_idx[np.argmin(np.abs(test_idx - t_new))])
                if (nearest >= L_need) and (nearest + W < T):
                    jittered.append(nearest)
                else:
                    jittered.append(int(t))
            else:
                jittered.append(int(t))
        valid = np.unique(jittered)

    return np.array(sorted(valid), dtype=int)

import numpy as np
from typing import List


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    """
    Fast scalar correlation with finite-value masking.

    Returns NaN if fewer than 3 paired finite observations are available
    or if either series is essentially constant.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)

    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 3:
        return np.nan

    # Fast path after masking
    if n != x.size:
        x = x[m]
        y = y[m]

    x = x - x.mean()
    y = y - y.mean()

    sxx = float(np.dot(x, x))
    syy = float(np.dot(y, y))
    if sxx < 1e-24 or syy < 1e-24:
        return np.nan

    return float(np.dot(x, y) / np.sqrt(sxx * syy))


def _corr_cols(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Columnwise correlation between X and Y, both shape (n, K).
    Returns shape (K,).

    Robust to NaNs/Infs, though the fully-finite path is much faster.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have same shape, got {X.shape} and {Y.shape}")

    n, K = X.shape
    if n < 3:
        return np.full(K, np.nan, dtype=np.float64)

    finite = np.isfinite(X) & np.isfinite(Y)

    # Fast path: no missing values
    if finite.all():
        Xc = X - X.mean(axis=0, keepdims=True)
        Yc = Y - Y.mean(axis=0, keepdims=True)

        sxx = np.sum(Xc * Xc, axis=0)
        syy = np.sum(Yc * Yc, axis=0)
        den = np.sqrt(sxx * syy)

        out = np.full(K, np.nan, dtype=np.float64)
        ok = den > 1e-12
        out[ok] = np.sum(Xc * Yc, axis=0)[ok] / den[ok]
        return out

    # Fallback path: per-column masking
    out = np.full(K, np.nan, dtype=np.float64)
    for k in range(K):
        out[k] = _safe_corr(X[:, k], Y[:, k])
    return out


def _corr_members_by_pc(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Correlation between X[:, k] and Y[:, m, k] for all members m and PCs k.

    X: (n, K)
    Y: (n, n_mc, K)

    Returns:
        corr_members: (n_mc, K)
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    n, K = X.shape
    n2, n_mc, K2 = Y.shape
    if n != n2 or K != K2:
        raise ValueError(f"Incompatible shapes: X {X.shape}, Y {Y.shape}")

    if n < 3:
        return np.full((n_mc, K), np.nan, dtype=np.float64)

    finite = np.isfinite(X)[:, None, :] & np.isfinite(Y)

    # Fast path: all finite
    if finite.all():
        Xc = X[:, None, :] - X.mean(axis=0, keepdims=True)[None, :, :]
        Xc = Xc[:, 0:1, :]  # shape (n, 1, K)
        Yc = Y - Y.mean(axis=0, keepdims=True)

        sxx = np.sum(Xc * Xc, axis=0)         # (1, K)
        syy = np.sum(Yc * Yc, axis=0)         # (n_mc, K)
        den = np.sqrt(sxx * syy)              # (n_mc, K)

        out = np.full((n_mc, K), np.nan, dtype=np.float64)
        ok = den > 1e-12
        num = np.sum(Xc * Yc, axis=0)         # (n_mc, K)
        out[ok] = num[ok] / den[ok]
        return out

    # Fallback path: only loop over PCs, vectorize over members where possible
    out = np.full((n_mc, K), np.nan, dtype=np.float64)
    for k in range(K):
        xk = X[:, k]
        Yk = Y[:, :, k]
        fin_k = np.isfinite(xk)[:, None] & np.isfinite(Yk)

        if fin_k.all():
            xc = xk - xk.mean()
            Yc = Yk - Yk.mean(axis=0, keepdims=True)
            sxx = np.dot(xc, xc)
            syy = np.sum(Yc * Yc, axis=0)
            den = np.sqrt(sxx * syy)
            ok = den > 1e-12
            if np.any(ok):
                out[ok, k] = (xc[:, None] * Yc).sum(axis=0)[ok] / den[ok]
        else:
            for m in range(n_mc):
                out[m, k] = _safe_corr(xk, Yk[:, m])

    return out
    
def _needs_numpy_backend(cfg, fold_pack, model_names):
    """
    Decide whether to fall back to NumPy simulator.

    Use NumPy ONLY if:
    - torch sim is disabled, OR
    - non-Gaussian shocks are used, OR
    - model set contains anything outside the clean 7-model family
      (i.e. not CLIM, M1, M2, M3, HAD_*)

    Otherwise use fast torch simulator.
    """

    # 1) Explicit override
    if not getattr(cfg, "use_torch_sim", True):
        return True

    # 2) Only allow clean 7-model family
    allowed = {"CLIM", "M1", "M2", "M3", "HAD_M1", "HAD_M2", "HAD_M3"}

    for m in model_names:
        if m not in allowed:
            return True

    return False


def _pc_persistence_rows_for_model(
    model_name: str,
    pcs_paths: np.ndarray,      # (n_orig, n_mc, Hmax, K)
    PCsK_all: np.ndarray,       # (T, K)
    origins: List[int],
    h_list: List[int],
) -> List[dict]:
    """
    Compute PC-space lag-h correlation curves across evaluation origins.

    For each PC k and horizon h:
      rho_true       = corr( a_t,k , a_{t+h,k} )
      rho_sim_mean   = corr( a_t,k , mean_m sim_{t+h,k}^{(m)} )
      rho_sim_memavg = average over m of corr( a_t,k , sim_{t+h,k}^{(m)} )

    Returns one row per (model, horizon, pc).
    """
    pcs_paths = np.asarray(pcs_paths, dtype=np.float64)
    PCsK_all = np.asarray(PCsK_all, dtype=np.float64)
    origins = np.asarray(origins, dtype=int)

    n_orig, n_mc, Hmax, K = pcs_paths.shape
    rows = []

    for h in h_list:
        h = int(h)
        if h < 1 or h > Hmax:
            continue

        ok = (origins + h < PCsK_all.shape[0])
        if not np.any(ok):
            continue

        idx0 = origins[ok]
        idxh = idx0 + h
        n_ok = int(idx0.size)

        A0 = PCsK_all[idx0, :]              # (n_ok, K)
        Atrue = PCsK_all[idxh, :]           # (n_ok, K)
        Asim = pcs_paths[ok, :, h - 1, :]   # (n_ok, n_mc, K)

        # 1) true correlation by PC
        rho_true_all = _corr_cols(A0, Atrue)   # (K,)

        # 2) correlation using ensemble mean path
        Asim_mean = Asim.mean(axis=1)          # (n_ok, K)
        rho_sim_mean_all = _corr_cols(A0, Asim_mean)

        # 3) memberwise correlations, vectorized over members and PCs
        rho_members = _corr_members_by_pc(A0, Asim)   # (n_mc, K)

        rho_sim_memavg_all = np.nanmean(rho_members, axis=0)
        rho_sim_memstd_all = np.nanstd(rho_members, axis=0)

        # If an entire PC column is NaN across members, nanmean/nanstd warns and returns NaN.
        # That is acceptable here.

        for k in range(K):
            rho_true = float(rho_true_all[k])
            rho_sim_mean = float(rho_sim_mean_all[k])
            rho_sim_memavg = float(rho_sim_memavg_all[k])
            rho_sim_memstd = float(rho_sim_memstd_all[k])

            abs_err_mean = (
                float(abs(rho_sim_mean - rho_true))
                if (np.isfinite(rho_sim_mean) and np.isfinite(rho_true))
                else np.nan
            )
            abs_err_memavg = (
                float(abs(rho_sim_memavg - rho_true))
                if (np.isfinite(rho_sim_memavg) and np.isfinite(rho_true))
                else np.nan
            )

            ratio_mean = (
                float(rho_sim_mean / rho_true)
                if (np.isfinite(rho_sim_mean) and np.isfinite(rho_true) and abs(rho_true) > 1e-8)
                else np.nan
            )
            ratio_memavg = (
                float(rho_sim_memavg / rho_true)
                if (np.isfinite(rho_sim_memavg) and np.isfinite(rho_true) and abs(rho_true) > 1e-8)
                else np.nan
            )

            rows.append(
                dict(
                    model=str(model_name),
                    horizon=h,
                    pc=int(k + 1),
                    n_origins=n_ok,
                    rho_true=rho_true,
                    rho_sim_mean=rho_sim_mean,
                    rho_sim_member_avg=rho_sim_memavg,
                    rho_sim_member_std=rho_sim_memstd,
                    abs_err_mean=abs_err_mean,
                    abs_err_member_avg=abs_err_memavg,
                    ratio_mean=ratio_mean,
                    ratio_member_avg=ratio_memavg,
                )
            )

    return rows
    

# ---------------------------
# PC-space coverage / PIT
# ---------------------------

def _pc_coverage_and_pit(pc_ens: np.ndarray, pc_true: np.ndarray, levels=(0.8, 0.9, 0.95)):
    pc_ens = np.asarray(pc_ens, dtype=np.float64)
    pc_true = np.asarray(pc_true, dtype=np.float64).reshape(-1)
    if pc_ens.ndim != 2:
        raise ValueError(f"pc_ens must be 2D (n_mc,K); got {pc_ens.shape}")
    n_mc, K = pc_ens.shape
    if pc_true.shape[0] != K:
        raise ValueError(f"pc_true length {pc_true.shape[0]} != K {K}")

    if n_mc < 2:
        cov = {str(float(l)): np.zeros((K,), dtype=np.float32) for l in levels}
        pit = np.full((K,), 0.5, dtype=np.float32)
        return cov, pit

    cov = {}
    for lev in levels:
        lev = float(lev)
        alpha = float(np.clip(1.0 - lev, 0.0, 1.0))
        lo_q = 0.5 * alpha
        hi_q = 1.0 - 0.5 * alpha
        lo = np.quantile(pc_ens, lo_q, axis=0)
        hi = np.quantile(pc_ens, hi_q, axis=0)
        cov[str(lev)] = ((pc_true >= lo) & (pc_true <= hi)).astype(np.float32)

    less = (pc_ens < pc_true[None, :]).sum(axis=0)
    eq = (pc_ens == pc_true[None, :]).sum(axis=0)
    pit = (less + 0.5 * eq + 0.5) / float(n_mc + 1)
    pit = np.clip(pit, 1e-6, 1.0 - 1e-6).astype(np.float32)
    return cov, pit


def _level_to_alpha(level):
    """
    Convert labels like "cov_90", "p90", "90", 90, "0.9", 0.9 -> 0.9
    """
    try:
        if isinstance(level, (int, float)):
            val = float(level)
            return val if val <= 1.0 else val / 100.0

        s = str(level).lower().strip()
        for prefix in ["cov_", "p"]:
            if s.startswith(prefix):
                s = s[len(prefix):]
        val = float(s)
        return val if val <= 1.0 else val / 100.0
    except Exception:
        return None


# ---------------------------
# CLIM baseline
# ---------------------------

def _circular_doy_distance(a: np.ndarray, b: int, period: int = 366) -> np.ndarray:
    a = np.asarray(a, dtype=int)
    d = np.abs(a - int(b))
    return np.minimum(d, period - d)


def _simulate_climatology_episodes(
    PCsK_all: np.ndarray,
    doy: np.ndarray,
    train_idx: np.ndarray,
    origins: List[int],
    Hmax: int,
    n_mc: int,
    clim_doy_window: int = 15,
    clim_min_pool: int = 250,
    clim_expand_step: int = 5,
    clim_max_window: int = 60,
    seed: int = 0,
) -> np.ndarray:
    """
    CLIM baseline: sample TRAIN start indices with similar DOY and copy observed future PC segments.

    Output: (n_orig, n_mc, Hmax, K)
    """
    rng = np.random.default_rng(int(seed) + 12345)
    doy = np.asarray(doy, dtype=int)
    train_idx = np.asarray(train_idx, dtype=int)

    train_end = int(train_idx.max())
    cand = train_idx[train_idx <= (train_end - int(Hmax))]
    if cand.size == 0:
        cand = train_idx.copy()

    K = int(PCsK_all.shape[1])
    out = np.zeros((len(origins), int(n_mc), int(Hmax), K), dtype=np.float32)

    for oi, t0 in enumerate(origins):
        d0 = int(doy[int(t0)])
        w = int(clim_doy_window)
        while True:
            pool = cand[_circular_doy_distance(doy[cand], d0) <= w]
            if pool.size >= int(clim_min_pool) or w >= int(clim_max_window):
                break
            w = min(int(clim_max_window), w + int(clim_expand_step))
        if pool.size == 0:
            pool = cand

        starts = rng.choice(pool, size=int(n_mc), replace=True)
        for m, s in enumerate(starts):
            s = int(s)
            seg = PCsK_all[s + 1 : s + 1 + int(Hmax), :]
            if seg.shape[0] < int(Hmax):
                pad = np.repeat(seg[-1:, :], int(Hmax) - seg.shape[0], axis=0)
                seg = np.concatenate([seg, pad], axis=0)
            out[oi, m, :, :] = seg.astype(np.float32)

    return out


# ---------------------------

# ---------------------------
# Hybrid helpers: legacy marginal mixture + trajectory-branching splice
# ---------------------------

def _alpha_exp(h: int, tau: float, clip=(0.0, 1.0)) -> float:
    h = int(h)
    tau = float(max(float(tau), 1e-6))
    a = float(np.exp(-h / tau))
    lo, hi = float(clip[0]), float(clip[1])
    if lo > hi:
        lo, hi = hi, lo
    return float(np.clip(a, lo, hi))


def _tau_from_spec(doy0: int, tau_spec) -> float:
    """Return tau(doy0) given either:
      - legacy per-season dict {0,1,2,3,'default'}
      - smooth DOY harmonic model dict (mode='doy_harm')
      - smoothed DOY-bin model dict (mode='doy_bins')

    For doy_bins we optionally interpolate in log(tau) between adjacent bins for smoothness.
    """
    if tau_spec is None:
        return float("nan")
    if isinstance(tau_spec, (int, float, np.floating)):
        return float(tau_spec)

    # legacy: {0:...,1:...,2:...,3:...,"default":...}
    if isinstance(tau_spec, dict) and ("mode" not in tau_spec):
        sid = int(season_id_from_doy(np.asarray([float(doy0)], dtype=float))[0])
        return float(tau_spec.get(sid, tau_spec.get(str(sid), tau_spec.get("default", 60.0))))

    if not isinstance(tau_spec, dict):
        try:
            return float(tau_spec)
        except Exception:
            return 60.0

    mode = str(tau_spec.get("mode", "")).lower()

    # ---- smooth DOY harmonic model ----
    if mode in ("doy_harm", "doy_harmonics"):
        m = int(tau_spec.get("m", 3))
        beta = np.asarray(tau_spec.get("beta", []), dtype=np.float64).reshape(-1)
        tau_min = float(tau_spec.get("tau_min", 7.0))
        tau_max = float(tau_spec.get("tau_max", 180.0))

        t = 2.0 * math.pi * float(doy0) / 366.0
        X = [1.0]
        for k in range(1, m + 1):
            X.append(math.sin(k * t))
            X.append(math.cos(k * t))
        X = np.asarray(X, dtype=np.float64)
        if beta.size != X.size:
            return float(np.clip(float(tau_spec.get("default", 60.0)), tau_min, tau_max))

        logtau = float(X @ beta)
        tau = float(math.exp(logtau))
        return float(np.clip(tau, tau_min, tau_max))

    # ---- smoothed DOY-bin model ----
    if mode in ("doy_bins", "doybin", "bins"):
        tau_bins = np.asarray(tau_spec.get("tau_bins", []), dtype=np.float64).reshape(-1)
        B = int(tau_spec.get("n_bins", tau_bins.size if tau_bins.size else 0))
        if B <= 0:
            return float(tau_spec.get("default", 60.0))
        if tau_bins.size != B:
            # allow passing as list length B even if n_bins missing
            B = int(tau_bins.size)
        if B <= 0:
            return float(tau_spec.get("default", 60.0))

        tau_min = float(tau_spec.get("tau_min", 1e-6))
        tau_max = float(tau_spec.get("tau_max", 1e18))
        interp = bool(tau_spec.get("interp", True))

        # map doy -> continuous bin position in [0,B)
        dd = float(np.clip(float(doy0), 1.0, 366.0))
        u = (dd - 1.0) / 366.0 * float(B)
        b0 = int(math.floor(u)) % B
        frac = float(u - math.floor(u))
        b1 = (b0 + 1) % B

        # log-linear interpolation for smoothness + positivity
        tb0 = float(np.clip(tau_bins[b0], tau_min, tau_max))
        if not interp:
            return tb0
        tb1 = float(np.clip(tau_bins[b1], tau_min, tau_max))
        logtau = (1.0 - frac) * math.log(tb0) + frac * math.log(tb1)
        return float(np.clip(math.exp(logtau), tau_min, tau_max))

    # unknown format: best effort
    try:
        return float(tau_spec)
    except Exception:
        return 60.0


def _build_hybrid_paths_exp_tau(
    pcs_dyn: np.ndarray,
    pcs_clim: np.ndarray,
    origins: List[int],
    doy: np.ndarray,
    tau_by_season,
    alpha_clip=(0.0, 1.0),
    seed: int = 0,
) -> np.ndarray:
    """Legacy exponential-cutoff hybrid used as a fast surrogate in tau fitting.

    This keeps the previous pathwise cutoff construction available for the
    inexpensive tau-fitting surrogate objective.  The final reported hybrid is
    built by _build_trajectory_branching_hybrid_nn, which performs a
    state-conditioned donor splice rather than switching to an unconditional
    CLIM member.
    """
    pcs_dyn = np.asarray(pcs_dyn, dtype=np.float32)
    pcs_clim = np.asarray(pcs_clim, dtype=np.float32)
    if pcs_dyn.shape != pcs_clim.shape:
        raise ValueError("pcs_dyn and pcs_clim must have same shape")

    n_orig, n_mc, Hmax, K = pcs_dyn.shape
    rng = np.random.default_rng(int(seed) + 777)
    out = pcs_clim.copy()

    lo, hi = float(alpha_clip[0]), float(alpha_clip[1])
    if lo > hi:
        lo, hi = hi, lo
    lo = max(lo, 0.0)
    hi = min(hi, 1.0)

    for oi, t0 in enumerate(origins):
        d0 = int(doy[int(t0)])
        tau0 = float(_tau_from_spec(d0, tau_by_season))
        if not np.isfinite(tau0) or tau0 <= 0.0:
            tau0 = 60.0

        cut = rng.exponential(scale=tau0, size=int(n_mc))
        if hi < 1.0:
            cut = np.maximum(cut, -tau0 * np.log(max(hi, 1e-8)))
        if lo > 0.0:
            cut = np.minimum(cut, -tau0 * np.log(max(lo, 1e-8)))

        for m in range(int(n_mc)):
            keep_dyn = int(np.sum((np.arange(1, Hmax + 1) <= cut[m])))
            if keep_dyn > 0:
                out[oi, m, :keep_dyn, :] = pcs_dyn[oi, m, :keep_dyn, :]
    return out



def _sample_branch_lead_geometric(
    u: float,
    tau: float,
    Hmax: int,
    min_lead: int = 0,
    max_lead: Optional[int] = None,
) -> int:
    """Return the number of dynamical leads kept before branching.

    The branch lead B satisfies approximately P(B >= h) = exp(-h / tau) for h >= 0,
    implemented with a discrete geometric survival law. B can be truncated to
    [min_lead, max_lead] when legacy alpha clipping is requested.
    """
    Hmax = int(max(Hmax, 0))
    min_lead = int(max(min_lead, 0))
    if max_lead is None:
        max_lead = Hmax
    max_lead = int(min(Hmax, max(int(max_lead), min_lead)))
    tau = float(max(float(tau), 1e-6))
    if min_lead >= max_lead:
        return max_lead

    q = 1.0 - math.exp(-1.0 / tau)
    q = float(np.clip(q, 1e-12, 1.0 - 1e-12))
    u = float(np.clip(float(u), 1e-12, 1.0 - 1e-12))

    # G ~ Geometric(q) on {0,1,2,...}; B = min_lead + G, truncated to max_lead.
    if max_lead >= Hmax and min_lead <= 0:
        g = int(math.floor(math.log(1.0 - u) / math.log(1.0 - q)))
        return int(min(Hmax, max(min_lead, min_lead + g)))

    nmax = int(max_lead - min_lead)
    s = float((1.0 - q) ** (nmax + 1))
    u_trunc = u * (1.0 - s)
    g = int(math.floor(math.log(max(1.0 - u_trunc, 1e-12)) / math.log(1.0 - q)))
    g = int(min(max(g, 0), nmax))
    return int(min_lead + g)



def _branch_lead_bounds_from_alpha_clip(tau: float, Hmax: int, alpha_clip=(0.0, 1.0), min_lead: int = 0) -> Tuple[int, int]:
    """Map legacy alpha-clip bounds to admissible branch-lead bounds.

    Under alpha(h)=exp(-h/tau), clipping alpha to [lo, hi] implies an effective
    lead range [ceil(-tau log hi), floor(-tau log lo)]. This preserves the
    spirit of the legacy marginal hybrid while using a single trajectory-level
    branch time.
    """
    Hmax = int(max(Hmax, 0))
    lo, hi = float(alpha_clip[0]), float(alpha_clip[1])
    if lo > hi:
        lo, hi = hi, lo
    lo = float(np.clip(lo, 0.0, 1.0))
    hi = float(np.clip(hi, 0.0, 1.0))
    tau = float(max(float(tau), 1e-6))

    bmin = int(max(0, min_lead))
    if hi < 1.0:
        bmin = max(bmin, int(math.ceil(-tau * math.log(max(hi, 1e-12)))))

    bmax = Hmax
    if lo > 0.0:
        bmax = min(bmax, int(math.floor(-tau * math.log(max(lo, 1e-12)))))

    bmin = min(max(bmin, 0), Hmax)
    bmax = min(max(bmax, bmin), Hmax)
    return int(bmin), int(bmax)



def _seasonal_candidate_pool(
    doy: np.ndarray,
    train_idx: np.ndarray,
    d_target: int,
    remaining: int,
    train_end: int,
    clim_doy_window: int = 15,
    clim_min_pool: int = 250,
    clim_expand_step: int = 5,
    clim_max_window: int = 60,
) -> np.ndarray:
    """Candidate donor states with compatible seasonality and enough future length."""
    train_idx = np.asarray(train_idx, dtype=int)
    cand = train_idx[train_idx <= int(train_end) - int(remaining)]
    if cand.size == 0:
        cand = train_idx.copy()
    w = int(clim_doy_window)
    while True:
        pool = cand[_circular_doy_distance(doy[cand], int(d_target)) <= w]
        if pool.size >= int(clim_min_pool) or w >= int(clim_max_window):
            break
        w = min(int(clim_max_window), w + int(clim_expand_step))
    if pool.size == 0:
        pool = cand
    return np.asarray(pool, dtype=int)



def _nearest_neighbor_donor(
    pool: np.ndarray,
    eps_all: np.ndarray,
    eps_target: np.ndarray,
    topk: int,
    rng: np.random.Generator,
    temperature: float = 1.0,
) -> int:
    """Select a donor time using nearest-neighbor matching in standardized state space.

    When topk > 1 and temperature > 0, selection uses softmax weighting over
    the top-k nearest distances: P(pick j) ∝ exp(-d_j / temperature).
    When topk == 1 or temperature <= 0, the single nearest neighbor is returned.
    """
    pool = np.asarray(pool, dtype=int).reshape(-1)
    if pool.size == 0:
        raise ValueError('empty donor pool')
    eps_target = np.asarray(eps_target, dtype=np.float32).reshape(1, -1)
    dif = np.asarray(eps_all[pool], dtype=np.float32) - eps_target
    d2 = np.sum(dif * dif, axis=1)
    k = int(max(1, topk))
    if k >= pool.size:
        top = np.argsort(d2)
    else:
        top = np.argpartition(d2, kth=k - 1)[:k]
        top = top[np.argsort(d2[top])]
    if top.size == 1:
        return int(pool[int(top[0])])
    temperature = float(temperature)
    if temperature <= 0.0:
        return int(pool[int(top[0])])
    dists = np.sqrt(np.maximum(d2[top], 0.0))
    logw = -dists / float(max(temperature, 1e-12))
    logw -= logw.max()
    w = np.exp(logw)
    w /= w.sum() + 1e-12
    pick = int(rng.choice(int(top.size), p=w))
    return int(pool[int(top[pick])])



def _build_trajectory_branching_hybrid_nn(
    pcs_dyn: np.ndarray,
    eps_dyn: np.ndarray,
    fold_pack: dict,
    origins: List[int],
    Hmax: int,
    tau_by_season,
    alpha_clip=(0.0, 1.0),
    seed: int = 0,
    min_lead: int = 0,
    ramp: int = 5,
    offset_decay: int = 10,
    topk: int = 1,
    match_temperature: float = 1.0,
    clim_doy_window: int = 15,
    clim_min_pool: int = 250,
    clim_expand_step: int = 5,
    clim_max_window: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """State-conditioned stochastic trajectory branching with nearest-neighbor episode splicing.

    For each origin/member we:
      1. sample a discrete branch lead B with survival approximately exp(-h/tau),
      2. keep the dynamical path up to B,
      3. find a training day whose standardized state is nearest to the branch state
         within the usual CLIM day-of-year window,
      4. splice in the donor continuation with a short ramp and a decaying state offset.

    This leaves the dynamical simulator unchanged and only replaces the previous
    horizon-wise hybrid layer.
    """
    pcs_dyn = np.asarray(pcs_dyn, dtype=np.float32)
    eps_dyn = np.asarray(eps_dyn, dtype=np.float32)
    if pcs_dyn.shape != eps_dyn.shape:
        raise ValueError('pcs_dyn and eps_dyn must have the same shape')

    eps_all = np.asarray(fold_pack['eps_all'], dtype=np.float32)
    mean_hat = np.asarray(fold_pack['mean_hat'], dtype=np.float32)
    scale_hat = np.asarray(fold_pack['scale_hat'], dtype=np.float32)
    doy_all = np.asarray(fold_pack.get('doy', np.ones((eps_all.shape[0],), dtype=int)), dtype=int)
    train_idx = np.asarray(fold_pack['train_idx'], dtype=int)
    train_end = int(train_idx.max())

    n_orig, n_mc, Hdim, K = eps_dyn.shape
    if Hdim < int(Hmax):
        raise ValueError(f'eps_dyn has H={Hdim} < requested Hmax={Hmax}')

    out_eps = np.asarray(eps_dyn[:, :, :int(Hmax), :], dtype=np.float32).copy()
    out_pcs = np.asarray(pcs_dyn[:, :, :int(Hmax), :], dtype=np.float32).copy()
    rng = np.random.default_rng(int(seed) + 1777)

    min_lead = int(max(0, min_lead))
    ramp = int(max(0, ramp))
    offset_decay = int(max(1, offset_decay))
    topk = int(max(1, topk))
    match_temperature = float(max(match_temperature, 1e-6))

    for oi, t0 in enumerate(list(map(int, origins))):
        d0 = int(doy_all[int(t0)])
        tau0 = float(_tau_from_spec(d0, tau_by_season))
        if (not np.isfinite(tau0)) or (tau0 <= 0.0):
            tau0 = 60.0

        for m in range(int(n_mc)):
            b_lo, b_hi = _branch_lead_bounds_from_alpha_clip(
                tau=float(tau0),
                Hmax=int(Hmax),
                alpha_clip=alpha_clip,
                min_lead=int(min_lead),
            )
            B = _sample_branch_lead_geometric(
                u=float(rng.random()),
                tau=float(tau0),
                Hmax=int(Hmax),
                min_lead=int(b_lo),
                max_lead=int(b_hi),
            )
            if B >= int(Hmax):
                continue

            remaining = int(Hmax) - int(B)
            if B > 0:
                eps_branch = np.asarray(out_eps[oi, m, B - 1, :], dtype=np.float32)
            else:
                eps_branch = np.asarray(eps_all[int(t0)], dtype=np.float32)
            d_branch = int(doy_all[min(int(t0) + int(B), len(doy_all) - 1)])

            pool = _seasonal_candidate_pool(
                doy=doy_all,
                train_idx=train_idx,
                d_target=int(d_branch),
                remaining=int(remaining),
                train_end=int(train_end),
                clim_doy_window=int(clim_doy_window),
                clim_min_pool=int(clim_min_pool),
                clim_expand_step=int(clim_expand_step),
                clim_max_window=int(clim_max_window),
            )
            # Replace defaults above with cfg-derived values when available through fold_pack hook.
            donor_t = _nearest_neighbor_donor(
                pool=pool,
                eps_all=eps_all,
                eps_target=eps_branch,
                topk=int(topk),
                rng=rng,
                temperature=float(match_temperature),
            )

            donor_eps = np.asarray(eps_all[donor_t + 1 : donor_t + 1 + remaining, :], dtype=np.float32)
            if donor_eps.shape[0] == 0:
                donor_eps = np.repeat(np.asarray(eps_all[donor_t : donor_t + 1, :], dtype=np.float32), remaining, axis=0)
            elif donor_eps.shape[0] < remaining:
                pad = np.repeat(donor_eps[-1:, :], remaining - donor_eps.shape[0], axis=0)
                donor_eps = np.concatenate([donor_eps, pad], axis=0)

            delta = np.asarray(eps_branch - eps_all[int(donor_t)], dtype=np.float32)
            rr = np.arange(1, remaining + 1, dtype=np.float32)
            lam = np.maximum(1.0 - rr / float(offset_decay), 0.0).reshape(-1, 1)
            donor_eps_adj = donor_eps + lam * delta.reshape(1, -1)

            ramp_use = int(min(ramp, remaining))
            for j in range(remaining):
                lead_idx = int(B) + int(j)
                eps_new = donor_eps_adj[j]
                if j < ramp_use:
                    beta = 1.0 - float(j + 1) / float(ramp_use + 1)
                    eps_new = beta * np.asarray(eps_dyn[oi, m, lead_idx, :], dtype=np.float32) + (1.0 - beta) * eps_new
                out_eps[oi, m, lead_idx, :] = np.asarray(eps_new, dtype=np.float32)
                # lead_idx is zero-based storage; it represents positive lead
                # lead_idx+1, so the reconstruction date is t0+lead_idx+1.
                tt = int(t0) + int(lead_idx) + 1
                mh = np.asarray(mean_hat[tt], dtype=np.float32)
                sh = np.maximum(np.asarray(scale_hat[tt], dtype=np.float32), np.float32(1e-6))
                out_pcs[oi, m, lead_idx, :] = mh + sh * out_eps[oi, m, lead_idx, :]

    return out_pcs.astype(np.float32), out_eps.astype(np.float32)

def _harmonics_doy(doy: np.ndarray, m: int) -> np.ndarray:
    doy = np.asarray(doy, dtype=np.float64).reshape(-1)
    t = 2.0 * math.pi * doy / 366.0
    cols = []
    for k in range(1, int(m) + 1):
        cols.append(np.sin(k * t))
        cols.append(np.cos(k * t))
    if len(cols) == 0:
        return np.zeros((doy.shape[0], 0), dtype=np.float64)
    return np.stack(cols, axis=1).astype(np.float64)


def _horizon_weights(horizons: List[int], mode: str) -> np.ndarray:
    hs = np.asarray([int(h) for h in horizons], dtype=np.float64)
    if hs.size == 0:
        return np.asarray([], dtype=np.float64)
    mode = str(mode or "uniform").lower()
    if mode == "linear":
        w = hs / np.max(hs)
    elif mode == "sqrt":
        w = np.sqrt(hs / np.max(hs))
    else:
        w = np.ones_like(hs)
    w = np.maximum(w, 1e-12)
    return w / np.sum(w)


def _fit_hybrid_tau_by_season_exp(
    fold_pack: dict,
    cfg,
    base_model: str,
    Hmax: int,
    horizons: List[int],
    L_need: int,
    out_dir: str,
    seed: int = 0,
):
    """Fit a *periodic* tau specification for the horizon-adaptive hybrid.

    Modes (cfg.hybrid_tau_mode):
      - 'seasonal': 4-piece tau by DJF/MAM/JJA/SON (backward compatible).
      - 'doy_harm': smooth tau(doy) via ridge-regularized Fourier harmonics on log(tau).
      - 'doy_bins': piecewise tau over B DOY bins with *cyclic* smoothing on log(tau).

    Objective (TRAIN-only pseudo-origins):
        sum_{h in horizons_fit} w_h(h) * [ w_E * ES(Ens_h, truth_h) + w_V * VS(Ens_h, truth_h) ],
    where Ens_h is a deterministic mixture of base-model and CLIM ensembles with alpha(h)=exp(-h/tau).

    Notes:
      - TRAIN-only: pseudo-origins from the tail of TRAIN, respecting L_need and horizon feasibility.
      - Deterministic mixture: for stability we do not resample per tau; each origin gets a fixed
        permutation of ensemble members, and the first round(alpha*n_mc) are taken from Dyn.
      - doy_bins enforces periodic smoothness by adding lambda * (Δ log tau)^2 across adjacent bins,
        including the wrap-around bin B-1 -> 0.
    """
    mode = str(getattr(cfg, "hybrid_tau_mode", "seasonal")).lower()
    if mode not in ("seasonal", "doy_harm", "doy_harmonics", "doy_bins", "bins"):
        mode = "seasonal"

    PCsK_all = np.asarray(fold_pack["PCsK_all"], dtype=np.float32)
    doy = np.asarray(fold_pack["doy"], dtype=int)
    train_idx = np.asarray(fold_pack["train_idx"], dtype=int)

    mu_tr = np.asarray(fold_pack.get("mu_tr", None), dtype=np.float32) if fold_pack.get("mu_tr", None) is not None else None
    VtK = np.asarray(fold_pack.get("VtK", None), dtype=np.float32) if fold_pack.get("VtK", None) is not None else None

    # cfg knobs
    tau_grid = [float(x) for x in getattr(cfg, "hybrid_tau_grid", getattr(cfg, "hybrid_fit_tau_grid", (7, 14, 30, 60, 90, 120)))]
    tau_default = float(getattr(cfg, "hybrid_tau_default", 60.0))
    alpha_clip = tuple(getattr(cfg, "hybrid_alpha_clip", (0.0, 1.0)))

    tail_days = int(getattr(cfg, "hybrid_fit_tail_days", 365 * 10))
    stride = int(getattr(cfg, "hybrid_fit_stride", 7))
    per_season_max = int(getattr(cfg, "hybrid_fit_origins_per_season", 25))
    n_mc_fit = int(getattr(cfg, "hybrid_fit_n_mc", 40))

    # objective weights
    w_energy = float(getattr(cfg, "hybrid_tau_obj_w_energy", 1.0))
    w_vario = float(getattr(cfg, "hybrid_tau_obj_w_vario", 0.0))
    fit_space = str(getattr(cfg, "hybrid_tau_fit_space", "pc")).lower()
    pix_subset = int(getattr(cfg, "hybrid_tau_fit_pixel_subset", 512))
    h_min = int(getattr(cfg, "hybrid_tau_fit_h_min", 14))
    horizons_fit = [int(h) for h in horizons if int(h) >= h_min]
    w_h = _horizon_weights(horizons_fit, str(getattr(cfg, "hybrid_tau_horizon_weight", "sqrt")))

    sid_all = season_id_from_doy(np.asarray(doy, dtype=float)).astype(int)
    train_end = int(train_idx.max())
    tail_start = max(int(train_idx.min()), train_end - int(tail_days))

    max_h = int(max(horizons)) if len(horizons) else int(Hmax)
    cand = train_idx[(train_idx >= tail_start) & (train_idx >= int(L_need)) & (train_idx + max_h <= train_end)]
    if cand.size == 0 or len(horizons_fit) == 0:
        return {0: tau_default, 1: tau_default, 2: tau_default, 3: tau_default, "default": tau_default}

    rng = np.random.default_rng(int(seed) + 2024)

    def _doy_bin_index(d: int, B: int) -> int:
        dd = int(np.clip(int(d), 1, 366))
        u = (dd - 1) / 366.0 * float(B)
        return int(math.floor(u)) % int(B)

    # choose pseudo-origins
    origins_fit: List[int] = []
    if mode == "seasonal":
        for sid in range(4):
            pool = cand[sid_all[cand] == sid]
            if pool.size == 0:
                continue
            pool = pool[:: max(1, int(stride))]
            if pool.size > int(per_season_max):
                pool = rng.choice(pool, size=int(per_season_max), replace=False)
            origins_fit.extend([int(x) for x in np.sort(pool)])

    elif mode in ("doy_harm", "doy_harmonics"):
        pool = cand[:: max(1, int(stride))]
        max_points = int(getattr(cfg, "hybrid_fit_origins_total", max(4 * int(per_season_max), 80)))
        if pool.size > max_points:
            pool = rng.choice(pool, size=max_points, replace=False)
        origins_fit = [int(x) for x in np.sort(pool)]

    else:
        # doy_bins: sample (roughly) uniformly across bins
        B = int(getattr(cfg, "hybrid_tau_n_bins", 24))
        per_bin = int(getattr(cfg, "hybrid_fit_origins_per_bin", 6))
        pool = cand[:: max(1, int(stride))]
        if pool.size == 0:
            return {0: tau_default, 1: tau_default, 2: tau_default, 3: tau_default, "default": tau_default}
        # group by bin
        bins = {b: [] for b in range(B)}
        for t0 in pool:
            b = _doy_bin_index(int(doy[int(t0)]), B)
            bins[b].append(int(t0))
        for b in range(B):
            arr = np.asarray(bins[b], dtype=int)
            if arr.size == 0:
                continue
            if arr.size > per_bin:
                arr = rng.choice(arr, size=per_bin, replace=False)
            origins_fit.extend([int(x) for x in np.sort(arr)])
        origins_fit = sorted(set(origins_fit))

    if len(origins_fit) == 0:
        return {0: tau_default, 1: tau_default, 2: tau_default, 3: tau_default, "default": tau_default}

    # simulate base model (PC space) for pseudo-origins
    sim_fn = simulate_paths_models_numpy if _needs_numpy_backend(cfg, fold_pack, [str(base_model)]) else simulate_paths_models_torch

    sim_base = sim_fn(
        fold_pack,
        cfg,
        origins=origins_fit,
        model_names=[str(base_model)],
        Hmax_override=int(Hmax),
        n_mc_override=int(n_mc_fit),
    )
    pcs_base = np.asarray(sim_base["pcs_paths"][str(base_model)], dtype=np.float32)

    pcs_clim = _simulate_climatology_episodes(
        PCsK_all=PCsK_all,
        doy=doy,
        train_idx=train_idx,
        origins=origins_fit,
        Hmax=int(Hmax),
        n_mc=int(n_mc_fit),
        clim_doy_window=int(getattr(cfg, "clim_doy_window", 15)),
        clim_min_pool=int(getattr(cfg, "clim_min_pool", 250)),
        clim_expand_step=int(getattr(cfg, "clim_expand_step", 5)),
        clim_max_window=int(getattr(cfg, "clim_max_window", 60)),
        seed=int(seed) + 99,
    )

    # optional pixel subset for grid-space objective
    pix = None
    mu_pix = None
    V_pix = None
    if (fit_space == "grid") and (mu_tr is not None) and (VtK is not None):
        D = int(mu_tr.shape[0])
        take = min(int(pix_subset), D)
        pix = rng.choice(D, size=take, replace=False)
        mu_pix = mu_tr[pix]
        V_pix = VtK[:, pix]

    # fixed permutation per origin for deterministic mixing across tau candidates
    perms = [rng.permutation(int(n_mc_fit)) for _ in range(len(origins_fit))]

    def score_one_tau_for_origin(i: int, tau: float) -> float:
        perm = perms[i]
        sc = 0.0
        for w, h in zip(w_h, horizons_fit):
            truth_pc = PCsK_all[int(origins_fit[i]) + int(h), :]
            ensA = pcs_base[i, :, h - 1, :][perm, :]
            ensB = pcs_clim[i, :, h - 1, :][perm, :]
            a = _alpha_exp(h, tau, clip=alpha_clip)
            n_keep = int(np.clip(int(round(a * int(n_mc_fit))), 0, int(n_mc_fit)))
            out = np.concatenate([ensA[:n_keep, :], ensB[n_keep:, :]], axis=0)

            if (fit_space == "grid") and (pix is not None) and (mu_pix is not None) and (V_pix is not None):
                y_true = mu_pix + truth_pc @ V_pix
                y_ens = mu_pix[None, :] + out @ V_pix
                e = energy_score_subset(y_ens.astype(np.float32), y_true.astype(np.float32))
                v = variogram_score_subset(y_ens.astype(np.float32), y_true.astype(np.float32)) if (w_vario > 0.0) else 0.0
            else:
                e = energy_score_subset(out.astype(np.float32), truth_pc.astype(np.float32))
                v = 0.0

            sc += float(w) * (w_energy * float(e) + w_vario * float(v))
        return float(sc)

    # ---- seasonal: tau by season via grid search ----
    if mode == "seasonal":
        tau_by_season: dict = {"default": tau_default}
        for sid in range(4):
            idxs = [ii for ii, t0 in enumerate(origins_fit) if int(sid_all[int(t0)]) == sid]
            if len(idxs) < 5:
                tau_by_season[sid] = tau_default
                continue

            best_tau, best_score = tau_default, float("inf")
            for tau in tau_grid:
                ss = [score_one_tau_for_origin(i, float(tau)) for i in idxs]
                sc = float(np.nanmean(ss)) if len(ss) else float("inf")
                if sc < best_score:
                    best_score, best_tau = sc, float(tau)
            tau_by_season[sid] = float(best_tau)

        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"hybrid_tau_{str(base_model)}.json"), "w") as f:
                json.dump(tau_by_season, f, indent=2)
        except Exception:
            pass

        return tau_by_season

    # ---- doy_harm: smooth DOY harmonic tau(doy) ----
    if mode in ("doy_harm", "doy_harmonics"):
        tau_min = float(getattr(cfg, "hybrid_tau_min", 7.0))
        tau_max = float(getattr(cfg, "hybrid_tau_max", 180.0))
        m = int(getattr(cfg, "hybrid_tau_harmonics", 3))
        ridge = float(getattr(cfg, "hybrid_tau_ridge", 5.0))

        doy0 = np.asarray([int(doy[int(t0)]) for t0 in origins_fit], dtype=np.float64)
        tau_star = np.full((len(origins_fit),), np.nan, dtype=np.float64)
        obj_star = np.full((len(origins_fit),), np.nan, dtype=np.float64)

        for i in range(len(origins_fit)):
            best_tau, best_sc = tau_default, float("inf")
            for tau in tau_grid:
                sc = score_one_tau_for_origin(i, float(tau))
                if sc < best_sc:
                    best_sc, best_tau = sc, float(tau)
            tau_star[i] = float(best_tau)
            obj_star[i] = float(best_sc)

        y = np.log(np.clip(tau_star, tau_min, tau_max))
        Hm = _harmonics_doy(doy0, m)
        X = np.concatenate([np.ones((len(doy0), 1)), Hm], axis=1)
        P = np.eye(X.shape[1], dtype=np.float64)
        P[0, 0] = 0.0
        beta = np.linalg.solve(X.T @ X + ridge * P, X.T @ y)

        tau_model = {
            "mode": "doy_harm",
            "default": float(tau_default),
            "m": int(m),
            "beta": [float(x) for x in beta.reshape(-1)],
            "tau_min": float(tau_min),
            "tau_max": float(tau_max),
            "tau_grid": [float(x) for x in tau_grid],
            "fit_space": str(fit_space),
            "obj_w_energy": float(w_energy),
            "obj_w_vario": float(w_vario),
            "horizon_weight": str(getattr(cfg, "hybrid_tau_horizon_weight", "sqrt")),
            "h_min": int(h_min),
            "n_points": int(len(origins_fit)),
        }

        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"hybrid_tau_{str(base_model)}.json"), "w") as f:
                json.dump(tau_model, f, indent=2)
            df = pd.DataFrame({
                "t0": np.asarray(origins_fit, dtype=int),
                "doy": doy0.astype(int),
                "season": season_id_from_doy(doy0).astype(int),
                "tau_star": tau_star,
                "obj_star": obj_star,
            })
            df.to_csv(os.path.join(out_dir, f"hybrid_tau_{str(base_model)}_doy_fit_points.csv"), index=False)
        except Exception:
            pass

        return tau_model

    # ---- doy_bins: cyclically-smoothed DOY-bin tau(doy) ----
    B = int(getattr(cfg, "hybrid_tau_n_bins", 24))
    tau_min = float(getattr(cfg, "hybrid_tau_min", 7.0))
    tau_max = float(getattr(cfg, "hybrid_tau_max", 180.0))
    lam = float(getattr(cfg, "hybrid_tau_smooth_lambda", 2.0))
    lam0 = float(getattr(cfg, "hybrid_tau_default_ridge", 0.05))
    interp = bool(getattr(cfg, "hybrid_tau_interp", True))

    J = int(len(tau_grid))
    logtau = np.log(np.clip(np.asarray(tau_grid, dtype=np.float64), tau_min, tau_max))
    logtau0 = float(np.log(np.clip(tau_default, tau_min, tau_max)))

    # bin membership for origins
    bin_of = np.asarray([_doy_bin_index(int(doy[int(t0)]), B) for t0 in origins_fit], dtype=int)

    # loss[b,j] = mean_i score(i, tau_j) + lam0 * (logtau_j - logtau0)^2
    loss = np.zeros((B, J), dtype=np.float64)
    count = np.zeros((B,), dtype=int)
    for b in range(B):
        idxs = np.where(bin_of == b)[0]
        count[b] = int(idxs.size)
        if idxs.size == 0:
            loss[b, :] = 0.0
        else:
            vals = np.zeros((idxs.size, J), dtype=np.float64)
            for ii, i in enumerate(idxs):
                for j, tau in enumerate(tau_grid):
                    vals[ii, j] = score_one_tau_for_origin(int(i), float(tau))
            loss[b, :] = np.nanmean(vals, axis=0)
        loss[b, :] += lam0 * (logtau - logtau0) ** 2

    def _dp_cycle(loss_mat: np.ndarray) -> np.ndarray:
        """Cyclic DP over bins with quadratic smoothness on logtau."""
        B_, J_ = loss_mat.shape
        best_path = None
        best_val = float("inf")
        # enumerate starting state
        for j0 in range(J_):
            dp = np.full((B_, J_), float("inf"), dtype=np.float64)
            prev = np.full((B_, J_), -1, dtype=int)
            dp[0, j0] = float(loss_mat[0, j0])
            # forward DP
            for b in range(1, B_):
                for j in range(J_):
                    # transition from k->j
                    costs = dp[b - 1, :] + lam * (logtau[j] - logtau) ** 2
                    k = int(np.argmin(costs))
                    dp[b, j] = float(loss_mat[b, j] + costs[k])
                    prev[b, j] = k
            # close the cycle
            end_costs = dp[B_ - 1, :] + lam * (logtau - logtau[j0]) ** 2
            j_end = int(np.argmin(end_costs))
            val = float(end_costs[j_end])
            if val < best_val:
                best_val = val
                # backtrack
                path = np.zeros((B_,), dtype=int)
                path[B_ - 1] = j_end
                for b in range(B_ - 1, 0, -1):
                    path[b - 1] = prev[b, path[b]]
                best_path = path
        return best_path

    path_idx = _dp_cycle(loss)
    tau_bins = [float(np.clip(tau_grid[int(j)], tau_min, tau_max)) for j in path_idx.tolist()]

    tau_model = {
        "mode": "doy_bins",
        "default": float(tau_default),
        "n_bins": int(B),
        "tau_bins": [float(x) for x in tau_bins],
        "tau_min": float(tau_min),
        "tau_max": float(tau_max),
        "tau_grid": [float(x) for x in tau_grid],
        "smooth_lambda": float(lam),
        "default_ridge": float(lam0),
        "interp": bool(interp),
        "fit_space": str(fit_space),
        "obj_w_energy": float(w_energy),
        "obj_w_vario": float(w_vario),
        "horizon_weight": str(getattr(cfg, "hybrid_tau_horizon_weight", "sqrt")),
        "h_min": int(h_min),
        "bin_counts": [int(x) for x in count.tolist()],
        "n_points": int(len(origins_fit)),
    }

    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"hybrid_tau_{str(base_model)}.json"), "w") as f:
            json.dump(tau_model, f, indent=2)
        dfb = pd.DataFrame({
            "bin": np.arange(B, dtype=int),
            "tau": np.asarray(tau_bins, dtype=float),
            "count": count.astype(int),
        })
        dfb.to_csv(os.path.join(out_dir, f"hybrid_tau_{str(base_model)}_doy_bins.csv"), index=False)
    except Exception:
        pass

    return tau_model

# ---------------------------
# Extremes thresholds from TRAIN (per season, per pixel)
# ---------------------------

def _seasonal_pixel_quantiles_from_pcs(
    mu_tr: np.ndarray,
    VtK: np.ndarray,
    PCsK_all: np.ndarray,
    train_idx: np.ndarray,
    doy: np.ndarray,
    qs=(0.95, 0.99),
    coverage_chunk: int = 512,
) -> dict:
    """
    Per-season per-pixel quantiles using TRAIN low-rank reconstructions:
        Y_t ≈ mu_tr + PCsK_all[t] @ VtK
    Returns dict[q] -> array (4, D)
    """
    mu_tr = np.asarray(mu_tr, dtype=np.float32)
    VtK = np.asarray(VtK, dtype=np.float32)
    PCsK_all = np.asarray(PCsK_all, dtype=np.float32)
    train_idx = np.asarray(train_idx, dtype=int)

    D = int(mu_tr.shape[0])
    qs = tuple(float(q) for q in qs)
    out = {q: np.full((4, D), np.nan, dtype=np.float32) for q in qs}

    sid_all = season_id_from_doy(np.asarray(doy, dtype=float)).astype(int)
    chunk = int(coverage_chunk) if int(coverage_chunk) > 0 else 512
    chunks = [np.arange(i, min(i + chunk, D)) for i in range(0, D, chunk)]

    for s in range(4):
        idx_s = train_idx[sid_all[train_idx] == s]
        if idx_s.size < 50:
            continue
        PCs_s = PCsK_all[idx_s, :]
        for ch in chunks:
            Vch = VtK[:, ch]
            much = mu_tr[ch]
            Ych = much[None, :] + PCs_s @ Vch
            for q in qs:
                out[q][s, ch] = np.quantile(Ych, q, axis=0).astype(np.float32)

    return out


# ---------------------------
# Plot helper (optional)
# ---------------------------

def _plot_metric_by_horizon(df: pd.DataFrame, metric_col: str, out_path: str, ylabel: Optional[str] = None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if metric_col not in df.columns:
            return
        if "model" not in df.columns or "horizon" not in df.columns:
            return

        plt.figure()
        for model in sorted(df["model"].unique()):
            sub = df[df["model"] == model].sort_values("horizon")
            plt.plot(sub["horizon"], sub[metric_col], marker="o", label=str(model))

        plt.xlabel("Horizon")
        plt.ylabel(str(ylabel) if ylabel is not None else metric_col)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
    except Exception:
        pass


# ---------------------------
# Simulator selection (Torch vs NumPy)
# ---------------------------

def _simulate_paths_models(fold_pack: dict, cfg, origins: List[int], Hmax: int):
    """
    Select simulator backend.

    Torch sim is fast and supports the lean Gaussian family M1..M3.
    We force NumPy if:
      - cfg.use_torch_sim is False
      - shock_dist in {tcopula, studentt}

    IMPORTANT: Always pass model_names and Hmax_override to avoid model leakage and mismatch.
    """
    model_names = list(_base_models_from_cfg(cfg))

    if _needs_numpy_backend(cfg, fold_pack, model_names):
        return simulate_paths_models_numpy(
            fold_pack, cfg,
            origins=origins,
            model_names=model_names,
            Hmax_override=int(Hmax),
        )

    return simulate_paths_models_torch(
        fold_pack, cfg,
        origins=origins,
        model_names=model_names,
        Hmax_override=int(Hmax),
    )


# ---------------------------
# Main evaluation entrypoint
# ---------------------------



def _state_persistence_rows_for_model(model_name: str, state_label: str, state_paths: np.ndarray,
                                      state_all: np.ndarray, origins: List[int], h_list: List[int]) -> List[dict]:
    rows = _pc_persistence_rows_for_model(model_name, state_paths, state_all, origins, h_list)
    for r in rows:
        r["state"] = str(state_label)
    return rows


def _innovation_corr_for_model(fold_pack: dict, cfg, model_name: str):
    model = str(model_name)
    if model == "M2":
        return fold_pack["Lcorr_ew"]
    if model == "M3":
        return fold_pack.get("Lcorr_gru_m3", fold_pack.get("Lcorr_gru", fold_pack["Lcorr_ew"]))
    return None


def _covariance_rows_from_model(fold_pack: dict, cfg, model_name: str, idx: np.ndarray) -> np.ndarray:
    idx = np.asarray(idx, dtype=int)
    u_all = np.asarray(fold_pack["u_all"], dtype=np.float64)
    train_idx = np.asarray(fold_pack["train_idx"], dtype=int)
    u_tr = u_all[train_idx]
    K = int(u_all.shape[1])
    sfloor = float(getattr(cfg, "sigma_floor", 1e-6))
    doy_all = np.asarray(fold_pack.get("doy", np.ones((u_all.shape[0],), dtype=int)), dtype=int)

    if str(model_name) == "M0":
        cov_u = np.cov(u_tr.T) + 1e-6 * np.eye(K)
        return np.broadcast_to(cov_u[None, :, :], (idx.size, K, K)).copy()
    if str(model_name) == "M1":
        chol_u = np.asarray(fold_pack.get("u_train_chol", np.linalg.cholesky(np.cov(u_tr.T) + 1e-6 * np.eye(K))), dtype=np.float64)
        cov = chol_u @ chol_u.T
        return np.broadcast_to(cov[None, :, :], (idx.size, K, K)).copy()

    if str(model_name) == "M2":
        sig = np.maximum(np.asarray(fold_pack["sig_ew_all"], dtype=np.float64)[idx], sfloor)
        sig = sig * np.asarray(fold_pack["gamma_ew"], dtype=np.float64).reshape(1, -1)
        Lobj = fold_pack["Lcorr_ew"]
    else:
        gamma_gru = fold_pack.get("gamma_gru", None)
        sig_series = fold_pack.get("sig_gru_all", None)
        if (gamma_gru is None) or (sig_series is None):
            return _covariance_rows_from_model(fold_pack, cfg, "M2", idx)
        sig = np.maximum(np.asarray(sig_series, dtype=np.float64)[idx], sfloor)
        if not bool(getattr(cfg, "sig_gru_all_includes_gamma", False)):
            sig = sig * np.asarray(gamma_gru, dtype=np.float64).reshape(1, -1)
        Lobj = _innovation_corr_for_model(fold_pack, cfg, model_name)

    Sig = np.zeros((idx.size, K, K), dtype=np.float64)
    for i, t in enumerate(idx):
        sid = int(season_id_from_doy(np.array([doy_all[t]], dtype=float))[0])
        L = _innovation_corr_for_model(fold_pack, cfg, model_name) if str(model_name) == "M3" else Lobj
        if isinstance(L, dict):
            Li = whiten_rows_by_Lcorr(np.eye(K, dtype=np.float64), L, doy_for_rows=np.repeat(doy_all[t], K))
            # whiten_rows_by_Lcorr(I, L) returns solve(L, I) not L itself, so do direct extraction below
            if bool(L.get("seasonal", False)) or ("L_by_season" in L):
                Li = np.asarray(L["L_by_season"][sid], dtype=np.float64)
            elif bool(L.get("smooth", False)) or ("L_by_knot" in L):
                knots = np.asarray(L["knots"], dtype=int).reshape(-1)
                d = np.abs(knots - int(doy_all[t]))
                d = np.minimum(d, 366 - d)
                Li = np.asarray(L["L_by_knot"][int(np.argmin(d))], dtype=np.float64)
            elif "L" in L:
                Li = np.asarray(L["L"], dtype=np.float64)
            else:
                raise ValueError(f"Unrecognized L object for model {model_name}: {list(L.keys())}")
        else:
            Li = np.asarray(L, dtype=np.float64)
        Ri = Li @ Li.T
        dvec = np.asarray(sig[i], dtype=np.float64).reshape(-1)
        D = np.diag(dvec)
        Sig[i] = D @ Ri @ D + 1e-8 * np.eye(K)
    return Sig


def _true_innovation_blocks_by_model(fold_pack: dict, cfg, model_name: str, idx: np.ndarray) -> dict:
    idx = np.asarray(idx, dtype=int)
    u_all = np.asarray(fold_pack["u_all"], dtype=np.float64)
    u = u_all[idx]
    train_idx = np.asarray(fold_pack["train_idx"], dtype=int)
    u_tr = u_all[train_idx]
    K = int(u_all.shape[1])
    sfloor = float(getattr(cfg, "sigma_floor", 1e-6))
    doy_all = np.asarray(fold_pack.get("doy", np.ones((u_all.shape[0],), dtype=int)), dtype=int)
    doy_rows = doy_all[idx]

    cov_u = np.cov(u_tr.T) + 1e-6 * np.eye(K)
    chol_u = np.asarray(fold_pack.get("u_train_chol", np.linalg.cholesky(cov_u)), dtype=np.float64)
    std_u = np.asarray(fold_pack.get("u_train_std", np.sqrt(np.diag(cov_u)) + 1e-6), dtype=np.float64).reshape(-1)
    if str(model_name) == "M1":
        z = u / np.maximum(std_u[None, :], 1e-12)
        Lcorr = np.diag(1.0 / np.maximum(std_u, 1e-12)) @ chol_u
        zw = whiten_rows_by_Lcorr(z, Lcorr)
        return {"u_true": u.astype(np.float32), "z_true": z.astype(np.float32), "zw_true": zw.astype(np.float32)}

    def _base_blocks(sig, L):
        z = u / np.maximum(sig, 1e-12)
        zw = whiten_rows_by_Lcorr(z, L, doy_for_rows=doy_rows if isinstance(L, dict) else None)
        return {"u_true": u.astype(np.float32), "z_true": z.astype(np.float32), "zw_true": zw.astype(np.float32)}

    if str(model_name) == "M2":
        sig = np.maximum(np.asarray(fold_pack["sig_ew_all"], dtype=np.float64)[idx], sfloor)
        sig = sig * np.asarray(fold_pack["gamma_ew"], dtype=np.float64).reshape(1, -1)
        return _base_blocks(sig, fold_pack["Lcorr_ew"])

    gamma_gru = fold_pack.get("gamma_gru", None)
    gamma_gru_m3 = fold_pack.get("gamma_gru_m3", gamma_gru)
    sig_gru_all = fold_pack.get("sig_gru_all", None)
    if str(model_name) == "M3" and (gamma_gru_m3 is not None) and (sig_gru_all is not None):
        sig = np.maximum(np.asarray(sig_gru_all, dtype=np.float64)[idx], sfloor)
        if not bool(getattr(cfg, "sig_gru_all_includes_gamma", False)):
            sig = sig * np.asarray(gamma_gru_m3, dtype=np.float64).reshape(1, -1)
        Lobj = _innovation_corr_for_model(fold_pack, cfg, model_name)
        if Lobj is not None:
            return _base_blocks(sig, Lobj)
    sig = np.maximum(np.asarray(fold_pack["sig_ew_all"], dtype=np.float64)[idx], sfloor)
    sig = sig * np.asarray(fold_pack["gamma_ew"], dtype=np.float64).reshape(1, -1)
    return _base_blocks(sig, fold_pack["Lcorr_ew"])




def _summarize_binary_long(df: pd.DataFrame, value_col: str = "covered") -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame()
    rows = []
    extra = [c for c in ["level", "state"] if c in df.columns]
    group_cols = ["model", "horizon"] + extra
    for keys, g in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = {col: val for col, val in zip(group_cols, keys)}
        vals = g.groupby("pc")[value_col].mean().to_numpy()
        rec[f"{value_col}_mean"] = float(np.mean(vals))
        rec[f"{value_col}_median"] = float(np.median(vals))
        rec[f"{value_col}_min"] = float(np.min(vals))
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)


def _summarize_skill_long(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame()
    keep = [c for c in cols if c in df.columns]
    out = df.groupby([c for c in ["model", "horizon", "state"] if c in df.columns], as_index=False)[keep].mean(numeric_only=True)
    return out


def _innovation_whiteness_summary(dim_df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    if dim_df is None or len(dim_df) == 0:
        return pd.DataFrame()
    gcols = [c for c in ["model", "block", "stat", "lag"] if c in dim_df.columns]
    rows = []
    for keys, g in dim_df.groupby(gcols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = {col: val for col, val in zip(gcols, keys)}
        pv = g["pvalue"].to_numpy(dtype=np.float64)
        pv = pv[np.isfinite(pv)]
        rec.update({
            "n_dim": int(pv.size),
            "pvalue_mean": float(np.mean(pv)) if pv.size else np.nan,
            "pvalue_median": float(np.median(pv)) if pv.size else np.nan,
            "pvalue_min": float(np.min(pv)) if pv.size else np.nan,
            "frac_reject": float(np.mean(pv < alpha)) if pv.size else np.nan,
        })
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(gcols).reset_index(drop=True)


def _innovation_test_diagnostics(fold_pack: dict, cfg, model_names: List[str], out_dir: str):
    idx = np.asarray(fold_pack["test_idx"], dtype=int)
    lb_lags = getattr(cfg, "lb_lags", [7, 14, 30])
    arch_lags = getattr(cfg, "arch_lags", [7, 14, 30])
    mv_lags = getattr(cfg, "innovation_portmanteau_lags", lb_lags)
    pass_alpha = float(getattr(cfg, "pass_alpha", 0.05))
    levels = tuple(getattr(cfg, "innovation_score_levels", getattr(cfg, "coverage_levels", (0.50, 0.80, 0.90, 0.95, 0.99))))
    doy_all = np.asarray(fold_pack.get("doy", np.ones((fold_pack["u_all"].shape[0],), dtype=int)), dtype=int)

    wide_rows, pass_rows, tail_rows, cross_rows, dim_rows = [], [], [], [], []
    mv_rows = []
    score_rows = []
    score_summary_rows = []
    season_rows = []
    mahal_cov_rows = []

    K = int(np.asarray(fold_pack["u_all"]).shape[1])

    for model in model_names:
        if str(model) not in _base_models_from_cfg(cfg):
            continue
        tr = _true_innovation_blocks_by_model(fold_pack, cfg, model, idx)
        u_true = np.asarray(tr["u_true"], dtype=np.float64)
        z_true = np.asarray(tr["z_true"], dtype=np.float64)
        zw_true = np.asarray(tr["zw_true"], dtype=np.float64)

        wh = pd.concat([
            whiteness_table(z_true, "z_", lb_lags, arch_lags),
            whiteness_table(zw_true, "zw_", lb_lags, arch_lags),
        ], axis=1)
        wh.insert(0, "model", str(model))
        wide_rows.append(wh)

        pr = pass_rates(wh.drop(columns=["model"]), alpha=pass_alpha)
        if len(pr):
            pr.insert(0, "model", str(model))
            pass_rows.append(pr)

        td = standardized_tail_summary(zw_true)
        td["model"] = str(model)
        tail_rows.append(td)

        cc_z = cross_correlation_summary(z_true)
        cc_zw = cross_correlation_summary(zw_true)
        cross_rows.append({"model": str(model), "space": "z", **cc_z})
        cross_rows.append({"model": str(model), "space": "zw", **cc_zw})

        dd = pd.concat([
            whiteness_table_by_dim(z_true, "z_", lb_lags, arch_lags),
            whiteness_table_by_dim(zw_true, "zw_", lb_lags, arch_lags),
        ], axis=0, ignore_index=True)
        if len(dd):
            dd.insert(0, "model", str(model))
            dim_rows.append(dd)

        mv = pd.concat([
            multivariate_whiteness_table(z_true, "z_", mv_lags, squared=False),
            multivariate_whiteness_table(zw_true, "zw_", mv_lags, squared=False),
            multivariate_whiteness_table(zw_true, "zw_", mv_lags, squared=True),
        ], axis=1)
        mv.insert(0, "model", str(model))
        mv_rows.append(mv)

        Sigma = _covariance_rows_from_model(fold_pack, cfg, model, idx)
        score_df = gaussian_innovation_scores(u_true, Sigma)
        score_df.insert(0, "model", str(model))
        score_df.insert(1, "t_index", idx.astype(int))
        score_df.insert(2, "doy", doy_all[idx].astype(int))
        score_df.insert(3, "season", [ _season_name(s) for s in season_id_from_doy(doy_all[idx]).astype(int) ])
        score_rows.append(score_df)

        summ = {
            "model": str(model),
            "nll_mean": float(np.nanmean(score_df["nll"])),
            "nll_median": float(np.nanmedian(score_df["nll"])),
            "dss_mean": float(np.nanmean(score_df["dss"])),
            "mahal_mean": float(np.nanmean(score_df["mahal"])),
            "mahal_per_dim_mean": float(np.nanmean(score_df["mahal"]) / float(K)),
            "logdet_mean": float(np.nanmean(score_df["logdet"])),
        }
        summ.update(mahalanobis_coverage(score_df["mahal"].to_numpy(), K, levels=levels))
        score_summary_rows.append(summ)

        if bool(getattr(cfg, "innovation_diag_by_season", True)):
            for seas, g in score_df.groupby("season"):
                rec = {
                    "model": str(model),
                    "season": str(seas),
                    "n": int(len(g)),
                    "nll_mean": float(np.nanmean(g["nll"])),
                    "dss_mean": float(np.nanmean(g["dss"])),
                    "mahal_mean": float(np.nanmean(g["mahal"])),
                    "mahal_per_dim_mean": float(np.nanmean(g["mahal"]) / float(K)),
                }
                rec.update(mahalanobis_coverage(g["mahal"].to_numpy(), K, levels=levels))
                season_rows.append(rec)

        mcov = {"model": str(model)}
        mcov.update(mahalanobis_coverage(score_df["mahal"].to_numpy(), K, levels=levels))
        mahal_cov_rows.append(mcov)

    wh_df = pd.concat(wide_rows, axis=0, ignore_index=True) if wide_rows else pd.DataFrame()
    pr_df = pd.concat(pass_rows, axis=0, ignore_index=True) if pass_rows else pd.DataFrame()
    tail_df = pd.DataFrame(tail_rows)
    cross_df = pd.DataFrame(cross_rows)
    dim_df = pd.concat(dim_rows, axis=0, ignore_index=True) if dim_rows else pd.DataFrame()
    mv_df = pd.concat(mv_rows, axis=0, ignore_index=True) if mv_rows else pd.DataFrame()
    score_day_df = pd.concat(score_rows, axis=0, ignore_index=True) if score_rows else pd.DataFrame()
    score_summary_df = pd.DataFrame(score_summary_rows)
    season_df = pd.DataFrame(season_rows)
    mahal_cov_df = pd.DataFrame(mahal_cov_rows)
    white_summary_df = _innovation_whiteness_summary(dim_df, alpha=pass_alpha)

    full_export = bool(getattr(cfg, "diagnostics_full_export", False))
    if len(white_summary_df):
        white_summary_df.to_csv(os.path.join(out_dir, "innovation_whiteness_summary.csv"), index=False)
    if len(score_summary_df):
        score_summary_df.to_csv(os.path.join(out_dir, "innovation_scores_summary.csv"), index=False)
    if len(tail_df):
        tail_df.to_csv(os.path.join(out_dir, "innovation_tail_test_by_model.csv"), index=False)
    if len(cross_df):
        cross_df.to_csv(os.path.join(out_dir, "innovation_crosscorr_test_by_model.csv"), index=False)
    if len(mahal_cov_df):
        mahal_cov_df.to_csv(os.path.join(out_dir, "innovation_mahal_coverage.csv"), index=False)

    # compact, paper-facing merge
    try:
        parts = []
        if len(score_summary_df):
            parts.append(score_summary_df.copy())
        if len(white_summary_df):
            ws = white_summary_df.pivot_table(index="model", columns=["block", "stat", "lag"], values=["pvalue_mean", "reject_rate_mean"], aggfunc="first")
            ws.columns = ["%s_%s_%s_L%s" % (a,b,c,d) for a,b,c,d in ws.columns]
            ws = ws.reset_index()
            parts.append(ws)
        if len(tail_df):
            parts.append(tail_df.copy())
        if len(cross_df):
            cx = cross_df.pivot_table(index="model", columns="space", values=["offdiag_mean_abs", "offdiag_max_abs", "fro_to_I"], aggfunc="first")
            cx.columns = ["%s_%s" % (a,b) for a,b in cx.columns]
            cx = cx.reset_index()
            parts.append(cx)
        if len(parts):
            main_df = parts[0]
            for dfx in parts[1:]:
                main_df = pd.merge(main_df, dfx, on="model", how="outer")
            main_df.to_csv(os.path.join(out_dir, "innovation_model_summary_main.csv"), index=False)
    except Exception:
        pass

    if full_export:
        if len(wh_df):
            wh_df.to_csv(os.path.join(out_dir, "innovation_whiteness_test_by_model.csv"), index=False)
        if len(pr_df):
            pr_df.to_csv(os.path.join(out_dir, "innovation_whiteness_passrates_by_model.csv"), index=False)
        if len(dim_df):
            dim_df.to_csv(os.path.join(out_dir, "innovation_whiteness_by_dim_test.csv"), index=False)
        if len(mv_df):
            mv_df.to_csv(os.path.join(out_dir, "innovation_multivar_whiteness_test_by_model.csv"), index=False)
        if len(score_day_df):
            score_day_df.to_csv(os.path.join(out_dir, "innovation_scores_by_day.csv"), index=False)
        if len(season_df):
            season_df.to_csv(os.path.join(out_dir, "innovation_scores_by_season.csv"), index=False)

    return wh_df, pr_df, tail_df, cross_df, dim_df


def _horizon_band(h: int) -> str:
    h = int(h)
    if h <= 14:
        return "short"
    if h <= 60:
        return "mid"
    return "long"


def _pairwise_metric_deltas(per_h_df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    if per_h_df is None or len(per_h_df) == 0:
        return pd.DataFrame()
    keys = [c for c in ["origin_t", "horizon", "season_origin", "season_target"] if c in per_h_df.columns]
    rows = []
    models = sorted(per_h_df["model"].astype(str).unique().tolist())
    for i, a in enumerate(models):
        dfa = per_h_df[per_h_df["model"] == a][keys + metrics].copy()
        for b in models[i+1:]:
            dfb = per_h_df[per_h_df["model"] == b][keys + metrics].copy()
            m = dfa.merge(dfb, on=keys, suffixes=("_a", "_b"))
            if len(m) == 0:
                continue
            for met in metrics:
                da = m[f"{met}_a"] - m[f"{met}_b"]
                rows.append({
                    "model_a": a,
                    "model_b": b,
                    "metric": met,
                    "n": int(da.notna().sum()),
                    "delta_mean_a_minus_b": float(np.nanmean(da)),
                    "delta_median_a_minus_b": float(np.nanmedian(da)),
                    "win_rate_a": float(np.nanmean(da < 0)),
                    "win_rate_b": float(np.nanmean(da > 0)),
                })
                for band, g in m.assign(_band=m["horizon"].map(_horizon_band)).groupby("_band"):
                    db = g[f"{met}_a"] - g[f"{met}_b"]
                    rows.append({
                        "model_a": a,
                        "model_b": b,
                        "metric": met,
                        "band": str(band),
                        "n": int(db.notna().sum()),
                        "delta_mean_a_minus_b": float(np.nanmean(db)),
                        "delta_median_a_minus_b": float(np.nanmedian(db)),
                        "win_rate_a": float(np.nanmean(db < 0)),
                        "win_rate_b": float(np.nanmean(db > 0)),
                    })
    return pd.DataFrame(rows)


def eval_models_fold(fold_pack: dict, cfg, out_dir: str, pixel_subset: np.ndarray):
    """
    WG evaluation (episode-based).

    Revised logic:
    - keep reconstructed-field metrics for downstream validation
    - add primary diagnostics in eps-space and innovation space
    """
    os.makedirs(out_dir, exist_ok=True)
    mc_dir = os.path.join(out_dir, "mc")
    os.makedirs(mc_dir, exist_ok=True)

    mu_tr = np.asarray(fold_pack["mu_tr"], dtype=np.float32)
    VtK = np.asarray(fold_pack["VtK"], dtype=np.float32)
    PCsK_all = np.asarray(fold_pack["PCsK_all"], dtype=np.float32)
    eps_all = np.asarray(fold_pack["eps_all"], dtype=np.float32)
    T_all, K = PCsK_all.shape
    D = int(mu_tr.shape[0])
    doy_all = np.asarray(fold_pack.get("doy", np.ones((T_all,), dtype=int)), dtype=int)
    sid_all = season_id_from_doy(np.asarray(doy_all, dtype=float)).astype(int)
    resid_sd = None if fold_pack.get("resid_sd", None) is None else np.asarray(fold_pack.get("resid_sd"), dtype=np.float32).reshape(-1)
    obs_noise_enable = bool(getattr(cfg, "obs_noise_enable", False)) and (resid_sd is not None) and (resid_sd.size == D)
    obs_noise_scale = float(getattr(cfg, "obs_noise_scale", 0.0))

    Hmax, h_list = _sanitize_horizons(cfg)
    max_h = int(max(h_list))

    var_p = int(fold_pack["varx"]["p"])
    has_gru_series = (fold_pack.get("sig_gru_all") is not None) and (fold_pack.get("gamma_gru") is not None)
    L_need = _conditioning_length(cfg, var_p=var_p, has_gru_series=bool(has_gru_series))

    W = int(getattr(cfg, "episode_length", Hmax))
    stride = int(getattr(cfg, "episode_stride", W))
    jitter = int(getattr(cfg, "episode_jitter", 0))
    seed = int(getattr(cfg, "seed", 0))

    test_idx = np.asarray(fold_pack["test_idx"], dtype=int)
    origins = _make_episode_origins(
        test_idx=test_idx,
        T=T_all,
        L_need=L_need,
        W=max(W, max_h),
        stride=stride,
        jitter=jitter,
        seed=seed,
    )
    if len(origins) == 0:
        origins = [int(t) for t in test_idx if (t >= L_need) and (t + max_h < T_all)]
    if len(origins) == 0:
        raise ValueError("No valid origins for evaluation after episode selection and fallback.")
    origins = list(map(int, origins))
    bad_origins = [int(t) for t in origins if int(t) + int(Hmax) >= int(T_all)]
    if bad_origins:
        raise ValueError(
            f"Invalid evaluation origin for lead alignment: first bad origin={bad_origins[0]}, "
            f"Hmax={Hmax}, T={T_all}; required t0+Hmax<T."
        )

    sim = _simulate_paths_models(fold_pack, cfg, origins=origins, Hmax=int(Hmax))

    if bool(getattr(cfg, "clim_enable", False)):
        try:
            pcs_clim = _simulate_climatology_episodes(
                PCsK_all=PCsK_all,
                doy=doy_all,
                train_idx=np.asarray(fold_pack["train_idx"], dtype=int),
                origins=origins,
                Hmax=int(Hmax),
                n_mc=int(getattr(cfg, "n_mc", 50)),
                clim_doy_window=int(getattr(cfg, "clim_doy_window", 15)),
                clim_min_pool=int(getattr(cfg, "clim_min_pool", 250)),
                clim_expand_step=int(getattr(cfg, "clim_expand_step", 5)),
                clim_max_window=int(getattr(cfg, "clim_max_window", 60)),
                seed=int(seed),
            )
            sim["pcs_paths"]["CLIM"] = pcs_clim
        except Exception as e:
            print(f"WARNING: CLIM baseline failed: {e}")

    if bool(getattr(cfg, "hybrid_enable", False)):
        alpha_clip = tuple(getattr(cfg, "hybrid_alpha_clip", (0.05, 0.95)))
        tau_default = float(getattr(cfg, "hybrid_tau_default", 60.0))
        fit_tau = bool(getattr(cfg, "hybrid_fit_tau_enable", True))
        name_prefix = str(getattr(cfg, "hybrid_name_prefix", "HAD"))
        bases_cfg = list(getattr(cfg, "hybrid_bases", ["M1", "M2", "M3"]))
        bases = [str(b) for b in bases_cfg if str(b) in HYBRID_ALLOWED_BASES]
        for base_model in bases:
            if base_model not in sim["pcs_paths"]:
                continue
            tau_by_season = {0: tau_default, 1: tau_default, 2: tau_default, 3: tau_default, "default": tau_default}
            if fit_tau:
                try:
                    tau_by_season = _fit_hybrid_tau_by_season_exp(
                        fold_pack=fold_pack,
                        cfg=cfg,
                        base_model=base_model,
                        Hmax=int(Hmax),
                        horizons=list(h_list),
                        L_need=int(L_need),
                        out_dir=mc_dir,
                        seed=int(seed),
                    )
                except Exception as e:
                    print(f"WARNING: hybrid tau fit failed for {base_model}: {e}")
            try:
                pcs_hyb, eps_hyb = _build_trajectory_branching_hybrid_nn(
                    pcs_dyn=np.asarray(sim["pcs_paths"][base_model], dtype=np.float32),
                    eps_dyn=np.asarray(sim["eps_paths"][base_model], dtype=np.float32),
                    fold_pack=fold_pack,
                    origins=origins,
                    Hmax=int(Hmax),
                    tau_by_season=tau_by_season,
                    alpha_clip=alpha_clip,
                    seed=int(seed) + 777,
                    min_lead=int(getattr(cfg, "hybrid_branch_min_lead", 7)),
                    ramp=int(getattr(cfg, "hybrid_branch_ramp", 5)),
                    offset_decay=int(getattr(cfg, "hybrid_branch_offset_decay", 10)),
                    topk=int(getattr(cfg, "hybrid_state_match_topk", 1)),
                    match_temperature=float(getattr(cfg, "hybrid_state_match_temperature", 1.0)),
                    clim_doy_window=int(getattr(cfg, "clim_doy_window", 15)),
                    clim_min_pool=int(getattr(cfg, "clim_min_pool", 250)),
                    clim_expand_step=int(getattr(cfg, "clim_expand_step", 5)),
                    clim_max_window=int(getattr(cfg, "clim_max_window", 60)),
                )
                sim["pcs_paths"][f"{name_prefix}_{base_model}"] = pcs_hyb
                sim["eps_paths"][f"{name_prefix}_{base_model}"] = eps_hyb
                if bool(getattr(cfg, "hybrid_build_legacy_compare", False)) and ("CLIM" in sim.get("pcs_paths", {})):
                    try:
                        pcs_legacy = _build_hybrid_paths_exp_tau(
                            pcs_dyn=np.asarray(sim["pcs_paths"][base_model], dtype=np.float32),
                            pcs_clim=np.asarray(sim["pcs_paths"]["CLIM"], dtype=np.float32),
                            origins=origins,
                            doy=doy_all,
                            tau_by_season=tau_by_season,
                            alpha_clip=alpha_clip,
                            seed=int(seed) + 977,
                        )
                        legacy_prefix = str(getattr(cfg, "hybrid_legacy_name_prefix", "HybridMarg"))
                        sim["pcs_paths"][f"{legacy_prefix}_{base_model}"] = pcs_legacy
                    except Exception as e:
                        print(f"WARNING: legacy hybrid compare build failed for {base_model}: {e}")
            except Exception as e:
                print(f"WARNING: hybrid build failed for {base_model}: {e}")

    extremes_enable = bool(getattr(cfg, "extremes_enable", True))
    extreme_qs = tuple(getattr(cfg, "extreme_qs", (0.95, 0.99)))
    thr_by_q = None
    if extremes_enable:
        try:
            thr_by_q = _seasonal_pixel_quantiles_from_pcs(
                mu_tr=mu_tr,
                VtK=VtK,
                PCsK_all=PCsK_all,
                train_idx=np.asarray(fold_pack["train_idx"], dtype=int),
                doy=np.asarray(doy_all, dtype=float),
                qs=extreme_qs,
                coverage_chunk=int(getattr(cfg, "coverage_chunk", 512)),
            )
        except Exception as e:
            print(f"WARNING: extreme threshold computation failed: {e}")
            thr_by_q = None

    pix = np.asarray(pixel_subset, dtype=int).reshape(-1)
    if pix.size == 0:
        raise ValueError("pixel_subset must be non-empty")
    if np.any(pix < 0) or np.any(pix >= D):
        raise ValueError(f"pixel_subset has out-of-range indices for D={D}")

    chunk = int(getattr(cfg, "coverage_chunk", 512))
    if chunk <= 0:
        chunk = 512
    chunks = [np.arange(i, min(i + chunk, D)) for i in range(0, D, chunk)]

    V_pix = VtK[:, pix]
    mu_pix = mu_tr[pix]

    cover_levels = tuple(getattr(cfg, "coverage_levels", (0.5, 0.8, 0.9, 0.95)))
    pc_levels = tuple(getattr(cfg, "pc_cov_levels", (0.8, 0.9, 0.95)))

    per_h_rows = []
    cover_rows = []
    trio_rows = []

    pc_cov_rows = []
    pc_pit_rows = []
    pc_skill_rows = []
    pc_persist_rows = []

    eps_cov_rows = []
    eps_pit_rows = []
    eps_skill_rows = []
    eps_persist_rows = []

    zw_cov_rows = []
    zw_pit_rows = []
    zw_skill_rows = []

    energy_M0 = vario_M0 = pers_M0 = None

    model_names_all = list(sim["pcs_paths"].keys())
    model_names_base = [m for m in _base_models_from_cfg(cfg) if m in model_names_all]

    # model-specific test diagnostics on the realized teacher-forced innovations
    try:
        _innovation_test_diagnostics(fold_pack, cfg, model_names_base, mc_dir)
    except Exception as e:
        print(f"WARNING: innovation test diagnostics failed: {e}")

    true_innov = {}
    try:
        all_idx = np.arange(T_all, dtype=int)
        for model_name in model_names_all:
            true_innov[model_name] = _true_innovation_blocks_by_model(fold_pack, cfg, model_name, all_idx)
    except Exception as e:
        print(f"WARNING: full innovation truth standardization failed: {e}")
        true_innov = {}

    for model_name, pcs_paths in sim["pcs_paths"].items():
        pcs_paths = np.asarray(pcs_paths, dtype=np.float32)
        n_orig, n_mc, Hdim, Kdim = pcs_paths.shape
        if Kdim != K:
            raise ValueError(f"{model_name}: K mismatch {Kdim} vs {K}")
        if Hdim < Hmax:
            raise ValueError(f"{model_name}: H dim {Hdim} < Hmax {Hmax}")

        eps_paths = None
        if model_name in sim.get("eps_paths", {}):
            eps_paths = np.asarray(sim["eps_paths"][model_name], dtype=np.float32)
        zw_paths = None
        if model_name in sim.get("zw_paths", {}):
            zw_paths = np.asarray(sim["zw_paths"][model_name], dtype=np.float32)

        cov_list = []
        energy_list = []
        vario_list = []
        pers_list = []

        try:
            pc_persist_rows.extend(_state_persistence_rows_for_model(str(model_name), "pc", pcs_paths, PCsK_all, sim["origins"], h_list))
        except Exception as e:
            print(f"WARNING: PC persistence curve failed for {model_name}: {e}")
        if eps_paths is not None:
            try:
                eps_persist_rows.extend(_state_persistence_rows_for_model(str(model_name), "eps", eps_paths, eps_all, sim["origins"], h_list))
            except Exception as e:
                print(f"WARNING: eps persistence curve failed for {model_name}: {e}")

        true_zw_all = None
        if model_name in true_innov:
            true_zw_all = np.asarray(true_innov[model_name]["zw_true"], dtype=np.float32)

        for oi, t0 in enumerate(sim["origins"]):
            pc0 = PCsK_all[t0].astype(np.float32)
            eps0 = eps_all[t0].astype(np.float32)

            for h in h_list:
                t1 = int(t0 + h)
                if t1 >= T_all:
                    continue
                sid_o = int(sid_all[t0])
                sid_t = int(sid_all[t1])
                seas_o = _season_name(sid_o)
                seas_t = _season_name(sid_t)

                pc_true = PCsK_all[t1].astype(np.float32)
                if not np.isfinite(pc_true).all():
                    continue
                pc_ens = pcs_paths[oi, :, h - 1, :].astype(np.float32)
                good = np.isfinite(pc_ens).all(axis=1)
                if good.sum() < 2:
                    continue
                pc_ens = pc_ens[good]

                cov_k, pit_k = _pc_coverage_and_pit(pc_ens, pc_true, levels=pc_levels)
                for lev, arr in cov_k.items():
                    for kk in range(K):
                        pc_cov_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t, pc=int(kk + 1), level=str(lev), covered=float(arr[kk]), state="pc"))
                for kk in range(K):
                    pc_pit_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t, pc=int(kk + 1), pit=float(pit_k[kk]), state="pc"))
                pc_mean = pc_ens.mean(axis=0)
                pc_rmse = float(np.sqrt(np.mean((pc_mean - pc_true) ** 2)))
                pc_energy = float(energy_score_subset(pc_ens.astype(np.float32), pc_true.astype(np.float32)))
                pc_skill_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t, pc_rmse=pc_rmse, pc_energy=pc_energy, state="pc"))

                if eps_paths is not None:
                    eps_true = eps_all[t1].astype(np.float32)
                    eps_ens = eps_paths[oi, good, h - 1, :].astype(np.float32)
                    cov_k, pit_k = _pc_coverage_and_pit(eps_ens, eps_true, levels=pc_levels)
                    for lev, arr in cov_k.items():
                        for kk in range(K):
                            eps_cov_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t, pc=int(kk + 1), level=str(lev), covered=float(arr[kk]), state="eps"))
                    for kk in range(K):
                        eps_pit_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t, pc=int(kk + 1), pit=float(pit_k[kk]), state="eps"))
                    eps_mean = eps_ens.mean(axis=0)
                    eps_rmse = float(np.sqrt(np.mean((eps_mean - eps_true) ** 2)))
                    eps_energy = float(energy_score_subset(eps_ens.astype(np.float32), eps_true.astype(np.float32)))
                    eps_skill_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t, eps_rmse=eps_rmse, eps_energy=eps_energy, state="eps"))

                if (zw_paths is not None) and (true_zw_all is not None):
                    zw_true = true_zw_all[t1].astype(np.float32)
                    zw_ens = zw_paths[oi, good, h - 1, :].astype(np.float32)
                    cov_k, pit_k = _pc_coverage_and_pit(zw_ens, zw_true, levels=pc_levels)
                    for lev, arr in cov_k.items():
                        for kk in range(K):
                            zw_cov_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t, pc=int(kk + 1), level=str(lev), covered=float(arr[kk]), state="zw"))
                    for kk in range(K):
                        zw_pit_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t, pc=int(kk + 1), pit=float(pit_k[kk]), state="zw"))
                    zw_mean = zw_ens.mean(axis=0)
                    zw_rmse = float(np.sqrt(np.mean((zw_mean - zw_true) ** 2)))
                    zw_energy = float(energy_score_subset(zw_ens.astype(np.float32), zw_true.astype(np.float32)))
                    zw_skill_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t, zw_rmse=zw_rmse, zw_energy=zw_energy, state="zw"))

                cov_acc = {f"cov_{int(100 * l)}": 0.0 for l in cover_levels}
                denom = 0.0
                mse_ens_num = 0.0
                mse_pers_den = 0.0

                do_ext = bool(extremes_enable) and (thr_by_q is not None)
                if do_ext:
                    max_true = -np.inf
                    min_true = np.inf
                    max_ens = np.full((pc_ens.shape[0],), -np.inf, dtype=np.float32)
                    min_ens = np.full((pc_ens.shape[0],), np.inf, dtype=np.float32)
                    warm_true = {float(q): 0.0 for q in extreme_qs}
                    warm_ens = {float(q): np.zeros((pc_ens.shape[0],), dtype=np.float32) for q in extreme_qs}

                for ch in chunks:
                    Vch = VtK[:, ch]
                    much = mu_tr[ch]
                    y_true_ch = much + pc_true @ Vch
                    y0_ch = much + pc0 @ Vch
                    ens_ch = much[None, :] + pc_ens @ Vch
                    if obs_noise_enable and obs_noise_scale > 0.0:
                        rng_obs = np.random.default_rng(int(seed) + 1000003 * int(oi) + 1009 * int(h) + 37 * (abs(hash(str(model_name))) % 10007) + int(ch[0]))
                        ens_ch = ens_ch + (obs_noise_scale * resid_sd[ch])[None, :] * rng_obs.standard_normal(size=ens_ch.shape).astype(np.float32)

                    cov = coverage_from_ensemble(ens_ch, y_true_ch, levels=cover_levels)
                    w = float(len(ch))
                    for kcov in cov_acc.keys():
                        cov_acc[kcov] += float(cov.get(kcov, np.nan)) * w
                    denom += w
                    err_ens = ens_ch - y_true_ch[None, :]
                    mse_ens_num += float(np.mean(err_ens ** 2)) * w
                    err_p = y0_ch - y_true_ch
                    mse_pers_den += float(np.mean(err_p ** 2)) * w

                    if do_ext:
                        max_true = max(max_true, float(np.max(y_true_ch)))
                        min_true = min(min_true, float(np.min(y_true_ch)))
                        max_ens = np.maximum(max_ens, np.max(ens_ch, axis=1))
                        min_ens = np.minimum(min_ens, np.min(ens_ch, axis=1))
                        for q in extreme_qs:
                            thr = thr_by_q[float(q)][sid_t, ch]
                            warm_true[float(q)] += float(np.sum(y_true_ch > thr))
                            warm_ens[float(q)] += np.sum(ens_ch > thr[None, :], axis=1).astype(np.float32)

                cov_row = {k: (v / denom) if denom > 0 else np.nan for k, v in cov_acc.items()}
                pr = float(mse_ens_num / max(mse_pers_den, 1e-12))
                cov_list.append(cov_row)

                y_true_pix = mu_pix + pc_true @ V_pix
                ens_pix = mu_pix[None, :] + pc_ens @ V_pix
                if obs_noise_enable and obs_noise_scale > 0.0:
                    rng_obs_pix = np.random.default_rng(int(seed) + 2000003 * int(oi) + 2017 * int(h) + 41 * (abs(hash(str(model_name))) % 10007))
                    ens_pix = ens_pix + (obs_noise_scale * resid_sd[pix])[None, :] * rng_obs_pix.standard_normal(size=ens_pix.shape).astype(np.float32)
                e = float(energy_score_subset(ens_pix.astype(np.float32), y_true_pix.astype(np.float32)))
                v = float(variogram_score_subset(ens_pix.astype(np.float32), y_true_pix.astype(np.float32)))
                energy_list.append(e)
                vario_list.append(v)
                pers_list.append(pr)

                if do_ext:
                    max_crps = crps_ensemble_1d(max_ens, float(max_true))
                    min_crps = crps_ensemble_1d(min_ens, float(min_true))
                    warm_true_frac = {}
                    warm_mean_frac = {}
                    warm_crps = {}
                    for q in extreme_qs:
                        frac_true = float(warm_true[float(q)] / float(D))
                        frac_ens = warm_ens[float(q)] / float(D)
                        warm_true_frac[float(q)] = frac_true
                        warm_mean_frac[float(q)] = float(np.mean(frac_ens))
                        warm_crps[float(q)] = crps_ensemble_1d(frac_ens, frac_true)
                else:
                    max_crps = min_crps = np.nan
                    warm_true_frac = {float(q): np.nan for q in extreme_qs}
                    warm_mean_frac = {float(q): np.nan for q in extreme_qs}
                    warm_crps = {float(q): np.nan for q in extreme_qs}

                per_h_rows.append(dict(model=str(model_name), origin_t=int(t0), horizon=int(h), season_origin=seas_o, season_target=seas_t,
                                      **{k: float(cov_row.get(k, np.nan)) for k in cov_row.keys()}, energy=float(e), variogram=float(v), persistence_ratio=float(pr),
                                      max_crps=float(max_crps), min_crps=float(min_crps),
                                      warm95_true=float(warm_true_frac.get(0.95, np.nan)), warm95_mean=float(warm_mean_frac.get(0.95, np.nan)), warm95_crps=float(warm_crps.get(0.95, np.nan)),
                                      warm99_true=float(warm_true_frac.get(0.99, np.nan)), warm99_mean=float(warm_mean_frac.get(0.99, np.nan)), warm99_crps=float(warm_crps.get(0.99, np.nan))))

        cov_means = pd.DataFrame(cov_list).mean(axis=0).to_dict() if len(cov_list) else {f"cov_{int(100*l)}": np.nan for l in cover_levels}
        cover_rows.append({"model": str(model_name), **cov_means})

        energy = float(np.nanmean(energy_list)) if len(energy_list) else np.nan
        vario = float(np.nanmean(vario_list)) if len(vario_list) else np.nan
        pers = float(np.nanmean(pers_list)) if len(pers_list) else np.nan
        if str(model_name) == "M0":
            energy_M0, vario_M0, pers_M0 = energy, vario, pers
        trio_rows.append(dict(model=str(model_name), energy=energy, variogram=vario, persistence_ratio=pers,
                              energy_impr_vs_M0=(energy_M0 - energy) if energy_M0 is not None else np.nan,
                              variogram_impr_vs_M0=(vario_M0 - vario) if vario_M0 is not None else np.nan,
                              persistence_impr_vs_M0=(pers_M0 - pers) if pers_M0 is not None else np.nan))

    cover_df = pd.DataFrame(cover_rows).sort_values("model").reset_index(drop=True)
    trio_df = pd.DataFrame(trio_rows).sort_values("model").reset_index(drop=True)
    per_h_df = pd.DataFrame(per_h_rows)
    full_export = bool(getattr(cfg, "diagnostics_full_export", False))

    cover_df.to_csv(os.path.join(mc_dir, "coverage_table.csv"), index=False)
    trio_df.to_csv(os.path.join(mc_dir, "dependence_trio.csv"), index=False)
    if full_export:
        per_h_df.to_csv(os.path.join(mc_dir, "per_horizon_scores.csv"), index=False)

    if len(per_h_df) > 0:
        pair_df = _pairwise_metric_deltas(per_h_df, [m for m in ["energy", "variogram", "persistence_ratio", "max_crps", "min_crps", "warm95_crps", "warm99_crps"] if m in per_h_df.columns])
        if len(pair_df):
            pair_df.to_csv(os.path.join(mc_dir, "pairwise_model_deltas.csv"), index=False)
        summ = per_h_df.groupby(["model", "horizon"], as_index=False).mean(numeric_only=True)
        summ.to_csv(os.path.join(mc_dir, "per_horizon_summary.csv"), index=False)
        if "season_target" in per_h_df.columns:
            summ_seas = per_h_df.groupby(["model", "season_target", "horizon"], as_index=False).mean(numeric_only=True)
            summ_seas.to_csv(os.path.join(mc_dir, "per_horizon_summary_by_season.csv"), index=False)
        if bool(getattr(cfg, "make_plots", True)):
            try:
                for lev in (0.9, 0.95):
                    col = f"cov_{int(100 * lev)}"
                    if col in summ.columns:
                        _plot_metric_by_horizon(summ, col, os.path.join(mc_dir, f"coverage_{int(100*lev)}_vs_horizon.png"), ylabel=col)
                if "energy" in summ.columns:
                    _plot_metric_by_horizon(summ, "energy", os.path.join(mc_dir, "energy_vs_horizon.png"), ylabel="Energy score")
                if "variogram" in summ.columns:
                    _plot_metric_by_horizon(summ, "variogram", os.path.join(mc_dir, "variogram_vs_horizon.png"), ylabel="Variogram score")
                if "persistence_ratio" in summ.columns:
                    _plot_metric_by_horizon(summ, "persistence_ratio", os.path.join(mc_dir, "persistence_ratio_vs_horizon.png"), ylabel="MSE ratio vs persistence")
            except Exception as e:
                print(f"WARNING: plotting failed: {e}")

    # PC diagnostics
    if len(pc_persist_rows) > 0:
        pc_persist_df = pd.DataFrame(pc_persist_rows)
        if full_export:
            pc_persist_df.to_csv(os.path.join(mc_dir, "pc_persistence_curves.csv"), index=False)
        (pc_persist_df.groupby(["model", "horizon", "state"], as_index=False)[["abs_err_mean", "abs_err_member_avg", "rho_true", "rho_sim_mean", "rho_sim_member_avg"]].mean())\
            .to_csv(os.path.join(mc_dir, "pc_persistence_summary.csv"), index=False)
        (pc_persist_df.groupby(["model", "pc", "state"], as_index=False)[["abs_err_mean", "abs_err_member_avg"]].mean())\
            .to_csv(os.path.join(mc_dir, "pc_persistence_pc_summary.csv"), index=False)

    if len(pc_cov_rows) > 0:
        pc_cov_df = pd.DataFrame(pc_cov_rows)
        if full_export:
            pc_cov_df.to_csv(os.path.join(mc_dir, "pc_coverage_by_k.csv"), index=False)
        _summarize_binary_long(pc_cov_df, value_col="covered").to_csv(os.path.join(mc_dir, "pc_coverage_summary.csv"), index=False)
    if len(pc_pit_rows) > 0:
        pc_pit_df = pd.DataFrame(pc_pit_rows)
        if full_export:
            pc_pit_df.to_csv(os.path.join(mc_dir, "pc_pit_by_k.csv"), index=False)
        pc_pit_df.groupby(["model", "horizon", "state"], as_index=False)["pit"].agg(["mean", "std"]).reset_index().to_csv(os.path.join(mc_dir, "pc_pit_summary.csv"), index=False)
    if len(pc_skill_rows) > 0:
        pc_skill_df = pd.DataFrame(pc_skill_rows)
        if full_export:
            pc_skill_df.to_csv(os.path.join(mc_dir, "pc_skill_by_origin.csv"), index=False)
        _summarize_skill_long(pc_skill_df, ["pc_rmse", "pc_energy"]).to_csv(os.path.join(mc_dir, "pc_skill_summary.csv"), index=False)

    # eps diagnostics
    if len(eps_persist_rows) > 0:
        eps_persist_df = pd.DataFrame(eps_persist_rows)
        if full_export:
            eps_persist_df.to_csv(os.path.join(mc_dir, "eps_persistence_curves.csv"), index=False)
        (eps_persist_df.groupby(["model", "horizon", "state"], as_index=False)[["abs_err_mean", "abs_err_member_avg", "rho_true", "rho_sim_mean", "rho_sim_member_avg"]].mean())\
            .to_csv(os.path.join(mc_dir, "eps_persistence_summary.csv"), index=False)
    if len(eps_cov_rows) > 0:
        eps_cov_df = pd.DataFrame(eps_cov_rows)
        if full_export:
            eps_cov_df.to_csv(os.path.join(mc_dir, "eps_coverage_by_k.csv"), index=False)
        _summarize_binary_long(eps_cov_df, value_col="covered").to_csv(os.path.join(mc_dir, "eps_coverage_summary.csv"), index=False)
    if len(eps_pit_rows) > 0:
        eps_pit_df = pd.DataFrame(eps_pit_rows)
        if full_export:
            eps_pit_df.to_csv(os.path.join(mc_dir, "eps_pit_by_k.csv"), index=False)
        eps_pit_df.groupby(["model", "horizon", "state"], as_index=False)["pit"].agg(["mean", "std"]).reset_index().to_csv(os.path.join(mc_dir, "eps_pit_summary.csv"), index=False)
    if len(eps_skill_rows) > 0:
        eps_skill_df = pd.DataFrame(eps_skill_rows)
        if full_export:
            eps_skill_df.to_csv(os.path.join(mc_dir, "eps_skill_by_origin.csv"), index=False)
        _summarize_skill_long(eps_skill_df, ["eps_rmse", "eps_energy"]).to_csv(os.path.join(mc_dir, "eps_skill_summary.csv"), index=False)

    # innovation / whitened-shock predictive diagnostics
    if len(zw_cov_rows) > 0:
        zw_cov_df = pd.DataFrame(zw_cov_rows)
        if full_export:
            zw_cov_df.to_csv(os.path.join(mc_dir, "innovation_zw_coverage_by_k.csv"), index=False)
        _summarize_binary_long(zw_cov_df, value_col="covered").to_csv(os.path.join(mc_dir, "innovation_zw_coverage_summary.csv"), index=False)
    if len(zw_pit_rows) > 0:
        zw_pit_df = pd.DataFrame(zw_pit_rows)
        if full_export:
            zw_pit_df.to_csv(os.path.join(mc_dir, "innovation_zw_pit_by_k.csv"), index=False)
        zw_pit_df.groupby(["model", "horizon", "state"], as_index=False)["pit"].agg(["mean", "std"]).reset_index().to_csv(os.path.join(mc_dir, "innovation_zw_pit_summary.csv"), index=False)
    if len(zw_skill_rows) > 0:
        zw_skill_df = pd.DataFrame(zw_skill_rows)
        if full_export:
            zw_skill_df.to_csv(os.path.join(mc_dir, "innovation_zw_skill_by_origin.csv"), index=False)
        _summarize_skill_long(zw_skill_df, ["zw_rmse", "zw_energy"]).to_csv(os.path.join(mc_dir, "innovation_zw_skill_summary.csv"), index=False)

    meta = {
        "wg_episode_mode": True,
        "episode_length": int(W),
        "episode_stride": int(stride),
        "episode_jitter": int(jitter),
        "conditioning_length_L": int(L_need),
        "n_origins": int(len(sim["origins"])),
        "H_max": int(Hmax),
        "horizons": [int(h) for h in h_list],
        "D": int(D),
        "K": int(K),
        "pixel_subset_size": int(len(pix)),
        "coverage_chunk": int(chunk),
        "origin_index_min": int(min(sim["origins"])) if len(sim["origins"]) else None,
        "origin_index_max": int(max(sim["origins"])) if len(sim["origins"]) else None,
        "models_evaluated": list(sim["pcs_paths"].keys()),
        "base_models_requested": list(_base_models_from_cfg(cfg)),
        "hybrid_enabled": bool(getattr(cfg, "hybrid_enable", False)),
        "clim_enabled": bool(getattr(cfg, "clim_enable", False)),
        "use_torch_sim": bool(getattr(cfg, "use_torch_sim", True)),
        "shock_dist": str(getattr(cfg, "shock_dist", "gaussian")),
        "primary_latent_outputs": [
            "eps_coverage_summary.csv", "eps_pit_summary.csv", "eps_skill_summary.csv",
            "eps_persistence_summary.csv", "innovation_whiteness_test_by_model.csv",
            "innovation_tail_test_by_model.csv", "innovation_zw_skill_summary.csv",
        ],
    }
    with open(os.path.join(mc_dir, "eval_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return cover_df, trio_df, per_h_df

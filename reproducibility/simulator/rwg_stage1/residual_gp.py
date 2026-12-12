"""Residual grid model: simple stationary Matérn GP with seasonal scale.

This module is intentionally lightweight and deterministic.

Design goal (paper-facing):
  - model the *post-EOF* residual field R_t(s) = Y_t(s) - mu(s) - sum_{k<=K} PC_{t,k} v_k(s)
  - separate marginal pixel scale (sd map) from spatial correlation
  - fit a stationary isotropic Matérn correlation with season-specific lengthscale ell_s
  - fit a smooth seasonal scale factor a(doy) (shared across space) via harmonics on log RMS

Sampling is done via FFT spectral synthesis on a periodic grid (standard approximation).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from rwg_stage1.core import season_id_from_doy


@dataclass
class ResidualGPParams:
    H: int
    W: int
    nu: float                # Matérn smoothness
    ell_by_season: np.ndarray  # (4,)
    sigma_pix_map: np.ndarray  # (D,) pixelwise sd from TRAIN residuals
    # seasonal scale a(doy) on top of pixel sd map: scale(doy) = exp(b0 + sum b_h sin/cos)
    sigma_doy_coef: np.ndarray  # (1 + 2*n_harm,)
    n_harm: int

    def sigma_from_doy(self, doy: np.ndarray) -> np.ndarray:
        doy = np.asarray(doy, dtype=np.float64).reshape(-1)
        Hm = _harmonics(doy, self.n_harm)
        X = np.concatenate([np.ones((doy.shape[0], 1)), Hm], axis=1)
        return np.exp(X @ self.sigma_doy_coef).astype(np.float64)


def _harmonics(doy: np.ndarray, n_harm: int) -> np.ndarray:
    """Return [sin,cos] harmonics up to n_harm for doy in [1,366]."""
    doy = np.asarray(doy, dtype=np.float64).reshape(-1)
    t = 2.0 * math.pi * doy / 366.0
    cols = []
    for k in range(1, int(n_harm) + 1):
        cols.append(np.sin(k * t))
        cols.append(np.cos(k * t))
    if len(cols) == 0:
        return np.zeros((doy.shape[0], 0), dtype=np.float64)
    return np.stack(cols, axis=1).astype(np.float64)


def _estimate_adjacent_corr(z_fields: np.ndarray) -> float:
    """Estimate mean adjacent correlation on standardized fields.

    z_fields: (N,H,W) standardized to mean 0, var 1 per field.
    """
    z = np.asarray(z_fields, dtype=np.float64)
    if z.ndim != 3:
        raise ValueError(f"z_fields must be (N,H,W); got {z.shape}")
    # horizontal + vertical neighbor products
    hx = z[:, :, :-1] * z[:, :, 1:]
    hy = z[:, :-1, :] * z[:, 1:, :]
    c = 0.5 * (np.mean(hx) + np.mean(hy))
    if not np.isfinite(c):
        return 0.0
    return float(np.clip(c, -0.99, 0.99))


def _corr_to_ell(c: float, nu: float, kernel: str = "matern") -> float:
    """Implied ell from adjacent correlation at distance 1.

    For nu=1/2 and nu=3/2 we use closed forms.
    For other nu we use a small Newton solve on the Matérn correlation.
    """
    c = float(np.clip(c, 1e-6, 0.999999))
    nu = float(nu)
    if abs(nu - 0.5) < 1e-8:
        # corr(d)=exp(-d/ell)
        return float(1.0 / max(-math.log(c), 1e-9))
    if abs(nu - 1.5) < 1e-8:
        # corr(d)=(1+a)exp(-a), a=sqrt(3)d/ell
        a = max(1e-3, -math.log(c))
        for _ in range(60):
            f = (1.0 + a) * math.exp(-a) - c
            fp = -a * math.exp(-a)
            if abs(fp) < 1e-12:
                break
            a2 = a - f / fp
            a2 = max(a2, 1e-6)
            if abs(a2 - a) < 1e-12:
                a = a2
                break
            a = a2
        return float(math.sqrt(3.0) / max(a, 1e-9))

    # generic Matérn: corr(d)= 2^{1-nu}/Gamma(nu) (sqrt(2nu)d/ell)^nu K_nu(sqrt(2nu)d/ell)
    # We avoid scipy.special by using a simple monotone solve on a surrogate:
    # approximate corr(d) ≈ exp(-(d/ell) * sqrt(2nu)) for moderate nu.
    # This keeps ell in the right ballpark and is adequate for a residual add-on.
    return float(1.0 / max(-math.log(c) / math.sqrt(max(2.0 * nu, 1e-6)), 1e-9))


def fit_residual_gp_train(
    Y: np.ndarray,
    mu_tr: np.ndarray,
    VtK: np.ndarray,
    PCsK_all: np.ndarray,
    train_idx: np.ndarray,
    doy_all: np.ndarray,
    H: int,
    W: int,
    out_dir: str,
    *,
    nu: float = 1.5,
    nu_grid: Iterable[float] = (0.5, 1.5, 2.5),
    estimate_nu: bool = False,
    n_harm_sigma: int = 2,
    max_days_per_season: int = 300,
    seed: int = 0,
) -> ResidualGPParams:
    """Fit residual grid GP parameters on TRAIN.

    Writes the following to out_dir:
      - resid_sd.npy
      - resid_gp_params.json
      - resid_variogram_by_season.csv
      - resid_sigma_doy_fit.csv
    """
    os.makedirs(out_dir, exist_ok=True)

    Y = np.asarray(Y, dtype=np.float64)
    mu_tr = np.asarray(mu_tr, dtype=np.float64).reshape(-1)
    VtK = np.asarray(VtK, dtype=np.float64)
    PCsK_all = np.asarray(PCsK_all, dtype=np.float64)
    train_idx = np.asarray(train_idx, dtype=int)
    doy_all = np.asarray(doy_all, dtype=np.float64)

    D = int(H * W)
    if mu_tr.shape[0] != D:
        raise ValueError(f"mu_tr length {mu_tr.shape[0]} != D {D}")
    if Y.shape[1] != D:
        raise ValueError(f"Y has D={Y.shape[1]} but expected {D}")
    if VtK.shape[1] != D:
        raise ValueError("VtK second dim must be D")
    if PCsK_all.shape[0] != Y.shape[0] or PCsK_all.shape[1] != VtK.shape[0]:
        raise ValueError("PCsK_all must be (T,K) with K=VtK.shape[0]")

    # residuals on TRAIN
    Ytr = Y[train_idx]
    PCtr = PCsK_all[train_idx]
    R = Ytr - (mu_tr[None, :] + PCtr @ VtK)  # (N,D)

    # pixelwise sd map
    sd_pix = np.std(R, axis=0).astype(np.float32)
    sd_pix = np.nan_to_num(sd_pix, nan=0.0, posinf=0.0, neginf=0.0)
    np.save(os.path.join(out_dir, "resid_sd.npy"), sd_pix)

    # standardized residual fields for correlation fitting
    sdsafe = np.maximum(sd_pix.astype(np.float64), 1e-8)
    Rz = (R / sdsafe[None, :]).reshape(R.shape[0], H, W)

    # seasonal ids (TRAIN)
    sid = season_id_from_doy(doy_all[train_idx]).astype(int)
    rng = np.random.default_rng(int(seed) + 20260214)

    # optional nu selection via crude variogram matching
    nu_use = float(nu)
    if bool(estimate_nu):
        nu_best, obj_best = None, float("inf")
        for nu_cand in nu_grid:
            ell_tmp = []
            obj = 0.0
            for s in range(4):
                idx_s = np.where(sid == s)[0]
                if idx_s.size == 0:
                    ell_tmp.append(np.nan)
                    continue
                take = idx_s if idx_s.size <= max_days_per_season else rng.choice(idx_s, size=max_days_per_season, replace=False)
                Zs = Rz[take]
                # standardize each field (robust)
                Zs = Zs - Zs.mean(axis=(1, 2), keepdims=True)
                Zs = Zs / (Zs.std(axis=(1, 2), keepdims=True) + 1e-9)
                c = _estimate_adjacent_corr(Zs)
                ell = _corr_to_ell(c, float(nu_cand))
                ell_tmp.append(ell)
                # crude penalty: prefer moderate ell (avoid degenerate extremes)
                obj += float((math.log(max(ell, 1e-6)) - math.log(2.5)) ** 2)
            if obj < obj_best:
                obj_best = obj
                nu_best = float(nu_cand)
        if nu_best is not None:
            nu_use = float(nu_best)

    # fit ell by season using adjacent correlation
    ell_by_season = np.zeros((4,), dtype=np.float32)
    corr_by_season = np.zeros((4,), dtype=np.float32)
    for s in range(4):
        idx_s = np.where(sid == s)[0]
        if idx_s.size == 0:
            corr_by_season[s] = 0.0
            ell_by_season[s] = float("nan")
            continue
        take = idx_s if idx_s.size <= max_days_per_season else rng.choice(idx_s, size=max_days_per_season, replace=False)
        Zs = Rz[take]
        Zs = Zs - Zs.mean(axis=(1, 2), keepdims=True)
        Zs = Zs / (Zs.std(axis=(1, 2), keepdims=True) + 1e-9)
        c = _estimate_adjacent_corr(Zs)
        corr_by_season[s] = float(c)
        ell_by_season[s] = float(_corr_to_ell(c, nu_use))

    # fit seasonal scale a(doy) on log RMS of standardized residuals
    # RMS_t = sqrt(mean_{s} (R_t(s)/sd_pix(s))^2). Then a(doy) scales this.
    Zflat = R.reshape(R.shape[0], D) / sdsafe[None, :]
    rms = np.sqrt(np.mean(Zflat * Zflat, axis=1) + 1e-12)
    log_rms = np.log(np.maximum(rms, 1e-12))
    doy_tr = doy_all[train_idx]
    Hm = _harmonics(doy_tr, int(n_harm_sigma))
    X = np.concatenate([np.ones((len(doy_tr), 1)), Hm], axis=1)
    coef, *_ = np.linalg.lstsq(X, log_rms, rcond=None)
    coef = coef.astype(np.float64)

    # save sigma(doy) fit
    sigma_hat = np.exp(X @ coef)
    df_sig = pd.DataFrame({"doy": doy_tr.astype(int), "rms_std_resid": rms, "sigma_hat": sigma_hat})
    df_sig.to_csv(os.path.join(out_dir, "resid_sigma_doy_fit.csv"), index=False)

    # simple variogram diagnostics on standardized residuals
    lags = np.array([1, 2, 3, 4, 6, 8, 10], dtype=int)
    rows = []
    for s in range(4):
        idx_s = np.where(sid == s)[0]
        if idx_s.size == 0:
            continue
        take = idx_s if idx_s.size <= min(max_days_per_season, 150) else rng.choice(idx_s, size=min(max_days_per_season, 150), replace=False)
        Zs = Rz[take]
        Zs = Zs - Zs.mean(axis=(1, 2), keepdims=True)
        Zs = Zs / (Zs.std(axis=(1, 2), keepdims=True) + 1e-9)
        for hlag in lags:
            dx = Zs[:, :, :-hlag] - Zs[:, :, hlag:]
            dy = Zs[:, :-hlag, :] - Zs[:, hlag:, :]
            gamma = 0.5 * float(np.mean(dx * dx) + np.mean(dy * dy))
            rows.append({"season": int(s), "lag": int(hlag), "gamma": float(gamma)})
    if len(rows) > 0:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "resid_variogram_by_season.csv"), index=False)

    params = {
        "model": "matern_gp_fft",
        "nu": float(nu_use),
        "ell_by_season": [float(x) for x in ell_by_season],
        "corr_adjacent_by_season": [float(x) for x in corr_by_season],
        "sigma_doy_n_harm": int(n_harm_sigma),
        "sigma_doy_coef": [float(x) for x in coef],
        "max_days_per_season": int(max_days_per_season),
    }
    with open(os.path.join(out_dir, "resid_gp_params.json"), "w") as f:
        json.dump(params, f, indent=2)

    return ResidualGPParams(
        H=int(H),
        W=int(W),
        nu=float(nu_use),
        ell_by_season=ell_by_season.astype(np.float32),
        sigma_pix_map=sd_pix.astype(np.float32),
        sigma_doy_coef=coef.astype(np.float64),
        n_harm=int(n_harm_sigma),
    )


def sample_matern_fft(
    n_mc: int,
    H: int,
    W: int,
    *,
    ell: float,
    nu: float = 1.5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Sample zero-mean unit-variance Matérn fields on an HxW periodic grid.

    Returns:
        fields: (n_mc, H, W) float32
    """
    rng = np.random.default_rng() if rng is None else rng
    ell = float(max(ell, 1e-6))
    nu = float(max(nu, 0.1))

    fy = np.fft.fftfreq(H) * 2.0 * math.pi
    fx = np.fft.fftfreq(W) * 2.0 * math.pi
    wy, wx = np.meshgrid(fy, fx, indexing="ij")
    w2 = (wx * wx + wy * wy).astype(np.float64)

    # Matérn spectral density (up to constant): (kappa^2 + ||w||^2)^-(nu + d/2), d=2
    kappa2 = (2.0 * nu) / (ell * ell)
    S = (kappa2 + w2) ** (-(nu + 1.0))
    S[0, 0] = 0.0
    S = S.astype(np.float64)

    out = np.empty((int(n_mc), int(H), int(W)), dtype=np.float32)
    for m in range(int(n_mc)):
        a = rng.normal(size=(H, W))
        b = rng.normal(size=(H, W))
        Z = (a + 1j * b).astype(np.complex128)
        F = Z * np.sqrt(S)
        x = np.fft.ifft2(F).real
        sd = float(np.std(x) + 1e-8)
        out[m] = (x / sd).astype(np.float32)
    return out

# rwg_stage1/simulation.py
"""
Fast Monte Carlo simulation in PC space.

Revised version:
- keeps the original field-facing PC simulation outputs
- additionally returns latent-path objects needed for model discrimination:
    * eps_paths : simulated standardized state paths
    * u_paths   : simulated innovations in eps-space
    * z_paths   : standardized but still correlated shocks
    * zw_paths  : whitened shocks

Supported dynamic models
------------------------
M1: constant full-covariance innovations estimated from training u_t
M2: EWMA heteroskedastic innovations with correlation Lcorr_ew and gamma_ew
M3: GRU volatility correction on top of an EWMA backbone, simulated free-running
    with model-specific correlation Lcorr_gru_m3 and gamma_gru_m3
"""

from __future__ import annotations

import math
import numpy as np
from rwg_stage1.core import (
    season_id_from_doy,
    doy_fourier_features,
    gru_init_state_from_history,
)


def _compute_conditioning_length(cfg, p: int, has_gru: bool) -> int:
    L = int(p)
    if has_gru:
        L = max(L, int(getattr(cfg, "gru_L", 0) or 0))
    return max(L, int(p))


def _as64(x):
    return np.asarray(x, dtype=np.float64)


def _circular_doy_distance(a: int, b: np.ndarray, period: int = 366) -> np.ndarray:
    b = np.asarray(b, dtype=int).reshape(-1)
    d = np.abs(int(a) - b)
    return np.minimum(d, period - d)


def _L_for_time(Lobj, doy_t: int = None, sid_t: int = None) -> np.ndarray:
    if isinstance(Lobj, dict):
        if bool(Lobj.get("seasonal", False)) or ("L_by_season" in Lobj):
            if sid_t is None:
                raise ValueError("sid_t required for seasonal correlation object.")
            return _as64(Lobj["L_by_season"][int(sid_t)])

        if bool(Lobj.get("smooth", False)) or ("L_by_knot" in Lobj):
            if doy_t is None:
                raise ValueError("doy_t required for smooth correlation object.")
            knots = np.asarray(Lobj["knots"], dtype=int).reshape(-1)
            dist = _circular_doy_distance(int(doy_t), knots)
            k = int(np.argmin(dist))
            return _as64(Lobj["L_by_knot"][k])

        if "L" in Lobj:
            return _as64(Lobj["L"])

        raise ValueError(f"Unrecognized L object dict keys: {list(Lobj.keys())}")

    return _as64(Lobj)


def _unpack_beta(beta: np.ndarray, p: int, q: int):
    beta = _as64(beta)
    K = beta.shape[1]
    c = beta[0]
    off = 1
    A = []
    for _ in range(p):
        A.append(beta[off:off + K, :])
        off += K
    A = np.stack(A, axis=0)  # (p,K,K)
    B = None
    if q > 0:
        B = beta[off:off + q, :]
    return c, A, B


# ---------------------------------------------------------------------
# Innovation helpers
# ---------------------------------------------------------------------

def _student_t_std_scale(df):
    df = np.asarray(df, dtype=np.float64)
    return np.sqrt(np.maximum(df / np.maximum(df - 2.0, 1e-8), 1e-8))


def _sample_whitened_numpy(K: int, shock_dist: str, t_df=None) -> np.ndarray:
    shock_dist = str(shock_dist).lower()
    if shock_dist == "gaussian" or t_df is None:
        return np.random.normal(size=K)

    if shock_dist == "studentt":
        df = np.asarray(t_df, dtype=np.float64)
        if df.ndim == 0 or df.size == 1:
            dff = float(df.reshape(-1)[0])
            x = np.random.standard_t(dff, size=K)
            return x / float(_student_t_std_scale(dff))
        df = df.reshape(-1)
        out = np.empty(K, dtype=np.float64)
        for k in range(K):
            dff = float(df[min(k, df.size - 1)])
            out[k] = np.random.standard_t(dff) / float(_student_t_std_scale(dff))
        return out

    if shock_dist == "tcopula":
        df = np.asarray(t_df, dtype=np.float64)
        if df.ndim > 0 and df.size > 1:
            dff = float(np.median(df))
        else:
            dff = float(df.reshape(-1)[0]) if df.size else 10.0
        g = np.random.normal(size=K)
        s = np.random.chisquare(dff)
        x = g * math.sqrt(dff / max(s, 1e-8))
        return x / float(_student_t_std_scale(dff))

    raise ValueError(f"Unsupported shock_dist={shock_dist}")


def _solve_lower_numpy(L: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.linalg.solve(np.asarray(L, dtype=np.float64), np.asarray(z, dtype=np.float64))


def _get_persistence_rho_numpy(cfg, K: int) -> np.ndarray:
    rho_vec = getattr(cfg, "persistence_blend_rho_vec", ())
    if rho_vec is not None:
        try:
            arr = np.asarray(rho_vec, dtype=np.float64).reshape(-1)
        except Exception:
            arr = np.asarray([], dtype=np.float64)
        if arr.size > 0:
            if arr.size == 1 and K > 1:
                arr = np.repeat(arr, K)
            elif arr.size < K:
                arr = np.pad(arr, (0, K - arr.size), mode="edge")
            elif arr.size > K:
                arr = arr[:K]
            return np.clip(arr, 0.0, 0.999)
    rho = float(np.clip(getattr(cfg, "persistence_blend_rho", 0.0), 0.0, 0.999))
    return np.full((K,), rho, dtype=np.float64)


def _apply_persistence_numpy(u_raw, prev_u_raw, cfg, model_name: str):
    if prev_u_raw is None:
        return u_raw
    if not bool(getattr(cfg, "persistence_blend_enable", False)):
        return u_raw
    allowed = {str(x) for x in getattr(cfg, "persistence_blend_models", ["M2", "M3"])}
    if str(model_name) not in allowed:
        return u_raw
    u_raw = np.asarray(u_raw, dtype=np.float64).reshape(-1)
    prev_u_raw = np.asarray(prev_u_raw, dtype=np.float64).reshape(-1)
    rho = _get_persistence_rho_numpy(cfg, u_raw.shape[0])
    if np.all(rho <= 0.0):
        return u_raw
    return rho * prev_u_raw + np.sqrt(np.maximum(1.0 - rho * rho, 1e-12)) * u_raw

def _short_horizon_inflate(cfg, model_name: str, lead: int) -> float:
    if not bool(getattr(cfg, "short_horizon_inflate_enable", False)):
        return 1.0

    allowed = {str(x) for x in getattr(cfg, "short_horizon_inflate_models", ["M3"])}
    if str(model_name) not in allowed:
        return 1.0

    if lead <= 1:
        return float(getattr(cfg, "short_horizon_inflate_h1", 1.0))
    if lead == 2:
        return float(getattr(cfg, "short_horizon_inflate_h2", 1.0))
    if lead == 3:
        return float(getattr(cfg, "short_horizon_inflate_h3", 1.0))

    return 1.0


def _innovation_sigma_floor(cfg, model_name: str, std_u: np.ndarray) -> np.ndarray:
    std_u = np.asarray(std_u, dtype=np.float64).reshape(-1)
    if not bool(getattr(cfg, "innovation_floor_enable", False)):
        return np.zeros_like(std_u)
    frac = float(getattr(cfg, f"innovation_floor_frac_{str(model_name).lower()}", 0.0))
    if frac <= 0:
        return np.zeros_like(std_u)
    return np.maximum(frac * np.maximum(std_u, 1e-12), float(getattr(cfg, "sigma_floor", 1e-6)))


# ---------------------------------------------------------------------
# GRU sigma helpers
# ---------------------------------------------------------------------

def _postprocess_gru_sigma_step(sig_raw, base_sigma, cfg):
    """Causal GRU sigma postprocess used during online simulation.

    In the revised M3 design, the GRU is preferably a bounded correction to the
    EWMA backbone. If gru_sigma_independent=False, the correction is ratio-clipped
    and blended in log-space around the causal EWMA sigma state.
    """
    sig_floor = float(getattr(cfg, "sigma_floor", 1e-6))
    sig_raw = np.maximum(_as64(sig_raw).reshape(-1), sig_floor)

    if bool(getattr(cfg, "gru_sigma_independent", False)):
        return sig_raw

    base_sigma = np.maximum(_as64(base_sigma).reshape(-1), sig_floor)
    ratio_clip = float(getattr(cfg, "gru_sigma_clip", 4.0))
    ratio_clip = max(ratio_clip, 1.0)
    ratio = np.clip(sig_raw / base_sigma, 1.0 / ratio_clip, ratio_clip)
    sig_clip = base_sigma * ratio

    lam = float(getattr(cfg, "gru_sigma_blend", 0.35))
    lam = float(np.clip(lam, 0.0, 1.0))
    out = np.exp((1.0 - lam) * np.log(base_sigma) + lam * np.log(np.maximum(sig_clip, sig_floor)))
    return out


def _forecast_mean_scale(fold_pack, cfg, origin, targets, K):
    """Evaluate deterministic terms from origin-available covariates only."""
    targets = np.asarray(targets, dtype=int)
    callback = fold_pack.get("forecast_mean_scale")
    X = fold_pack.get("X")
    has_covariates = X is not None and np.asarray(X).ndim == 2 and np.asarray(X).shape[1] > 0
    if callback is None:
        if has_covariates and bool(getattr(cfg, "strict_origin_covariates", True)):
            raise ValueError("Covariate forecasts require fold_pack['forecast_mean_scale'] "
                             "to reconstruct mean/scale using origin-frozen covariates")
        mean = np.asarray(fold_pack["mean_hat"])[targets]
        scale = np.asarray(fold_pack["scale_hat"])[targets]
    else:
        mean, scale = callback(int(origin), targets)
    mean, scale = np.asarray(mean, dtype=np.float64), np.asarray(scale, dtype=np.float64)
    expected = (len(targets), int(K))
    if mean.shape != expected or scale.shape != expected:
        raise ValueError(f"forecast_mean_scale must return arrays of shape {expected}")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Forecast mean/scale must be finite, and scale strictly positive")
    return mean, scale


def _sigma_cap(fold_pack, name, K):
    value = fold_pack.get(f"sigma_cap_{str(name).lower()}")
    if value is None:
        return np.full(int(K), np.inf, dtype=np.float64)
    cap = np.asarray(value, dtype=np.float64).reshape(-1)
    if cap.size == 1:
        cap = np.repeat(cap, int(K))
    if cap.shape != (int(K),) or np.any(np.isnan(cap)) or np.any(cap <= 0):
        raise ValueError(f"sigma_cap_{name} must be a positive length-K vector")
    return cap


# ---------------------------------------------------------------------
# Shared path store helper
# ---------------------------------------------------------------------

def _init_path_store(model_names, n_orig, n_mc, Hmax, K):
    shape = (n_orig, n_mc, Hmax, K)
    return {nm: np.zeros(shape, np.float32) for nm in model_names}


# ---------------------------------------------------------------------
# NumPy simulator
# ---------------------------------------------------------------------

def simulate_paths_models(
    fold_pack: dict,
    cfg,
    origins=None,
    model_names=None,
    Hmax_override=None,
    n_mc_override=None,
):
    """Reference NumPy simulator for the lean dynamic family M1..M3."""

    varx = fold_pack["varx"]
    eps_all = _as64(fold_pack["eps_all"])
    mean_hat = _as64(fold_pack["mean_hat"])
    scale_hat = _as64(fold_pack["scale_hat"])
    X = fold_pack.get("X", None)
    X = None if X is None else _as64(X)

    u_all = _as64(fold_pack["u_all"])
    sig_ew_all = _as64(fold_pack.get("sig_ew_state_all", fold_pack["sig_ew_all"]))
    gamma_ew = _as64(fold_pack["gamma_ew"]).reshape(-1)
    Lcorr_ew = fold_pack["Lcorr_ew"]

    gamma_gru = fold_pack.get("gamma_gru", None)
    gamma_gru_m3 = fold_pack.get("gamma_gru_m3", gamma_gru)
    gamma_m1 = _as64(fold_pack.get("gamma_m1", np.ones((eps_all.shape[1],), dtype=np.float32))).reshape(-1)
    Lcorr_gru_m3 = fold_pack.get("Lcorr_gru_m3", fold_pack.get("Lcorr_gru", None))

    train_idx = np.asarray(fold_pack["train_idx"], dtype=int)
    test_idx = np.asarray(fold_pack["test_idx"], dtype=int)

    T, K = eps_all.shape
    p = int(varx["p"])
    Hmax = int(Hmax_override) if Hmax_override is not None else int(getattr(cfg, "H_max", 30))
    n_mc = int(n_mc_override) if n_mc_override is not None else int(getattr(cfg, "n_mc", 20))

    doy = fold_pack.get("doy", None)
    if doy is None:
        doy = np.ones((T,), dtype=int)
    sid_all = season_id_from_doy(np.asarray(doy, dtype=int)).astype(int)

    if model_names is None:
        model_names = ["M1", "M2", "M3"]
    model_names = [str(m) for m in model_names]
    for m in model_names:
        if m not in ("M1", "M2", "M3"):
            raise ValueError(f"Unsupported model in simulation.py: {m}")

    gru_obj = fold_pack.get("gru", None)
    has_gru = bool(("M3" in model_names) and (gru_obj is not None) and
                   (gamma_gru_m3 is not None) and (Lcorr_gru_m3 is not None))
    if "M3" in model_names and not has_gru:
        if bool(getattr(cfg, "fail_on_m3_fallback", True)):
            raise ValueError("M3 requires a successfully trained GRU and its fitted calibration/correlation")
        import warnings
        warnings.warn("M3 is using the explicitly permitted legacy M2 fallback", RuntimeWarning)
    L_need = _compute_conditioning_length(cfg, p=p, has_gru=has_gru)

    if origins is None:
        origins = [int(t) for t in test_idx if (t >= L_need) and (t + Hmax < T)]
    else:
        origins = [int(t) for t in origins]

    bad_origins = [int(t) for t in origins if (t < max(0, p - 1)) or (t + Hmax >= T)]
    if bad_origins:
        raise ValueError(
            f"Invalid forecast origins for lead alignment: first bad origin={bad_origins[0]}, "
            f"p={p}, Hmax={Hmax}, T={T}; required t0>=p-1 and t0+Hmax<T."
        )

    if has_gru and any(t + 1 < int(getattr(cfg, "gru_L", 0)) for t in origins):
        raise ValueError("M3 origin does not contain a complete GRU history through the origin")
    n_orig = len(origins)
    if n_orig == 0:
        return {
            "origins": [],
            "pcs_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
            "eps_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
            "u_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
            "z_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
            "zw_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
        }

    seasonal = bool(varx.get("seasonal", False)) and ("beta_by_season" in varx)
    exog_mode = str(varx.get("exog_mode", "t-1"))
    q = 0 if X is None else int(X.shape[1])

    if seasonal:
        c_by_s, A_by_s, B_by_s = [], [], []
        for s in range(4):
            c, A, B = _unpack_beta(np.asarray(varx["beta_by_season"][s]), p=p, q=q)
            c_by_s.append(c)
            A_by_s.append(A)
            B_by_s.append(B)
        c_by_s = np.stack(c_by_s, axis=0)
        A_by_s = np.stack(A_by_s, axis=0)
    else:
        c0, A0, B0 = _unpack_beta(np.asarray(varx["beta"]), p=p, q=q)

    Utr = u_all[train_idx]
    chol_u = np.asarray(
        fold_pack.get("u_train_chol", np.linalg.cholesky(np.cov(Utr.T) + 1e-6 * np.eye(K))),
        dtype=np.float64,
    )
    std_u = np.asarray(fold_pack.get("u_train_std", np.std(Utr, axis=0) + 1e-10), dtype=np.float64).reshape(-1)
    Lcorr_m1 = np.diag(1.0 / np.maximum(std_u, 1e-12)) @ chol_u
    sigma_floor_m1 = _innovation_sigma_floor(cfg, "m1", std_u)
    sigma_floor_m2 = _innovation_sigma_floor(cfg, "m2", std_u)
    sigma_floor_m3 = _innovation_sigma_floor(cfg, "m3", std_u)
    cap_m2 = _sigma_cap(fold_pack, "m2", K)
    cap_m3 = _sigma_cap(fold_pack, "m3", K)
    if np.any(cap_m2 < sigma_floor_m2) or np.any(cap_m3 < sigma_floor_m3):
        raise ValueError("Innovation sigma cap cannot be below its scale floor")
    # Floor marginal standard deviations while retaining the fitted correlation.
    m1_factor = np.maximum(std_u, sigma_floor_m1) / np.maximum(std_u, 1e-12)
    chol_u = m1_factor[:, None] * chol_u

    scale_diagnostics = np.zeros((Hmax, 6), dtype=np.int64)
    pcs_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)
    eps_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)
    u_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)
    z_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)
    zw_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)

    ew_lam = float(getattr(cfg, "ewma_lambda", 0.90))
    sig_floor = float(getattr(cfg, "sigma_floor", 1e-6))
    gamma_gru_m3 = None if gamma_gru_m3 is None else _as64(gamma_gru_m3).reshape(-1)
    shock_dist = str(getattr(cfg, "shock_dist", "gaussian")).lower()
    t_df = fold_pack.get("t_df", None)

    for oi, t0 in enumerate(origins):
        mean_forecast, scale_forecast = _forecast_mean_scale(
            fold_pack, cfg, t0, np.arange(t0 + 1, t0 + Hmax + 1), K)
        # Storage slot h=0 corresponds to lead 1, i.e. target time t0+1.
        # Therefore the VAR history at the origin must include eps[t0].
        eps_hist0 = np.stack([eps_all[t0 - i] for i in range(0, p)], axis=0)

        # EWMA sigma[t] is the causal pre-innovation scale for u_t and is
        # computed from innovations through t-1.  At forecast origin t0, u[t0]
        # is observed, so the first forecast day t0+1 should use sig_ew_all[t0+1].
        first_target = int(t0) + 1
        sig2_state = np.minimum(np.maximum(sig_ew_all[first_target], sig_floor), cap_m2) ** 2

        for mci in range(n_mc):
            eps_hist = {nm: eps_hist0.copy() for nm in model_names}
            sig2_m2 = sig2_state.copy()
            sig2_m3 = sig2_state.copy()
            prev_raw = {nm: None for nm in model_names}

            h_gru = None
            if has_gru:
                Lw = int(getattr(cfg, "gru_L", 0) or 0)
                # The hidden state used for the first forecast day must
                # summarize observed innovations through the origin t0.
                if (t0 + 1) >= Lw and Lw > 0:
                    start = int(t0) - int(Lw) + 1
                    if start >= 0:
                        h_gru = gru_init_state_from_history(
                            gru_obj,
                            u_hist=u_all[start:int(t0) + 1],
                            doy_hist=np.asarray(doy[start:int(t0) + 1], dtype=np.float32),
                            device=str(getattr(cfg, "torch_sim_device", getattr(cfg, "torch_device", "cpu"))),
                        )

            for h in range(Hmax):
                # Slot h stores lead h+1, whose target index is t0+h+1.
                t = int(t0) + int(h) + 1
                sid = int(sid_all[t])

                eps_mean = {}
                for nm in model_names:
                    if seasonal:
                        c = c_by_s[sid]
                        A = A_by_s[sid]
                        mu = c.copy()
                        for i in range(p):
                            mu += eps_hist[nm][i] @ A[i]
                        if (X is not None) and (B_by_s[sid] is not None):
                            xt = X[t0]
                            mu += xt @ B_by_s[sid]
                    else:
                        mu = c0.copy()
                        for i in range(p):
                            mu += eps_hist[nm][i] @ A0[i]
                        if (X is not None) and (B0 is not None):
                            xt = X[t0]
                            mu += xt @ B0
                    eps_mean[nm] = mu

                if "M1" in model_names:
                    zw1 = _sample_whitened_numpy(K, shock_dist, t_df=t_df)
                    u1_raw = zw1 @ chol_u.T
                    z1 = u1_raw / np.maximum(np.maximum(std_u, sigma_floor_m1), 1e-12)
                    zw1 = _solve_lower_numpy(Lcorr_m1, z1)
                    u1 = gamma_m1 * u1_raw

                if "M2" in model_names:
                    zw2 = _sample_whitened_numpy(K, shock_dist, t_df=t_df)
                    L_ew = _L_for_time(Lcorr_ew, doy_t=int(doy[t]), sid_t=sid)
                    z2 = L_ew @ zw2
                    sig2 = np.minimum(np.maximum(np.sqrt(sig2_m2), sigma_floor_m2), cap_m2)
                    lead = h + 1
                    u2_raw = sig2 * z2
                    u2_raw = _apply_persistence_numpy(u2_raw, prev_raw["M2"], cfg, "M2")
                    u2_raw = _short_horizon_inflate(cfg, "M2", lead) * u2_raw
                    prev_raw["M2"] = u2_raw.copy()
                    u2 = gamma_ew * u2_raw
                    z2 = u2_raw / np.maximum(sig2, 1e-12)
                    zw2 = _solve_lower_numpy(L_ew, z2)
                    sig2_m2 = ew_lam * sig2_m2 + (1.0 - ew_lam) * (u2 * u2)
                    sig2_m2 = np.minimum(np.maximum(sig2_m2, sig_floor ** 2), cap_m2 ** 2)

                if "M3" in model_names:
                    if has_gru and (h_gru is not None):
                        import torch
                        last = h_gru[-1]
                        log_head = gru_obj.head(last)
                        scale_diagnostics[h, 0] += K
                        scale_diagnostics[h, 1] += int(((log_head <= -8) | (log_head >= 8)).sum().item())
                        log_sigma = torch.clamp(log_head, min=-8.0, max=8.0)
                        sigma_scaled = torch.exp(log_sigma).detach().cpu().numpy().reshape(-1).astype(np.float64)
                        sc = gru_obj._train_scale.detach().cpu().numpy().reshape(-1).astype(np.float64)
                        sig3_raw = sigma_scaled * sc
                        sig3_base = np.maximum(np.sqrt(sig2_m3), sigma_floor_m2)
                        sig3 = np.minimum(np.maximum(_postprocess_gru_sigma_step(sig3_raw, sig3_base, cfg), sigma_floor_m3), cap_m3)
                        if not bool(getattr(cfg, 'gru_sigma_independent', False)):
                            r = sig3_raw / np.maximum(sig3_base, sig_floor)
                            rc = max(float(getattr(cfg, 'gru_sigma_clip', 4.)), 1.)
                            scale_diagnostics[h, 4] += int(np.sum(r <= 1./rc))
                            scale_diagnostics[h, 5] += int(np.sum(r >= rc))
                        scale_diagnostics[h, 2] += int(np.sum(sig3 <= sigma_floor_m3))
                        scale_diagnostics[h, 3] += int(np.sum(sig3 >= cap_m3))
                        zw3 = _sample_whitened_numpy(K, shock_dist, t_df=t_df)
                        L_gr3 = _L_for_time(Lcorr_gru_m3, doy_t=int(doy[t]), sid_t=sid)
                        z3 = L_gr3 @ zw3
                        lead = h + 1
                        u3_raw = sig3 * z3 * float(getattr(cfg, "sigma_inflate_m3", 1.0))
                        u3_raw = _apply_persistence_numpy(u3_raw, prev_raw["M3"], cfg, "M3")
                        u3_raw = _short_horizon_inflate(cfg, "M3", lead) * u3_raw
                        prev_raw["M3"] = u3_raw.copy()
                        u3 = u3_raw * gamma_gru_m3
                        z3 = u3_raw / np.maximum(sig3, 1e-12)
                        zw3 = _solve_lower_numpy(L_gr3, z3)
                        sig2_m3 = ew_lam * sig2_m3 + (1.0 - ew_lam) * (u3 * u3)
                        sig2_m3 = np.minimum(np.maximum(sig2_m3, sig_floor ** 2), cap_m2 ** 2)
                        # Advance with the actual residual, in the same units as training history.
                        scf = gru_obj._train_scale.detach().cpu().numpy().reshape(-1).astype(np.float32)
                        u_s = (u3.astype(np.float32).reshape(1, -1) / np.maximum(scf[None, :], 1e-6))
                        F_np = doy_fourier_features(np.array([float(doy[t])], np.float32), int(getattr(gru_obj, "_doy_n_harm", 0)))
                        x = np.concatenate([u_s, F_np], axis=1)[None, :, :]
                        x_t = torch.tensor(x, dtype=torch.float32, device=str(getattr(cfg, "torch_device", "cpu")))
                        _, h_gru = gru_obj.gru(x_t, h_gru)
                    else:
                        zw3 = zw2.copy() if "M2" in model_names else _sample_whitened_numpy(K, shock_dist, t_df=t_df)
                        z3 = z2.copy() if "M2" in model_names else zw3.copy()
                        u3 = u2.copy() if "M2" in model_names else np.zeros(K)

                mh = mean_forecast[h]
                sh = np.maximum(scale_forecast[h], float(getattr(cfg, "sigma_floor", 1e-4)))

                for nm in model_names:
                    if nm == "M1":
                        e = eps_mean[nm] + u1
                        uu, zz, zzw = u1, z1, zw1
                    elif nm == "M2":
                        e = eps_mean[nm] + u2
                        uu, zz, zzw = u2, z2, zw2
                    elif nm == "M3":
                        e = eps_mean[nm] + u3
                        uu, zz, zzw = u3, z3, zw3
                    else:
                        raise RuntimeError(f"Unexpected model {nm}")

                    pcs = mh + sh * e
                    pcs_paths[nm][oi, mci, h, :] = pcs.astype(np.float32)
                    eps_paths[nm][oi, mci, h, :] = e.astype(np.float32)
                    u_paths[nm][oi, mci, h, :] = uu.astype(np.float32)
                    z_paths[nm][oi, mci, h, :] = zz.astype(np.float32)
                    zw_paths[nm][oi, mci, h, :] = zzw.astype(np.float32)
                    eps_hist[nm] = np.concatenate([e[None, :], eps_hist[nm][:-1]], axis=0)

    return {
        'scale_diagnostics': scale_diagnostics,
        "origins": origins,
        "pcs_paths": pcs_paths,
        "eps_paths": eps_paths,
        "u_paths": u_paths,
        "z_paths": z_paths,
        "zw_paths": zw_paths,
    }


# ---------------------------------------------------------------------
# Torch simulator
# ---------------------------------------------------------------------

def simulate_paths_models_torch_mc_batched(
    fold_pack: dict,
    cfg,
    origins=None,
    model_names=None,
    Hmax_override=None,
    n_mc_override=None,
):
    """Fast torch simulator for the lean dynamic family M1..M3 (batches models × MC)."""

    import torch

    device = str(getattr(cfg, "torch_sim_device", getattr(cfg, "torch_device", "cpu")))
    dtype = torch.float32

    varx = fold_pack["varx"]
    eps_all = np.asarray(fold_pack["eps_all"], np.float32)
    mean_hat = np.asarray(fold_pack["mean_hat"], np.float32)
    scale_hat = np.asarray(fold_pack["scale_hat"], np.float32)
    X = fold_pack.get("X", None)
    X = None if X is None else np.asarray(X, np.float32)

    u_all = np.asarray(fold_pack["u_all"], np.float32)
    sig_ew_all = np.asarray(fold_pack.get("sig_ew_state_all", fold_pack["sig_ew_all"]), np.float32)
    gamma_ew = np.asarray(fold_pack["gamma_ew"], np.float32).reshape(-1)
    Lcorr_ew = fold_pack["Lcorr_ew"]

    gamma_gru = fold_pack.get("gamma_gru", None)
    gamma_gru_m3 = fold_pack.get("gamma_gru_m3", gamma_gru)
    gamma_m1 = _as64(fold_pack.get("gamma_m1", np.ones((eps_all.shape[1],), dtype=np.float32))).reshape(-1)
    Lcorr_gru_m3 = fold_pack.get("Lcorr_gru_m3", fold_pack.get("Lcorr_gru", None))

    train_idx = np.asarray(fold_pack["train_idx"], dtype=int)
    test_idx = np.asarray(fold_pack["test_idx"], dtype=int)

    T, K = eps_all.shape
    p = int(varx["p"])
    Hmax = int(Hmax_override) if Hmax_override is not None else int(getattr(cfg, "H_max", 30))
    n_mc = int(n_mc_override) if n_mc_override is not None else int(getattr(cfg, "n_mc", 20))

    doy = fold_pack.get("doy", None)
    if doy is None:
        doy = np.ones((T,), dtype=int)
    sid_all = season_id_from_doy(np.asarray(doy, dtype=int)).astype(int)

    if model_names is None:
        model_names = ["M1", "M2", "M3"]
    model_names = [str(m) for m in model_names]
    for m in model_names:
        if m not in ("M1", "M2", "M3"):
            raise ValueError(f"Unsupported model in simulation.py: {m}")

    gru_obj = fold_pack.get("gru", None)
    has_gru = bool(("M3" in model_names) and (gru_obj is not None) and
                   (gamma_gru_m3 is not None) and (Lcorr_gru_m3 is not None))
    if "M3" in model_names and not has_gru:
        if bool(getattr(cfg, "fail_on_m3_fallback", True)):
            raise ValueError("M3 requires a successfully trained GRU and its fitted calibration/correlation")
        import warnings
        warnings.warn("M3 is using the explicitly permitted legacy M2 fallback", RuntimeWarning)
    L_need = _compute_conditioning_length(cfg, p=p, has_gru=has_gru)

    if origins is None:
        origins = [int(t) for t in test_idx if (t >= L_need) and (t + Hmax < T)]
    else:
        origins = [int(t) for t in origins]

    bad_origins = [int(t) for t in origins if (t < max(0, p - 1)) or (t + Hmax >= T)]
    if bad_origins:
        raise ValueError(
            f"Invalid forecast origins for lead alignment: first bad origin={bad_origins[0]}, "
            f"p={p}, Hmax={Hmax}, T={T}; required t0>=p-1 and t0+Hmax<T."
        )

    if has_gru and any(t + 1 < int(getattr(cfg, "gru_L", 0)) for t in origins):
        raise ValueError("M3 origin does not contain a complete GRU history through the origin")
    n_orig = len(origins)
    if n_orig == 0:
        return {
            "origins": [],
            "pcs_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
            "eps_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
            "u_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
            "z_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
            "zw_paths": _init_path_store(model_names, 0, n_mc, Hmax, K),
        }

    seasonal = bool(varx.get("seasonal", False)) and ("beta_by_season" in varx)
    exog_mode = str(varx.get("exog_mode", "t-1"))
    q = 0 if X is None else int(X.shape[1])

    def unpack_beta_t(beta_np):
        beta = np.asarray(beta_np, np.float32)
        c = beta[0, :]
        off = 1
        A = []
        for _ in range(p):
            A.append(beta[off:off + K, :])
            off += K
        A = np.stack(A, axis=0)
        B = None
        if q > 0:
            B = beta[off:off + q, :]
        return c, A, B

    if seasonal:
        c_by_s, A_by_s, B_by_s = [], [], []
        for s in range(4):
            c, A, B = unpack_beta_t(varx["beta_by_season"][s])
            c_by_s.append(c)
            A_by_s.append(A)
            B_by_s.append(B)
        c_by_s = torch.tensor(np.stack(c_by_s, axis=0), device=device, dtype=dtype)
        A_by_s = torch.tensor(np.stack(A_by_s, axis=0), device=device, dtype=dtype)
    else:
        c0, A0, B0 = unpack_beta_t(varx["beta"])
        c0 = torch.tensor(c0, device=device, dtype=dtype)
        A0 = torch.tensor(A0, device=device, dtype=dtype)
        B0 = None if B0 is None else torch.tensor(B0, device=device, dtype=dtype)

    def L_lookup_t(Lobj):
        if isinstance(Lobj, dict) and ("L_by_season" in Lobj):
            season_arr = np.stack([np.asarray(Lobj["L_by_season"][s], np.float32) for s in range(4)], axis=0)
            out = np.stack([season_arr[int(season_id_from_doy(np.asarray([d], dtype=float))[0])] for d in range(1, 367)], axis=0)
        elif isinstance(Lobj, dict) and ("L_by_knot" in Lobj) and ("knots" in Lobj):
            knots = np.asarray(Lobj["knots"], dtype=int).reshape(-1)
            mats = np.stack([np.asarray(m, np.float32) for m in Lobj["L_by_knot"]], axis=0)
            out = []
            for d in range(1, 367):
                dist = np.abs(d - knots)
                dist = np.minimum(dist, 366 - dist)
                out.append(mats[int(np.argmin(dist))])
            out = np.stack(out, axis=0)
        elif isinstance(Lobj, dict) and ("L" in Lobj):
            base = np.asarray(Lobj["L"], np.float32)
            out = np.stack([base for _ in range(366)], axis=0)
        else:
            base = np.asarray(Lobj, np.float32)
            out = np.stack([base for _ in range(366)], axis=0)
        return torch.tensor(out, device=device, dtype=dtype)

    def _sample_whitened_torch(n_draws: int, K: int, shock_dist: str, t_df_val):
        shock_dist = str(shock_dist).lower()
        if shock_dist == "gaussian" or t_df_val is None:
            return torch.randn((n_draws, K), device=device, dtype=dtype)

        if shock_dist == "studentt":
            df_np = np.asarray(t_df_val, dtype=np.float32)
            if df_np.ndim == 0 or df_np.size == 1:
                df = torch.tensor(float(df_np.reshape(-1)[0]), device=device, dtype=dtype)
                dist = torch.distributions.StudentT(df)
                x = dist.sample((n_draws, K)).to(device=device, dtype=dtype)
                return x / torch.sqrt(torch.clamp(df / torch.clamp(df - 2.0, min=1e-6), min=1e-6))
            df = torch.tensor(df_np.reshape(-1), device=device, dtype=dtype)
            dist = torch.distributions.StudentT(df)
            x = dist.sample((n_draws,)).to(device=device, dtype=dtype)
            return x / torch.sqrt(torch.clamp(df / torch.clamp(df - 2.0, min=1e-6), min=1e-6)).view(1, K)

        if shock_dist == "tcopula":
            df_np = np.asarray(t_df_val, dtype=np.float32)
            dff = float(np.median(df_np.reshape(-1))) if df_np.size > 1 else float(df_np.reshape(-1)[0])
            df = torch.tensor(dff, device=device, dtype=dtype)
            g = torch.randn((n_draws, K), device=device, dtype=dtype)
            chi2 = torch.distributions.Chi2(df).sample((n_draws, 1)).to(device=device, dtype=dtype)
            x = g * torch.sqrt(df / torch.clamp(chi2, min=1e-6))
            return x / torch.sqrt(torch.clamp(df / torch.clamp(df - 2.0, min=1e-6), min=1e-6))

        raise ValueError(f"Unsupported shock_dist={shock_dist}")

    def _get_persistence_rho_torch(K: int) -> torch.Tensor:
        rho_vec = getattr(cfg, "persistence_blend_rho_vec", ())
        if rho_vec is not None:
            try:
                arr = np.asarray(rho_vec, dtype=np.float32).reshape(-1)
            except Exception:
                arr = np.asarray([], dtype=np.float32)
        else:
            arr = np.asarray([], dtype=np.float32)
        if arr.size > 0:
            if arr.size == 1 and K > 1:
                arr = np.repeat(arr, K)
            elif arr.size < K:
                arr = np.pad(arr, (0, K - arr.size), mode="edge")
            elif arr.size > K:
                arr = arr[:K]
        else:
            rho = float(np.clip(getattr(cfg, "persistence_blend_rho", 0.0), 0.0, 0.999))
            arr = np.full((K,), rho, dtype=np.float32)
        return torch.tensor(np.clip(arr, 0.0, 0.999), device=device, dtype=dtype).view(1, K)

    def _apply_persistence_torch(u_raw: torch.Tensor, prev_u_raw: torch.Tensor, model_name: str) -> torch.Tensor:
        if prev_u_raw is None:
            return u_raw
        if not bool(getattr(cfg, "persistence_blend_enable", False)):
            return u_raw
        allowed = {str(x) for x in getattr(cfg, "persistence_blend_models", ["M2", "M3"])}
        if str(model_name) not in allowed:
            return u_raw
        rho = _get_persistence_rho_torch(int(u_raw.shape[-1]))
        if torch.all(rho <= 0.0):
            return u_raw
        return rho * prev_u_raw + torch.sqrt(torch.clamp(1.0 - rho * rho, min=1e-12)) * u_raw

    def _whiten_from_raw(u_raw: torch.Tensor, sig: torch.Tensor, L: torch.Tensor):
        z = u_raw / torch.clamp(sig, min=1e-12)
        zw = torch.linalg.solve_triangular(L, z.T, upper=False).T
        return z, zw

    L_ew_by_d = L_lookup_t(Lcorr_ew)
    L_gr3_by_d = L_lookup_t(Lcorr_gru_m3) if has_gru else None

    Utr = np.asarray(u_all[train_idx], np.float32)
    cov_u = np.cov(Utr.T) + 1e-6 * np.eye(K)
    chol_u = np.asarray(fold_pack.get("u_train_chol", np.linalg.cholesky(cov_u)), np.float32)
    chol_u_t = torch.tensor(chol_u, device=device, dtype=dtype)
    std_u = np.asarray(fold_pack.get("u_train_std", np.sqrt(np.diag(cov_u)) + 1e-6), np.float32).reshape(-1)
    std_u_t = torch.tensor(std_u, device=device, dtype=dtype)
    Lcorr_m1 = (np.diag(1.0 / np.maximum(std_u, 1e-12)) @ chol_u).astype(np.float32)
    Lcorr_m1_t = torch.tensor(Lcorr_m1, device=device, dtype=dtype)

    eps_all_t = torch.tensor(eps_all, device=device, dtype=dtype)
    mean_hat_t = torch.tensor(mean_hat, device=device, dtype=dtype)
    scale_hat_t = torch.tensor(scale_hat, device=device, dtype=dtype)
    sig_ew_all_t = torch.tensor(sig_ew_all, device=device, dtype=dtype)
    gamma_ew_t = torch.tensor(gamma_ew, device=device, dtype=dtype)
    X_t = None if (X is None or q == 0) else torch.tensor(X, device=device, dtype=dtype)

    sigma_floor = float(getattr(cfg, "sigma_floor", 1e-6))
    ew_lam = float(getattr(cfg, "ewma_lambda", 0.90))
    shock_dist = str(getattr(cfg, "shock_dist", "gaussian")).lower()
    t_df = fold_pack.get("t_df", None)

    if gamma_gru_m3 is not None:
        gamma_gru_m3_t = torch.tensor(np.asarray(gamma_gru_m3, np.float32), device=device, dtype=dtype)
    else:
        gamma_gru_m3_t = None
    gamma_m1_t = torch.tensor(np.asarray(fold_pack.get("gamma_m1", np.ones((K,), dtype=np.float32)), np.float32), device=device, dtype=dtype).view(1, K)
    sigma_floor_m1_t = torch.tensor(_innovation_sigma_floor(cfg, "m1", std_u), device=device, dtype=dtype).view(1, K)
    sigma_floor_m2_t = torch.tensor(_innovation_sigma_floor(cfg, "m2", std_u), device=device, dtype=dtype).view(1, K)
    sigma_floor_m3_t = torch.tensor(_innovation_sigma_floor(cfg, "m3", std_u), device=device, dtype=dtype).view(1, K)
    cap_m2_t = torch.tensor(_sigma_cap(fold_pack, "m2", K), device=device, dtype=dtype).view(1, K)
    cap_m3_t = torch.tensor(_sigma_cap(fold_pack, "m3", K), device=device, dtype=dtype).view(1, K)
    if torch.any(cap_m2_t < sigma_floor_m2_t) or torch.any(cap_m3_t < sigma_floor_m3_t):
        raise ValueError("Innovation sigma cap cannot be below its scale floor")
    m1_factor_t = torch.maximum(std_u_t.view(1, K), sigma_floor_m1_t) / torch.clamp(std_u_t.view(1, K), min=1e-12)
    chol_u_t = m1_factor_t.view(K, 1) * chol_u_t

    idx_map = {"M1": 0, "M2": 1, "M3": 2}
    want = torch.tensor([nm in model_names for nm in ("M1", "M2", "M3")], device=device, dtype=torch.bool)

    scale_diagnostics = torch.zeros((Hmax, 6), device=device, dtype=torch.int64)
    pcs_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)
    eps_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)
    u_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)
    z_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)
    zw_paths = _init_path_store(model_names, n_orig, n_mc, Hmax, K)

    def eps_mean_all(eps_hist: torch.Tensor, t_idx: int) -> torch.Tensor:
        if seasonal:
            s = int(sid_all[t_idx])
            c = c_by_s[s].view(1, 1, K)
            A = A_by_s[s]
            out = c.view(1, 1, K) + torch.einsum("nmik,ikh->nmh", eps_hist, A)
            if X_t is not None and (B_by_s[s] is not None):
                Bt = torch.tensor(np.asarray(B_by_s[s], np.float32), device=device, dtype=dtype)
                xt = X_t[t0]
                out = out + (xt.view(1, 1, q) @ Bt).view(1, 1, K)
            return out
        out = c0.view(1, 1, K) + torch.einsum("nmik,ikh->nmh", eps_hist, A0)
        if X_t is not None and (B0 is not None):
            xt = X_t[t0]
            out = out + (xt.view(1, 1, q) @ B0).view(1, 1, K)
        return out

    gru_dev = None
    gru_scale_t = None
    if has_gru:
        gru_dev = gru_obj.to(device)
        gru_dev.eval()
        gru_scale_t = gru_dev._train_scale.detach().to(device=device, dtype=dtype).view(1, K)

    for oi, t0 in enumerate(origins):
        mean_forecast, scale_forecast = _forecast_mean_scale(
            fold_pack, cfg, t0, np.arange(t0 + 1, t0 + Hmax + 1), K)
        # Storage slot h=0 corresponds to lead 1, i.e. target time t0+1.
        # Therefore the VAR history at the origin must include eps[t0].
        eps_hist0 = torch.stack([eps_all_t[t0 - i] for i in range(0, p)], dim=0)
        eps_hist0 = eps_hist0.unsqueeze(0).repeat(n_mc, 1, 1)
        eps_hist = eps_hist0.unsqueeze(0).repeat(3, 1, 1, 1).contiguous()

        first_target = int(t0) + 1
        sig2_m2 = torch.minimum(torch.clamp(sig_ew_all_t[first_target], min=sigma_floor), cap_m2_t.view(K)) ** 2
        sig2_m2 = sig2_m2.view(1, K).repeat(n_mc, 1).contiguous()
        sig2_m3 = sig2_m2.clone()
        prev_raw_m2 = None
        prev_raw_m3 = None

        h_gru = None
        if has_gru:
            Lw = int(getattr(cfg, "gru_L", 0) or 0)
            # The hidden state used for the first forecast day must summarize
            # observed innovations through the origin t0.
            if (t0 + 1) >= Lw and Lw > 0:
                start = int(t0) - int(Lw) + 1
                if start >= 0:
                    h0 = gru_init_state_from_history(
                        gru_dev,
                        u_hist=u_all[start:int(t0) + 1],
                        doy_hist=np.asarray(doy[start:int(t0) + 1], dtype=np.float32),
                        device=device,
                    )
                    h_gru = h0.repeat(1, n_mc, 1).contiguous()

        for h in range(Hmax):
            # Slot h stores lead h+1, whose target index is t0+h+1.
            t = int(t0) + int(h) + 1

            mu = eps_mean_all(eps_hist, t)
            u = torch.zeros((3, n_mc, K), device=device, dtype=dtype)
            z = torch.zeros((3, n_mc, K), device=device, dtype=dtype)
            zw = torch.zeros((3, n_mc, K), device=device, dtype=dtype)

            if want[idx_map["M1"]]:
                zw1 = _sample_whitened_torch(n_mc, K, shock_dist, t_df)
                u1 = zw1 @ chol_u_t.T
                z1, zw1 = _whiten_from_raw(u1, torch.maximum(std_u_t.view(1, K), sigma_floor_m1_t), Lcorr_m1_t)
                u[idx_map["M1"]] = u1 * gamma_m1_t
                z[idx_map["M1"]] = z1
                zw[idx_map["M1"]] = zw1

            if want[idx_map["M2"]]:
                zw2 = _sample_whitened_torch(n_mc, K, shock_dist, t_df)
                L2 = L_ew_by_d[int(doy[t]) - 1]
                z2_draw = zw2 @ L2.T
                sig2 = torch.minimum(torch.maximum(torch.sqrt(sig2_m2), sigma_floor_m2_t), cap_m2_t)
                lead = h + 1
                u2_raw = z2_draw * sig2
                u2_raw = _apply_persistence_torch(u2_raw, prev_raw_m2, "M2")
                u2_raw = _short_horizon_inflate(cfg, "M2", lead) * u2_raw
                prev_raw_m2 = u2_raw.clone()
                z2, zw2w = _whiten_from_raw(u2_raw, sig2, L2)
                u2 = u2_raw * gamma_ew_t.view(1, K)
                u[idx_map["M2"]] = u2
                z[idx_map["M2"]] = z2
                zw[idx_map["M2"]] = zw2w
                sig2_m2 = ew_lam * sig2_m2 + (1.0 - ew_lam) * (u2 * u2)
                sig2_m2 = torch.minimum(torch.clamp(sig2_m2, min=sigma_floor ** 2), cap_m2_t ** 2)

            if want[idx_map["M3"]]:
                if has_gru and (h_gru is not None):
                    last = h_gru[-1]
                    log_head = gru_dev.head(last)
                    scale_diagnostics[h, 0] += log_head.numel()
                    scale_diagnostics[h, 1] += ((log_head <= -8) | (log_head >= 8)).sum()
                    log_sigma = torch.clamp(log_head, min=-8.0, max=8.0)
                    sig3_raw = torch.exp(log_sigma) * gru_scale_t
                    sig3_base = torch.maximum(torch.sqrt(sig2_m3), sigma_floor_m2_t)
                    if bool(getattr(cfg, "gru_sigma_independent", False)):
                        sig3 = torch.maximum(torch.clamp(sig3_raw, min=sigma_floor), sigma_floor_m3_t)
                    else:
                        ratio_clip = float(max(getattr(cfg, "gru_sigma_clip", 4.0), 1.0))
                        raw_ratio = sig3_raw / torch.clamp(sig3_base, min=sigma_floor)
                        scale_diagnostics[h, 4] += (raw_ratio <= 1.0/ratio_clip).sum()
                        scale_diagnostics[h, 5] += (raw_ratio >= ratio_clip).sum()
                        ratio = torch.clamp(raw_ratio, min=1.0 / ratio_clip, max=ratio_clip)
                        sig3_clip = sig3_base * ratio
                        lam = float(np.clip(getattr(cfg, "gru_sigma_blend", 0.35), 0.0, 1.0))
                        sig3 = torch.maximum(torch.exp((1.0 - lam) * torch.log(torch.clamp(sig3_base, min=sigma_floor)) + lam * torch.log(torch.clamp(sig3_clip, min=sigma_floor))), sigma_floor_m3_t)
                    sig3 = torch.minimum(sig3, cap_m3_t)
                    scale_diagnostics[h, 2] += (sig3 <= sigma_floor_m3_t).sum()
                    scale_diagnostics[h, 3] += (sig3 >= cap_m3_t).sum()
                    zw3 = _sample_whitened_torch(n_mc, K, shock_dist, t_df)
                    L3 = L_gr3_by_d[int(doy[t]) - 1]
                    z3_draw = zw3 @ L3.T
                    lead = h + 1
                    u3_raw = z3_draw * sig3 * float(getattr(cfg, "sigma_inflate_m3", 1.0))
                    u3_raw = _apply_persistence_torch(u3_raw, prev_raw_m3, "M3")
                    u3_raw = _short_horizon_inflate(cfg, "M3", lead) * u3_raw
                    prev_raw_m3 = u3_raw.clone()
                    z3, zw3w = _whiten_from_raw(u3_raw, sig3, L3)
                    if gamma_gru_m3_t is not None:
                        u3 = u3_raw * gamma_gru_m3_t.view(1, K)
                    else:
                        u3 = u3_raw
                    u[idx_map["M3"]] = u3
                    z[idx_map["M3"]] = z3
                    zw[idx_map["M3"]] = zw3w
                    sig2_m3 = ew_lam * sig2_m3 + (1.0 - ew_lam) * (u3 * u3)
                    sig2_m3 = torch.minimum(torch.clamp(sig2_m3, min=sigma_floor ** 2), cap_m2_t ** 2)
                    F_np = doy_fourier_features(np.repeat(float(doy[t]), n_mc), int(getattr(gru_dev, "_doy_n_harm", 0))).astype(np.float32)
                    F_t = torch.tensor(F_np, device=device, dtype=dtype)
                    x_step = torch.cat([u3 / torch.clamp(gru_scale_t, min=1e-6), F_t], dim=1).unsqueeze(1)
                    _, h_gru = gru_dev.gru(x_step, h_gru)
                else:
                    base_u = u[idx_map["M2"]] if want[idx_map["M2"]] else torch.zeros((n_mc, K), device=device, dtype=dtype)
                    base_z = z[idx_map["M2"]] if want[idx_map["M2"]] else torch.zeros((n_mc, K), device=device, dtype=dtype)
                    base_zw = zw[idx_map["M2"]] if want[idx_map["M2"]] else torch.zeros((n_mc, K), device=device, dtype=dtype)
                    u[idx_map["M3"]] = base_u
                    z[idx_map["M3"]] = base_z
                    zw[idx_map["M3"]] = base_zw

            eps_new = mu + u
            mh = torch.as_tensor(mean_forecast[h], device=device, dtype=dtype).view(1, 1, K)
            sh = torch.clamp(torch.as_tensor(scale_forecast[h], device=device, dtype=dtype), min=float(getattr(cfg, "sigma_floor", 1e-4))).view(1, 1, K)
            pcs = mh + sh * eps_new

            for nm in model_names:
                i = idx_map[nm]
                pcs_paths[nm][oi, :, h, :] = pcs[i].detach().cpu().numpy().astype(np.float32)
                eps_paths[nm][oi, :, h, :] = eps_new[i].detach().cpu().numpy().astype(np.float32)
                u_paths[nm][oi, :, h, :] = u[i].detach().cpu().numpy().astype(np.float32)
                z_paths[nm][oi, :, h, :] = z[i].detach().cpu().numpy().astype(np.float32)
                zw_paths[nm][oi, :, h, :] = zw[i].detach().cpu().numpy().astype(np.float32)

            eps_hist = torch.cat([eps_new.unsqueeze(2), eps_hist[:, :, :-1, :]], dim=2)

    return {
        'scale_diagnostics': scale_diagnostics.detach().cpu().numpy(),
        "origins": origins,
        "pcs_paths": pcs_paths,
        "eps_paths": eps_paths,
        "u_paths": u_paths,
        "z_paths": z_paths,
        "zw_paths": zw_paths,
    }

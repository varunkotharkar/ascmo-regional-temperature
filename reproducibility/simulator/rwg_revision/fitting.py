"""Train-only fitting for the corrected ASCMO experiments.

The EOF/PC seasonal/VAR/EWMA/GRU hierarchy is preserved. All fitting and
hyperparameter selection use train_idx; future arrays are only transformed with
fitted coefficients to permit causal origin conditioning and verification.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from rwg_stage1 import core
from rwg_stage1.pca import fit_train_pca_full_covariance
from .covariates import standardize_training_covariates


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=_json), encoding='utf-8')


def _harmonic_design(doy, n_harm):
    return np.column_stack([np.ones(len(doy)), core._harmonics(doy, n_harm)])


def _causal_ewma(u, lam, initial_std, floor, cap=None):
    if not 0. < float(lam) < 1.:
        raise ValueError('EWMA lambda must be in (0,1).')
    u = np.asarray(u, dtype=np.float64)
    result = np.empty_like(u)
    state = np.maximum(np.asarray(initial_std, dtype=float), floor) ** 2
    if cap is not None:
        state = np.minimum(state, np.asarray(cap, dtype=float) ** 2)
    for i in range(len(u)):
        result[i] = np.sqrt(np.maximum(state, floor ** 2))
        state = lam * state + (1. - lam) * u[i] ** 2
        if cap is not None:
            state = np.minimum(state, np.asarray(cap, dtype=float) ** 2)
    return result.astype(np.float32)


def _build_corr(z, doy, cfg, mode):
    opts = dict(jitter=float(cfg.corr_jitter),
                shrink_enable=bool(cfg.corr_shrink_enable),
                shrink_method=str(cfg.corr_shrink_method),
                shrink_alpha_override=float(cfg.corr_shrink_alpha_override))
    if mode == 'seasonal':
        return core.corr_cholesky_from_train_seasonal(z, np.arange(len(z)), doy, **opts)
    if mode == 'smooth':
        return core.corr_cholesky_from_train_smooth(
            z, np.arange(len(z)), doy,
            knots=np.linspace(1, 366, int(cfg.corr_smooth_n_knots), endpoint=False).astype(int),
            bandwidth=float(cfg.corr_smooth_bandwidth), jitter=float(cfg.corr_jitter),
            min_eff_n=int(cfg.corr_smooth_min_eff_n))
    if mode != 'global':
        raise ValueError(f'Unknown correlation mode: {mode}')
    return core.corr_cholesky_from_train(z, **opts)[1]


def _corr_groups(corr, doy):
    if not isinstance(corr, dict):
        return [np.asarray(corr, dtype=float)], np.zeros(len(doy), dtype=int)
    if corr.get('seasonal', False):
        return [np.asarray(x, dtype=float) for x in corr['L_by_season']], core.season_id_from_doy(doy)
    knots = np.asarray(corr['knots'])
    dist = np.abs(np.asarray(doy)[:, None] - knots[None, :])
    ix = np.argmin(np.minimum(dist, 366 - dist), axis=1)
    return [np.asarray(x, dtype=float) for x in corr['L_by_knot']], ix


def calibrate_gamma_matching_shocks(u, sigma, doy, corr, cfg, *, model='M2', t_df=None):
    """Calibrate |u| quantiles against the ACTUAL post-Cholesky shock marginals.

    For each nominal central coverage L, q_L(d,k)=Q_L(|L_d z|)_k.
    gamma_k=Q_L(|u_k|/(sigma_k*q_L(d,k))). Normal q's are exact;
    standardized independent Student-t shocks are simulated before mixing.
    Bounds are explicit model constraints, so nominal coverage is not promised
    when the unconstrained estimate is clipped.
    """
    u, sigma = np.asarray(u, float), np.maximum(np.asarray(sigma, float), 1e-12)
    matrices, group = _corr_groups(corr, doy)
    name = model.lower()
    mode = str(getattr(cfg, name + '_gamma_mode', cfg.gamma_mode))
    level = float(getattr(cfg, name + '_gamma_level', cfg.gamma_level))
    levels = list(map(float, cfg.gamma_levels)) if mode == 'levels' else [level]
    if mode in ('median', 'mean'):
        levels = [.5]  # preserve scale fitting but state the exact objective
    if any(not 0 < l < 1 for l in levels):
        raise ValueError('Gamma central coverage levels must be in (0,1).')
    K = u.shape[1]
    rng = np.random.default_rng(int(cfg.seed) + 5103)
    draws = int(getattr(cfg, 'gamma_reference_draws', 50000))
    shock_dist = str(cfg.shock_dist).lower()
    if shock_dist == 'studentt':
        df = np.broadcast_to(np.asarray(t_df, float), (K,))
        if not np.all(df > 2):
            raise ValueError('Student-t df must exceed 2 for unit variance shocks.')
        z = rng.standard_t(df[None, :], size=(draws, K)) * np.sqrt((df - 2.) / df)
    elif shock_dist == 'gaussian':
        z = None
    else:
        raise ValueError('Revision experiments support gaussian or studentt shocks.')
    ratios = []
    references = {}
    for lev in levels:
        ref = np.empty_like(u)
        for j, L in enumerate(matrices):
            if z is None:
                q = norm.ppf((1. + lev) / 2.) * np.sqrt(np.sum(L * L, axis=1))
            else:
                q = np.quantile(np.abs(z @ L.T), lev, axis=0)
            ref[group == j] = np.maximum(q, 1e-12)
        references[lev] = ref
        ratios.append(np.quantile(np.abs(u) / (sigma * ref), lev, axis=0))
    raw = np.median(ratios, axis=0)
    if model == 'M1' and bool(cfg.m1_gamma_scalar):
        raw[:] = np.median(raw)
    bounds = getattr(cfg, name + '_gamma_bounds', cfg.gamma_bounds)
    gamma = np.clip(raw, float(bounds[0]), float(bounds[1]))
    if model == 'M1' and not bool(cfg.m1_gamma_enable):
        gamma[:] = 1.
    return gamma.astype(np.float32), {'method': 'central absolute quantile after simulated Cholesky mixing',
                                     'levels': levels, 'raw_gamma': raw.tolist(),
                                     'gamma': gamma.tolist(), 'bounds': list(bounds),
                                     'training_base_central_coverage': {str(lev): np.mean(np.abs(u) <= gamma * sigma * ref, axis=0).tolist() for lev, ref in references.items()},
                                     'reference_draws': draws if z is not None else 0,
                                     'reference_seed': int(cfg.seed) + 5103,
                                     'scope': 'base standardized shock law after Cholesky, before trajectory persistence blending and short-lead inflation; no multi-step coverage guarantee',
                                     'training_rows': len(u)}


def _distribution_nll(u, sigma, doy, corr, cfg, df):
    z = np.asarray(u, float) / np.maximum(sigma, 1e-12)
    matrices, group = _corr_groups(corr, doy)
    losses = np.empty(len(z))
    for j, L in enumerate(matrices):
        ix = group == j
        if not np.any(ix):
            continue
        w = np.linalg.solve(L, z[ix].T).T
        if cfg.shock_dist == 'gaussian':
            lp = norm.logpdf(w).sum(axis=1)
        else:
            dfs = np.broadcast_to(np.asarray(df, float), (z.shape[1],))
            sc = np.sqrt((dfs - 2.) / dfs)
            lp = (student_t.logpdf(w / sc, dfs) - np.log(sc)).sum(axis=1)
        losses[ix] = -lp + np.log(np.maximum(sigma[ix], 1e-12)).sum(axis=1) + np.log(np.diag(L)).sum()
    return float(np.mean(losses))


def _train_df(z, corr, doy, cfg):
    if cfg.shock_dist == 'gaussian':
        return None
    whitened = core.whiten_rows_by_Lcorr(z, corr, doy_for_rows=doy)
    return core.estimate_student_t_df(whitened, mode=cfg.t_df_mode,
                                      df_min=cfg.t_df_min, df_max=cfg.t_df_max)


def _postprocess_gru(sig_raw, base, cfg, warmup=None):
    floor = float(cfg.sigma_floor)
    warmup = int(cfg.gru_L if warmup is None else warmup)
    if not np.isfinite(sig_raw[warmup:]).all() or np.isinf(sig_raw[:warmup]).any():
        raise ValueError('GRU produced nonfinite innovation scales; refusing silent replacement.')
    raw = np.maximum(np.nan_to_num(sig_raw, nan=floor), floor)
    if bool(cfg.gru_sigma_independent):
        return raw.astype(np.float32)
    base = np.maximum(base, floor)
    clip = max(float(cfg.gru_sigma_clip), 1.)
    ratio = np.clip(raw / base, 1. / clip, clip)
    weight = np.clip(float(cfg.gru_sigma_blend), 0., 1.)
    return (base * np.exp(weight * np.log(ratio))).astype(np.float32)


def _sigma_limits(sig, std, cfg, tag):
    floor = np.full_like(std, float(cfg.sigma_floor))
    if bool(cfg.innovation_floor_enable):
        floor = np.maximum(floor, float(getattr(cfg, 'innovation_floor_frac_' + tag, 0.)) * std)
    cap = None
    if bool(getattr(cfg, tag + '_sigma_cap_enable', False)):
        cap = np.maximum(float(getattr(cfg, tag + '_sigma_cap_mult')) * std, floor)
    result = np.maximum(sig, floor)
    if cap is not None:
        result = np.minimum(result, cap)
    return result.astype(np.float32), cap


def _innovation_tuning(u, doy, cfg, out_dir, want_m3, validation_days=None):
    """Chronological residual-tail tuning, upstream preprocessing fit on TRAIN.

    This is deliberately labeled training-internal model selection. It is not
    the separate fully refitted validation used to choose deployed hybrid tau.
    """
    n = len(u)
    val_days = (min(int(cfg.innovation_tune_val_days), max(120, n // 3))
                if validation_days is None else int(validation_days))
    split = n - val_days
    minimum = int(cfg.innovation_tune_min_train_days)
    if split < minimum or val_days < 120:
        return float(cfg.ewma_lambda), int(cfg.gru_L), int(cfg.gru_hidden), {'status': 'insufficient rows; configured values retained'}
    ut, dt = u[:split], doy[:split]
    std = np.maximum(np.std(ut, axis=0, ddof=1), cfg.sigma_floor)
    rows = []
    _, ewma_cap = _sigma_limits(std[None,:], std, cfg, 'm2')
    lambdas = cfg.m2_lambda_grid if cfg.m2_lambda_tune_enable else [cfg.ewma_lambda]
    for lam in lambdas:
        sig = _causal_ewma(u, float(lam), std, cfg.sigma_floor, cap=ewma_cap)
        sig, _ = _sigma_limits(sig, std, cfg, 'm2')
        corr = _build_corr(ut / sig[:split], dt, cfg, cfg.corr_mode)
        df = _train_df(ut / sig[:split], corr, dt, cfg)
        gam, _ = calibrate_gamma_matching_shocks(ut, sig[:split], dt, corr, cfg, model='M2', t_df=df)
        score = _distribution_nll(u[split:], sig[split:] * gam, doy[split:], corr, cfg, df)
        rows.append({'lambda': float(lam), 'score': score})
    pd.DataFrame(rows).to_csv(out_dir / 'm2_lambda_tuning.csv', index=False)
    lam = min(rows, key=lambda r: r['score'])['lambda']
    L_use, hidden_use = int(cfg.gru_L), int(cfg.gru_hidden)
    grows = []
    if want_m3 and cfg.gru_tune_enable:
        if not core.TORCH_OK:
            raise RuntimeError('M3 requested but PyTorch is unavailable.')
        base = _causal_ewma(u, lam, std, cfg.sigma_floor, cap=ewma_cap)
        base, _ = _sigma_limits(base, std, cfg, 'm2')
        corr_m2 = _build_corr(ut / base[:split], dt, cfg, cfg.corr_mode)
        shared_df = _train_df(ut / base[:split], corr_m2, dt, cfg)
        for L in cfg.gru_L_grid:
            for hidden in cfg.gru_hidden_grid:
                model = core.train_gru_vol(ut, dt, int(L), int(hidden), int(cfg.gru_tune_epochs),
                    float(cfg.gru_lr), float(cfg.gru_wd), device=cfg.torch_device,
                    seed=int(cfg.seed), doy_n_harm=int(cfg.gru_doy_harm), bs=int(cfg.gru_bs))
                raw = core.gru_predict_sigma_series(model, u, doy, int(L), device=cfg.torch_device, bs=int(cfg.gru_pred_bs))
                sig = _postprocess_gru(raw, base, cfg, warmup=int(L))
                sig, _ = _sigma_limits(sig, std, cfg, 'm3')
                sl = slice(int(L), split)
                corr = _build_corr(u[sl] / sig[sl], doy[sl], cfg, cfg.m3_corr_mode)
                df = shared_df
                gamma, _ = calibrate_gamma_matching_shocks(u[sl], sig[sl], doy[sl], corr, cfg, model='M3', t_df=df)
                score = _distribution_nll(u[split:], sig[split:] * gamma, doy[split:], corr, cfg, df)
                grows.append({'L': int(L), 'hidden': int(hidden), 'score': score})
                del model
        best = min(grows, key=lambda r: r['score'])
        L_use, hidden_use = best['L'], best['hidden']
        pd.DataFrame(grows).to_csv(out_dir / 'm3_gru_tuning.csv', index=False)
    return float(lam), L_use, hidden_use, {'status': 'selected', 'criterion': 'shock-law innovation negative log likelihood',
        'training_rows': split, 'validation_rows': val_days,
        'limitation': 'Residual-tail selection: upstream EOF/seasonal/VAR fit uses all fitting-window rows; no outer-test rows used.'}


def _callbacks(pack, mean_rows, scale_rows, grid_coefficients, time_center, cov_names):
    """Attach cheap deterministic evaluators; serialized coefficients are sufficient."""
    doy = np.asarray(pack['doy'])
    time = np.asarray(pack['t_years'])
    cov = pack.get('Xcov_all')
    K, D = pack['VtK'].shape
    n_harm = int(pack['cfg'].n_harm)
    mean_coeff = [{r['term']: float(r['coef']) for r in mean_rows if int(r['pc']) == j + 1} for j in range(K)]
    scale_coeff = [{r['term']: float(r['coef']) for r in scale_rows if int(r['pc']) == j + 1} for j in range(K)]
    def forecast_mean_scale(origin, target_indices):
        target = np.atleast_1d(np.asarray(target_indices, dtype=int))
        feats = {'intercept': np.ones(len(target)), 'drift': time[target] - time_center}
        h = core._harmonics(doy[target], n_harm)
        for j in range(n_harm):
            feats[f'sin_{j+1}'], feats[f'cos_{j+1}'] = h[:, 2*j], h[:, 2*j+1]
        if cov is not None:
            for j, name in enumerate(cov_names):
                feats['cov:' + name] = np.full(len(target), cov[int(origin), j])
                feats[f'cov_{j+1}'] = feats['cov:' + name]
        mean = np.column_stack([sum(coef * feats[term] for term, coef in co.items()) for co in mean_coeff])
        logvar = np.column_stack([sum(coef * feats[term] for term, coef in co.items()) for co in scale_coeff])
        scale = np.maximum(np.exp(np.clip(logvar, -80., 80.) / 2.), pack['cfg'].min_scale)
        return mean.astype(np.float32), scale.astype(np.float32)
    def grid_mean(indices, cells=None):
        target = np.atleast_1d(np.asarray(indices, dtype=int))
        if grid_coefficients is None:
            count = D if cells is None else np.arange(D)[cells].size
            return np.zeros((len(target), count), dtype=np.float32)
        coeff = grid_coefficients if cells is None else grid_coefficients[:, cells]
        return (_harmonic_design(doy[target], n_harm) @ coeff).astype(np.float32)
    pack['forecast_mean_scale'] = forecast_mean_scale
    pack['train_grid_mean'] = grid_mean
    pack['origin_grid_mean'] = lambda origin, indices, cells=None: grid_mean(indices, cells)


def fit_fold(data, train_idx, cfg, spec, out_dir, frozen_choices=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = deepcopy(cfg)
    cfg.cov_mode = spec.get('cov_mode', cfg.cov_mode)
    cfg.shock_dist = spec.get('shock_dist', cfg.shock_dist)
    cfg.varx_target_max_lag_rule = spec.get('lag_rule', 'descending')
    cfg.varx_target_max_lag_enable = cfg.varx_target_max_lag_rule != 'flat'
    cfg.sigma_normalize_mode = 'none'
    # The legacy seasonal gamma toggles were not applied in the deployed kernel.
    # This package uses one fitted component multiplier and seasonal correlations.
    cfg.gamma_seasonal_enable = False
    cfg.gru_sigma_seasonal_calib = False
    frozen_choices = dict(frozen_choices or {})
    Y = np.asarray(data['Y'])
    T, D = Y.shape
    tr = np.asarray(train_idx, dtype=int)
    if len(tr) < 30 or not np.array_equal(tr, np.arange(tr[-1] + 1)):
        raise ValueError('fit_fold requires a contiguous expanding training window starting at index 0, at least 30 rows.')
    if not np.isfinite(Y[tr]).all():
        raise ValueError('Training temperature field contains missing or nonfinite values; fix input explicitly.')
    doy = np.asarray(data['doy'])
    time = np.asarray(data['t_years'], dtype=float)
    seed = int(cfg.seed)
    np.random.seed(seed)
    if core.TORCH_OK:
        core.torch.manual_seed(seed)
    # Anomaly basis removes a TRAIN-fitted grid harmonic seasonal mean.
    grid_coef = None
    grid_design = _harmonic_design(doy, int(cfg.n_harm))
    if spec.get('pca_mode', 'raw') == 'anomaly':
        grid_coef = core._ridge_solve(grid_design[tr], Y[tr], float(cfg.ridge_mean)).astype(np.float32)
        Ypca = np.asarray(Y, dtype=np.float32).copy()
        for start in range(0, T, 512):
            sl = slice(start, min(start + 512, T))
            Ypca[sl] -= grid_design[sl] @ grid_coef
    elif spec.get('pca_mode', 'raw') == 'raw':
        Ypca = Y
    else:
        raise ValueError('pca_mode must be raw or anomaly.')
    mu, Vt, svals, trace = fit_train_pca_full_covariance(Ypca[tr], device=cfg.pca_device,
                                                       K_max=int(cfg.K_max), return_trace=True)
    evals = np.asarray(svals, float) ** 2 / (len(tr) - 1)
    cumulative = np.cumsum(evals) / max(float(trace), 1e-30)
    rank = frozen_choices.get('K', spec.get('rank', 4))
    threshold = float(spec.get('variance_threshold', cfg.pca_ev_thresh))
    if rank == 'variance':
        k = min(int(np.searchsorted(cumulative, threshold) + 1), len(svals), int(cfg.K_max))
    else:
        k = int(rank)
    if k < 1 or k > len(Vt):
        raise ValueError(f'Requested K={k} exceeds computed feasible rank {len(Vt)}; increase K_max or training sample.')
    VtK = Vt[:k].astype(np.float32)
    PCs = np.empty((T, k), dtype=np.float32)
    for start in range(0, T, 512):
        sl = slice(start, min(start + 512, T))
        PCs[sl] = (Ypca[sl] - mu) @ VtK.T
    if grid_coef is not None:
        del Ypca
    raw_cov = data.get('covariates')
    if raw_cov is None or np.asarray(raw_cov).shape[1] == 0:
        if cfg.cov_mode != 'none':
            raise ValueError(f"Experiment {spec.get('id')} requires covariates but none were provided.")
        Xcov, cov_names, cov_meta = None, [], {'names': [], 'raw_names': []}
    else:
        Xcov, cov_names, cov_meta = standardize_training_covariates(raw_cov, tr, data['covariate_names'])
    Xm = Xcov if cfg.cov_mode in ('mean', 'both') else None
    Xv = Xcov if cfg.cov_mode in ('varx', 'both') else None
    # Fit one PC at a time to support fixed selected-model labels on outer refit.
    fits = []
    labels = frozen_choices.get('mean_models')
    for j in range(k):
        local = deepcopy(cfg)
        if local.drift_pcs is not None:
            local.drift_pcs = [1] if j + 1 in cfg.drift_pcs else []
        if labels is not None:
            if len(labels) != k:
                raise ValueError('Frozen mean model count must match K.')
            local.mean_models = [labels[j]]
            local.drift_force_if_significant = False
            if labels[j] in ('C', 'D'):
                local.drift_enable = True
                local.drift_pcs = [1]
                local.drift_require_significant = False
        fitted = core.seasonal_eps_with_ABCD_and_drift(PCs[:, j:j+1], doy, time, tr,
                            local, Xcov=Xm, Xcov_names=cov_names if Xm is not None else None)
        for df in fitted[3:]:
            df['pc'] = j + 1
        fits.append(fitted)
    eps, mean_hat, scale_hat = [np.concatenate([f[j] for f in fits], axis=1) for j in range(3)]
    info, mean_coefs, scale_coefs = [pd.concat([f[j] for f in fits], ignore_index=True) for j in range(3, 6)]
    info.to_csv(out_dir / 'mean_model_fit_info.csv', index=False)
    mean_coefs.to_csv(out_dir / 'mean_model_coefs.csv', index=False)
    scale_coefs.to_csv(out_dir / 'scale_model_coefs.csv', index=False)
    var_opts = dict(ridge=float(cfg.ridge_varx), exog_mode=str(cfg.varx_exog_mode),
                   ridge_target_mode=cfg.ridge_varx_target_mode, ridge_target_strength=cfg.ridge_varx_target_strength,
                   target_max_lag_enable=cfg.varx_target_max_lag_enable,
                   target_max_lag_rule=cfg.varx_target_max_lag_rule, target_max_lag_min=cfg.varx_target_max_lag_min)
    p = frozen_choices.get('p')
    if p is None:
        if cfg.var_lags_select in ('aic', 'bic'):
            p = core.select_var_lag(eps, Xv, tr, cfg.var_lags_grid, criterion=cfg.var_lags_select, **var_opts)
        else:
            p = int(cfg.var_lags)
    if bool(cfg.var_seasonal):
        varx = core.fit_varx_train_seasonal(eps, Xv, tr, doy, p=int(p), **var_opts)
    else:
        varx = core.fit_varx_train(eps, Xv, tr, p=int(p), **var_opts)
    stability = []
    if bool(cfg.var_stability_enable):
        if varx.get('seasonal', False):
            revised = []
            for beta in varx['beta_by_season']:
                fitted = core.enforce_var_stability({**varx, 'beta': beta}, target_radius=cfg.var_stability_target)
                revised.append(fitted['beta'])
                stability.append({key: val for key, val in fitted.items() if key.startswith('stability_')})
            varx['beta_by_season'] = revised
        else:
            varx = core.enforce_var_stability(varx, target_radius=cfg.var_stability_target)
            stability.append({key: val for key, val in varx.items() if key.startswith('stability_')})
    u = core.one_step_innovations_all_times_seasonal(varx, eps, Xv, doy)
    valid = tr[tr >= int(p)]
    u_train = u[valid].astype(float)
    std = np.maximum(np.std(u_train, axis=0, ddof=1), cfg.sigma_floor)
    cov = np.atleast_2d(np.cov(u_train.T)) + float(cfg.corr_jitter) * np.eye(k)
    chol = np.linalg.cholesky(cov).astype(np.float32)
    std = np.sqrt(np.diag(cov))
    want_m3 = 'M3' in spec.get('base_models', cfg.base_models)
    if want_m3 and not core.TORCH_OK:
        raise RuntimeError('M3 was requested but PyTorch is unavailable; refusing to label an EWMA fallback M3.')
    if frozen_choices:
        cfg.ewma_lambda = float(frozen_choices.get('ewma_lambda', cfg.ewma_lambda))
        cfg.gru_L = int(frozen_choices.get('gru_L', cfg.gru_L))
        cfg.gru_hidden = int(frozen_choices.get('gru_hidden', cfg.gru_hidden))
        tuning_meta = {'status': 'choices frozen from inner fit'}
    elif bool(cfg.m2_lambda_tune_enable) or (want_m3 and bool(cfg.gru_tune_enable)):
        if bool(getattr(cfg, 'strict_innovation_tuning', False)):
            # Refit ALL upstream preprocessing before the residual validation
            # tail. Later observed residuals initialize one-step predictions,
            # but cannot alter EOFs, deterministic functions or VARX parameters.
            ndays = min(int(cfg.innovation_tune_val_days), max(120, len(u_train)//3))
            early_tr = tr[:-ndays]
            if len(early_tr) < int(cfg.innovation_tune_min_train_days) + int(p):
                raise ValueError('Strict innovation tuning has insufficient early training rows')
            early_cfg = deepcopy(cfg)
            early_cfg.strict_innovation_tuning = False
            early_cfg.m2_lambda_tune_enable = False
            early_cfg.gru_tune_enable = False
            early_cfg.m3_common_control = False
            early_cfg.base_models = ['M1']
            early_spec = {**spec, 'base_models': ['M1']}
            early = fit_fold(data, early_tr, early_cfg, early_spec, out_dir/'tuning_upstream')
            ep = int(early['choices']['p'])
            iv = tr[tr >= ep]
            cfg.ewma_lambda, cfg.gru_L, cfg.gru_hidden, tuning_meta = _innovation_tuning(
                early['u_all'][iv], doy[iv], cfg, out_dir, want_m3, validation_days=ndays)
            tuning_meta.pop('limitation', None)
            tuning_meta.update(protocol='upstream preprocessing refitted strictly before validation',
                               upstream_training_end=str(data['dates'][early_tr[-1]]),
                               validation_start=str(data['dates'][tr[-ndays]]),
                               validation_end=str(data['dates'][tr[-1]]))
            del early
        else:
            cfg.ewma_lambda, cfg.gru_L, cfg.gru_hidden, tuning_meta = _innovation_tuning(u_train, doy[valid], cfg, out_dir, want_m3)
    else:
        tuning_meta = {'status': 'configured fixed hyperparameters'}
    _, cap_m2 = _sigma_limits(std[None, :], std, cfg, 'm2')
    sig_ew_state = _causal_ewma(u, float(cfg.ewma_lambda), std, float(cfg.sigma_floor), cap=cap_m2)
    sig_ew, cap_m2 = _sigma_limits(sig_ew_state, std, cfg, 'm2')
    corr_ew = _build_corr(u[valid] / sig_ew[valid], doy[valid], cfg, cfg.corr_mode)
    df = _train_df(u[valid] / sig_ew[valid], corr_ew, doy[valid], cfg)
    gamma_ew, cal_ew = calibrate_gamma_matching_shocks(u[valid], sig_ew[valid], doy[valid], corr_ew, cfg, t_df=df)
    corr_m1 = chol / std[:, None]
    std_m1 = np.maximum(std, float(cfg.innovation_floor_frac_m1) * std) if cfg.innovation_floor_enable else std
    gamma_m1, cal_m1 = calibrate_gamma_matching_shocks(u[valid], np.broadcast_to(std_m1, u[valid].shape),
                            doy[valid], corr_m1, cfg, model='M1', t_df=df)
    gru, sig_gru, gamma_gru, corr_gru, cap_m3, cal_gru = None, None, None, None, None, None
    if want_m3:
        gru = core.train_gru_vol(u_train, doy[valid], int(cfg.gru_L), int(cfg.gru_hidden),
            int(cfg.gru_epochs), float(cfg.gru_lr), float(cfg.gru_wd), device=cfg.torch_device,
            seed=seed, doy_n_harm=int(cfg.gru_doy_harm), bs=int(cfg.gru_bs))
        raw_sig = core.gru_predict_sigma_series(gru, u, doy, int(cfg.gru_L),
                                               device=cfg.torch_device, bs=int(cfg.gru_pred_bs))
        sig_gru = _postprocess_gru(raw_sig, sig_ew, cfg)
        sig_gru, cap_m3 = _sigma_limits(sig_gru, std, cfg, 'm3')
        gvalid = valid[valid >= int(p) + int(cfg.gru_L)]
        corr_gru = _build_corr(u[gvalid] / sig_gru[gvalid], doy[gvalid], cfg, cfg.m3_corr_mode)
        gamma_gru, cal_gru = calibrate_gamma_matching_shocks(u[gvalid], sig_gru[gvalid], doy[gvalid],
                                                           corr_gru, cfg, model='M3', t_df=df)
        core.torch.save({'state_dict': gru.state_dict(), 'train_scale': gru._train_scale,
                        'K': k, 'hidden': int(cfg.gru_hidden), 'doy_n_harm': int(cfg.gru_doy_harm)},
                       out_dir / 'gru_checkpoint.pt')
    matched = None
    if want_m3 and bool(getattr(cfg, 'm3_common_control', False)):
        # Same GRU weights, M2 floor/cap policy, correlation *estimation rule*,
        # gamma objective/bounds and persistence; no M3-only short-lead boost.
        sig_common, cap_common = _sigma_limits(_postprocess_gru(raw_sig, sig_ew, cfg), std, cfg, 'm2')
        corr_common = _build_corr(u[gvalid]/sig_common[gvalid], doy[gvalid], cfg, cfg.corr_mode)
        gamma_common, cal_common = calibrate_gamma_matching_shocks(
            u[gvalid], sig_common[gvalid], doy[gvalid], corr_common, cfg, model='M2', t_df=df)
        matched = dict(sig_gru_all=sig_common, sigma_cap_m3=cap_common,
                       Lcorr_gru_m3=corr_common, gamma_gru_m3=gamma_common)
        _write_json(out_dir/'m3_common_calibration.json', dict(calibration=cal_common,
            correlation=corr_common, gamma=gamma_common, cap=cap_common,
            interpretation='sensitivity control using same fitted GRU weights; not a separately retuned architecture'))
    choices = {'K': k, 'p': int(p), 'mean_models': info['chosen'].tolist(),
               'ewma_lambda': float(cfg.ewma_lambda), 'gru_L': int(cfg.gru_L), 'gru_hidden': int(cfg.gru_hidden),
               'drift_screen_max_points': int(getattr(cfg, 'drift_screen_max_points', 2000))}
    pack = dict(data)
    pack.update(cfg=cfg, train_idx=tr, test_idx=np.empty(0, dtype=int), T=T, D=D,
                mu_tr=mu, VtK=VtK, PCsK_all=PCs, eps_all=eps, mean_hat=mean_hat,
                scale_hat=scale_hat, X=Xv, Xcov_all=Xcov, varx=varx, u_all=u,
                u_train_std=std.astype(np.float32), u_train_chol=chol, sig_ew_all=sig_ew, sig_ew_state_all=sig_ew_state,
                gamma_m1=gamma_m1, gamma_ew=gamma_ew, Lcorr_ew=corr_ew, Corr_ew=corr_ew,
                gru=gru, gru_m3=gru, sig_gru_all=sig_gru, gamma_gru=gamma_gru,
                gamma_gru_m3=gamma_gru, Lcorr_gru=corr_gru, Lcorr_gru_m3=corr_gru,
                t_df=df, sigma_cap_m2=cap_m2, sigma_cap_m3=cap_m3,
                frozen_choices=choices, fit_choices=choices, choices=choices, spec=deepcopy(spec), resid_sd=None)
    pack['m3_common'] = matched
    time_center = float(np.mean(time[tr]))
    _callbacks(pack, mean_coefs.to_dict('records'), scale_coefs.to_dict('records'), grid_coef, time_center, cov_names)
    # Quantify what each representation discards on the same original grid.
    sse = np.zeros(D)
    raw_sum = np.zeros(D)
    raw_sq = np.zeros(D)
    anom_sum = np.zeros(D)
    anom_sq = np.zeros(D)
    # A separate TRAIN seasonal mean defines anomaly EV for BOTH PCA modes.
    diagnostic_grid = core._ridge_solve(grid_design[tr], Y[tr], float(cfg.ridge_mean)) if grid_coef is None else grid_coef
    for start in range(0, len(tr), 512):
        ix = tr[start:start+512]
        obs = np.asarray(Y[ix], float)
        rec = mu + PCs[ix] @ VtK + pack['train_grid_mean'](ix)
        residual = obs - rec
        anomaly = obs - grid_design[ix] @ diagnostic_grid
        sse += (residual ** 2).sum(axis=0)
        raw_sum += obs.sum(axis=0)
        raw_sq += (obs ** 2).sum(axis=0)
        anom_sum += anomaly.sum(axis=0)
        anom_sq += (anomaly ** 2).sum(axis=0)
    raw_ss = np.maximum(raw_sq - raw_sum ** 2 / len(tr), 0.).sum()
    anomaly_ss = np.maximum(anom_sq - anom_sum ** 2 / len(tr), 0.).sum()
    # For raw EOFs, use projection of deseasonalized fields to measure anomaly
    # subspace capture (seasonality omitted is not charged to anomaly energy).
    anomaly_captured = 0.
    for start in range(0, len(tr), 512):
        ix = tr[start:start+512]
        a = np.asarray(Y[ix], float) - grid_design[ix] @ diagnostic_grid - anom_sum / len(tr)
        anomaly_captured += float(np.sum((a @ VtK.T) ** 2))
    pca_meta = {'K': k, 'pca_mode': spec.get('pca_mode', 'raw'), 'eigenvalues': evals.tolist(),
                'total_input_covariance_trace': float(trace), 'explained_ratio': (evals / trace).tolist(),
                'cumulative_ratio': cumulative.tolist(), 'rank_threshold': threshold,
                'threshold_attained': bool(cumulative[k-1] >= threshold),
                'training_raw_reconstruction_fraction': float(1. - sse.sum() / max(raw_ss, 1e-30)),
                'training_anomaly_subspace_fraction': float(anomaly_captured / max(anomaly_ss, 1e-30)),
                'train_reconstruction_rmse': float(np.sqrt(sse.sum() / (len(tr) * D))),
                'variance_denominator': 'all grid cells and all centered training observations; never only retained eigenvalues'}
    np.save(out_dir / 'train_reconstruction_rmse_map.npy', np.sqrt(sse / len(tr)).astype(np.float32))
    _write_json(out_dir / 'pca_summary.json', pca_meta)
    _write_json(out_dir / 'fit_choices.json', choices)
    _write_json(out_dir / 'calibration.json', {'M1': cal_m1, 'M2': cal_ew, 'M3': cal_gru})
    _write_json(out_dir / 'covariate_normalization.json', cov_meta)
    _write_json(out_dir / 'param_stability.json', {'VAR': stability, 'selected_p': int(p),
                                               'target_max_lag_rule': cfg.varx_target_max_lag_rule})
    state_meta = {'version': 1, 'spec': spec, 'effective_cfg': vars(cfg), 'choices': choices,
                  'mean_coefficients': mean_coefs.to_dict('records'), 'scale_coefficients': scale_coefs.to_dict('records'),
                  'time_center': time_center, 'covariate_names': cov_names, 'covariate_normalization': cov_meta,
                  'varx': {key: value for key, value in varx.items() if key != 'u_train'},
                  'Lcorr_ew': corr_ew, 'Lcorr_gru_m3': corr_gru, 't_df': df,
                  'training_indices': tr.tolist(), 'training_start': str(data['dates'][tr[0]]),
                  'training_end': str(data['dates'][tr[-1]]), 'innovation_tuning': tuning_meta,
                  'scale_semantics': 'raw innovation units; EWMA/GRU states ingest actual post-gamma innovations',
                  'gru_teacher_forcing': 'one-step sliding windows; forecast initializes same length then runs freely',
                  'H': int(data.get('H', 1)), 'W': int(data.get('W', D))}
    array_keys = ['mu_tr', 'VtK', 'PCsK_all', 'eps_all', 'mean_hat', 'scale_hat', 'X', 'Xcov_all',
                  'u_all', 'u_train_std', 'u_train_chol', 'sig_ew_all', 'sig_ew_state_all', 'gamma_m1', 'gamma_ew',
                  'sig_gru_all', 'gamma_gru_m3', 'sigma_cap_m2', 'sigma_cap_m3', 'doy', 't_years']
    arrays = {key: np.asarray(pack[key]) for key in array_keys if pack.get(key) is not None}
    if matched is not None:
        arrays['sig_gru_common'] = matched['sig_gru_all']
    arrays['dates'] = np.asarray(data['dates'], dtype='datetime64[D]')
    if grid_coef is not None:
        arrays['grid_seasonal_coefficients'] = grid_coef
    np.savez_compressed(out_dir / 'fitted_arrays.npz', **arrays)
    _write_json(out_dir / 'fitted_model.json', state_meta)
    return pack


def load_fitted_fold(out_dir, data=None, device='cpu'):
    """Reload a saved numerical checkpoint without unpickling executable objects.

    Supply data containing Y to reevaluate native-grid targets. Forecast fitting
    arrays, model parameters and coefficient callbacks are otherwise complete.
    """
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / 'fitted_model.json').read_text())
    with np.load(out_dir / 'fitted_arrays.npz', allow_pickle=False) as f:
        arrays = {key: f[key] for key in f.files}
    pack = dict(data or {})
    pack.update(arrays)
    cfg = SimpleNamespace(**meta['effective_cfg'])
    cfg.torch_device = device
    cfg.torch_sim_device = device
    cfg.use_torch_sim = str(device).startswith('cuda')
    pack.update(cfg=cfg, varx=meta['varx'], Lcorr_ew=meta['Lcorr_ew'],
                Lcorr_gru_m3=meta['Lcorr_gru_m3'], t_df=meta['t_df'],
                train_idx=np.asarray(meta['training_indices'], dtype=int), test_idx=np.empty(0, dtype=int),
                fit_choices=meta['choices'], frozen_choices=meta['choices'], choices=meta['choices'], spec=meta['spec'],
                T=len(arrays['doy']), D=arrays['VtK'].shape[1], H=meta['H'], W=meta['W'],
                gru=None, gru_m3=None, resid_sd=None)
    for key in ('X', 'Xcov_all', 'sigma_cap_m2', 'sigma_cap_m3', 'gamma_gru_m3', 'sig_gru_all'):
        pack.setdefault(key, None)
    if (out_dir / 'gru_checkpoint.pt').exists():
        if not core.TORCH_OK:
            raise RuntimeError('Reloading M3 requires PyTorch.')
        ck = core.torch.load(out_dir / 'gru_checkpoint.pt', map_location=device, weights_only=True)
        gru = core.GRUVol(K=int(ck['K']), hidden=int(ck['hidden']), F=2*int(ck['doy_n_harm'])).to(device)
        gru.load_state_dict(ck['state_dict'])
        gru._train_scale = ck['train_scale'].cpu()
        gru._doy_n_harm = int(ck['doy_n_harm'])
        gru.eval()
        pack['gru'] = pack['gru_m3'] = gru
    pack['gamma_gru'] = pack['gamma_gru_m3']
    pack['Lcorr_gru'] = pack['Lcorr_gru_m3']
    pack['Corr_ew'] = pack['Lcorr_ew']
    pack['Corr_gru'] = pack['Lcorr_gru_m3']
    pack['m3_common'] = None
    if (out_dir/'m3_common_calibration.json').exists():
        common = json.loads((out_dir/'m3_common_calibration.json').read_text())
        pack['m3_common'] = dict(sig_gru_all=arrays['sig_gru_common'],
            sigma_cap_m3=None if common['cap'] is None else np.asarray(common['cap']),
            gamma_gru_m3=np.asarray(common['gamma']), Lcorr_gru_m3=common['correlation'])
    _callbacks(pack, meta['mean_coefficients'], meta['scale_coefficients'], arrays.get('grid_seasonal_coefficients'),
               float(meta['time_center']), meta['covariate_names'])
    return pack

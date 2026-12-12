"""Small, validation-fitted native-field location/spread extension.

Every member is transformed by the SAME positive affine map at a given
lead/cell. Member identities and the empirical space-time copula are retained;
Pearson correlations, physical balances and temporal increments need not be.
The grid, objective and identity candidate are fixed before outer evaluation.
"""
from __future__ import annotations
import copy
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from .common import stable_seed, write_json


def residual_variance(pack):
    """Population variance of omitted reconstruction residuals on TRAIN only."""
    tr = np.asarray(pack['train_idx'], int)
    total = np.zeros(pack['D'], float)
    square = total.copy()
    for start in range(0, len(tr), 256):
        ix = tr[start:start + 256]
        r = (np.asarray(pack['Y'][ix], float) - pack['train_grid_mean'](ix)
             - pack['mu_tr'] - pack['PCsK_all'][ix] @ pack['VtK'])
        total += r.sum(axis=0)
        square += (r*r).sum(axis=0)
    return np.maximum(square / len(tr) - (total / len(tr))**2, 0.)


def factors(variance, residual_var, a, b, maximum=6., epsilon=1e-10):
    return np.minimum(np.sqrt(a*a + b*b * residual_var / np.maximum(variance, epsilon)), maximum)


def transform(x, residual_var, parameters):
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite forecast entering postprocessing')
    mean = x.mean(axis=0)
    scale = factors(x.var(axis=0), residual_var, parameters['a'], parameters['b'], parameters['maximum'])
    return mean + parameters['bias'] + scale * (x - mean)


def native_provider(parent, variance, parameters):
    def provider(h, cells):
        return transform(parent(h, cells), variance[np.asarray(cells, int)], parameters)
    return provider


def projected_provider(native, pack, origin, chunk=512):
    """Project the adjusted FULL field; never compare an unprojected PP to truncated truth."""
    cache = {}
    V, mu = np.asarray(pack['VtK']), np.asarray(pack['mu_tr'])
    def provider(h, cells):
        if h not in cache:
            coefficients = None
            for start in range(0, pack['D'], chunk):
                ids = np.arange(start, min(start + chunk, pack['D']))
                center = pack['train_grid_mean']([origin + h], cells=ids)[0] + mu[ids]
                part = (native(h, ids) - center) @ V[:, ids].T
                coefficients = part if coefficients is None else coefficients + part
            cache[h] = coefficients
        cells = np.asarray(cells, int)
        center = pack['train_grid_mean']([origin + h], cells=cells)[0] + mu[cells]
        return center + cache[h] @ V[:, cells]
    return provider


def attach(native, projected, pack, origin, calibration, residual_var):
    specifications = dict(calibration)
    for model, parameters in calibration.items():
        if model.startswith('Hybrid_'):
            control='HybridShuffled_'+model[len('Hybrid_'):]
            if control in native:
                specifications[control]=parameters
    for model, parameters in specifications.items():
        rv = np.zeros_like(residual_var) if model.startswith('CLIM_') else residual_var
        pp = native_provider(native[model], rv, parameters)
        native['PP_' + model] = pp
        projected['PP_' + model] = projected_provider(pp, pack, origin)


def calibration_models(base_models):
    return list(base_models) + ['Hybrid_' + m for m in base_models] + ['CLIM_ADJ']


def fit_postprocessing(pack, cfg, origins, base_models, tau_specs, cells, seed, out_dir):
    from .runner import dynamic_providers
    from .forecasting import forecast_origin
    from .baselines import ClimatologyBaselines
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    origins = np.asarray(origins, int)
    if not len(origins) or origins.min() <= np.max(pack['train_idx']):
        raise ValueError('Postprocessing needs held-out origins after inner training')
    local = copy.deepcopy(cfg)
    local.n_mc = int(getattr(cfg, 'postprocess_n_mc', cfg.n_mc))
    local.hybrid_shuffle_control = False
    local.hybrid_build_legacy_compare = False
    local.marginal_mix_enable = False
    leads = sorted(set(int(h) for h in cfg.horizons))
    models = calibration_models(base_models)
    baseline = ClimatologyBaselines(pack['data'], pack['train_idx'], pack, local,
                                    stable_seed(seed, 'climatology'))
    rv = residual_variance(pack)
    np.save(out_dir / 'inner_residual_variance.npy', rv.astype(np.float32))
    # Store subset ensembles only: at production defaults < 150 MiB even for
    # the largest task. Sorting is done once per origin/lead/model.
    records = {m: [] for m in models}
    for origin in origins:
        paths = forecast_origin(pack, local, int(origin), base_models, tau_specs,
                                stable_seed(seed, 'calibration', int(origin)))
        providers = dynamic_providers(pack, int(origin), paths)
        providers.update(baseline.providers(int(origin), local.n_mc, local.H_max)[0])
        for h in leads:
            truth = np.asarray(pack['Y'][origin+h, cells], float)
            for model in models:
                x = np.asarray(providers[model](h, cells), float)
                if not np.isfinite(x).all():
                    raise ValueError('Invalid calibration ensemble: ' + model)
                mean = x.mean(axis=0)
                z = x - mean
                weights = 2*np.arange(len(x)) - len(x) + 1
                pair = weights @ np.sort(z, axis=0) / len(x)**2
                records[model].append((z.astype(np.float32), mean-truth, x.var(axis=0), pair))
    rows, selected = [], {}
    for model in models:
        data = records.pop(model)
        residual = np.zeros(len(cells)) if model.startswith('CLIM_') else rv[cells]
        # One scalar bias, shrunk by number of origins rather than pseudo-
        # replicating correlated cells/leads. Zero-bias identity stays eligible.
        bias = -float(np.mean([r[1].mean() for r in data])) * len(origins)/(len(origins)+20.)
        bgrid = [0.] if model.startswith('CLIM_') else list(cfg.postprocess_b_grid)
        candidates = list(itertools.product(cfg.postprocess_a_grid, bgrid, [0., 1.]))
        candidates = sorted(set([(1., 0., 0.)] + candidates), key=lambda c: (c != (1.,0.,0.), c))
        losses = []
        for a, b, bias_weight in candidates:
            score = 0.
            capped, zero, count = 0, 0, 0
            for z, error, variance, pair in data:
                scale = factors(variance, residual, a, b, cfg.postprocess_scale_max)
                score += float((np.abs(scale*z + error + bias_weight*bias).mean(axis=0) - scale*pair).mean())
                capped += int(np.sum(scale >= cfg.postprocess_scale_max))
                zero += int(np.sum(variance <= 1e-10))
                count += len(variance)
            losses.append(score / len(data))
            rows.append(dict(model=model, a=a, b=b, bias=bias_weight*bias,
                             calibration_crps=losses[-1], capped_fraction=capped/count,
                             zero_spread_fraction=zero/count))
        best = int(np.argmin(losses))  # deterministic ties favor identity
        a, b, weight = candidates[best]
        selected[model] = dict(a=float(a), b=float(b), bias=float(weight*bias),
                              maximum=float(cfg.postprocess_scale_max),
                              calibration_crps=float(losses[best]), identity_crps=float(losses[0]))
    pd.DataFrame(rows).to_csv(out_dir / 'candidate_scores.csv', index=False)
    write_json(out_dir / 'parameters.json', selected)
    write_json(out_dir / 'protocol.json', dict(
        version=1, origins=origins, dates=[str(pack['dates'][i]) for i in origins], horizons=leads,
        cells=cells, members=local.n_mc, objective='native empirical CRPS; equal weight per origin, listed lead and selected cell',
        training_end=str(pack['dates'][pack['train_idx'][-1]]),
        last_target=str(pack['dates'][origins.max()+cfg.H_max]),
        bias_shrinkage='n_origins / (n_origins + 20)',
        refit='a, b and bias frozen; training residual variance recomputed on full outer training',
        dependence='positive affine memberwise transformation preserves empirical rank copula; not Pearson covariance or physical balances',
        degeneracy='zero spread stays zero; expansion bounded by configured maximum',
        baseline='CLIM_ADJ receives same bias/scale search with b=0 because it has no EOF truncation'))
    return selected

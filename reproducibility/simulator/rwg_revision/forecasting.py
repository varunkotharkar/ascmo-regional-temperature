"""Corrected, training-only trajectory branching and held-out tuning.

Positive lead h is stored at h-1. The branch variable B is the LAST lead
retained from the dynamic path; all h <= B are copied without modification.
"""
from __future__ import annotations

import copy
import hashlib
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist


def stable_seed(seed, *parts):
    """Process-independent uint32 seed (Python's randomized hash is not used)."""
    payload = "|".join(map(str, (int(seed),) + parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _cfg(cfg, key, default=None):
    return cfg.get(key, default) if isinstance(cfg, dict) else getattr(cfg, key, default)


def _namespace(cfg):
    return SimpleNamespace(**cfg) if isinstance(cfg, dict) else copy.copy(cfg)


def tau_at_doy(doy, spec):
    if np.isscalar(spec):
        value = float(spec)
    else:
        if spec.get("mode", "doy_bins") != "doy_bins":
            raise ValueError("Revised tau specifications must be scalar or doy_bins.")
        bins = np.asarray(spec["tau_bins"], dtype=float)
        u = (float(doy) - 1.0) / 366.0 * len(bins)
        lo = int(math.floor(u)) % len(bins)
        if spec.get("interp", False):
            frac = u - math.floor(u)
            value = math.exp((1 - frac) * math.log(bins[lo]) + frac * math.log(bins[(lo + 1) % len(bins)]))
        else:
            value = float(bins[lo])
    if not np.isfinite(value) or value <= 0:
        raise ValueError("tau must be finite and strictly positive")
    return value


def branch_leads(uniforms, tau, H, min_lead=7):
    """B = min_lead + Geom(1-exp(-1/tau)) - 1, censored at H.

    Therefore P(B >= h) = 1 for h <= min_lead and exp(-(h-min_lead)/tau)
    thereafter. This is the shift appropriate to a protected dynamic prefix.
    """
    if tau <= 0 or not np.isfinite(tau):
        raise ValueError("invalid branching time scale")
    if H < 1 or min_lead < 0:
        raise ValueError("H must be positive and min_lead nonnegative")
    u = np.clip(np.asarray(uniforms, dtype=float), 0.0, np.nextafter(1.0, 0.0))
    return np.minimum(int(H), int(min_lead) + np.floor(-float(tau) * np.log1p(-u)).astype(np.int64))


def eligible_donor_states(train_idx, remaining, n_times, dates=None):
    """Require donor state AND its entire continuation in the training set."""
    tr = np.asarray(train_idx, dtype=int)
    if tr.ndim != 1 or not len(tr) or np.any(tr < 0) or np.any(tr >= n_times):
        raise ValueError("invalid training index")
    valid = np.zeros(n_times, dtype=bool)
    valid[tr] = True
    bad = (~valid).astype(np.int64)
    # A jump at index t means the interval t-1 -> t is not a daily step.
    gaps = np.zeros(n_times, dtype=np.int64)
    if dates is not None:
        dd = np.asarray(dates).astype("datetime64[D]")
        gaps[1:] = np.diff(dd).astype("timedelta64[D]").astype(int) != 1
    prefix = np.r_[0, np.cumsum(bad)]
    gap_prefix = np.r_[0, np.cumsum(gaps)]
    cand = np.unique(tr[tr + int(remaining) < n_times])
    end = cand + int(remaining) + 1
    ok = prefix[end] == prefix[cand]
    # Gaps before the donor state do not invalidate its continuation.
    ok &= gap_prefix[end] == gap_prefix[cand + 1]
    return cand[ok]


def seasonal_pool(candidates, doy, target_doy, cfg):
    cand = np.asarray(candidates, dtype=int)
    if not len(cand):
        raise ValueError("No complete training-only donor episodes at this horizon.")
    d = np.abs(np.asarray(doy)[cand] - int(target_doy))
    d = np.minimum(d, 366 - d)
    window = int(_cfg(cfg, "clim_doy_window", 15))
    limit = int(_cfg(cfg, "clim_max_window", 60))
    step = max(1, int(_cfg(cfg, "clim_expand_step", 5)))
    min_pool = max(1, int(_cfg(cfg, "clim_min_pool", 250)))
    while True:
        pool = cand[d <= window]
        if len(pool) >= min_pool or window >= limit:
            break
        window = min(limit, window + step)
    # Sparse short synthetic training sets may not cover every season. Use
    # nearest available calendar days, never validation/test observations.
    if not len(pool):
        pool = cand[d == d.min()]
    return pool


def _nearest_donor(pool, eps, target, cfg, rng):
    dist2 = np.sum((np.asarray(eps[pool], dtype=float) - target) ** 2, axis=1)
    k = min(len(pool), max(1, int(_cfg(cfg, "hybrid_state_match_topk", 3))))
    top = np.argsort(dist2, kind="stable")[:k]
    temperature = float(_cfg(cfg, "hybrid_state_match_temperature", 1.5))
    if k == 1 or temperature <= 0:
        return int(pool[top[0]])
    logw = -np.sqrt(np.maximum(dist2[top], 0)) / temperature
    w = np.exp(logw - logw.max())
    return int(pool[top[int(rng.choice(k, p=w / w.sum()))]])


def build_hybrid(pcs_dyn, eps_dyn, pack, cfg, origin, tau_spec, seed,
                 return_audit=False):
    """Deploy the manuscript's state-conditioned donor splice, corrected.

    Donors match the branch date's day of year and nearest standardized
    branch state. Offset decay and the short transition ramp are preserved.
    Future PC mean/scale MUST come from the origin-frozen fitting callback.
    """
    dyn = np.asarray(pcs_dyn)
    edyn = np.asarray(eps_dyn)
    if dyn.ndim != 3 or dyn.shape != edyn.shape:
        raise ValueError("dynamic PC and epsilon paths must have shape (M,H,K)")
    if "forecast_mean_scale" not in pack:
        raise ValueError("Origin-frozen forecast_mean_scale callback is required")
    M, H, K = dyn.shape
    origin = int(origin)
    eps = np.asarray(pack["eps_all"])
    doy = np.asarray(pack["doy"])
    idx = origin + np.arange(1, H + 1)
    if idx[-1] >= len(doy):
        raise ValueError("forecast extends beyond available calendar")
    mean, scale = pack["forecast_mean_scale"](origin, idx)
    mean, scale = np.asarray(mean), np.asarray(scale)
    if mean.shape != (H, K) or scale.shape != (H, K) or np.any(scale <= 0):
        raise ValueError("bad forecast mean/scale shape or nonpositive scale")
    tau = tau_at_doy(doy[origin], tau_spec)
    rng = np.random.default_rng(int(seed))
    branches = branch_leads(rng.random(M), tau, H, int(_cfg(cfg, "hybrid_branch_min_lead", 7)))
    out = dyn.copy()
    eout = edyn.copy()
    donors = np.full(M, -1, dtype=int)
    ramp = max(0, int(_cfg(cfg, "hybrid_branch_ramp", 5)))
    decay = max(1, int(_cfg(cfg, "hybrid_branch_offset_decay", 18)))
    pool_cache = {}
    for m, B in enumerate(branches):
        B = int(B)
        if B >= H:
            continue
        rem = H - B
        if B not in pool_cache:
            candidates = eligible_donor_states(pack["train_idx"], rem, len(eps), pack.get("dates"))
            pool_cache[B] = seasonal_pool(candidates, doy, int(doy[origin + B]), cfg)
        state = edyn[m, B - 1] if B else eps[origin]
        donor = _nearest_donor(pool_cache[B], eps, state, cfg, rng)
        donors[m] = donor
        delta = state - eps[donor]
        lam = np.maximum(1.0 - np.arange(1, rem + 1) / decay, 0)[:, None]
        continuation = eps[donor + 1:donor + rem + 1] + lam * delta
        ramp_n = min(ramp, rem)
        if ramp_n:
            beta = 1.0 - np.arange(1, ramp_n + 1) / (ramp_n + 1)
            continuation[:ramp_n] = beta[:, None] * edyn[m, B:B + ramp_n] + (1 - beta[:, None]) * continuation[:ramp_n]
        eout[m, B:] = continuation
        out[m, B:] = mean[B:] + scale[B:] * continuation
    if return_audit:
        return out, eout, {"branch_leads": branches, "donor_states": donors}
    return out, eout


def _simulate_origin(pack, cfg, origin, base_models, seed, n_mc=None, H=None):
    if 'M3_common' in base_models:
        names = [m for m in base_models if m != 'M3_common']
        pcs, eps = _simulate_origin(pack, cfg, origin, names, seed, n_mc, H)
        if pack.get('m3_common') is None:
            raise ValueError('M3_common needs a saved matched calibration')
        config = _namespace(cfg)
        config.innovation_floor_frac_m3 = config.innovation_floor_frac_m2
        config.m3_sigma_cap_enable = config.m2_sigma_cap_enable
        config.m3_sigma_cap_mult = config.m2_sigma_cap_mult
        config.short_horizon_inflate_models = [m for m in config.short_horizon_inflate_models if m != 'M3']
        config.persistence_blend_models = [m for m in config.persistence_blend_models if m != 'M3']
        if 'M2' in config.persistence_blend_models:
            config.persistence_blend_models.append('M3')
        other = dict(pack)
        other.update(pack['m3_common'])
        other['_diagnostic_model'] = 'M3_common'
        other['gamma_gru'] = other['gamma_gru_m3']
        other['Lcorr_gru'] = other['Lcorr_gru_m3']
        # Include the same names/order to share the simulation RNG stream.
        cp, ce = _simulate_origin(other, config, origin, names, seed, n_mc, H)
        pcs['M3_common'], eps['M3_common'] = cp['M3'], ce['M3']
        return pcs, eps
    from rwg_stage1.simulation import simulate_paths_models, simulate_paths_models_torch_mc_batched
    names = list(base_models)
    if any(n not in ("M1", "M2", "M3") for n in names):
        raise ValueError("Only M1/M2/M3 are dynamic base model names")
    if "M3" in names and pack.get("gru") is None:
        raise ValueError("M3 was requested but no GRU was fitted; refusing silent substitution")
    if "forecast_mean_scale" not in pack:
        raise ValueError("Origin-frozen forecast_mean_scale callback is required")
    config = _namespace(cfg)
    config.seed = int(seed)
    H = int(_cfg(cfg, "H_max", 120) if H is None else H)
    n_mc = int(_cfg(cfg, "n_mc", 100) if n_mc is None else n_mc)
    np_state = np.random.get_state()
    try:
        np.random.seed(int(seed))
        if _cfg(cfg, "use_torch_sim", False):
            import torch
            device = str(_cfg(cfg, "torch_sim_device", _cfg(cfg, "torch_device", "cpu")))
            cuda_devices = [torch.device(device).index or 0] if device.startswith("cuda") else []
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(int(seed))
                if cuda_devices:
                    torch.cuda.manual_seed_all(int(seed))
                sim = simulate_paths_models_torch_mc_batched(pack, config, origins=[int(origin)], model_names=names,
                                                            Hmax_override=H, n_mc_override=n_mc)
        else:
            sim = simulate_paths_models(pack, config, origins=[int(origin)], model_names=names,
                                        Hmax_override=H, n_mc_override=n_mc)
    finally:
        np.random.set_state(np_state)
    if bool(_cfg(cfg, 'record_forecast_diagnostics', False)) and 'M3' in names:
        for lead, counts in enumerate(sim['scale_diagnostics'], 1):
            pack.setdefault('_scale_diagnostics', []).append(dict(origin_t=int(origin),
                model=pack.get('_diagnostic_model', 'M3'), horizon=lead,
                n_scales=int(counts[0]), head_bound_count=int(counts[1]),
                floor_count=int(counts[2]), cap_count=int(counts[3]),
                ratio_lower_count=int(counts[4]), ratio_upper_count=int(counts[5])))
    return ({n: np.asarray(sim["pcs_paths"][n][0]) for n in names},
            {n: np.asarray(sim["eps_paths"][n][0]) for n in names})


def _marginal_mix(pcs_dyn, pack, cfg, origin, tau_spec, seed):
    """Independent lead-wise dynamic/raw-climatology mixture control.

    Unlike the proposed hybrid, this control has no nearest-state donor,
    contiguous continuation, state offset, or transition ramp. Its dynamic
    membership probability equals the corrected branch survival function.
    """
    out = np.array(pcs_dyn, copy=True)
    M, H, _ = out.shape
    tau = tau_at_doy(pack["doy"][origin], tau_spec)
    protected = int(_cfg(cfg, "hybrid_branch_min_lead", 7))
    rng = np.random.default_rng(int(seed))
    for h in range(1, H + 1):
        probability = math.exp(-max(0, h - protected) / tau)
        replace = rng.random(M) >= probability
        if not replace.any():
            continue
        pool = seasonal_pool(pack["train_idx"], pack["doy"], int(pack["doy"][origin + h]), cfg)
        donor = rng.choice(pool, size=int(replace.sum()), replace=True)
        out[replace, h - 1] = np.asarray(pack["PCsK_all"])[donor]
    return out


def forecast_origin(pack, cfg, origin, base_models, tau_specs, seed):
    """Return dynamic/hybrid PC trajectories, each shape (members,H,K)."""
    pcs, eps = _simulate_origin(pack, cfg, origin, base_models,
                                stable_seed(seed, "dynamic", int(origin)))
    outputs = dict(pcs)
    if not _cfg(cfg, "hybrid_enable", True):
        return outputs
    for name in base_models:
        if name not in tau_specs:
            raise ValueError(f"Missing fitted tau specification for {name}")
        outputs[f"Hybrid_{name}"] = build_hybrid(pcs[name], eps[name], pack, cfg, origin, tau_specs[name],
            stable_seed(seed, "hybrid", name, int(origin)))[0]
        if _cfg(cfg, "hybrid_shuffle_control", False):
            # A member-label permutation preserves the ENTIRE multivariate
            # ensemble at each lead, including cross-cell dependence after
            # field reconstruction. Independent permutations across leads
            # remove the model's original temporal member correspondence.
            # The observation and origin state are not altered.
            hybrid = outputs[f"Hybrid_{name}"]
            shuffled = np.empty_like(hybrid)
            shuffle_rng = np.random.default_rng(stable_seed(seed, "hybrid_shuffle", name, int(origin)))
            for lead in range(hybrid.shape[1]):
                shuffled[:, lead] = hybrid[shuffle_rng.permutation(hybrid.shape[0]), lead]
            outputs[f"HybridShuffled_{name}"] = shuffled
        if _cfg(cfg, "hybrid_build_legacy_compare", False) or _cfg(cfg, "marginal_mix_enable", False):
            outputs[f"MarginalMix_{name}"] = _marginal_mix(pcs[name], pack, cfg, origin, tau_specs[name],
                                                         stable_seed(seed, "marginal", name, int(origin)))
    return outputs


def _cyclic_grid_optimize(loss, logtau, smooth):
    """Exact finite-grid minimum of sum losses + cyclic first-difference penalty."""
    B, J = loss.shape
    if B == 1:
        return np.asarray([int(np.argmin(loss[0]))])
    edge = float(smooth) * (logtau[:, None] - logtau[None, :]) ** 2
    best_cost = np.inf
    best_path = None
    for start in range(J):
        dp = np.full(J, np.inf)
        dp[start] = loss[0, start]
        backs = []
        for b in range(1, B):
            transitions = dp[:, None] + edge
            prev = np.argmin(transitions, axis=0)
            dp = transitions[prev, np.arange(J)] + loss[b]
            backs.append(prev)
        costs = dp + edge[:, start]
        end = int(np.argmin(costs))
        if costs[end] < best_cost:
            best_cost = float(costs[end])
            path = [end]
            for prev in backs[::-1]:
                path.append(int(prev[path[-1]]))
            best_path = np.asarray(path[::-1])
    return best_path


def _score_native(pcs, pack, origin, horizons, weights, cells, pair_i, pair_j, cfg):
    basis = np.asarray(pack["VtK"])[:, cells]
    center = np.asarray(pack["mu_tr"])[cells]
    target = int(origin) + np.asarray(horizons)
    try:
        grid_mean = pack["origin_grid_mean"](int(origin), target, cells=cells)
    except TypeError:
        grid_mean = np.asarray(pack["origin_grid_mean"](int(origin), target))[:, cells]
    result = energy = vario = 0.0
    for j, (h, weight) in enumerate(zip(horizons, weights)):
        ensemble = center + grid_mean[j] + pcs[:, int(h) - 1] @ basis
        truth = np.asarray(pack["Y"])[int(origin) + int(h), cells]
        es = float(np.linalg.norm(ensemble - truth, axis=1).mean() - 0.5 * cdist(ensemble, ensemble).mean())
        if len(pair_i):
            dif_obs = np.abs(truth[pair_i] - truth[pair_j]) ** .5
            dif_sim = (np.abs(ensemble[:, pair_i] - ensemble[:, pair_j]) ** .5).mean(axis=0)
            vs = float(np.mean((dif_sim - dif_obs) ** 2))
        else:
            vs = 0.0
        energy += float(weight) * es
        vario += float(weight) * vs
    result = float(_cfg(cfg, "hybrid_tau_obj_w_energy", 1)) * energy + float(_cfg(cfg, "hybrid_tau_obj_w_vario", .5)) * vario
    return float(result), float(energy), float(vario)


def fit_tau(pack_inner, cfg, validation_origins, base_models, seed):
    """Tune the ACTUAL deployed hybrid on an inner chronological holdout.

    Origin updates use observations available through that origin, but donors,
    PCA, preprocessing, mean/scale, covariance and dynamic parameters belong
    to pack_inner's earlier training interval. ES uses raw observed fields on
    one fixed cell subset, not each representation's own projected truth.
    VS uses a fixed uniform pair subset to bound memory/time. Output rows
    retain every model/origin/candidate loss for reproducibility.
    """
    origins = np.unique(np.asarray(validation_origins, dtype=int))
    H = int(_cfg(cfg, "H_max", 120))
    if not len(origins):
        raise ValueError("Cannot fit hybrid tau without held-out validation origins")
    train = np.asarray(pack_inner["train_idx"], dtype=int)
    if origins.min() <= train.max():
        raise ValueError("Tau validation origins must follow the entire inner training interval")
    if "Y" not in pack_inner or "origin_grid_mean" not in pack_inner:
        raise ValueError("Native-field tau fitting requires Y and origin_grid_mean")
    if origins.max() + H >= len(pack_inner["Y"]):
        raise ValueError("Tau validation forecast exceeds the available observations")
    grid = np.asarray(_cfg(cfg, "hybrid_tau_grid", (30, 60, 90, 120, 180, 360, 720)), dtype=float)
    if np.any(~np.isfinite(grid)) or np.any(grid <= 0) or not len(grid):
        raise ValueError("tau candidate grid must be finite and positive")
    grid = np.unique(grid)
    B = int(_cfg(cfg, "hybrid_tau_n_bins", 24))
    if B < 1:
        raise ValueError("hybrid_tau_n_bins must be positive")
    horizons = np.asarray([int(h) for h in _cfg(cfg, "horizons", (7, 14, 30, 60, 90, 120))
                           if int(_cfg(cfg, "hybrid_tau_fit_h_min", 7)) <= int(h) <= H], dtype=int)
    if not len(horizons):
        raise ValueError("No tau-fitting horizon meets hybrid_tau_fit_h_min")
    weight_mode = str(_cfg(cfg, "hybrid_tau_horizon_weight", "sqrt"))
    if weight_mode == "sqrt":
        weights = np.sqrt(horizons.astype(float))
    elif weight_mode in ("linear", "h"):
        weights = horizons.astype(float)
    elif weight_mode in ("uniform", "equal"):
        weights = np.ones(len(horizons))
    else:
        raise ValueError(f"Unsupported horizon weighting: {weight_mode}")
    weights /= weights.sum()
    D = np.asarray(pack_inner["Y"]).shape[1]
    rng = np.random.default_rng(stable_seed(seed, "tau_score_geometry"))
    cells = np.sort(rng.choice(D, min(D, int(_cfg(cfg, "hybrid_tau_fit_pixel_subset", 512))), replace=False))
    pi, pj = np.triu_indices(len(cells), 1)
    max_pairs = int(_cfg(cfg, "hybrid_tau_fit_max_pairs", 2048))
    if len(pi) > max_pairs:
        take = rng.choice(len(pi), max_pairs, replace=False)
        pi, pj = pi[take], pj[take]
    row_bins = np.floor((np.asarray(pack_inner["doy"])[origins] - 1) / 366 * B).astype(int) % B
    losses = {name: np.zeros((len(origins), len(grid))) for name in base_models}
    rows = []
    cached_dynamic = []
    fit_mc = int(_cfg(cfg, "hybrid_fit_n_mc", 30))
    for oi, origin in enumerate(origins):
        pcs, eps = _simulate_origin(pack_inner, cfg, int(origin), base_models,
            stable_seed(seed, "tau_dynamic", int(origin)), n_mc=fit_mc, H=H)
        cached_dynamic.append((pcs, eps))
        for name in base_models:
            # Fixed RNG per origin/model across candidates supplies common
            # branch uniforms; tau changes the deployed branch law itself.
            draw_seed = stable_seed(seed, "tau_branch", name, int(origin))
            for j, tau in enumerate(grid):
                paths = build_hybrid(pcs[name], eps[name], pack_inner, cfg, int(origin), float(tau), draw_seed)[0]
                score, es, vs = _score_native(paths, pack_inner, int(origin), horizons, weights, cells, pi, pj, cfg)
                if not np.isfinite(score):
                    raise ValueError(f"Nonfinite validation objective: {name}, origin {origin}, tau {tau}")
                losses[name][oi, j] = score
                rows.append({"model": name, "origin": int(origin), "doy": int(pack_inner["doy"][origin]),
                    "bin": int(row_bins[oi]), "tau": float(tau), "objective": score,
                    "energy": es, "variogram": vs, "stage": "candidate", "n_mc": fit_mc})
    default = float(_cfg(cfg, "hybrid_tau_default", 120))
    smooth = float(_cfg(cfg, "hybrid_tau_smooth_lambda", 5))
    ridge = float(_cfg(cfg, "hybrid_tau_default_ridge", .15))
    logtau = np.log(grid)
    specs = {}
    for name in base_models:
        loss_bins = np.zeros((B, len(grid)))
        counts = np.bincount(row_bins, minlength=B)
        for b in range(B):
            if counts[b]:
                loss_bins[b] = losses[name][row_bins == b].mean(axis=0)
        loss_bins += ridge * (logtau - math.log(default)) ** 2
        chosen = _cyclic_grid_optimize(loss_bins, logtau, smooth)
        spec = {"mode": "doy_bins", "n_bins": B, "tau_bins": grid[chosen].tolist(),
            "interp": bool(_cfg(cfg, "hybrid_tau_interp", False)), "default": default,
            "tau_grid": grid.tolist(), "smooth_lambda": smooth, "default_ridge": ridge,
            "bin_counts": counts.tolist(), "fit_kind": "actual_deployed_branching_inner_holdout",
            "target": "raw_observed_temperature", "score_cells": cells.tolist(),
            "variogram_pair_local_i": pi.tolist(), "variogram_pair_local_j": pj.tolist(),
            "horizons": horizons.tolist(), "horizon_weights": weights.tolist(),
            "energy_weight": float(_cfg(cfg, "hybrid_tau_obj_w_energy", 1)),
            "variogram_weight": float(_cfg(cfg, "hybrid_tau_obj_w_vario", .5)),
            "n_mc": fit_mc, "training_end_index": int(train.max()),
            "validation_origins": origins.tolist(),
            "branch_survival": "1 if h<=min_lead else exp(-(h-min_lead)/tau)",
            "alpha_clip_applied": False,
            "objective_definition": "sum over populated bins of mean origin loss + ridge*sum_b(log(tau_b)-log(default))^2 + smooth*sum_b(log(tau_b)-log(tau_(b+1)))^2; origin loss = horizon-weighted [energy_weight*raw-field ES + variogram_weight*mean fixed-pair VS(p=0.5)]"}
        # Score the FINAL deployed seasonal spec, including any requested
        # interpolation. This stage is never a marginal-mixture surrogate.
        final_scores = []
        for oi, origin in enumerate(origins):
            pcs, eps = cached_dynamic[oi]
            paths = build_hybrid(pcs[name], eps[name], pack_inner, cfg, int(origin), spec,
                                stable_seed(seed, "tau_branch", name, int(origin)))[0]
            score, es, vs = _score_native(paths, pack_inner, int(origin), horizons, weights, cells, pi, pj, cfg)
            final_scores.append(score)
            rows.append({"model": name, "origin": int(origin), "doy": int(pack_inner["doy"][origin]),
                "bin": int(row_bins[oi]), "tau": tau_at_doy(pack_inner["doy"][origin], spec),
                "objective": score, "energy": es, "variogram": vs, "stage": "deployed_seasonal_spec", "n_mc": fit_mc})
        spec["deployed_validation_mean_objective"] = float(np.mean(final_scores))
        specs[name] = spec
    return specs, rows

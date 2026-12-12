"""Descriptive EOF/reconstruction/time-series diagnostics, never fit selection.

Test diagnostics transform observations using already TRAIN-fitted parameters.
They are retrospective diagnostics, not origin-available predictions. Geometric
PC associations do not identify physical atmospheric mechanisms.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from .common import write_json


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if len(x) < 3 or np.std(x) <= 1e-14 or np.std(y) <= 1e-14:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _acf_at_lag(values, indices, lag):
    """Pearson lag correlation using only pairs actually lag days apart."""
    idx = np.asarray(indices, int)
    later = idx[np.isin(idx-lag, idx)]
    return _corr(values[later], values[later-lag]), int(len(later))


def _grid_mean(pack, indices, cells):
    fn = _get(pack, "train_grid_mean")
    if fn is None:
        return np.zeros((len(indices), len(cells)))
    try:
        mean = fn(indices, cells=cells)
    except TypeError as exc:
        if "cells" not in str(exc):
            raise
        mean = np.asarray(fn(indices))[:, cells]
    return np.asarray(mean, float)


def _geometric_masks(data, H, W):
    """Use genuine geographic coordinates when present; otherwise array halves."""
    D = H*W
    masks = {"domain_mean": np.ones(D)}
    for coord_key, n, axis, plain, geo in [("lat", H, 0, "upper_index_rows_minus_lower_index_rows", "north_minus_south"), ("lon", W, 1, "upper_index_columns_minus_lower_index_columns", "east_minus_west")]:
        coord = _get(data, coord_key, _get(data, "latitude" if axis == 0 else "longitude"))
        values = None
        if coord is not None:
            arr = np.asarray(coord)
            if arr.shape == (H, W) or arr.size == D:
                values = arr.reshape(-1)
            elif arr.shape == (n,):
                values = np.broadcast_to(arr[:, None] if axis == 0 else arr[None, :], (H, W)).reshape(-1)
        if values is not None and np.isfinite(values).all() and np.ptp(values) > 0:
            split, label = values > np.median(values), geo
        elif n > 1:
            grid = np.indices((H, W))[axis].reshape(-1)
            split, label = grid >= n//2, plain
        else:
            continue
        if np.any(split) and np.any(~split):
            masks[label] = split.astype(float)/split.sum() - (~split).astype(float)/(~split).sum()
    masks["domain_mean"] /= D
    return masks


def _leading_basis(field, k, cfg):
    """Small CPU exact SVD; large CPU/GPU truncated SVD; exact full trace."""
    x = np.asarray(field, dtype=np.float32)
    x -= np.asarray(x, dtype=np.float64).mean(axis=0).astype(np.float32)
    trace = float(np.sum(np.square(x, dtype=np.float64))/(len(x)-1))
    n = min(k+1, *x.shape)
    device = str(_get(cfg, "pca_device", "cpu"))
    if device.startswith("cuda"):
        import torch
        if torch.cuda.is_available():
            with torch.random.fork_rng():
                torch.manual_seed(int(_get(cfg, "seed", 123)))
                xt = torch.from_numpy(x).to(device)
                q = min(n+10, *x.shape)
                _, s, v = torch.pca_lowrank(xt, q=q, center=False, niter=7)
                return v[:, :n].T.cpu().numpy(), s[:n].cpu().numpy()**2/(len(x)-1), trace, "torch randomized SVD; 7 power iterations; +10 oversampling"
    if min(x.shape) <= 128:
        _, s, v = np.linalg.svd(x, full_matrices=False)
        method = "exact SVD"
    else:
        from sklearn.utils.extmath import randomized_svd
        _, s, v = randomized_svd(x, n_components=n, n_oversamples=10, n_iter=7, random_state=int(_get(cfg, "seed", 123)))
        method = "CPU randomized SVD; 7 power iterations; +10 oversampling"
    return v[:n], s[:n]**2/(len(x)-1), trace, method


def _stability(data, pack, cfg, spec, out):
    selected = spec.get("id") in {"raw_t_k4", "anomaly_t_k4"}
    if not bool(_get(cfg, "eof_stability_enable", True)) or not selected:
        write_json(out/"subspace_stability_status.json", {"status": "not_requested", "scope": "only raw_t_k4 and anomaly_t_k4 when eof_stability_enable is true"})
        return
    dates = np.asarray(_get(data, "dates")).astype("datetime64[D]")
    tr = np.asarray(_get(pack, "train_idx"), int)
    Y, V = np.asarray(_get(data, "Y")), np.asarray(_get(pack, "VtK"))
    years = dates.astype("datetime64[Y]").astype(int)+1970
    length, step = int(_get(cfg, "eof_stability_block_years", 20)), int(_get(cfg, "eof_stability_step_years", 10))
    if length < 1 or step < 1:
        raise ValueError("stability window and step years must be positive")
    rows = []
    for year in range(int(years[tr[0]]), int(years[tr[-1]])+1, step):
        start, end = np.datetime64(f"{year:04d}-01-01"), np.datetime64(f"{year+length:04d}-01-01")
        if start < dates[tr[0]] or end > dates[tr[-1]]+np.timedelta64(1, "D"):
            continue
        ids = tr[(dates[tr] >= start) & (dates[tr] < end)]
        if len(ids) < 2:
            continue
        x = np.array(Y[ids], dtype=np.float32, copy=True)
        if spec.get("pca_mode", "raw") == "anomaly":
            from rwg_stage1 import core
            doy = np.asarray(_get(data, "doy"))[ids]
            design = np.column_stack([np.ones(len(ids)), core._harmonics(doy, int(_get(cfg, "n_harm", 6)))])
            # Every subwindow refits its own calendar mean; no full-train mean is used.
            coef = core._ridge_solve(design, x, float(_get(cfg, "ridge_mean", 1e-3)))
            for a in range(0, len(x), 256):
                x[a:a+256] -= design[a:a+256] @ coef
        basis, evals, trace, method = _leading_basis(x, len(V), cfg)
        k = min(len(V), len(basis))
        angles = np.degrees(subspace_angles(V[:k].T, basis[:k].T))
        gap = float(evals[k-1]-evals[k]) if len(evals) > k else np.nan
        row = dict(start_date=str(start), end_date_exclusive=str(end), n_days=len(ids), rank=k, max_principal_angle_degrees=float(np.max(angles)), mean_principal_angle_degrees=float(np.mean(angles)), projector_frobenius_distance=float(np.sqrt(2*np.sum(np.sin(np.radians(angles))**2))), total_covariance_trace=trace, retained_variance_fraction=float(evals[:k].sum()/trace) if trace > 0 else np.nan, boundary_eigenvalue_gap=gap, boundary_relative_eigenvalue_gap=gap/float(evals[k-1]) if evals[k-1] > 0 else np.nan, numerical_method=method)
        row.update({f"principal_angle_{j+1}_degrees": float(v) for j, v in enumerate(angles)})
        rows.append(row)
    pd.DataFrame(rows, columns=None if rows else ["start_date", "end_date_exclusive", "rank", "max_principal_angle_degrees"]).to_csv(out/"subspace_stability.csv", index=False)
    write_json(out/"subspace_stability_status.json", {"status": "completed" if rows else "insufficient_training_span", "n_windows": len(rows), "window_years": length, "step_years": step, "comparison": "subwindow EOF span against complete TRAIN EOF span; subwindows overlap", "interpretation": "descriptive span stability; not physical identification and not independent estimates", "anomaly_preprocessing": "seasonal harmonics separately refitted within every subwindow"})


def write_structural_diagnostics(data, pack, cfg, out_dir, spec):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Y, pcs = np.asarray(_get(data, "Y")), np.asarray(_get(pack, "PCsK_all"))
    V, mu = np.asarray(_get(pack, "VtK")), np.asarray(_get(pack, "mu_tr"))
    T, D = Y.shape
    H, W = int(_get(data, "H", 1)), int(_get(data, "W", D))
    if H*W != D or V.shape != (pcs.shape[1], D) or len(pcs) != T:
        raise ValueError("structural diagnostic array shapes are inconsistent")
    splits = {"train": np.asarray(_get(pack, "train_idx"), int), "test": np.asarray(_get(pack, "test_idx", []), int)}
    if np.intersect1d(splits["train"], splits["test"]).size:
        raise ValueError("train/test indices overlap")
    for ids in splits.values():
        if len(ids) and (ids.min() < 0 or ids.max() >= T):
            raise ValueError("invalid structural diagnostic split indices")
    masks = _geometric_masks(data, H, W)
    geometry = {key: np.empty(T, dtype=float) for key in masks}
    # Stream native original observations in time chunks; never allocate a second full field.
    for start in range(0, T, 256):
        observed = np.asarray(Y[start:start+256], float)
        for key, weights in masks.items():
            geometry[key][start:start+256] = observed @ weights
    reconstruction_rows, maps, associations = [], {}, []
    for split, ids in splits.items():
        if not len(ids):
            continue
        sse, error_sum = np.zeros(D), np.zeros(D)
        raw_sum, raw_sq = np.zeros(D), np.zeros(D)
        for start in range(0, len(ids), 256):
            ix = ids[start:start+256]
            obs = np.asarray(Y[ix], float)
            rec = _grid_mean(pack, ix, np.arange(D)) + mu + pcs[ix] @ V
            errors = rec-obs
            if not np.isfinite(errors).all():
                raise ValueError("nonfinite observed/reconstructed field in structural diagnostics")
            sse += (errors**2).sum(axis=0)
            error_sum += errors.sum(axis=0)
            raw_sum += obs.sum(axis=0)
            raw_sq += (obs**2).sum(axis=0)
        centered_ss = np.maximum(raw_sq-raw_sum**2/len(ids), 0).sum()
        maps[split+"_rmse"] = np.sqrt(sse/len(ids)).reshape(H, W)
        maps[split+"_bias"] = (error_sum/len(ids)).reshape(H, W)
        reconstruction_rows.append(dict(split=split, n_days=len(ids), n_cells=D, native_reconstruction_rmse=float(np.sqrt(sse.sum()/(len(ids)*D))), native_reconstruction_bias=float(error_sum.sum()/(len(ids)*D)), native_centered_sum_squares=float(centered_ss), reconstruction_sse=float(sse.sum()), native_reconstruction_fraction=float(1-sse.sum()/centered_ss) if centered_ss > 0 else np.nan, interpretation="retrospective rank-K reconstruction; not forecast skill"))
        for pc in range(pcs.shape[1]):
            for key, values in geometry.items():
                associations.append(dict(split=split, pc=pc+1, native_field_summary=key, pearson_r=_corr(pcs[ids, pc], values[ids]), n_days=len(ids), interpretation="descriptive geometric association; PC sign arbitrary; no physical mechanism inferred"))
    pd.DataFrame(reconstruction_rows).to_csv(out/"reconstruction_summary.csv", index=False)
    np.savez_compressed(out/"reconstruction_maps.npz", **maps, EOF_loadings=V.reshape((len(V), H, W)), train_idx=splits["train"], test_idx=splits["test"])
    pd.DataFrame(associations).to_csv(out/"pc_geometric_associations.csv", index=False)
    # Direct retained variance against full training-input trace, even if fit metadata missing.
    trace_sum, sum_centered = 0., np.zeros(D)
    tr = splits["train"]
    for start in range(0, len(tr), 256):
        ids = tr[start:start+256]
        x = np.asarray(Y[ids], float) - _grid_mean(pack, ids, np.arange(D)) - mu
        trace_sum += np.square(x).sum()
        sum_centered += x.sum(axis=0)
    centered_input_ss = max(float(trace_sum - (sum_centered @ sum_centered)/len(tr)), 0.)
    pc_eigenvalues = np.var(pcs[tr].astype(float), axis=0, ddof=1)
    pca_summary = {"pca_mode": spec.get("pca_mode", "raw"), "rank": len(V), "retained_pc_eigenvalues": pc_eigenvalues.tolist(), "total_training_input_covariance_trace": centered_input_ss/(len(tr)-1), "retained_variance_fraction": float(pc_eigenvalues.sum()*(len(tr)-1)/centered_input_ss) if centered_input_ss > 0 else None}
    existing = _get(pack, "pca_summary")
    source = out.parent/"fitted"/"pca_summary.json"
    if existing is None and source.exists():
        existing = json.loads(source.read_text())
    if existing is not None:
        pca_summary["fitting_summary"] = existing
    write_json(out/"explained_variance.json", pca_summary)
    acf, scales = [], []
    series = {"PC": pcs, "standardized_residual": _get(pack, "eps_all"), "innovation": _get(pack, "u_all")}
    scale_series = {"seasonal_pc_scale": _get(pack, "scale_hat"), "ewma_innovation_scale_pre_gamma": _get(pack, "sig_ew_all"), "gru_innovation_scale_pre_gamma": _get(pack, "sig_gru_all")}
    lags = [1, 3, 7, 14, 30, 60]
    dates = np.asarray(_get(data, "dates")).astype("datetime64[D]")
    months = dates.astype("datetime64[M]").astype(int)%12+1
    season = months%12//3
    for split, ids in splits.items():
        for name, values in series.items():
            if values is None:
                continue
            values = np.asarray(values)
            valid_ids = ids
            if name == "innovation":
                valid_ids = ids[ids >= int(_get(_get(pack, "varx", {}), "p", 1))]
            for pc in range(values.shape[1]):
                for lag in lags:
                    value, n = _acf_at_lag(values[:, pc], valid_ids, lag)
                    acf.append(dict(split=split, series=name, pc=pc+1, lag_days=lag, pearson_lag_correlation=value, n_index_pairs=n, retrospective=True))
        for name, values in scale_series.items():
            if values is None:
                continue
            values = np.asarray(values)
            for season_id, label in [(-1, "ALL"), (0, "DJF"), (1, "MAM"), (2, "JJA"), (3, "SON")]:
                ix = ids if season_id == -1 else ids[season[ids] == season_id]
                for pc in range(values.shape[1]):
                    a = values[ix, pc]
                    a = a[np.isfinite(a)]
                    if len(a):
                        scales.append(dict(split=split, series=name, season=label, pc=pc+1, n_values=len(a), mean=float(a.mean()), sd=float(a.std()), q05=float(np.quantile(a, .05)), median=float(np.median(a)), q95=float(np.quantile(a, .95)), retrospective=True))
    pd.DataFrame(acf).to_csv(out/"acf.csv", index=False)
    pd.DataFrame(scales).to_csv(out/"conditional_scale_summary.csv", index=False)
    write_json(out/"structural_metadata.json", {"experiment": spec, "test_use": "all test diagnostics are descriptive only and do not select or alter the fitted model", "reconstruction": "mu_tr + fixed training EOF projection + training-fitted calendar grid mean", "associations": "same native observations; raw correlations can reflect seasonality; neither causality nor physical mechanisms are identified", "geometry_summaries": list(masks), "lag_correlation": "Pearson correlation of exact lag-day index pairs within each split, not across the train/test boundary", "scale_semantics": "pre-gamma retrospective one-step EWMA/GRU scale, plus deterministic seasonal PC scale; not free-running forecast spread", "maps": "monotonic 1D latitude/longitude plotted north-up/east-right when supplied, else array row/column index axes; original temperature units; arbitrary EOF sign; saved arrays retain original order"})
    _stability(data, pack, cfg, spec, out)
    if bool(_get(cfg, "make_plots", True)):
        _plots(out, V.reshape((len(V), H, W)), maps, acf, data)
    return pd.DataFrame(reconstruction_rows)


def _plots(out, EOFs, maps, acf, data):
    from .verification import _draw_spatial
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(EOFs)
    cols, rows = min(4, n), int(np.ceil(n/min(4, n)))
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3.2*rows), squeeze=False, constrained_layout=True)
    bound = max(float(np.abs(EOFs).max()), 1e-12)
    for pc, ax in enumerate(axes.ravel()):
        if pc >= n:
            ax.set_visible(False)
            continue
        im = _draw_spatial(ax, EOFs[pc], data, cmap="RdBu_r", vmin=-bound, vmax=bound)
        ax.set_title(f"EOF {pc+1}; arbitrary sign")
    fig.colorbar(im, ax=[a for a in axes.ravel() if a.get_visible()], shrink=.8, label="EOF loading (common scale)")
    fig.savefig(out/"eof_loadings.png", dpi=130)
    plt.close(fig)
    splits = [s for s in ["train", "test"] if s+"_rmse" in maps]
    fig, axes = plt.subplots(len(splits), 2, figsize=(9, 3.4*len(splits)), squeeze=False, constrained_layout=True)
    rmse_bound = max(float(maps[s+"_rmse"].max()) for s in splits)
    bias_bound = max(max(float(np.abs(maps[s+"_bias"]).max()) for s in splits), 1e-12)
    for i, split in enumerate(splits):
        for j, metric in enumerate(["rmse", "bias"]):
            im = _draw_spatial(axes[i, j], maps[split+"_"+metric], data, cmap="viridis" if j == 0 else "RdBu_r", vmin=0 if j == 0 else -bias_bound, vmax=max(rmse_bound, 1e-12) if j == 0 else bias_bound)
            axes[i, j].set_title(f"{split.capitalize()} native reconstruction {metric.upper()}")
            fig.colorbar(im, ax=axes[i, j], label="Temperature units", fraction=.035)
    fig.savefig(out/"native_reconstruction.png", dpi=130)
    plt.close(fig)
    frame = pd.DataFrame(acf)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), constrained_layout=True)
    for ax, name in zip(axes, ["PC", "standardized_residual", "innovation"]):
        for (split, pc), group in frame[frame.series == name].groupby(["split", "pc"]):
            if pc > 4:
                continue
            ax.plot(group.lag_days, group.pearson_lag_correlation, marker="o", markersize=2.5, linestyle="-" if split == "train" else "--", label=f"{split} PC{pc}")
        ax.axhline(0, color="black", lw=.6)
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("Lag (days)")
        ax.set_ylabel("Lag correlation")
        ax.set_ylim(-1, 1)
        ax.legend(fontsize=6, ncol=2)
    fig.savefig(out/"time_series_lag_correlations.png", dpi=130)
    plt.close(fig)

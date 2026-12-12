"""Task orchestration, provenance, aligned forecast origins, and restart checks."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from .common import stable_seed, write_json, source_fingerprint, runtime_versions, numerical_runtime, jsonable

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def read_config(path):
    with open(path) as f:
        config = json.load(f)
    for key in ("regions", "folds", "experiments"):
        if not config.get(key):
            raise ValueError(f"Configuration needs a nonempty {key!r}")
    ids = [s["id"] for s in config["experiments"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Experiment ids must be unique")
    for spec in config["experiments"]:
        if spec["pca_mode"] not in {"raw", "anomaly"}:
            raise ValueError("pca_mode must be raw or anomaly")
        if not set(spec["base_models"]).issubset({"M1", "M2", "M3"}):
            raise ValueError("Unsupported base model")
    return config


def task_list(config):
    tasks = []
    for si, spec in enumerate(config["experiments"]):
        for region in config["regions"]:
            for fi, fold in enumerate(config["folds"]):
                tasks.append({"task_id": len(tasks), "experiment": spec["id"],
                              "spec_index": si, "region": region, "fold_index": fi,
                              "fold_id": str(fold.get("id", f"fold_{fi:02d}"))})
    return tasks


def make_cfg(config, spec, device):
    from rwg_stage1.config import CFG
    cfg = CFG()
    original = json.loads((PACKAGE_ROOT / "configs/original_effective.json").read_text())
    for k, v in original.items():
        setattr(cfg, k, v)
    for k, v in config.get("model", {}).items():
        setattr(cfg, k, v)
    for k, v in config.items():
        if k not in {"regions", "folds", "experiments", "model"}:
            setattr(cfg, k, v)
    cfg.seed = int(config.get("seed", 123))
    cfg.base_models = list(spec["base_models"])
    cfg.hybrid_bases = list(spec["base_models"])
    cfg.cov_mode = spec.get("cov_mode", "both")
    cfg.shock_dist = spec.get("shock_dist", "studentt")
    cfg.varx_target_max_lag_rule = spec.get("lag_rule", "descending")
    cfg.varx_target_max_lag_enable = cfg.varx_target_max_lag_rule != "flat"
    cfg.pca_device = device
    cfg.torch_device = device
    cfg.torch_sim_device = device
    cfg.use_torch_sim = bool(getattr(cfg, "use_torch_sim", True))
    cfg.strict_origin_covariates = True
    cfg.fail_on_m3_fallback = True
    cfg.resid_enable = False
    cfg.obs_noise_enable = False
    cfg.hybrid_tau_interp = False
    cfg.verification_map_horizons = list(config.get("map_horizons", [1, 7, 30, 120]))
    cfg.temporal_subset_size = int(config.get("temporal_pixel_subset", 64))
    return cfg


def validate_device(device, needs_m3):
    try:
        import torch
    except ImportError:
        if device.startswith("cuda") or needs_m3:
            raise RuntimeError("PyTorch is required for CUDA and M3. Install the appropriate wheel before running.")
        return
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false. Use --device cpu for a CPU run.")
    threads = max(1, int(os.environ.get("RWG_TORCH_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))))
    torch.set_num_threads(threads)


def load_data(data_dir, region, config):
    from rwg_stage1.io import load_region_npz, REGION_FILE_MAP
    from .covariates import load_covariates
    data = load_region_npz(str(data_dir), region)
    dates = np.asarray(data["dates"]).astype("datetime64[D]")
    if len(dates) < 2 or np.any(np.diff(dates).astype(int) != 1):
        raise ValueError(f"{region}: dates must be sorted, unique, and continuous daily observations")
    if not np.isfinite(data["Y"]).all():
        raise ValueError(f"{region}: temperature data contain nonfinite values; resolve missing cells/dates before fitting")
    path = Path(data_dir) / REGION_FILE_MAP[region]
    with np.load(path, allow_pickle=True) as archive:
        for outkey, aliases in [("latitude", ["latitude", "lat", "lats"]),
                                ("longitude", ["longitude", "lon", "lons"])]:
            for k in aliases:
                if k in archive:
                    data[outkey] = np.asarray(archive[k])
                    break
        data["units"] = str(np.asarray(archive["units"]).item()) if "units" in archive else "input temperature units"
    metadata_path = Path(data_dir)/config.get('region_metadata_file','region_metadata.json')
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text()).get(region,{})
        for key, size in [('latitude',data['H']),('longitude',data['W'])]:
            if key in metadata:
                values=np.asarray(metadata[key],float)
                if values.shape!=(size,) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid {key} in {metadata_path}: expected {size} original-order cell centers')
                data[key]=values
        data['units']=metadata.get('units',data['units'])
        data['metadata_sha256']=hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    covpath = Path(data_dir) / config.get("covariate_file", "covariates_monthly_merged.csv")
    need_cov = any(s.get("cov_mode", "both") != "none" for s in config["experiments"])
    if need_cov:
        raw, names, metadata = load_covariates(
            str(covpath), data["dates"],
            names=config.get("covariate_names"),
            release_lag_days=int(config.get("covariate_release_lag_days", 62)),
            availability_column=config.get("covariate_availability_column", "available_date"))
    else:
        raw, names, metadata = np.zeros((len(dates), 0)), [], {"mode": "none"}
    data["covariates"], data["covariate_names"], data["covariate_metadata"] = raw, names, metadata
    data["region"] = region
    data["input_path"] = str(path.resolve())
    data["input_stat"] = {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
    if covpath.exists():
        data["covariate_sha256"] = hashlib.sha256(covpath.read_bytes()).hexdigest()
    return data


def fold_indices(data, fold):
    dates = np.asarray(data["dates"]).astype("datetime64[D]")
    ts = np.datetime64(fold.get("train_start", str(dates[0])))
    te = np.datetime64(fold["train_end"])
    vs, ve = np.datetime64(fold["test_start"]), np.datetime64(fold["test_end"])
    if not (ts <= te < vs <= ve):
        raise ValueError("Fold requires train_start <= train_end < test_start <= test_end")
    if dates[0] > ts or dates[-1] < ve:
        raise ValueError(f"Data range {dates[0]} through {dates[-1]} does not cover requested fold {ts} through {ve}")
    tr = np.flatnonzero((dates >= ts) & (dates <= te))
    test = np.flatnonzero((dates >= vs) & (dates <= ve))
    if not len(tr) or not len(test):
        raise ValueError("Empty training or test block")
    return tr, test


def aligned_origins(start, end, horizon, stride, jitter, seed, min_history=60):
    """Indices are origins; all target days lie inside [start,end]."""
    lo = max(int(start), int(min_history))
    hi = int(end) - int(horizon)
    if hi < lo:
        raise ValueError("Evaluation interval cannot contain the requested full forecast horizon")
    rng = np.random.default_rng(seed)
    nominal = np.arange(lo, hi + 1, max(1, int(stride)))
    offsets = rng.integers(-int(jitter), int(jitter) + 1, size=len(nominal)) if jitter else np.zeros(len(nominal), int)
    return np.unique(np.clip(nominal + offsets, lo, hi)).astype(int)


def inner_origins(data, train, config, cfg, seed):
    val_days = int(config.get("validation_days", 1825))
    if len(train) < val_days + int(config.get("min_inner_train_days", 2920)):
        raise ValueError("Insufficient training observations for specified inner training and validation windows")
    inner = train[:-val_days]
    val = train[-val_days:]
    candidates = aligned_origins(val[0], val[-1], cfg.H_max,
                                 int(getattr(cfg, "hybrid_fit_stride", 7)), 0, seed)
    # Month-based seasons are used only for balanced origin selection, not fitting.
    months = pd.DatetimeIndex(data["dates"]).month.to_numpy()
    season = (months % 12) // 3
    rng = np.random.default_rng(seed)
    selected = []
    cap = int(config.get("inner_origins_per_season", 8))
    for s in range(4):
        pool = candidates[season[candidates] == s]
        if len(pool):
            selected.extend(rng.choice(pool, min(cap, len(pool)), replace=False).tolist())
    if not selected:
        raise ValueError("No inner validation origins")
    return inner, val, np.array(sorted(selected), dtype=int)


def final_inner_splits(data, train, config, cfg, seed):
    """Chronologically disjoint tau and PP target windows, both inside TRAIN."""
    if not config.get('postprocess_enable', False):
        fit, val, origins = inner_origins(data, train, config, cfg, seed)
        return fit, val, origins, np.empty(0, int)
    ncal = int(config['postprocess_validation_days'])
    if ncal <= cfg.H_max or len(train) <= ncal:
        raise ValueError('Postprocessing validation window cannot contain a full forecast')
    fit, tau_window, tau_origins = inner_origins(data, train[:-ncal], config, cfg, seed)
    pp_config = {**config, 'validation_days': ncal,
                 'inner_origins_per_season': config.get('postprocess_origins_per_season', 8)}
    _, pp_window, pp_origins = inner_origins(data, train, pp_config, cfg, stable_seed(seed, 'postprocess'))
    if not (fit[-1] < tau_origins.min() and tau_origins.max()+cfg.H_max < pp_window[0]
            and pp_origins.max()+cfg.H_max <= train[-1]):
        raise ValueError('Overlapping or invalid tuning/verification target windows')
    return fit, tau_window, tau_origins, pp_origins


def dynamic_providers(pack, origin, paths):
    horizon = next(iter(paths.values())).shape[1]
    target = np.arange(origin + 1, origin + horizon + 1)
    providers = {}
    for name, values in paths.items():
        values = np.asarray(values)
        if values.ndim != 3 or not np.isfinite(values).all():
            raise ValueError(f"Invalid coefficient forecast {name}")
        def provider(h, cells, values=values):
            cells = np.asarray(cells, dtype=int)
            try:
                gm = pack["origin_grid_mean"](origin, target[h - 1:h], cells=cells)[0]
            except TypeError:
                gm = pack["origin_grid_mean"](origin, target[h - 1:h])[0, cells]
            return gm[None, :] + pack["mu_tr"][cells][None, :] + values[:, h - 1] @ pack["VtK"][:, cells]
        providers[name] = provider
    return providers


def input_identity(data):
    return {"temperature_path": data["input_path"], "temperature_stat": data["input_stat"],
            "temperature_sha256": data.get('temperature_sha256'),
            "metadata_sha256": data.get('metadata_sha256'),
            "covariate_sha256": data.get("covariate_sha256"),
            "shape": list(data["Y"].shape), "first_date": str(data["dates"][0]),
            "last_date": str(data["dates"][-1])}


def run_task(config, task, data_dir, output_dir, device, resume=False):
    from .fitting import fit_fold
    from .forecasting import forecast_origin, fit_tau
    from .baselines import ClimatologyBaselines
    from .verification import Verifier
    spec = config["experiments"][task["spec_index"]]
    fold = config["folds"][task["fold_index"]]
    cfg = make_cfg(config, spec, device)
    base_models = list(spec['base_models'])
    if config.get('m3_common_control', False) and 'M3' in base_models:
        if 'M2' not in base_models:
            raise ValueError('M3_common requires M2 and M3 in the same experiment')
        base_models.append('M3_common')
    validate_device(device, "M3" in spec["base_models"])
    out = Path(output_dir) / spec["id"] / task["region"] / f"fold_{task['fold_index']:02d}"
    out.mkdir(parents=True, exist_ok=True)
    completed = out / "COMPLETED.json"
    data = load_data(data_dir, task["region"], config)
    preflight = Path(output_dir)/'PREFLIGHT.json'
    if preflight.exists():
        for item in json.loads(preflight.read_text())['inputs']:
            path = Path(item['path'])
            if path.stat().st_size != item['bytes'] or path.stat().st_mtime_ns != item['mtime_ns']:
                raise ValueError(f'Input changed after preflight: {path}')
            if item['path'] == data['input_path']:
                data['temperature_sha256'] = item['sha256']
    source_hash = source_fingerprint(PACKAGE_ROOT)
    runtime = runtime_versions()
    identity = {"config": config, "task": task, "inputs": input_identity(data), "source_sha256": source_hash,
                "device": device, "numerical_runtime": numerical_runtime(runtime)}
    fingerprint = hashlib.sha256(json.dumps(jsonable(identity), sort_keys=True).encode()).hexdigest()
    if completed.exists():
        previous = json.loads(completed.read_text())
        if resume and previous.get("fingerprint") == fingerprint:
            print(f"Already complete: {out}", flush=True)
            return
        raise RuntimeError(f"Output already completed with matching/different configuration: {out}. Use --resume for an identical run or a new output directory.")
    lock = out / "RUNNING.lock"
    try:
        lock_fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise RuntimeError(f"Task lock exists: {lock}. Confirm the previous job is stopped, then remove that lock before retrying.")
    os.write(lock_fd, f"pid={os.getpid()} hostname={os.environ.get('HOSTNAME', '')}\n".encode())
    os.close(lock_fd)
    started = time.time()
    try:
        write_json(out / "run_manifest.json", {**identity, "fingerprint": fingerprint,
                                               "runtime": runtime, "started_utc": pd.Timestamp.now(tz="UTC").isoformat()})
        write_json(out / "covariate_availability.json", data["covariate_metadata"])
        write_json(out/'grid_metadata.json',{k:data.get(k) for k in ['region','H','W','D','latitude','longitude','units']})
        train, test = fold_indices(data, fold)
        common_seed = stable_seed(cfg.seed, task["region"], task["fold_index"])
        origins = aligned_origins(test[0], test[-1], cfg.H_max, cfg.episode_stride,
                                  cfg.episode_jitter, stable_seed(common_seed, "origins"))
        if config.get("max_test_origins") is not None:
            origins = origins[:int(config["max_test_origins"])]
        inner_tr, inner_val, validation_origins, calibration_origins = final_inner_splits(
            data, train, config, cfg, stable_seed(common_seed, 'inner'))
        pixels = np.sort(np.random.default_rng(stable_seed(common_seed, "pixels")).choice(
            data["D"], size=min(int(cfg.pixel_subset), data["D"]), replace=False))
        np.save(out / "pixel_subset.npy", pixels)
        pd.DataFrame({"origin_t": origins, "origin_date": np.asarray(data["dates"])[origins]}).to_csv(out / "origins.csv", index=False)
        write_json(out / "split.json", {"outer": fold, "train_n": len(train), "test_n": len(test),
                                          "inner_train_end": str(data["dates"][inner_tr[-1]]),
                                          "validation_origins": validation_origins,
                                          "postprocess_origins": calibration_origins,
                                          "postprocess_targets_disjoint_from_tau_targets": True,
                                          "all_forecast_targets_within_test_end": True})
        print(f"[{task['task_id']}] {task['experiment']} {task['region']} fold {task['fold_index']}: inner fit", flush=True)
        inner_cfg = copy.deepcopy(cfg)
        inner_cfg.seed = stable_seed(common_seed, "fit")
        inner_cfg.n_mc = int(cfg.hybrid_fit_n_mc)
        inner_pack = fit_fold(data, inner_tr, inner_cfg, spec, out / "inner_fit")
        inner_pack.update(Y=data["Y"], data=data, test_idx=inner_val, pixel_subset=pixels,
                          region=task["region"], fold_id=task["fold_index"])
        inner_cfg = inner_pack.get("cfg", inner_cfg)
        tau_specs, tau_rows = fit_tau(inner_pack, inner_cfg, validation_origins,
                                      base_models, stable_seed(common_seed, "tau"))
        write_json(out / "hybrid_tau.json", tau_specs)
        pd.DataFrame(tau_rows).to_csv(out / "hybrid_tau_validation.csv", index=False)
        choices = inner_pack.get("choices", inner_pack.get("fit_choices"))
        calibration = {}
        if len(calibration_origins):
            from .postprocessing import fit_postprocessing
            print(f"[{task['task_id']}] independent native-field calibration", flush=True)
            cal_cells = np.sort(np.random.default_rng(stable_seed(common_seed, 'pp_cells')).choice(
                data['D'], min(int(config.get('postprocess_pixel_subset', 128)), data['D']), replace=False))
            calibration = fit_postprocessing(inner_pack, inner_cfg, calibration_origins,
                base_models, tau_specs, cal_cells, stable_seed(common_seed, 'postprocess'), out/'postprocessing')
        print(f"[{task['task_id']}] full training refit", flush=True)
        del inner_pack
        cfg.seed = stable_seed(common_seed, "fit")
        pack = fit_fold(data, train, cfg, spec, out / "fitted", frozen_choices=choices)
        pack.update(Y=data["Y"], data=data, test_idx=test, region=task["region"], fold_id=task["fold_index"])
        cfg = pack.get("cfg", cfg)
        if calibration:
            from .postprocessing import residual_variance
            residual_var = residual_variance(pack)
            np.save(out/'postprocessing'/'outer_residual_variance.npy', residual_var.astype(np.float32))
        from .structural import write_structural_diagnostics
        write_structural_diagnostics(data, pack, cfg, out / "structural", spec)
        baselines = ClimatologyBaselines(data, train, pack, cfg, stable_seed(common_seed, "climatology"))
        write_json(out / "baseline_fit.json", {**baselines.metadata, "seed": baselines.seed,
                   "time_center": baselines.time_center, "time_scale": baselines.time_scale,
                   "scale_floor": baselines.scale_floor})
        np.savez_compressed(out / "baseline_fit.npz", train_idx=baselines.train_idx,
                            mean_coef=baselines.mean_coef, logvar_coef=baselines.logvar_coef,
                            scale_normalizer=baselines.scale_normalizer)
        verifier = Verifier(data, pack, cfg, out, pixels, stable_seed(common_seed, "verification"))
        latent_dir = out / "coefficient_ensembles"
        latent_dir.mkdir(exist_ok=True)
        cfg.record_forecast_diagnostics = True
        pack['_scale_diagnostics'] = []
        for oi, origin in enumerate(origins):
            print(f"[{task['task_id']}] origin {oi + 1}/{len(origins)} {str(data['dates'][origin])[:10]}", flush=True)
            paths = forecast_origin(pack, cfg, int(origin), base_models, tau_specs,
                                    stable_seed(common_seed, "forecast", int(origin)))
            providers = dynamic_providers(pack, int(origin), paths)
            native, projected = baselines.providers(int(origin), int(cfg.n_mc), int(cfg.H_max))
            np.save(latent_dir / f"baseline_donors_{int(origin):06d}.npy", baselines.last_donor_starts)
            native.update(providers)
            projected.update(providers)
            if calibration:
                from .postprocessing import attach
                attach(native, projected, pack, int(origin), calibration, residual_var)
            verifier.add_origin(int(origin), native, projected)
            if bool(config.get("save_coefficient_ensembles", True)):
                np.savez_compressed(latent_dir / f"origin_{int(origin):06d}.npz",
                                    origin_t=np.array(origin), dates=data["dates"][origin + 1:origin + cfg.H_max + 1],
                                    **{k: np.asarray(v, np.float32) for k, v in paths.items()
                                       if not k.startswith(('HybridShuffled_', 'MarginalMix_'))})
        if pack['_scale_diagnostics']:
            pd.DataFrame(pack['_scale_diagnostics']).to_csv(out/'free_running_scale_diagnostics.csv', index=False)
        verifier.finalize()
        if source_fingerprint(PACKAGE_ROOT) != source_hash:
            raise RuntimeError("Source/config files changed while this task was running; rerun from a stable package into a clean output directory")
        write_json(out / "COMPLETED.json", {"status": "complete", "fingerprint": fingerprint,
                                            "task": task, "seconds": time.time() - started,
                                            "n_origins": len(origins), "source_sha256": source_hash})
        (out / "FAILED.json").unlink(missing_ok=True)
        print(f"Complete: {out}", flush=True)
    except Exception as exc:
        write_json(out / "FAILED.json", {"error": str(exc), "traceback": traceback.format_exc(),
                                         "task": task, "seconds": time.time() - started})
        raise
    finally:
        lock.unlink(missing_ok=True)


def check_data(config, data_dir):
    results = []
    for region in config["regions"]:
        data = load_data(data_dir, region, config)
        for fold in config["folds"]:
            fold_indices(data, fold)
        results.append({"region": region, "shape": list(data["Y"].shape),
                        "first_date": str(data["dates"][0]), "last_date": str(data["dates"][-1]),
                        "covariates": data["covariate_names"], "units": data["units"]})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["list-tasks", "check-data", "run-task", "run", "summarize"]:
        p = sub.add_parser(name)
        p.add_argument("--config", default=str(PACKAGE_ROOT / "configs/final_amarel.json"))
        if name in {"check-data", "run-task", "run"}:
            p.add_argument("--data-dir", required=True)
        if name in {"run-task", "run", "summarize"}:
            p.add_argument("--output-dir", required=True)
        if name in {"run-task", "run"}:
            p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
            p.add_argument("--resume", action="store_true")
        if name == "run-task":
            p.add_argument("--task-id", required=True, type=int)
        if name == "summarize":
            p.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    config = read_config(args.config)
    tasks = task_list(config)
    if args.command == "list-tasks":
        print(json.dumps(tasks, indent=2))
    elif args.command == "check-data":
        print(json.dumps(check_data(config, args.data_dir), indent=2))
    elif args.command == "summarize":
        from .reporting import summarize
        summarize(config, args.output_dir, allow_partial=args.allow_partial)
    else:
        if args.command == "run-task":
            if args.task_id < 0 or args.task_id >= len(tasks):
                parser.error(f"task-id must be in 0..{len(tasks)-1}")
            tasks = [tasks[args.task_id]]
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        # Per-task manifests avoid shared writes by simultaneous SLURM workers.
        for task in tasks:
            run_task(config, task, args.data_dir, args.output_dir, args.device, args.resume)


if __name__ == "__main__":
    main()

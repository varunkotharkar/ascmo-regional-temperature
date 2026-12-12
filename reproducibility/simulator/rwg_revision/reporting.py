"""Aggregate complete tasks and paired differences with shared calendar blocks."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import stable_seed, write_json


def horizon_band(h):
    h = int(h)
    if h == 1:
        return "1d"
    if h in [3, 7, 14]:
        return "3-14d"
    if h in [30, 60]:
        return "30-60d"
    if h in [90, 120]:
        return "90-120d"
    return f"{h}d"


def year_block_weights(years, repetitions, block_length, seed):
    """Circular moving blocks of origin years; weights shared across all tasks."""
    years = np.asarray(years, dtype=int)
    n = len(years)
    if not n:
        return np.zeros((0, 0))
    if n > 1 and np.any(np.diff(years) != 1):
        # Include unobserved years as zero-count blocks to preserve calendar spacing.
        raise ValueError("year_block_weights expects a complete consecutive year grid")
    rng = np.random.default_rng(seed)
    length = min(max(1, int(block_length)), n)
    weights = np.zeros((int(repetitions), n), dtype=np.float64)
    for b in range(int(repetitions)):
        starts = rng.integers(0, n, size=int(np.ceil(n / length)))
        sampled = ((starts[:, None] + np.arange(length)) % n).ravel()[:n]
        weights[b] = np.bincount(sampled, minlength=n)
    return weights


def paired_intervals(pairs, metrics, years, weights, group_columns):
    rows = []
    if pairs.empty:
        return pd.DataFrame()
    for key, group in pairs.groupby(group_columns, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        label = dict(zip(group_columns, key))
        for metric in metrics:
            left, right = metric + "_new", metric + "_reference"
            if left not in group or right not in group:
                continue
            ratio_metric = metric == 'persistence_ratio' and 'persistence_mse_baseline_new' in group
            root_metric = {'rmse': 'mse', 'regional_mean_rmse': 'regional_mean_mse'}.get(metric)
            if ratio_metric:
                left, right = 'persistence_mse_forecast_new','persistence_mse_forecast_reference'
            if root_metric and root_metric+'_new' in group:
                left, right = root_metric+'_new', root_metric+'_reference'
            new_values, ref_values = group[left].to_numpy(float), group[right].to_numpy(float)
            valid = np.isfinite(new_values) & np.isfinite(ref_values)
            if not valid.any():
                continue
            frame = pd.DataFrame({'year': group.loc[valid, 'origin_year'].to_numpy(int),
                                  'new': new_values[valid], 'ref': ref_values[valid]})
            counts = frame.groupby('year')['new'].count().reindex(years, fill_value=0).to_numpy()
            sn = frame.groupby('year')['new'].sum().reindex(years, fill_value=0).to_numpy()
            sr = frame.groupby('year')['ref'].sum().reindex(years, fill_value=0).to_numpy()
            denominator = weights @ counts
            active = denominator>0
            dn, dr = (weights@sn)[active]/denominator[active], (weights@sr)[active]/denominator[active]
            if ratio_metric:
                bn = group.loc[valid,'persistence_mse_baseline_new'].to_numpy(float)
                br = group.loc[valid,'persistence_mse_baseline_reference'].to_numpy(float)
                frame['bn'],frame['br'] = bn,br
                snb = frame.groupby('year')['bn'].sum().reindex(years,fill_value=0).to_numpy()
                srb = frame.groupby('year')['br'].sum().reindex(years,fill_value=0).to_numpy()
                dnb,drb = (weights@snb)[active]/denominator[active],(weights@srb)[active]/denominator[active]
                ok=(dnb>1e-12)&(drb>1e-12)
                draws=dn[ok]/dnb[ok]-dr[ok]/drb[ok]
                point=new_values[valid].mean()/bn.mean()-ref_values[valid].mean()/br.mean() if min(bn.mean(),br.mean())>1e-12 else np.nan
            elif root_metric and root_metric+'_new' in group:
                draws = np.sqrt(dn)-np.sqrt(dr)
                point = np.sqrt(new_values[valid].mean())-np.sqrt(ref_values[valid].mean())
            else:
                draws = dn-dr
                point = (new_values[valid]-ref_values[valid]).mean()
            enough_years = int((counts > 0).sum()) >= 4
            lo, hi = np.quantile(draws, [.025, .975]) if len(draws) and enough_years else (np.nan, np.nan)
            rows.append({**label, "metric": metric, "new_minus_reference": float(point),
                         "ci_lower": lo, "ci_upper": hi, "paired_n": int(valid.sum()),
                         "n_origin_years": int((counts > 0).sum()), "bootstrap_draws_used": len(draws),
                         "ci_status": "computed" if enough_years else "insufficient_calendar_years"})
    return pd.DataFrame(rows)


def _merge_pair(new, reference, keys, name):
    # Validate cardinality; no accidental many-to-many joining of overlapping folds.
    if new.duplicated(keys).any() or reference.duplicated(keys).any():
        raise ValueError(f"Duplicate pairing key for comparison {name}")
    result = new.merge(reference, on=keys, suffixes=("_new", "_reference"), validate="one_to_one")
    result["comparison"] = name
    if "origin_year" not in result:
        result["origin_year"] = result["origin_year_new"]
    result["band"] = result["horizon"].map(horizon_band)
    return result



def comparison_pairs(names):
    pairs = []
    for base in ['M1','M2','M3','M3_common']:
        hybrid = 'Hybrid_'+base
        pairs.extend((hybrid, ref) for ref in [base,'CLIM_ADJ','CLIM_RAW','MarginalMix_'+base,'HybridShuffled_'+base])
        pairs.append(('PP_'+hybrid, 'PP_HybridShuffled_'+base))
        for model in [base, hybrid]:
            pairs.extend([('PP_'+model, model), ('PP_'+model, 'CLIM_ADJ'),
                          ('PP_'+model, 'PP_CLIM_ADJ')])
    pairs += [('M3','M2'),('M3_common','M2'),('M3_common','M3'),
              ('Hybrid_M3_common','Hybrid_M2'),('PP_CLIM_ADJ','CLIM_ADJ')]
    return [(a,b) for a,b in pairs if a in names and b in names]

def summarize(config, output_dir, allow_partial=False):
    from .runner import task_list
    root = Path(output_dir)
    destination = root / "SUMMARY"
    destination.mkdir(parents=True, exist_ok=True)
    frames, temporal, states = [], [], []
    source_hashes = set()
    environments = set()
    for task in task_list(config):
        p = root / task["experiment"] / task["region"] / f"fold_{task['fold_index']:02d}"
        ok = (p / "COMPLETED.json").exists()
        states.append({**task, "complete": ok, "path": str(p)})
        if not ok:
            continue
        manifest = json.loads((p / "run_manifest.json").read_text())
        completion = json.loads((p / "COMPLETED.json").read_text())
        if manifest.get("config") != config or manifest.get("task") != task:
            raise ValueError(f"Saved configuration/task does not match requested summary: {p}")
        if manifest.get("fingerprint") != completion.get("fingerprint"):
            raise ValueError(f"Completion and provenance fingerprints disagree: {p}")
        source_hashes.add(manifest.get("source_sha256"))
        if None in source_hashes or len(source_hashes) != 1:
            raise ValueError("Cannot pool tasks produced by different or missing source versions; rerun into a clean output directory")
        if not manifest.get("numerical_runtime"):
            raise ValueError(f"Missing numerical environment identity: {p}")
        environments.add(json.dumps({"runtime": manifest["numerical_runtime"], "device": manifest.get("device")}, sort_keys=True))
        if len(environments) != 1:
            raise ValueError("Cannot pool tasks produced by different numerical dependency versions or CPU/CUDA backends")
        df = pd.read_csv(p / "scores_by_origin.csv")
        for k, v in [("experiment", task["experiment"]), ("region", task["region"]), ("fold", task["fold_index"])]:
            df[k] = v
        frames.append(df)
        tf = p / "temporal_scores_by_origin.csv"
        if tf.exists():
            ts = pd.read_csv(tf)
            ts["experiment"], ts["region"], ts["fold"] = task["experiment"], task["region"], task["fold_index"]
            temporal.append(ts)
    pd.DataFrame(states).to_csv(destination / "task_status.csv", index=False)
    missing = sum(not x["complete"] for x in states)
    if missing and not allow_partial:
        raise RuntimeError(f"{missing}/{len(states)} tasks incomplete. See SUMMARY/task_status.csv. Rerun/resume failed tasks; --allow-partial explicitly produces exploratory summaries.")
    if not frames:
        raise RuntimeError("No completed result tables found")
    data = pd.concat(frames, ignore_index=True)
    data["origin_year"] = pd.to_datetime(data["origin_date"]).dt.year
    data["band"] = data["horizon"].map(horizon_band)
    keys = ["experiment", "region", "fold", "model", "target", "origin_date", "horizon"]
    if data.duplicated(keys).any():
        raise ValueError("Duplicate experiment/region/fold/model/target/origin/horizon rows")
    data.to_csv(destination / "all_scores_by_origin.csv", index=False)
    metrics = [c for c in ["crps", "bias", "mse", "rmse", "width_90", "interval_score_90", "ensemble_variance", "energy", "variogram", "cov_90", "persistence_ratio",
                            "persistence_mse_forecast", "persistence_mse_baseline", "warm95_crps", "warm99_crps",
                            "max_crps", "min_crps"] if c in data]
    for grouping, name in [(["experiment", "target", "model", "horizon"], "scores_by_horizon"),
                            (["experiment", "target", "model", "band"], "scores_by_band"),
                            (["experiment", "region", "target", "model", "band"], "scores_by_region_band")]:
        summary = data.groupby(grouping, dropna=False)[metrics].mean().reset_index()
        if 'mse' in summary:
            summary['rmse'] = np.sqrt(summary['mse'])
        if 'ensemble_variance' in summary and 'mse' in summary:
            summary['spread_rmse_ratio'] = np.sqrt(summary['ensemble_variance']/summary['mse'])
        if 'persistence_ratio' in summary:
            summary['mean_origin_persistence_ratio'] = summary['persistence_ratio']
        if "persistence_mse_baseline" in summary:
            denominator = summary["persistence_mse_baseline"].to_numpy()
            summary["persistence_ratio_of_mean_mse"] = np.divide(summary["persistence_mse_forecast"], denominator,
                                                                 out=np.full(len(summary), np.nan), where=denominator > 1e-12)
            summary['persistence_ratio'] = summary['persistence_ratio_of_mean_mse']
        summary.to_csv(destination / f"{name}.csv", index=False)
        try:
            summary.to_latex(destination / f"{name}.tex", index=False, float_format="%.5g")
        except ImportError:
            pass
    min_year, max_year = int(data.origin_year.min()), int(data.origin_year.max())
    years = np.arange(min_year, max_year + 1)
    reps = int(config.get("bootstrap_B", 2000))
    length = int(config.get("bootstrap_year_block_length", 2))
    weights = year_block_weights(years, reps, length, stable_seed(config.get("seed", 123), "paired_bootstrap"))
    within = []
    pairing = ["region", "fold", "target", "origin_date", "horizon"]
    for experiment, sub in data.groupby("experiment"):
        names = set(sub.model)
        for newname, refname in comparison_pairs(names):
            paired = _merge_pair(sub[sub.model == newname], sub[sub.model == refname], pairing,
                                 f'{newname} minus {refname}')
            paired['experiment'] = experiment
            within.append(paired)
    if within:
        table = paired_intervals(pd.concat(within, ignore_index=True), metrics, years, weights,
                                  ["experiment", "target", "comparison", "band"])
        table.to_csv(destination / "paired_model_differences.csv", index=False)
    experiments = set(data.experiment)
    across = []
    # All variant contrasts are native-field contrasts on identical observations.
    if "raw_t_k4" in experiments:
        reference = data[(data.experiment == "raw_t_k4") & (data.target == "native")]
        for experiment in sorted(experiments - {"raw_t_k4"}):
            candidate = data[(data.experiment == experiment) & (data.target == "native")]
            for model in sorted(set(candidate.model) & set(reference.model)):
                if model.startswith("CLIM_"):
                    continue
                paired = _merge_pair(candidate[candidate.model == model], reference[reference.model == model],
                                     pairing, f"{experiment} minus raw_t_k4")
                paired["model"] = model
                across.append(paired)
    contrasts = [('raw_t_k12', 'raw_t_k8')]
    contrasts += [(f'anomaly_t_k{k}', f'raw_t_k{k}') for k in (8,12)]
    contrasts += [(f'raw_{name}_k8', 'raw_t_k8') for name in ('gaussian','nocov','nolagcap','pc1only')]
    for candidate_id, reference_id in contrasts:
        if not {candidate_id, reference_id} <= experiments:
            continue
        candidate = data[(data.experiment==candidate_id) & (data.target=='native')]
        reference = data[(data.experiment==reference_id) & (data.target=='native')]
        for model in sorted(set(candidate.model) & set(reference.model)):
            if 'CLIM_' in model:
                continue
            paired = _merge_pair(candidate[candidate.model==model], reference[reference.model==model],
                                 pairing, f'{candidate_id} minus {reference_id}')
            paired['model'] = model
            across.append(paired)
    if across:
        paired_intervals(pd.concat(across, ignore_index=True), metrics, years, weights,
                         ["comparison", "model", "band"]).to_csv(destination / "paired_experiment_differences_native.csv", index=False)
    if temporal:
        td = pd.concat(temporal, ignore_index=True)
        td["origin_year"] = pd.to_datetime(td["origin_date"]).dt.year
        if td.duplicated(keys).any():
            raise ValueError("Duplicate temporal experiment/region/fold/model/target/origin/horizon rows")
        td.to_csv(destination / "all_temporal_scores.csv", index=False)
        group = [c for c in ["experiment", "region", "target", "model"] if c in td]
        numeric = [c for c in td.select_dtypes(include=np.number).columns if c not in {"fold", "origin_t", "origin_year"}]
        tsummary = td.groupby(group, dropna=False)[numeric].mean().reset_index()
        if 'regional_mean_mse' in tsummary:
            tsummary['regional_mean_rmse'] = np.sqrt(tsummary['regional_mean_mse'])
        tsummary.to_csv(destination / 'temporal_scores_summary.csv', index=False)
        temporal_metrics = [c for c in ["regional_mean_path_energy", "regional_mean_rmse",
                            "regional_mean_increment_crps", "regional_mean_max_crps", "regional_mean_min_crps",
                            "warm95_longest_spell_crps", "warm99_longest_spell_crps"] if c in td]
        temporal_pairs = []
        for experiment, sub in td.groupby("experiment"):
            names = set(sub.model)
            for newname, refname in comparison_pairs(names):
                paired = _merge_pair(sub[sub.model==newname], sub[sub.model==refname], pairing,
                                     f'{newname} minus {refname}')
                paired['experiment'] = experiment
                temporal_pairs.append(paired)
        if temporal_pairs:
            paired_intervals(pd.concat(temporal_pairs, ignore_index=True), temporal_metrics, years, weights,
                             ["experiment", "target", "comparison", "horizon"]).to_csv(
                                 destination / "paired_temporal_differences.csv", index=False)
    write_json(destination / "summary_metadata.json", {
        "complete": missing == 0, "completed_tasks": len(frames), "expected_tasks": len(states),
        "weighting": "pooled origin-horizon rows; equal-cell within each score; folds are not independent",
        "bootstrap": "paired circular moving blocks of origin calendar years, shared jointly across regions, folds and comparisons",
        "year_block_length": length, "repetitions": reps,
        "source_sha256": next(iter(source_hashes)),
        "minimum_origin_years_for_intervals": 4,
        "cross_experiment_target": "native only; model-dependent projections not used to rank representations",
        "scope": "Intervals describe these evaluation years and are not independent-fold standard errors. Assess sensitivity to block length."})
    # A clear generated index, with no automatic claims of superiority.
    (destination / "READ_RESULTS.md").write_text(
        "# Revision results\n\n"
        f"Completed {len(frames)} of {len(states)} tasks. " + ("FULL SUITE.\n\n" if not missing else "PARTIAL EXPLORATORY OUTPUT.\n\n") +
        "- scores_by_band.csv / scores_by_horizon.csv: primary numerical tables, native and projected separately.\n"
        "- paired_model_differences.csv: within-experiment hybrid, parent, and climatology comparisons.\n"
        "- paired_experiment_differences_native.csv: anomaly/raw, Gaussian/t, covariate, lag, and rank contrasts on common native truth.\n"
        "- Per-task maps and spatial_scores.npz show cellwise verification; structural/ contains EOF/reconstruction diagnostics.\n"
        "- all_temporal_scores.csv evaluates trajectory coherence on the documented fixed cell subset.\n"
        "- paired_temporal_differences.csv includes the exact-marginal shuffled-hybrid control; intervals need at least four observed origin years.\n"
        "- Negative differences favor the new model for CRPS, energy, variogram and other lower-is-better scores. "
        "Coverage needs closeness to nominal, not a uniformly positive or negative difference.\n"
        "- Inspect validity, uncertainty, and regional variation before writing a reviewer response. These files do not assert that any method wins.\n")
    print(f"Summary written to {destination.resolve()}")

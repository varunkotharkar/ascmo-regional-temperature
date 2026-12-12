"""Small numerical/provenance checks for pairing, aggregation and fold boundaries."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rwg_revision import reporting, runner
from rwg_revision.common import runtime_versions, numerical_runtime


PAIR_KEYS = ['region', 'fold', 'target', 'origin_date', 'horizon']


def _pair_frame(values, years=range(2001, 2005)):
    years = list(years)
    return pd.DataFrame({
        'region': ['chicago'] * len(years), 'fold': [0] * len(years),
        'target': ['native'] * len(years),
        'origin_date': [f'{year}-06-01' for year in years],
        'origin_year': years, 'horizon': [7] * len(years),
        'crps': np.broadcast_to(values, (len(years),)),
    })


def _config(regions=('chicago',)):
    return {
        'seed': 42, 'bootstrap_B': 32, 'bootstrap_year_block_length': 2,
        'regions': list(regions),
        'folds': [{'id': 'fold_00', 'train_start': '1940-01-01', 'train_end': '2000-12-31',
                   'test_start': '2001-01-01', 'test_end': '2004-12-31'}],
        'experiments': [{'id': 'raw_t_k4', 'pca_mode': 'raw', 'rank': 4,
                         'base_models': ['M1'], 'cov_mode': 'none'}],
    }


def _write_task(root, config, task, source='source-A'):
    path = Path(root) / task['experiment'] / task['region'] / f"fold_{task['fold_index']:02d}"
    path.mkdir(parents=True)
    runtime = runtime_versions()
    manifest = {
        'config': deepcopy(config), 'task': task, 'source_sha256': source,
        'fingerprint': f"fingerprint-{task['task_id']}", 'runtime': runtime,
        'numerical_runtime': numerical_runtime(runtime), 'device': 'cpu',
    }
    (path / 'run_manifest.json').write_text(json.dumps(manifest))
    (path / 'COMPLETED.json').write_text(json.dumps({
        'fingerprint': manifest['fingerprint'], 'source_sha256': source, 'status': 'complete'}))
    point = {'M1': 3., 'Hybrid_M1': 1., 'HybridShuffled_M1': 1.,
             'MarginalMix_M1': 4., 'CLIM_RAW': 5., 'CLIM_ADJ': 2.}
    trajectory = {'M1': 4., 'Hybrid_M1': 2., 'HybridShuffled_M1': 5.,
                  'MarginalMix_M1': 6., 'CLIM_RAW': 7., 'CLIM_ADJ': 3.}
    rows, temporal = [], []
    for year in range(2001, 2005):
        for target in ('native', 'projected'):
            for model in point:
                fields = {'model': model, 'target': target, 'origin_date': f'{year}-06-01',
                          'origin_year': year, 'origin_t': (year-2001)*365+151}
                rows.append({**fields, 'horizon': 7, 'crps': point[model], 'energy': point[model] * 2})
                temporal.append({**fields, 'horizon': 120,
                                 'regional_mean_path_energy': trajectory[model],
                                 'warm95_longest_spell_crps': trajectory[model] * 2})
    pd.DataFrame(rows).to_csv(path / 'scores_by_origin.csv', index=False)
    pd.DataFrame(temporal).to_csv(path / 'temporal_scores_by_origin.csv', index=False)
    return path


def test_pairing_rejects_duplicates_in_either_side():
    new, reference = _pair_frame(1.), _pair_frame(3.)
    for left, right in ((pd.concat([new, new.iloc[:1]]), reference),
                        (new, pd.concat([reference, reference.iloc[:1]]))):
        with pytest.raises(ValueError, match='Duplicate pairing key'):
            reporting._merge_pair(left, right, PAIR_KEYS, 'new minus reference')


def test_pairing_sign_and_four_year_interval_guard():
    years = np.arange(2001, 2005)
    weights = reporting.year_block_weights(years, 64, 2, 11)
    paired = reporting._merge_pair(_pair_frame(1.), _pair_frame(3.), PAIR_KEYS, 'new minus reference')
    table = reporting.paired_intervals(paired, ['crps'], years, weights, ['comparison', 'band'])
    row = table.iloc[0]
    assert row['new_minus_reference'] == -2.
    assert row['ci_lower'] == row['ci_upper'] == -2.
    assert row['ci_status'] == 'computed'
    three = paired[paired.origin_year < 2004]
    short = reporting.paired_intervals(three, ['crps'], years, weights, ['comparison', 'band']).iloc[0]
    assert short['new_minus_reference'] == -2.
    assert short['n_origin_years'] == 3
    assert short['ci_status'] == 'insufficient_calendar_years'
    assert np.isnan(short['ci_lower']) and np.isnan(short['ci_upper'])


def test_shared_year_block_weights_reproducible_and_calendar_aware():
    years = np.arange(2001, 2009)
    a = reporting.year_block_weights(years, 20, 2, 88)
    b = reporting.year_block_weights(years, 20, 2, 88)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a.sum(axis=1), len(years))
    assert np.all(a >= 0)
    with pytest.raises(ValueError, match='consecutive year grid'):
        reporting.year_block_weights(np.array([2001, 2003]), 20, 2, 88)


def test_summary_rejects_saved_configuration_change(tmp_path):
    config = _config(); task = runner.task_list(config)[0]
    path = _write_task(tmp_path, config, task)
    manifest_path = path / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['config']['seed'] += 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='configuration/task'):
        reporting.summarize(config, tmp_path)


def test_summary_rejects_mixed_source_versions(tmp_path):
    config = _config(('chicago', 'houston'))
    for task, source in zip(runner.task_list(config), ('source-A', 'source-B')):
        _write_task(tmp_path, config, task, source)
    with pytest.raises(ValueError, match='source versions'):
        reporting.summarize(config, tmp_path)


def test_summary_rejects_mixed_numerical_versions(tmp_path):
    config = _config(('chicago', 'houston'))
    paths = [_write_task(tmp_path, config, task) for task in runner.task_list(config)]
    manifest_path = paths[1] / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['numerical_runtime']['numpy'] = 'different-version'
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='numerical dependency versions'):
        reporting.summarize(config, tmp_path)


def test_summary_rejects_completion_provenance_disagreement(tmp_path):
    config = _config(); path = _write_task(tmp_path, config, runner.task_list(config)[0])
    (path / 'COMPLETED.json').write_text(json.dumps({'fingerprint': 'different'}))
    with pytest.raises(ValueError, match='fingerprints disagree'):
        reporting.summarize(config, tmp_path)


def test_summary_emits_paired_temporal_shuffled_control(tmp_path):
    config = _config(); _write_task(tmp_path, config, runner.task_list(config)[0])
    reporting.summarize(config, tmp_path)
    temporal = pd.read_csv(tmp_path / 'SUMMARY/paired_temporal_differences.csv')
    rows = temporal[(temporal.comparison == 'Hybrid_M1 minus HybridShuffled_M1') &
                    (temporal.metric == 'regional_mean_path_energy')]
    assert set(rows.target) == {'native', 'projected'}
    np.testing.assert_array_equal(rows.new_minus_reference, -3.)
    np.testing.assert_array_equal(rows.ci_lower, -3.)
    np.testing.assert_array_equal(rows.ci_upper, -3.)
    assert (rows.n_origin_years == 4).all()
    marginal = pd.read_csv(tmp_path / 'SUMMARY/paired_model_differences.csv')
    controls = marginal[marginal.comparison == 'Hybrid_M1 minus HybridShuffled_M1']
    np.testing.assert_array_equal(controls.new_minus_reference, 0.)


def test_all_targets_stay_inside_fold_under_jitter():
    dates = np.arange(np.datetime64('2000-01-01'), np.datetime64('2003-01-01'), dtype='datetime64[D]')
    data = {'dates': dates}
    fold = {'train_start': '2000-01-01', 'train_end': '2000-12-31',
            'test_start': '2001-01-01', 'test_end': '2002-12-31'}
    train, test = runner.fold_indices(data, fold)
    origins = runner.aligned_origins(test[0], test[-1], 120, 90, 70, seed=39)
    assert len(origins) > 0
    assert origins.min() > train.max()
    targets = origins[:, None] + np.arange(1, 121)[None, :]
    assert targets.min() >= test[0] and targets.max() <= test[-1]
    assert np.isin(targets, test).all()
    with pytest.raises(ValueError, match='train_start <= train_end'):
        runner.fold_indices(data, {**fold, 'test_start': '2000-12-31'})

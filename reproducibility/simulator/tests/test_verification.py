"""Numerical score identities and common-target verification regression tests."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rwg_revision.verification import Verifier, empirical_crps, energy_score, variogram_score, _longest_run


def test_crps_exact_and_vectorized():
    assert empirical_crps([0., 2.], 1.) == pytest.approx(.5)
    rng = np.random.default_rng(41)
    x, y = rng.normal(size=(17, 7)), rng.normal(size=7)
    reference = np.abs(x-y).mean(axis=0) - .5*np.abs(x[:, None, :]-x[None, :, :]).mean(axis=(0, 1))
    np.testing.assert_allclose(empirical_crps(x, y), reference, atol=1e-14)
    np.testing.assert_allclose(empirical_crps(y[None], y), 0)
    with pytest.raises(ValueError, match="finite"):
        empirical_crps([np.nan], 0)


def test_energy_and_variogram_exact():
    rng = np.random.default_rng(48)
    x, y = rng.normal(size=(11, 9)), rng.normal(size=9)
    expected = np.linalg.norm(x-y, axis=1).mean() - .5*np.linalg.norm(x[:, None]-x[None, :], axis=2).mean()
    assert energy_score(x, y) == pytest.approx(expected, abs=1e-13)
    expected_vs = np.mean([(np.abs(y[i]-y[j])**.5 - np.mean(np.abs(x[:, i]-x[:, j])**.5))**2 for i in range(9) for j in range(i+1, 9)])
    assert variogram_score(x, y, pair_chunk=3) == pytest.approx(expected_vs, abs=1e-13)
    assert energy_score([[0.], [2.]], [1.]) == pytest.approx(.5)


def _fixture(tmp_path, temporal=True, plots=False):
    dates = np.arange(np.datetime64("2000-01-01"), np.datetime64("2001-01-12"))
    t = np.arange(len(dates))
    # Second cell includes discarded signal, so native and projected truth differ.
    Y = np.column_stack([2 + .01*t, 3 + .015*t])
    pack = dict(mu_tr=np.zeros(2), VtK=np.array([[1., 0.]]), PCsK_all=Y[:, :1], train_idx=np.arange(366), train_grid_mean=lambda indices, cells=None: np.zeros((len(indices), 2 if cells is None else len(cells))))
    data = dict(Y=Y, dates=dates, H=1, W=2)
    cfg = SimpleNamespace(horizons=[1, 3], H_max=3, coverage_chunk=1, temporal_diagnostics=temporal, make_plots=plots, verification_map_horizons=[1], plot_dpi=35)
    return Verifier(data, pack, cfg, tmp_path, pixel_subset=2), data


def test_verifier_native_projection_persistence_and_statistics(tmp_path):
    v, data = _fixture(tmp_path)
    origin = 367
    # Ensemble mean is exactly truth; variation must not inflate persistence MSE.
    def native(h, cells):
        y = data["Y"][origin+h, cells]
        return np.stack([y-2., y+2.])
    def projected(h, cells):
        y = v._truth([origin+h], cells, "projected")[0]
        return np.stack([y-2., y+2.])
    v.add_origin(origin, {"M1": native}, {"M1": projected})
    aggregate = v.finalize()
    assert np.allclose(aggregate["persistence_mse_forecast"], 0)
    assert np.allclose(aggregate["persistence_ratio"], 0)
    assert np.allclose(aggregate["crps"], 1.)
    assert np.allclose(aggregate["cov_90"], 1.)
    assert len(pd.read_csv(tmp_path/"temporal_scores_by_origin.csv")) == 2
    with np.load(tmp_path/"spatial_scores.npz") as result:
        assert result["scores"].shape == (1, 2, 2, 4, 1, 2)
        assert "count" in result["statistic_names"]
        np.testing.assert_allclose(result["scores"][..., 0, :, :], 1.)
    # Fitted projected seasonal threshold of discarded cell is zero; native is not.
    assert np.all(v.thresholds["projected"][..., 1] == 0)
    assert np.all(v.thresholds["native"][..., 1] > 0)


def test_truth_targets_stay_distinct_and_maps_run(tmp_path):
    v, data = _fixture(tmp_path, temporal=False, plots=True)
    origin = 367
    def zero(h, cells):
        return np.zeros((3, len(cells)))
    v.add_origin(origin, {"M1": zero, "Hybrid_M1": zero}, {"M1": zero, "Hybrid_M1": zero})
    agg = v.finalize()
    native = agg[(agg.model == "M1") & (agg.target == "native")].crps.to_numpy()
    projected = agg[(agg.model == "M1") & (agg.target == "projected")].crps.to_numpy()
    assert np.all(native > projected)
    assert len(list((tmp_path/"maps").glob("*.png"))) == 4


def test_explicit_projection_and_future_train_guard(tmp_path):
    v, _ = _fixture(tmp_path, temporal=False)
    provider = lambda h, cells: np.zeros((3, len(cells)))
    with pytest.raises(ValueError, match="explicit projected"):
        v.add_origin(367, {"M1": provider})
    with pytest.raises(ValueError, match="strictly after"):
        v.add_origin(300, {"M1": provider}, {"M1": provider})
    with pytest.raises(ValueError, match="incomplete"):
        v.add_origin(v.T - 2, {"M1": provider}, {"M1": provider})


def test_longest_spell():
    np.testing.assert_array_equal(_longest_run([[False, True, True, False, True], [True, True, True, True, True], [False]*5]), [2, 5, 0])


def test_geographic_plot_orientation_and_fallback():
    from rwg_revision.verification import _spatial_plot_data
    field = np.array([[11., 12., 13.], [21., 22., 23.]])
    coordinates = dict(latitude=np.array([40., 39.]), longitude=np.array([-70., -71., -72.]))
    plotted, opts = _spatial_plot_data(field, coordinates)
    # Lower-left plotted cell is the southernmost and westernmost source cell.
    np.testing.assert_array_equal(plotted, [[23., 22., 21.], [13., 12., 11.]])
    assert opts["extent"] == [-72.5, -69.5, 38.5, 40.5]
    assert opts["geographic"] and opts["regular"]
    assert "degrees east" in opts["xlabel"] and "degrees north" in opts["ylabel"]
    # Coordinates are never used to permute the saved/source array.
    np.testing.assert_array_equal(field, [[11., 12., 13.], [21., 22., 23.]])
    for unsuitable in [{}, dict(latitude=[[40., 40., 40.], [39., 39., 39.]], longitude=[-72., -71., -70.]), dict(latitude=[40., 39.], longitude=[-72., -70., -71.])]:
        fallback, options = _spatial_plot_data(field, unsuitable)
        np.testing.assert_array_equal(fallback, field)
        assert options["geographic"] is False
        assert options["extent"] is None


def test_nonuniform_rectilinear_grid_preserves_edges():
    from rwg_revision.verification import _spatial_plot_data
    _, opts = _spatial_plot_data(np.zeros((2, 3)), dict(lat=[39., 40.], lon=[-72., -71., -68.]))
    assert not opts["regular"]
    np.testing.assert_allclose(opts["longitude_edges"], [-72.5, -71.5, -69.5, -66.5])

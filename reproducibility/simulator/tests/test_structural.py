from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from rwg_revision.structural import write_structural_diagnostics, _acf_at_lag, _geometric_masks


def _fixture():
    dates = np.arange(np.datetime64("2000-01-01"), np.datetime64("2002-01-01"))
    n = len(dates)
    rng = np.random.default_rng(312)
    pcs = rng.normal(size=(n, 2))
    V = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    Y = pcs @ V
    Y[:, 2] = 3
    Y[500:, 3] = 2
    data = dict(Y=Y, dates=dates, doy=(dates-dates.astype("datetime64[Y]")).astype(int)+1, H=2, W=2)
    pack = dict(train_idx=np.arange(500), test_idx=np.arange(500, n), VtK=V, mu_tr=np.array([0., 0., 3., 0.]), PCsK_all=pcs, eps_all=pcs, u_all=pcs, scale_hat=np.ones_like(pcs), sig_ew_all=np.ones_like(pcs)*2, sig_gru_all=None, varx={"p": 1})
    cfg = SimpleNamespace(make_plots=False, eof_stability_enable=False, n_harm=2, ridge_mean=.001, pca_device="cpu", seed=123)
    return data, pack, cfg


def test_reconstruction_train_test_native_and_ev(tmp_path):
    data, pack, cfg = _fixture()
    result = write_structural_diagnostics(data, pack, cfg, tmp_path, dict(id="raw_t_k4", pca_mode="raw"))
    assert result.loc[result.split == "train", "native_reconstruction_rmse"].iloc[0] == 0
    assert result.loc[result.split == "test", "native_reconstruction_rmse"].iloc[0] == 1
    with np.load(tmp_path/"reconstruction_maps.npz") as f:
        assert f["train_rmse"].shape == (2, 2)
        assert f["test_rmse"][1, 1] == 2
    meta = json.loads((tmp_path/"explained_variance.json").read_text())
    assert meta["retained_variance_fraction"] == pytest.approx(1)
    assoc = pd.read_csv(tmp_path/"pc_geometric_associations.csv")
    assert set(assoc.split) == {"train", "test"}
    assert "upper_index_rows_minus_lower_index_rows" in set(assoc.native_field_summary)
    assert "north_minus_south" not in set(assoc.native_field_summary)
    assert len(pd.read_csv(tmp_path/"acf.csv")) == 72


def test_actual_coordinates_and_noncontiguous_acf():
    masks = _geometric_masks(dict(lat=np.array([32, 40]), lon=np.array([-90, -80])), 2, 2)
    assert "north_minus_south" in masks and "east_minus_west" in masks
    np.testing.assert_allclose(masks["north_minus_south"], [-.5, -.5, .5, .5])
    values = np.arange(10, dtype=float)
    corr, n = _acf_at_lag(values, np.array([0, 1, 2, 7, 8, 9]), 1)
    assert n == 4
    assert corr == pytest.approx(1)


def test_subwindow_stability_and_maps(tmp_path):
    data, pack, cfg = _fixture()
    data["latitude"], data["longitude"] = np.array([40., 39.]), np.array([-70., -71.])
    cfg.make_plots, cfg.eof_stability_enable = True, True
    cfg.eof_stability_block_years, cfg.eof_stability_step_years = 1, 1
    write_structural_diagnostics(data, pack, cfg, tmp_path, dict(id="raw_t_k4", pca_mode="raw"))
    status = json.loads((tmp_path/"subspace_stability_status.json").read_text())
    assert status["status"] == "completed" and status["n_windows"] == 1
    stability = pd.read_csv(tmp_path/"subspace_stability.csv")
    assert stability.max_principal_angle_degrees.max() < 1e-4
    assert stability.retained_variance_fraction.iloc[0] == pytest.approx(1., abs=1e-6)
    assert len(list(tmp_path.glob("*.png"))) == 3


def test_twenty_year_stability_guard(tmp_path):
    data, pack, cfg = _fixture()
    cfg.eof_stability_enable = True
    write_structural_diagnostics(data, pack, cfg, tmp_path, dict(id="anomaly_t_k4", pca_mode="anomaly"))
    status = json.loads((tmp_path/"subspace_stability_status.json").read_text())
    assert status["status"] == "insufficient_training_span"

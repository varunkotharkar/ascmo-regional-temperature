"""Scientific-contract tests for branching, eligibility and actual-path tuning."""
from types import SimpleNamespace
import itertools

import numpy as np
import pytest

from rwg_revision.forecasting import (branch_leads, eligible_donor_states,
    build_hybrid, forecast_origin, fit_tau, _cyclic_grid_optimize, stable_seed)


def fixture():
    n, K, D = 500, 2, 4
    rng = np.random.default_rng(88)
    eps = rng.normal(size=(n, K))
    dates = np.datetime64("2000-01-01") + np.arange(n)
    doy = (dates - dates.astype("datetime64[Y]")).astype(int) + 1
    V = np.linalg.qr(rng.normal(size=(D, K)))[0].T
    pack = dict(eps_all=eps, PCsK_all=eps.copy(), mean_hat=np.zeros_like(eps),
        scale_hat=np.ones_like(eps), u_all=eps.copy(), sig_ew_all=np.ones_like(eps),
        gamma_ew=np.ones(K), gamma_m1=np.ones(K), Lcorr_ew=np.eye(K),
        u_train_chol=np.eye(K), u_train_std=np.ones(K),
        train_idx=np.arange(300), test_idx=np.arange(300, n), doy=doy, dates=dates,
        varx={"p": 1, "beta": np.vstack([np.zeros((1, K)), .4 * np.eye(K)])},
        forecast_mean_scale=lambda origin, ix: (np.zeros((len(ix), K)), np.ones((len(ix), K))),
        origin_grid_mean=lambda origin, ix, cells=None: np.zeros((len(ix), D if cells is None else len(cells))),
        VtK=V, mu_tr=np.full(D, 280.), Y=280 + eps @ V)
    cfg = SimpleNamespace(H_max=12, n_mc=12, use_torch_sim=False, hybrid_enable=True,
        shock_dist="gaussian", hybrid_branch_min_lead=2, hybrid_branch_ramp=3,
        hybrid_branch_offset_decay=6, hybrid_state_match_topk=2,
        hybrid_state_match_temperature=1., clim_min_pool=1, clim_doy_window=15,
        clim_max_window=60, hybrid_tau_grid=[2, 6, 20], hybrid_tau_n_bins=4,
        hybrid_tau_default=6, hybrid_tau_smooth_lambda=.1,
        hybrid_tau_default_ridge=.05, hybrid_tau_interp=False,
        horizons=[1, 3, 6, 12], hybrid_tau_fit_h_min=3,
        hybrid_fit_n_mc=6, hybrid_tau_fit_pixel_subset=4)
    return pack, cfg


def test_branch_survival_is_shifted_geometric():
    draws = branch_leads(np.random.default_rng(19).random(200000), 10, 100, min_lead=7)
    assert draws.min() >= 7
    assert np.mean(draws >= 7) == 1
    for h in [8, 17, 37]:
        assert abs(np.mean(draws >= h) - np.exp(-(h - 7) / 10)) < .004


def test_branch_prefix_exact_and_donors_entirely_training():
    pack, cfg = fixture()
    rng = np.random.default_rng(3)
    dynamic = rng.normal(size=(30, 12, 2))
    hybrid, _, audit = build_hybrid(dynamic, dynamic, pack, cfg, 340, 1., 54, True)
    for i, B in enumerate(audit["branch_leads"]):
        np.testing.assert_array_equal(hybrid[i, :B], dynamic[i, :B])
        if B < 12:
            donor = audit["donor_states"][i]
            assert np.isin(np.arange(donor, donor + 12 - B + 1), pack["train_idx"]).all()
    assert np.any(hybrid[:, 2:] != dynamic[:, 2:])


def test_future_observations_cannot_change_hybrid_donors():
    pack, cfg = fixture()
    dynamic = np.ones((12, 12, 2))
    x = build_hybrid(dynamic, dynamic, pack, cfg, 340, 1., 1)[0]
    changed = dict(pack, eps_all=pack["eps_all"].copy())
    changed["eps_all"][341:] += 100000
    y = build_hybrid(dynamic, dynamic, changed, cfg, 340, 1., 1)[0]
    np.testing.assert_array_equal(x, y)


def test_donor_eligibility_holes_and_calendar_gaps():
    train = np.r_[np.arange(20), np.arange(25, 50)]
    dates = np.datetime64("2000-01-01") + np.arange(70)
    dates[35:] += np.timedelta64(1, "D")
    candidates = eligible_donor_states(train, 5, 70, dates)
    for d in candidates:
        assert np.isin(np.arange(d, d + 6), train).all()
        assert np.all(np.diff(dates[d:d + 6]) == np.timedelta64(1, "D"))
    assert not len(eligible_donor_states([1, 3, 5], 2, 10))


def test_forecast_reproducible_and_missing_m3_errors():
    pack, cfg = fixture()
    x = forecast_origin(pack, cfg, 340, ["M1", "M2"], {"M1": 6, "M2": 6}, 91)
    y = forecast_origin(pack, cfg, 340, ["M1", "M2"], {"M1": 6, "M2": 6}, 91)
    assert set(x) == {"M1", "M2", "Hybrid_M1", "Hybrid_M2"}
    for name in x:
        assert x[name].shape == (12, 12, 2)
        np.testing.assert_array_equal(x[name], y[name])
    with pytest.raises(ValueError, match="no GRU"):
        forecast_origin(pack, cfg, 340, ["M3"], {"M3": 6}, 91)


def test_cyclic_dynamic_program_matches_exhaustive_search():
    rng = np.random.default_rng(3)
    loss = rng.normal(size=(4, 3))
    logtau = np.log([2, 5, 10])
    chosen = _cyclic_grid_optimize(loss, logtau, .4)
    def objective(path):
        path = np.asarray(path)
        return loss[np.arange(4), path].sum() + .4 * np.sum((logtau[path] - np.roll(logtau[path], 1)) ** 2)
    assert objective(chosen) == pytest.approx(min(objective(x) for x in itertools.product(range(3), repeat=4)))


def test_tau_fit_actual_hybrid_native_target_and_strict_holdout(monkeypatch):
    import rwg_revision.forecasting as module
    pack, cfg = fixture()
    calls = []
    real_builder = module.build_hybrid
    def record(*args, **kwargs):
        calls.append(args[5])
        return real_builder(*args, **kwargs)
    monkeypatch.setattr(module, "build_hybrid", record)
    specs, rows = fit_tau(pack, cfg, [320, 360, 400], ["M1", "M2"], 12)
    assert len(calls) == 3 * 2 * (3 + 1)
    assert len(rows) == len(calls)
    for spec in specs.values():
        assert spec["target"] == "raw_observed_temperature"
        assert spec["fit_kind"] == "actual_deployed_branching_inner_holdout"
        assert not spec["interp"]
        assert len(spec["tau_bins"]) == 4
        assert np.isfinite(spec["deployed_validation_mean_objective"])
    with pytest.raises(ValueError, match="must follow"):
        fit_tau(pack, cfg, [299, 340], ["M1"], 12)


def test_no_global_numpy_rng_pollution():
    pack, cfg = fixture()
    np.random.seed(81)
    expected = np.random.random(4)
    np.random.seed(81)
    forecast_origin(pack, cfg, 340, ["M1"], {"M1": 6}, 91)
    np.testing.assert_array_equal(np.random.random(4), expected)
    assert stable_seed(1, "M1", 2) == stable_seed(1, "M1", 2)
    assert stable_seed(1, "M1", 2) != stable_seed(1, "M2", 2)


def test_shuffled_control_preserves_joint_lead_ensembles_and_changes_paths():
    pack, cfg = fixture()
    cfg.hybrid_shuffle_control = True
    x = forecast_origin(pack, cfg, 340, ["M1", "M2"], {"M1": 6, "M2": 6}, 91)
    y = forecast_origin(pack, cfg, 340, ["M1", "M2"], {"M1": 6, "M2": 6}, 91)
    for name in ["M1", "M2"]:
        parent = x[f"Hybrid_{name}"]
        control = x[f"HybridShuffled_{name}"]
        np.testing.assert_array_equal(control, y[f"HybridShuffled_{name}"])
        # Check complete coefficient-vector rows, not independent-PC sorted
        # values: spatial dependence must remain exactly preserved too.
        for h in range(cfg.H_max):
            order_parent = np.lexsort(parent[:, h].T[::-1])
            order_control = np.lexsort(control[:, h].T[::-1])
            np.testing.assert_array_equal(parent[order_parent, h], control[order_control, h])
        assert not np.array_equal(parent, control)
        original_increments = np.diff(parent, axis=1)
        control_increments = np.diff(control, axis=1)
        assert not np.array_equal(original_increments, control_increments)

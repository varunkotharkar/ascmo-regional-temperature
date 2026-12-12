"""Tests for strict donor eligibility and native/projected climatology."""
from types import SimpleNamespace
import numpy as np
import pytest
from rwg_revision.baselines import ClimatologyBaselines


def fixture(n=1200, d=6, train_n=900):
    dates = np.datetime64("2000-01-01") + np.arange(n)
    doy = (dates - dates.astype("datetime64[Y]")).astype(int) + 1
    t = np.arange(n) / 365.25
    rng = np.random.default_rng(34)
    Y = 280 + 12 * np.sin(2 * np.pi * (doy[:, None] - 1) / 365.25) + 1.2 * t[:, None] + rng.normal(size=(n, d))
    data = dict(Y=Y, dates=dates, doy=doy, t_years=t)
    vv, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    pack = dict(VtK=vv.T, mu_tr=np.arange(d) * 0.1,
                origin_grid_mean=lambda origin, idx: np.full((len(idx), d), 278.0))
    cfg = SimpleNamespace(n_harm=2, clim_min_pool=10, clim_doy_window=15,
                          clim_max_window=60, clim_fit_chunk=2)
    return data, np.arange(train_n), pack, cfg


def test_baseline_shapes_and_chunk_invariance():
    data, train, pack, cfg = fixture()
    baseline = ClimatologyBaselines(data, train, pack, cfg, 42)
    native, projected = baseline.providers(950, 23, 30)
    for providers in [native, projected]:
        for name, draw in providers.items():
            full = draw(7, np.arange(6))
            chunked = np.column_stack((draw(7, [0, 1]), draw(7, [2, 3, 4]), draw(7, [5])))
            assert full.shape == (23, 6), name
            np.testing.assert_allclose(full, chunked, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(draw(7, [5, 0, 5]), full[:, [5, 0, 5]])


def test_projection_matches_actual_draws():
    data, train, pack, cfg = fixture()
    base = ClimatologyBaselines(data, train, pack, cfg)
    native, projected = base.providers(930, 15, 20)
    center = 278.0 + pack["mu_tr"]
    for name in native:
        x = native[name](11, np.arange(6))
        expected = center + ((x - center) @ pack["VtK"].T) @ pack["VtK"]
        np.testing.assert_allclose(projected[name](11, np.arange(6)), expected, rtol=1e-12, atol=1e-12)


def test_heldout_temperature_changes_cannot_affect_fit_or_draws():
    data, train, pack, cfg = fixture()
    original = ClimatologyBaselines(data, train, pack, cfg)
    changed = dict(data, Y=data["Y"].copy())
    changed["Y"][900:] += 100000
    perturbed = ClimatologyBaselines(changed, train, pack, cfg)
    np.testing.assert_array_equal(original.mean_coef, perturbed.mean_coef)
    for left, right in zip(original.providers(930, 20, 25), perturbed.providers(930, 20, 25)):
        for name in left:
            np.testing.assert_array_equal(left[name](5, np.arange(6)), right[name](5, np.arange(6)))
    assert np.all(original.last_donor_starts + 24 < 900)


def test_donor_segments_do_not_cross_training_holes_or_date_gaps():
    data, train, pack, cfg = fixture()
    train = train[(train < 300) | (train >= 320)]
    # Introduce a calendar gap in a later contiguous index interval.
    data["dates"] = data["dates"].copy()
    data["dates"][600:] += np.timedelta64(2, "D")
    base = ClimatologyBaselines(data, train, pack, cfg)
    starts = base.eligible_block_starts(40)
    for start in starts:
        segment = np.arange(start, start + 40)
        assert np.isin(segment, train).all()
        assert np.all(np.diff(data["dates"][segment]) == np.timedelta64(1, "D"))
    assert not np.any((starts <= 599) & (starts + 39 >= 600))
    assert not np.any((starts <= 319) & (starts + 39 >= 300))


def test_trend_adjusted_baseline_recovers_extrapolated_mean():
    data, train, pack, cfg = fixture(n=3000, train_n=2000)
    data["Y"] = 260 + np.arange(6)[None, :] + 10 * data["t_years"][:, None] + 2 * np.cos(2 * np.pi * (data["doy"][:, None] - 1) / 365.25)
    base = ClimatologyBaselines(data, train, pack, cfg)
    native, _ = base.providers(2400, 30, 50)
    expected = np.broadcast_to(data["Y"][2430], (30, 6))
    np.testing.assert_allclose(native["CLIM_ADJ"](30, np.arange(6)), expected, atol=2e-6)
    assert np.abs(native["CLIM_RAW"](30, np.arange(6)).mean() - expected.mean()) > 5


def test_marginal_destroys_perfect_cross_cell_dependence():
    data, train, pack, cfg = fixture()
    data["Y"] = np.repeat(data["Y"][:, :1], 6, axis=1)
    base = ClimatologyBaselines(data, train, pack, cfg)
    native, _ = base.providers(940, 2000, 15)
    raw = native["CLIM_RAW"](5, [0, 1])
    marg = native["CLIM_MARGINAL"](5, [0, 1])
    np.testing.assert_array_equal(raw[:, 0], raw[:, 1])
    assert abs(np.corrcoef(marg.T)[0, 1]) < 0.1
    assert abs(np.corrcoef(marg[:, 0], native["CLIM_MARGINAL"](6, [0])[:, 0])[0, 1]) < 0.1


def test_origin_before_training_end_rejected():
    data, train, pack, cfg = fixture()
    base = ClimatologyBaselines(data, train, pack, cfg)
    with pytest.raises(ValueError, match="origin precedes"):
        base.providers(700, 10, 20)
    sparse = ClimatologyBaselines(data, train[::2], pack, cfg)
    with pytest.raises(ValueError, match="No eligible"):
        sparse.providers(900, 10, 20)

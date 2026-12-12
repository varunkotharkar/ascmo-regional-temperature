"""Common-target field verification for the ASCMO revision.

Providers must preserve member identity when called on different cell chunks and
leads. They return already-generated realizations, never resample on each call.
Native and projected forecasts are explicit separate inputs: this prevents a
full-field climatology from being scored against truncated truth accidentally.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)



def _spatial_plot_data(field, data):
    """Orient regular 1D coordinates north-up/east-right for plotting only.

    Values and saved arrays retain their original grid order. Coordinates are
    interpreted as cell centers, with edges extended by half the edge spacing.
    Missing, 2D/curvilinear, nonfinite, or nonmonotonic coordinates use honest
    original grid-index axes. The returned dictionary also includes centers so
    nonuniform rectilinear grids can be drawn accurately with pcolormesh.
    """
    values = np.asarray(field)
    if values.ndim != 2:
        raise ValueError("spatial plot field must be two-dimensional")
    h, w = values.shape
    lat = _get(data, "latitude", _get(data, "lat"))
    lon = _get(data, "longitude", _get(data, "lon"))
    fallback = dict(extent=None, xlabel="Grid column index", ylabel="Grid row index", geographic=False)
    if lat is None or lon is None:
        return values, fallback
    lat, lon = np.asarray(lat), np.asarray(lon)
    if lat.shape != (h,) or lon.shape != (w,) or h < 2 or w < 2:
        return values, fallback
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        return values, fallback
    dla, dlo = np.diff(lat), np.diff(lon)
    if not ((np.all(dla > 0) or np.all(dla < 0)) and (np.all(dlo > 0) or np.all(dlo < 0))):
        return values, fallback
    if dla[0] < 0:
        values, lat = values[::-1, :], lat[::-1]
    if dlo[0] < 0:
        values, lon = values[:, ::-1], lon[::-1]
    def edges(x):
        return np.r_[x[0]-(x[1]-x[0])/2, (x[:-1]+x[1:])/2, x[-1]+(x[-1]-x[-2])/2]
    latitude_edges, longitude_edges = edges(lat), edges(lon)
    options = dict(extent=[float(longitude_edges[0]), float(longitude_edges[-1]), float(latitude_edges[0]), float(latitude_edges[-1])], xlabel="Longitude (degrees east)", ylabel="Latitude (degrees north)", geographic=True, latitude_edges=latitude_edges, longitude_edges=longitude_edges,
                   regular=bool(np.allclose(np.diff(lat), np.diff(lat)[0]) and np.allclose(np.diff(lon), np.diff(lon)[0])))
    return values, options


def _draw_spatial(ax, field, data, **style):
    values, options = _spatial_plot_data(field, data)
    if options["geographic"] and not options["regular"]:
        image = ax.pcolormesh(options["longitude_edges"], options["latitude_edges"], values, shading="flat", **style)
    else:
        image = ax.imshow(values, origin="lower", extent=options["extent"], aspect="auto", **style)
    ax.set_xlabel(options["xlabel"])
    ax.set_ylabel(options["ylabel"])
    return image


def empirical_crps(ensemble, truth):
    """Exact CRPS of the empirical ensemble CDF, along ensemble axis 0.

    This is the ordinary finite-ensemble score (M**2 denominator), not the
    'fair' estimator. A scalar ensemble [0,2] and observation 1 scores 0.5.
    Missing/nonfinite values are rejected so scores cannot silently use varying
    member counts or verification domains.
    """
    x = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if x.ndim < 1 or x.shape[0] < 1:
        raise ValueError("ensemble must have at least one member on axis 0")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("CRPS requires finite ensemble and truth")
    n = x.shape[0]
    w = (2 * np.arange(n) - n + 1).reshape((n,) + (1,) * (x.ndim - 1))
    return np.mean(np.abs(x - y), axis=0) - np.sum(np.sort(x, axis=0) * w, axis=0) / n**2


def energy_score(ensemble, truth):
    """Unnormalized energy score, ordinary empirical-ensemble convention."""
    x = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if x.ndim != 2 or y.shape != (x.shape[1],) or not x.shape[0]:
        raise ValueError("energy_score expects (members,cells) and (cells,)")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("energy_score requires finite inputs")
    return float(np.linalg.norm(x - y, axis=1).mean() - pdist(x).sum() / x.shape[0]**2)


def variogram_score(ensemble, truth, power=0.5, pair_chunk=1024):
    """Equal-weight mean over every unordered pair on the fixed field subset.

    Pair chunks bound the temporary array by members * pair_chunk; there is no
    Python loop over individual spatial pairs.
    """
    x = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if x.ndim != 2 or y.shape != (x.shape[1],) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("variogram_score requires finite compatible inputs")
    i, j = np.triu_indices(len(y), k=1)
    if not len(i):
        return float("nan")
    total = 0.0
    for start in range(0, len(i), pair_chunk):
        ii, jj = i[start:start + pair_chunk], j[start:start + pair_chunk]
        delta = np.mean(np.abs(x[:, ii] - x[:, jj])**power, axis=0) - np.abs(y[ii] - y[jj])**power
        total += float(delta @ delta)
    return total / len(i)


def _longest_run(mask):
    """Longest true run on last axis, including single-day spells."""
    b = np.atleast_2d(np.asarray(mask, dtype=bool))
    current = np.zeros(b.shape[0], dtype=int)
    longest = current.copy()
    for t in range(b.shape[1]):
        current = np.where(b[:, t], current + 1, 0)
        longest = np.maximum(longest, current)
    return longest


class Verifier:
    """Stream field metrics and spatial sufficient statistics over origins.

    data: dict/object with Y=(time,cells), dates optional, H,W optional.
    pack: train_idx, VtK, mu_tr, PCsK_all, and train_grid_mean(indices[,cells]).
      The latter returns the fitted *seasonal grid preprocessing* mean; it is
      used only in defining the observed projected target, never in forecasting.
    add_origin(...): both provider dictionaries have exactly the same models;
      each callable(h,cells) returns (members,len(cells)) in original units.
      Projected forecasts must be projected onto this pack's fixed EOF basis
      around the target-date grid preprocessing mean and mu_tr. Low-rank model
      providers can serve both dictionaries if they already lie in that space.
    """
    def __init__(self, data, pack, cfg, out_dir, pixel_subset=512, seed=123):
        self.data, self.pack, self.cfg = data, pack, cfg
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.Y = np.asarray(_get(data, "Y"))
        if self.Y.ndim != 2:
            raise ValueError("data.Y must have shape (time,cells)")
        self.T, self.D = self.Y.shape
        self.mu = np.asarray(_get(pack, "mu_tr"), dtype=float)
        self.V = np.asarray(_get(pack, "VtK"), dtype=float)
        self.pcs = np.asarray(_get(pack, "PCsK_all"))
        if self.mu.shape != (self.D,) or self.V.ndim != 2 or self.V.shape[1] != self.D:
            raise ValueError("pack mu_tr/VtK are incompatible with data.Y")
        if self.pcs.shape != (self.T, self.V.shape[0]):
            raise ValueError("PCsK_all must have shape (time,K)")
        train = _get(pack, "train_idx")
        if train is None:
            end = _get(pack, "train_end")
            if end is None:
                raise ValueError("pack must identify train_idx for TRAIN-only thresholds")
            train = np.arange(int(end))
        self.train = np.asarray(train, dtype=int)
        if self.train.ndim != 1 or not len(self.train) or self.train.min() < 0 or self.train.max() >= self.T:
            raise ValueError("invalid train_idx")
        self.grid_mean = _get(pack, "train_grid_mean")
        if self.grid_mean is None:
            # Raw EOF preprocessing has zero additional grid mean.
            self.grid_mean = lambda indices, cells=None: np.zeros((len(indices), self.D if cells is None else len(cells)))
        self.dates = _get(data, "dates")
        if self.dates is not None:
            self.dates = np.asarray(self.dates).astype("datetime64[D]")
            months = self.dates.astype("datetime64[M]").astype(int) % 12 + 1
            self.seasons = (months % 12 // 3).astype(int)
        else:
            doy = np.asarray(_get(data, "doy", np.arange(self.T) % 365 + 1))
            self.seasons = np.select([doy < 60, doy < 152, doy < 244, doy < 335], [0, 1, 2, 3], default=0)
        self.horizons = sorted(set(int(h) for h in _get(cfg, "horizons", [1, 3, 7, 14, 30, 60, 90, 120])))
        self.Hmax = int(_get(cfg, "H_max", max(self.horizons)))
        if min(self.horizons) < 1 or max(self.horizons) > self.Hmax:
            raise ValueError("horizons must lie in [1,H_max]")
        self.levels = sorted(set(float(a) for a in _get(cfg, "coverage_levels", [.5, .8, .9, .95, .99])) | {.9})
        if any(a <= 0 or a >= 1 for a in self.levels):
            raise ValueError("coverage levels must be between zero and one")
        self.chunk = max(1, int(_get(cfg, "coverage_chunk", 512)))
        self.cells = np.arange(self.D)
        rng = np.random.default_rng(seed)
        if np.isscalar(pixel_subset):
            self.subset = np.sort(rng.choice(self.D, min(self.D, max(1, int(pixel_subset))), replace=False))
        else:
            self.subset = np.asarray(pixel_subset, dtype=int)
            if not len(self.subset) or np.any(self.subset < 0) or np.any(self.subset >= self.D) or len(np.unique(self.subset)) != len(self.subset):
                raise ValueError("pixel_subset must contain distinct valid cells")
        nt = min(len(self.subset), int(_get(cfg, "temporal_subset_size", 64)))
        self.temporal_subset = np.sort(rng.choice(self.subset, max(1, nt), replace=False))
        self.rows, self.temporal_rows = [], []
        self.accum = {}
        self.models = None
        self.origins = set()
        self.thresholds = self._thresholds()
        np.savez_compressed(self.out / "verification_thresholds.npz", native=self.thresholds["native"], projected=self.thresholds["projected"], quantiles=np.array([.95, .99]), seasons=np.array(["DJF", "MAM", "JJA", "SON"]), train_idx=self.train)

    def _mean(self, indices, cells):
        idx, cells = np.atleast_1d(indices).astype(int), np.asarray(cells, dtype=int)
        try:
            result = self.grid_mean(idx, cells=cells)
        except TypeError as exc:
            # Compatibility for the one-argument mean callback.
            if "cells" not in str(exc):
                raise
            result = np.asarray(self.grid_mean(idx))[:, cells]
        result = np.asarray(result, dtype=float)
        if result.shape != (len(idx), len(cells)) or not np.isfinite(result).all():
            raise ValueError("train_grid_mean returned invalid values or shape")
        return result

    def _truth(self, indices, cells, target):
        indices = np.atleast_1d(indices).astype(int)
        if target == "native":
            result = np.asarray(self.Y[np.ix_(indices, cells)], dtype=float)
        else:
            result = self._mean(indices, cells) + self.mu[cells] + self.pcs[indices] @ self.V[:, cells]
        if not np.isfinite(result).all():
            raise ValueError("nonfinite verification truth; supply a common valid spatial domain")
        return result

    def _thresholds(self):
        result = {t: np.empty((2, 4, self.D), dtype=np.float64) for t in ("native", "projected")}
        for season in range(4):
            ids = self.train[self.seasons[self.train] == season]
            if not len(ids):
                raise ValueError(f"no training dates in season {season}; cannot estimate seasonal extremes")
            for start in range(0, self.D, self.chunk):
                cells = self.cells[start:start + self.chunk]
                for target in result:
                    values = self._truth(ids, cells, target)
                    result[target][:, season, cells] = np.quantile(values, [.95, .99], axis=0)
        return result

    @staticmethod
    def _forecast(provider, h, cells):
        x = np.asarray(provider(int(h), np.asarray(cells, dtype=int)), dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(cells) or x.shape[0] < 1 or not np.isfinite(x).all():
            raise ValueError(f"provider returned nonfinite/invalid ensemble at h={h}: shape={x.shape}")
        return x

    def _origin_fields(self, origin):
        date = str(self.dates[origin]) if self.dates is not None else ""
        return dict(origin_t=int(origin), origin_date=date, origin_year=int(date[:4]) if date else -1,
                    season_origin=["DJF", "MAM", "JJA", "SON"][int(self.seasons[origin])])

    def add_origin(self, origin, native_providers: Mapping[str, Callable], projected_providers=None):
        origin = int(origin)
        if projected_providers is None:
            raise ValueError("explicit projected_providers required to enforce a common projected target")
        if set(native_providers) != set(projected_providers) or not native_providers:
            raise ValueError("native/projected provider dictionaries must share nonempty model keys")
        if self.models is None:
            self.models = list(native_providers)
        if set(native_providers) != set(self.models):
            raise ValueError("model set must be identical across origins")
        if origin in self.origins or origin < 0 or origin + self.Hmax >= self.T:
            raise ValueError("duplicate origin or incomplete future path")
        if origin <= self.train.max():
            raise ValueError("verification origins must be strictly after all training dates")
        for target, providers in [("native", native_providers), ("projected", projected_providers)]:
            for model in self.models:
                for h in self.horizons:
                    self._score_horizon(origin, h, model, target, providers[model])
                if bool(_get(self.cfg, "temporal_diagnostics", True)):
                    self._score_temporal(origin, model, target, providers[model])
        self.origins.add(origin)
        # Checkpoint tables after each completed origin (atomic replacement).
        self._csv(pd.DataFrame(self.rows), "scores_by_origin.csv")
        if self.temporal_rows:
            self._csv(pd.DataFrame(self.temporal_rows), "temporal_scores_by_origin.csv")

    def _score_horizon(self, origin, h, model, target, provider):
        key = (model, target, h)
        if key not in self.accum:
            self.accum[key] = {name: np.zeros(self.D) for name in ["count", "error_sum", "squared_error_sum", "prediction_mean_sum", "observation_sum", "crps_sum", "pit_sum", "persistence_squared_error_sum"] + [f"cov_{int(round(100*a))}_sum" for a in self.levels]}
        acc = self.accum[key]
        sums = {"crps": 0., "bias": 0., "mse": 0., "persistence_mse_baseline": 0., "pit_mean": 0.,
                "ensemble_variance": 0., "width_90": 0., "interval_score_90": 0.,
                "zero_spread_fraction": 0.}
        coverage = {f"cov_{int(round(100*a))}": 0. for a in self.levels}
        hist = np.zeros(10, dtype=int)
        n_members = None
        warm_truth = np.zeros(2)
        warm_ens = None
        max_true, min_true = -np.inf, np.inf
        season = self.seasons[origin + h]
        for start in range(0, self.D, self.chunk):
            cells = self.cells[start:start + self.chunk]
            x = self._forecast(provider, h, cells)
            if n_members is None:
                n_members = len(x)
                warm_ens = np.zeros((2, n_members))
                max_ens, min_ens = np.full(n_members, -np.inf), np.full(n_members, np.inf)
            if len(x) != n_members:
                raise ValueError("ensemble count changed between spatial chunks")
            y = self._truth([origin + h], cells, target)[0]
            y0 = self._truth([origin], cells, target)[0]
            mean = x.mean(axis=0)
            error, pers_error = mean - y, y0 - y
            sorted_x = np.sort(x, axis=0)
            weights = 2*np.arange(len(x), dtype=float) - len(x) + 1
            crps = np.abs(x-y).mean(axis=0) - (weights @ sorted_x) / len(x)**2
            # Expected randomized rank PIT, with observation as M+1st rank.
            pit = ((x < y).sum(axis=0) + .5 * ((x == y).sum(axis=0) + 1)) / (len(x) + 1)
            acc["count"][cells] += 1
            for name, values in [("error_sum", error), ("squared_error_sum", error**2), ("prediction_mean_sum", mean), ("observation_sum", y), ("crps_sum", crps), ("pit_sum", pit), ("persistence_squared_error_sum", pers_error**2)]:
                acc[name][cells] += values
            for name, values in [("crps", crps), ("bias", error), ("mse", error**2), ("persistence_mse_baseline", pers_error**2), ("pit_mean", pit)]:
                sums[name] += values.sum()
            hist += np.histogram(pit, bins=np.linspace(0, 1, 11))[0]
            # Reuse the CRPS ordering for NumPy-compatible linear quantiles.
            qpos = np.asarray([(1-a)/2 for a in self.levels] + [(1+a)/2 for a in self.levels]) * (len(x)-1)
            lower, upper = np.floor(qpos).astype(int), np.ceil(qpos).astype(int)
            fraction = (qpos-lower)[:, None]
            quantiles = sorted_x[lower]*(1-fraction) + sorted_x[upper]*fraction
            variance = x.var(axis=0, ddof=1) if len(x)>1 else np.zeros(len(cells))
            sums['ensemble_variance'] += variance.sum()
            sums['zero_spread_fraction'] += np.sum(variance <= 1e-10)
            for k, a in enumerate(self.levels):
                name = f"cov_{int(round(100*a))}"
                covered = ((y >= quantiles[k]) & (y <= quantiles[k + len(self.levels)])).astype(float)
                coverage[name] += covered.sum()
                acc[name + "_sum"][cells] += covered
                if abs(a-.90) < 1e-8:
                    lo, hi = quantiles[k], quantiles[k+len(self.levels)]
                    width = hi-lo
                    sums['width_90'] += width.sum()
                    sums['interval_score_90'] += (width + 20*np.maximum(lo-y, 0) + 20*np.maximum(y-hi, 0)).sum()
            max_true, min_true = max(max_true, y.max()), min(min_true, y.min())
            max_ens, min_ens = np.maximum(max_ens, x.max(axis=1)), np.minimum(min_ens, x.min(axis=1))
            for qi in range(2):
                threshold = self.thresholds[target][qi, season, cells]
                warm_truth[qi] += (y > threshold).sum()
                warm_ens[qi] += (x > threshold).sum(axis=1)
        row = dict(model=model, target=target, horizon=int(h), **self._origin_fields(origin))
        row.update({name: float(value / self.D) for name, value in sums.items()})
        row.update({name: float(value / self.D) for name, value in coverage.items()})
        row["rmse"] = float(np.sqrt(row["mse"]))
        row['spread_rmse_ratio'] = float(np.sqrt(row['ensemble_variance']/row['mse'])) if row['mse']>0 else np.nan
        row["persistence_mse_forecast"] = row["mse"]
        denom = row["persistence_mse_baseline"]
        row["persistence_denominator_zero"] = int(denom <= float(_get(self.cfg, "persistence_denominator_epsilon", 1e-12)))
        row["persistence_ratio"] = row["mse"] / denom if not row["persistence_denominator_zero"] else np.nan
        xs = self._forecast(provider, h, self.subset)
        if len(xs) != n_members:
            raise ValueError("ensemble count changed for multivariate verification")
        ys = self._truth([origin + h], self.subset, target)[0]
        row.update(energy=energy_score(xs, ys), variogram=variogram_score(xs, ys), n_members=n_members, n_cells=self.D, n_multivariate_cells=len(self.subset), max_true=float(max_true), min_true=float(min_true), max_crps=float(empirical_crps(max_ens, max_true)), min_crps=float(empirical_crps(min_ens, min_true)))
        for qi, label in enumerate(["warm95", "warm99"]):
            forecast, truth = warm_ens[qi] / self.D, warm_truth[qi] / self.D
            row.update({label + "_true": float(truth), label + "_mean": float(forecast.mean()), label + "_crps": float(empirical_crps(forecast, truth))})
        row.update({f"pit_bin_{i:02}": int(v) for i, v in enumerate(hist)})
        self.rows.append(row)

    def _score_temporal(self, origin, model, target, provider):
        cells = self.temporal_subset
        paths = np.stack([self._forecast(provider, h, cells) for h in range(1, self.Hmax + 1)], axis=1)
        truth = self._truth(np.arange(origin + 1, origin + self.Hmax + 1), cells, target)
        y0 = self._truth([origin], cells, target)[0].mean()
        xmean, ymean = paths.mean(axis=2), truth.mean(axis=1)
        dx = np.diff(np.concatenate([np.full((len(paths), 1), y0), xmean], axis=1), axis=1)
        dy = np.diff(np.r_[y0, ymean])
        row = dict(model=model, target=target, horizon=self.Hmax, **self._origin_fields(origin), n_temporal_cells=len(cells), regional_mean_path_energy=energy_score(xmean, ymean), regional_mean_rmse=float(np.sqrt(np.mean((xmean.mean(axis=0)-ymean)**2))), regional_mean_increment_crps=float(empirical_crps(dx, dy).mean()), regional_mean_max_crps=float(empirical_crps(xmean.max(axis=1), ymean.max())), regional_mean_min_crps=float(empirical_crps(xmean.min(axis=1), ymean.min())))
        row['regional_mean_mse'] = row['regional_mean_rmse']**2
        row['regional_mean_ensemble_variance'] = float(xmean.var(axis=0, ddof=1).mean())
        row['regional_mean_increment_ensemble_sd'] = float(dx.std(axis=0, ddof=1).mean())
        # Raw second moments reveal spread/covariance amplification after PP;
        # these are diagnostics, not proper scores or stationarity assumptions.
        centered = xmean-xmean.mean(axis=0)
        row['regional_mean_member_lag1_covariance'] = float(np.mean(centered[:,1:]*centered[:,:-1]))
        for qi, label in enumerate(["warm95", "warm99"]):
            th = np.stack([self.thresholds[target][qi, self.seasons[origin+h], cells] for h in range(1, self.Hmax + 1)])
            cutoff = float(_get(self.cfg, "heat_spell_fraction", .1))
            truth_spell = _longest_run((truth > th).mean(axis=1) >= cutoff)[0]
            forecast_spell = _longest_run((paths > th).mean(axis=2) >= cutoff)
            row.update({label+"_longest_spell_true": int(truth_spell), label+"_longest_spell_mean": float(forecast_spell.mean()), label+"_longest_spell_crps": float(empirical_crps(forecast_spell, truth_spell))})
        self.temporal_rows.append(row)

    def _csv(self, frame, name):
        temp = self.out / (name + ".tmp")
        frame.to_csv(temp, index=False)
        temp.replace(self.out / name)

    def finalize(self):
        if not self.rows:
            raise ValueError("no completed origins to finalize")
        scores = pd.DataFrame(self.rows)
        self._csv(scores, "scores_by_origin.csv")
        excluded = {"origin_t", "origin_year", "horizon"}
        numeric = [c for c in scores.select_dtypes(include=[np.number]).columns if c not in excluded]
        aggregate = scores.groupby(["model", "target", "horizon"], sort=False)[numeric].mean().reset_index()
        aggregate["n_origins"] = scores.groupby(["model", "target", "horizon"], sort=False).size().to_numpy()
        denom = aggregate["persistence_mse_baseline"]
        aggregate["persistence_ratio"] = np.where(denom > float(_get(self.cfg, "persistence_denominator_epsilon", 1e-12)), aggregate["persistence_mse_forecast"] / denom, np.nan)
        aggregate["rmse"] = np.sqrt(aggregate["mse"])
        aggregate['spread_rmse_ratio'] = np.sqrt(aggregate['ensemble_variance']/aggregate['mse'])
        self._csv(aggregate, "aggregated_scores.csv")
        if self.temporal_rows:
            temporal = pd.DataFrame(self.temporal_rows)
            self._csv(temporal, "temporal_scores_by_origin.csv")
            cols = [c for c in temporal.select_dtypes(include=[np.number]) if c not in {"origin_t", "origin_year", "horizon"}]
            pooled = temporal.groupby(["model", "target", "horizon"], sort=False)[cols].mean().reset_index()
            pooled['regional_mean_rmse'] = np.sqrt(pooled['regional_mean_mse'])
            self._csv(pooled, "aggregated_temporal_scores.csv")
        targets, metrics = ["native", "projected"], ["crps", "bias", "cov90", "rmse"]
        shape = (len(self.models), 2, len(self.horizons), len(metrics), self.D)
        spatial = np.full(shape, np.nan)
        stat_names = list(next(iter(self.accum.values())))
        statistics = np.zeros(shape[:3] + (len(stat_names), self.D))
        for mi, model in enumerate(self.models):
            for ti, target in enumerate(targets):
                for hi, h in enumerate(self.horizons):
                    acc = self.accum[(model, target, h)]
                    n = np.maximum(acc["count"], 1)
                    spatial[mi, ti, hi] = np.stack([acc["crps_sum"]/n, acc["error_sum"]/n, acc["cov_90_sum"]/n, np.sqrt(acc["squared_error_sum"]/n)])
                    statistics[mi, ti, hi] = np.stack([acc[k] for k in stat_names])
        H, W = int(_get(self.data, "H", 1)), int(_get(self.data, "W", self.D))
        if H * W != self.D:
            raise ValueError("data.H*data.W must equal field dimension")
        np.savez_compressed(self.out / "spatial_scores.npz", scores=spatial.reshape(shape[:-1]+(H, W)), models=np.asarray(self.models), targets=np.asarray(targets), horizons=np.asarray(self.horizons), metrics=np.asarray(metrics), sufficient_statistics=statistics.reshape(statistics.shape[:-1]+(H, W)), statistic_names=np.asarray(stat_names), pixel_subset=self.subset, temporal_subset=self.temporal_subset)
        metadata = dict(score_convention="ordinary empirical ensemble; M**2 denominator", energy_normalization="none", variogram_power=.5, variogram_weights="equal; mean across all unordered pairs in fixed subset", spatial_aggregation="equal cell weights", map_coordinates="monotonic 1D latitude/longitude plotted north-up/east-right; otherwise original grid-index axes; saved arrays retain original order", extreme_thresholds="TRAIN-only per-cell DJF/MAM/JJA/SON 95th and 99th quantiles; native and projected separately", extreme_domain="all grid cells", temporal_domain="fixed sampled cells; regional means approximate whole-region means", temporal_subset=self.temporal_subset.tolist(), multivariate_subset=self.subset.tolist(), temporal_spell_definition=f"longest consecutive future-day run with >= {_get(self.cfg, 'heat_spell_fraction', .1)} of temporal subset cells above seasonal threshold", projected_target="training grid seasonal mean(target date) + mu_tr + PCsK_all[target date] @ VtK", pit="expected randomized rank PIT: (count(X<y) + 0.5*(count(X=y)+1))/(M+1)", persistence="ensemble-mean squared error / persistence squared error; aggregate is ratio of pooled MSEs", n_origins=len(self.origins))
        (self.out / "verification_metadata.json").write_text(json.dumps(metadata, indent=2))
        if bool(_get(self.cfg, "make_plots", True)):
            self._maps(spatial.reshape(shape[:-1]+(H, W)))
        return aggregate

    def _maps(self, spatial):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize, TwoSlopeNorm
        folder = self.out / "maps"
        folder.mkdir(exist_ok=True)
        requested = set(int(h) for h in _get(self.cfg, "verification_map_horizons", [1, 14, 60, 120]))
        units = _get(self.data, 'units', 'input temperature units')
        labels = [f"CRPS ({units})", f"Bias ({units})", "90% interval coverage", f"RMSE ({units})"]
        for ti, target in enumerate(["native", "projected"]):
            for hi, h in enumerate(self.horizons):
                if h not in requested:
                    continue
                fig, axes = plt.subplots(len(self.models), 4, figsize=(16, max(3, 2.6*len(self.models))), squeeze=False, constrained_layout=True)
                for ki in range(4):
                    vals = spatial[:, ti, hi, ki]
                    if ki == 1:
                        bound = max(float(np.abs(vals).max()), 1e-12)
                        norm, cmap = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), "RdBu_r"
                    elif ki == 2:
                        norm, cmap = Normalize(0, 1), "viridis"
                    else:
                        norm, cmap = Normalize(0, max(float(vals.max()), 1e-12)), "viridis"
                    for mi, model in enumerate(self.models):
                        ax = axes[mi, ki]
                        im = _draw_spatial(ax, vals[mi], self.data, cmap=cmap, norm=norm)
                        ax.set_title(f"{model}: {labels[ki]}", fontsize=9)
                        fig.colorbar(im, ax=ax, fraction=.035, pad=.03)
                fig.suptitle(f"{target.capitalize()} target, lead {h} days; {len(self.origins)} origins")
                fig.savefig(folder / f"{target}_h{h:03d}_scores.png", dpi=int(_get(self.cfg, "plot_dpi", 130)))
                plt.close(fig)
                pairs = [(m, m.split("Hybrid_", 1)[1]) for m in self.models if m.startswith("Hybrid_") and m.split("Hybrid_", 1)[1] in self.models]
                if not pairs:
                    continue
                fig, axes = plt.subplots(len(pairs), 2, figsize=(9, max(3, 3*len(pairs))), squeeze=False, constrained_layout=True)
                for pi, (hybrid, base) in enumerate(pairs):
                    for ci, metric in enumerate([0, 2]):
                        delta = spatial[self.models.index(hybrid), ti, hi, metric] - spatial[self.models.index(base), ti, hi, metric]
                        bound = max(float(np.abs(delta).max()), 1e-12)
                        im = _draw_spatial(axes[pi, ci], delta, self.data, cmap="RdBu_r", vmin=-bound, vmax=bound)
                        axes[pi, ci].set_title(f"{hybrid} − {base}: {'CRPS' if metric == 0 else '90% coverage'}")
                        fig.colorbar(im, ax=axes[pi, ci], fraction=.035)
                fig.suptitle(f"{target.capitalize()} target, lead {h} days; hybrid minus parent")
                fig.savefig(folder / f"{target}_h{h:03d}_hybrid_differences.png", dpi=int(_get(self.cfg, "plot_dpi", 130)))
                plt.close(fig)

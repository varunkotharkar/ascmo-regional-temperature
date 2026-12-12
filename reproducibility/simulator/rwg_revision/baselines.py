"""Native-field training-only climatology baselines.

Providers use positive leads (h=1 is the day after the origin) and arbitrary
integer cell arrays. Draws are invariant to cell chunking and call order.
CLIM_RAW and CLIM_ADJ use the same sampled, complete historical trajectories.
CLIM_MARGINAL independently resamples each cell and each lead from its calendar
pool; it intentionally destroys spatial and temporal dependence.
"""
from __future__ import annotations

import hashlib
from typing import Any
import numpy as np


def _get(obj: Any, key: str, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _seed(*parts) -> int:
    payload = "|".join(str(x) for x in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _distance(doy, target):
    delta = np.abs(np.asarray(doy, dtype=float) - float(target))
    return np.minimum(delta, 366.0 - delta)


def _index_draws(seed, n_mc, cells, pool_size):
    """Counter-based SplitMix64 draw keyed by member and global cell index."""
    with np.errstate(over="ignore"):
        rows = np.arange(n_mc, dtype=np.uint64)[:, None] + np.uint64(1)
        cols = np.asarray(cells, dtype=np.uint64)[None, :] + np.uint64(1)
        x = np.uint64(seed) + rows * np.uint64(0x9E3779B97F4A7C15)
        x = x + cols * np.uint64(0xD2B74407B1CE6E93)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(pool_size)).astype(np.int64)


class ClimatologyBaselines:
    """Fit calendar/trend climatology on exactly ``train_idx``.

    CLIM_ADJ uses per-cell harmonic mean + linear trend, and a harmonic
    log-residual-variance model. Its standardized historical blocks are mapped
    to the target calendar and extrapolated training trend. No climate-index
    values enter this benchmark. Projected providers project the *actual native
    draws* into the supplied pack's common verification subspace.
    """

    names = ("CLIM_RAW", "CLIM_ADJ", "CLIM_MARGINAL")

    def __init__(self, data, train_idx, pack, cfg, seed=123):
        self.data, self.pack, self.cfg, self.seed = data, pack, cfg, int(seed)
        self.Y = np.asarray(_get(data, "Y"))
        if self.Y.ndim != 2:
            raise ValueError("data.Y must have shape (time, cell)")
        self.T, self.D = self.Y.shape
        self.dates = np.asarray(_get(data, "dates")).astype("datetime64[D]")
        self.doy = np.asarray(_get(data, "doy"), dtype=float)
        self.t_years = np.asarray(_get(data, "t_years"), dtype=float)
        if any(a.shape != (self.T,) for a in (self.dates, self.doy, self.t_years)):
            raise ValueError("dates, doy and t_years must align with data.Y")
        self.train_idx = np.unique(np.asarray(train_idx, dtype=np.int64))
        if self.train_idx.size < 3 or np.any(self.train_idx < 0) or np.any(self.train_idx >= self.T):
            raise ValueError("train_idx requires at least three valid observations")
        if np.isnat(self.dates).any() or np.any(np.diff(self.dates) <= np.timedelta64(0, "D")):
            raise ValueError("dates must be unique, strictly increasing and nonmissing")
        self.n_harm = int(_get(cfg, "clim_n_harm", _get(cfg, "n_harm", 6)))
        self.chunk = int(_get(cfg, "clim_fit_chunk", 256))
        if self.n_harm < 0 or self.chunk < 1:
            raise ValueError("clim_n_harm and clim_fit_chunk must be nonnegative/positive")
        self.time_center = float(np.mean(self.t_years[self.train_idx]))
        self.time_scale = max(float(np.std(self.t_years[self.train_idx])), 1.0)
        self.scale_floor = max(float(_get(cfg, "clim_min_scale", 0.01)), 1e-8)
        self.VtK = np.asarray(_get(pack, "VtK"), dtype=float)
        self.mu_tr = np.asarray(_get(pack, "mu_tr"), dtype=float).reshape(-1)
        if self.VtK.ndim != 2 or self.VtK.shape[1] != self.D or self.mu_tr.shape != (self.D,):
            raise ValueError("pack.VtK and pack.mu_tr must match the native grid")
        self._fit()
        self.metadata = {
            "training_first_date": str(self.dates[self.train_idx[0]]),
            "training_last_date": str(self.dates[self.train_idx[-1]]),
            "n_training_days": int(self.train_idx.size),
            "n_harmonics": self.n_harm,
            "adjustment": "per-cell harmonic mean + linear trend; harmonic log variance; training-only residual variance normalization",
            "future_climate_covariates_used": False,
            "donor_rule": "complete contiguous calendar-day blocks entirely in training; no wrapping",
            "marginal_rule": "independent cell/lead historical calendar-pool draws; raw marginal temperature law",
            "projected_rule": "project actual native ensemble into the identical fitted pack subspace",
            "calendar_distance_period": 366,
        }
        self.last_donor_starts = None

    def _season_design(self, indices):
        phase = 2.0 * np.pi * (self.doy[np.asarray(indices)] - 1.0) / 365.25
        columns = [np.ones_like(phase)]
        for j in range(1, self.n_harm + 1):
            columns.extend([np.cos(j * phase), np.sin(j * phase)])
        return np.column_stack(columns)

    def _mean_design(self, indices):
        idx = np.asarray(indices, dtype=int)
        return np.column_stack((self._season_design(idx), (self.t_years[idx] - self.time_center) / self.time_scale))

    def _fit(self):
        idx = self.train_idx
        X, Z = self._mean_design(idx), self._season_design(idx)
        ridge = max(float(_get(self.cfg, "clim_ridge", 1e-6)), 0.0)
        # The intercept is unpenalized; all operations consume training rows only.
        def inverse_design(A):
            penalty = np.eye(A.shape[1]) * ridge
            penalty[0, 0] = 0.0
            return np.linalg.pinv(A.T @ A + penalty) @ A.T
        PX, PZ = inverse_design(X), inverse_design(Z)
        self.mean_coef = np.empty((X.shape[1], self.D))
        self.logvar_coef = np.empty((Z.shape[1], self.D))
        self.scale_normalizer = np.empty(self.D)
        for start in range(0, self.D, self.chunk):
            cells = np.arange(start, min(start + self.chunk, self.D))
            yy = np.asarray(self.Y[np.ix_(idx, cells)], dtype=float)
            if not np.isfinite(yy).all():
                raise ValueError("Climatology fitting requires finite training temperatures")
            beta = PX @ yy
            residual = yy - X @ beta
            residual_var = np.mean(residual ** 2, axis=0)
            jitter = np.maximum(1e-4 * residual_var, self.scale_floor ** 2)
            logbeta = PZ @ np.log(residual ** 2 + jitter[None, :])
            rawvar = np.exp(np.clip(Z @ logbeta, -40, 40))
            correction = np.maximum(np.mean(residual ** 2 / rawvar, axis=0), 1e-12)
            self.mean_coef[:, cells] = beta
            self.logvar_coef[:, cells] = logbeta
            self.scale_normalizer[cells] = np.sqrt(correction)

    def mean(self, indices, cells=None):
        cells = np.arange(self.D) if cells is None else np.asarray(cells, dtype=int)
        return self._mean_design(np.atleast_1d(indices)) @ self.mean_coef[:, cells]

    def scale(self, indices, cells=None):
        cells = np.arange(self.D) if cells is None else np.asarray(cells, dtype=int)
        logvar = self._season_design(np.atleast_1d(indices)) @ self.logvar_coef[:, cells]
        return np.maximum(np.exp(0.5 * np.clip(logvar, -40, 40)) * self.scale_normalizer[cells], self.scale_floor)

    def _pool(self, candidates, target_doy):
        candidates = np.asarray(candidates, dtype=np.int64)
        if not len(candidates):
            raise ValueError("No eligible training donors: shorten H or supply more contiguous training data")
        window = max(float(_get(self.cfg, "clim_doy_window", 15)), 0.0)
        maximum = max(float(_get(self.cfg, "clim_max_window", 60)), window)
        step = max(float(_get(self.cfg, "clim_expand_step", 5)), 1.0)
        min_pool = max(int(_get(self.cfg, "clim_min_pool", 250)), 1)
        distances = _distance(self.doy[candidates], target_doy)
        while True:
            pool = candidates[distances <= window]
            if len(pool) >= min_pool or window >= maximum:
                break
            window = min(window + step, maximum)
        # If no season-matched donor exists, use the nearest calendar cohort.
        # This fallback is still restricted to complete training donors.
        if not len(pool):
            pool = candidates[distances == distances.min()]
        return pool

    def eligible_block_starts(self, H):
        """Expose the strict donor set for audit and reproducibility."""
        H = int(H)
        if H < 1:
            raise ValueError("H must be positive")
        mask = np.zeros(self.T, dtype=bool)
        mask[self.train_idx] = True
        bad = (~mask).astype(np.int64)
        # Every transition inside a donor block must advance exactly one day.
        gap = np.r_[0, np.diff(self.dates) != np.timedelta64(1, "D")].astype(np.int64)
        cs_bad, cs_gap = np.r_[0, np.cumsum(bad)], np.r_[0, np.cumsum(gap)]
        starts = np.arange(max(self.T - H + 1, 0), dtype=np.int64)
        good = ((cs_bad[starts + H] - cs_bad[starts]) == 0)
        good &= ((cs_gap[starts + H] - cs_gap[starts + 1]) == 0)
        return starts[good]

    def providers(self, origin, n_mc, H):
        origin, n_mc, H = int(origin), int(n_mc), int(H)
        if origin < self.train_idx[-1]:
            raise ValueError("Forecast origin precedes fitted training end; use a separately fitted inner-training baseline")
        if n_mc < 1 or H < 1 or origin < 0 or origin + H >= self.T:
            raise ValueError("Require positive n_mc/H and all forecast target dates present")
        if np.any(np.diff(self.dates[origin:origin + H + 1]) != np.timedelta64(1, "D")):
            raise ValueError("Forecast target dates must be consecutive calendar days")
        pool = self._pool(self.eligible_block_starts(H), self.doy[origin + 1])
        rng = np.random.default_rng(_seed(self.seed, origin, "historical_blocks", H))
        starts = rng.choice(pool, size=n_mc, replace=True)
        self.last_donor_starts = starts.copy()
        self.metadata["last_block_pool_size"] = int(len(pool))
        self.metadata["last_origin"] = origin
        self.metadata["last_H"] = H
        marginal_pools = {}
        mean_cache = {}

        def check(h, cells):
            h = int(h)
            cells = np.asarray(cells, dtype=np.int64).reshape(-1)
            if not 1 <= h <= H or np.any(cells < 0) or np.any(cells >= self.D):
                raise ValueError("Invalid positive lead or cell indices")
            return h, cells

        def raw(h, cells):
            h, cells = check(h, cells)
            return np.asarray(self.Y[np.ix_(starts + h - 1, cells)], dtype=float)

        def adjusted(h, cells):
            h, cells = check(h, cells)
            donors = starts + h - 1
            residual = (np.asarray(self.Y[np.ix_(donors, cells)], dtype=float) - self.mean(donors, cells)) / self.scale(donors, cells)
            return self.mean([origin + h], cells) + residual * self.scale([origin + h], cells)

        def marginal(h, cells):
            h, cells = check(h, cells)
            if h not in marginal_pools:
                marginal_pools[h] = self._pool(self.train_idx, self.doy[origin + h])
            p = marginal_pools[h]
            draws = _index_draws(_seed(self.seed, origin, "CLIM_MARGINAL", h), n_mc, cells, len(p))
            return np.asarray(self.Y[p[draws], cells[None, :]], dtype=float)

        def target_mean(h):
            if h not in mean_cache:
                fn = _get(self.pack, "origin_grid_mean")
                value = np.zeros(self.D) if fn is None else np.asarray(fn(origin, np.array([origin + h])), dtype=float).reshape(-1)
                if value.shape != (self.D,):
                    raise ValueError("pack.origin_grid_mean must return (n_dates, D)")
                mean_cache[h] = value + self.mu_tr
            return mean_cache[h]

        native = dict(zip(self.names, (raw, adjusted, marginal)))
        projected = {}
        for name, provider in native.items():
            def make_projected(draw):
                scores = {}
                def project(h, cells):
                    h, cells = check(h, cells)
                    center = target_mean(h)
                    if h not in scores:
                        score = np.zeros((n_mc, self.VtK.shape[0]))
                        for c0 in range(0, self.D, self.chunk):
                            cc = np.arange(c0, min(c0 + self.chunk, self.D))
                            score += (draw(h, cc) - center[cc]) @ self.VtK[:, cc].T
                        scores[h] = score
                    return center[cells] + scores[h] @ self.VtK[:, cells]
                return project
            projected[name] = make_projected(provider)
        return native, projected

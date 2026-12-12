#!/usr/bin/env python3
"""Create small artificial weather data for software tests, never paper results."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def generate(destination, seed=3121):
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-01", "2010-12-31", freq="D")
    n, height, width = len(dates), 8, 8
    xx, yy = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
    patterns = np.stack([np.ones_like(xx), xx, yy, xx * yy,
                         xx * xx - .4, np.sin(2 * yy), np.cos(2 * xx)], axis=-1)
    basis = np.linalg.qr(patterns.reshape(-1, 7))[0]
    monthly = pd.date_range("1999-01-01", "2010-12-01", freq="MS")
    t = np.arange(len(monthly))
    cov = pd.DataFrame({"date": monthly, "CO2": 365 + .13 * t,
                        "ONI": np.sin(t / 6) + .1 * rng.normal(size=len(t)),
                        "AMO": .2 * np.cos(t / 24)})
    cov["available_date"] = cov["date"] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=15)
    cov.to_csv(dest / "covariates_monthly_merged.csv", index=False)
    aligned = pd.merge_asof(pd.DataFrame({"date": dates}),
                           cov.rename(columns={"date": "period_date"}).sort_values("available_date"),
                           left_on="date", right_on="available_date", direction="backward")
    angle = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    innovation = rng.standard_t(7, size=(n, 7)) * np.sqrt(5 / 7)
    state = np.zeros_like(innovation)
    variance = np.ones(7)
    persistence = np.array([.78, .63, .44, .28, .2, .15, .1])
    for i in range(1, n):
        variance = .03 + .92 * variance + .05 * innovation[i - 1] ** 2
        state[i] = persistence * state[i - 1] + np.sqrt(variance) * innovation[i]
    scales = np.array([8., 5., 4., 3., 1., .6, .4])
    thermal = (12 + 10 * np.sin(angle - .8))[:, None] + 2 * yy.reshape(1, -1)
    thermal = thermal + .04 * (np.arange(n) / 365.25)[:, None]
    thermal = thermal + (.3 * aligned["ONI"].to_numpy())[:, None]
    values = thermal + (state * scales) @ basis.T + rng.normal(0, .12, (n, height * width))
    np.savez_compressed(dest / "chicago_temp_big.npz", date=dates.to_numpy(dtype="datetime64[D]"),
                        t2m=values.reshape(n, height, width).astype(np.float32),
                        latitude=np.linspace(49.75, 34., height),
                        longitude=np.linspace(-95.5, -79.75, width), units="degC")
    (dest / "SYNTHETIC_ONLY.txt").write_text("Artificial data for software checks. Not ERA5; not research results.\n")
    print(f"Created synthetic test inputs in {dest.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=3121)
    args = parser.parse_args()
    generate(args.output_dir, args.seed)

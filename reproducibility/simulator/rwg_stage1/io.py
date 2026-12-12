# rwg_stage1/io.py
import os
import numpy as np
import pandas as pd


# Explicit, paper-safe mapping (NO guessing)
REGION_FILE_MAP = {
    "chicago": "chicago_temp_big.npz",
    "la": "LA_temp_big.npz",
    "houston": "Houston_temp_big.npz",
    "denver": "denver_temp_big.npz",
    "nyc": "NYC_temp_big.npz",
}


def load_region_npz(data_root: str, region: str):
    """
    Load region NPZ exactly matching the project data layout.

    data_root: directory containing *_temp_big.npz files
    region: one of {"chicago","la","houston","denver","nyc"}

    Returns dict with:
      Y        : (T, D) flattened grid
      dates    : (T,) datetime64[ns]
      doy      : (T,) 1..366
      t_years  : (T,) float years since start
      H, W, D  : grid dimensions
    """
    region_key = region.lower()
    if region_key not in REGION_FILE_MAP:
        raise KeyError(
            f"Unknown region '{region}'. "
            f"Expected one of {list(REGION_FILE_MAP.keys())}"
        )

    npz_path = os.path.join(data_root, REGION_FILE_MAP[region_key])
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"[load_region_npz] Missing file: {npz_path}")

    dat = np.load(npz_path, allow_pickle=True)
    keys = list(dat.keys())

    # ---- dates ----
    if "date" not in keys:
        raise ValueError(f"{npz_path}: missing key 'date'")
    dates = pd.to_datetime(dat["date"]).to_numpy(dtype="datetime64[ns]")

    # ---- grid ----
    grid_key = None
    for k in ["t2m", "X", "grid", "temp", "temperature"]:
        if k in keys:
            grid_key = k
            break
    if grid_key is None:
        raise ValueError(f"{npz_path}: no grid key found in {keys}")

    X = np.asarray(dat[grid_key], dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"{npz_path}: expected (T,H,W), got {X.shape}")

    T, H, W = X.shape
    D = H * W
    Y = X.reshape(T, D)

    # ---- time features ----
    dates_d = dates.astype("datetime64[D]")
    doy = (dates_d - dates_d.astype("datetime64[Y]")).astype(int) + 1

    d0 = dates_d.min()
    t_years = (dates_d - d0).astype(int).astype(np.float64) / 365.25

    return {
        "Y": Y,
        "dates": dates,
        "doy": doy,
        "t_years": t_years,
        "H": int(H),
        "W": int(W),
        "D": int(D),
    }

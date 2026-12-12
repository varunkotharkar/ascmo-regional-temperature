"""Small deterministic I/O utilities shared by the revision driver."""
from __future__ import annotations
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path
import numpy as np


def stable_seed(seed, *parts):
    message = json.dumps([int(seed), *map(str, parts)], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:4], "little")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not callable(v)}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        return jsonable(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(jsonable(payload), f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def source_fingerprint(root):
    root = Path(root)
    h = hashlib.sha256()
    paths = [p for p in root.iterdir() if p.is_file() and p.suffix in {".py", ".json", ".sh"}]
    for folder in ["rwg_stage1", "rwg_revision", "configs"]:
        paths.extend(p for p in (root / folder).rglob("*") if p.is_file() and
                     p.suffix in {".py", ".json", ".sh"} and "__pycache__" not in p.parts)
    paths = sorted(paths)
    for p in paths:
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def runtime_versions():
    from importlib.metadata import version, PackageNotFoundError
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for key in ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "torch", "statsmodels"]:
        try:
            result[key] = version(key)
        except PackageNotFoundError:
            result[key] = None
    try:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        result["torch_cuda_version"] = torch.version.cuda
    except ImportError:
        result["cuda_available"] = False
    return result


def numerical_runtime(runtime):
    """Numerical package versions for resume; machine OS remains informational."""
    return {k: v for k, v in runtime.items() if k not in {"platform", "cuda_available"}}

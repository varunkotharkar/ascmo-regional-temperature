# rwg_stage1/pca.py
import numpy as np


class _SingularValues(np.ndarray):
    """Array preserving the full covariance trace for legacy three-value callers."""
    def __new__(cls, values, total_variance):
        obj = np.asarray(values, dtype=np.float32).view(cls)
        obj.total_variance = float(total_variance)
        return obj

    def __array_finalize__(self, source):
        if source is not None:
            self.total_variance = getattr(source, "total_variance", None)


def fit_train_pca_full_covariance(Y_tr: np.ndarray, device: str = "cpu", K_max: int = None,
                                  return_trace: bool = False):
    """
    If device starts with 'cuda':
      use torch.pca_lowrank to compute top-K_max EOFs on GPU.
    Else:
      use numpy SVD on CPU. An explicitly requested CUDA failure is an error.

    With return_trace=True return (mean, EOFs, singular_values, total_variance).
    The trace is computed from every centered grid cell, including omitted EOFs.
    The legacy three-tuple carries trace metadata on its singular-value array.
    """
    Y_tr = np.asarray(Y_tr)
    if Y_tr.ndim != 2:
        raise ValueError(f"Y_tr must be 2D (T,D). Got shape {Y_tr.shape}")

    if Y_tr.shape[0] < 2 or not np.isfinite(Y_tr).all():
        raise ValueError("PCA requires at least two finite training fields")
    mu = np.asarray(Y_tr, dtype=np.float64).mean(axis=0).astype(np.float32)
    X = (Y_tr - mu[None, :]).astype(np.float32)
    total_variance = float(np.sum(np.square(X, dtype=np.float64)) / (len(X) - 1))

    def result(Vt, singular_values):
        values = _SingularValues(singular_values, total_variance)
        out = (mu, np.asarray(Vt, dtype=np.float32), values)
        return out + (total_variance,) if return_trace else out

    use_gpu = (str(device).startswith("cuda") or str(device) == "gpu")
    if use_gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA PCA requested but no CUDA device is available")
        Xt = torch.from_numpy(X).to("cuda" if str(device) == "gpu" else device)
        q = int(K_max) if K_max is not None else min(X.shape)
        q = min(q, min(X.shape[0], X.shape[1]))
        # Extra power iterations reduce approximation error in the retained EOFs.
        U, S, V = torch.pca_lowrank(Xt, q=q, center=False, niter=7)
        Vt = V.T.contiguous()
        return result(Vt.detach().cpu().numpy(), S.detach().cpu().numpy())

    # CPU fallback
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return result(Vt, s)



def project_pcs(Y: np.ndarray, mu_tr: np.ndarray, Vt_tr: np.ndarray):
    """
    Project ALL times onto TRAIN EOF basis.
    PCs = (Y - mu) V, where V = Vt_tr^T.
    """
    Y = np.asarray(Y)
    mu_tr = np.asarray(mu_tr)
    Vt_tr = np.asarray(Vt_tr)

    X = Y - mu_tr[None, :]
    V = Vt_tr.T
    PCs = X @ V
    return PCs.astype(np.float32)


def explained_variance_from_svals(svals: np.ndarray, n_train: int, total_variance=None):
    """
    Compute explained variance (eigenvalues of sample covariance) from singular values.

    For centered X (n_train x D), covariance = X^T X / (n_train-1).
    If X = U diag(s) V^T then eigenvalues = s^2 / (n_train-1).

    Returns:
        evals: (K,) float64  (eigenvalues)
        ratio: (K,) float64  (explained variance ratio)
        cum  : (K,) float64  (cumulative explained variance ratio)
    """
    if total_variance is None:
        total_variance = getattr(svals, "total_variance", None)
    svals = np.asarray(svals, dtype=np.float64)
    if n_train <= 1:
        raise ValueError("Need n_train >= 2 to compute covariance eigenvalues.")

    evals = (svals ** 2) / float(n_train - 1)
    total = float(np.sum(evals)) if total_variance is None else float(total_variance)
    if not np.isfinite(total) or total < 0:
        raise ValueError("total_variance must be finite and nonnegative")
    if np.sum(evals) > total * (1 + 1e-5) + 1e-12:
        raise ValueError("Returned component variance exceeds supplied total variance")
    if total <= 0:
        # pathological, but keep safe
        ratio = np.zeros_like(evals)
        cum = np.zeros_like(evals)
    else:
        ratio = evals / total
        cum = np.cumsum(ratio)
    return evals, ratio, cum


def choose_K_train_explained_variance(
    svals: np.ndarray,
    n_train: int,
    ev_thresh: float = 0.99,
    K_max: int = None,
    K_grid=None,
    total_variance=None,
):
    """
    STRICT-CV K selection: choose K using TRAIN only based on explained variance.

    Two modes:
      (A) If K_grid is None: pick smallest K with cumEV >= ev_thresh (capped by K_max if given).
      (B) If K_grid is provided: pick smallest k in K_grid with cumEV[k] >= ev_thresh.

    Returns:
        K_star: int
        info: dict with cumEV (list), ev_ratio (list), evals (list)
    """
    if not (0.0 < float(ev_thresh) <= 1.0):
        raise ValueError("ev_thresh must be in (0,1].")

    evals, ratio, cum = explained_variance_from_svals(svals, n_train=n_train, total_variance=total_variance)

    # Determine the maximum feasible K from SVD rank
    K_rank = int(len(svals))
    if K_max is None:
        K_cap = K_rank
    else:
        K_cap = min(int(K_max), K_rank)

    if K_grid is None:
        # smallest K such that cumEV >= threshold
        k0 = int(np.searchsorted(cum[:K_cap], ev_thresh, side="left") + 1)
        K_star = min(max(1, k0), K_cap)
    else:
        # pick smallest k in grid satisfying threshold, else pick largest allowed in grid
        grid = [int(k) for k in K_grid]
        grid = sorted(set([k for k in grid if 1 <= k <= K_cap]))
        if len(grid) == 0:
            raise ValueError("K_grid has no valid entries after capping to rank/K_max.")
        K_star = None
        for k in grid:
            if float(cum[k - 1]) >= float(ev_thresh):
                K_star = int(k)
                break
        if K_star is None:
            K_star = int(grid[-1])

    info = {
        "evals": [float(x) for x in evals[:K_cap]],
        "ev_ratio": [float(x) for x in ratio[:K_cap]],
        "cum_ev": [float(x) for x in cum[:K_cap]],
        "K_cap": int(K_cap),
        "ev_thresh": float(ev_thresh),
        "total_variance": float(total_variance if total_variance is not None else
                                getattr(svals, "total_variance", np.sum(evals))),
        "threshold_met": bool(cum[K_star - 1] >= float(ev_thresh)),
    }
    return int(K_star), info


def choose_K_test_recon(
    Y: np.ndarray,
    mu_tr: np.ndarray,
    Vt_tr: np.ndarray,
    PCs_all: np.ndarray,
    test_idx: np.ndarray,
    K_grid,
    K_max: int
):
    """
    NON-STRICT (uses TEST): Choose K* by TEST MSE in reconstruction space.

    Keep for ablations/debugging only. Do NOT use for strict CV.
    """
    mse_curve = {}
    Y_te = Y[test_idx]
    best_k = None
    best_mse = np.inf

    for k in K_grid:
        k = int(min(k, K_max, Vt_tr.shape[0]))
        VtK = Vt_tr[:k]
        PCSK = PCs_all[:, :k]
        Y_hat = mu_tr[None, :] + PCSK @ VtK
        err = Y_te - Y_hat[test_idx]
        mse = float(np.mean(err * err))
        mse_curve[int(k)] = mse
        if mse < best_mse:
            best_mse = mse
            best_k = int(k)

    return best_k, mse_curve

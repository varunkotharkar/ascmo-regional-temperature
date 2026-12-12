import numpy as np


def reconstruct_from_pcs(mu: np.ndarray, VtK: np.ndarray, PCsK: np.ndarray):
    """Reconstruct large-scale field from PC coefficients.

    Parameters
    ----------
    mu : (D,) ndarray
        TRAIN mean field.
    VtK : (K, D) ndarray
        TRAIN EOF loadings (row = EOF_k).
    PCsK : (T, K) or (K,) ndarray
        PC coefficients.

    Returns
    -------
    Y_ls : (T, D) or (D,) ndarray
    """
    if PCsK.ndim == 1:
        return mu + PCsK @ VtK
    return mu[None, :] + PCsK @ VtK


def principal_angles(Va: np.ndarray, Vb: np.ndarray):
    """Compute principal angles between two subspaces spanned by columns of Va and Vb.

    Va, Vb are (D, K) with orthonormal columns (or close).
    Returns angles in radians, length = min(Ka, Kb).
    """
    Va = np.asarray(Va, dtype=np.float64)
    Vb = np.asarray(Vb, dtype=np.float64)
    # Orthonormalize (QR) for numerical safety
    Qa, _ = np.linalg.qr(Va)
    Qb, _ = np.linalg.qr(Vb)
    M = Qa.T @ Qb
    s = np.linalg.svd(M, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return np.arccos(s)


def subspace_distance(Va: np.ndarray, Vb: np.ndarray, metric: str = "proj_fro"):
    """Distance between subspaces.

    metric='proj_fro' returns ||P_a - P_b||_F where P = QQ^T.
    This is 0 iff subspaces are identical.
    """
    Va = np.asarray(Va, dtype=np.float64)
    Vb = np.asarray(Vb, dtype=np.float64)
    Qa, _ = np.linalg.qr(Va)
    Qb, _ = np.linalg.qr(Vb)
    if metric == "proj_fro":
        Pa = Qa @ Qa.T
        Pb = Qb @ Qb.T
        return float(np.linalg.norm(Pa - Pb, ord="fro"))
    raise ValueError(f"Unknown metric: {metric}")


def explained_variance_overlap(Vt_a: np.ndarray, Vt_b: np.ndarray):
    """Overlap score = mean squared cosine between corresponding EOFs (order-dependent).
    Vt_* are (K,D) with row-orthonormal EOFs.
    """
    A = Vt_a @ Vt_b.T
    return float(np.mean(np.diag(A) ** 2))

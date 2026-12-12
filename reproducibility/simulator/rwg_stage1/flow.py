# rwg_stage1/flow.py
import numpy as np
import torch

class MarginalQuantileFlow:
    """
    Lightweight 'flow' that matches per-dimension empirical marginals of TRAIN whitened residuals.
    This is not a full multivariate normalizing flow, but it is:
      - TRAIN-only
      - fast and stable
      - gives heavier tails vs Gaussian
    It implements the interface expected by simulation.py: flow.inv(z_torch) -> torch.Tensor
    """
    def __init__(self, z_w_tr: np.ndarray):
        z = np.asarray(z_w_tr, dtype=np.float64)
        if z.ndim != 2:
            raise ValueError(f"z_w_tr must be 2D (N,K). Got {z.shape}")
        self.K = z.shape[1]
        self.sorted = [np.sort(z[:, j]) for j in range(self.K)]
        self.n = z.shape[0]

    @staticmethod
    def _phi(z: np.ndarray) -> np.ndarray:
        # Standard normal CDF using erf
        from math import erf
        return 0.5 * (1.0 + np.vectorize(erf)(z / np.sqrt(2.0)))

    def inv(self, z_base) -> torch.Tensor:
        """Accepts torch.Tensor or np.ndarray; returns torch.Tensor."""

        if isinstance(z_base, np.ndarray):
            z_np = z_base.astype(np.float64, copy=False)
            device = None
        else:
            z_np = z_base.detach().cpu().numpy().astype(np.float64, copy=False)
            device = z_base.device
        z = z_np
        u = self._phi(z)
        u = np.clip(u, 1e-6, 1.0 - 1e-6)

        out = np.zeros_like(z, dtype=np.float64)
        for j in range(self.K):
            q = self.sorted[j]
            idx = u[:, j] * (self.n - 1)
            lo = np.floor(idx).astype(int)
            hi = np.minimum(lo + 1, self.n - 1)
            w = idx - lo
            out[:, j] = (1.0 - w) * q[lo] + w * q[hi]

        return torch.tensor(out, dtype=torch.float32, device=(device if device is not None else 'cpu'))

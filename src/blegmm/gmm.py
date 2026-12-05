"""
Naive Bayes Gaussian Mixture Model and EM trainer (Sections II & III, Algorithm 1).
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .data import NOISE_FLOOR_DBM
from .topology import CELLS, N_CELLS, cell_center_distance

# Section IV-C wireless log-distance propagation model parameters
P_D0_DBM = -64.63
D0_M = 1.0
PATH_LOSS_ALPHA = 0.8891
SELF_CELL_RSSI_DBM = -60.0
INIT_VARIANCE_DBM2 = 5.45


def init_propagation_params(
    feature_cells: tuple[int, ...] = CELLS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Initialize ``(pi, mu, var)`` via the log-distance path loss model (Section IV-C).

    - ``pi`` is uniform over the ``N = 15`` cells.
    - ``mu[c, j] = -60 dBm`` when ``feature_cells[j] == c+1`` (same cell),
      ``-115 dBm`` when on different floors, and
      ``P_d0 - 10 * alpha * log10(d / d0)`` on the same floor.
    - ``var`` is initialized uniformly to ``5.45``.
    """
    d = len(feature_cells)
    pi = np.full(N_CELLS, 1.0 / N_CELLS, dtype=np.float64)
    mu = np.empty((N_CELLS, d), dtype=np.float64)
    for c_idx, cell_c in enumerate(CELLS):
        for f_idx, cell_j in enumerate(feature_cells):
            if cell_j == cell_c:
                mu[c_idx, f_idx] = SELF_CELL_RSSI_DBM
            else:
                dist = cell_center_distance(cell_c, cell_j)
                if not np.isfinite(dist):
                    mu[c_idx, f_idx] = NOISE_FLOOR_DBM
                else:
                    val = P_D0_DBM - 10.0 * PATH_LOSS_ALPHA * np.log(max(dist, D0_M) / D0_M)
                    mu[c_idx, f_idx] = float(np.clip(val, NOISE_FLOOR_DBM, SELF_CELL_RSSI_DBM))
    var = np.full((N_CELLS, d), INIT_VARIANCE_DBM2, dtype=np.float64)
    return pi, mu, var


class NaiveBayesGMM:
    """
    Diagonal-covariance (Naive Bayes) N-component Gaussian Mixture Model.

    Supports unsupervised, semi-supervised, and supervised EM training (Algorithm 1).
    """

    def __init__(self, n_components: int = N_CELLS) -> None:
        self.n_components = n_components
        self.pi_: np.ndarray | None = None
        self.mu_: np.ndarray | None = None
        self.var_: np.ndarray | None = None
        self.log_likelihood_history_: list[float] = []
        self.n_iter_: int = 0

    def _log_joint(self, X: np.ndarray, pi: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
        x64 = np.asarray(X, dtype=np.float64)
        prec = 1.0 / var  # (N, D)
        const = np.log(np.maximum(pi, 1e-12)) - 0.5 * np.sum(
            np.log(2.0 * np.pi * var) + (mu * mu) * prec, axis=1
        )
        return -0.5 * ((x64 * x64) @ prec.T) + (x64 @ (mu * prec).T) + const[None, :]

    def fit(
        self,
        X: np.ndarray,
        labels: np.ndarray | None = None,
        init_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        feature_cells: tuple[int, ...] = CELLS,
        tol: float = 0.01,
        max_iter: int = 100,
        min_var: float = INIT_VARIANCE_DBM2,
    ) -> "NaiveBayesGMM":
        """
        Run Expectation-Maximization (Algorithm 1).

        Args:
            X: RSSI matrix of shape ``(K, D)``.
            labels: Optional 1D int array of length ``K`` with 0-based class indices ``0..N-1``
                for labeled samples and ``-1`` for unlabeled samples.
            init_params: Optional ``(pi, mu, var)`` tuple; defaults to ``init_propagation_params``.
            tol: Relative log-likelihood change threshold (Section III-C uses ``0.01`` = 1%).
        """
        x64 = np.asarray(X, dtype=np.float64)
        k_samples, d_feats = x64.shape
        if k_samples == 0:
            raise ValueError("Cannot fit NaiveBayesGMM on 0 samples.")

        if init_params is None:
            pi, mu, var = init_propagation_params(feature_cells=feature_cells)
        else:
            pi, mu, var = (np.array(a, dtype=np.float64, copy=True) for a in init_params)

        if mu.shape != (self.n_components, d_feats):
            raise ValueError(f"Expected mu shape {(self.n_components, d_feats)}, got {mu.shape}")
        var = np.maximum(var, min_var)

        has_labels = labels is not None
        if has_labels:
            labels_arr = np.asarray(labels, dtype=np.int64)
            labeled_mask = labels_arr >= 0
            labeled_rows = np.flatnonzero(labeled_mask)
            labeled_cls = labels_arr[labeled_mask]
        else:
            labeled_rows = np.empty(0, dtype=np.int64)
            labeled_cls = np.empty(0, dtype=np.int64)

        history: list[float] = []
        x_sq = x64 * x64

        for it in range(max_iter):
            # E-step
            log_joint = self._log_joint(x64, pi, mu, var)
            log_norm = logsumexp(log_joint, axis=1, keepdims=True)
            ll = float(np.sum(log_norm))
            history.append(ll)

            gamma = np.exp(log_joint - log_norm)
            if len(labeled_rows) > 0:
                gamma[labeled_rows, :] = 0.0
                gamma[labeled_rows, labeled_cls] = 1.0

            if len(history) >= 2:
                prev_ll = history[-2]
                rel_change = abs(ll - prev_ll) / max(abs(prev_ll), 1e-12)
                if rel_change < tol:
                    break

            # M-step
            gamma_sum = gamma.sum(axis=0)
            active = gamma_sum >= 1e-6

            pi_new = np.maximum(gamma_sum / k_samples, 1e-12)
            pi = pi_new / pi_new.sum()

            if np.any(active):
                ga = gamma[:, active]
                denom = gamma_sum[active, None]
                mu_active = (ga.T @ x64) / denom
                ex2 = (ga.T @ x_sq) / denom
                var_active = np.maximum(ex2 - mu_active * mu_active, min_var)
                mu[active] = mu_active
                var[active] = var_active

        self.pi_ = pi
        self.mu_ = mu
        self.var_ = var
        self.log_likelihood_history_ = history
        self.n_iter_ = len(history)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Posterior class probabilities ``p(C=c | S=s, theta)`` (Eq. 5)."""
        if self.pi_ is None or self.mu_ is None or self.var_ is None:
            raise RuntimeError("Model has not been fitted.")
        lj = self._log_joint(X, self.pi_, self.mu_, self.var_)
        ln = logsumexp(lj, axis=1, keepdims=True)
        return np.exp(lj - ln)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return 0-based predicted cell indices ``0..N-1``."""
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_cells(self, X: np.ndarray) -> np.ndarray:
        """Return 1-based predicted cell IDs ``1..N``."""
        return self.predict(X) + 1

    def sample(
        self,
        n_per_cell: int,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate uniform per-cell samples ``(X, y_idx)`` for constructed-sample eval (Section V-A)."""
        if self.mu_ is None or self.var_ is None:
            raise RuntimeError("Model has not been fitted.")
        rng = rng or np.random.default_rng(42)
        std = np.sqrt(self.var_)
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for c in range(self.n_components):
            s = rng.normal(loc=self.mu_[c], scale=std[c], size=(n_per_cell, self.mu_.shape[1]))
            s = np.clip(s, NOISE_FLOOR_DBM, -30.0).astype(np.float32)
            xs.append(s)
            ys.append(np.full(n_per_cell, c, dtype=np.int64))
        X_out = np.vstack(xs)
        y_out = np.concatenate(ys)
        perm = rng.permutation(len(y_out))
        return X_out[perm], y_out[perm]


def deterministic_predict_cells(X: np.ndarray, feature_cells: tuple[int, ...] = CELLS) -> np.ndarray:
    """Section V-F baseline: assign each sample to the cell of the strongest RSSI scanner."""
    cells_arr = np.asarray(feature_cells, dtype=np.int64)
    return cells_arr[np.argmax(X, axis=1)]

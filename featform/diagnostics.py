"""Measurements of *whether* and *where* a network has formed features.

All of them compare something the network learned with the planted subspace
span(U), which is known here and never known in real data.

* ``subspace_overlap(M, U)`` = tr(P_U M) / tr(M) for a PSD d x d matrix M.
  For a matrix with no preferred direction (e.g. W^T W at initialisation) it is
  about k/d; for a matrix supported on span(U) it is 1.
* ``movement_overlap``: the same quantity for (W_t - W_0)^T (W_t - W_0), i.e.
  the fraction of first-layer *movement* that points into the true subspace.
  This isolates learning from the isotropic initial weights.
* ``principal_angle_cosines``: cosines of the principal angles between span(U)
  and the top-k eigenvectors of M.
* ``matrix_correlation``: Pearson correlation of the entries of two matrices;
  this is the statistic used to test the Neural Feature Ansatz (W^T W is
  proportional to the average gradient outer product of the trained network,
  Radhakrishnan, Beaglehole, Pandit & Belkin, Science 2024).
"""

from __future__ import annotations

import numpy as np


def subspace_overlap(M: np.ndarray, U: np.ndarray) -> float:
    P = U @ U.T
    return float(np.trace(P @ M) / np.trace(M))


def movement_overlap(W: np.ndarray, W0: np.ndarray, U: np.ndarray) -> float:
    D = np.asarray(W) - np.asarray(W0)
    tot = float(np.sum(D * D))
    if tot == 0.0:
        return float("nan")
    return float(np.sum((D @ U) ** 2) / tot)


def principal_angle_cosines(M: np.ndarray, U: np.ndarray) -> np.ndarray:
    k = U.shape[1]
    evals, evecs = np.linalg.eigh(M)
    top = evecs[:, np.argsort(evals)[::-1][:k]]
    return np.clip(np.linalg.svd(U.T @ top, compute_uv=False), 0.0, 1.0)


def agop(grads: np.ndarray) -> np.ndarray:
    """Average gradient outer product (1/n) sum_i grad_i grad_i^T."""
    return grads.T @ grads / grads.shape[0]


def matrix_correlation(A: np.ndarray, B: np.ndarray) -> float:
    a, b = A.ravel() - A.mean(), B.ravel() - B.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def normalized_excess_risk(pred: np.ndarray, mean: np.ndarray) -> float:
    """E[(f - g)^2] / Var(g) on noiseless test targets (0 = Bayes, 1 = zero)."""
    return float(np.mean((pred - mean) ** 2) / np.var(mean))

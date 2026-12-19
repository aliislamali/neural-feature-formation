"""Non-network learners, all tuned on the same validation set as the networks.

* ``linear_ridge``     - linear factor model (cannot see the interaction at all).
* ``kernel_ridge``     - KRR with the infinite-width NTK or random-feature kernel:
                         what a network trained in the lazy regime converges to.
* ``rfm``              - Recursive Feature Machine (Radhakrishnan et al. 2024):
                         a kernel machine that *learns a metric* M from the
                         average gradient outer product of its own predictor.
                         It forms features without backpropagation.
* ``hermite_oracle``   - OLS on all degree <= 2 Hermite polynomials of the TRUE
                         indices z = U^T x.  Unavailable in practice; it shows
                         what is achievable once the features are known.
"""

from __future__ import annotations

import numpy as np
import torch

from .data import FactorTask, hermite_oracle_features
from .diagnostics import normalized_excess_risk
from .kernels import ntk_kernel, rf_kernel

LAMBDA_GRID = np.logspace(-9, 1, 11)


def _pick(preds_val, preds_test, y_val):
    errs = [np.mean((p - y_val) ** 2) for p in preds_val]
    i = int(np.argmin(errs))
    return preds_test[i], i


def linear_ridge(Xtr, ytr, Xva, yva, Xte):
    n, d = Xtr.shape
    mu_x, mu_y = Xtr.mean(0), ytr.mean()
    Xc = Xtr - mu_x
    evals, evecs = np.linalg.eigh(Xc.T @ Xc / n)
    proj = evecs.T @ (Xc.T @ (ytr - mu_y) / n)
    pv, pt = [], []
    for lam in LAMBDA_GRID:
        beta = evecs @ (proj / (evals + lam))
        pv.append((Xva - mu_x) @ beta + mu_y)
        pt.append((Xte - mu_x) @ beta + mu_y)
    pred, i = _pick(pv, pt, yva)
    return pred, {"lambda": float(LAMBDA_GRID[i])}


def _krr_grid(K, y, Kv, Kt, yva, lams):
    """Tune the ridge penalty on validation data (Cholesky per penalty)."""
    dt = torch.float64
    K, Kv, Kt = (torch.as_tensor(a, dtype=dt) for a in (K, Kv, Kt))
    y_t, yv_t = torch.as_tensor(y, dtype=dt), torch.as_tensor(yva, dtype=dt)
    best = (np.inf, None, None)
    for lam in lams:
        try:
            coef = _ridge_solve(K, y_t, lam)
        except torch.linalg.LinAlgError:
            continue
        v = float(torch.mean((Kv @ coef - yv_t) ** 2))
        if v < best[0]:
            best = (v, (Kt @ coef).numpy(), float(lam))
    return best[1], {"lambda": best[2], "val_mse": best[0]}


def kernel_ridge(Xtr, ytr, Xva, yva, Xte, kind: str = "ntk", lams=LAMBDA_GRID):
    kern = {"ntk": ntk_kernel, "rf": rf_kernel}[kind]
    return _krr_grid(kern(Xtr, Xtr), ytr, kern(Xva, Xtr), kern(Xte, Xtr), yva, lams)


def hermite_oracle(task: FactorTask, Xtr, ytr, Xte):
    F = hermite_oracle_features(Xtr @ task.U)
    beta, *_ = np.linalg.lstsq(F, ytr, rcond=None)
    return hermite_oracle_features(Xte @ task.U) @ beta, {}


# --------------------------------------------------------------------------
# Recursive Feature Machine with a Laplace kernel
# --------------------------------------------------------------------------

def _mahalanobis_dist(A: torch.Tensor, B: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    AM, BM = A @ M, B @ M
    sq = (AM * A).sum(1)[:, None] + (BM * B).sum(1)[None, :] - 2.0 * AM @ B.T
    return torch.sqrt(torch.clamp(sq, min=0.0))


def _ridge_solve(K: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    n = K.shape[0]
    A = K + n * lam * torch.eye(n, dtype=K.dtype)
    L = torch.linalg.cholesky(A)
    return torch.cholesky_solve(y[:, None], L)[:, 0]


def rfm(Xtr, ytr, Xva, yva, Xte, iters: int = 5, bandwidths=(None,),
        lams=(1e-8, 1e-6, 1e-4, 1e-2), agop_points: int = 4000, seed: int = 0,
        return_metric: bool = False):
    """Recursive Feature Machine.

    Each iteration: fit Laplace-kernel ridge regression with metric M, compute
    the AGOP of the fitted predictor on (a subsample of) the training inputs,
    and set M <- AGOP.  We rescale M to trace d after every update so that a
    single bandwidth grid stays meaningful across iterations; this rescaling is
    our choice (the bandwidth is tuned on validation data anyway).  The
    (iteration, bandwidth, ridge) triple with the best validation MSE is used.
    """
    dt = torch.float64
    Xtr_t, Xva_t, Xte_t = (torch.as_tensor(a, dtype=dt) for a in (Xtr, Xva, Xte))
    y_t = torch.as_tensor(ytr, dtype=dt)
    n, d = Xtr.shape
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(agop_points, n), replace=False)
    bws = [float(np.sqrt(d)) * 2.0 if b is None else b for b in bandwidths]
    M = torch.eye(d, dtype=dt)
    best = (np.inf, None, None)
    metrics, per_iter = [], []
    for it in range(iters + 1):
        D = _mahalanobis_dist(Xtr_t, Xtr_t, M)
        Dv = _mahalanobis_dist(Xva_t, Xtr_t, M)
        Dt = _mahalanobis_dist(Xte_t, Xtr_t, M)
        best_it = (np.inf, None)
        for L in bws:
            K, Kv, Kt = torch.exp(-D / L), torch.exp(-Dv / L), torch.exp(-Dt / L)
            for lam in lams:
                coef = _ridge_solve(K, y_t, lam)
                v = float(torch.mean((Kv @ coef - torch.as_tensor(yva, dtype=dt)) ** 2))
                if v < best_it[0]:
                    best_it = (v, (L, lam, coef))
                if v < best[0]:
                    best = (v, (Kt @ coef).numpy(), {"iter": it, "bandwidth": L, "lambda": lam})
        metrics.append(M.numpy().copy())
        L_, lam_, coef_ = best_it[1]
        per_iter.append({"val_mse": best_it[0],
                         "pred": (torch.exp(-Dt / L_) @ coef_).numpy()})
        if it == iters:
            break
        # AGOP of the best predictor of this iteration.
        L, lam, coef = best_it[1]
        Ds = D[idx]
        Ks = torch.exp(-Ds / L)
        with torch.no_grad():
            C = torch.where(Ds > 1e-10, coef[None, :] * Ks / Ds.clamp(min=1e-10),
                            torch.zeros_like(Ds))
            Xs = Xtr_t[idx]
            G = -(C.sum(1)[:, None] * Xs - C @ Xtr_t) @ M / L
            Mnew = G.T @ G / G.shape[0]
        M = Mnew * d / torch.trace(Mnew)
    pred, info = best[1], best[2]
    info["per_iter"] = per_iter  # iteration 0 is plain Laplace-kernel ridge
    if return_metric:
        info["metrics"] = metrics
    return pred, info


def evaluate(pred: np.ndarray, mean_test: np.ndarray) -> float:
    return normalized_excess_risk(pred, mean_test)

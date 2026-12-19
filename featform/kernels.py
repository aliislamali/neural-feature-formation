"""Neural tangent kernels, random-feature kernels and kernel regression.

Conventions match ``nets.TwoLayerReLU``: inputs enter as x / sqrt(d), and the
NTK is normalised as an *average over neurons*, so that gradient descent with
learning rate eta0 moves the training predictions by
-eta0 * Theta (f - y) / n per step at initialisation.

For w ~ N(0, I_d), a ~ N(0, 1), u = x / sqrt(d), v = x' / sqrt(d) and theta the
angle between u and v (Cho & Saul 2009, arc-cosine kernels):

    E[relu(w.u) relu(w.v)]  = |u||v| (sin theta + (pi - theta) cos theta) / (2 pi)
    E[relu'(w.u) relu'(w.v)] = (pi - theta) / (2 pi)

    Theta(x, x') = E[relu relu] + (u.v) E[a^2] E[relu' relu']       (NTK)
    K_RF(x, x')  = E[relu relu]                                     (random features)

K_RF is the infinite-width kernel of training the output layer alone, i.e.
the random-feature model behind Kelly, Malamud & Zhou (2024).
"""

from __future__ import annotations

import numpy as np
import torch


def _angles(X1: np.ndarray, X2: np.ndarray):
    d = X1.shape[1]
    U, V = X1 / np.sqrt(d), X2 / np.sqrt(d)
    nu = np.linalg.norm(U, axis=1)
    nv = np.linalg.norm(V, axis=1)
    dot = U @ V.T
    cos = np.clip(dot / np.outer(nu, nv), -1.0, 1.0)
    theta = np.arccos(cos)
    return dot, np.outer(nu, nv), theta


def rf_kernel(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    _, norms, th = _angles(X1, X2)
    return norms * (np.sin(th) + (np.pi - th) * np.cos(th)) / (2 * np.pi)


def ntk_kernel(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    dot, norms, th = _angles(X1, X2)
    first = norms * (np.sin(th) + (np.pi - th) * np.cos(th)) / (2 * np.pi)
    second = dot * (np.pi - th) / (2 * np.pi)
    return first + second


def empirical_ntk(net, X1, X2=None, layers: str = "both") -> np.ndarray:
    """Empirical NTK of ``net`` (average over neurons; see module docstring).

    Computed in closed form from the hidden activations, which is exact for a
    two-layer network (any activation with a derivative ``net.dact``).  ``layers`` is "both", "first" or "second".
    """
    with torch.no_grad():
        X1t = net._t(X1)
        X2t = X1t if X2 is None else net._t(X2)
        m = net.W.shape[0]
        h1 = X1t @ net.W.T * net.inv_sqrt_d
        h2 = X2t @ net.W.T * net.inv_sqrt_d
        K = torch.zeros(X1t.shape[0], X2t.shape[0], dtype=net.dtype)
        if layers in ("both", "second"):
            K += net.act(h1) @ net.act(h2).T / m
        if layers in ("both", "first"):
            d1 = net.dact(h1) * net.a[None, :]
            d2 = net.dact(h2) * net.a[None, :]
            dots = X1t @ X2t.T / net.d
            K += dots * (d1 @ d2.T) / m
        # Undo the parametrisation scale so that this is the kernel eta0 sees.
        cfg = net.cfg
        K *= (net.scale ** 2) * net.lr / cfg.eta0 * m
        return K.cpu().numpy().astype(np.float64)


def autograd_ntk(net, X1, X2=None) -> np.ndarray:
    """Reference implementation via per-example Jacobians (slow; for tests)."""
    X1t = net._t(X1)
    X2t = X1t if X2 is None else net._t(X2)

    def jac(X):
        rows = []
        for x in X:
            W = net.W.clone().requires_grad_(True)
            a = net.a.clone().requires_grad_(True)
            h = (x[None, :] @ W.T) * net.inv_sqrt_d
            f = net.scale * (net.act(h) @ a)
            gW, ga = torch.autograd.grad(f.sum(), [W, a])
            rows.append(torch.cat([gW.reshape(-1), ga]))
        return torch.stack(rows)

    J1, J2 = jac(X1t), jac(X2t)
    # eta * J J^T is the per-step kernel; divide by eta0 to match the convention.
    return (net.lr / net.cfg.eta0 * (J1 @ J2.T)).detach().numpy().astype(np.float64)


# --------------------------------------------------------------------------
# Kernel regression
# --------------------------------------------------------------------------

def krr_fit_predict(K_train: np.ndarray, y: np.ndarray, K_test: np.ndarray,
                    lam: float) -> np.ndarray:
    """Kernel ridge regression minimising (1/n)||f - y||^2 + lam ||f||_H^2."""
    n = K_train.shape[0]
    A = K_train + n * lam * np.eye(n)
    coef = np.linalg.solve(A, y)
    return K_test @ coef


def krr_path(K_train: np.ndarray, y: np.ndarray, K_tests: list[np.ndarray],
             lams) -> list[list[np.ndarray]]:
    """KRR predictions for several penalties via one eigendecomposition."""
    n = K_train.shape[0]
    evals, evecs = np.linalg.eigh(K_train)
    evals = np.clip(evals, 0.0, None)
    proj = evecs.T @ y
    out = []
    for lam in lams:
        coef = evecs @ (proj / (evals + n * lam))
        out.append([Kt @ coef for Kt in K_tests])
    return out


def kernel_gd_predict(K_train: np.ndarray, y: np.ndarray, K_test: np.ndarray,
                      eta0: float, steps: int) -> np.ndarray:
    """Exact output of ``steps`` GD steps on the *linearised* model.

    f_{t+1} = f_t - eta0 * K (f_t - y) / n, f_0 = 0.  The test prediction is
    K_test * sum_t (eta0/n) (I - eta0 K/n)^t y, evaluated spectrally.
    """
    n = K_train.shape[0]
    lam, V = np.linalg.eigh(K_train / n)
    lam = np.clip(lam, 0.0, None)
    q = 1.0 - eta0 * lam
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(lam > 1e-14, (1.0 - q ** steps) / (eta0 * lam), steps)
    coef = V @ (s * (V.T @ y)) * eta0 / n
    return K_test @ coef


def kernel_target_alignment(K: np.ndarray, y: np.ndarray) -> float:
    """Centred kernel-target alignment (Cortes, Mohri & Rostamizadeh 2012)."""
    n = K.shape[0]
    H = np.eye(n) - 1.0 / n
    Kc = H @ K @ H
    yc = y - y.mean()
    return float(yc @ Kc @ yc / (np.linalg.norm(Kc) * (yc @ yc)))


def kernel_distance(K0: np.ndarray, K1: np.ndarray) -> float:
    """1 - cosine similarity of two Gram matrices (Fort et al. 2020)."""
    return float(1.0 - np.sum(K0 * K1) / (np.linalg.norm(K0) * np.linalg.norm(K1)))

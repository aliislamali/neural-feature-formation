"""Planted nonlinear factor model of the cross-section of returns.

Each "stock" has ``d`` standardised characteristics ``x ~ N(0, I_d)``.  Its
next-period return depends on the characteristics only through ``k`` hidden
linear combinations ``z = U^T x`` (``U`` is a random ``d x k`` matrix with
orthonormal columns), through a known nonlinear link ``g``:

    y = g(U^T x) + eps,      eps ~ N(0, sigma^2).

This is a *multi-index model*.  It is the textbook setting in which the theory
of feature learning makes sharp predictions, and it is also a reasonable
caricature of characteristic-based asset pricing: a few latent "factor tilts"
interact nonlinearly, and the econometrician does not know which combinations
of the many observed characteristics matter.

Every target is normalised so that ``Var g(z) = 1`` and ``E g(z) = 0``.  The
noise level is set through the *oracle R^2*, the out-of-sample R^2 of the true
conditional mean: ``R2* = 1 / (1 + sigma^2)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SQRT2 = np.sqrt(2.0)


def _interaction(z: np.ndarray) -> np.ndarray:
    # z1 z2 and (z1^2 - 1)/sqrt(2) are orthonormal degree-2 Hermite polynomials,
    # so the sum has variance 2; divide by sqrt(2).  No degree-1 component:
    # E[g(z) z] = 0, hence the best *linear* predictor of y is exactly zero.
    return (z[:, 0] * z[:, 1] + (z[:, 0] ** 2 - 1.0) / SQRT2) / SQRT2


def _interaction_grad(z: np.ndarray) -> np.ndarray:
    g1 = (z[:, 1] + SQRT2 * z[:, 0]) / SQRT2
    g2 = z[:, 0] / SQRT2
    return np.stack([g1, g2], axis=1)


def _staircase(z: np.ndarray) -> np.ndarray:
    # z1 (degree 1) + z1 z2 (degree 2), orthonormal, variance 2.
    return (z[:, 0] + z[:, 0] * z[:, 1]) / SQRT2


def _staircase_grad(z: np.ndarray) -> np.ndarray:
    return np.stack([(1.0 + z[:, 1]) / SQRT2, z[:, 0] / SQRT2], axis=1)


TARGETS = {
    "interaction": (_interaction, _interaction_grad),
    "staircase": (_staircase, _staircase_grad),
}


@dataclass
class FactorTask:
    """A draw of the planted model: dimensions, hidden subspace, link, noise."""

    d: int
    k: int
    U: np.ndarray
    target: str
    r2_oracle: float

    @property
    def sigma(self) -> float:
        return float(np.sqrt(1.0 / self.r2_oracle - 1.0))

    def g(self, X: np.ndarray) -> np.ndarray:
        return TARGETS[self.target][0](X @ self.U)

    def grad_g(self, X: np.ndarray) -> np.ndarray:
        """Gradient of the true conditional mean with respect to x (n x d)."""
        return TARGETS[self.target][1](X @ self.U) @ self.U.T

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = rng.standard_normal((n, self.d))
        mean = self.g(X)
        y = mean + self.sigma * rng.standard_normal(n)
        return X, y, mean

    def true_agop(self, n_mc: int = 200_000, seed: int = 0) -> np.ndarray:
        """E[grad g grad g^T], the population average gradient outer product."""
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n_mc, self.d))
        G = self.grad_g(X)
        return G.T @ G / n_mc


def make_task(d: int, target: str = "interaction", r2_oracle: float = 0.9,
              k: int = 2, seed: int = 0) -> FactorTask:
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose from {sorted(TARGETS)}")
    if not 0.0 < r2_oracle <= 1.0:
        raise ValueError("r2_oracle must lie in (0, 1]")
    rng = np.random.default_rng(seed)
    Q, R = np.linalg.qr(rng.standard_normal((d, k)))
    Q = Q * np.sign(np.diag(R))  # Haar-distributed orthonormal frame
    return FactorTask(d=d, k=k, U=Q, target=target, r2_oracle=r2_oracle)


def hermite_oracle_features(Z: np.ndarray) -> np.ndarray:
    """All Hermite polynomials of degree <= 2 in the true indices z (k = 2)."""
    z1, z2 = Z[:, 0], Z[:, 1]
    return np.stack([np.ones_like(z1), z1, z2, z1 ** 2 - 1, z1 * z2, z2 ** 2 - 1], axis=1)

"""Two-layer ReLU networks with an explicit richness knob.

    f(x) = alpha * m^(-gamma) * sum_i a_i relu(w_i . x / sqrt(d))

* ``gamma = 1/2`` is the NTK parametrisation (Jacot, Gabriel & Hongler 2018).
* ``gamma = 1`` is the mean-field parametrisation (Mei, Montanari & Nguyen
  2018; Chizat & Bach 2018).  For a network with one hidden layer it coincides
  with muP (Yang & Hu 2021) once learning rates are scaled as below.
* ``alpha`` is the output scale of Chizat, Oyallon & Bach (2019): large alpha
  drives *any* parametrisation into the lazy regime.

Two implementation choices make the regimes directly comparable.

1. **Antisymmetric ("doubling") initialisation.**  Neurons come in pairs with
   identical first-layer weights and opposite output weights, so f_0 == 0
   (up to floating-point rounding).  Without it, the random initial function has variance alpha^2
   m^(1 - 2 gamma), which in the lazy limit would blow up and has to be fixed
   by some other centring trick.

2. **Learning rate eta = eta0 * m^(2 gamma - 1) / alpha^2.**  With this choice
   the *function-space* dynamics at initialisation are identical for every
   (alpha, gamma, m): df/dt = -eta0 * Theta_hat (f - y) / n with the
   empirical NTK Theta_hat normalised as an average over neurons
   (see ``kernels.empirical_ntk``).  Runs differ only in how much the kernel is
   allowed to move.  A short calculation gives the per-neuron relative speed of
   the first-layer weights as

       richness = 1 / (alpha * m^(1 - gamma)),

   which is 1 for mean field at alpha = 1, and m^(-1/2) / alpha for NTK.

Optional *decoupled* weight decay multiplies every weight by
(1 - eta0 * weight_decay) after each step, so its strength is measured in the
same function-time units for every parametrisation.  It is a regulariser that
we tune on validation data like the ridge penalty of the kernel baselines.

Gradients are written out by hand (three matrix products) for speed; a unit
test checks them against autograd.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class NetConfig:
    width: int = 512
    gamma: float = 1.0
    alpha: float = 1.0
    eta0: float = 1.0
    weight_decay: float = 0.0
    train_first_layer: bool = True
    activation: str = "relu"  # or "softplus" (smooth control for the lazy-limit theory)

    @property
    def richness(self) -> float:
        return 1.0 / (self.alpha * self.width ** (1.0 - self.gamma))


def _softplus(h):
    return torch.nn.functional.softplus(h)


ACTIVATIONS = {
    "relu": (torch.relu, lambda h: (h > 0).to(h.dtype)),
    "softplus": (_softplus, torch.sigmoid),
}


class TwoLayerReLU:
    """Two-layer network; ReLU by default (``cfg.activation`` selects softplus)."""

    def __init__(self, d: int, cfg: NetConfig, seed: int = 0, dtype=torch.float64):
        self.act, self.dact = ACTIVATIONS[cfg.activation]
        if cfg.width % 2:
            raise ValueError("width must be even (antisymmetric initialisation)")
        self.d, self.cfg, self.dtype = d, cfg, dtype
        g = torch.Generator().manual_seed(int(seed))
        half = cfg.width // 2
        W = torch.randn(half, d, generator=g, dtype=dtype)
        a = torch.randn(half, generator=g, dtype=dtype)
        self.W = torch.cat([W, W.clone()])
        self.a = torch.cat([a, -a])
        self.W0 = self.W.clone()
        self.a0 = self.a.clone()
        m = cfg.width
        self.scale = cfg.alpha * m ** (-cfg.gamma)
        self.lr = cfg.eta0 * m ** (2.0 * cfg.gamma - 1.0) / cfg.alpha ** 2
        self.inv_sqrt_d = 1.0 / math.sqrt(d)

    # ------------------------------------------------------------------ core
    def _t(self, X) -> torch.Tensor:
        return torch.as_tensor(X, dtype=self.dtype)

    def preact(self, X) -> torch.Tensor:
        return self._t(X) @ self.W.T * self.inv_sqrt_d

    def __call__(self, X) -> torch.Tensor:
        return self.scale * self.act(self.preact(X)) @ self.a

    def predict(self, X) -> np.ndarray:
        with torch.no_grad():
            return self(X).cpu().numpy().astype(np.float64)

    def loss_and_grads(self, X, y):
        """Mean squared error L = (1/2n) sum (f - y)^2 and its gradients."""
        X, y = self._t(X), self._t(y)
        n = X.shape[0]
        h = X @ self.W.T * self.inv_sqrt_d
        act = self.act(h)
        f = self.scale * act @ self.a
        r = (f - y) / n
        grad_a = self.scale * act.T @ r
        if self.cfg.train_first_layer:
            back = (r[:, None] * self.dact(h)) * (self.scale * self.a)[None, :]
            grad_W = back.T @ X * self.inv_sqrt_d
        else:
            grad_W = torch.zeros_like(self.W)
        loss = 0.5 * torch.mean((f - y) ** 2)
        return float(loss), grad_a, grad_W

    def step(self, X, y) -> float:
        loss, ga, gW = self.loss_and_grads(X, y)
        shrink = 1.0 - self.cfg.eta0 * self.cfg.weight_decay
        self.a = shrink * self.a - self.lr * ga
        if self.cfg.train_first_layer:
            self.W = shrink * self.W - self.lr * gW
        return loss

    # --------------------------------------------------------- bookkeeping
    def state(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.W.clone(), self.a.clone()

    def load(self, state) -> None:
        self.W, self.a = state[0].clone(), state[1].clone()

    def relative_weight_change(self) -> float:
        return float(torch.linalg.norm(self.W - self.W0) / torch.linalg.norm(self.W0))

    def feature_matrix(self) -> np.ndarray:
        """Neural feature matrix W^T W / m (d x d)."""
        W = self.W.cpu().numpy().astype(np.float64)
        return W.T @ W / W.shape[0]

    def input_gradients(self, X) -> np.ndarray:
        """grad_x f(x) for each row of X (n x d)."""
        X = self._t(X)
        h = X @ self.W.T * self.inv_sqrt_d
        coef = self.dact(h) * (self.scale * self.a)[None, :]
        return (coef @ self.W * self.inv_sqrt_d).cpu().numpy().astype(np.float64)


@dataclass
class TrainResult:
    history: list = field(default_factory=list)
    best_step: int = 0
    best_val: float = float("inf")
    diverged: bool = False


def train_gd(net: TwoLayerReLU, X, y, steps: int, X_val=None, y_val=None,
             eval_every: int = 50, restore_best: bool = True, callback=None,
             max_loss: float = 1e6) -> TrainResult:
    """Full-batch gradient descent.

    If a validation set is given, the parameters with the lowest validation MSE
    (checked every ``eval_every`` steps) are restored at the end: early
    stopping, the same model-selection budget the kernel baselines get through
    their ridge penalty.
    """
    X = net._t(X)
    y = net._t(y)
    res = TrainResult()
    best_state = net.state()
    for t in range(steps + 1):
        if t % eval_every == 0 or t == steps:
            rec = {"step": t}
            if X_val is not None:
                v = float(np.mean((net.predict(X_val) - y_val) ** 2))
                rec["val_mse"] = v
                if v < res.best_val:
                    res.best_val, res.best_step, best_state = v, t, net.state()
            if callback is not None:
                rec.update(callback(net, t))
            res.history.append(rec)
        if t == steps:
            break
        loss = net.step(X, y)
        if not math.isfinite(loss) or loss > max_loss:
            res.diverged = True
            break
    if restore_best and X_val is not None:
        net.load(best_state)
    return res

import numpy as np
import pytest
import torch

from featform.kernels import empirical_ntk
from featform.nets import NetConfig, TwoLayerReLU, train_gd


def _data(n=20, d=7, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)), rng.standard_normal(n)


@pytest.mark.parametrize("gamma,alpha,act", [(0.5, 1.0, "relu"), (1.0, 1.0, "relu"),
                                             (0.5, 7.0, "relu"), (0.75, 0.3, "relu"),
                                             (0.5, 2.0, "softplus")])
def test_manual_gradients_match_autograd(gamma, alpha, act):
    X, y = _data()
    net = TwoLayerReLU(7, NetConfig(width=30, gamma=gamma, alpha=alpha, activation=act), seed=1)
    _, ga, gW = net.loss_and_grads(X, y)
    W = net.W.clone().requires_grad_(True)
    a = net.a.clone().requires_grad_(True)
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y)
    f = net.scale * net.act(Xt @ W.T / np.sqrt(7)) @ a
    loss = 0.5 * torch.mean((f - yt) ** 2)
    gW_ref, ga_ref = torch.autograd.grad(loss, [W, a])
    torch.testing.assert_close(ga, ga_ref, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(gW, gW_ref, rtol=1e-12, atol=1e-14)


def test_antisymmetric_init_gives_zero_function():
    X, _ = _data()
    for gamma in (0.5, 1.0):
        net = TwoLayerReLU(7, NetConfig(width=50, gamma=gamma, alpha=100.0), seed=2)
        assert np.abs(net.predict(X)).max() < 1e-12  # zero up to rounding


def test_odd_width_rejected():
    with pytest.raises(ValueError):
        TwoLayerReLU(3, NetConfig(width=11))


@pytest.mark.parametrize("gamma,alpha,m", [(0.5, 1.0, 64), (1.0, 1.0, 64), (0.5, 10.0, 256)])
def test_first_step_follows_the_ntk(gamma, alpha, m):
    """One small GD step moves f by -eta0 * Theta (f - y) / n to first order."""
    X, y = _data(n=15)
    eta0 = 1e-4
    net = TwoLayerReLU(7, NetConfig(width=m, gamma=gamma, alpha=alpha, eta0=eta0), seed=3)
    K = empirical_ntk(net, X)
    f0 = net.predict(X)
    net.step(X, y)
    df = net.predict(X) - f0
    pred = -eta0 * K @ (f0 - y) / len(y)
    assert np.linalg.norm(df - pred) / np.linalg.norm(pred) < 1e-3


def test_richness_formula():
    assert NetConfig(width=400, gamma=1.0, alpha=1.0).richness == pytest.approx(1.0)
    assert NetConfig(width=400, gamma=0.5, alpha=2.0).richness == pytest.approx(1 / 40)


def test_weight_decay_shrinks_weights_without_data_signal():
    X, _ = _data()
    net = TwoLayerReLU(7, NetConfig(width=20, eta0=0.1, weight_decay=0.5), seed=4)
    W0 = net.W.clone()
    net.step(X, np.zeros(len(X)))  # f == 0 == y: gradient is zero
    torch.testing.assert_close(net.W, (1 - 0.05) * W0)


def test_training_reduces_loss_and_restores_best_validation_point():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((200, 5))
    y = np.tanh(X[:, 0]) + 0.1 * rng.standard_normal(200)
    Xv = rng.standard_normal((100, 5))
    yv = np.tanh(Xv[:, 0])
    net = TwoLayerReLU(5, NetConfig(width=64, gamma=1.0, eta0=0.5), seed=0)
    res = train_gd(net, X, y, 300, Xv, yv, eval_every=20)
    assert not res.diverged
    assert res.best_val < 0.5 * np.mean(yv ** 2)
    assert np.mean((net.predict(Xv) - yv) ** 2) == pytest.approx(res.best_val, rel=1e-10)


def test_input_gradients_match_autograd():
    X, _ = _data(n=5)
    net = TwoLayerReLU(7, NetConfig(width=40), seed=6)
    G = net.input_gradients(X)
    Xt = torch.as_tensor(X).requires_grad_(True)
    f = net.scale * torch.relu(Xt @ net.W.T / np.sqrt(7)) @ net.a
    (g,) = torch.autograd.grad(f.sum(), [Xt])
    np.testing.assert_allclose(G, g.numpy(), atol=1e-12)

import numpy as np
import pytest
from sklearn.kernel_ridge import KernelRidge

from featform.kernels import (autograd_ntk, empirical_ntk, kernel_distance,
                              kernel_gd_predict, kernel_target_alignment,
                              krr_fit_predict, krr_path, ntk_kernel, rf_kernel)
from featform.nets import NetConfig, TwoLayerReLU


@pytest.mark.parametrize("gamma,alpha,act", [(0.5, 1.0, "relu"), (1.0, 2.0, "relu"),
                                             (0.5, 3.0, "softplus")])
def test_closed_form_ntk_equals_jacobian_ntk(gamma, alpha, act):
    X = np.random.default_rng(0).standard_normal((6, 9))
    net = TwoLayerReLU(9, NetConfig(width=48, gamma=gamma, alpha=alpha, eta0=0.3,
                                    activation=act), seed=1)
    np.testing.assert_allclose(empirical_ntk(net, X), autograd_ntk(net, X), atol=1e-13)


def test_layerwise_split_adds_up():
    X = np.random.default_rng(1).standard_normal((5, 4))
    net = TwoLayerReLU(4, NetConfig(width=20), seed=2)
    K = empirical_ntk(net, X)
    np.testing.assert_allclose(empirical_ntk(net, X, layers="first")
                               + empirical_ntk(net, X, layers="second"), K, atol=1e-14)


def test_empirical_ntk_converges_to_arccos_formula():
    X = np.random.default_rng(2).standard_normal((10, 16))
    K = ntk_kernel(X, X)
    errs = []
    for m in (256, 65536):
        net = TwoLayerReLU(16, NetConfig(width=m), seed=3)
        errs.append(np.linalg.norm(empirical_ntk(net, X) - K) / np.linalg.norm(K))
    assert errs[1] < 0.03
    assert errs[1] < errs[0] / 5  # roughly sqrt(256) = 16x smaller


def test_rf_kernel_monte_carlo():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((4, 5))
    W = rng.standard_normal((400_000, 5))
    H = np.maximum(X @ W.T / np.sqrt(5), 0)
    np.testing.assert_allclose(H @ H.T / W.shape[0], rf_kernel(X, X), atol=5e-3)


def test_kernels_are_psd():
    X = np.random.default_rng(4).standard_normal((60, 8))
    for k in (ntk_kernel, rf_kernel):
        assert np.linalg.eigvalsh(k(X, X)).min() > -1e-10


def test_krr_matches_sklearn_and_path():
    rng = np.random.default_rng(5)
    X, y, Xt = rng.standard_normal((50, 6)), rng.standard_normal(50), rng.standard_normal((20, 6))
    K, Kt = ntk_kernel(X, X), ntk_kernel(Xt, X)
    lam = 1e-2
    ours = krr_fit_predict(K, y, Kt, lam)
    ref = KernelRidge(alpha=len(y) * lam, kernel="precomputed").fit(K, y).predict(Kt)
    np.testing.assert_allclose(ours, ref, atol=1e-10)
    np.testing.assert_allclose(krr_path(K, y, [Kt], [lam])[0][0], ours, atol=1e-10)


def test_spectral_kernel_gd_equals_explicit_iteration():
    rng = np.random.default_rng(6)
    X, y, Xt = rng.standard_normal((30, 5)), rng.standard_normal(30), rng.standard_normal((7, 5))
    K, Kt = ntk_kernel(X, X), ntk_kernel(Xt, X)
    eta0, T, n = 0.8, 57, 30
    c = np.zeros(n)  # f = K c on train, Kt c on test
    for _ in range(T):
        c -= eta0 * (K @ c - y) / n
    np.testing.assert_allclose(kernel_gd_predict(K, y, Kt, eta0, T), Kt @ c, atol=1e-12)


def test_alignment_and_distance_basic_properties():
    rng = np.random.default_rng(7)
    y = rng.standard_normal(40)
    assert kernel_target_alignment(np.outer(y, y), y) == pytest.approx(1.0, abs=1e-12)
    K = ntk_kernel(rng.standard_normal((40, 3)), rng.standard_normal((40, 3)) * 0 + rng.standard_normal((40, 3)))
    K = K @ K.T
    assert kernel_distance(K, 3.0 * K) == pytest.approx(0.0, abs=1e-12)
    assert -1.0 <= kernel_target_alignment(K, y) <= 1.0

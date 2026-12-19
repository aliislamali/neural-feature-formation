import numpy as np
import pytest

from featform import baselines as B
from featform.data import make_task
from featform.diagnostics import (matrix_correlation, movement_overlap,
                                  normalized_excess_risk,
                                  principal_angle_cosines, subspace_overlap)


def test_overlaps_on_reference_matrices():
    task = make_task(20, seed=0)
    U = task.U
    assert subspace_overlap(np.eye(20), U) == pytest.approx(2 / 20)
    assert subspace_overlap(U @ U.T, U) == pytest.approx(1.0)
    np.testing.assert_allclose(principal_angle_cosines(U @ U.T + 1e-3 * np.eye(20), U), 1.0)
    W0 = np.random.default_rng(1).standard_normal((30, 20))
    W = W0 + np.random.default_rng(2).standard_normal((30, 2)) @ U.T
    assert movement_overlap(W, W0, U) == pytest.approx(1.0)


def test_matrix_correlation_and_risk():
    A = np.random.default_rng(3).standard_normal((5, 5))
    assert matrix_correlation(A, 2 * A + 1) == pytest.approx(1.0)
    g = np.random.default_rng(4).standard_normal(1000)
    assert normalized_excess_risk(np.zeros_like(g), g) == pytest.approx(np.mean(g ** 2) / np.var(g))
    assert normalized_excess_risk(g, g) == 0.0


def _split(task, n, seed=0):
    rng = np.random.default_rng(seed)
    X, y, _ = task.sample(n, rng)
    Xv, yv, _ = task.sample(300, rng)
    Xt, _, mt = task.sample(1000, rng)
    return X, y, Xv, yv, Xt, mt


def test_linear_model_is_blind_to_the_interaction_but_oracle_is_not():
    task = make_task(10, target="interaction", r2_oracle=0.9, seed=1)
    X, y, Xv, yv, Xt, mt = _split(task, 2000)
    lin, _ = B.linear_ridge(X, y, Xv, yv, Xt)
    orc, _ = B.hermite_oracle(task, X, y, Xt)
    assert normalized_excess_risk(lin, mt) > 0.98
    assert normalized_excess_risk(orc, mt) < 0.01


def test_rfm_recovers_the_planted_subspace():
    task = make_task(12, target="interaction", r2_oracle=0.9, seed=2)
    X, y, Xv, yv, Xt, mt = _split(task, 800)
    pred, info = B.rfm(X, y, Xv, yv, Xt, iters=3, return_metric=True)
    M0, M3 = info["metrics"][0], info["metrics"][-1]
    assert subspace_overlap(M0, task.U) == pytest.approx(2 / 12)
    assert subspace_overlap(M3, task.U) > 0.8
    laplace = normalized_excess_risk(info["per_iter"][0]["pred"], mt)
    assert normalized_excess_risk(pred, mt) < 0.5 * laplace


def test_kernel_ridge_learns_low_dimensional_target():
    task = make_task(4, target="interaction", r2_oracle=0.9, seed=3)
    X, y, Xv, yv, Xt, mt = _split(task, 1500)
    for kind in ("ntk", "rf"):
        pred, info = B.kernel_ridge(X, y, Xv, yv, Xt, kind)
        assert normalized_excess_risk(pred, mt) < 0.2
        assert info["lambda"] in B.LAMBDA_GRID

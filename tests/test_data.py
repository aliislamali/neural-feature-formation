import numpy as np
import pytest

from featform.data import TARGETS, hermite_oracle_features, make_task
from featform.diagnostics import subspace_overlap


@pytest.mark.parametrize("target", sorted(TARGETS))
def test_target_is_centred_with_unit_variance(target):
    task = make_task(8, target=target, seed=0)
    X, _, mean = task.sample(400_000, np.random.default_rng(1))
    assert abs(mean.mean()) < 0.01
    assert abs(mean.var() - 1.0) < 0.02


def test_interaction_has_no_linear_component():
    # E[g(z) x] = 0: the best linear predictor of the interaction target is zero.
    task = make_task(8, target="interaction", seed=0)
    X, _, mean = task.sample(400_000, np.random.default_rng(2))
    assert np.abs(X.T @ mean / len(mean)).max() < 0.01
    stair = make_task(8, target="staircase", seed=0)
    X, _, mean = stair.sample(400_000, np.random.default_rng(2))
    lin = X.T @ mean / len(mean)
    assert abs(np.linalg.norm(lin) - 1 / np.sqrt(2)) < 0.01  # along u1 only


def test_noise_level_matches_oracle_r2():
    task = make_task(8, r2_oracle=0.2, seed=0)
    _, y, mean = task.sample(400_000, np.random.default_rng(3))
    r2 = 1 - np.mean((y - mean) ** 2) / np.var(y)
    assert abs(r2 - 0.2) < 0.01


@pytest.mark.parametrize("target", sorted(TARGETS))
def test_gradient_matches_finite_differences(target):
    task = make_task(6, target=target, seed=1)
    x = np.random.default_rng(4).standard_normal((3, 6))
    G = task.grad_g(x)
    eps = 1e-6
    for j in range(6):
        e = np.zeros(6)
        e[j] = eps
        fd = (task.g(x + e) - task.g(x - e)) / (2 * eps)
        np.testing.assert_allclose(G[:, j], fd, atol=1e-7)


def test_true_agop_lives_in_planted_subspace():
    task = make_task(12, seed=2)
    A = task.true_agop(n_mc=20_000)
    assert subspace_overlap(A, task.U) == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.matrix_rank(A, tol=1e-8) == 2


def test_frame_is_orthonormal_and_oracle_features_span_target():
    task = make_task(10, seed=3)
    np.testing.assert_allclose(task.U.T @ task.U, np.eye(2), atol=1e-12)
    X, _, mean = task.sample(500, np.random.default_rng(5))
    F = hermite_oracle_features(X @ task.U)
    beta, *_ = np.linalg.lstsq(F, mean, rcond=None)
    np.testing.assert_allclose(F @ beta, mean, atol=1e-10)


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        make_task(4, target="nope")
    with pytest.raises(ValueError):
        make_task(4, r2_oracle=0.0)

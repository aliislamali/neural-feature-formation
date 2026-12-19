"""End-to-end checks of the two theory experiments at small scale."""
import numpy as np

from featform.experiments import lazy_limit, ntk_convergence


BASE = dict(d=16, n=128, width=256, gamma=0.5, eta0=1.0, steps=300,
            target="interaction", r2=0.9, seed=0)


def test_smooth_network_approaches_its_linearisation_like_alpha_to_minus_two():
    # Antisymmetric init cancels the second-order Taylor term (see README),
    # so an 8x larger alpha shrinks the gap ~64x, not the generic 8x.
    d1 = lazy_limit({**BASE, "alpha": 4.0, "activation": "softplus"})
    d2 = lazy_limit({**BASE, "alpha": 32.0, "activation": "softplus"})
    ratio = d1["dist_to_linearised"] / d2["dist_to_linearised"]
    assert 50.0 < ratio < 80.0
    w_ratio = d1["rel_weight_change"] / d2["rel_weight_change"]
    assert 7.0 < w_ratio < 9.0  # weights move like 1/alpha


def test_relu_network_approaches_its_linearisation_more_slowly():
    d1 = lazy_limit({**BASE, "alpha": 4.0})
    d2 = lazy_limit({**BASE, "alpha": 32.0})
    ratio = d1["dist_to_linearised"] / d2["dist_to_linearised"]
    assert 1.2 < ratio < 8.0  # slower than 1/alpha: activation-pattern flips


def test_ntk_error_shrinks_with_width():
    small = ntk_convergence({"d": 16, "width": 64, "seed": 1, "n_probe": 32})
    large = ntk_convergence({"d": 16, "width": 4096, "seed": 1, "n_probe": 32})
    for key in small:
        assert large[key] < small[key] / 4

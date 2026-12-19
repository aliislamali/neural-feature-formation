# Derivations behind the experiments

Notation follows `featform/nets.py`: input x in R^d, u = x / sqrt(d), width m
(even), hidden pre-activations h_i = w_i . u, and

    f(x) = alpha * m^(-gamma) * sum_i a_i sigma(h_i),
    L = (1 / 2n) * sum_j (f(x_j) - y_j)^2,
    eta = eta0 * m^(2 gamma - 1) / alpha^2           (learning rate).

Everything below is either an exact identity (marked *exact*) or a scaling
argument (marked *heuristic*); the experiments are there to check the
heuristic ones.

## 1. One learning-rate normalisation makes all regimes start identically (exact)

One gradient step changes the prediction at x by, to first order in eta,

    Delta f(x) = -eta * sum_j <grad_theta f(x), grad_theta f(x_j)> r_j / n,   r_j = f(x_j) - y_j.

For a two-layer network the inner product is

    alpha^2 m^(-2 gamma) * sum_i [ sigma(h_i(x)) sigma(h_i(x_j))
                                   + a_i^2 (u . u_j) sigma'(h_i(x)) sigma'(h_i(x_j)) ].

With eta as above, eta * alpha^2 * m^(-2 gamma) = eta0 / m, so

    Delta f(x) = -eta0 * Theta_hat(x, x_j) r_j / n,
    Theta_hat(x, x') = (1/m) sum_i [ sigma sigma' terms as above ].

Theta_hat is an average over neurons and does not depend on alpha or gamma.
At initialisation, every (alpha, gamma, m) therefore has the same
function-space dynamics up to the Monte Carlo error of Theta_hat (E1 measures
it; `tests/test_nets.py::test_first_step_follows_the_ntk` checks the identity).
The runs differ only in how fast Theta_hat itself moves.

For ReLU and w ~ N(0, I), a ~ N(0, 1), the law of large numbers gives the
arc-cosine kernel of Cho & Saul (2009),

    Theta(x, x') = |u||u'| (sin t + (pi - t) cos t) / (2 pi) + (u . u') (pi - t) / (2 pi),

t the angle between x and x'. The error |Theta_hat - Theta| is an average of
m/2 independent terms (neurons come in identical pairs at init), so it is
O(m^(-1/2)). That is what E1 tests.

## 2. The richness parameter (heuristic, standard)

The first-layer gradient step for neuron i is

    Delta w_i = -eta * alpha * m^(-gamma) * a_i * sum_j sigma'(h_ij) u_j r_j / n
              = -(eta0 / alpha) * m^(gamma - 1) * a_i * (an O(1) vector).

Over O(1) function time (O(1/eta0) steps) w_i, whose entries are O(1),
moves by O(r) with

    r = 1 / (alpha * m^(1 - gamma)).

The output weights move by the same order. r -> 0 is the lazy regime
(features frozen, the network is a kernel machine with kernel Theta); r = O(1)
is the rich regime. Mean field (gamma = 1, alpha = 1) has r = 1 at every width;
the NTK parametrisation (gamma = 1/2) has r = m^(-1/2) / alpha and becomes lazy
as m grows. This is the two-layer version of the analyses of Chizat, Oyallon &
Bach (2019), Geiger et al. (2020) and Yang & Hu (2021).

## 3. Lazy limit: why the gap closes like alpha^(-2) for a smooth activation (heuristic)

Write the trained parameters as theta = theta_0 + Delta. Since f scales
like alpha, changing f by O(1) needs Delta = O(1/alpha) (in units where the
entries of w and a are O(1)). Taylor-expand around theta_0:

    f(theta) = alpha * [ J Delta + Q(Delta) + C(Delta) + ... ],

J, Q, C the first, second and third derivative terms of the unscaled network.
The linearised model keeps only J Delta. Generically alpha * Q(Delta) =
O(alpha * alpha^(-2)) = O(1/alpha), which is the rate in Chizat, Oyallon & Bach
(2019).

**The antisymmetric initialisation removes the second-order term.** Neurons i
and i' start at (w_0, a_0) and (w_0, -a_0). Their gradients satisfy, at leading
order, grad_w for i' = -grad_w for i (proportional to a) and grad_a for i' =
grad_a for i (proportional to sigma(h), equal for both). So

    Delta w_i' = -Delta w_i,   Delta a_i' = Delta a_i    (+ O(alpha^-2) corrections).

The pair's second-order term is

    Delta a sigma'(h) (Delta w . u)  + (1/2) a_0 sigma''(h) (Delta w . u)^2
  + Delta a sigma'(h) (-Delta w . u) - (1/2) a_0 sigma''(h) (-Delta w . u)^2  =  0.

What is left is the third-order term, alpha * O(alpha^-3), and the second-order
cross terms between the symmetric O(1/alpha) part of Delta and its asymmetric
O(alpha^-2) part, alpha * O(alpha^-1 * alpha^-2). Both are O(alpha^-2). The
trajectory error inherits the same order because the residuals that drive
gradient descent differ by O(alpha^-2). E2 measures a log-log slope of -2.00 for
softplus, matching this.

## 4. Why ReLU is slower (heuristic)

For ReLU, sigma'' is a point mass at 0 and the cancellation fails. The
remainder of a neuron is

    rho(h, delta) = relu(h + delta) - relu(h) - 1{h > 0} delta,

which is non-negative (relu is convex), at most |delta|, and non-zero only
when h and h + delta have opposite signs, i.e. the activation pattern flips.
For a given h, at most one of rho(h, delta) and rho(h, -delta) is non-zero, so
the paired remainders do not cancel. Each flip changes f at that input by
alpha m^(-1/2) |delta| = O(1/m) (delta = O(1/(alpha sqrt(m)))), and the
expected number of flipped neurons per input is about m * p_h(0) * |delta|,
i.e. O(sqrt(m) / alpha). The flip contributions have random signs (through a_0),
so their sum has mean about zero and standard deviation

    sqrt(sqrt(m) / alpha) * (1/m)  =  m^(-3/4) * alpha^(-1/2).

This predicts a slope of -1/2, against -1 (generic) or -2 (antisymmetric init)
for smooth activations. E2 measures -0.55 over alpha = 2 to 4096. The
leading-order count does not explain the small excess over 1/2; we leave it
open.

## 5. Why kernels need n of order d^2 here (known result, applied heuristically)

Both targets are polynomials of degree 2 in x. A rotation-invariant kernel
cannot single out the two planted directions, so it has to spend samples on
every degree-2 direction: there are d(d+1)/2 of them (2080 at d = 64), against
d + 1 = 65 of degree at most 1. Ghorbani, Mei, Misiakiewicz & Montanari (Ann.
Statist. 2021) prove that for inner-product kernels on the sphere and
d^(l + delta) <= n <= d^(l + 1 - delta), kernel ridge regression learns only the
projection of the target onto polynomials of degree at most l. Our Gaussian
inputs concentrate near the sphere of radius sqrt(d), and our kernels are
functions of |x|, |x'| and x . x', so we use this as a guide, not as a theorem
about our exact setting. The prediction is that the kernels' degree-2 error
should start to fall only once n is a sizeable fraction of d^2, and that at a
fixed n the kernels should degrade quickly with d. E3 and E5b test both.

A learner that finds span(U) first only has to fit a function of 2 variables
once it has done so. Finding the span of a degree-2 signal is a spectral
problem: E[y (x x^T - I)] = U H U^T with H a 2 x 2 matrix. It needs far fewer
samples than d^2. RFM's first AGOP step and a network's first gradient steps
both estimate this matrix (Ba et al. 2022 make this precise for one gradient
step). We do not prove a sample-complexity bound for plain full-batch gradient
descent on a jointly trained network. Rigorous guarantees exist for modified
algorithms (layer-wise training, weight decay, re-initialised second layer:
Damian, Lee & Soltanolkotabi 2022, and others).

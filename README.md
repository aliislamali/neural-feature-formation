# How neural networks form features, and when they don't

**Research question.** A trained neural network can do two very different
things. It can *form features*: its hidden weights move until they point at
the few directions in the input that matter. Or it can stay close to its random
initialisation and act as a fixed kernel machine whose kernel, the *neural
tangent kernel* (NTK), was set at initialisation. Which one happens depends on
how the network is parametrised, initialised and scaled. This repository asks
three things, in a setting where the right answer is known exactly:

1. Can we switch a network continuously from the kernel ("lazy") regime to the
   feature-learning ("rich") regime, and check the theory of both limits
   quantitatively?
2. When features *do* form, how much do they help, as a function of sample
   size, input dimension and signal-to-noise ratio?
3. Is forming features something only neural networks do, or does a kernel
   machine that learns its own metric (a Recursive Feature Machine) do it too?

The setting is a **planted nonlinear factor model of the cross-section of
returns**. Each of n "stocks" has d = 64 standardised characteristics x. Its
next-period return depends on them only through k = 2 hidden linear
combinations z = U^T x that interact nonlinearly, plus noise. This is a
multi-index model, the standard testbed in the theory of feature learning. It
is also a caricature of characteristic-based asset pricing (Gu, Kelly & Xiu
2020), and of the debate on whether "complex" lazy models such as random
features (Kelly, Malamud & Zhou 2024) can stand in for learned representations.
Because U, the link function and the noise are known, every learner can be
scored against the true conditional mean, and every "feature" a learner forms
can be compared with the true subspace span(U).

> Everything here is synthetic. Nothing in this repository is evidence about
> real stock returns. What it gives is controlled, reproducible evidence about
> *mechanisms*, with numbers that can be checked against theory.

---

## Main findings

All numbers are means over seeds (5 for E2/E3, 3 for E4/E5, 10 for E1). NER is
the *normalised excess risk* E[(f - g)^2] / Var(g) on 4096 fresh noiseless test
points: 0 means the true conditional mean was recovered, 1 is no better than
predicting zero. The tables in
[`results/summary_table.md`](results/summary_table.md) give every number.

1. **The infinite-width theory checks out where it should.** The empirical NTK
   at initialisation converges to the closed-form arc-cosine NTK with log-log
   slope **-0.503** in the width (theory: -1/2). The relative change of the
   weights over training falls like 1/alpha to within 2% (alpha = output scale).
2. **How fast a network approaches its linearisation depends on the
   activation.** With a smooth activation (softplus) and our antisymmetric
   initialisation, the gap between the trained network and its linearisation
   shrinks like **alpha^-2** (fitted slope -2.004 over alpha = 2 to 4096). That is faster than the
   generic O(1/alpha) bound, because the second-order Taylor term cancels within
   each neuron pair ([derivation](docs/theory.md#3-lazy-limit-why-the-gap-closes-like-alpha-2-for-a-smooth-activation-heuristic)).
   With ReLU, the gap shrinks only like roughly **alpha^-1/2** (fitted slope
   -0.55 over alpha = 2 to 4096): activation-pattern flips break the
   cancellation, and a counting argument predicts -1/2. So "large width/scale => the
   network is its NTK" holds for ReLU too, but the approach is much slower.
3. **Lazy networks don't form features; rich ones do, but only partly in the
   raw weights.** As alpha grows, the fraction of first-layer weight energy
   W^T W in the true subspace stays at its chance level k/d = 0.031. A
   mean-field network moves its weights mostly *into* span(U) (60-70% of the
   weight movement at n >= 2048, against 3% by chance), and its
   input-gradient matrix (AGOP) ends up 94-97% inside span(U). Its raw W^T W is still only about 30% inside
   span(U), though, because plain gradient descent never removes the isotropic
   random initial weights. "The network found the features" is true of what
   the network *computes*, not of its weight matrix.
4. **Forming features beats the kernel limit by large factors, and the gap
   grows with dimension.** For the pure-interaction target at d = 64 and oracle
   R^2 = 0.9, the mean-field network reaches NER **0.20 / 0.12 / 0.088** at
   n = 1024 / 2048 / 4096. The NTK kernel ridge regression it would converge to
   in the lazy limit reaches **0.70 / 0.40 / 0.16**. At fixed n = 2048, the kernel
   goes from 0.08 at d = 16 to **0.88** at d = 128. The network goes from 0.09 to
   **0.25**. This matches the theory (Ghorbani et al. 2020, 2021) that a rotation-invariant kernel needs
   n of order d^2 to fit a degree-2 function, while a feature learner only has
   to find a 2-dimensional subspace.
5. **A kernel machine that learns its metric does as well or better.** The
   Recursive Feature Machine (Radhakrishnan et al., *Science* 2024) learns its
   metric from its own average gradient outer product. It recovers span(U)
   almost perfectly (metric overlap 0.98-1.00 at n >= 2048) and has the lowest
   error of all non-oracle learners for n >= 1024 in every high-SNR setting
   (0.023 vs the network's 0.088 at n = 4096). In this problem, forming features
   is the active ingredient, not backpropagation through a neural network.
6. **Lower signal-to-noise delays feature formation, and the kernels fall
   further behind.** At oracle R^2 = 0.2, *no* method learns the interaction
   with n <= 1024 (every NER is above 0.9), even though the oracle-feature
   regression is already at 0.03. Learning starts around n = 2048. At n = 4096
   the network and RFM reach 0.34 and 0.30, the kernels 0.80-0.87. Realistic
   monthly return R^2 is below 1%, far below anything tested here. In this
   model the threshold sample size would then be much larger still: we expect
   this but did not test it.
7. **Neural Feature Ansatz.** For mean-field networks that learned the
   interaction (R2* = 0.9, n >= 1024), the entries of W^T W correlate with those of the network's
   AGOP at **0.88-0.90**, and with AGOP^(1/2) at **0.97-0.98**. On the
   staircase target (same n) they are lower: 0.66-0.80 and 0.84-0.90.
   The ansatz is a good approximate description here, not an identity.

What this repository does **not** show is listed under
[Limitations](#limitations-and-what-would-change-the-conclusions).

---

## Setup

### The planted model ([`featform/data.py`](featform/data.py))

    x ~ N(0, I_d),   z = U^T x   (U: Haar-random d x 2, orthonormal columns),
    y = g(z) + eps,  eps ~ N(0, sigma^2),   sigma^2 = 1 / R2* - 1.

| target | g(z) | lowest Hermite degree | best linear predictor |
|---|---|---|---|
| `interaction` | (z1 z2 + (z1^2 - 1)/sqrt 2) / sqrt 2 | 2 | exactly 0 (tested) |
| `staircase` | (z1 + z1 z2) / sqrt 2 | 1 (along u1) | explains half of Var g |

Both have E g = 0 and Var g = 1, so NER is comparable across targets. The
interaction target is invisible to any linear factor model: E[g(z) x] = 0.
The staircase target has a linear "foothold" that a learner can use to find
u1 first (the term comes from Abbe, Boix-Adserà & Misiakiewicz's staircase
functions).

### One family of networks, one richness knob ([`featform/nets.py`](featform/nets.py))

    f(x) = alpha * m^(-gamma) * sum_{i=1}^m a_i sigma(w_i . x / sqrt(d)),
    learning rate eta = eta0 * m^(2 gamma - 1) / alpha^2.

* gamma = 1/2: NTK parametrisation (Jacot, Gabriel & Hongler 2018); gamma = 1:
  mean-field parametrisation (Mei, Montanari & Nguyen 2018; Chizat & Bach 2018),
  which for a single hidden layer coincides with muP (Yang & Hu 2021).
* **Antisymmetric initialisation**: neurons come in pairs (w, a) and (w, -a),
  so f = 0 at initialisation.
* **Learning-rate normalisation**: with this eta, every (alpha, gamma, m) has
  *the same* function-space dynamics at initialisation,
  df = -eta0 Theta (f - y) / n
  ([proof](docs/theory.md#1-one-learning-rate-normalisation-makes-all-regimes-start-identically-exact);
  unit-tested). Runs differ only in how much the kernel can move, which is set by

        richness r = 1 / (alpha * m^(1 - gamma)).

Training is plain full-batch gradient descent on the squared loss with
hand-written gradients (checked against autograd). For E3 and E5b, the
network uses early stopping on a validation set of size max(n/4, 256). Every
kernel baseline tunes its ridge penalty on the same validation set.

### Learners ([`featform/baselines.py`](featform/baselines.py), [`featform/kernels.py`](featform/kernels.py))

| learner | what it is | forms features? |
|---|---|---|
| linear ridge | linear factor model | no |
| RF-KRR | kernel ridge with the infinite random-feature ReLU kernel, i.e. training only the output layer of an infinitely wide net | no |
| NTK-KRR | kernel ridge with the infinite-width NTK, the lazy limit of the networks | no |
| Laplace KRR | iteration 0 of RFM | no |
| RFM | Laplace-kernel ridge whose Mahalanobis metric is re-estimated from the predictor's AGOP, 5 iterations | yes, without backprop |
| rich network | mean-field two-layer ReLU network, width 512, alpha = 1 | yes |
| oracle | OLS on all Hermite polynomials of degree <= 2 in the **true** z | given |

### Feature diagnostics ([`featform/diagnostics.py`](featform/diagnostics.py))

* **W^T W overlap**: tr(P_U W^T W) / tr(W^T W). Chance level is k/d = 0.031.
* **Movement overlap**: the same quantity for (W - W_0), i.e. where the weights *moved*.
* **AGOP overlap**: the same for the average gradient outer product
  E[grad_x f grad_x f^T] of the learned function.
* **Kernel distance** 1 - <K_0, K_t>_F / (|K_0| |K_t|) (Fort et al. 2020),
  **centred kernel-target alignment** (Cortes, Mohri & Rostamizadeh 2012), and
  the **after kernel** (Long 2021): kernel ridge regression with the NTK frozen
  at the *end* of training.

---

## Experiments

### E1: the NTK at initialisation

![E1](figures/e1_ntk_convergence.png)

The relative Frobenius error between the empirical NTK of a width-m network and
the arc-cosine formula (Cho & Saul 2009), over 128 probe points and 10 seeds, falls from 0.47
(m = 64) to 0.029 (m = 16384), with fitted slope -0.503. Under our
learning-rate normalisation, NTK and mean-field networks have *identical*
kernels at initialisation (they differ by 6e-17). The two regimes differ only
in what happens next.

### E2: the lazy limit, made quantitative

NTK parametrisation, m = 1024, n = 1024, interaction target, R2* = 0.9, 2000
gradient steps at eta0 = 1. We vary the output scale alpha from 0.5 to 4096 and
compare the trained network with the **exact** output of gradient descent on
its linearisation around initialisation (computed spectrally from the empirical
NTK at init; float64 throughout).

![E2](figures/e2_lazy_limit.png)

| alpha | distance to linearisation, ReLU | same, softplus | weight change (ReLU) | NER network | NER linearised | NER KRR, kernel after training | W'W overlap | kernel distance |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.857 | 1.02 | 0.173 | 0.470 | 0.878 | 0.295 | 0.052 | 6.0e-2 |
| 1 | 0.307 | 0.137 | 0.0932 | 0.736 | 0.878 | 0.490 | 0.037 | 8.6e-3 |
| 4 | 0.0559 | 6.8e-3 | 0.0235 | 0.870 | 0.878 | 0.781 | 0.032 | 5.4e-5 |
| 16 | 0.0262 | 4.2e-4 | 5.89e-3 | 0.878 | 0.878 | 0.813 | 0.032 | 3.7e-6 |
| 256 | 6.53e-3 | 1.6e-6 | 3.69e-4 | 0.878 | 0.878 | 0.816 | 0.032 | 2.3e-7 |
| 4096 | 1.35e-3 | 6.4e-9 | 2.31e-5 | 0.878 | 0.878 | 0.816 | 0.032 | 1.2e-8 |

(ReLU unless stated; every alpha is in [`results/summary_table.md`](results/summary_table.md). "NER linearised" is the exact linearised model after the same 2000 steps; kernel ridge with the *initial* kernel, ridge tuned and run to convergence, gets 0.816.)

* **Weights** move like 1/alpha (0.0932 at alpha = 1, 3.69e-4 at alpha = 256,
  2.31e-5 at alpha = 4096; ratios 252 and 4035 against 256 and 4096).
* At alpha >= 16 the trained network's test error equals that of its
  linearisation to three decimals (0.878).
* **Function, smooth activation**: distance to the linearisation with log-log
  slope -2.004. The antisymmetric pairs cancel the second-order Taylor
  term, so the gap is third-order (O(alpha^-2)) instead of second-order
  (O(alpha^-1), the rate of Chizat, Oyallon & Bach 2019 for generic smooth
  models). [Derivation](docs/theory.md).
* **Function, ReLU**: slope -0.55 over alpha in [2, 4096] (-0.57 on each
  half of the range). A ReLU
  remainder is non-zero only where a neuron's activation pattern flips, and
  for each input at most one neuron of a pair can flip, so nothing cancels.
  Counting flips gives a random-sign sum with standard deviation proportional
  to alpha^-1/2. The measured slope is slightly steeper than -1/2; the
  leading-order count does not account for that.
* **Features**: as alpha grows, W^T W overlap goes from 0.052 to the chance
  level 0.032, and the kernel distance falls from 6e-2 to 1e-8.
* **After kernel**: the kernel at the *end* of training, used in kernel ridge
  regression, beats the initial kernel by a wide margin once alpha <= 2 (NER
  0.30 vs 0.82 at alpha = 0.5). The trained network itself is worse (0.47),
  because 2000 steps is early-stopped training, not a converged fit. Even a
  little feature movement reshapes the kernel usefully.

### E3: what forming features buys, as n grows

d = 64; n from 256 to 4096; two targets; oracle R2 of 0.9 and 0.2; 5 seeds.

![E3](figures/e3_sample_complexity.png)

Interaction target, R2* = 0.9 (NER, mean over 5 seeds; network +-2 s.e.):

| n | linear | RF-KRR | NTK-KRR | RFM | rich net | oracle |
|---|---|---|---|---|---|---|
| 256 | 1.012 | 1.001 | 1.001 | 0.880 | 1.001 (0.004) | 0.003 |
| 512 | 1.005 | 0.946 | 0.946 | 0.489 | 0.484 (0.047) | 0.002 |
| 1024 | 1.007 | 0.673 | 0.700 | 0.183 | 0.203 (0.011) | 0.001 |
| 2048 | 1.001 | 0.346 | 0.404 | 0.056 | 0.120 (0.009) | 0.000 |
| 4096 | 1.000 | 0.129 | 0.164 | 0.023 | 0.088 (0.003) | 0.000 |

* With n = 256 = 4d, nothing but the oracle learns. From n = 512 on, the two
  feature learners pull away from the kernels. The kernels start to improve
  only once n is a sizeable fraction of the d(d+1)/2 = 2080 degree-2
  directions, as the theory predicts
  ([section 5](docs/theory.md#5-why-kernels-need-n-of-order-d2-here-known-result-applied-heuristically)).
  The network's advantage over its own lazy limit is 3.5x at n = 1024, 3.4x at
  n = 2048 and 1.9x at n = 4096. The ratio narrows as the kernel catches up.
* The random-feature kernel is slightly *better* than the NTK here. Training
  the first layer *in the lazy regime* adds nothing useful for this target.
* The **staircase** target gives every method a linear foothold, so the gaps
  are smaller at small n (rich net 0.29 vs NTK-KRR 0.50 at n = 512).
* At **R2* = 0.2** the picture shifts right: every method is at NER >= 0.91 for
  n <= 1024 on the interaction target. Then the feature learners take off (net
  0.61 and 0.34, RFM 0.48 and 0.30 at n = 2048 and 4096), while the kernels stay
  at 0.80-1.0.

### E4: watching features form

n = 2048, d = 64, m = 512, interaction, R2* = 0.9; one mean-field run and two
NTK-parametrised runs (alpha = 1 and 8) with *identical* initial function-space
dynamics.

![E4](figures/e4_dynamics.png)

| run | richness | best step | test NER | W'W overlap | movement overlap | kernel distance | NFA corr |
|---|---|---|---|---|---|---|---|
| mean-field | 1 | 400 | 0.119 | 0.289 | 0.608 | 0.401 | 0.897 |
| NTK, alpha = 1 | 0.044 | 1500* | 0.622 | 0.040 | 0.504 | 0.010 | 0.311 |
| NTK, alpha = 8 | 0.0055 | 1500* | 0.863 | 0.030 | 0.395 | 0.000 | 0.660 |

\* still improving when the 1500-step budget ran out. The lazy runs are slowly
converging to the kernel-regression limit (NTK-KRR: 0.40 at n = 2048).

The mean-field network follows a short plateau, then a burst. Over the first
50 steps the error barely moves. Between steps 50 and 150 the kernel distance
jumps from 0.03 to about 0.4, W^T W overlap rises from about 0.04 to about 0.26, and test
NER falls from 0.98 to about 0.25. The kernel changes first and the error
follows. The lazy runs follow the same initial trajectory, but their kernel
cannot move, so they have to fit the degree-2 component through the NTK's
small eigenvalues, which takes far longer.

The "movement overlap" of the lazy runs is high (0.40-0.50). Even in the lazy
regime the first gradient steps point into span(U), as in the one-step
analysis of Ba et al. (2022). They are just too small to change the kernel.
*Direction* of movement is therefore not a test of feature learning; its
*size* relative to initialisation is.

### E5: width and dimension

![E5](figures/e5_width_dimension.png)

* **Width (E5a; n = 1024, alpha = 1).** In the NTK parametrisation, widening
  the network from 64 to 4096 *hurts*: NER goes from 0.52 to 0.77, and W^T W
  overlap decays to chance, because richness falls like m^-1/2. In the
  mean-field parametrisation, richness is 1 at every width and wider is
  slightly better (0.25 to 0.18). This is the practical point of muP-style
  parametrisations: they keep feature learning alive as width grows.
* **Dimension (E5b; n = 2048).** See finding 4. Kernel NER rises from 0.08 to
  0.88 between d = 16 and d = 128, the network's from 0.09 to 0.25, and RFM's
  from 0.04 to 0.24. At d <= 32 the kernel is as good as the network.
  Forming features only pays once the ambient dimension is large relative to
  sqrt(n).

---

## What this means for quantitative finance (carefully)

* Random-feature ridge regression, the model behind "The Virtue of Complexity
  in Return Prediction" (Kelly, Malamud & Zhou, *J. Finance* 2024), is in the
  lazy family. Its infinite-width limit is our RF-KRR, with the ridge tuned on
  validation data. In our planted model it can only pick up a characteristic
  *interaction* once n is a sizeable fraction of d^2. Learners that form
  features need far fewer observations. This is a statement about a synthetic
  multi-index model with Gaussian characteristics. It does **not** test KMZ's
  empirical claims, which concern market-timing regressions on real
  predictors.
* If returns really load on a few nonlinear combinations of many
  characteristics, the payoff from representation learning grows with the
  number of characteristics (E5b). The SNR needed before anything can be learnt
  is the binding constraint (E3, R2* = 0.2).
* RFM is a strong, cheap and interpretable baseline. Its metric M is a d x d
  matrix whose top eigenvectors *are* the learnt factor combinations (overlap
  0.98-1.00 with the truth at n >= 2048, R2* = 0.9).

## Limitations and what would change the conclusions

* **Synthetic, isotropic, i.i.d. data.** Real characteristics are correlated,
  heavy-tailed, cross-sectionally ranked and non-stationary, and returns are a
  panel with time-varying structure. Correlated inputs change the kernels'
  spectra and could narrow or widen the gaps.
* **SNRs far above reality.** The lowest oracle R2 is 0.2; monthly stock
  returns are below 1%. The qualitative direction (thresholds move right as SNR
  falls) is robust in our runs; the sizes are not transferable.
* **Two-layer networks, full-batch GD, squared loss, one width (512) for the
  rich network, no weight decay, no hyperparameter search beyond early
  stopping.** A tuned deep network, SGD noise or weight decay could change the
  rich-network numbers, in particular the raw W^T W overlap (weight decay is
  known to remove the random initial component). Our single test of weight
  decay during development did not improve test error.
* **k = 2 hidden directions, degree-2 links.** Higher-degree links (larger
  information exponent) are harder for gradient descent, and could reverse the
  RFM/network ranking.
* The slope analysis in finding 2 is a heuristic scaling argument checked
  numerically, not a theorem. The ReLU slope (-0.55) is a little steeper than
  the predicted -1/2, and we have not explained the difference.
* RFM's metric is rescaled to trace d after each iteration (our choice, so one
  bandwidth grid fits all iterations) and its bandwidth is fixed at 2 sqrt(d).

## Reproduce

```bash
pip install -r requirements.txt        # torch CPU build is enough
pytest -q                              # 41 tests, ~10 s
python scripts/run_experiments.py      # full grid, 355 tasks, ~70 min on 4 cores
python scripts/make_figures.py         # figures/ and results/summary_table.md
```

`run_experiments.py` caches each task as JSON in `results/cache/`, so an
interrupted run resumes where it stopped. `--quick --seeds 1` runs a 2-minute
smoke version (used in CI). All randomness is seeded. `results/results.json`
holds the raw output of the run behind this README.

```
featform/
  data.py         planted multi-index factor model, targets, Hermite oracle features
  nets.py         two-layer networks with (alpha, gamma) scaling, manual gradients, GD
  kernels.py      arc-cosine NTK / RF kernels, empirical NTK, kernel GD, KRR, alignment
  baselines.py    linear ridge, NTK/RF kernel ridge, Recursive Feature Machine, oracle
  diagnostics.py  subspace overlaps, AGOP, Neural Feature Ansatz correlation, NER
  experiments.py  E1-E5
docs/theory.md    derivations: LR normalisation, richness, alpha^-2 cancellation, ReLU flips
```

## References

* Abbe, Boix-Adserà & Misiakiewicz (2022). The merged-staircase property: a necessary and nearly sufficient condition for SGD learning of sparse functions on two-layer neural networks. *COLT*.
* Ba, Erdogdu, Suzuki, Wang, Wu & Yang (2022). High-dimensional asymptotics of feature learning: how one gradient step improves the representation. *NeurIPS*.
* Chizat & Bach (2018). On the global convergence of gradient descent for over-parameterized models using optimal transport. *NeurIPS*.
* Chizat, Oyallon & Bach (2019). On lazy training in differentiable programming. *NeurIPS*.
* Cho & Saul (2009). Kernel methods for deep learning. *NeurIPS*.
* Cortes, Mohri & Rostamizadeh (2012). Algorithms for learning kernels based on centered alignment. *JMLR* 13.
* Damian, Lee & Soltanolkotabi (2022). Neural networks can learn representations with gradient descent. *COLT*.
* Fort, Dziugaite, Paul, Kharaghani, Roy & Ganguli (2020). Deep learning versus kernel learning: an empirical study of loss landscape geometry and the time evolution of the neural tangent kernel. *NeurIPS*.
* Geiger, Spigler, Jacot & Wyart (2020). Disentangling feature and lazy training in deep neural networks. *J. Stat. Mech.*
* Ghorbani, Mei, Misiakiewicz & Montanari (2020). When do neural networks outperform kernel methods? *NeurIPS*.
* Ghorbani, Mei, Misiakiewicz & Montanari (2021). Linearized two-layers neural networks in high dimension. *Ann. Statist.* 49(2).
* Gu, Kelly & Xiu (2020). Empirical asset pricing via machine learning. *Rev. Financ. Stud.* 33(5).
* Jacot, Gabriel & Hongler (2018). Neural tangent kernel: convergence and generalization in neural networks. *NeurIPS*.
* Kelly, Malamud & Zhou (2024). The virtue of complexity in return prediction. *J. Finance* 79(1), 459-503.
* Long (2021). Properties of the after kernel. arXiv:2105.10585.
* Mei, Montanari & Nguyen (2018). A mean field view of the landscape of two-layer neural networks. *PNAS* 115(33).
* Radhakrishnan, Beaglehole, Pandit & Belkin (2024). Mechanism for feature learning in neural networks and backpropagation-free machine learning models. *Science* 383.
* Yang & Hu (2021). Tensor Programs IV: feature learning in infinite-width neural networks. *ICML*.

## License

MIT

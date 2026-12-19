"""The five experiments.  Every function takes a small dict of parameters and
returns a JSON-serialisable dict, so the driver can run them in a process pool
and cache each result on disk.

E1  ntk_convergence   empirical NTK at init -> analytic arc-cosine NTK, rate m^(-1/2)
E2  lazy_limit        output scale alpha: network -> its linearisation, rate 1/alpha
E3  sample_complexity rich network vs kernels vs RFM vs oracle, as n grows
E4  dynamics          how features form during training (rich vs lazy)
E5  width / dimension NTK vs mean-field parametrisation as width grows;
                      kernel vs feature learner as the ambient dimension grows
"""

from __future__ import annotations

import time

import numpy as np
import torch

from . import baselines as B
from .data import make_task
from .diagnostics import (agop, matrix_correlation, movement_overlap,
                          normalized_excess_risk, principal_angle_cosines,
                          subspace_overlap)
from .kernels import (empirical_ntk, kernel_distance, kernel_gd_predict,
                      kernel_target_alignment, ntk_kernel)
from .nets import NetConfig, TwoLayerReLU, train_gd


def _split(task, n, seed, n_test=4096):
    rng = np.random.default_rng(10_000 + seed)
    X, y, _ = task.sample(n, rng)
    Xv, yv, _ = task.sample(max(n // 4, 256), rng)
    Xt, _, mt = task.sample(n_test, rng)
    return X, y, Xv, yv, Xt, mt


def _sqrtm_psd(M):
    w, V = np.linalg.eigh(M)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def net_feature_report(net, task, Xprobe) -> dict:
    W = net.W.cpu().numpy().astype(np.float64)
    W0 = net.W0.cpu().numpy().astype(np.float64)
    F = net.feature_matrix()
    A = agop(net.input_gradients(Xprobe))
    return {
        "rel_weight_change": net.relative_weight_change(),
        "feature_overlap": subspace_overlap(F, task.U),
        "movement_overlap": movement_overlap(W, W0, task.U),
        "top_k_cosines": principal_angle_cosines(F, task.U).tolist(),
        "agop_overlap": subspace_overlap(A, task.U),
        "nfa_corr": matrix_correlation(F, A),
        "nfa_corr_sqrt": matrix_correlation(F, _sqrtm_psd(A)),
    }


# ---------------------------------------------------------------- E1
def ntk_convergence(p: dict) -> dict:
    d, width, seed = p["d"], p["width"], p["seed"]
    task = make_task(d, seed=seed)
    X, _, _ = task.sample(p.get("n_probe", 128), np.random.default_rng(seed))
    K = ntk_kernel(X, X)
    out = {}
    for gamma in (0.5, 1.0):
        net = TwoLayerReLU(d, NetConfig(width=width, gamma=gamma), seed=seed)
        Kh = empirical_ntk(net, X)
        out[f"rel_err_gamma{gamma}"] = float(np.linalg.norm(Kh - K) / np.linalg.norm(K))
    return out


# ---------------------------------------------------------------- E2
def lazy_limit(p: dict) -> dict:
    d, n, m, seed = p["d"], p["n"], p["width"], p["seed"]
    steps, eta0 = p["steps"], p["eta0"]
    task = make_task(d, target=p["target"], r2_oracle=p["r2"], seed=seed)
    X, y, Xv, yv, Xt, mt = _split(task, n, seed, n_test=2048)
    cfg = NetConfig(width=m, gamma=p["gamma"], alpha=p["alpha"], eta0=eta0,
                    activation=p.get("activation", "relu"))
    net = TwoLayerReLU(d, cfg, seed=seed, dtype=torch.float64)
    probe = Xt[:256]
    K_tr0 = empirical_ntk(net, X)
    K_te0 = empirical_ntk(net, Xt, X)
    K_va0 = empirical_ntk(net, Xv, X)
    K_probe0 = empirical_ntk(net, probe)
    f_lin = kernel_gd_predict(K_tr0, y, K_te0, eta0, steps)
    res = train_gd(net, X, y, steps, eval_every=steps)
    f_net = net.predict(Xt)
    K_probe1 = empirical_ntk(net, probe)
    # "After kernel": kernel regression with the NTK frozen at the END of training.
    pred_after, info_after = B._krr_grid(empirical_ntk(net, X), y, empirical_ntk(net, Xv, X),
                                         empirical_ntk(net, Xt, X), yv, B.LAMBDA_GRID)
    pred_init, _ = B._krr_grid(K_tr0, y, K_va0, K_te0, yv, B.LAMBDA_GRID)
    out = {
        "richness": cfg.richness,
        "diverged": res.diverged,
        "dist_to_linearised": float(np.linalg.norm(f_net - f_lin) / np.linalg.norm(f_lin)),
        "ner_net": normalized_excess_risk(f_net, mt),
        "ner_linearised": normalized_excess_risk(f_lin, mt),
        "ner_krr_init_kernel": normalized_excess_risk(pred_init, mt),
        "ner_krr_after_kernel": normalized_excess_risk(pred_after, mt),
        "kernel_distance": kernel_distance(K_probe0, K_probe1),
        "kta_init": kernel_target_alignment(K_probe0, task.g(probe)),
        "kta_final": kernel_target_alignment(K_probe1, task.g(probe)),
    }
    out.update(net_feature_report(net, task, Xt[:2048]))
    return out


# ---------------------------------------------------------------- E3 / E5b
def _rich_net(task, X, y, Xv, yv, Xt, mt, seed, width=512, eta0=1.0, steps=4000,
              patience=600, history=False):
    cfg = NetConfig(width=width, gamma=1.0, alpha=1.0, eta0=eta0)
    net = TwoLayerReLU(task.d, cfg, seed=seed, dtype=torch.float32)
    Xt_ = torch.as_tensor(X, dtype=torch.float32)
    yt_ = torch.as_tensor(y, dtype=torch.float32)
    best, best_step, best_state = np.inf, 0, net.state()
    for t in range(steps + 1):
        if t % 10 == 0:
            v = float(np.mean((net.predict(Xv) - yv) ** 2))
            if v < best:
                best, best_step, best_state = v, t, net.state()
            elif t - best_step > patience:
                break
        net.step(Xt_, yt_)
    net.load(best_state)
    pred = net.predict(Xt)
    rep = net_feature_report(net, task, Xt[:2048])
    rep["best_step"] = best_step
    return pred, rep, net


def sample_complexity(p: dict) -> dict:
    d, n, seed = p["d"], p["n"], p["seed"]
    task = make_task(d, target=p["target"], r2_oracle=p["r2"], seed=seed)
    X, y, Xv, yv, Xt, mt = _split(task, n, seed)
    out, timing = {}, {}

    def run(name, fn):
        t0 = time.time()
        pred, info = fn()
        timing[name] = time.time() - t0
        out[f"ner_{name}"] = normalized_excess_risk(pred, mt)
        return info

    run("linear", lambda: B.linear_ridge(X, y, Xv, yv, Xt))
    run("ntk_krr", lambda: B.kernel_ridge(X, y, Xv, yv, Xt, "ntk"))
    run("rf_krr", lambda: B.kernel_ridge(X, y, Xv, yv, Xt, "rf"))
    info = run("rfm", lambda: B.rfm(X, y, Xv, yv, Xt, return_metric=True, seed=seed))
    out["ner_laplace_krr"] = normalized_excess_risk(info["per_iter"][0]["pred"], mt)
    out["rfm_iter"] = info["iter"]
    Mfinal = info["metrics"][-1]
    out["rfm_metric_overlap"] = subspace_overlap(Mfinal, task.U)
    run("oracle", lambda: B.hermite_oracle(task, X, y, Xt))
    rep = run("rich_net", lambda: _rich_net(task, X, y, Xv, yv, Xt, mt, seed)[:2])
    out.update({f"net_{k}": v for k, v in rep.items()})
    out["seconds"] = timing
    return out


def dimension_sweep(p: dict) -> dict:
    return sample_complexity(p)


# ---------------------------------------------------------------- E4
def dynamics(p: dict) -> dict:
    d, n, m, seed = p["d"], p["n"], p["width"], p["seed"]
    task = make_task(d, target=p["target"], r2_oracle=p["r2"], seed=seed)
    X, y, Xv, yv, Xt, mt = _split(task, n, seed, n_test=2048)
    cfg = NetConfig(width=m, gamma=p["gamma"], alpha=p["alpha"], eta0=p["eta0"])
    net = TwoLayerReLU(d, cfg, seed=seed, dtype=torch.float64)
    probe = Xt[:256]
    g_probe = task.g(probe)
    K0 = empirical_ntk(net, probe)

    def cb(net, t):
        K = empirical_ntk(net, probe)
        rec = {
            "train_mse": float(np.mean((net.predict(X) - y) ** 2)),
            "ner": normalized_excess_risk(net.predict(Xt), mt),
            "kernel_distance": kernel_distance(K0, K),
            "kta": kernel_target_alignment(K, g_probe),
        }
        rep = net_feature_report(net, task, Xt[:1024])
        rec.update({k: rep[k] for k in ("rel_weight_change", "feature_overlap",
                                        "movement_overlap", "nfa_corr", "agop_overlap")})
        return rec

    res = train_gd(net, X, y, p["steps"], Xv, yv, eval_every=p["eval_every"],
                   restore_best=False, callback=cb)
    return {"history": res.history, "best_step": res.best_step, "richness": cfg.richness}


# ---------------------------------------------------------------- E5a
def width_sweep(p: dict) -> dict:
    d, n, m, seed = p["d"], p["n"], p["width"], p["seed"]
    task = make_task(d, target=p["target"], r2_oracle=p["r2"], seed=seed)
    X, y, Xv, yv, Xt, mt = _split(task, n, seed, n_test=2048)
    cfg = NetConfig(width=m, gamma=p["gamma"], alpha=1.0, eta0=p["eta0"])
    net = TwoLayerReLU(d, cfg, seed=seed, dtype=torch.float32)
    res = train_gd(net, X, y, p["steps"], Xv, yv, eval_every=10)
    out = {"ner": normalized_excess_risk(net.predict(Xt), mt), "best_step": res.best_step,
           "richness": cfg.richness, "diverged": res.diverged}
    out.update(net_feature_report(net, task, Xt))
    return out


EXPERIMENTS = {
    "E1_ntk_convergence": ntk_convergence,
    "E2_lazy_limit": lazy_limit,
    "E3_sample_complexity": sample_complexity,
    "E4_dynamics": dynamics,
    "E5a_width": width_sweep,
    "E5b_dimension": dimension_sweep,
}

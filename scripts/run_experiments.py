"""Run every experiment, caching one JSON file per task so that an interrupted
run resumes where it stopped.

    python scripts/run_experiments.py                  # full run (~1-2 h on 4 cores)
    python scripts/run_experiments.py --quick --seeds 1   # smoke test (~2 min)
    python scripts/run_experiments.py --only E2_lazy_limit
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def grid(quick: bool, seeds: int) -> list[tuple[str, dict]]:
    S = range(seeds)
    tasks = []
    # E1: NTK at initialisation converges to the arc-cosine NTK.
    widths = [64, 256, 1024] if quick else [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    for s in range(max(seeds, 1) if quick else 10):
        for m in widths:
            tasks.append(("E1_ntk_convergence", {"d": 64, "width": m, "seed": s}))
    # E2: lazy limit as the output scale alpha grows (NTK parametrisation).
    # ReLU (the default) and softplus, a smooth control for the theory.
    alphas = [1, 16] if quick else [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096]
    for s in S:
        for act in ("relu", "softplus"):
            for a in alphas:
                p = {"d": 64, "n": 256 if quick else 1024, "width": 256 if quick else 1024,
                     "gamma": 0.5, "alpha": a, "eta0": 1.0, "steps": 100 if quick else 2000,
                     "target": "interaction", "r2": 0.9, "seed": s}
                if act != "relu":
                    p["activation"] = act
                tasks.append(("E2_lazy_limit", p))
    # E3: sample complexity.
    ns = [256, 512] if quick else [256, 512, 1024, 2048, 4096]
    for s in S:
        for target in ("interaction", "staircase"):
            for r2 in (0.9, 0.2):
                for n in ns:
                    tasks.append(("E3_sample_complexity", {"d": 64, "n": n, "target": target,
                                                           "r2": r2, "seed": s}))
    # E4: dynamics, rich vs lazy.
    for s in S if quick else range(min(seeds, 3)):
        for name, gamma, alpha in (("mean-field", 1.0, 1.0), ("NTK, alpha=1", 0.5, 1.0),
                                   ("NTK, alpha=8", 0.5, 8.0)):
            tasks.append(("E4_dynamics", {"label": name, "d": 64, "n": 512 if quick else 2048,
                                          "width": 512, "gamma": gamma, "alpha": alpha,
                                          "eta0": 1.0, "steps": 60 if quick else 1500,
                                          "eval_every": 20 if quick else 10,
                                          "target": "interaction", "r2": 0.9, "seed": s}))
    # E5a: width sweep for both parametrisations.
    ms = [64, 256] if quick else [64, 256, 1024, 4096]
    for s in S if quick else range(min(seeds, 3)):
        for gamma in (0.5, 1.0):
            for m in ms:
                tasks.append(("E5a_width", {"d": 64, "n": 1024, "width": m, "gamma": gamma,
                                            "eta0": 1.0, "steps": 100 if quick else 3000,
                                            "target": "interaction", "r2": 0.9, "seed": s}))
    # E5b: ambient dimension sweep at fixed n.
    ds = [16, 32] if quick else [16, 32, 64, 128]
    for s in S if quick else range(min(seeds, 3)):
        for d in ds:
            tasks.append(("E5b_dimension", {"d": d, "n": 512 if quick else 2048,
                                            "target": "interaction", "r2": 0.9, "seed": s}))
    return tasks


def key(name: str, params: dict) -> str:
    h = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    return f"{name}_{h}"


def worker(name: str, params: dict, cache_dir: str) -> tuple[str, dict, dict]:
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    from featform.experiments import EXPERIMENTS
    path = Path(cache_dir) / f"{key(name, params)}.json"
    if path.exists():
        return name, params, json.loads(path.read_text())
    t0 = time.time()
    with threadpool_limits(1):
        out = EXPERIMENTS[name](params)
    out["wall_seconds"] = time.time() - t0
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, path)
    return name, params, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default=None)
    ap.add_argument("--cache", default="results/cache")
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    tasks = grid(args.quick, args.seeds)
    if args.only:
        tasks = [t for t in tasks if t[0].startswith(args.only)]
    # Longest tasks first keeps the pool busy.
    order = {"E3": 0, "E5b": 1, "E4": 2, "E2": 3, "E5a": 4, "E1": 5}
    tasks.sort(key=lambda t: (order[t[0].split("_")[0]], -t[1].get("n", 0), -t[1].get("width", 0)))
    results, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(worker, n, p, args.cache) for n, p in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            name, params, out = f.result()
            results.append({"experiment": name, "params": params, "result": out})
            print(f"[{i}/{len(tasks)}] {time.time() - t0:7.0f}s {name} "
                  f"{ {k: params[k] for k in params if k in ('n', 'd', 'width', 'alpha', 'gamma', 'activation', 'target', 'r2', 'seed')} }",
                  flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results.sort(key=lambda r: (r["experiment"], json.dumps(r["params"], sort_keys=True)))
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out} ({len(results)} tasks)")


if __name__ == "__main__":
    main()

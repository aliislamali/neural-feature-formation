"""Figures and the summary table from results/results.json.

    python scripts/make_figures.py [--results results/results.json] [--out figures]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2 = "#8a8a8a", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9.5,
    "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 5,
})


def load(path):
    by = defaultdict(list)
    for r in json.loads(Path(path).read_text()):
        by[r["experiment"]].append(r)
    return by


def agg(rows, xkey, ykey, where=lambda p: True):
    """Mean and standard error of ykey grouped by params[xkey]."""
    g = defaultdict(list)
    for r in rows:
        if where(r["params"]):
            v = r["result"][ykey]
            if v is not None and np.isfinite(v):
                g[r["params"][xkey]].append(v)
    xs = sorted(g)
    m = np.array([np.mean(g[x]) for x in xs])
    se = np.array([np.std(g[x], ddof=1) / np.sqrt(len(g[x])) if len(g[x]) > 1 else 0.0 for x in xs])
    return np.array(xs, dtype=float), m, se, [len(g[x]) for x in xs]


def aggd(rows, xkey, ykey, where=lambda p: True):
    x, m, se, _ = agg(rows, xkey, ykey, where)
    return defaultdict(lambda: (np.nan, np.nan), {xx: (mm, ss) for xx, mm, ss in zip(x, m, se)})


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def band(ax, x, m, se, color, label, **kw):
    ax.plot(x, m, color=color, label=label, marker="o", **kw)
    ax.fill_between(x, m - 2 * se, m + 2 * se, color=color, alpha=0.15, lw=0)


# ---------------------------------------------------------------------- E1
def fig_ntk(by, out, table):
    rows = by["E1_ntk_convergence"]
    x, m, se, _ = agg(rows, "width", "rel_err_gamma0.5")
    x1, m1, _, _ = agg(rows, "width", "rel_err_gamma1.0")
    s = slope(x, m)
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    band(ax, x, m, se, BLUE, "empirical vs analytic NTK")
    ref = m[0] * (x / x[0]) ** -0.5
    ax.plot(x, ref, color=GREY, ls="--", lw=1.2, label=r"reference slope $-1/2$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("width m")
    ax.set_ylabel("relative Frobenius error")
    ax.set_title(f"E1. NTK at initialisation (fitted slope {s:.3f})", loc="left", fontsize=10)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "e1_ntk_convergence.png")
    plt.close(fig)
    table.append(f"**E1.** Relative Frobenius error of the empirical NTK at init vs the arc-cosine "
                 f"formula, 128 probe points, d = 64, {len(rows) // len(x)} seeds: "
                 f"{m[0]:.3f} at m = {int(x[0])}, {m[-1]:.4f} at m = {int(x[-1])}; log-log slope "
                 f"{s:.3f} (theory -0.5). NTK and mean-field parametrisations give identical kernels "
                 f"at init under our learning-rate normalisation (max difference "
                 f"{np.max(np.abs(m - m1)):.1e}).\n")


# ---------------------------------------------------------------------- E2
def fig_lazy(by, out, table):
    rows = by["E2_lazy_limit"]
    is_relu = lambda p: p.get("activation", "relu") == "relu"  # noqa: E731
    is_soft = lambda p: p.get("activation") == "softplus"  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    ax = axes[0]
    xr, mr, ser, _ = agg(rows, "alpha", "dist_to_linearised", is_relu)
    xs, ms, ses, _ = agg(rows, "alpha", "dist_to_linearised", is_soft)
    band(ax, xr, mr, ser, BLUE, "ReLU")
    if len(xs):
        band(ax, xs, ms, ses, ORANGE, "softplus")
    else:  # control run not available
        xs, ms = xr, mr
    for p, c in ((-1, GREY), (-2, GREY)):
        ax.plot(xs, ms[min(np.searchsorted(xs, 4), len(xs) - 1)] * (xs / 4.0) ** p, color=c, ls=":" if p == -2 else "--",
                lw=1.0, label=rf"slope ${p}$")
    ax.set(xscale="log", yscale="log", xlabel=r"output scale $\alpha$ (NTK param., m = 1024)",
           ylabel=r"$\|f_{net}-f_{lin}\| / \|f_{lin}\|$ on test")
    ax.set_title("E2a. Distance to the linearised network", loc="left", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1]
    for key, c, lab in (("ner_net", BLUE, "trained network"),
                        ("ner_krr_after_kernel", AQUA, "KRR, kernel after training"),
                        ("ner_krr_init_kernel", ORANGE, "KRR, kernel at init")):
        x, m, se, _ = agg(rows, "alpha", key, is_relu)
        band(ax, x, m, se, c, lab)
    ax.set(xscale="log", xlabel=r"output scale $\alpha$", ylabel="normalised excess risk")
    ax.set_title("E2b. Test error (ReLU, n = 1024, d = 64)", loc="left", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[2]
    x, m, se, _ = agg(rows, "alpha", "feature_overlap", is_relu)
    band(ax, x, m, se, BLUE, r"$W^\top W$ in true subspace")
    x, m2, se2, _ = agg(rows, "alpha", "kernel_distance", is_relu)
    band(ax, x, m2, se2, ORANGE, "kernel distance (init to end)")
    ax.axhline(2 / 64, color=GREY, ls="--", lw=1.0, label="k/d (no alignment)")
    ax.set(xscale="log", yscale="log", xlabel=r"output scale $\alpha$")
    ax.set_title("E2c. Features and kernel movement (ReLU)", loc="left", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "e2_lazy_limit.png")
    plt.close(fig)

    def seg_slope(x, m, lo, hi):
        sel = (x >= lo) & (x <= hi)
        return slope(x[sel], m[sel]) if sel.sum() >= 2 else float("nan")

    table.append("**E2.** Lazy limit, NTK parametrisation, m = 1024, n = 1024, 2000 GD steps:\n")
    table.append("| alpha | dist ReLU | dist softplus | NER net (ReLU) | NER linearised (ReLU) | "
                 "NER KRR init kernel | NER KRR after kernel | rel. weight change | W'W overlap | "
                 "kernel distance |")
    table.append("|---|---|---|---|---|---|---|---|---|---|")
    cols = {k: aggd(rows, "alpha", k, is_relu) for k in
            ("ner_net", "ner_linearised", "ner_krr_init_kernel", "ner_krr_after_kernel", "rel_weight_change",
             "feature_overlap", "kernel_distance")}
    for i, a in enumerate(xr):
        j = np.where(xs == a)[0]
        soft = f"{ms[j[0]]:.2e}" if len(j) else "-"
        c = {k: v[a][0] for k, v in cols.items()}
        table.append(f"| {a:g} | {mr[i]:.2e} | {soft} | {c['ner_net']:.3f} | "
                     f"{c['ner_linearised']:.3f} | {c['ner_krr_init_kernel']:.3f} | {c['ner_krr_after_kernel']:.3f} | "
                     f"{c['rel_weight_change']:.2e} | {c['feature_overlap']:.3f} | "
                     f"{c['kernel_distance']:.2e} |")
    table.append(f"\nFitted log-log slopes of the distance: softplus {seg_slope(xs, ms, 2, 4096):.3f} "
                 f"(alpha 2-4096); ReLU {seg_slope(xr, mr, 2, 4096):.3f} (alpha 2-4096), "
                 f"{seg_slope(xr, mr, 2, 64):.3f} (alpha 2-64), "
                 f"{seg_slope(xr, mr, 256, 4096):.3f} (alpha 256-4096).\n")


# ---------------------------------------------------------------------- E3
METHODS = [("ner_rich_net", "rich network (mean-field)", BLUE, "-"),
           ("ner_ntk_krr", "NTK kernel ridge (lazy limit)", ORANGE, "-"),
           ("ner_rfm", "recursive feature machine", AQUA, "-"),
           ("ner_linear", "linear ridge", GREY, "--"),
           ("ner_oracle", "oracle features", GREY, ":")]
ALL_METHODS = ["ner_linear", "ner_rf_krr", "ner_ntk_krr", "ner_laplace_krr", "ner_rfm",
               "ner_rich_net", "ner_oracle"]


def fig_sample(by, out, table):
    rows = by["E3_sample_complexity"]
    targets = ["interaction", "staircase"]
    r2s = sorted({r["params"]["r2"] for r in rows}, reverse=True)
    fig, axes = plt.subplots(len(r2s), 2, figsize=(10, 3.3 * len(r2s)), sharex=True)
    axes = np.atleast_2d(axes)
    for i, r2 in enumerate(r2s):
        for j, tg in enumerate(targets):
            ax = axes[i, j]
            w = lambda p, tg=tg, r2=r2: p["target"] == tg and p["r2"] == r2  # noqa: E731
            for key, lab, c, ls in METHODS:
                x, m, se, _ = agg(rows, "n", key, w)
                if c == GREY:
                    ax.plot(x, m, color=c, ls=ls, lw=1.5, label=lab)
                else:
                    band(ax, x, m, se, c, lab)
            ax.set(xscale="log", ylim=(-0.02, 1.15))
            ax.set_xscale("log", base=2)
            ax.set_title(f"{tg} target, oracle $R^2$ = {r2:g}", loc="left", fontsize=10)
            if j == 0:
                ax.set_ylabel("normalised excess risk")
            if i == len(r2s) - 1:
                ax.set_xlabel("training sample size n  (d = 64)")
    axes[0, 1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "e3_sample_complexity.png")
    plt.close(fig)

    table.append("**E3.** Normalised excess risk (mean over seeds; +- 2 s.e. in brackets for the "
                 "network), d = 64:\n")
    hdr = ["linear", "RF-KRR", "NTK-KRR", "Laplace", "RFM", "rich net", "oracle"]
    for tg in targets:
        for r2 in r2s:
            table.append(f"\n*{tg}, oracle R2 = {r2:g}*\n")
            table.append("| n | " + " | ".join(hdr) + " | net W'W overlap | net movement overlap | RFM metric overlap |")
            table.append("|---" * (len(hdr) + 4) + "|")
            w = lambda p, tg=tg, r2=r2: p["target"] == tg and p["r2"] == r2  # noqa: E731
            xs = agg(rows, "n", "ner_oracle", w)[0]
            vals = {k: aggd(rows, "n", k, w) for k in ALL_METHODS + [
                "net_feature_overlap", "net_movement_overlap", "rfm_metric_overlap"]}
            for n in xs:
                cells = []
                for k in ALL_METHODS:
                    m, se = vals[k][n]
                    cells.append(f"{m:.3f} ({2 * se:.3f})" if k == "ner_rich_net" else f"{m:.3f}")
                cells += [f"{vals[k][n][0]:.2f}" for k in
                          ("net_feature_overlap", "net_movement_overlap", "rfm_metric_overlap")]
                table.append(f"| {int(n)} | " + " | ".join(cells) + " |")
    table.append("")


# ---------------------------------------------------------------------- E4
def fig_dynamics(by, out, table):
    rows = by["E4_dynamics"]
    labels = [("mean-field", BLUE), ("NTK, alpha=1", ORANGE), ("NTK, alpha=8", AQUA)]
    panels = [("ner", "test normalised excess risk", "linear"),
              ("feature_overlap", r"$W^\top W$ overlap with true subspace", "log"),
              ("kernel_distance", "kernel distance from init", "log"),
              ("kta", "kernel-target alignment", "linear")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for (key, ylab, sc), ax in zip(panels, axes):
        for lab, c in labels:
            runs = [r["result"]["history"] for r in rows if r["params"]["label"] == lab]
            if not runs:
                continue
            steps = np.array([h["step"] for h in runs[0]])
            Y = np.array([[h.get(key, np.nan) for h in run[:len(steps)]] for run in runs])
            if key == "kernel_distance":
                Y = np.where(Y <= 0, np.nan, Y)
            ax.plot(steps, np.nanmean(Y, 0), color=c, label=lab.replace("alpha", r"$\alpha$"))
        ax.set_yscale(sc)
        ax.set_xlabel("GD step (eta0 = 1)")
        ax.set_title(ylab, loc="left", fontsize=9.5)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "e4_dynamics.png")
    plt.close(fig)
    table.append("**E4.** Training dynamics (n = 2048, d = 64, m = 512, interaction, R2 = 0.9); "
                 "values at the validation-best step, mean over seeds:\n")
    table.append("| run | richness | best step | test NER | W'W overlap | movement overlap | kernel distance | KTA init -> best | NFA corr |")
    table.append("|---|---|---|---|---|---|---|---|---|")
    for lab, _ in labels:
        rs = [r["result"] for r in rows if r["params"]["label"] == lab]
        if not rs:
            continue
        at = []
        for r in rs:
            h = {x["step"]: x for x in r["history"]}
            at.append((h[r["best_step"]], r["history"][0], r["best_step"]))
        mean = lambda k: np.mean([a[0][k] for a in at])  # noqa: E731
        table.append(f"| {lab} | {rs[0]['richness']:.3g} | {np.mean([a[2] for a in at]):.0f} | "
                     f"{mean('ner'):.3f} | {mean('feature_overlap'):.3f} | {mean('movement_overlap'):.3f} | "
                     f"{mean('kernel_distance'):.3f} | {np.mean([a[1]['kta'] for a in at]):.3f} -> "
                     f"{mean('kta'):.3f} | {mean('nfa_corr'):.3f} |")
    table.append("")


# ---------------------------------------------------------------------- E5
def fig_width_dim(by, out, table):
    rows = by["E5a_width"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for g, c, lab in ((0.5, ORANGE, r"NTK param. ($\gamma$ = 1/2)"), (1.0, BLUE, r"mean-field ($\gamma$ = 1)")):
        w = lambda p, g=g: p["gamma"] == g  # noqa: E731
        x, m, se, _ = agg(rows, "width", "ner", w)
        band(axes[0], x, m, se, c, lab)
        x, m, se, _ = agg(rows, "width", "feature_overlap", w)
        band(axes[1], x, m, se, c, lab)
    axes[1].axhline(2 / 64, color=GREY, ls="--", lw=1.0, label="k/d")
    for ax, t, yl in ((axes[0], "E5a. Test error vs width", "normalised excess risk"),
                      (axes[1], "E5a. Feature alignment vs width", r"$W^\top W$ overlap")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("width m (n = 1024, d = 64, alpha = 1)")
        ax.set_ylabel(yl)
        ax.set_title(t, loc="left", fontsize=10)
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=8)
    rows_d = by["E5b_dimension"]
    ax = axes[2]
    for key, lab, c, ls in METHODS:
        x, m, se, _ = agg(rows_d, "d", key)
        if c == GREY:
            ax.plot(x, m, color=c, ls=ls, lw=1.5, label=lab)
        else:
            band(ax, x, m, se, c, lab)
    ax.set_xscale("log", base=2)
    ax.set(xlabel="input dimension d (n = 2048)", ylabel="normalised excess risk",
           ylim=(-0.02, 1.15))
    ax.set_title("E5b. Curse of dimensionality for the kernel", loc="left", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "e5_width_dimension.png")
    plt.close(fig)

    table.append("**E5a.** Width sweep (alpha = 1, n = 1024, d = 64):\n")
    table.append("| gamma | width | richness | test NER | rel. weight change | W'W overlap | movement overlap |")
    table.append("|---|---|---|---|---|---|---|")
    for g in (0.5, 1.0):
        w = lambda p, g=g: p["gamma"] == g  # noqa: E731
        x = agg(rows, "width", "ner", w)[0]
        cols = {k: aggd(rows, "width", k, w) for k in
                ("richness", "ner", "rel_weight_change", "feature_overlap", "movement_overlap")}
        for m in x:
            c = {k: v[m][0] for k, v in cols.items()}
            table.append(f"| {g} | {int(m)} | {c['richness']:.3g} | {c['ner']:.3f} | "
                         f"{c['rel_weight_change']:.3f} | {c['feature_overlap']:.3f} | "
                         f"{c['movement_overlap']:.3f} |")
    table.append("\n**E5b.** Dimension sweep (n = 2048, interaction, R2 = 0.9):\n")
    hdr = ["linear", "RF-KRR", "NTK-KRR", "Laplace", "RFM", "rich net", "oracle"]
    table.append("| d | " + " | ".join(hdr) + " |")
    table.append("|---" * (len(hdr) + 1) + "|")
    xs = agg(rows_d, "d", "ner_oracle")[0]
    vals = {k: aggd(rows_d, "d", k) for k in ALL_METHODS}
    for d in xs:
        table.append(f"| {int(d)} | " + " | ".join(f"{vals[k][d][0]:.3f}" for k in ALL_METHODS) + " |")
    table.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.json")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--table", default="results/summary_table.md")
    args = ap.parse_args()
    by = load(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = ["# Summary tables (generated by scripts/make_figures.py)\n",
             "NER = normalised excess risk E[(f - g)^2] / Var(g) on 4096 noiseless test points "
             "(0 = perfect, 1 = predicting zero).\n"]
    for fn in (fig_ntk, fig_lazy, fig_sample, fig_dynamics, fig_width_dim):
        fn(by, out, table)
    Path(args.table).write_text("\n".join(table) + "\n")
    print(f"figures in {out}/, table in {args.table}")


if __name__ == "__main__":
    main()

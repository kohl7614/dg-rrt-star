"""Aggregate all studies into tables, statistics and figures."""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figures")
os.makedirs(FIGS, exist_ok=True)

MAPS = ["narrow_passage", "maze", "extreme_narrow"]
BUDGETS = [100, 200, 400, 800, 1200, 1600, 2000]
SIGMAS = [0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
TAUS = [0.02, 0.05, 0.10, 0.20]
MAX_ITER = 2000


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def group(rows, key="label"):
    out = defaultdict(list)
    for r in rows:
        out[(r[key], r["map"])].append(r)
    return out


def summarise(rs):
    n = len(rs)
    succ = [r for r in rs if r["success"]]
    costs = [r["cost"] for r in succ]
    first = [r["first_iter"] for r in succ if r["first_iter"]]
    nodes = [r["nodes"] for r in rs]
    return {
        "n": n,
        "success": len(succ) / n if n else float("nan"),
        "cost_mean": float(np.mean(costs)) if costs else float("nan"),
        "cost_std": float(np.std(costs)) if costs else float("nan"),
        "first_mean": float(np.mean(first)) if first else float("nan"),
        "first_std": float(np.std(first)) if first else float("nan"),
        "time_mean": float(np.mean([r["time_ms"] for r in rs])),
        "edges_mean": float(np.mean([r["edge_checks"] for r in rs])),
        "nodes_mean": float(np.mean(nodes)),
        "nodes_per_iter": float(np.mean(nodes)) / MAX_ITER,
        "guided_mean": float(np.mean([r["guided_samples"] for r in rs])),
    }


def paired(rows, label_a, label_b, kind, metric="cost"):
    a = {(r["map"], r["seed"]): r for r in rows
         if r["label"] == label_a and r["map"] == kind}
    b = {(r["map"], r["seed"]): r for r in rows
         if r["label"] == label_b and r["map"] == kind}
    keys = sorted(a.keys() & b.keys())
    va, vb = [], []
    for k in keys:
        if not (a[k]["success"] and b[k]["success"]):
            continue
        x, y = a[k][metric], b[k][metric]
        if x is None or y is None:
            continue
        va.append(x)
        vb.append(y)
    if len(va) < 8:
        return None
    try:
        from scipy.stats import wilcoxon
        _, p = wilcoxon(va, vb)
        return {"n": len(va), "p": float(p)}
    except Exception:
        return None


def fmt(x, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{nd}f}"


_CMIN: dict[str, float | None] = {}


def c_min_of(kind):
    """A* optimum for a map family, computed once."""
    if kind not in _CMIN:
        import harness as H
        arr, s, g = H.build_map(kind)
        gm = H.FastGridMap(arr)
        path = H._astar_path(gm, s, g)
        _CMIN[kind] = (sum(float(np.hypot(b[0] - a[0], b[1] - a[1]))
                           for a, b in zip(path, path[1:])) if path else None)
    return _CMIN[kind]


# ----------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------

def table_main(rows, out):
    g = group(rows)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    out.append("### Table A — prior comparison (p = 0.3, 50 runs/cell)\n")
    out.append("| Map | Planner | Succ | Cost | Cost/A*grid | 1st-sol iter | "
               "Node/iter | Collision checks |")
    out.append("|---|---|---|---|---|---|---|---|")
    for m in MAPS:
        cmin = c_min_of(m)
        for l in labels:
            rs = g.get((l, m))
            if not rs:
                continue
            s = summarise(rs)
            ratio = (s["cost_mean"] / cmin) if cmin and not math.isnan(s["cost_mean"]) else float("nan")
            out.append(f"| {m} | {l} | {s['success']:.0%} | "
                       f"{fmt(s['cost_mean'])}±{fmt(s['cost_std'])} | "
                       f"{fmt(ratio, 3)} | {fmt(s['first_mean'], 0)} | "
                       f"{s['nodes_per_iter']:.3f} | {fmt(s['edges_mean'], 0)} |")
    out.append("")


def table_deltas(rows, out, base="Informed RRT*"):
    g = group(rows)
    labels = [l for l in dict.fromkeys(r["label"] for r in rows) if l != base]
    out.append(f"### Table A2 — change vs {base} (Wilcoxon signed-rank, paired seeds)\n")
    out.append("| Planner | Map | Δcost | p | Δ1st-sol | p |")
    out.append("|---|---|---|---|---|---|")
    for l in labels:
        for m in MAPS:
            rs, rb = g.get((l, m)), g.get((base, m))
            if not rs or not rb:
                continue
            s, b = summarise(rs), summarise(rb)
            dc = ((s["cost_mean"] - b["cost_mean"]) / b["cost_mean"] * 100
                  if b["cost_mean"] and not math.isnan(s["cost_mean"]) else float("nan"))
            di = ((s["first_mean"] - b["first_mean"]) / b["first_mean"] * 100
                  if b["first_mean"] and not math.isnan(s["first_mean"]) else float("nan"))
            tc = paired(rows, l, base, m, "cost")
            ti = paired(rows, l, base, m, "first_iter")
            out.append(f"| {l} | {m} | {fmt(dc)}% | "
                       f"{('%.4f' % tc['p']) if tc else '-'} | "
                       f"{fmt(di)}% | {('%.4f' % ti['p']) if ti else '-'} |")
    out.append("")


def table_b(rows, out):
    g = group(rows)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    out.append("### Table B — guidance probability sweep (20 runs/cell)\n")
    head = "| Prior | p | " + " | ".join(f"{m} cost / 1st" for m in MAPS) + " |"
    out.append(head)
    out.append("|---|---|---|---|---|")
    for l in labels:
        prior = l.split(" p=")[0]
        p = l.split("p=")[1]
        cells = []
        for m in MAPS:
            rs = g.get((l, m))
            if not rs:
                cells.append("-")
                continue
            s = summarise(rs)
            cells.append(f"{fmt(s['cost_mean'])} / {fmt(s['first_mean'], 0)}"
                         f" ({s['success']:.0%})")
        out.append(f"| {prior} | {p} | " + " | ".join(cells) + " |")
    out.append("")


def table_c(rows, out):
    g = group(rows)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    out.append("### Table C — unseen procedural maps (3 layouts × 20 runs)\n")
    out.append("| Planner | Layout | Succ | Cost | 1st-sol iter |")
    out.append("|---|---|---|---|---|")
    for l in labels:
        for ms in (0, 1, 2):
            rs = [r for r in rows if r["label"] == l and r["map_seed"] == ms]
            if not rs:
                continue
            s = summarise(rs)
            out.append(f"| {l} | map{ms} | {s['success']:.0%} | "
                       f"{fmt(s['cost_mean'])} | {fmt(s['first_mean'], 0)} |")
    out.append("")
    out.append("| Planner | pooled Succ | pooled Cost | pooled 1st-sol |")
    out.append("|---|---|---|---|")
    for l in labels:
        rs = [r for r in rows if r["label"] == l]
        if not rs:
            continue
        s = summarise(rs)
        out.append(f"| {l} | {s['success']:.0%} | {fmt(s['cost_mean'])} | "
                   f"{fmt(s['first_mean'], 0)} |")
    out.append("")


def table_d(rows, out):
    g = group(rows)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    out.append("### Table D — prior bandwidth dose-response (30 runs/cell)\n")
    out.append("| Prior | Map | Succ | Cost | 1st-sol iter | Node/iter |")
    out.append("|---|---|---|---|---|---|")
    for l in labels:
        for m in MAPS:
            rs = g.get((l, m))
            if not rs:
                continue
            s = summarise(rs)
            out.append(f"| {l} | {m} | {s['success']:.0%} | "
                       f"{fmt(s['cost_mean'])} | {fmt(s['first_mean'], 0)} | "
                       f"{s['nodes_per_iter']:.3f} |")
    out.append("")


# ----------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------

def fig_anytime(rows, name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = group(rows)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    fig, axes = plt.subplots(2, len(MAPS), figsize=(5.2 * len(MAPS), 6.6),
                             sharex=True)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for j, m in enumerate(MAPS):
        for c, l in enumerate(labels):
            rs = g.get((l, m))
            if not rs:
                continue
            means, solved = [], []
            for b in BUDGETS:
                vals = []
                for r in rs:
                    best = None
                    for it, cost in r["curve"]:
                        if it <= b and np.isfinite(cost):
                            best = cost
                    if best is not None:
                        vals.append(best)
                means.append(np.mean(vals) if vals else np.nan)
                solved.append(len(vals) / len(rs))
            axes[0, j].plot(BUDGETS, means, marker="o", ms=3,
                            color=colors[c % 10], label=l)
            axes[1, j].plot(BUDGETS, solved, marker="o", ms=3,
                            color=colors[c % 10])
        axes[0, j].set_title(m)
        axes[0, j].set_ylabel("best cost (mean of solved runs)")
        axes[1, j].set_ylabel("fraction solved")
        axes[1, j].set_xlabel("iterations")
        for ax in axes[:, j]:
            ax.grid(alpha=0.3)
    axes[0, -1].legend(fontsize=6.5, loc="upper right")
    fig.suptitle(f"Anytime behaviour — {name}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_dose(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = group(rows)
    fig, axes = plt.subplots(2, len(MAPS), figsize=(5.2 * len(MAPS), 6.4),
                             sharex=True)
    for j, m in enumerate(MAPS):
        for prior, xs, style in (("oracle", SIGMAS, "-o"), ("corridor", TAUS, "-s")):
            ys, es = [], []
            for x in xs:
                label = (f"{prior} σ={x:g}" if prior == "oracle"
                         else f"corridor τ={x:g}")
                rs = g.get((label, m))
                if not rs:
                    ys.append(np.nan)
                    es.append(np.nan)
                    continue
                s = summarise(rs)
                ys.append(s["first_mean"])
                es.append(s["success"] * 100)
            axes[0, j].plot(xs, ys, style, ms=4, label=prior)
            axes[1, j].plot(xs, es, style, ms=4, label=prior)
        axes[0, j].set_xscale("log")
        axes[0, j].set_ylabel("1st-solution iterations")
        axes[1, j].set_ylabel("success rate (%)")
        axes[1, j].set_xlabel("prior bandwidth  (σ for oracle, τ for corridor)")
        axes[1, j].set_ylim(50, 102)
        axes[0, j].set_title(m)
        for a in axes[:, j]:
            a.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Prior bandwidth: sharp priors buy cost, broad priors buy reliability")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_p_sweep(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = group(rows)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    priors = list(dict.fromkeys(l.split(" p=")[0] for l in labels))
    ps = sorted({float(l.split("p=")[1]) for l in labels})
    fig, axes = plt.subplots(2, len(MAPS), figsize=(5.2 * len(MAPS), 6.4),
                             sharex=True)
    for j, m in enumerate(MAPS):
        for prior in priors:
            succ, iters = [], []
            for p in ps:
                rs = g.get((f"{prior} p={p:g}", m))
                s = summarise(rs) if rs else None
                succ.append(s["success"] * 100 if s else np.nan)
                # iterations are only meaningful where most runs solve;
                # elsewhere they are a survivorship artefact
                iters.append(s["first_mean"] if s and s["success"] >= 0.85 else np.nan)
            axes[0, j].plot(ps, succ, "-o", ms=3, label=prior)
            axes[1, j].plot(ps, iters, "-o", ms=3, label=prior)
        axes[0, j].set_ylabel("success rate (%)")
        axes[1, j].set_ylabel("1st-sol iterations\n(success >= 85% only)")
        axes[1, j].set_xlabel("p_guidance")
        axes[0, j].set_title(m)
        for a in axes[:, j]:
            a.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Guidance probability: too much guidance destroys reliability")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def table_e(rows, out):
    g = group(rows)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    maps = sorted({r["map"] for r in rows})
    base = "Informed RRT*"
    out.append("### Table E — unseen maps with single-cell bottlenecks (5 layouts × 20 runs)\n")
    out.append("| Planner | " + " | ".join(maps) + " | pooled succ | pooled cost | "
               "pooled 1st-sol | McNemar p (succ) |")
    out.append("|---" * (len(maps) + 5) + "|")
    for l in labels:
        cells = []
        for m in maps:
            s = summarise(g[(l, m)])
            cells.append(f"{s['success']:.0%} / {fmt(s['first_mean'], 0)}")
        pooled = summarise([r for r in rows if r["label"] == l])
        pm = mcnemar(rows, l, base, None)
        out.append(f"| {l} | " + " | ".join(cells) + f" | {pooled['success']:.0%} | "
                   f"{fmt(pooled['cost_mean'])} | {fmt(pooled['first_mean'], 0)} | "
                   f"{('%.4f' % pm) if pm is not None else '-'} |")
    out.append("")


def mcnemar(rows, label_a, label_b, kind=None):
    """Paired success comparison (McNemar exact on discordant pairs)."""
    def index(lbl):
        return {(r["map"], r["seed"]): bool(r["success"]) for r in rows
                if r["label"] == lbl and (kind is None or r["map"] == kind)}
    a, b = index(label_a), index(label_b)
    keys = a.keys() & b.keys()
    if not keys:
        return None
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    n = only_a + only_b
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(only_a, n, 0.5).pvalue)
    except Exception:
        return None


def fig_e(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(r["label"] for r in rows))
    succ, iters = [], []
    for l in labels:
        s = summarise([r for r in rows if r["label"] == l])
        succ.append(s["success"] * 100)
        iters.append(s["first_mean"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].bar(range(len(labels)), succ, color="tab:blue")
    ax[0].set_ylabel("success rate (%)")
    ax[0].set_ylim(0, 100)
    ax[1].bar(range(len(labels)), iters, color="tab:orange")
    ax[1].set_ylabel("iterations to first solution")
    for a in ax:
        a.set_xticks(range(len(labels)))
        a.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
        a.grid(alpha=0.3, axis="y")
    fig.suptitle("Unseen bottleneck maps: does the mechanism transfer?")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    out = ["# DG-RRT* follow-up — results\n"]
    A = load("study_a.json")
    B = load("study_b.json")
    C = load("study_c.json")
    D = load("study_d.json")
    E = load("study_e.json")
    out.append(f"_cells: A={len(A)}, B={len(B)}, C={len(C)}, D={len(D)}, E={len(E)}_\n")

    if A:
        table_main(A, out)
        table_deltas(A, out)
        fig_anytime(A, "study A", os.path.join(FIGS, "anytime_a.png"))
        out.append("![anytime A](figures/anytime_a.png)\n")
    if B:
        table_b(B, out)
        fig_p_sweep(B, os.path.join(FIGS, "p_sweep.png"))
        out.append("![p sweep](figures/p_sweep.png)\n")
    if C:
        table_c(C, out)
    if D:
        table_d(D, out)
        fig_dose(D, os.path.join(FIGS, "dose_response.png"))
        out.append("![dose response](figures/dose_response.png)\n")
    if E:
        table_e(E, out)
        fig_e(E, os.path.join(FIGS, "bottleneck.png"))
        out.append("![bottleneck](figures/bottleneck.png)\n")

    path = os.path.join(HERE, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()

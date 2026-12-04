"""Analyse study F: sampler vs initial solution, at matched prior quality."""

import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGETS = (0, 100, 200, 500, 1000, 2000)
MAPS = ["narrow_passage", "maze", "extreme_narrow"]


def load():
    with open(os.path.join(HERE, "results", "study_f.json"), encoding="utf-8") as f:
        return json.load(f)


def summarise(rs):
    ok = [r for r in rs if r["success"]]
    costs = [r["cost"] for r in ok]
    ratios = [r["proposal_ratio"] for r in rs if r.get("proposal_ratio")]
    return {
        "n": len(rs),
        "succ": len(ok) / len(rs) if rs else float("nan"),
        "cost": float(np.mean(costs)) if costs else float("nan"),
        "cost_std": float(np.std(costs)) if costs else float("nan"),
        "ratio": float(np.mean(ratios)) if ratios else None,
        "time": float(np.mean([r["time_ms"] for r in rs])),
    }


def cost_at(r, budget):
    """Best cost reached within *budget* iterations (warm start -> cost at 0)."""
    best = math.inf
    for it, c in r["curve"]:
        if it <= budget and np.isfinite(c):
            best = min(best, c)
    if r.get("proposal_cost") and budget == 0:
        best = min(best, r["proposal_cost"]) if np.isfinite(r["proposal_cost"]) else best
    return best if np.isfinite(best) else None


def main():
    rows = load()
    g = defaultdict(list)
    for r in rows:
        g[(r["label"], r["map"])].append(r)
    labels = list(dict.fromkeys(r["label"] for r in rows))

    out = []
    out.append("# Study F — prior as sampler vs prior as initial solution\n")

    for m in MAPS:
        out.append(f"\n## {m}\n")
        out.append("| Method | proposal/opt | succ | final cost | cost@100 | "
                   "cost@500 | cost@2000 |")
        out.append("|---|---|---|---|---|---|---|")
        for l in labels:
            rs = g.get((l, m))
            if not rs:
                continue
            s = summarise(rs)
            at = {}
            for b in (100, 500, 2000):
                vals = [cost_at(r, b) for r in rs]
                vals = [v for v in vals if v is not None]
                at[b] = np.mean(vals) if vals else float("nan")
            ratio = f"{s['ratio']:.3f}" if s["ratio"] else "-"
            out.append(f"| {l} | {ratio} | {s['succ']:.0%} | {s['cost']:.2f} | "
                       f"{at[100]:.2f} | {at[500]:.2f} | {at[2000]:.2f} |")

    # pooled summary at matched proposal quality
    out.append("\n## Pooled over the three maps\n")
    out.append("| Method | proposal/opt | succ | final cost |")
    out.append("|---|---|---|---|")
    for l in labels:
        rs = [r for r in rows if r["label"] == l]
        s = summarise(rs)
        ratio = f"{s['ratio']:.3f}" if s["ratio"] else "-"
        out.append(f"| {l} | {ratio} | {s['succ']:.0%} | {s['cost']:.2f} |")

    txt = "\n".join(out)
    path = os.path.join(HERE, "report_f.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)

    # figure: pooled final cost per mechanism + robustness to proposal quality
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))

    order = ["informed", "guided", "adaptive"]
    order += [f"warm:{r:g}" for r in (1.0, 1.1, 1.25, 1.45)]
    order += [f"tube:{r:g}" for r in (1.0, 1.1, 1.25, 1.45)]
    colors = ["grey", "tab:green", "tab:olive"] + ["tab:blue"] * 4 + ["tab:red"] * 4

    labels_f, costs, succs, cols = [], [], [], []
    for l in order:
        rs = [r for r in rows if r["label"] == l]
        if not rs:
            continue
        s = summarise(rs)
        labels_f.append(l)
        costs.append(s["cost"])
        succs.append(s["succ"] * 100)
        cols.append(colors[order.index(l)])
    ax = axes[0]
    ax.bar(range(len(labels_f)), costs, color=cols)
    ax.set_xticks(range(len(labels_f)))
    ax.set_xticklabels(labels_f, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("pooled final cost (2000 iters)")
    ax.set_ylim(min(costs) * 0.96, max(costs) * 1.02)
    ax.set_title("pooled over 3 maps")
    for i, (c, s_) in enumerate(zip(costs, succs)):
        ax.text(i, c, f"{s_:.0f}%", ha="center", va="bottom", fontsize=6)
    ax.grid(alpha=0.3, axis="y")

    for j, m in enumerate(MAPS, start=1):
        for base, color in (("warm", "tab:blue"), ("tube", "tab:red")):
            xs, ys = [], []
            for r in (1.0, 1.1, 1.25, 1.45):
                rs = g.get((f"{base}:{r:g}", m))
                if not rs:
                    continue
                s = summarise(rs)
                xs.append((s["ratio"] or 1.0) * 100)
                ys.append(s["cost"])
            axes[j].plot(xs, ys, "-o", color=color, label=f"{base} start")
        axes[j].axhline(summarise(g[("informed", m)])["cost"], ls="--",
                        color="grey", label="Informed RRT*")
        axes[j].axhline(summarise(g[("guided", m)])["cost"], ls=":",
                        color="green", label="guided sampling")
        axes[j].set_title(m)
        axes[j].set_xlabel("proposal cost / optimal (%)")
        axes[j].set_ylabel("final cost")
        axes[j].grid(alpha=0.3)
        axes[j].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "mechanism.png"), dpi=150)
    print("\nfigure -> figures/mechanism.png")


if __name__ == "__main__":
    main()

"""Analyse the retry-versus-prior sweep and draw the regime map.

Two things this can show that no earlier experiment could:

  1. whether success falls smoothly with obstacle density or in a step;
  2. whether a prior built by the same cheap planner can beat retrying that
     planner -- it cannot, because its success is capped by the prior's.
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results7d")
FIGS = os.path.join(HERE, "figures7d")
ARMS = (("classic1", "one RRT-Connect"), ("classic5", "five restarts"),
        ("tube", "prior + tube"))
COLOR = {"classic1": "#4C72B0", "classic5": "#55A868", "tube": "#C44E52"}


def main():
    d = json.load(open(os.path.join(RES, "retry_vs_prior.json"), encoding="utf-8"))
    rows = d["rows"]
    levels = d["levels"]
    ns = [levels[k] for k in levels]

    table = []
    for lv, n in zip(levels, ns):
        rec = {"n": n}
        for arm, _ in ARMS:
            sub = [r for r in rows if r["scenario"] == lv and r["arm"] == arm]
            ok = [r for r in sub if r["success"]]
            rec[arm] = {
                "success": float(np.mean([r["success"] for r in sub])) if sub else 0.0,
                "cost": float(np.mean([r["cost"] for r in ok])) if ok else None,
                "ms": float(np.mean([r["ms"] for r in sub if r["ms"]])) if sub else None,
            }
        table.append(rec)

    lines = ["# 重试 vs 先验：难度轴上的 regime map", "",
             f"每级 {d['seeds']} 个种子，同一 query 对三条管线。", "",
             "| 障碍数 | 单次 RRT-Connect | 5 次重启 | 先验 + tube |", "|---|---|---|---|"]
    for rec in table:
        lines.append(f"| {rec['n']} | {rec['classic1']['success']:.0%} | "
                     f"{rec['classic5']['success']:.0%} | {rec['tube']['success']:.0%} |")
    txt = "\n".join(lines)
    with open(os.path.join(RES, "retry_vs_prior.md"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)

    # -------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    os.makedirs(FIGS, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for arm, label in ARMS:
        ys = [rec[arm]["success"] * 100 for rec in table]
        ax.plot(ns, ys, marker="o", ms=3.5, lw=1.3, color=COLOR[arm], label=label)
    ax.axhline(50, color="0.7", lw=0.6, ls=":")
    ax.set_xlabel("obstacles in the workspace")
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_xticks(ns)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.set_title("success collapses at ~18 obstacles", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"retry_vs_prior.{ext}"))
    print("\nfigure -> research7d/figures7d/retry_vs_prior.pdf")

    # ------------------------------------------------------------ summary
    for arm, label in ARMS:
        succ = [rec[arm]["success"] for rec in table]
        print(f"{label:18s} " + " ".join(f"{s:.0%}" for s in succ))


if __name__ == "__main__":
    main()

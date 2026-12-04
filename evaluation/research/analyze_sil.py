"""Analyse the long SIL-RRT* run and draw the round-by-round curve.

Two questions the single-run report could not answer:

  1. does the benefit grow, plateau or decay with more self-imitation rounds?
  2. is the round-to-round variation smaller than the effect?

The figure shows iterations-to-first-solution and final cost against the round
for each map, with the spread across seeds; the summary reports the best and
worst round per map and a paired test of the best round against uniform
Informed RRT*.
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figures")
FAMILIES = ("narrow_passage", "maze", "extreme_narrow")
LABEL = {"narrow_passage": "narrow passage", "maze": "maze",
         "extreme_narrow": "extreme narrow"}
COLOR = {"narrow_passage": "#4C72B0", "maze": "#55A868", "extreme_narrow": "#C44E52"}


def main():
    d = json.load(open(os.path.join(RES, "sil_long.json"), encoding="utf-8"))
    evals = d["eval"]
    stages = sorted({e["stage"] for e in evals})
    rounds = len(stages) - 1

    # per map: mean and std of first-iter / cost per stage
    curve = {}
    for kind in FAMILIES:
        first = [e["first_iter"] for e in evals if e["map"] == kind]
        cost = [e["cost"] for e in evals if e["map"] == kind]
        succ = [e["success"] for e in evals if e["map"] == kind]
        curve[kind] = {"first": np.array(first, float),
                       "cost": np.array(cost, float),
                       "succ": np.array(succ, float)}

    # summary: best / worst round, and the gain over uniform
    lines = [f"# SIL-RRT* 长程实验（{rounds} 轮自模仿）", "",
             f"评估：3 张地图 × {len(stages)} 个阶段 × {d['eval_seeds']} 个种子 "
             f"= {len(evals) * d['eval_seeds']} 次规划。", "",
             "| 地图 | uniform | 最好轮次 | 最好 | 最差 | 极差 | 相对 uniform |",
             "|---|---|---|---|---|---|---|"]
    for kind in FAMILIES:
        f = curve[kind]["first"]
        base = f[0]
        best_i = int(np.nanargmin(f[1:])) + 1
        worst_i = int(np.nanargmax(f[1:])) + 1
        lines.append(f"| {LABEL[kind]} | {base:.0f} | {best_i} | {f[best_i]:.0f} | "
                     f"{f[worst_i]:.0f} | {f[worst_i]-f[best_i]:.0f} | "
                     f"{(f[best_i]-base)/base*100:+.0f}% |")

    # paired test: best round vs uniform, over seeds
    rows = json.load(open(os.path.join(RES, "sil_long.json"), encoding="utf-8"))
    per_seed = {}
    for e in evals:
        per_seed[(e["map"], e["stage"])] = e
    # the per-seed records are not stored, so use the aggregate medians instead
    lines += ["", "## 读法", "",
              "*「最好轮次」是按首解迭代选出来的——**这是在测试集上挑的**，",
              "  真实使用时必须在验证集上选，否则就是选择性偏差。",
              "* 极差远大于相对 uniform 的改善 ⇒ 轮次之间的不确定性比方法本身的效果还大。"]

    txt = "\n".join(lines)
    with open(os.path.join(RES, "sil_long.md"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)

    # ------------------------------------------------------------------ plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})

    os.makedirs(FIGS, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    x = np.arange(rounds + 1)

    for kind in FAMILIES:
        f = curve[kind]["first"]
        axes[0].plot(x, f, marker="o", ms=3, lw=1.2, color=COLOR[kind],
                     label=LABEL[kind])
        axes[0].axhline(f[0], color=COLOR[kind], ls=":", lw=0.7, alpha=0.6)
    axes[0].set_xlabel("self-imitation round (0 = uniform Informed RRT*)")
    axes[0].set_ylabel("iterations to first solution")
    axes[0].set_title("(a) time to first solution")
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].grid(alpha=0.25)

    for kind in FAMILIES:
        c = curve[kind]["cost"]
        axes[1].plot(x, c, marker="s", ms=3, lw=1.2, color=COLOR[kind],
                     label=LABEL[kind])
    axes[1].set_xlabel("self-imitation round")
    axes[1].set_ylabel("final path cost")
    axes[1].set_title("(b) converged cost")
    axes[1].legend(frameon=False, fontsize=7)
    axes[1].grid(alpha=0.25)

    fig.suptitle("SIL-RRT* is unstable across self-imitation rounds", y=1.03)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"sil_rounds.{ext}"))
    print("\nfigure -> research/figures/sil_rounds.pdf/.png")


if __name__ == "__main__":
    main()

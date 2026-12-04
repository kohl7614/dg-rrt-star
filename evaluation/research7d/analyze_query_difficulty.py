"""Correct analysis: query difficulty, and why a same-source prior cannot help.

The earlier regime map varied the obstacle count but re-drew the query at every
level, so the apparent "collapse at 18 obstacles" was one query per point.  This
replaces it with what the data actually support.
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
    d = json.load(open(os.path.join(RES, "query_difficulty.json"), encoding="utf-8"))
    rows = d["rows"]
    dens = d["densities"]

    stats = {}
    for n in dens:
        sub = [r for r in rows if r["n"] == n]
        rec = {}
        for arm, _ in ARMS:
            a = [r for r in sub if r["arm"] == arm]
            rec[arm] = float(np.mean([r["success"] for r in a]))
        hard = sorted({r["query"] for r in sub
                       if r["arm"] == "classic5" and not r["success"]})
        rec["hard"] = len(hard)
        if hard:
            for arm, _ in ARMS:
                a = [r["success"] for r in sub
                     if r["arm"] == arm and r["query"] in hard]
                rec["hard_" + arm] = float(np.mean(a))
        stats[n] = rec

    lines = ["# 难度到底由什么决定：query，不是障碍数", "",
             f"每个密度下随机抽 {d['queries']} 个 query，三条管线各跑一次。", "",
             "| 障碍数 | 单次 | 5 次重启 | 先验 + tube | 5 次重启失败的 query |",
             "|---|---|---|---|---|"]
    for n in dens:
        s = stats[n]
        lines.append(f"| {n} | {s['classic1']:.0%} | {s['classic5']:.0%} | "
                     f"{s['tube']:.0%} | {s['hard']}/{d['queries']} |")
    lines += ["", "## 在这些失败的 query 上", "",
              "| 障碍数 | 单次 | 5 次重启 | 先验 + tube |", "|---|---|---|---|"]
    for n in dens:
        s = stats[n]
        if "hard_classic1" in s:
            lines.append(f"| {n} | {s['hard_classic1']:.0%} | "
                         f"{s['hard_classic5']:.0%} | {s['hard_tube']:.0%} |")
    txt = "\n".join(lines)
    open(os.path.join(RES, "query_difficulty.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    os.makedirs(FIGS, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    x = np.arange(len(dens))
    w = 0.26
    for k, (arm, label) in enumerate(ARMS):
        ys = [stats[n][arm] * 100 for n in dens]
        axes[0].bar(x + (k - 1) * w, ys, w, color=COLOR[arm], label=label)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{n} obstacles" for n in dens])
    axes[0].set_ylabel("success (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("(a) over random queries", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6.5)

    for k, (arm, label) in enumerate(ARMS):
        ys = [stats[n].get(f"hard_{arm}", 0) * 100 for n in dens]
        axes[1].bar(x + (k - 1) * w, ys, w, color=COLOR[arm], label=label)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{n} obstacles" for n in dens])
    axes[1].set_ylabel("success (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("(b) where five restarts fail", fontsize=8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"query_difficulty.{ext}"))
    print("\nfigure -> research7d/figures7d/query_difficulty.pdf")


if __name__ == "__main__":
    main()

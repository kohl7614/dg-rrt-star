"""Analyse the equal-time comparison."""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results7d")
FIGS = os.path.join(HERE, "figures7d")
ARMS = ("cheap+4k", "cheap+12k", "ref+4k")
LABELS = {"cheap+4k": "cheap prior + 4k iters",
          "cheap+12k": "cheap prior + 12k iters",
          "ref+4k": "good prior + 4k iters"}


def load():
    with open(os.path.join(RESULTS, "equal_time.json"), encoding="utf-8") as f:
        rows = json.load(f)
    with open(os.path.join(RESULTS, "equal_time_refs.json"), encoding="utf-8") as f:
        refs = json.load(f)
    return rows, refs


def summarise(rs, runs_per_scenario=30):
    ok = [r for r in rs if r["success"] and r.get("cost_short") is not None]
    cost = np.array([r["cost_short"] for r in ok]) if ok else np.array([])
    refine = np.array([r["refine_ms"] for r in ok]) if ok else np.array([])
    prior_ms = np.array([r["prior_ms"] for r in rs if r.get("prior_ms") is not None])
    build = np.array([r["build_ms"] for r in rs if r.get("build_ms") is not None])
    build_amort = build.mean() / runs_per_scenario if build.size else 0.0
    return {
        "n": len(rs),
        "succ": len(ok) / len(rs) if rs else float("nan"),
        "cost": float(cost.mean()) if cost.size else float("nan"),
        "cost_std": float(cost.std()) if cost.size else float("nan"),
        "refine_s": float(refine.mean()) / 1000.0 if refine.size else float("nan"),
        "prior_s": float(prior_ms.mean()) / 1000.0 if prior_ms.size else 0.0,
        "build_amort_s": float(build_amort) / 1000.0,
    }


def wilcoxon_p(a, b, key="cost_short"):
    ka = {(r["scenario"], r["seed"]): r[key] for r in a
          if r["success"] and r.get(key) is not None}
    kb = {(r["scenario"], r["seed"]): r[key] for r in b
          if r["success"] and r.get(key) is not None}
    keys = sorted(ka.keys() & kb.keys())
    if len(keys) < 8:
        return None, len(keys)
    from scipy.stats import wilcoxon
    try:
        _, p = wilcoxon([ka[k] for k in keys], [kb[k] for k in keys])
        return float(p), len(keys)
    except ValueError:
        return 1.0, len(keys)


def main():
    rows, refs = load()
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)

    out = ["# 等时间预算对比：算力该花在先验上还是迭代上？\n",
           f"_{len(rows)} runs = 6 scenarios × 3 arms × 30 seeds_\n",
           "参考先验由「长 RRT\\*（12k）+ 短化」构建，每个场景构建一次并在 30 个 seed 间复用。\n"]

    out.append("## 各方案的总账\n")
    out.append("| 方案 | 成功率 | 最终代价 | 精修耗时 | 先验获取 | 摊销后总耗时 | 单次总耗时 |")
    out.append("|---|---|---|---|---|---|---|")
    stats = {}
    for a in ARMS:
        d = summarise(by[a])
        stats[a] = d
        per_query = d["refine_s"] + d["prior_s"] + d["build_amort_s"] * 30
        reused = d["refine_s"] + d["prior_s"] + d["build_amort_s"]
        out.append(f"| {LABELS[a]} | {d['succ']:.0%} | {d['cost']:.2f} ± {d['cost_std']:.2f} | "
                   f"{d['refine_s']:.2f} s | {d['prior_s']:.3f} s | {reused:.2f} s | "
                   f"{per_query:.2f} s |")

    out.append("\n## 关键对比\n")
    p, n = wilcoxon_p(by["ref+4k"], by["cheap+12k"])
    dc = (stats["ref+4k"]["cost"] - stats["cheap+12k"]["cost"]) / stats["cheap+12k"]["cost"] * 100
    out.append(f"- **好先验 + 4k**（{stats['ref+4k']['cost']:.2f}） vs "
               f"**便宜先验 + 12k**（{stats['cheap+12k']['cost']:.2f}）："
               f"{dc:+.1f}%，Wilcoxon p = "
               f"{('%.4f' % p) if p is not None else '样本不足'}（n={n}）")
    t_ref = stats["ref+4k"]["refine_s"] + stats["ref+4k"]["build_amort_s"]
    t_ch = stats["cheap+12k"]["refine_s"] + stats["cheap+12k"]["prior_s"]
    out.append(f"- 摊销后耗时：好先验 {t_ref:.2f} s vs 便宜先验 12k {t_ch:.2f} s")
    out.append(f"- 便宜先验 + 4k 只需 {stats['cheap+4k']['refine_s'] + stats['cheap+4k']['prior_s']:.2f} s "
               f"，代价 {stats['cheap+4k']['cost']:.2f}")

    # per-scenario
    out.append("\n## 分场景\n")
    out.append("| 场景 | " + " | ".join(LABELS[a] for a in ARMS) + " |")
    out.append("|---" * (len(ARMS) + 1) + "|")
    for s in sorted({r["scenario"] for r in rows}):
        cells = []
        for a in ARMS:
            rs = [r for r in by[a] if r["scenario"] == s]
            d = summarise(rs)
            cells.append(f"{d['cost']:.2f} ({d['succ']:.0%})")
        out.append(f"| {s} | " + " | ".join(cells) + " |")

    txt = "\n".join(out)
    with open(os.path.join(HERE, "report_equal_time.md"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    xs, ys, labels = [], [], []
    for a in ARMS:
        d = stats[a]
        xs.append(d["refine_s"] + d["prior_s"] + d["build_amort_s"])
        ys.append(d["cost"])
        labels.append(LABELS[a])
    axes[0].scatter(xs, ys, s=90, c=["tab:blue", "tab:orange", "tab:green"])
    for x, y, lb in zip(xs, ys, labels):
        axes[0].annotate(lb, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
    axes[0].set_xlabel("wall clock per query, amortised (s)")
    axes[0].set_ylabel("shortened path cost (rad)")
    axes[0].set_title("cost vs time")
    axes[0].grid(alpha=0.3)

    axes[1].bar(range(len(ARMS)), [stats[a]["cost"] for a in ARMS],
                color=["tab:blue", "tab:orange", "tab:green"])
    axes[1].set_xticks(range(len(ARMS)))
    axes[1].set_xticklabels([LABELS[a] for a in ARMS], rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("shortened cost (rad)")
    axes[1].set_title("final path cost")
    for i, a in enumerate(ARMS):
        axes[1].text(i, stats[a]["cost"], f"{stats[a]['cost']:.2f}",
                     ha="center", va="bottom", fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "equal_time.png"), dpi=150)
    print("\nfigure -> figures7d/equal_time.png")


if __name__ == "__main__":
    main()

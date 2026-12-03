"""Reproduction analysis: Neural RRT* (with the authors' U-Net pipeline) against RRT*.

Both result files come from the authors' own ``eval_planning_2d.py`` on their own
regenerated benchmark, so the planner code, collision checker and scenes are
theirs; this script only reads the pickles and applies this project's statistics.

Metric definitions matter here.  ``result`` is the list of best-path costs that
the planner records at each iteration, and it keeps growing *after* the first
solution in the U-Net variant.  So:

    first_finite_index(result)   -> iterations to the first solution
    result[first_finite_index]   -> cost of that first solution
    result[-1]                   -> cost after the extra optimisation budget

Using ``len(result)`` instead would silently report the recording length as the
first-solution iteration count -- an error that was caught during this analysis.

Usage:  python research/repro_nirrt_compare.py
"""

from __future__ import annotations

import json
import os
import pickle

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "external", "nirrt_star", "results", "evaluation", "2d")
OUT_JSON = os.path.join(HERE, "results", "nirrt_reproduction.json")
OUT_MD = os.path.join(HERE, "results", "nirrt_reproduction.md")

FILES = {
    "rrt": ("RRT*", "random_2d-rrt_star-none-30.pickle"),
    "irrt": ("Informed RRT*", "random_2d-irrt_star-none-60.pickle"),
    "nrrt": ("Neural RRT* + UNet", "random_2d-nrrt_star-unet-30.pickle"),
}
N_BOOT = 10_000
RNG = np.random.default_rng(3)


def load(fname):
    path = os.path.join(RES, fname)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    first, c0, cf = [], [], []
    for e in data:
        arr = np.asarray(e.get("result") or [], dtype=float)
        fin = np.where(np.isfinite(arr))[0]
        if len(fin) == 0:
            first.append(np.nan); c0.append(np.nan); cf.append(np.nan)
            continue
        i = int(fin[0])
        first.append(float(i)); c0.append(float(arr[i])); cf.append(float(arr[-1]))
    return np.array(first), np.array(c0), np.array(cf)


def paired(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 8:
        return None
    a, b = x[m], y[m]
    rel = a / b - 1.0
    idx = RNG.integers(0, len(rel), size=(N_BOOT, len(rel)))
    lo, hi = np.percentile(rel[idx].mean(axis=1), [2.5, 97.5])
    try:
        p = float(wilcoxon(a, b).pvalue)
    except ValueError:
        p = 1.0
    return {"n": int(m.sum()), "pct": float(rel.mean() * 100),
            "lo": float(lo * 100), "hi": float(hi * 100), "p": p,
            "a": float(a.mean()), "b": float(b.mean())}


def main():
    data = {k: load(f) for k, (_, f) in FILES.items()}
    have = {k: v for k, v in data.items() if v is not None}
    if "nrrt" not in have:
        print("Neural RRT* results not found; have:", sorted(have))
        return

    rows, tests = [], []
    for k, v in have.items():
        name = FILES[k][0]
        rows.append((name, len(v[0]), np.nanmean(v[0]), np.nanmedian(v[0]),
                     np.nanmean(v[1]), np.nanmean(v[2])))
        print(f"{name:18s} n={len(v[0]):3d} first={np.nanmean(v[0]):6.0f} "
              f"(median {np.nanmedian(v[0]):4.0f})  init_cost={np.nanmean(v[1]):6.1f}  "
              f"final_cost={np.nanmean(v[2]):6.1f}")

    comparisons = [
        ("nrrt", "rrt", 0, "首解迭代"), ("nrrt", "rrt", 1, "首解代价"),
        ("nrrt", "rrt", 2, "最终代价"),
        ("nrrt", "irrt", 0, "首解迭代（对 Informed）"),
    ]
    print()
    for a, b, i, label in comparisons:
        if a not in have or b not in have:
            continue
        r = paired(have[a][i], have[b][i][:len(have[a][i])])
        if r is None:
            continue
        r.update({"label": label, "a_name": FILES[a][0], "b_name": FILES[b][0]})
        tests.append(r)
        print(f"{label:22s} {r['pct']:+6.1f}%  [{r['lo']:+.1f}, {r['hi']:+.1f}]  "
              f"p={r['p']:.4f}   ({r['a']:.1f} vs {r['b']:.1f})")

    lines = ["# 复现结果：Neural RRT\\*（作者 U-Net 流水线）vs RRT\\*", "",
             "数据来自作者自己的 `eval_planning_2d.py` 与本文自建的 224×224 基准"
             "（240/40/60 场景，240 条 A\\* 参考路径）。", "",
             "| 规划器 | n | 首解迭代（均值）| 中位 | 首解代价 | 最终代价 |",
             "|---|---|---|---|---|---|"]
    for name, n, f, med, c0, cf in rows:
        lines.append(f"| {name} | {n} | {f:.0f} | {med:.0f} | {c0:.1f} | {cf:.1f} |")
    lines += ["", "## 配对比较", "", "| 指标 | 变化 | 95% CI | p |", "|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['label']} | {t['pct']:+.1f}% | "
                     f"[{t['lo']:+.1f}, {t['hi']:+.1f}]% | {t['p']:.4f} |")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"per_method": [{"name": r[0], "n": r[1], "first_iter": r[2],
                                   "median_first_iter": r[3], "initial_cost": r[4],
                                   "final_cost": r[5]} for r in rows],
                   "tests": tests}, f, indent=2)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwritten -> {OUT_MD}")


if __name__ == "__main__":
    main()

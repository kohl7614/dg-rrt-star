"""Scene-clustered inference for the 7-DOF claims.

The pooled comparisons treat 180 (scene, seed) pairs as independent. They are not:
the sampling unit is the scene and there are six of them. This recomputes the
paper's 7-DOF cost claims with the scene as the unit:

  * per-scene mean difference and its range;
  * a sign test across scenes (how many go the same way);
  * a scene-clustered bootstrap: resample the six scenes with replacement, take
    the pooled mean difference within the resample, and report the interval.

If the clustered interval is wider than the pooled one, the pooled claim was
over-confident, which is exactly what the review suspected.
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import binomtest

BASE = r"D:\Harness\阅读科研项目\repo\evaluation"
R7 = os.path.join(BASE, "research7d", "results7d")
OUT = os.path.join(BASE, "paper", "stats_scene_clustered.md")
BOOT = 10000


def load(p):
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    if isinstance(d, dict):
        for k in ("runs", "rows"):
            if k in d:
                return d[k]
        return d
    return d


def main():
    rng = np.random.default_rng(424242)
    cls = load(os.path.join(R7, "classical_baseline.json"))
    ref = load(os.path.join(R7, "refine_classical.json"))

    tube = {(r["scenario"], r["seed"]): r["cost_short"] for r in cls
            if r["arm"] == "tube" and r["success"]}
    heavy = {(r["scenario"], r["seed"]): r["cost_short"] for r in cls
             if r["arm"] == "classical_heavy" and r["success"]}
    refined = {(r["scenario"], r["seed"]): r["cost_refined"] for r in ref
               if r["success"] and r.get("cost_refined")}

    comparisons = [
        ("prior+tube vs classical_heavy", tube, heavy),
        ("refined classical vs prior+tube", refined, tube),
        ("refined classical vs classical_heavy", refined, heavy),
    ]

    lines = ["# 场景聚类的推断（7-DOF）", "",
             "每个场景 30 个种子。池化比较把 180 对当独立样本；这里把**场景**当抽样单位。", "",
             "| 比较 | 场景数 | 每场景均值差 | 同向场景 | 符号检验 p | 池化 95% CI | 聚类 95% CI |",
             "|---|---|---|---|---|---|---|"]
    detail = []
    for label, a, b in comparisons:
        scenes = sorted({k[0] for k in set(a) & set(b)})
        per_scene, pooled = {}, []
        for sc in scenes:
            ks = [k for k in set(a) & set(b) if k[0] == sc]
            d = np.array([a[k] - b[k] for k in ks], float)
            per_scene[sc] = float(d.mean())
            pooled.extend(d.tolist())
        pooled = np.array(pooled, float)
        p_boot = np.array([rng.choice(pooled, len(pooled), replace=True).mean()
                           for _ in range(BOOT)])
        ci_pool = np.percentile(p_boot, [2.5, 97.5])

        pv = np.array([per_scene[s] for s in scenes], float)
        c_boot = np.empty(BOOT)
        for i in range(BOOT):
            idx = rng.integers(0, len(scenes), len(scenes))
            c_boot[i] = pv[idx].mean()
        ci_clu = np.percentile(c_boot, [2.5, 97.5])

        neg = int(np.sum(pv < 0))
        k = max(neg, len(scenes) - neg)
        sign_p = binomtest(k, len(scenes), 0.5).pvalue
        lines.append(f"| {label} | {len(scenes)} | {pv.mean():+.3f} | "
                     f"{neg}/{len(scenes)} 负 | {sign_p:.3f} | "
                     f"[{ci_pool[0]:+.3f}, {ci_pool[1]:+.3f}] | "
                     f"[{ci_clu[0]:+.3f}, {ci_clu[1]:+.3f}] |")
        detail.append({"comparison": label, "per_scene": per_scene,
                       "pooled_mean": float(pooled.mean()),
                       "ci_pooled": [float(x) for x in ci_pool],
                       "ci_clustered": [float(x) for x in ci_clu],
                       "sign_p": float(sign_p), "negative_scenes": neg})

    lines += ["", "## 每场景均值差", "", "| 场景 | " +
              " | ".join(c[0].split(" vs ")[0][:14] for c in comparisons) + " |",
              "|---|" + "---|" * len(comparisons)]
    scenes = sorted({s for d in detail for s in d["per_scene"]})
    for sc in scenes:
        row = [f"{d['per_scene'].get(sc, float('nan')):+.2f}" for d in detail]
        lines.append(f"| {sc} | " + " | ".join(row) + " |")

    txt = "\n".join(lines)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)
    json.dump(detail, open(os.path.join(BASE, "paper", "stats_scene_clustered.json"),
                           "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()

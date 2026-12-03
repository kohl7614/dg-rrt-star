"""Paired comparison of the four path metrics (tube vs each baseline).

The pooled means in run_metrics.py are computed over different success sets, so
they cannot be compared directly.  This script pairs by (scene, seed) on seeds
where both arms succeed, bootstraps the mean relative difference and applies
Holm correction over the metric x baseline family.
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R7 = os.path.join(HERE, "results7d")
METRICS = ("length", "smooth", "duration", "clearance")
LABEL = {"length": "路径长度", "smooth": "平滑度 (越小越好)",
         "duration": "时间参数化时长", "clearance": "避障裕度 (越大越好)"}
N_BOOT = 10_000
RNG = np.random.default_rng(7)


def boot(x, y):
    d = x / y - 1.0
    idx = RNG.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean() * 100), float(np.percentile(m, 2.5) * 100), \
        float(np.percentile(m, 97.5) * 100)


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    rows = json.load(open(os.path.join(R7, "path_metrics.json"), encoding="utf-8"))
    ok = {(r["scene"], r["seed"], r["arm"]): r for r in rows if r.get("success")}

    cells = []
    for base in ("classical_heavy", "informed"):
        for m in METRICS:
            xs, ys = [], []
            for (sc, seed, arm) in list(ok):
                if arm != "tube":
                    continue
                b = ok.get((sc, seed, base))
                if b is None:
                    continue
                xs.append(ok[(sc, seed, "tube")][m])
                ys.append(b[m])
            if len(xs) < 8:
                continue
            eff, lo, hi = boot(np.array(xs), np.array(ys))
            from scipy.stats import wilcoxon
            try:
                p = float(wilcoxon(xs, ys).pvalue)
            except ValueError:
                p = 1.0
            cells.append({"base": base, "metric": m, "n": len(xs),
                          "eff": eff, "lo": lo, "hi": hi, "p": p})
    for c, a in zip(cells, holm([c["p"] for c in cells])):
        c["p_adj"] = a

    lines = ["# 指标依赖检验：先验+tube 相对基线", "",
             f"配对 (scene, seed)，仅用两臂都成功的种子；bootstrap {N_BOOT} 次；"
             f"Holm 校正覆盖 {len(cells)} 项。", "",
             "| 基线 | 指标 | n | tube 相对变化 | 95% CI | p | Holm p | 判定 |",
             "|---|---|---|---|---|---|---|---|"]
    for c in sorted(cells, key=lambda z: (z["base"], z["metric"])):
        better = (c["eff"] < 0) if c["metric"] != "clearance" else (c["eff"] > 0)
        verdict = ("**tube 更好**" if better else "**tube 更差**") \
            if c["p_adj"] < 0.05 else "无差异"
        lines.append(f"| {c['base']} | {LABEL[c['metric']]} | {c['n']} | "
                     f"{c['eff']:+.1f}% | [{c['lo']:+.1f}, {c['hi']:+.1f}]% | "
                     f"{c['p']:.4f} | {c['p_adj']:.4f} | {verdict} |")

    out = os.path.join(R7, "metric_dependence.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()

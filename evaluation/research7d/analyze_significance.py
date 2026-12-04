"""Paired bootstrap confidence intervals and multiple-comparison correction.

The review flagged two statistical problems:

  * every claim is a point estimate (p-values only, no intervals);
  * roughly twenty tests are run across the paper without any correction, and at
    least one headline comparison sits at p = 0.050.

This script recomputes every comparison the paper makes with:

  * a paired percentile bootstrap (10 000 resamples) over the (scenario, seed)
    pairs where both methods are defined, for both the cost difference and the
    success-rate difference;
  * Holm-Bonferroni adjustment across the whole family of tests.

Output: ``results7d/significance.md`` -- one row per comparison, with the
effect, its 95% CI, the raw p, the adjusted p and a verdict.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
R7 = os.path.join(HERE, "results7d")
R2 = os.path.join(HERE, "..", "research", "results")

N_BOOT = 10_000
RNG = np.random.default_rng(12345)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- extraction
def pairs_cost(rows_a, rows_b, key_a, key_b, id_keys=("scenario", "seed")):
    """Paired (a, b) cost values where both entries exist."""
    A = {tuple(r[k] for k in id_keys): (r.get(key_a) if isinstance(r.get(key_a), (int, float))
                                        else (r.get(key_a) or {}).get("cost"))
         for r in rows_a}
    B = {tuple(r[k] for k in id_keys): (r.get(key_b) if isinstance(r.get(key_b), (int, float))
                                        else (r.get(key_b) or {}).get("cost"))
         for r in rows_b}
    ks = [k for k in A.keys() & B.keys()
          if isinstance(A[k], (int, float)) and isinstance(B[k], (int, float))]
    return np.array([A[k] for k in ks]), np.array([B[k] for k in ks])


def pairs_success(rows_a, rows_b, key_a, key_b, id_keys=("scenario", "seed")):
    A = {tuple(r[k] for k in id_keys): (r.get(key_a) if isinstance(r.get(key_a), bool)
                                        else bool((r.get(key_a) or {}).get("success")))
         for r in rows_a}
    B = {tuple(r[k] for k in id_keys): (r.get(key_b) if isinstance(r.get(key_b), bool)
                                        else bool((r.get(key_b) or {}).get("success")))
         for r in rows_b}
    ks = list(A.keys() & B.keys())
    return np.array([A[k] for k in ks], float), np.array([B[k] for k in ks], float)


# ---------------------------------------------------------------- statistics
def boot_ci(x: np.ndarray, y: np.ndarray, stat="mean_diff", n=N_BOOT):
    """Paired percentile bootstrap of the mean difference (x - y)."""
    d = x - y
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = RNG.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 8:
        return float("nan")
    try:
        return float(wilcoxon(x, y).pvalue)
    except ValueError:
        return 1.0


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> float:
    oa = int(np.sum((a == 1) & (b == 0)))
    ob = int(np.sum((b == 1) & (a == 0)))
    if oa + ob == 0:
        return 1.0
    return float(binomtest(oa, oa + ob, 0.5).pvalue)


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- comparisons
def build_comparisons() -> List[dict]:
    out = []

    def add(name, x, y, kind, note=""):
        if len(x) == 0:
            return
        if kind == "cost":
            d, lo, hi = boot_ci(np.asarray(x), np.asarray(y))
            p = wilcoxon_p(np.asarray(x), np.asarray(y))
            rel = d / float(np.mean(y)) * 100 if np.mean(y) else float("nan")
            out.append({"name": name, "kind": "cost", "n": len(x), "effect": rel,
                        "ci_lo": lo / float(np.mean(y)) * 100,
                        "ci_hi": hi / float(np.mean(y)) * 100, "p": p, "note": note})
        else:
            d, lo, hi = boot_ci(np.asarray(x), np.asarray(y))
            p = mcnemar_p(np.asarray(x), np.asarray(y))
            out.append({"name": name, "kind": "success", "n": len(x),
                        "effect": d * 100, "ci_lo": lo * 100, "ci_hi": hi * 100,
                        "p": p, "note": note})

    # --- 7-DOF strong baseline (table 4) ---------------------------------
    cl = load(os.path.join(R7, "classical_baseline.json"))
    by = {}
    for arm in ("classical_light", "classical_heavy", "informed", "tube"):
        by[arm] = [r for r in cl if r["arm"] == arm]
    for arm, label in (("classical_light", "RRT-Connect+shortcut vs prior+tube"),
                       ("classical_heavy", "RRT-Connect x5+shortcut vs prior+tube"),
                       ("informed", "Informed RRT* vs prior+tube")):
        x, y = pairs_cost(by[arm], by["tube"], "cost_short", "cost_short")
        add(label, x, y, "cost")
        xs, ys = pairs_success(by[arm], by["tube"], "success", "success")
        add(label + " [success]", xs, ys, "success")

    # --- budget split (table 6) ------------------------------------------
    et = load(os.path.join(R7, "equal_time.json"))
    eb = {a: [r for r in et if r["arm"] == a] for a in ("cheap+4k", "cheap+12k", "ref+4k")}
    x, y = pairs_cost(eb["cheap+12k"], eb["cheap+4k"], "cost_short", "cost_short")
    add("12k iters vs 4k iters (same prior)", x, y, "cost")
    x, y = pairs_cost(eb["ref+4k"], eb["cheap+4k"], "cost_short", "cost_short")
    add("expensive prior vs cheap prior (both 4k)", x, y, "cost")

    # --- public benchmark (table 9) --------------------------------------
    mv = load(os.path.join(R2, "movingai_runs.json"))
    mb = {m: [dict(r, scenario=r["case"]) for r in mv if r["method"] == m]
          for m in ("rrt", "informed", "oracle", "corridor", "random")}
    for m, label in (("oracle", "oracle prior vs Informed [first iter]"),
                     ("corridor", "corridor prior vs Informed [first iter]")):
        x, y = pairs_cost(mb[m], mb["informed"], "first_iter", "first_iter")
        add(label, x, y, "cost")
    for m, label in (("oracle", "oracle prior vs Informed [cost]"),
                     ("corridor", "corridor prior vs Informed [cost]")):
        x, y = pairs_cost(mb[m], mb["informed"], "cost", "cost")
        add(label, x, y, "cost")

    # --- prior content (table 5) -----------------------------------------
    pa = load(os.path.join(R7, "prior_ablation.json"))
    pb = {v: [r for r in pa if r["variant"] == v] for v in ("tube_own", "tube_other")}
    x, y = pairs_cost(pb["tube_other"], pb["tube_own"], "cost_short", "cost_short")
    add("another query's prior vs own prior", x, y, "cost")

    # --- insurance (tables 8, 10) ----------------------------------------
    ins = load(os.path.join(R7, "insurance_suite.json"))
    x, y = pairs_success(ins["runs"], ins["runs"], "classical", "exp")
    add("classical vs expensive prior [success]", x, y, "success")
    x, y = pairs_cost(ins["runs"], ins["runs"], "classical", "exp")
    add("classical vs expensive prior [cost, common successes]", x, y, "cost")

    pv = load(os.path.join(R7, "premium_vs_retries.json"))["runs"]
    xs, ys = pairs_success(pv, pv, "budgeted", "prior")
    add("equal-budget retries vs prior [success]", xs, ys, "success")
    xs, ys = pairs_success(pv, pv, "budgeted", "cheap")
    add("equal-budget retries vs 5 restarts [success]", xs, ys, "success")
    return out


def main():
    comps = build_comparisons()
    raw = [c["p"] for c in comps]
    adj = holm(raw)
    for c, a in zip(comps, adj):
        c["p_adj"] = a

    lines = ["# 显著性重算：95% bootstrap CI 与 Holm 校正\n",
             f"配对 bootstrap {N_BOOT} 次；Holm-Bonferroni 校正覆盖全部 {len(comps)} 项检验。\n",
             "| 比较 | 类型 | n | 效应 | 95% CI | p | p(Holm) | 判定 |",
             "|---|---|---|---|---|---|---|---|"]
    for c in sorted(comps, key=lambda z: z["p"]):
        unit = "pp" if c["kind"] == "success" else "%"
        eff = f"{c['effect']:+.1f}{unit}"
        ci = f"[{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}]{unit}"
        if c["p_adj"] < 0.001:
            v = "**成立**"
        elif c["p_adj"] < 0.05:
            v = "成立"
        elif c["p"] < 0.05:
            v = "**校正后不成立**"
        else:
            v = "不显著"
        lines.append(f"| {c['name']} | {c['kind']} | {c['n']} | {eff} | {ci} | "
                     f"{c['p']:.4f} | {c['p_adj']:.4f} | {v} |")

    demoted = [c for c in comps if c["p"] < 0.05 <= c["p_adj"]]
    lines.append("\n## 校正后被降级的结论\n")
    if demoted:
        for c in demoted:
            lines.append(f"- **{c['name']}**：原始 p = {c['p']:.4f} → Holm p = "
                         f"{c['p_adj']:.4f}，效应 {c['effect']:+.1f}"
                         f"{'pp' if c['kind'] == 'success' else '%'}，"
                         f"CI [{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}]")
    else:
        lines.append("- 无")

    out = os.path.join(R7, "significance.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()

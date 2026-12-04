"""Unified statistics: one table of every test, plus equivalence tests.

The review found two problems with the paper's inference:

  * "17 tests" was the size of one auxiliary family; the real count is far
    larger, and different sections corrected within different families;
  * several "no difference" claims rest on a non-significant test, which is not
    evidence of equivalence.

This script fixes both mechanically:

  1. every comparison the paper makes is recomputed from the per-run records and
     written into ONE table with its family, n, raw p and adjusted p;
  2. within each family, Benjamini-Hochberg; the pre-declared primary family
     gets Holm as well;
  3. for the claims of the form "X is the same as Y", a TOST against a declared
     smallest effect size of interest (SESOI) is reported instead of a null.

SESOI = 5% of the comparator mean, declared before looking at any result: it is
the scale at which the paper's own claims live (the effects it argues about are
3-25%).
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu

BASE = r"D:\Harness\阅读科研项目\repo\evaluation"
R7 = os.path.join(BASE, "research7d", "results7d")
R2 = os.path.join(BASE, "research", "results")
OUT = os.path.join(BASE, "paper", "stats_unified.md")
SESOI = 0.05
BOOT = 10000


def load(p):
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    if isinstance(d, dict):
        for k in ("runs", "rows"):
            if k in d:
                return d[k]
    return d


def paired(a, b, rng, sesoi_frac=SESOI):
    """Paired comparison: mean diff, bootstrap CI, Wilcoxon, TOST verdict."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 3:
        return None
    d = a - b
    obs = float(d.mean())
    boots = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lo90, hi90 = np.percentile(boots, [5, 95])
    try:
        p = float(wilcoxon(a, b).pvalue)
    except ValueError:
        p = 1.0
    margin = sesoi_frac * float(np.mean(np.abs(b)))
    equivalent = (lo90 > -margin) and (hi90 < margin)
    return {"n": int(len(a)), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "diff": obs, "rel": obs / float(np.mean(np.abs(b))) if b.mean() else np.nan,
            "ci": (float(lo), float(hi)), "ci90": (float(lo90), float(hi90)),
            "p": p, "margin": margin, "equivalent": bool(equivalent)}


def main():
    rng = np.random.default_rng(20261205)
    tests = []          # (family, label, stats)

    # ---------------------------------------------------- primary: 7-DOF cost
    cls = load(os.path.join(R7, "classical_baseline.json"))
    def arm(rows, name):
        return {(r["scenario"], r["seed"]): r for r in rows if r["arm"] == name}
    tube = arm(cls, "tube")
    heavy = arm(cls, "classical_heavy")
    keys = sorted(set(tube) & set(heavy))
    ok = [k for k in keys if tube[k]["success"] and heavy[k]["success"]]
    st = paired([tube[k]["cost_short"] for k in ok],
                [heavy[k]["cost_short"] for k in ok], rng)
    tests.append(("primary", "prior+tube vs classical_heavy (cost)", st))

    # ------------------------------------------------- decisive baseline
    ref = {(r["scenario"], r["seed"]): r for r in
           load(os.path.join(R7, "refine_classical.json"))
           if r["success"] and r.get("cost_refined")}
    keys = sorted(set(ref) & set(tube))
    ok = [k for k in keys if tube[k]["success"]]
    if ok:
        st = paired([ref[k]["cost_refined"] for k in ok],
                    [tube[k]["cost_short"] for k in ok], rng)
        tests.append(("primary", "refined classical vs prior+tube (cost)", st))
        st = paired([ref[k]["cost_refined"] for k in ok],
                    [ref[k]["cost_classical"] for k in ok], rng)
        tests.append(("primary", "refined classical vs classical_heavy (cost)", st))

    # ------------------------------------------------------ metric battery
    pm = load(os.path.join(R7, "path_metrics.json"))
    if pm and "scene" in pm[0]:
        arm_names = sorted({r["arm"] for r in pm})
        base_arm = "classical_heavy" if "classical_heavy" in arm_names else None
        if base_arm:
            for arm_name in arm_names:
                if "tube" not in arm_name:
                    continue
                for metric in ("length", "smooth", "duration", "clearance"):
                    a = {(r["scene"], r["seed"]): r.get(metric) for r in pm
                         if r["arm"] == arm_name and r.get("success")}
                    b = {(r["scene"], r["seed"]): r.get(metric) for r in pm
                         if r["arm"] == base_arm and r.get("success")}
                    ks = sorted(set(a) & set(b))
                    if len(ks) < 5:
                        continue
                    st = paired([a[k] for k in ks], [b[k] for k in ks], rng)
                    if st:
                        tests.append(("metrics", f"{arm_name} vs {base_arm}: {metric}", st))

    # ------------------------------------------------------------- BIT*
    bs = load(os.path.join(R7, "bitstar_baseline.json"))
    ok = [r for r in bs if r.get("prior") and r["bitstar"]["success"] and r["tube"]["success"]]
    if ok:
        st = paired([r["bitstar"]["cost"] for r in ok],
                    [r["tube"]["cost"] for r in ok], rng)
        tests.append(("baselines", "BIT* vs prior+tube (cost)", st))

    # ------------------------------------------------ prior vs restart (2D)
    for iters in (200, 300, 500):
        p = os.path.join(R2, f"prior_vs_restart_{iters}_q40.json")
        if not os.path.exists(p):
            continue
        rows = load(p)
        for kind in sorted({r["kind"] for r in rows}):
            a = {r["query"]: r["success"] for r in rows
                 if r["kind"] == kind and r["arm"] == "informed"}
            b = {r["query"]: r["success"] for r in rows
                 if r["kind"] == kind and r["arm"] == "learned"}
            ks = sorted(set(a) & set(b))
            if len(ks) < 5:
                continue
            diffs = [float(b[k]) - float(a[k]) for k in ks]
            nz = [d for d in diffs if d != 0]
            from scipy.stats import binomtest
            pv = (binomtest(sum(1 for d in nz if d > 0), len(nz), 0.5).pvalue
                  if nz else 1.0)
            tests.append(("2d_success",
                          f"learned vs uniform success, {kind}, {iters} iters",
                          {"n": len(ks), "mean_a": float(np.mean([a[k] for k in ks])),
                           "mean_b": float(np.mean([b[k] for k in ks])),
                           "diff": float(np.mean(diffs)),
                           "rel": float(np.mean(diffs)) / max(np.mean([a[k] for k in ks]), 1e-9),
                           "ci": (np.nan, np.nan), "ci90": (np.nan, np.nan),
                           "p": float(pv), "margin": np.nan, "equivalent": None}))

    # -------------------------------------------------------- adjust
    fam = {}
    for f, label, st in tests:
        if st:
            fam.setdefault(f, []).append(st)
    for f, lst in fam.items():
        ps = [s["p"] for s in lst]
        # Benjamini-Hochberg
        order = np.argsort(ps)
        m = len(ps)
        bh = np.empty(m)
        prev = 1.0
        for rank in range(m - 1, -1, -1):
            i = order[rank]
            prev = min(prev, ps[i] * m / (rank + 1))
            bh[i] = prev
        for i, s in enumerate(lst):
            s["p_bh"] = float(bh[i])
        if f == "primary":
            for i, s in enumerate(lst):
                order2 = np.argsort(ps)
                rank = int(np.where(order2 == i)[0][0])
                s["p_holm"] = float(min(1.0, ps[i] * (m - rank)))

    # -------------------------------------------------------- write
    lines = ["# 统一统计表", "",
             f"所有比较从逐次记录重算；SESOI = 比较臂均值的 {SESOI:.0%}"
             "（先于看结果声明）。族内 BH-FDR；主族另报 Holm。", "",
             "| 族 | 比较 | n | A | B | 差异 | 95% CI | p | p_BH | 等价 (TOST) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for f, label, s in tests:
        if not s:
            continue
        ci = s["ci"]
        cis = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if np.isfinite(ci[0]) else "—"
        eq = "—" if s["equivalent"] is None else ("是" if s["equivalent"] else "否")
        lines.append(f"| {f} | {label} | {s['n']} | {s['mean_a']:.3f} | {s['mean_b']:.3f} | "
                     f"{s['diff']:+.3f} ({s['rel']*100:+.1f}%) | {cis} | {s['p']:.4f} | "
                     f"{s.get('p_bh', float('nan')):.4f} | {eq} |")
    txt = "\n".join(lines)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)
    json.dump(tests, open(os.path.join(BASE, "paper", "stats_unified.json"), "w",
                          encoding="utf-8"), indent=2, default=float)


if __name__ == "__main__":
    main()

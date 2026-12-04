"""Compare v2 (self-collision off) with v3 (self-collision on).

The question is narrow and important: does the *conclusion* survive once the
robot is not allowed to intersect itself?  Reported per map family:
success rate and shortened cost for every planner, plus the v3 statistical
tests against Informed RRT*.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results7d")
FIGS = os.path.join(HERE, "figures7d")
PLANNERS = ("rrt_connect", "rrt_star", "informed", "warm", "tube")
LABELS = {"rrt_connect": "RRT-Connect", "rrt_star": "RRT*",
          "informed": "Informed RRT*", "warm": "WarmStart", "tube": "Tube"}
BASE = "informed"


def load(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def summarise(rs, key="cost_short"):
    ok = [r for r in rs if r["success"]]
    vals = [r[key] for r in ok if r.get(key) is not None]
    return {
        "n": len(rs),
        "success": len(ok) / len(rs) if rs else float("nan"),
        "cost": float(np.mean(vals)) if vals else float("nan"),
        "plan_s": float(np.mean([r["plan_ms"] for r in rs if r.get("plan_ms")])) / 1000.0
        if any(r.get("plan_ms") for r in rs) else float("nan"),
    }


def paired(a_rs, b_rs, key="cost_short"):
    a = {(r["scenario"], r["seed"]): r[key] for r in a_rs if r["success"] and r.get(key) is not None}
    b = {(r["scenario"], r["seed"]): r[key] for r in b_rs if r["success"] and r.get(key) is not None}
    keys = sorted(a.keys() & b.keys())
    if len(keys) < 8:
        return None
    try:
        from scipy.stats import wilcoxon
        _, pval = wilcoxon([a[k] for k in keys], [b[k] for k in keys])
        return float(pval)
    except Exception:
        return None


def mcnemar(a_rs, b_rs):
    a = {(r["scenario"], r["seed"]): bool(r["success"]) for r in a_rs}
    b = {(r["scenario"], r["seed"]): bool(r["success"]) for r in b_rs}
    keys = sorted(a.keys() & b.keys())
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    n = only_a + only_b
    if n == 0:
        return 1.0
    from scipy.stats import binomtest
    return float(binomtest(only_a, n, 0.5).pvalue)


def main():
    v2 = load("baselines_v2.json")
    v3 = load("baselines_v3.json")

    def fam(rows):
        d = defaultdict(list)
        for r in rows:
            d[(r["family"], r["planner"])].append(r)
        return d

    f2, f3 = fam(v2), fam(v3)
    families = sorted({r["family"] for r in v3})

    out = ["# 7-DOF: self-collision on (v3) vs off (v2)\n",
           "Costs are shortened (identical post-processing). "
           "v3 loads the URDF with `URDF_USE_SELF_COLLISION`.\n",
           "\n## Per-family comparison\n",
           "| Family | Planner | v2 succ | v2 cost | v3 succ | v3 cost | v3 time (s) |",
           "|---|---|---|---|---|---|---|"]
    for fm in families:
        for pl in PLANNERS:
            a = summarise(f2.get((fm, pl), []))
            b = summarise(f3.get((fm, pl), []))
            out.append(f"| {fm} | {LABELS[pl]} | {a['success']:.0%} | "
                       f"{a['cost']:.2f} | {b['success']:.0%} | {b['cost']:.2f} | "
                       f"{b['plan_s']:.2f} |")

    out.append("\n## v3 — relative to Informed RRT*\n")
    out.append("| Family | Planner | Δ cost | Wilcoxon p | Δ success | McNemar p |")
    out.append("|---|---|---|---|---|---|")
    for fm in families:
        base = f3.get((fm, BASE), [])
        sb = summarise(base)
        for pl in PLANNERS:
            if pl == BASE:
                continue
            rs = f3.get((fm, pl), [])
            s = summarise(rs)
            dc = ((s["cost"] - sb["cost"]) / sb["cost"] * 100
                  if sb["cost"] and not math.isnan(s["cost"]) else float("nan"))
            p = paired(rs, base)
            pm = mcnemar(rs, base)
            out.append(f"| {fm} | {LABELS[pl]} | {dc:+.1f}% | "
                       f"{(f'{p:.3f}' if p is not None else '-')} | "
                       f"{(s['success']-sb['success'])*100:+.0f}pp | "
                       f"{pm:.3f} |")

    txt = "\n".join(out)
    with open(os.path.join(HERE, "report7d_v3.md"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(families), figsize=(5.0 * len(families), 4.2))
    if len(families) == 1:
        axes = [axes]
    for j, fm in enumerate(families):
        x = np.arange(len(PLANNERS))
        s2 = [summarise(f2[(fm, pl)])["success"] * 100 for pl in PLANNERS]
        s3 = [summarise(f3[(fm, pl)])["success"] * 100 for pl in PLANNERS]
        c2 = [summarise(f2[(fm, pl)])["cost"] for pl in PLANNERS]
        c3 = [summarise(f3[(fm, pl)])["cost"] for pl in PLANNERS]
        ax = axes[j]
        ax.bar(x - 0.2, s2, 0.38, label="self-collision off", color="tab:gray", alpha=.7)
        ax.bar(x + 0.2, s3, 0.38, label="self-collision on", color="tab:blue", alpha=.85)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[p] for p in PLANNERS], rotation=30, ha="right",
                           fontsize=8)
        ax.set_ylim(0, 108)
        ax.set_ylabel("success (%)")
        ax.set_title(fm)
        ax.grid(alpha=0.3, axis="y")
        if j == 0:
            ax.legend(fontsize=7)
        ax2 = ax.twinx()
        ax2.plot(x, c3, "o--", color="tab:red", ms=5)
        ax2.set_ylabel("v3 shortened cost (rad)", color="tab:red")
    fig.suptitle("Does the conclusion survive self-collision?")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "dof7_selfcollision.png"), dpi=150)
    print("\nfigure -> figures7d/dof7_selfcollision.png")


if __name__ == "__main__":
    main()

"""Analyse the v2 7-DOF experiment: 6 scenarios, 30 runs, shortcutting.

Reports, per scenario and pooled by map family:
  * success rate (McNemar exact test against Informed RRT*)
  * raw cost (the planner's own output)
  * shortened cost (same random shortcutting applied to every planner)
  * planning time and collision-check counts
  * paired Wilcoxon on shortened cost over seeds where both methods succeed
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
os.makedirs(FIGS, exist_ok=True)

PLANNERS = ("rrt_connect", "rrt_star", "informed", "warm", "tube")
LABELS = {"rrt_connect": "RRT-Connect", "rrt_star": "RRT*",
          "informed": "Informed RRT*", "warm": "WarmStart", "tube": "Tube"}
BASE = "informed"


def load(name="baselines_v2.json"):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def sumx(rs, key):
    vals = [r[key] for r in rs if r.get(key) is not None]
    return float(np.mean(vals)) if vals else float("nan")


def summarise(rs):
    ok = [r for r in rs if r["success"]]
    return {
        "n": len(rs),
        "success": len(ok) / len(rs) if rs else float("nan"),
        "cost_raw": sumx(ok, "cost_raw"),
        "cost_short": sumx(ok, "cost_short"),
        "cost_short_std": float(np.std([r["cost_short"] for r in ok
                                        if r.get("cost_short") is not None]))
        if ok else float("nan"),
        "plan_s": sumx(rs, "plan_ms") / 1000.0,
        "total_s": sumx(rs, "total_ms") / 1000.0,
        "states": sumx(rs, "state_checks"),
        "cache": sumx(rs, "cache_hits"),
        "first": float(np.median([r["first_iter"] for r in ok
                                  if r["first_iter"] is not None]))
        if any(r["first_iter"] is not None for r in ok) else float("nan"),
        "prior_cost": sumx(rs, "prior_cost"),
        "prior_ms": sumx(rs, "prior_ms"),
    }


def paired(a_rs, b_rs, key="cost_short"):
    a = {r["seed"]: r[key] for r in a_rs if r["success"] and r.get(key) is not None}
    b = {r["seed"]: r[key] for r in b_rs if r["success"] and r.get(key) is not None}
    keys = sorted(a.keys() & b.keys())
    if len(keys) < 8:
        return None
    va = [a[k] for k in keys]
    vb = [b[k] for k in keys]
    try:
        from scipy.stats import wilcoxon
        _, pval = wilcoxon(va, vb)
        return {"n": len(keys), "p": float(pval),
                "median_delta": float(np.median(np.array(va) - np.array(vb)))}
    except Exception:
        return None


def mcnemar(a_rs, b_rs):
    a = {r["seed"]: bool(r["success"]) for r in a_rs}
    b = {r["seed"]: bool(r["success"]) for r in b_rs}
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return None
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    n = only_a + only_b
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(only_a, n, 0.5).pvalue)
    except Exception:
        return None


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{nd}f}"


def main():
    rows = load()
    g = defaultdict(list)
    for r in rows:
        g[(r["scenario"], r["planner"])].append(r)
        g[(r["family"], r["planner"])].append([])   # placeholder, filled below

    # pooled by family
    fam = defaultdict(list)
    for r in rows:
        fam[(r["family"], r["planner"])].append(r)

    scenarios = sorted({r["scenario"] for r in rows})
    families = sorted({r["family"] for r in rows})

    out = ["# 7-DOF v2 results\n",
           f"_{len(rows)} runs = {len(scenarios)} scenarios x "
           f"{len(PLANNERS)} planners x 30 seeds_\n",
           "Costs are in radians of joint-space path length. "
           "`short` = identical random shortcutting applied to every planner.\n"]

    for group, keys, title in (("scenario", scenarios, "Per scenario"),
                               ("family", families, "Pooled by map family")):
        out.append(f"\n## {title}\n")
        out.append("| Scenario | Planner | Success | Cost (raw) | Cost (short) | "
                   "Plan time (s) | State checks | Prior cost |")
        out.append("|---|---|---|---|---|---|---|---|")
        for s in keys:
            src = g if group == "scenario" else fam
            for pl in PLANNERS:
                rs = src.get((s, pl), []) if group == "scenario" else fam.get((s, pl), [])
                if not rs:
                    continue
                d = summarise(rs)
                pc = f"{d['prior_cost']:.1f}" if not math.isnan(d["prior_cost"]) else "-"
                out.append(f"| {s} | {LABELS[pl]} | {d['success']:.0%} | "
                           f"{fmt(d['cost_raw'])} | {fmt(d['cost_short'])} | "
                           f"{d['plan_s']:.2f} | {d['states']:.0f} | {pc} |")

    out.append("\n## Relative to Informed RRT* (shortened cost / success)\n")
    out.append("| Scenario | Planner | Δ cost | Wilcoxon p | Δ success | McNemar p |")
    out.append("|---|---|---|---|---|---|")
    for s in scenarios:
        base = g.get((s, BASE), [])
        for pl in PLANNERS:
            if pl == BASE:
                continue
            rs = g.get((s, pl), [])
            if not rs:
                continue
            d, b = summarise(rs), summarise(base)
            dc = ((d["cost_short"] - b["cost_short"]) / b["cost_short"] * 100
                  if b["cost_short"] and not math.isnan(d["cost_short"]) else float("nan"))
            t = paired(rs, base)
            pm = mcnemar(rs, base)
            out.append(f"| {s} | {LABELS[pl]} | {dc:+.1f}% | "
                       f"{(f'{t[chr(112)]:.3f}' if t else '-')} | "
                       f"{(d['success']-b['success'])*100:+.0f}pp | "
                       f"{(f'{pm:.3f}' if pm is not None else '-')} |")

    txt = "\n".join(out)
    with open(os.path.join(HERE, "report7d_v2.md"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)

    # ---- figure: pooled by family, raw vs short --------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(families), figsize=(5.0 * len(families), 4.2),
                             sharey=False)
    if len(families) == 1:
        axes = [axes]
    width = 0.38
    for j, fm in enumerate(families):
        raw = [summarise(fam[(fm, pl)])["cost_raw"] for pl in PLANNERS]
        sht = [summarise(fam[(fm, pl)])["cost_short"] for pl in PLANNERS]
        succ = [summarise(fam[(fm, pl)])["success"] * 100 for pl in PLANNERS]
        x = np.arange(len(PLANNERS))
        axes[j].bar(x - width / 2, raw, width, label="raw", color="tab:blue", alpha=0.75)
        axes[j].bar(x + width / 2, sht, width, label="shortcut", color="tab:cyan", alpha=0.85)
        axes[j].set_xticks(x)
        axes[j].set_xticklabels([LABELS[p] for p in PLANNERS], rotation=30,
                                ha="right", fontsize=8)
        axes[j].set_title(fm)
        axes[j].set_ylabel("path cost (rad)")
        ax2 = axes[j].twinx()
        ax2.plot(x, succ, "o--", color="tab:red", ms=5)
        ax2.set_ylim(0, 108)
        ax2.set_ylabel("success (%)", color="tab:red")
        axes[j].grid(alpha=0.3, axis="y")
        if j == 0:
            axes[j].legend(fontsize=7)
    fig.suptitle("7-DOF KUKA iiwa - pooled by map family (bars: cost, red: success)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "dof7_v2.png"), dpi=150)
    print("\nfigure -> figures7d/dof7_v2.png")


if __name__ == "__main__":
    main()

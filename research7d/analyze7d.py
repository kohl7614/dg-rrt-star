"""Summarise the 7-DOF experiment and draw the comparison figures."""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results7d")
FIGS = os.path.join(HERE, "figures7d")
os.makedirs(FIGS, exist_ok=True)

SCENARIOS = ("sparse", "cluttered", "wall")
PLANNERS = ("rrt_connect", "rrt_star", "informed", "warm", "tube")
LABELS = {"rrt_connect": "RRT-Connect", "rrt_star": "RRT*",
          "informed": "Informed RRT*", "warm": "WarmStart", "tube": "Tube"}


def load():
    path = os.path.join(RESULTS, "baselines.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summarise(rs):
    n = len(rs)
    ok = [r for r in rs if r["success"]]
    costs = [r["cost"] for r in ok if r["cost"] is not None]
    firsts = [r["first_iter"] for r in ok if r["first_iter"] is not None]
    times = [r["time_ms"] for r in rs if r["time_ms"] is not None]
    return {
        "n": n,
        "success": len(ok) / n if n else float("nan"),
        "cost": float(np.mean(costs)) if costs else float("nan"),
        "cost_std": float(np.std(costs)) if costs else float("nan"),
        "first": float(np.median(firsts)) if firsts else float("nan"),
        "time": float(np.mean(times)) if times else float("nan"),
        "states": float(np.mean([r["state_checks"] for r in rs])),
        "prior_cost": float(np.mean([r["prior_cost"] for r in rs
                                     if r.get("prior_cost") is not None]))
        if any(r.get("prior_cost") is not None for r in rs) else None,
        "prior_ms": float(np.mean([r["prior_ms"] for r in rs
                                   if r.get("prior_ms") is not None]))
        if any(r.get("prior_ms") is not None for r in rs) else None,
    }


def main():
    rows = load()
    g = defaultdict(list)
    for r in rows:
        g[(r["scenario"], r["planner"])].append(r)

    out = ["# 7-DOF results\n",
           f"_{len(rows)} runs, {len(SCENARIOS)} scenarios × {len(PLANNERS)} planners_\n"]

    for s in SCENARIOS:
        out.append(f"\n## {s}\n")
        out.append("| Planner | Success | Cost (mean±sd) | 1st-sol iter | "
                   "Time (s) | State checks | Prior cost | Prior time (ms) |")
        out.append("|---|---|---|---|---|---|---|---|")
        for pl in PLANNERS:
            rs = g.get((s, pl))
            if not rs:
                continue
            d = summarise(rs)
            pc = f"{d['prior_cost']:.2f}" if d["prior_cost"] else "-"
            pm = f"{d['prior_ms']:.0f}" if d["prior_ms"] else "-"
            out.append(f"| {LABELS[pl]} | {d['success']:.0%} | "
                       f"{d['cost']:.2f}±{d['cost_std']:.2f} | {d['first']:.0f} | "
                       f"{d['time']/1000:.2f} | {d['states']:.0f} | {pc} | {pm} |")

    # relative to informed
    out.append("\n## Change vs Informed RRT*\n")
    out.append("| Scenario | Planner | Δcost | Δtime | Δstate checks |")
    out.append("|---|---|---|---|---|")
    for s in SCENARIOS:
        base = summarise(g[(s, "informed")])
        for pl in PLANNERS:
            if pl == "informed":
                continue
            d = summarise(g[(s, pl)])
            dc = ((d["cost"] - base["cost"]) / base["cost"] * 100
                  if base["cost"] and not math.isnan(d["cost"]) else float("nan"))
            dt = ((d["time"] - base["time"]) / base["time"] * 100
                  if base["time"] and d["time"] else float("nan"))
            ds = ((d["states"] - base["states"]) / base["states"] * 100
                  if base["states"] else float("nan"))
            out.append(f"| {s} | {LABELS[pl]} | {dc:+.1f}% | {dt:+.0f}% | {ds:+.0f}% |")

    txt = "\n".join(out)
    with open(os.path.join(HERE, "report7d.md"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for j, s in enumerate(SCENARIOS):
        labels, succ, cost = [], [], []
        for pl in PLANNERS:
            d = summarise(g[(s, pl)])
            labels.append(LABELS[pl])
            succ.append(d["success"] * 100)
            cost.append(d["cost"])
        ax = axes[j]
        bars = ax.bar(range(len(labels)), cost, color="tab:blue", alpha=0.75)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(s)
        ax.set_ylabel("path cost (rad)")
        ax2 = ax.twinx()
        ax2.plot(range(len(labels)), succ, "o--", color="tab:red", ms=5)
        ax2.set_ylabel("success (%)", color="tab:red")
        ax2.set_ylim(0, 105)
        for i, (b, c_) in enumerate(zip(bars, cost)):
            if not math.isnan(c_):
                ax.text(i, c_, f"{c_:.1f}", ha="center", va="bottom", fontsize=7)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("7-DOF KUKA iiwa — cost (bars) and success rate (red dashed)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "dof7_comparison.png"), dpi=150)
    print("\nfigure -> figures7d/dof7_comparison.png")


if __name__ == "__main__":
    main()

"""Does the prior change where the planner ends up, or only how fast it gets there?

Groups runs by prior quality (tertiles) at each iteration budget.  If the gap
between good and bad priors shrinks as the budget grows, then the prior is a
*warm start* -- it buys convergence speed, not a different asymptote.  That is a
much sharper claim than a fixed-budget "quality transfer" coefficient, and it
also says the earlier 0.233 slope was partly an artifact of stopping at 4k.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results7d")
FIGS = os.path.join(HERE, "figures7d")


def main():
    with open(os.path.join(RESULTS, "budget_scaling.json"), encoding="utf-8") as f:
        rows = json.load(f)
    ok = [r for r in rows if r["success"] and r.get("cost_short") and r.get("prior_cost")]
    budgets = sorted({r["budget"] for r in ok})

    out = ["# 先验影响的是【收敛速度】还是【收敛值】？\n",
           f"_{len(rows)} runs, {len(ok)} successful; budgets {budgets}_\n"]

    # --- overall cost vs budget
    out.append("## 不同预算下的最终代价\n")
    out.append("| Budget | n | cost (mean ± sd) | prior cost (mean) | plan time (s) |")
    out.append("|---|---|---|---|---|")
    for b in budgets:
        rs = [r for r in ok if r["budget"] == b]
        c = np.array([r["cost_short"] for r in rs])
        p = np.array([r["prior_cost"] for r in rs])
        out.append(f"| {b} | {len(rs)} | {c.mean():.2f} ± {c.std():.2f} | "
                   f"{p.mean():.2f} | "
                   f"{np.mean([r['plan_ms'] for r in rs])/1000:.2f} |")

    # --- split by prior tertile, within each budget
    out.append("\n## 按先验质量分位（每个预算内独立分位）\n")
    out.append("| Budget | prior tertile | n | prior cost | final cost |")
    out.append("|---|---|---|---|---|")
    stats = defaultdict(dict)
    for b in budgets:
        rs = [r for r in ok if r["budget"] == b]
        pc = np.array([r["prior_cost"] for r in rs])
        q1, q2 = np.quantile(pc, [1 / 3, 2 / 3])
        groups = {"good (best 1/3)": pc <= q1,
                  "mid": (pc > q1) & (pc <= q2),
                  "poor (worst 1/3)": pc > q2}
        for name, mask in groups.items():
            sub = [r for r, m in zip(rs, mask) if m]
            if not sub:
                continue
            c = np.mean([r["cost_short"] for r in sub])
            p = np.mean([r["prior_cost"] for r in sub])
            stats[b][name] = (p, c)
            out.append(f"| {b} | {name} | {len(sub)} | {p:.2f} | {c:.2f} |")
        if len(stats[b]) == 3:
            gap = stats[b]["poor (worst 1/3)"][1] - stats[b]["good (best 1/3)"][1]
            out.append(f"| {b} | **gap (poor − good)** | | | **{gap:+.2f}** |")

    # --- headline
    if len(budgets) >= 2:
        out.append("\n## 结论\n")
        b0, b1 = budgets[0], budgets[-1]
        g0 = stats[b0].get("poor (worst 1/3)", (0, float("nan")))[1] - \
             stats[b0].get("good (best 1/3)", (0, float("nan")))[1]
        g1 = stats[b1].get("poor (worst 1/3)", (0, float("nan")))[1] - \
             stats[b1].get("good (best 1/3)", (0, float("nan")))[1]
        c0 = np.mean([r["cost_short"] for r in ok if r["budget"] == b0])
        c1 = np.mean([r["cost_short"] for r in ok if r["budget"] == b1])
        out.append(f"- 预算 {b0} → {b1}：平均代价 {c0:.2f} → {c1:.2f}"
                   f"（{(c1-c0)/c0*100:+.1f}%）")
        out.append(f"- 好/差先验的代价差：{b0} 时 **{g0:+.2f}**，{b1} 时 **{g1:+.2f}**")
        if abs(g1) < abs(g0) * 0.6:
            out.append("\n**先验主要买的是收敛速度**：预算越大，先验好坏造成的差距越小。")
        else:
            out.append("\n**先验改变了收敛值**：即使给足预算，好先验仍然更好。")

    txt = "\n".join(out)
    with open(os.path.join(HERE, "report_budget.md"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    means = [np.mean([r["cost_short"] for r in ok if r["budget"] == b]) for b in budgets]
    ax[0].plot(budgets, means, "o-", label="all runs")
    for name, style in (("good (best 1/3)", "o--"), ("poor (worst 1/3)", "s--")):
        ys = [stats[b].get(name, (0, np.nan))[1] for b in budgets]
        ax[0].plot(budgets, ys, style, label=name)
    ax[0].set_xlabel("iteration budget")
    ax[0].set_ylabel("final (shortened) cost")
    ax[0].set_title("cost vs budget, by prior quality")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)

    gaps = []
    for b in budgets:
        if len(stats[b]) == 3:
            gaps.append(stats[b]["poor (worst 1/3)"][1] - stats[b]["good (best 1/3)"][1])
        else:
            gaps.append(np.nan)
    ax[1].plot(budgets, gaps, "o-", color="tab:red")
    ax[1].set_xlabel("iteration budget")
    ax[1].set_ylabel("cost gap: poor − good prior")
    ax[1].set_title("does the prior gap close with more iterations?")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "budget_scaling.png"), dpi=150)
    print("\nfigure -> figures7d/budget_scaling.png")


if __name__ == "__main__":
    main()

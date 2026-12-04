"""Analyse the prior-content ablation.

Compares warm-start + tube seeded with:
  own        this seed's RRT-Connect prior
  other      a different seed's prior  (feasible, unrelated route)
  weak       a starved RRT-Connect prior (feasible, poor)
  straight   the straight start->goal interpolation (feasible, but only in easy maps)

against Informed RRT*.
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
VARIANTS = ("informed", "tube_own", "tube_other", "tube_weak", "tube_straight")
LABELS = {"informed": "Informed RRT*", "tube_own": "tube / own prior",
          "tube_other": "tube / other prior", "tube_weak": "tube / weak prior",
          "tube_straight": "tube / straight line"}


def load():
    with open(os.path.join(RESULTS, "prior_ablation.json"), encoding="utf-8") as f:
        return json.load(f)


def s(rs):
    ok = [r for r in rs if r["success"]]
    cost = [r["cost_short"] for r in ok if r.get("cost_short") is not None]
    ratio = [r["prior_ratio"] for r in rs
             if r.get("prior_ratio") is not None and np.isfinite(r["prior_ratio"])]
    return {"n": len(rs), "succ": len(ok) / len(rs) if rs else float("nan"),
            "cost": float(np.mean(cost)) if cost else float("nan"),
            "std": float(np.std(cost)) if cost else float("nan"),
            "ratio": float(np.median(ratio)) if ratio else float("nan"),
            "plan_s": float(np.mean([r["plan_ms"] for r in rs if r.get("plan_ms")])) / 1000
            if any(r.get("plan_ms") for r in rs) else float("nan")}


def mcnemar(a_rs, b_rs):
    a = {(r["scenario"], r["seed"]): bool(r["success"]) for r in a_rs}
    b = {(r["scenario"], r["seed"]): bool(r["success"]) for r in b_rs}
    keys = sorted(a.keys() & b.keys())
    oa = sum(1 for k in keys if a[k] and not b[k])
    ob = sum(1 for k in keys if b[k] and not a[k])
    n = oa + ob
    if n == 0:
        return 1.0
    from scipy.stats import binomtest
    return float(binomtest(oa, n, 0.5).pvalue)


def wilcoxon(a_rs, b_rs, key="cost_short"):
    a = {(r["scenario"], r["seed"]): r[key] for r in a_rs
         if r["success"] and r.get(key) is not None}
    b = {(r["scenario"], r["seed"]): r[key] for r in b_rs
         if r["success"] and r.get(key) is not None}
    keys = sorted(a.keys() & b.keys())
    if len(keys) < 8:
        return None, len(keys)
    from scipy.stats import wilcoxon as w
    try:
        _, pv = w([a[k] for k in keys], [b[k] for k in keys])
        return float(pv), len(keys)
    except ValueError:
        # all paired differences are zero -> the two variants are identical
        return 1.0, len(keys)


def main():
    rows = load()
    by = defaultdict(list)
    for r in rows:
        by[r["variant"]].append(r)
    fam = defaultdict(list)
    for r in rows:
        fam[(r["variant"], r["family"])].append(r)

    out = ["# 先验内容消融：内容重要，还是只要可行就行？\n",
           f"_{len(rows)} runs = 6 scenarios x {len(VARIANTS)} variants x 30 seeds_\n",
           "`prior ratio` = prior path cost / final (shortened) path cost. "
           ">1 means the prior was worse than the result.\n",
           "\n## Pooled\n",
           "| Variant | Success | Cost (short) | prior ratio (median) | Plan time (s) |",
           "|---|---|---|---|---|"]
    for v in VARIANTS:
        d = s(by.get(v, []))
        out.append(f"| {LABELS[v]} | {d['succ']:.0%} | {d['cost']:.2f}±{d['std']:.2f} | "
                   f"{d['ratio']:.2f} | {d['plan_s']:.2f} |")

    out.append("\n## Per family\n")
    out.append("| Family | Variant | Success | Cost (short) | prior ratio |")
    out.append("|---|---|---|---|---|")
    for fm in sorted({r["family"] for r in rows}):
        for v in VARIANTS:
            d = s(fam.get((v, fm), []))
            if math.isnan(d["succ"]):
                continue
            out.append(f"| {fm} | {LABELS[v]} | {d['succ']:.0%} | {d['cost']:.2f} | "
                       f"{d['ratio']:.2f} |")

    out.append("\n## Versus tube/own prior\n")
    out.append("| Variant | Δ success | McNemar p | Δ cost | Wilcoxon p (n pairs) |")
    out.append("|---|---|---|---|---|")
    base = by.get("tube_own", [])
    for v in VARIANTS:
        if v == "tube_own":
            continue
        rs = by.get(v, [])
        da = s(rs)
        db = s(base)
        p = wilcoxon(rs, base)
        out.append(f"| {LABELS[v]} | {(da['succ']-db['succ'])*100:+.0f}pp | "
                   f"{mcnemar(rs, base):.3f} | "
                   f"{((da['cost']-db['cost'])/db['cost']*100):+.1f}% | "
                   f"{('%.3f (%d)' % (p[0], p[1])) if p[0] is not None else f'n={p[1]}'} |")

    # --- quality transfer: does prior quality predict the final cost? ----
    from scipy.stats import pearsonr, spearmanr
    own_ok = [r for r in by.get("tube_own", [])
              if r["success"] and r.get("prior_cost") and r.get("cost_short")]
    if len(own_ok) >= 20:
        pc = np.array([r["prior_cost"] for r in own_ok])
        fc = np.array([r["cost_short"] for r in own_ok])
        r_p = pearsonr(pc, fc)
        r_s = spearmanr(pc, fc)
        q = np.quantile(pc, [0.25, 0.5, 0.75])
        out.append("\n## Quality transfer: does the prior's *quality* matter?\n")
        out.append(f"n = {len(own_ok)} successful warm-start runs.  "
                   f"prior cost: {pc.mean():.2f} ± {pc.std():.2f} "
                   f"[{pc.min():.2f}, {pc.max():.2f}]\n")
        out.append(f"- Pearson(prior, final) = **{r_p[0]:+.3f}** (p={r_p[1]:.2e})")
        out.append(f"- Spearman = **{r_s[0]:+.3f}** (p={r_s[1]:.2e})")
        slope, intercept = np.polyfit(pc, fc, 1)
        out.append(f"- linear fit: final ≈ {slope:.3f} × prior + {intercept:.2f} "
                   f"→ **only {slope*100:.0f}% of a prior's excess cost survives refinement**\n")
        out.append("| prior quartile | n | prior cost | final cost |")
        out.append("|---|---|---|---|")
        for lo, hi, lab in ((0, q[0], "best 25%"), (q[0], q[1], "2nd"),
                            (q[1], q[2], "3rd"), (q[2], 1e9, "worst 25%")):
            m = (pc >= lo) & (pc < hi)
            out.append(f"| {lab} | {int(m.sum())} | {pc[m].mean():.2f} | "
                       f"{fc[m].mean():.2f} |")

    txt = "\n".join(out)
    with open(os.path.join(HERE, "report_prior_ablation.md"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    succ = [s(by[v])["succ"] * 100 for v in VARIANTS]
    cost = [s(by[v])["cost"] for v in VARIANTS]
    axes[0].bar(range(len(VARIANTS)), succ, color="tab:blue")
    axes[0].set_xticks(range(len(VARIANTS)))
    axes[0].set_xticklabels([LABELS[v] for v in VARIANTS], rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("success (%)")
    axes[0].set_ylim(0, 105)
    for i, v in enumerate(succ):
        axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(range(len(VARIANTS)), cost, color="tab:red", alpha=0.8)
    axes[1].set_xticks(range(len(VARIANTS)))
    axes[1].set_xticklabels([LABELS[v] for v in VARIANTS], rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("shortened cost (rad)")
    axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("Does the prior's content matter, or only its feasibility?")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "prior_ablation.png"), dpi=150)

    if len(own_ok) >= 20:
        fig2, ax = plt.subplots(figsize=(5.6, 4.2))
        ax.scatter(pc, fc, s=14, alpha=0.7, label="runs")
        xs = np.linspace(pc.min(), pc.max(), 50)
        ax.plot(xs, slope * xs + intercept, "r-", label=f"fit: {slope:.2f}x+{intercept:.1f}")
        ax.set_xlabel("prior path cost (rad)")
        ax.set_ylabel("final (shortened) path cost")
        ax.set_title(f"Quality transfer  r={r_p[0]:+.2f}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig2.tight_layout()
        fig2.savefig(os.path.join(FIGS, "quality_transfer.png"), dpi=150)
        print("figure -> figures7d/quality_transfer.png")
    print("\nfigure -> figures7d/prior_ablation.png")


if __name__ == "__main__":
    main()

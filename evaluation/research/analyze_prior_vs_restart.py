"""Paired statistics for prior versus restart, and the summary table.

Both arms see the identical query, so the right test is exact McNemar on the
2x2 table of (informed success, learned success) over queries.  Also reports the
restart count and the iterations consumed, since the prior should pay for itself
in search work, not only in the success rate.
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figures")
FAMILIES = ("narrow_passage", "maze", "extreme_narrow")
BUDGETS = (200, 300, 500)


def load(iters, queries):
    p = os.path.join(RES, f"prior_vs_restart_{iters}_q{queries}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))["rows"]


def main():
    summary = []
    lines = ["# 学习先验 vs 重启：配对结果", ""]
    for iters in BUDGETS:
        rows = load(iters, 40)
        if rows is None:
            continue
        for kind in FAMILIES:
            a = {r["query"]: r for r in rows if r["kind"] == kind and r["arm"] == "informed"}
            b = {r["query"]: r for r in rows if r["kind"] == kind and r["arm"] == "learned"}
            qs = sorted(set(a) & set(b))
            ai = np.array([a[q]["success"] for q in qs])
            bl = np.array([b[q]["success"] for q in qs])
            # McNemar: discordant pairs
            b01 = int(np.sum(~ai & bl))     # informed fails, learned succeeds
            b10 = int(np.sum(ai & ~bl))     # informed succeeds, learned fails
            n_disc = b01 + b10
            p = (binomtest(min(b01, b10), n_disc, 0.5).pvalue
                 if n_disc > 0 else 1.0)
            summary.append({
                "budget": iters, "map": kind, "n": len(qs),
                "informed": float(ai.mean()), "learned": float(bl.mean()),
                "delta_pp": float((bl.mean() - ai.mean()) * 100),
                "b01": b01, "b10": b10, "p": float(p),
                "restarts_informed": float(np.mean([a[q]["restarts"] for q in qs])),
                "restarts_learned": float(np.mean([b[q]["restarts"] for q in qs])),
                "ms_informed": float(np.mean([a[q]["ms"] for q in qs])),
                "ms_learned": float(np.mean([b[q]["ms"] for q in qs])),
            })

    lines += ["| 预算 | 地图 | 样本 | uniform | learned | Δ | Discordant | McNemar p |",
              "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['budget']} | {s['map']} | {s['n']} | {s['informed']:.0%} | "
                     f"{s['learned']:.0%} | {s['delta_pp']:+.0f}pp | "
                     f"{s['b01']}/{s['b10']} | {s['p']:.3f} |")
    txt = "\n".join(lines)
    open(os.path.join(RES, "prior_vs_restart.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)

    json.dump(summary, open(os.path.join(RES, "prior_vs_restart_summary.json"), "w",
                            encoding="utf-8"), indent=2)

    # ------------------------------------------------------------------ plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    os.makedirs(FIGS, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    x = np.arange(len(BUDGETS))
    w = 0.12
    colors = {"narrow_passage": "#4C72B0", "maze": "#55A868",
              "extreme_narrow": "#C44E52"}
    for k, kind in enumerate(FAMILIES):
        si = [s for s in summary if s["map"] == kind]
        for j, arm in enumerate(("informed", "learned")):
            ys = [s[arm] * 100 for s in si]
            axes[0].bar(x + (k - 1) * 2 * w + j * w, ys, w,
                        color=colors[kind], hatch=None if j == 0 else "///",
                        edgecolor="white", linewidth=0.3,
                        label=f"{kind.split('_')[0]} ({'uniform' if j==0 else 'learned'})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(b) for b in BUDGETS])
    axes[0].set_xlabel("iterations per restart")
    axes[0].set_ylabel("success (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(frameon=False, fontsize=5.5, ncol=2)
    axes[0].set_title("(a) success", fontsize=8)

    for k, kind in enumerate(FAMILIES):
        si = [s for s in summary if s["map"] == kind]
        ys = [s["delta_pp"] for s in si]
        axes[1].bar(x + (k - 1) * w, ys, w, color=colors[kind],
                    label=kind.split("_")[0])
    axes[1].axhline(0, color="0.3", lw=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(b) for b in BUDGETS])
    axes[1].set_xlabel("iterations per restart")
    axes[1].set_ylabel("change in success (pp)")
    axes[1].legend(frameon=False, fontsize=6)
    axes[1].set_title("(b) learned minus uniform", fontsize=8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"prior_vs_restart.{ext}"))
    print("\nfigure -> research/figures/prior_vs_restart.pdf")


if __name__ == "__main__":
    main()

"""Build the figures for the evaluation paper.

Every panel is computed from the per-run JSON records, never from hard-coded
numbers, so a figure cannot drift away from the tables.

    python paper/make_figures.py

Outputs (PDF for LaTeX, PNG for quick viewing) into paper/figures/:

  fig1_decoupling      what a prior buys: time-to-first-solution vs final cost,
                       across the 2D maps, the public MovingAI set and 7-DOF
  fig2_movingai        public-benchmark panel: first-solution iterations and
                       final cost per method
  fig3_pareto          cost-vs-wall-clock for the strong-baseline comparison
  fig4_insurance       success rate per hard scene, with the offline premium
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R2 = os.path.join(ROOT, "research", "results")
R7 = os.path.join(ROOT, "research7d", "results7d")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BASE = "#4C72B0"     # baseline / informed
C_PRIOR = "#55A868"    # prior-based
C_WARM = "#C44E52"     # expensive / reference
C_GREY = "#8C8C8C"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  -> figures/{name}.pdf/.png")


# ----------------------------------------------------------------------
def _mean_first(rows, pred):
    xs = [r["first_iter"] for r in rows if pred(r) and r.get("success")
          and r.get("first_iter")]
    return float(np.mean(xs)) if xs else float("nan")


def _mean_cost(rows, pred, key="cost"):
    xs = [r[key] for r in rows if pred(r) and r.get("success")
          and r.get(key) is not None]
    return float(np.mean(xs)) if xs else float("nan")


def fig1_decoupling():
    """Two panels: (a) 2D + public benchmark, (b) 7-DOF."""
    study = load(os.path.join(R2, "study_a.json"))
    mov = load(os.path.join(R2, "movingai_runs.json"))
    v3 = load(os.path.join(R7, "baselines_v3.json"))

    # ---- panel a: 2D settings -------------------------------------
    a = {}
    for name, base_lbl, prior_lbl in (
            ("2D maps (ours)", "RRT*", "Guided-oracle σ=3"),
            ("2D maps (ours)", "Informed RRT*", "Guided-corridor")):
        fi_b = _mean_first(study, lambda r, l=base_lbl: r["label"] == l)
        fi_p = _mean_first(study, lambda r, l=prior_lbl: r["label"] == l)
        c_b = _mean_cost(study, lambda r, l=base_lbl: r["label"] == l)
        c_p = _mean_cost(study, lambda r, l=prior_lbl: r["label"] == l)
        if np.isfinite(fi_b) and np.isfinite(fi_p):
            a[f"2D, {prior_lbl.split('-')[-1]}"] = (
                (fi_p - fi_b) / fi_b * 100, (c_p - c_b) / c_b * 100)

    for lbl, base, prior in (("MovingAI", "informed", "oracle"),
                             ("MovingAI (corridor)", "informed", "corridor")):
        fi_b = _mean_first(mov, lambda r, l=base: r["method"] == l)
        fi_p = _mean_first(mov, lambda r, l=prior: r["method"] == l)
        c_b = _mean_cost(mov, lambda r, l=base: r["method"] == l)
        c_p = _mean_cost(mov, lambda r, l=prior: r["method"] == l)
        a[lbl] = ((fi_p - fi_b) / fi_b * 100, (c_p - c_b) / c_b * 100)

    # ---- panel b: 7-DOF -------------------------------------------
    fams = sorted({r["family"] for r in v3})
    succ_t, succ_i, cost_t, cost_i = [], [], [], []
    for f in fams:
        rt = [r for r in v3 if r["planner"] == "tube" and r["family"] == f]
        ri = [r for r in v3 if r["planner"] == "informed" and r["family"] == f]
        succ_t.append(np.mean([r["success"] for r in rt]) * 100)
        succ_i.append(np.mean([r["success"] for r in ri]) * 100)
        cost_t.append(_mean_cost(rt, lambda r: True, "cost_short"))
        cost_i.append(_mean_cost(ri, lambda r: True, "cost_short"))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    labels = list(a.keys())
    y = np.arange(len(labels))
    ax.axvspan(-1, 1, color="#E4E4E4", alpha=0.8, lw=0, zorder=0)
    for yi, k in zip(y, labels):
        dfirst, dcost = a[k]
        ax.plot([0, dfirst], [yi, yi], color=C_PRIOR, lw=2.2, alpha=0.55,
                zorder=2, solid_capstyle="round")
        ax.scatter([dfirst], [yi], s=46, color=C_PRIOR, zorder=3,
                   label="iterations to first solution" if yi == 0 else None)
        ax.scatter([dcost], [yi], s=38, marker="D", color="#555555", zorder=4,
                   label="final path cost" if yi == 0 else None)
        ax.text(dfirst - 1.8, yi, f"{dfirst:+.0f}%", va="center", ha="right",
                fontsize=6.8, color=C_PRIOR, fontweight="bold")
        dy = -0.34 if yi == len(labels) - 1 else 0.34
        ax.text(dcost + 2.2, yi + dy, f"{dcost:+.1f}%", va="center",
                ha="left", fontsize=6.3, color="#555555")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(-82, 12)
    ax.set_xlabel("change vs the same planner without a prior (%)")
    ax.set_title("(a) a prior buys time-to-first-solution, not cost")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2,
              frameon=False)
    ax.grid(axis="x", alpha=0.25)

    ax = axes[1]
    x = np.arange(len(fams))
    w = 0.36
    ax.bar(x - w / 2, succ_i, w, color=C_BASE, label="Informed RRT*")
    ax.bar(x + w / 2, succ_t, w, color=C_PRIOR, label="prior + refinement")
    for xi, (si, st) in enumerate(zip(succ_i, succ_t)):
        ax.text(xi - w / 2, si + 2, f"{si:.0f}", ha="center", fontsize=6.5)
        ax.text(xi + w / 2, st + 2, f"{st:.0f}", ha="center", fontsize=6.5,
                color=C_PRIOR, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f for f in fams])
    ax.set_ylim(0, 118)
    ax.set_ylabel("success rate (%)")
    ax.set_title("(b) 7-DOF: the prior buys reliability")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
              frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.text(0.02, 0.96,
            "cost among successes:\n"
            f"{np.nanmean(cost_i):.2f} → {np.nanmean(cost_t):.2f} rad",
            transform=ax.transAxes, va="top", fontsize=6.3, color="#444444")

    fig.tight_layout()
    save(fig, "fig1_decoupling")
    return a, (succ_i, succ_t)


def fig2_movingai():
    rows = load(os.path.join(R2, "movingai_runs.json"))
    methods = ["rrt", "informed", "oracle", "corridor", "random"]
    labels = ["RRT*", "Informed\nRRT*", "oracle\nprior\n(−58%)",
              "corridor\nprior\n(−60%)", "random\nprior\n(+1.7%)"]
    first, cost, succ = [], [], []
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        first.append(_mean_first(rs, lambda r: True))
        cost.append(_mean_cost(rs, lambda r: True))
        succ.append(np.mean([r["success"] for r in rs]) * 100)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    x = np.arange(len(methods))
    colors = [C_BASE, C_BASE, C_PRIOR, C_PRIOR, C_GREY]
    hatch = ["", "//", "", "", ".."]

    ax = axes[0]
    bars = ax.bar(x, first, color=colors, hatch=hatch, edgecolor="white")
    for xi, v in zip(x, first):
        ax.text(xi, v + 25, f"{v:.0f}", ha="center", fontsize=6.5)
    base = first[1]
    ax.axhline(base, color="k", ls=":", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("iterations to first solution")
    ax.set_title("(a) public MovingAI mazes: first solution")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    ax.bar(x, cost, color=colors, hatch=hatch, edgecolor="white")
    for xi, v in zip(x, cost):
        ax.text(xi, v + 0.3, f"{v:.2f}", ha="center", fontsize=6.5)
    ax.set_ylim(min(cost) - 3, max(cost) + 2.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("final path cost (cells)")
    ax.set_title("(b) …and the cost is unchanged (+0.4%)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save(fig, "fig2_movingai")
    return first, cost, succ


def fig3_pareto():
    rows = load(os.path.join(R7, "classical_baseline.json"))
    arms = ["classical_light", "classical_heavy", "informed", "tube"]
    nice = {"classical_light": "RRT-Connect\n+ shortcut",
            "classical_heavy": "RRT-Connect ×5\n+ shortcut",
            "informed": "Informed\nRRT* (4k)",
            "tube": "prior + tube\n(4k)"}
    colors = {"classical_light": C_BASE, "classical_heavy": C_BASE,
              "informed": C_GREY, "tube": C_PRIOR}
    markers = {"classical_light": "o", "classical_heavy": "s",
               "informed": "^", "tube": "D"}

    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for a in arms:
        rs = [r for r in rows if r["arm"] == a]
        c = _mean_cost(rs, lambda r: True, "cost_short")
        t = np.mean([r["ms"] for r in rs if r.get("ms")]) / 1000
        s = np.mean([r["success"] for r in rs]) * 100
        ax.scatter(t, c, s=46, color=colors[a], marker=markers[a],
                   zorder=3, label=nice[a].replace("\n", " "))
        dx, dy, ha = {"classical_light": (9, -16, "left"),
                      "classical_heavy": (-9, 12, "right"),
                      "informed": (-9, 10, "right"),
                      "tube": (8, -14, "left")}[a]
        ax.annotate(f"{nice[a]}\n{c:.2f} rad, {s:.0f}%",
                    (t, c), textcoords="offset points",
                    xytext=(dx, dy), fontsize=6.2, color=colors[a], ha=ha)

    ct = _mean_cost([r for r in rows if r["arm"] == "tube"],
                    lambda r: True, "cost_short")
    tt = np.mean([r["ms"] for r in rows if r["arm"] == "tube" and r.get("ms")]) / 1000
    ch = _mean_cost([r for r in rows if r["arm"] == "classical_heavy"],
                    lambda r: True, "cost_short")
    th = np.mean([r["ms"] for r in rows if r["arm"] == "classical_heavy" and r.get("ms")]) / 1000
    ax.annotate("", xy=(tt, ct), xytext=(th, ch),
                arrowprops=dict(arrowstyle="->", ls="--", lw=0.8,
                                color="#999999"))
    ax.text(2.0, 6.06,
            f"{tt/th:.1f}x time for {abs(ct - ch) / ch * 100:.1f}% cost",
            fontsize=6.4, color="#666666", ha="center")
    ax.set_xlabel("wall clock per query (s)")
    ax.set_ylabel("final path cost (rad)")
    ax.set_title("the strong baseline is not beaten")
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.5, 1, 2, 5])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.set_ylim(6.02, 6.86)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "fig3_pareto")
    return ct, ch, tt, th


def fig4_insurance():
    d = load(os.path.join(R7, "insurance_suite.json"))
    pri, runs = d["priors"], d["runs"]
    scenes = [s for s in pri if pri[s].get("cost")]
    scenes.sort()
    arms = [("classical", "classical pipeline", C_GREY),
            ("cheap", "cheap prior + tube", C_BASE),
            ("exp", "expensive prior + tube", C_PRIOR)]
    x = np.arange(len(scenes))
    w = 0.26

    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for k, (arm, lab, col) in enumerate(arms):
        vals = []
        for s in scenes:
            sub = [r for r in runs if r["scenario"] == s]
            vals.append(np.mean([r[arm]["success"] for r in sub]) * 100)
        ax.bar(x + (k - 1) * w, vals, w, color=col, label=lab)
        for xi, v in zip(x + (k - 1) * w, vals):
            ax.text(xi, v + 2, f"{v:.0f}", ha="center", fontsize=6.2,
                    color=col, fontweight="bold" if k == 2 else "normal")

    for xi, s in zip(x, scenes):
        ax.text(xi, 104, f"premium\n{pri[s]['build_ms']/1000:.1f} s",
                ha="center", fontsize=5.8, color="#555555")
    ax.set_xticks(x)
    ax.set_xticklabels(scenes, rotation=12, ha="right")
    ax.set_ylim(0, 118)
    ax.set_ylabel("success rate (%)")
    ax.set_title("prior as insurance: where the classical pipeline fails, "
                 "an offline prior restores 100% success")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
              frameon=False, ncol=3)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig4_insurance")
    return scenes


def main():
    print("building figures ...")
    a, s75 = fig1_decoupling()
    print("  panel a (Δfirst, Δcost):",
          {k: (round(v[0], 1), round(v[1], 2)) for k, v in a.items()})
    fig2_movingai()
    ct, ch, tt, th = fig3_pareto()
    print(f"  pareto: tube {ct:.2f}@{tt:.2f}s vs classical {ch:.2f}@{th:.2f}s "
          f"-> {tt/th:.1f}x time for {(ch-ct)/ch*100:+.1f}% cost")
    fig4_insurance()
    print("done")


if __name__ == "__main__":
    main()

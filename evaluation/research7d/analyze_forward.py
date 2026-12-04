"""Post-hoc analysis of the forward-validation run, with the P3 check fixed.

``run_forward_validation.py`` implemented P3 as "every hard scene must be
unsolvable", which is stronger than what PREREGISTRATION.md registered ("hard
scenes need more expensive builds, and are *more likely* unsolvable" -> the
unsolvable ones should be a subset of the hard ones).  This script reports both
the as-executed check and the registered wording, so the discrepancy is visible
rather than quietly fixed.

It also computes pooled effect sizes with bootstrap CIs for the forward set and
compares them with the induction set, because the point of a forward test is
whether the numbers transfer.
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
R7 = os.path.join(HERE, "results7d")
RNG = np.random.default_rng(2024)


def boot_pp(a, b):
    d = a - b
    idx = RNG.integers(0, len(d), size=(10_000, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean() * 100), float(np.percentile(m, 2.5) * 100), \
        float(np.percentile(m, 97.5) * 100)


def main():
    d = json.load(open(os.path.join(R7, "forward_validation.json"), encoding="utf-8"))
    priors, runs = d["priors"], d["runs"]
    scenes = sorted(priors)

    per = []
    for s in scenes:
        sub = [r for r in runs if r["scene"] == s]
        pc = float(np.mean([r["classical"]["success"] for r in sub]))
        pp = float(np.mean([r["prior"]["success"] for r in sub]))
        common = [(r["classical"]["cost"], r["prior"]["cost"]) for r in sub
                  if r["classical"]["success"] and r["prior"]["success"]
                  and r["classical"]["cost"] and r["prior"]["cost"]]
        dcost = ((np.mean([a for _, a in common]) / np.mean([b for b, _ in common]) - 1)
                 * 100) if common else float("nan")
        per.append({"scene": s, "pc": pc, "pp": pp, "delta_pp": (pp - pc) * 100,
                    "dcost_pct": dcost, "n_common": len(common),
                    "build_s": priors[s]["build_s"],
                    "prior_ok": priors[s]["path"] is not None})

    hard = [p for p in per if p["pc"] <= 0.20]
    easy = [p for p in per if p["pc"] >= 0.80]
    unsolvable = [p["scene"] for p in per if not p["prior_ok"]]

    checks = []
    checks.append(("P1a", len(hard) > 0 and all(p["delta_pp"] >= 50 for p in hard),
                   f"{len(hard)} hard scenes; deltas " +
                   ", ".join(f"{p['delta_pp']:+.0f}pp" for p in hard) +
                   f"; no-prior scenes among them: "
                   f"{[p['scene'] for p in hard if not p['prior_ok']]}"))
    checks.append(("P1b", len(easy) > 0 and all(p["delta_pp"] <= 10 for p in easy),
                   f"{len(easy)} easy scenes; max delta "
                   f"{max(p['delta_pp'] for p in easy):+.0f}pp"))
    allc = [p["dcost_pct"] for p in per if np.isfinite(p["dcost_pct"])]
    checks.append(("P2", len(allc) > 0 and min(allc) >= -5,
                   f"cost change range [{min(allc):+.1f}%, {max(allc):+.1f}%] "
                   f"over {len(allc)} scenes with common successes"))
    hard_med = float(np.median([p["build_s"] for p in hard])) if hard else float("nan")
    checks.append(("P3 (as registered)",
                   hard_med >= 20 and set(unsolvable) <= {p["scene"] for p in hard},
                   f"median hard build {hard_med:.1f}s; unsolvable {unsolvable} "
                   f"(subset of hard: {set(unsolvable) <= {p['scene'] for p in hard}})"))
    checks.append(("P3 (as coded)", False,
                   "the coded check required *all* hard scenes to be unsolvable; "
                   "that was an implementation error, not a registered prediction"))
    rho, pval = spearmanr([p["pc"] for p in per], [p["delta_pp"] for p in per])
    checks.append(("P4", rho < 0, f"spearman rho={rho:+.2f} (p={pval:.3f}, n={len(per)})"))

    # pooled effects
    a = np.array([1.0 if r["prior"]["success"] else 0.0 for r in runs])
    b = np.array([1.0 if r["classical"]["success"] else 0.0 for r in runs])
    succ_eff, succ_lo, succ_hi = boot_pp(a, b)
    cc = np.array([r["classical"]["cost"] for r in runs
                   if r["classical"]["success"] and r["prior"]["success"]
                   and r["classical"]["cost"] and r["prior"]["cost"]])
    pp_ = np.array([r["prior"]["cost"] for r in runs
                    if r["classical"]["success"] and r["prior"]["success"]
                    and r["classical"]["cost"] and r["prior"]["cost"]])
    cost_rel = (pp_ / cc - 1).mean() * 100 if len(cc) else float("nan")
    idx = RNG.integers(0, len(cc), size=(10_000, len(cc)))
    cidx = np.percentile((pp_[idx] / cc[idx] - 1).mean(axis=1), [2.5, 97.5]) * 100

    lines = ["# 前瞻验证结果（预注册于 PREREGISTRATION.md）", "",
             "## 逐场景", "",
             "| 场景 | 经典成功率 | 先验成功率 | Δ | 共同成功样本的代价变化 | 先验构建 |",
             "|---|---|---|---|---|---|"]
    for p in per:
        dc = f"{p['dcost_pct']:+.1f}%" if np.isfinite(p["dcost_pct"]) else "—（无共同成功样本）"
        lines.append(f"| {p['scene']} | {p['pc']:.0%} | {p['pp']:.0%} | "
                     f"{p['delta_pp']:+.0f} pp | {dc} | "
                     f"{p['build_s']:.1f} s{'（无解）' if not p['prior_ok'] else ''} |")

    lines += ["", "## 登记的预测", "", "| 编号 | 结果 | 依据 |", "|---|---|---|"]
    for name, ok, note in checks:
        lines.append(f"| {name} | {'**成立**' if ok else '**不成立**'} | {note} |")

    lines += ["", "## 汇总效应", "",
              f"- 成功率：先验 − 经典 = **{succ_eff:+.1f} pp**，95% CI "
              f"[{succ_lo:+.1f}, {succ_hi:+.1f}]（n = {len(runs)}）",
              f"- 代价（共同成功样本，n = {len(cc)}）：先验 / 经典 − 1 = "
              f"**{cost_rel:+.1f}%**，95% CI [{cidx[0]:+.1f}, {cidx[1]:+.1f}]"]

    out = os.path.join(R7, "forward_validation.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()

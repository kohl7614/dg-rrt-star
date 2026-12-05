"""Build every table for the evaluation paper straight from the raw run records.

Each table states its source file, so a reader (or a reviewer) can trace every
number back to a per-run record.  Run from the workspace root:

    python paper/build_tables.py
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = os.path.join(ROOT, "research", "results")
R7 = os.path.join(ROOT, "research7d", "results7d")
OUT = os.path.join(ROOT, "paper", "tables.md")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def agg(rows, keys):
    """Mean/std/success over a group of runs; `keys` selects the cost field."""
    ok = [r for r in rows if r.get("success")]
    cost = [r[keys] for r in ok if r.get(keys) is not None]
    return {
        "n": len(rows),
        "succ": len(ok) / len(rows) if rows else float("nan"),
        "cost": float(np.mean(cost)) if cost else float("nan"),
        "std": float(np.std(cost)) if cost else float("nan"),
    }


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def table_2d_priors():
    rows = load(os.path.join(R2, "study_a.json"))
    by = defaultdict(list)
    for r in rows:
        by[(r["label"], r["map"])].append(r)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    maps = ["narrow_passage", "maze", "extreme_narrow"]
    body = []
    for m in maps:
        for lb in labels:
            a = agg(by[(lb, m)], "cost")
            first = [r["first_iter"] for r in by[(lb, m)] if r.get("success")
                     and r.get("first_iter")]
            body.append([m, lb, f"{a['succ']:.0%}",
                         f"{a['cost']:.2f} ± {a['std']:.2f}",
                         f"{np.mean(first):.0f}" if first else "—"])
    return ("表 1  2D 先验对比（100×100，p=0.3，每格 50 次）",
            os.path.join("research/results", "study_a.json"),
            md_table(["地图", "先验", "成功率", "路径代价", "首解迭代"], body))


def table_2d_mechanisms():
    rows = load(os.path.join(R2, "study_f.json"))
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    body = []
    for lb in labels:
        a = agg(by[lb], "cost")
        pcs = [r["proposal_cost"] for r in by[lb] if r.get("proposal_cost")]
        body.append([lb, f"{a['succ']:.0%}", f"{a['cost']:.2f} ± {a['std']:.2f}",
                     f"{np.mean(pcs):.2f}" if pcs else "—"])
    return ("表 2  2D 机制对比：先验当采样分布 vs 当初始解（每格 30 次）",
            os.path.join("research/results", "study_f.json"),
            md_table(["方法", "成功率", "最终代价", "提案代价"], body))


def table_7d_planners():
    rows = load(os.path.join(R7, "baselines_v3.json"))
    by = defaultdict(list)
    for r in rows:
        by[(r["planner"], r["family"])].append(r)
    planners = ["rrt_connect", "rrt_star", "informed", "warm", "tube"]
    fams = sorted({r["family"] for r in rows})
    body = []
    for f in fams:
        for p in planners:
            rs = by.get((p, f), [])
            if not rs:
                continue
            a = agg(rs, "cost_short")
            t = np.mean([r["plan_ms"] for r in rs if r.get("plan_ms")]) / 1000
            body.append([f, p, f"{a['succ']:.0%}", f"{a['cost']:.2f}", f"{t:.2f}"])
    return ("表 3  7-DOF 主结果（KUKA iiwa，自碰撞开，6 场景 × 30 次，按家族汇总）",
            os.path.join("research7d/results7d", "baselines_v3.json"),
            md_table(["家族", "规划器", "成功率", "短化后代价", "规划时间 (s)"], body))


def table_7d_classical():
    rows = load(os.path.join(R7, "classical_baseline.json"))
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    body = []
    for a_ in ("classical_light", "classical_heavy", "informed", "tube"):
        a = agg(by[a_], "cost_short")
        t = np.mean([r["ms"] for r in by[a_] if r.get("ms")]) / 1000
        body.append([a_, f"{a['succ']:.0%}", f"{a['cost']:.2f}", f"{t:.2f}"])
    return ("表 4  最强非学习基线对比（6 场景 × 30 次）",
            os.path.join("research7d/results7d", "classical_baseline.json"),
            md_table(["方案", "成功率", "短化后代价", "时间 (s)"], body))


def table_7d_prior_ablation():
    rows = load(os.path.join(R7, "prior_ablation.json"))
    by = defaultdict(list)
    for r in rows:
        by[r["variant"]].append(r)
    body = []
    for v in ("informed", "tube_own", "tube_other", "tube_weak", "tube_straight"):
        rs = by.get(v, [])
        if not rs:
            continue
        a = agg(rs, "cost_short")
        ratios = [r["prior_ratio"] for r in rs
                  if r.get("prior_ratio") and np.isfinite(r["prior_ratio"])]
        body.append([v, f"{a['succ']:.0%}", f"{a['cost']:.2f}",
                     f"{np.median(ratios):.2f}" if ratios else "—"])
    return ("表 5  先验来源消融（6 场景 × 30 次）",
            os.path.join("research7d/results7d", "prior_ablation.json"),
            md_table(["变体", "成功率", "短化后代价", "先验/最终 代价比（中位）"], body))


def table_7d_equal_time():
    rows = load(os.path.join(R7, "equal_time.json"))
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    body = []
    for arm in ("cheap+4k", "cheap+12k", "ref+4k"):
        rs = by[arm]
        a = agg(rs, "cost_short")
        refine = np.mean([r["refine_ms"] for r in rs if r.get("refine_ms")]) / 1000
        build = np.mean([r["build_ms"] for r in rs if r.get("build_ms") is not None]) / 1000
        body.append([arm, f"{a['succ']:.0%}", f"{a['cost']:.2f}",
                     f"{refine:.1f}", f"{build:.1f}"])
    return ("表 6  预算分配：便宜先验+4k / +12k / 好先验+4k（6 场景 × 30 次）",
            os.path.join("research7d/results7d", "equal_time.json"),
            md_table(["方案", "成功率", "短化后代价", "精修耗时 (s)", "先验构建 (s)"], body))


def table_quality_transfer():
    rows = load(os.path.join(R7, "prior_ablation.json"))
    ok = [r for r in rows if r["variant"] == "tube_own" and r["success"]
          and r.get("prior_cost") and r.get("cost_short")]
    pc = np.array([r["prior_cost"] for r in ok])
    fc = np.array([r["cost_short"] for r in ok])
    from scipy.stats import pearsonr, spearmanr
    rp, rpp = pearsonr(pc, fc)
    rs_, _ = spearmanr(pc, fc)
    slope, icpt = np.polyfit(pc, fc, 1)
    q = np.quantile(pc, [0.25, 0.5, 0.75])
    body = []
    for lo, hi, lab in ((0, q[0], "最好 25%"), (q[0], q[1], "第二"),
                        (q[1], q[2], "第三"), (q[2], 1e9, "最差 25%")):
        m = (pc >= lo) & (pc < hi)
        body.append([lab, int(m.sum()), f"{pc[m].mean():.2f}", f"{fc[m].mean():.2f}"])
    note = (f"n={len(ok)}；Pearson r={rp:+.3f} (p={rpp:.1e})；Spearman={rs_:+.3f}；"
            f"线性拟合 最终 ≈ {slope:.3f} × 先验 + {icpt:.2f}")
    return ("表 7  先验质量传递（tube_own 的成功运行）",
            os.path.join("research7d/results7d", "prior_ablation.json"),
            note + "\n\n" + md_table(["先验分位", "n", "先验代价", "最终代价"], body))


def table_insurance():
    path = os.path.join(R7, "insurance_suite.json")
    if not os.path.exists(path):
        path = os.path.join(R7, "insurance.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    priors, rows = d["priors"], d["runs"]
    # drop scenes where no prior could be built: an unsolvable scene cannot be
    # part of an "insurance" comparison
    scenes = sorted({r["scenario"] for r in rows
                     if (priors.get(r["scenario"], {}) or {}).get("cost")})
    body = []
    for sc in scenes:
        sub = [r for r in rows if r["scenario"] == sc]
        p = priors.get(sc, {})
        body.append(["（先验）", sc, "-",
                     f"{p['cost']:.2f}" if p.get("cost") else "-",
                     f"{(p.get('build_ms') or 0)/1000:.1f}"])
        for arm, lab in (("classical", "经典管线"), ("cheap", "便宜先验+精修"),
                         ("exp", "昂贵先验+精修")):
            ok = [r[arm] for r in sub if r[arm]["success"]]
            cost = float(np.mean([r["cost"] for r in ok])) if ok else float("nan")
            t = float(np.mean([r[arm]["ms"] for r in sub])) / 1000
            body.append([lab, sc, f"{len(ok)/len(sub):.0%}",
                         f"{cost:.2f}" if ok else "-", f"{t:.2f}"])
    return ("表 8  硬场景上的【保险】实验（经典管线失败的场景）",
            os.path.join("research7d/results7d", os.path.basename(path)),
            md_table(["方法", "场景", "成功率", "代价", "时间 (s)"], body))


def table_refine_gain():
    """The non-trivial part of the insurance experiment: refinement improves a
    *feasible* prior, whereas the 100% success rate is guaranteed by seeding."""
    path = os.path.join(R7, "insurance_suite.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    pri, rows = d["priors"], d["runs"]
    body = []
    for sc in sorted(pri):
        if not pri[sc].get("cost"):
            continue
        sub = [r for r in rows if r["scenario"] == sc]
        costs = [r["exp"]["cost"] for r in sub
                 if r["exp"]["success"] and r["exp"].get("cost")]
        if not costs:
            continue
        pc, fc = pri[sc]["cost"], float(np.mean(costs))
        body.append([sc, f"{pc:.2f}", f"{fc:.2f}",
                     f"{(pc - fc) / pc * 100:.1f}%",
                     f"{pri[sc]['build_ms']/1000:.1f}"])
    return ("表 11  精修在*可行先验*之上的增益（成功率由播种机制保证，非经验发现）",
            os.path.join("research7d/results7d", "insurance_suite.json"),
            md_table(["场景", "先验代价", "精修后代价", "改善", "先验构建 (s)"], body))


def table_premium_retries():
    path = os.path.join(R7, "premium_vs_retries.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    budget, rows = d["budget"], d["runs"]
    body = []
    for sc in sorted(budget):
        sub = [r for r in rows if r["scenario"] == sc]
        c = np.mean([r["cheap"]["success"] for r in sub]) * 100
        b = np.mean([r["budgeted"]["success"] for r in sub]) * 100
        p = np.mean([r["prior"]["success"] for r in sub]) * 100
        k = np.mean([r["budgeted"]["restarts"] for r in sub])
        body.append([sc, f"{budget[sc]:.2f}", f"{c:.0f}%", f"{k:.1f}",
                     f"{b:.0f}%", f"{p:.0f}%"])
    return ("表 10  把保险费花在重试上：等摊销预算的对照",
            os.path.join("research7d/results7d", "premium_vs_retries.json"),
            md_table(["场景", "摊销预算 (s)", "经典×5", "重试次数",
                      "等预算重试", "先验+精修"], body))


def table_timing():
    path = os.path.join(R7, "timing_single.json")
    if not os.path.exists(path):
        return None
    rows = load(path)
    labels = {"classical_light": "RRT-Connect + shortcut",
              "classical_heavy": "RRT-Connect x5 + shortcut",
              "informed": "Informed RRT* (4k)",
              "tube": "prior + tube (4k)"}
    body = []
    for arm in ("classical_light", "classical_heavy", "informed", "tube"):
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        ms = np.array([r["ms"] for r in rs])
        body.append([labels[arm], len(rs),
                     f"{np.mean([r['success'] for r in rs])*100:.0f}%",
                     f"{ms.mean()/1000:.2f}", f"{ms.std()/1000:.2f}"])
    return ("表 12  单进程墙钟时间（6 场景 × 5 次，无并行争用）",
            os.path.join("research7d/results7d", "timing_single.json"),
            md_table(["方案", "n", "成功率", "均值 (s)", "标准差 (s)"], body))


def table_metric_dependence():
    """Paired comparison of four path metrics, tube vs each baseline."""
    path = os.path.join(R7, "path_metrics.json")
    if not os.path.exists(path):
        return None
    rows = load(path)
    ok = {(r["scene"], r["seed"], r["arm"]): r for r in rows if r.get("success")}
    metrics = [("length", "路径长度"), ("smooth", "平滑度 (越小越好)"),
               ("duration", "时间参数化时长"), ("clearance", "避障裕度 (越大越好)")]
    rng = np.random.default_rng(7)
    body = []
    for base in ("classical_heavy", "informed"):
        for m, ml in metrics:
            xs, ys = [], []
            for (sc, seed, arm) in list(ok):
                if arm != "tube":
                    continue
                b = ok.get((sc, seed, base))
                if b is None:
                    continue
                xs.append(ok[(sc, seed, "tube")][m])
                ys.append(b[m])
            if len(xs) < 8:
                continue
            d = np.array(xs) / np.array(ys) - 1.0
            idx = rng.integers(0, len(d), size=(10_000, len(d)))
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5]) * 100
            from scipy.stats import wilcoxon
            try:
                p = float(wilcoxon(xs, ys).pvalue)
            except ValueError:
                p = 1.0
            body.append([base, ml, len(xs), f"{d.mean()*100:+.1f}%",
                         f"[{lo:+.1f}, {hi:+.1f}]%", f"{p:.4f}"])
    return ("表 13  指标依赖：换四种代价定义后，先验+tube 相对基线的变化",
            os.path.join("research7d/results7d", "path_metrics.json"),
            md_table(["基线", "指标", "n", "变化", "95% CI", "p"], body))


def table_forward():
    path = os.path.join(R7, "forward_validation.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    priors, runs = d["priors"], d["runs"]
    body = []
    for sc in sorted(priors):
        sub = [r for r in runs if r["scene"] == sc]
        pc = np.mean([r["classical"]["success"] for r in sub])
        pp = np.mean([r["prior"]["success"] for r in sub])
        common = [(r["classical"]["cost"], r["prior"]["cost"]) for r in sub
                  if r["classical"]["success"] and r["prior"]["success"]
                  and r["classical"]["cost"] and r["prior"]["cost"]]
        dc = (f"{(np.mean([a for _, a in common]) / np.mean([b for b, _ in common]) - 1) * 100:+.1f}%"
              if common else "—")
        body.append([sc, f"{pc:.0%}", f"{pp:.0%}", f"{(pp - pc) * 100:+.0f} pp", dc,
                     f"{priors[sc]['build_s']:.1f}"
                     + ("" if priors[sc]["path"] else "（无解）")])
    return ("表 14  前瞻验证：8 个未参与归纳的新场景（预注册）",
            os.path.join("research7d/results7d", "forward_validation.json"),
            md_table(["场景", "经典成功率", "先验成功率", "Δ", "代价变化",
                      "先验构建 (s)"], body))


def table_reproduction():
    path = os.path.join(R2, "nirrt_reproduction.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    rows, tests = d["per_method"], d["tests"]
    body = [[r["name"], r["n"], f"{r['first_iter']:.0f}",
             f"{r['median_first_iter']:.0f}", f"{r['initial_cost']:.1f}",
             f"{r['final_cost']:.1f}"] for r in rows]
    head = md_table(["规划器", "n", "首解迭代（均值）", "中位", "首解代价", "最终代价"], body)
    if tests:
        head += "\n\n配对比较（Neural RRT\\* vs RRT\\*）：\n\n"
        head += md_table(["指标", "变化", "95% CI", "p"],
                         [[t["label"], f"{t['pct']:+.1f}%",
                           f"[{t['lo']:+.1f}, {t['hi']:+.1f}]%",
                           f"{t['p']:.4f}"] for t in tests])
    return ("表 15  复现已发表学习方法：Neural RRT\\*（作者 U-Net 流水线）vs RRT\\*",
            os.path.join("research/results", "nirrt_reproduction.json"), head)


def table_bitstar():
    path = os.path.join(R7, "bitstar_baseline.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    rows = [r for r in d["runs"] if r.get("prior")]
    body = []
    for arm, label in (("bitstar", "BIT* (warm-started)"), ("tube", "prior + tube")):
        cells = [r[arm] for r in rows]
        ok = [c for c in cells if c["success"] and c.get("cost")]
        t = [c["ms"] for c in cells if c.get("ms")]
        body.append([label, f"{len(ok)/len(cells):.0%}",
                     f"{np.mean([c['cost'] for c in ok]):.2f}",
                     f"{np.mean(t)/1000:.2f}"])
    paired = [(r["bitstar"]["cost"], r["tube"]["cost"]) for r in rows
              if r["bitstar"]["success"] and r["tube"]["success"]]
    b = np.array([a for a, _ in paired]); t = np.array([x for _, x in paired])
    note = (f"paired n = {len(paired)}: BIT* is "
            f"{(b.mean()-t.mean())/t.mean()*100:+.1f}% versus prior+tube "
            f"({b.mean():.2f} vs {t.mean():.2f}), equal wall clock {d['budget_s']:.0f} s.")
    return ("表 16  最强渐近最优基线：热启动 BIT* 对比先验+tube（6 场景 × 20 种子）",
            os.path.join("research7d/results7d", "bitstar_baseline.json"),
            note + "\n\n" + md_table(["方法", "成功率", "代价", "时间 (s)"], body))


def table_sil():
    path = os.path.join(R2, "sil_long.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    evals = d["eval"]
    maps = sorted({e["map"] for e in evals})
    body = []
    for m in maps:
        f = {e["stage"]: e["first_iter"] for e in evals if e["map"] == m}
        stages = sorted(k for k in f if k > 0 and f[k])
        base = f[0]
        best = min(stages, key=lambda k: f[k])
        worst = max(stages, key=lambda k: f[k])
        body.append([m, f"{base:.0f}", str(best), f"{f[best]:.0f}",
                     f"{f[worst]:.0f}", f"{(f[best]-base)/base*100:+.0f}%"])
    return ("表 17  SIL-RRT* 长程实验：自模仿轮次之间的不稳定（11 轮 × 20 种子）",
            os.path.join("research/results", "sil_long.json"),
            "uniform = round 0; best/worst rounds are selected by first-solution iterations.\n\n"
            + md_table(["地图", "uniform", "最好轮次", "最好", "最差", "相对 uniform"],
                       body))


def table_sil_fix():
    path = os.path.join(R2, "sil_long.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    evals = d["eval"]
    mapname = {"narrow_passage": "narrow passage", "maze": "maze",
               "extreme_narrow": "extreme narrow"}
    body = []
    for m in ("narrow_passage", "maze", "extreme_narrow"):
        f = {e["stage"]: e["first_iter"] for e in evals if e["map"] == m}
        rest = [f[k] for k in sorted(f) if k > 0 and f[k]]
        base = f[0]
        body.append([mapname[m], f"{base:.0f}", f"{rest[0]:.0f}",
                     f"{np.mean(rest):.0f}", f"{min(rest):.0f}",
                     f"{(rest[0]-base)/base*100:+.0f}%"])
    return ("表 18  该跑几轮：第 1 轮对比随机轮次与最优轮次（11 轮 × 20 种子）",
            os.path.join("research/results", "sil_long.json"),
            "random round = mean over rounds 1..11; best round = chosen on the same test set "
            "(selection bias, upper bound only).\n\n"
            + md_table(["地图", "uniform", "第 1 轮", "随机轮次（期望）", "最优轮",
                        "第 1 轮相对 uniform"], body))


def table_regime():
    path = os.path.join(R7, "query_difficulty.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    rows = d["rows"]
    body = []
    for n in d["densities"]:
        sub = [r for r in rows if r["n"] == n]
        cells = [str(n)]
        for arm in ("classic1", "classic5", "tube"):
            a = [r for r in sub if r["arm"] == arm]
            cells.append(f"{np.mean([r['success'] for r in a]):.0%}")
        hard = {r["query"] for r in sub
                if r["arm"] == "classic5" and not r["success"]}
        cells.append(f"{len(hard)}/{d['queries']}")
        body.append(cells)
    return ("表 19  query 难度分布：同一密度下随机抽 %d 个 query" % d["queries"],
            os.path.join("research7d/results7d", "query_difficulty.json"),
            "All three arms run once per query; the last column counts the queries "
            "where five restarts fail.\n\n"
            + md_table(["障碍数", "单次 RRT-Connect", "5 次重启", "先验 + tube",
                        "5 次重启失败"], body))


def table_prior_restart():
    path = os.path.join(R2, "prior_vs_restart_summary.json")
    if not os.path.exists(path):
        return None
    rows = load(path)
    # Holm across the tests reported here
    ps = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    m = len(rows)
    for rank, i in enumerate(ps, 1):
        rows[i]["p_holm"] = min(1.0, rows[i]["p"] * (m - rank + 1))
    body = []
    for r in rows:
        body.append([str(r["budget"]), r["map"].replace("_", " "),
                     f"{r['informed']:.0%}", f"{r['learned']:.0%}",
                     f"{r['delta_pp']:+.0f}", f"{r['b01']}/{r['b10']}",
                     f"{r['p']:.3f}", f"{r['p_holm']:.3f}"])
    return ("表 20  学习先验 vs 重启：同一 query 上的配对比较（每格 40 个 query）",
            os.path.join("research/results", "prior_vs_restart_summary.json"),
            "Both arms get up to five restarts at the same per-run budget; the discordant "
            "column counts (uniform fails, learned succeeds). p is exact McNemar, "
            "p_holm is Holm across all nine tests.\n\n"
            + md_table(["预算", "地图", "uniform", "learned", "Δ (pp)",
                        "Discordant", "p", "p (Holm)"], body))


def table_refine_classical():
    path = os.path.join(R7, "refine_classical.json")
    if not os.path.exists(path):
        return None
    ref = {(r["scenario"], r["seed"]): r for r in load(path)["rows"] if r["success"]}
    cls = load(os.path.join(R7, "classical_baseline.json"))
    tube = {(r["scenario"], r["seed"]): r for r in cls
            if r["arm"] == "tube" and r["success"]}
    heavy = {(r["scenario"], r["seed"]): r for r in cls
             if r["arm"] == "classical_heavy" and r["success"]}
    ks = sorted(set(ref) & set(tube) & set(heavy))
    body = []
    for label, getter, _t in (
            ("classical_heavy (5 restarts + shortcut)", lambda k: heavy[k]["cost_short"], False),
            ("prior + tube refinement", lambda k: tube[k]["cost_short"], False),
            ("**refined classical path**", lambda k: ref[k]["cost_refined"], True)):
        vals = [getter(k) for k in ks]
        t = (f"{np.mean([ref[k]['ms'] for k in ks])/1000:.2f}" if _t else "--")
        body.append([label, f"{np.mean(vals):.2f}", t])
    return ("表 21  决定性对照：把强基线自己的路径做同样的精修",
            os.path.join("research7d/results7d", "refine_classical.json"),
            f"n = {len(ks)} jointly successful pairs; all three paths are shortened. "
            "The third row uses no prior at all.\n\n"
            + md_table(["臂", "代价 (rad)", "精修时间 (s)"], body))


def table_unified_stats():
    path = os.path.join(ROOT, "paper", "stats_unified.json")
    if not os.path.exists(path):
        return None
    from json import load as jload
    data = jload(open(path, encoding="utf-8"))
    body = []
    for fam, label, st in data:
        if not st:
            continue
        eq = "--" if st.get("equivalent") is None else ("yes" if st["equivalent"] else "no")
        body.append([fam, label, str(st["n"]), f"{st['rel']*100:+.1f}%",
                     f"{st['p']:.4f}", f"{st.get('p_bh', float('nan')):.4f}", eq])
    return ("表 22  全文所有检验的统一清单（族内 BH-FDR，SESOI = 5%）",
            "paper/stats_unified.json",
            "Every row is recomputed from the per-run records; Benjamini-Hochberg "
            "within each family, Holm for the primary family. The last column is the "
            "TOST equivalence verdict.\n\n"
            + md_table(["族", "比较", "n", "差异", "p", "p (BH)", "等价"], body))


def table_scene_clustered():
    path = os.path.join(ROOT, "paper", "stats_scene_clustered.json")
    if not os.path.exists(path):
        return None
    data = load(path)
    body = []
    for d in data:
        body.append([d["comparison"], str(len(d["per_scene"])),
                     f"{d['pooled_mean']:+.2f}",
                     f"[{d['ci_pooled'][0]:+.2f}, {d['ci_pooled'][1]:+.2f}]",
                     f"[{d['ci_clustered'][0]:+.2f}, {d['ci_clustered'][1]:+.2f}]",
                     f"{d['negative_scenes']}/{len(d['per_scene'])}",
                     f"{d['sign_p']:.3f}"])
    return ("表 23  场景聚类推断：把场景当作抽样单位重算 7-DOF 的代价比较",
            "paper/stats_scene_clustered.json",
            "The pooled CI treats 180 (scene, seed) pairs as independent; the clustered CI resamples scenes."
            "\n\n"
            + md_table(["比较", "场景", "均值差", "池化 95% CI", "聚类 95% CI",
                        "同向场景", "符号检验 p"], body))


def table_one_round():
    path = os.path.join(R2, "sil_one_round.json")
    if not os.path.exists(path):
        return None
    d = load(path)
    rows = d["rows"]
    qsets = d["query_sets"]
    body = []
    for name, qs in qsets.items():
        for kind in ("narrow_passage", "maze", "extreme_narrow"):
            a = {r["seed"]: r for r in rows if r["map"] == kind and r["stage"] == 0
                 and r["qset"] == qs and r["success"]}
            b = {r["seed"]: r for r in rows if r["map"] == kind and r["stage"] == 1
                 and r["qset"] == qs and r["success"]}
            ks = sorted(set(a) & set(b))
            if len(ks) < 5:
                continue
            x = np.mean([a[k]["first"] for k in ks])
            y = np.mean([b[k]["first"] for k in ks])
            try:
                from scipy.stats import wilcoxon
                p = wilcoxon([a[k]["first"] for k in ks],
                             [b[k]["first"] for k in ks]).pvalue
            except Exception:
                p = float("nan")
            body.append([name, kind.replace("_", " "), str(len(ks)), f"{x:.0f}",
                         f"{y:.0f}", f"{(y-x)/x*100:+.0f}%", f"{p:.3f}"])
    return ("表 24  只跑一轮的验证：两个独立查询集上的配对比较",
            os.path.join("research/results", "sil_one_round.json"),
            "original and fresh are two different query sets; 20 seeds each, paired on seeds where both succeed."
            "\n\n"
            + md_table(["查询集", "地图", "配对", "uniform", "第 1 轮", "变化", "p"], body))


def table_movingai():
    path = os.path.join(R2, "movingai_runs.json")
    if not os.path.exists(path):
        return None
    rows = load(path)
    methods = ("rrt", "informed", "oracle", "corridor", "random")
    labels = {"rrt": "RRT*", "informed": "Informed RRT*",
              "oracle": "oracle 先验", "corridor": "corridor 先验",
              "random": "random 先验（对照）"}
    body = []
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        ok = [r for r in rs if r["success"]]
        cost = [r["cost"] for r in ok]
        first = [r["first_iter"] for r in ok if r.get("first_iter")]
        states = [r["edge_checks"] for r in rs]
        body.append([labels[m], f"{len(ok)/len(rs):.0%}",
                     f"{np.mean(cost):.2f}" if cost else "-",
                     f"{np.mean(first):.0f}" if first else "-",
                     f"{np.mean(states):.0f}"])
    return ("表 9  公开基准（MovingAI 迷宫 100x100 裁剪，8 例 × 10 次）",
            os.path.join("research/results", "movingai_runs.json"),
            md_table(["方法", "成功率", "最终代价", "首解迭代", "碰撞检测"], body))


def main():
    parts = ["# 论文用表（自动生成，勿手改）\n",
             "所有数字由 `paper/build_tables.py` 从逐次运行记录重新计算。\n"]
    fns = [table_2d_priors, table_2d_mechanisms, table_7d_planners,
           table_7d_classical, table_7d_prior_ablation,
           table_7d_equal_time, table_quality_transfer, table_insurance,
           table_refine_gain, table_premium_retries, table_timing,
           table_metric_dependence, table_forward, table_reproduction,
           table_bitstar, table_sil, table_sil_fix, table_regime,
           table_prior_restart, table_refine_classical,
           table_unified_stats, table_scene_clustered, table_one_round,
           table_movingai]
    for fn in fns:
        res = fn()
        if res is None:
            continue
        title, src, table = res
        parts.append(f"\n## {title}\n\n来源：`{src}`\n\n{table}\n")
    txt = "\n".join(parts)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print(f"\nwritten -> {OUT}")


if __name__ == "__main__":
    main()

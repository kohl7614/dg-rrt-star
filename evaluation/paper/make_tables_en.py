"""Translate the generated tables into English for the submission PDF.

`build_tables.py` emits Chinese captions and column headers because that is the
project's working language. The paper is in English, so this script maps the
captions and headers and writes `tables_en.md`; `make_latex.py` then typesets
the tables the main text does not already inline.

Only captions and column headers are translated -- every number comes straight
from `tables.md`, so the two files cannot disagree.
"""

from __future__ import annotations

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "tables.md")
OUT = os.path.join(HERE, "tables_en.md")

CAPTIONS = {
    1: "2D prior comparison (100x100, p = 0.3, 50 runs per cell)",
    2: "2D mechanism comparison: prior as a sampling distribution versus as an initial solution (30 runs per cell)",
    3: "7-DOF main results (KUKA iiwa, self-collision on, 6 scenes x 30 runs, pooled by family)",
    4: "Strongest non-learned baseline comparison (6 scenes x 30 runs)",
    5: "Prior-source ablation (6 scenes x 30 runs)",
    6: "Budget allocation: cheap prior + 4k / + 12k / good prior + 4k (6 scenes x 30 runs)",
    7: "Prior quality transfer (successful tube_own runs)",
    8: "The insurance experiment on hard scenes (scenes the classical pipeline fails)",
    9: "Public benchmark (MovingAI maze crops, 8 cases x 10 runs)",
    10: "Spending the insurance premium on retries: an equal-amortised-budget control",
    11: "Refinement gain over a feasible prior (the success rate is guaranteed by seeding, not discovered)",
    12: "Single-process wall-clock timing (6 scenes x 5 runs, no worker contention)",
    13: "Metric dependence: the prior arm against each baseline under four cost definitions",
    14: "Pre-registered forward validation on 8 fresh scenes",
    15: "Reproduction of a published learned method: Neural RRT* (the authors' U-Net pipeline) versus RRT*",
    19: "Query difficulty at two densities: 30 random queries per level",
    18: "How many rounds to run: round 1 against a random round and the best round (11 rounds x 20 seeds)",
    17: "SIL-RRT* self-imitation: performance after each round on the same held-out queries",
    21: "The decisive control: the strong baseline's own path gets the same refinement",
    24: "Validating the one-round rule: paired comparison on two independent query sets",
    23: "Scene-clustered inference: the scene as the sampling unit for the 7-DOF cost comparisons",
    22: "Every test in the paper, with family-wise correction and a TOST equivalence verdict (SESOI = 5%)",
    20: "Learned prior versus restarting: paired comparison on identical queries (40 queries per cell)",
    16: "Strongest asymptotically-optimal baseline: warm-started BIT* versus prior + tube (6 scenes x 20 seeds)",
}

CELLS = {
    "配对": "paired",
    "查询集": "query set",
    "聚类 95% CI": "clustered 95% CI",
    "池化 95% CI": "pooled 95% CI",
    "均值差": "mean diff",
    "符号检验 p": "sign test p",
    "同向场景": "same-direction scenes",
    "等价": "equivalent",
    "p (BH)": "p (BH)",
    "差异": "difference",
    "比较": "comparison",
    "族": "family",
    "精修时间 (s)": "refinement (s)",
    "代价 (rad)": "cost (rad)",
    "臂": "arm",
    "p (Holm)": "p (Holm)",
    "Discordant": "discordant",
    "Δ (pp)": "Δ (pp)",
    "预算": "budget",
    "5 次重启失败": "queries where 5 restarts fail",
    "先验 + tube": "prior + tube",
    "5 次重启": "five restarts",
    "单次 RRT-Connect": "one RRT-Connect",
    "障碍数": "obstacles",
    "最好轮次": "best round",
    "最好": "best",
    "最差": "worst",
    "第 1 轮": "round 1",
    "随机轮次（期望）": "random round (mean)",
    "最优轮": "best round (oracle)",
    "第 1 轮相对 uniform": "round 1 vs uniform",
    "相对 uniform": "vs uniform",
    "n": "n", "p": "p", "Δ": "Δ", "95% CI": "95% CI",
    "中位": "median", "代价": "cost", "代价变化": "Δcost",
    "先验": "prior", "先验+精修": "prior + refine",
    "先验/最终 代价比（中位）": "prior/final cost ratio (median)",
    "先验代价": "prior cost", "先验分位": "prior quartile",
    "先验成功率": "prior success", "先验构建 (s)": "prior build (s)",
    "变体": "variant", "变化": "change",
    "地图": "map", "场景": "scene", "家族": "family",
    "均值 (s)": "mean (s)", "基线": "baseline",
    "成功率": "success", "指标": "metric",
    "提案代价": "proposal cost", "摊销预算 (s)": "amortised budget (s)",
    "改善": "improvement", "方案": "arm", "方法": "method",
    "时间 (s)": "time (s)", "最终代价": "final cost",
    "标准差 (s)": "std (s)", "短化后代价": "shortened cost",
    "碰撞检测": "checks", "等预算重试": "equal-budget retries",
    "精修后代价": "cost after refinement", "精修耗时 (s)": "refinement (s)",
    "经典×5": "classical x5", "经典成功率": "classical success",
    "规划器": "planner", "规划时间 (s)": "plan time (s)",
    "路径代价": "path cost", "重试次数": "restarts",
    "首解代价": "cost of first solution", "首解迭代": "first-solution iterations",
    "首解迭代（均值）": "first solution (mean)",
    "（先验）": "(prior)", "（无解）": " (no solution)",
    "最好 25%": "best 25%", "最差 25%": "worst 25%",
    "第二": "2nd", "第三": "3rd",
    "nan": "—", "（无解）": " (no solution)",
}

DESCRIPTIONS = {
    "来源：": "source: ",
}


# body labels and multi-word phrases, applied longest-first as substrings
PHRASES = [
    ("首解迭代", "first-solution iterations"),
    ("昂贵先验+精修", "expensive prior + refine"),
    ("便宜先验+精修", "cheap prior + refine"),
    ("经典管线", "classical pipeline"),
    ("先验+精修", "prior + refine"),
    ("平滑度 (越小越好)", "smoothness (lower is better)"),
    ("避障裕度 (越大越好)", "clearance (higher is better)"),
    ("时间参数化时长", "time-parameterised duration"),
    ("路径长度", "length"),
    ("（无解）", " (no solution)"),
    ("（先验）", "(prior)"),
    ("线性拟合", "linear fit"),
    ("最终", "final"),
    ("先验", "prior"),
    ("对 Informed", "vs Informed"),
    ("对照", "control"),
    ("配对比较", "Paired comparison"),
    ("（", " ("),
    ("）", ")"),
    ("；", "; "),
    ("，", ", "),
]


def translate_cell(cell: str) -> str:
    c = cell.strip()
    if not c:
        return c
    if c in CELLS:
        return CELLS[c]
    for zh, en in PHRASES:
        if zh in c:
            c = c.replace(zh, en)
    return c


def main():
    md = open(SRC, encoding="utf-8").read().replace("\r\n", "\n")
    out, current = [], None
    for ln in md.split("\n"):
        m = re.match(r"^## 表 (\d+)\s+(.*)$", ln)
        if m:
            num = int(m.group(1))
            current = num
            title = CAPTIONS.get(num, m.group(2))
            out.append(f"## Table {num}. {title}")
            continue
        if ln.startswith("来源："):
            out.append("source: `" + ln.replace("来源：", "").strip().strip("`") + "`")
            continue
        if ln.startswith("|"):
            cells = [translate_cell(c) for c in ln.strip().strip("|").split("|")]
            out.append("| " + " | ".join(cells) + " |")
            continue
        if (re.search(r"[\u4e00-\u9fff]", ln)
                and not ln.startswith("#")
                and "所有数字由" not in ln):
            out.append(translate_cell(ln))
            continue
        if ln.startswith("n=") or ln.startswith("n ="):
            out.append(translate_cell(ln))
            continue
        if ln.startswith("# 论文用表"):
            out.append("# Tables (auto-generated by build_tables.py -- do not edit)")
            continue
        if ln.startswith("所有数字由"):
            out.append("Every number is recomputed from the per-run records; "
                       "captions and column headers are translated for the paper.")
            continue
        out.append(ln)

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))

    n_tables = len(re.findall(r"^## Table \d+\.", "\n".join(out), re.M))
    print(f"wrote {OUT}: {n_tables} tables")
    missing = [i for i in range(1, 17) if not re.search(rf"^## Table {i}\.", "\n".join(out), re.M)]
    if missing:
        print("tables missing from tables.md:", missing)


if __name__ == "__main__":
    main()

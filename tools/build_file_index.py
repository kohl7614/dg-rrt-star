"""Generate FILE_INDEX.md: a one-line description for every tracked file.

The index is meant to let a visitor (or the author, six months later) understand
what each file is *for* without opening it. Descriptions come from three places,
in priority order:

  1. CURATED   -- hand-written notes for the files that matter most;
  2. the file itself -- module docstring for .py, first heading for .md,
     record count for .json, section name for .tex;
  3. a rule based on the path and file name -- e.g. convergence_*.png are
     "paper convergence curves", experiment json files are "per-run records".

Run from the repository root:

    python tools/build_file_index.py
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "FILE_INDEX.md")

# --------------------------------------------------------------------------
# 1. curated notes for the files a reader is most likely to look for
# --------------------------------------------------------------------------
CURATED = {
    "models/README.md": "★ 网络定义的架构对照、训练记录目录、权重缺失说明与重建步骤",
    "README.md": "项目主页：这是什么、关键结果、目录导航（先读这个）",
    "REPRODUCE.md": "复现指南：两条线（原方法 / 评测研究）的完整命令与常见坑",
    "FILE_INDEX.md": "本文件：每个文件的一句话说明（自动生成）",
    "RESEARCH_NOTE.md": "研究笔记：项目从扩散模型到 UNet 再到评测研究的演进记录",
    "requirements.txt": "原方法依赖（训练需要 torch）",
    "requirements-research.txt": "评测研究依赖（**不需要 torch**，仅 numpy/scipy/matplotlib/pybullet）",
    "config_reproduction.py": "论文参数的唯一真源；改参数先改这里",
    "paper_revision_prompt.txt": "论文修订用的提示词与最终数字备忘",

    # ---- 原方法（2026-12 重命名后）----
    "config_reproduction.py": "论文参数的唯一真源；改参数先改这里",
    "data_heatmap_3maps.py": "★ 造数据：3 张固定地图 × 1500 次 Informed RRT* → 32×32 高斯热力图（论文主数据集）",
    "data_heatmap_3maps_ends.py": "同上，并把起点/终点坐标一并存下（给 FiLM 条件用）",
    "data_heatmap_varied.py": "“A+C”数据集：多样地图 × 多样起终点对",
    "data_pathmask.py": "路径掩码（高斯盘）标签",
    "data_pathmask_gauss.py": "路径掩码变体（半径 1.0 高斯盘）",
    "data_add_ends.py": "给已有 .pt 补起终点坐标，避免重跑 4500 次 RRT*",
    "train_unet_3maps.py": "★ 论文最终模型：UNet_Medium 直接回归热力图（AdamW + AMP + Dice/Weighted BCE）",
    "train_ddpm_3maps.py": "DDPM 扩散训练（阶段①，已废弃；记录“扩散不如直接回归”）",
    "train_unet_3maps_film.py": "UNet + FiLM（起终点条件）",
    "train_unet_varied.py": "纯 UNet，训练于多样起终点数据",
    "train_unet_varied_film.py": "UNet + FiLM，训练于多样起终点数据",
    "train_unet_attention.py": "注意力 UNet + 障碍感知损失（阶段④）",
    "eval_reproduction_3maps.py": "★ 完整复现：3 图 × 4 方法 × 50 次 × 2000 迭代（论文 Figure 4）",
    "eval_ablation_p03.py": "p=0.3 消融（使用旧 checkpoint 命名）",
    "eval_ablation_unet.py": "用论文最终模型做消融",
    "eval_ablation_ddpm.py": "DDPM 与 UNet 对照",
    "eval_multimap.py": "3 张图上 DG-RRT* vs RRT*",
    "eval_extreme_quick.py": "extreme_narrow 上的快速验证（骨架化 + 椭圆）",
    "eval_attention_adaptive.py": "注意力模型 + 自适应采样（p 从 0.1 爬到 0.5）",
    "diag_bottleneck.py": "数据质量 / 损失 / 预测的深度诊断",
    "diag_heatmap_diffusion.py": "新旧扩散模型的热力图质量对比",
    "diag_heatmap_metrics.py": "mask-aware 热力图指标",
    "diag_heatmap_vs_gt.py": "热力图与高斯真值比较（论文 Figure 5）",
    "fig_convergence.py": "从 results_p03.json 画论文 Figure 4",
    "HISTORY.md": "★ 脚本谱系与命名对照：四条演化线、每个脚本读什么写什么",
    # ---- 原方法 ----
    "original-approach/planners/rrt_star_base.py": "RRT* 基线：采样→最近邻→steer→碰撞→选父→rewire→回溯",
    "original-approach/planners/diffusion_guided_rrt_star.py": "DG-RRT*：只重写 _random_sample 与 plan 的主循环，其余复用基线",
    "original-approach/models/unet_32.py": "★ UNet_Medium（13.7M 参数），最终使用的热力图回归网络",
    "original-approach/models/unet.py": "早期 CondUNet 变体（已废弃，保留作对照）",
    "original-approach/models/unet_light.py": "早期轻量 UNet 变体（已废弃）",
    "original-approach/models/diffusion.py": "DDPM 训练与采样（已废弃；记录“扩散不如直接回归”这一结论）",
    "original-approach/models/diffusion_unet.py": "扩散模型用的 UNet 变体（已废弃）",
    "original-approach/losses/__init__.py": "损失函数导出",
    "original-approach/utils/grid_map.py": "栅格地图、障碍物膨胀、碰撞检测（Bresenham）",
    "original-approach/utils/geometry.py": "几何工具：距离、steer、插值",
    "original-approach/train/train_heatmap.py": "热力图网络训练入口",

    # ---- 评测研究：2D ----
    "evaluation/research/harness.py": "★ 2D 评测框架：把“先验”作为外生变量注入（oracle/corridor/random/flat），并复用未修改的 RRT*",
    "evaluation/research/configs.py": "地图与先验的配置定义",
    "evaluation/research/methods.py": "方法定义与工厂函数",
    "evaluation/research/experiments.py": "主实验（study A）：先验种类 × 地图 × 种子的批量运行",
    "evaluation/research/analyze.py": "study A 的统计与报告生成",
    "evaluation/research/study_d.py": "机制消融 D：先验当采样分布 vs 当初始解",
    "evaluation/research/study_e.py": "机制消融 E：先验精度的影响",
    "evaluation/research/study_f.py": "机制消融 F：warm start 与 tube 精修的对比（论文表 2）",
    "evaluation/research/analyze_f.py": "study F 的统计",
    "evaluation/research/movingai.py": "MovingAI .map/.scen 解析与 100×100 裁剪",
    "evaluation/research/build_movingai_cases.py": "从公开迷宫筛出可解用例（先筛后评）",
    "evaluation/research/run_movingai.py": "公开基准对比：RRT*/Informed/oracle/corridor/random（论文表 9）",
    "evaluation/research/learned_prior.py": "用 numpy 训练的小型 MLP 先验（无 torch），作为“真正学出来的先验”的旁证",
    "evaluation/research/repro_nirrt_compare.py": "复现分析：Neural RRT* vs RRT*（论文表 15）",
    "evaluation/research/REPRODUCTION_NOTES.md": "★ 复现已发表方法的完整记录：代码可用性、GPU 配置、结果、踩过的坑",

    # ---- 评测研究：7-DOF ----
    "evaluation/research7d/README.md": "★ 7-DOF 完整研究报告（600+ 行，含 5 次失败尝试与每一次结论修正）",
    "evaluation/research7d/PREREGISTRATION.md": "前瞻验证的预注册文件（写在生成任何新数据之前）",
    "evaluation/research7d/problem.py": "★ 7-DOF 场景与碰撞检测：KUKA iiwa、自碰撞、状态缓存、6 主场景 + 生成的变体",
    "evaluation/research7d/planners7d.py": "★ 7-DOF 规划器：RRT-Connect / RRT* / Informed / 先验精修（warm start + tube）",
    "evaluation/research7d/bitstar.py": "BIT*（k-NN 边集 + 惰性边评估）；实现局限见 README §13.1",
    "evaluation/research7d/make_scenarios.py": "生成 6 个主场景的起终点对",
    "evaluation/research7d/run_baselines.py": "主实验：5 规划器 × 6 场景 × 30 种子（论文表 3）",
    "evaluation/research7d/run_classical.py": "最强非学习基线：RRT-Connect 多次重启 + 重短化（论文表 4）",
    "evaluation/research7d/run_prior_ablation.py": "先验内容/质量消融（论文表 5、7）",
    "evaluation/research7d/run_equal_time.py": "预算分配：便宜先验+4k / +12k / 好先验+4k（论文表 6）",
    "evaluation/research7d/run_premium_vs_retries.py": "★ 等摊销预算的对照：把保险费花在重试上（论文表 10）",
    "evaluation/research7d/run_insurance_suite.py": "硬场景“保险”实验（论文表 8、11）",
    "evaluation/research7d/run_forward_validation.py": "★ 前瞻验证：8 个未参与归纳的新场景（论文表 14）",
    "evaluation/research7d/run_metrics.py": "四种代价指标重测：长度/平滑度/时长/避障裕度（论文表 13）",
    "evaluation/research7d/run_timing.py": "单进程墙钟计时（论文表 12）",
    "evaluation/research7d/analyze_significance.py": "★ 全部比较的 bootstrap CI 与 Holm 校正（论文 §4.4）",
    "evaluation/research7d/analyze_metrics.py": "四指标的配对比较",
    "evaluation/research7d/analyze_forward.py": "前瞻验证的判定（含一个实现错误的如实记录）",
    "evaluation/research7d/screen_scenarios.py": "用经典管线筛场景难度",
    "evaluation/research7d/check_solvable.py": "单场景可解性检验（升级式搜索）",
    "evaluation/research7d/append_scenarios.py": "只补生成缺失场景的起终点对，不重写已有结果",
    "evaluation/research7d/calibrate_slot.py": "被否决的窄缝几何①：箱体参数扫描",
    "evaluation/research7d/calibrate_slot2.py": "被否决的窄缝几何②：竖直窄缝扫描",
    "evaluation/research7d/make_slot_pair.py": "被否决的窄缝几何③：起终点生成",

    # ---- 论文 ----
    "evaluation/paper/draft_en.md": "★ 英文稿（投稿版）：10 个结果小节、引用 15 篇",
    "evaluation/paper/draft.md": "中文稿：更详细的推导与写作底稿",
    "evaluation/paper/build_tables.py": "★ 从逐次运行记录重算全部 15 张表（数字不可能与数据不一致）",
    "evaluation/paper/make_figures.py": "★ 从逐次运行记录重画 4 张图（PDF + PNG）",
    "evaluation/paper/tables.md": "生成的表格（勿手改）",

    # ---- 文档 ----
    "evaluation/docs/01-这项科研在做什么.md": "研究解读：这个项目到底在解决什么问题",
    "evaluation/docs/02-代码阅读与改造路线.md": "代码阅读顺序与改造路线",
    "evaluation/docs/02b-更好的方法.md": "对原方法的改进设想",
    "evaluation/docs/03-仓库整理方案.md": "目录整理方案（tools/reorganize.py 的说明）",
    "evaluation/docs/04-代码问题清单.md": "代码问题清单与修复记录",
    "evaluation/docs/05-论文终稿核对.md": "论文终稿与仓库结果的一致性核对",
    "evaluation/docs/06-总结-先验到底买什么.md": "★ 一页纸结论：先验买到什么、三次假设反转",
    "tools/reorganize.py": "目录整理脚本（幂等、只移动不删除、可回滚）；尚未对真实仓库执行",
}

# --------------------------------------------------------------------------
# 2. path / name rules
# --------------------------------------------------------------------------
DIR_NOTES = {
    "original-approach": "原论文方法 DG-RRT*（UNet 热力图 + RRT* 引导）",
    "original-approach/planners": "原方法的规划器实现",
    "original-approach/models": "网络与扩散模型（含训练曲线、checkpoints）",
    "original-approach/losses": "损失函数",
    "original-approach/utils": "栅格地图、碰撞检测、几何",
    "original-approach/train": "训练入口",
    "original-approach/experiments": "原论文的实验结果（json + 收敛曲线）",
    "original-approach/figures": "论文与答辩用图",
    "original-approach/ppt_images": "答辩 PPT 用图",
    "original-approach/debug_heatmaps": "热力图调试产物",
    "original-approach/debug_plots": "调试绘图",
    "original-approach/data": "造数据脚本的输出目录（.pt 不入库）",
    "original-approach/legacy_diffusion": "第 0 代：航点数据 + 条件扩散（已淘汰，保留作记录）",
    "evaluation/research": "★ 评测研究（2D）",
    "evaluation/research/results": "2D 评测的逐次运行记录",
    "evaluation/research7d": "★ 评测研究（7-DOF）",
    "evaluation/research7d/results7d": "7-DOF 逐次运行记录（表与图的唯一真源）",
    "evaluation/research7d/figures7d": "7-DOF 生成的图",
    "evaluation/paper": "论文稿、表格与图",
    "evaluation/docs": "中文文档",
    "tools": "工具脚本",
}

SUFFIX_RULES = [
    ("convergence_p03_", "论文 Figure 4 的收敛曲线（p=0.3）"),
    ("convergence", "收敛曲线"),
    ("heatmap", "热力图可视化"),
    ("ablation", "消融实验图"),
    ("results", "实验结果数据"),
    ("_runs", "逐次运行记录"),
    ("_cases", "筛选出的测试用例"),
    ("_refs", "参考先验缓存"),
]


def rule_description(path: str) -> str:
    name = os.path.basename(path)
    d = os.path.dirname(path)
    if path.endswith(".aux"):
        return "LaTeX 编译产物（可安全删除）"
    if path.endswith(".log"):
        return "LaTeX 编译日志"
    if path.endswith(".png") or path.endswith(".pdf"):
        for key, note in SUFFIX_RULES:
            if key in name:
                return note
        if "figures" in d:
            return "论文/答辩用图"
        if "results7d" in d or "figures7d" in d:
            return "7-DOF 结果图"
        if "checkpoints" in d:
            return "训练曲线 / 权重检查点"
        return "图"
    if path.endswith(".json"):
        try:
            with open(os.path.join(ROOT, path), encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return f"运行记录（{len(data)} 条）"
            if isinstance(data, dict):
                keys = list(data)[:4]
                return f"配置/结果（{len(data)} 个键：{', '.join(map(str, keys))}…）"
        except Exception:
            pass
        return "数据文件"
    if path.endswith(".tex"):
        return "论文 LaTeX 源文件"
    if path.endswith(".txt"):
        return "文本记录"
    return ""


def file_description(path: str) -> str:
    if path in CURATED:
        return CURATED[path]
    full = os.path.join(ROOT, path)
    try:
        if path.endswith(".py"):
            src = open(full, encoding="utf-8", errors="replace").read()
            doc = ast.get_docstring(ast.parse(src)) or ""
            first = " ".join(doc.strip().splitlines()[:1]).strip()
            if first:
                return first[:120]
        elif path.endswith(".md"):
            for ln in open(full, encoding="utf-8", errors="replace"):
                if ln.startswith("#"):
                    return ln.lstrip("#").strip()[:120]
                if ln.strip() and not ln.startswith(("---", ">", "*")):
                    return ln.strip()[:120]
    except Exception:
        pass
    desc = rule_description(path)
    if desc:
        return desc
    base = os.path.basename(path)
    if base == "__init__.py":
        return "包的导出入口"
    if path.endswith(".py"):
        return "脚本（无模块 docstring）"
    return "（无说明）"


def main():
    files = subprocess.run(["git", "-c", "core.quotepath=false", "ls-files"],
                           cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8").stdout.split("\n")
    files = [f.strip() for f in files if f.strip()]
    if not files:
        print("no tracked files; run inside the repository")
        return

    groups = defaultdict(list)
    for f in files:
        parts = f.split("/")
        if len(parts) == 1:
            top = "(根目录)"
        elif parts[0] in ("evaluation", "original-approach") and len(parts) >= 3:
            top = "/".join(parts[:2])
        else:
            top = parts[0]
        if f.startswith("evaluation/research/results"):
            top = "evaluation/research/results"
        elif f.startswith("evaluation/research7d/results7d"):
            top = "evaluation/research7d/results7d"
        elif f.startswith("evaluation/research7d/figures7d"):
            top = "evaluation/research7d/figures7d"
        groups[top].append(f)

    order = ["README.md", "REPRODUCE.md", "FILE_INDEX.md",
             "evaluation", "evaluation/paper", "evaluation/paper/submission",
             "evaluation/research",
             "evaluation/research/results", "evaluation/research7d",
             "evaluation/research7d/results7d", "evaluation/research7d/figures7d",
             "evaluation/docs", "original-approach", "original-approach/planners",
             "original-approach/models", "original-approach/losses",
             "original-approach/utils", "original-approach/train",
             "original-approach/data",
             "original-approach/legacy_diffusion",
             "original-approach/experiments",
             "original-approach/figures", "original-approach/debug_heatmaps",
             "original-approach/debug_plots", "original-approach/ppt_images",
             "tools"]
    seen = set()
    ordered = []
    for k in order:
        if k in groups:
            ordered.append(k)
            seen.add(k)
    ordered += [k for k in sorted(groups) if k not in seen]

    lines = ["# 文件索引 / File Index", "",
             "> 每个文件的一句话说明。本文件由 `tools/build_file_index.py` 自动生成，",
             "> 关键文件的说明是人工写的（见脚本里的 `CURATED`），其余来自模块 docstring、",
             "> 文件首行标题或按路径规则推断。", "",
             f"共 **{len(files)}** 个受版本控制的文件。", ""]

    counts = {k: len(v) for k, v in groups.items()}
    lines += ["## 总览", "", "| 目录 | 文件数 | 内容 |", "|---|---|---|"]
    for k in ordered:
        note = DIR_NOTES.get(k, "—")
        lines.append(f"| `{k}` | {counts[k]} | {note} |")
    lines.append("")

    for k in ordered:
        items = sorted(groups[k])
        lines += [f"## `{k}`" if k != "(根目录)" else "## 根目录脚本", ""]
        if k in DIR_NOTES:
            lines += [f"*{DIR_NOTES[k]}*", ""]
        lines += ["| 文件 | 说明 |", "|---|---|"]
        for f in items:
            desc = file_description(f).replace("|", "\\|")
            lines.append(f"| `{os.path.basename(f)}` | {desc} |")
        lines.append("")

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {OUT} ({len(files)} files, {len(ordered)} groups)")


if __name__ == "__main__":
    main()

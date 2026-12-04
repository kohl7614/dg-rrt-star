#!/usr/bin/env python3
"""Reorganise the dg-rrt-star repository into a legible, reproducible layout.

.. deprecated:: 2026-12
   **Superseded.**  The repository was restructured by hand into
   ``evaluation/`` + ``original-approach/``, and the root scripts were renamed
   (see ``original-approach/HISTORY.md``).  The move tables below still
   describe the *old* plan, so this script no longer matches the tree and will
   report most entries as conflicts.  It is kept as the record of that plan --
   re-derive the tables before running it again.

Design rules
------------
1. **Never deletes anything.**  Every file is either kept or *moved* into
   ``archive/``.  Nothing is overwritten; a destination that already exists
   makes the move a no-op and is reported as a conflict.
2. **Never touches the importable core.**  ``planners/``, ``models/``,
   ``losses/``, ``utils/``, ``diffusion_utils.py`` and
   ``config_reproduction.py`` stay exactly where they are, so ``import``
   statements keep working.
3. **Rewrites the repo-root anchor** in the entry scripts it moves, so that
   ``os.path.dirname(os.path.abspath(__file__))`` still resolves to the
   repository root from the new, deeper location.
4. **Idempotent.**  Re-running after a successful run changes nothing.

Usage
-----
    python tools/reorganize.py                # dry run, prints the plan
    python tools/reorganize.py --apply        # perform the moves
    python tools/reorganize.py --apply --install-docs DIR
                                              # also copy the docs bundle
                                              # (README/requirements/docs) in

The run writes ``archive/MANIFEST.md`` (what moved and why) and
``archive/undo.ps1`` (a script that puts every file back).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ----------------------------------------------------------------------
# Repo-root discovery: this file lives in <repo>/tools/reorganize.py
# ----------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent

#: Top-level directories that are never pruned even when they end up empty.
PROTECTED_DIRS = {
    "planners", "models", "losses", "utils", "scripts",
    "experiments", "paper", "docs", "tools", "archive",
}

#: Directories that hold the importable core.  Used by the safety check.
CORE_DIRS = ("planners", "models", "losses", "utils")
CORE_ROOT_FILES = ("diffusion_utils.py", "config_reproduction.py")


@dataclass
class Move:
    src: str            # posix path relative to repo root
    dst: str
    reason: str
    rewrite_anchor: bool = False   # fix the __file__-based repo root?
    note: str = ""


@dataclass
class Plan:
    moves: list[Move] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)

    def by_dst_root(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for m in self.moves:
            top = m.dst.split("/")[0]
            counts[top] = counts.get(top, 0) + 1
        return dict(sorted(counts.items()))


# ----------------------------------------------------------------------
# The plan
# ----------------------------------------------------------------------

def build_plan() -> Plan:
    """Return the intended file moves, highest priority first."""
    p = Plan()

    def add(src, dst, reason, rewrite=False, note=""):
        p.moves.append(Move(src, dst, reason, rewrite, note))

    # -- 1. duplicates (must be handled before their parent directory) ----
    add("ppt_images/table_full.png",
        "archive/duplicates/table_full.png",
        "与 ppt_images/table.png 是同一个文件（Git blob 相同），删掉一个")

    # -- 2. live entry points -> scripts/ ---------------------------------
    add("gen_data_final_32.py", "scripts/data/generate_dataset.py",
        "最终版数据生成入口（32x32、4500 样本）", rewrite=True)
    add("train_final_32.py", "scripts/train/train_heatmap.py",
        "最终版训练入口（UNet_Medium 直接回归热力图）", rewrite=True)
    add("experiments/final_comparison.py", "scripts/eval/evaluate.py",
        "最终评测入口（RRT* / Informed RRT* / DG-RRT* 三/四方法对比）", rewrite=True)

    # -- 3. paper assets -> paper/ ----------------------------------------
    for f in ("dg_rrt_algorithm.tex", "dg_rrt_algorithm_v2.tex",
              "dg_rrt_algorithm_v3.tex", "formula1.tex", "formula1_problem.tex",
              "formula2.tex", "formula2_sampling.tex", "formula2_v2.tex",
              "formula3.tex", "formula3_gaussian.tex", "formula3_v2.tex",
              "formula4.tex", "formula4_loss.tex", "formula4_v2.tex",
              "system_framework.tex", "table_comparison.tex",
              "unet_architecture.tex", "math_commands.tex"):
        add(f"figures/{f}", f"paper/tex/{f}", "论文/答辩用的 LaTeX 源码")

    for f in ("dg_rrt_algorithm_v2.aux", "dg_rrt_algorithm_v3.aux",
              "formula1.aux", "formula1_problem.aux", "formula2.aux",
              "formula2_sampling.aux", "formula2_v2.aux", "formula3.aux",
              "formula3_gaussian.aux", "formula3_v2.aux", "formula4.aux",
              "formula4_loss.aux", "formula4_v2.aux", "system_framework.aux",
              "table_comparison.aux"):
        add(f"figures/{f}", f"paper/tex/build/{f}",
            "LaTeX 编译中间产物，不是源码")

    for f in ("draw_maps.py", "draw_maps_final.py", "draw_maps_v2.py",
              "generate_ac_figures.py", "generate_convergence.py"):
        add(f"figures/{f}", f"paper/scripts/{f}",
            "生成论文插图的脚本", rewrite=True)
    add("figures/render_maps.html", "paper/scripts/web/render_maps.html",
        "地图渲染用的临时网页")
    add("figures/render_with_edge.js", "paper/scripts/web/render_with_edge.js",
        "地图渲染用的临时脚本")

    add("paper_revision_prompt.txt", "paper/prompt/paper_revision_prompt.txt",
        "论文修订用的提示词与「最终方案 + 最终数字」备忘，是最重要的背景资料之一")

    # -- 4. archive: abandoned training scripts ---------------------------
    for f in ("train/train_diffusion.py", "train/train_path_mask.py",
              "train/train_path_mask_v2.py", "train/__init__.py",
              "train_ac.py", "train_ac_film.py", "train_ddpm_32.py",
              "train_final_hattention.py", "train_v2_final.py"):
        add(f, f"archive/legacy-train/{Path(f).name}", "已废弃的训练脚本")

    # -- 5. archive: abandoned data generation ----------------------------
    for f in ("data/generate_training_data.py", "data/metadata.json",
              "gen_data_v3.py", "gen_data_ac.py", "gen_path_mask_v2.py",
              "generate_path_mask_data.py", "add_conditions_to_data.py"):
        add(f, f"archive/legacy-data/{Path(f).name}", "已废弃的数据生成/处理脚本")

    # -- 6. archive: abandoned evaluation & ablations ----------------------
    for f in ("eval_extreme_quick.py", "eval_final_hattention.py",
              "eval_multi_dim.py", "run_ablation.py", "run_ablation_ddpm_32.py",
              "run_ablation_final_32.py", "run_full_experiments_v2.py"):
        add(f, f"archive/legacy-eval/{f}", "已废弃的评测/消融脚本")

    # -- 7. archive: debugging and one-off diagnosis ----------------------
    for f in ("analyze_heatmaps.py", "diagnose_heatmap.py",
              "diagnose_bottleneck.py", "validate_heatmap_final.py",
              "generate_figure4_convergence.py"):
        add(f, f"archive/debug/{f}",
            "一次性诊断脚本（含硬编码绝对路径，不能直接跑）")

    # -- 8. archive: superseded experiment outputs ------------------------
    for f in ("experiments/ac_results.json", "experiments/results.json",
              "experiments/results_grid.json",
              "experiments/adaptive_p_comparison.py",
              "experiments/p03_comparison.py",
              "experiments/path_mask_comparison.py",
              "experiments/run_ac_experiments.py",
              "experiments/run_comparison.py",
              "experiments/v2_final_comparison.py"):
        add(f, f"archive/experiments-old/{f}", "被最终实验取代的旧实验")

    for d in ("adaptive_p_results", "ddpm_32_results", "final", "figures",
              "hattention_results", "p_guidance_0.3", "path_mask_results",
              "reproduction_v2", "v2_final_results"):
        for f in _files_under(f"experiments/{d}"):
            tail = f[len("experiments/"):]
            add(f, f"archive/experiments-old/{tail}", "被最终实验取代的旧结果")

    add("experiments/__init__.py", "archive/experiments-old/__init__.py",
        "experiments/ 之后只放结果数据，不再是 Python 包")

    add("convergence_p03_extreme_narrow.png",
        "archive/experiments-old/p03_comparison/figures/convergence_p03_extreme_narrow.png",
        "早期 p=0.3 实验的收敛曲线，原本散落在仓库根目录")
    add("convergence_p03_maze.png",
        "archive/experiments-old/p03_comparison/figures/convergence_p03_maze.png",
        "早期 p=0.3 实验的收敛曲线，原本散落在仓库根目录")
    add("convergence_p03_narrow_passage.png",
        "archive/experiments-old/p03_comparison/figures/convergence_p03_narrow_passage.png",
        "早期 p=0.3 实验的收敛曲线，原本散落在仓库根目录")

    for f in _files_under("debug_heatmaps") + _files_under("debug_plots"):
        add(f, f"archive/debug/{f}", "调试用可视化输出")
    add("figures/heatmap_metrics.json", "archive/debug/heatmap_metrics.json",
        "调试用的热力图指标")

    # -- 9. paper figures: everything still left in figures/ --------------
    #     (the .tex/.aux/.py/.html/.js rules above already claimed theirs)
    for f in _files_under("figures"):
        add(f, f"paper/figures/{Path(f).name}", "论文插图成品（PDF/PNG）")

    # -- 10. slide assets -------------------------------------------------
    for f in _files_under("ppt_images"):
        tail = f[len("ppt_images/"):]
        add(f, f"paper/slides/{tail}", "答辩 PPT 素材（与 experiments 里的图重复，属于成品素材）")

    return p


def _files_under(rel_dir: str) -> list[str]:
    """List tracked files under *rel_dir* (on disk, posix paths)."""
    base = REPO_ROOT / rel_dir
    if not base.is_dir():
        return []
    out = []
    for path in sorted(base.rglob("*")):
        if path.is_file():
            out.append(path.relative_to(REPO_ROOT).as_posix())
    return out


# ----------------------------------------------------------------------
# Repo-root anchor rewriting
# ----------------------------------------------------------------------

#: The innermost, unambiguous form of the idiom.
_ANCHOR_BASE = re.compile(
    r"os\.path\.dirname\(\s*os\.path\.abspath\(\s*__file__\s*\)\s*\)"
)
#: One peeling step: ``os.path.dirname(<already-peeled anchor>)``.
_ANCHOR_STEP = re.compile(r"os\.path\.dirname\(\s*§ANCHOR(\d+)§\s*\)")
_TOKENS = re.compile(r"§ANCHOR\d+§")


def depth_of(rel_path: str) -> int:
    """How many directories separate *rel_path* from the repo root."""
    return len(Path(rel_path).parts) - 1


def rewrite_anchor(text: str, new_depth: int) -> tuple[str, int]:
    """Make every ``__file__``-based anchor resolve to the repo root.

    ``os.path.dirname(os.path.abspath(__file__))`` yields the *containing
    directory*, so a file *d* levels below the repo root needs *d + 1*
    nested ``dirname`` calls to reach the root.

    The rewrite peels the idiom from the inside out, replacing each
    complete layer with a sentinel token, so no parenthesis counting is
    needed and the surrounding code is never disturbed.
    """
    text, n_base = _ANCHOR_BASE.subn("§ANCHOR1§", text)
    if n_base == 0:
        return text, 0

    while True:
        text, n = _ANCHOR_STEP.subn(
            lambda m: "§ANCHOR%d§" % (int(m.group(1)) + 1), text)
        if n == 0:
            break

    want = new_depth + 1
    replacement = ("os.path.dirname(" * want
                   + "os.path.abspath(__file__)"
                   + ")" * want)
    total = len(_TOKENS.findall(text))
    text = _TOKENS.sub(replacement, text)
    return text, total


# ----------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------

def run(plan: Plan, apply: bool, install_docs: str | None) -> int:
    # A file may match several rules; the first rule wins.
    seen: set[str] = set()
    unique: list[Move] = []
    for m in plan.moves:
        if m.src in seen:
            continue
        seen.add(m.src)
        unique.append(m)
    plan.moves = unique

    moves = [m for m in plan.moves if (REPO_ROOT / m.src).is_file()]
    skipped_missing = [m for m in plan.moves if not (REPO_ROOT / m.src).is_file()]

    # Deduplicate destinations; drop moves whose destination already exists.
    conflicts = [m for m in moves if (REPO_ROOT / m.dst).exists()]
    moves = [m for m in moves if m not in conflicts]

    print(f"repo root : {REPO_ROOT}")
    print(f"to move   : {len(moves)}")
    if conflicts:
        print(f"conflicts : {len(conflicts)} (destination already exists, skipped)")
    print()

    if not apply:
        width = max((len(m.src) for m in moves), default=10)
        for m in moves:
            flag = " [anchor]" if m.rewrite_anchor else ""
            print(f"  {m.src:<{width}}  ->  {m.dst}{flag}")
        print()
        print("dry run only; re-run with --apply to perform the moves")
        print("destination summary:",
              ", ".join(f"{k}/ {v}" for k, v in plan.by_dst_root().items()))
        return 0

    undo_lines = ["# Generated by tools/reorganize.py - run from the repo root.",
                  "# Puts every moved file back where it came from.",
                  "$ErrorActionPreference = 'Stop'", ""]
    manifest_rows = []

    for m in moves:
        src = REPO_ROOT / m.src
        dst = REPO_ROOT / m.dst
        dst.parent.mkdir(parents=True, exist_ok=True)

        anchors = 0
        if m.rewrite_anchor and src.suffix == ".py":
            text = src.read_text(encoding="utf-8")
            new_text, anchors = rewrite_anchor(text, depth_of(m.dst))
            if anchors:
                src.write_text(new_text, encoding="utf-8")

        shutil.move(str(src), str(dst))
        print(f"  moved {m.src} -> {m.dst}"
              + (f"  (fixed {anchors} __file__ anchor{'s' if anchors != 1 else ''})"
                 if anchors else ""))

        parent = m.src.rsplit("/", 1)[0] if "/" in m.src else ""
        if parent:
            undo_lines.append(
                f"$d = '{parent}'; "
                f"if (-not (Test-Path -LiteralPath $d)) "
                f"{{ New-Item -ItemType Directory -Force -Path $d | Out-Null }}; "
                f"Move-Item -LiteralPath '{m.dst}' -Destination '{m.src}'"
            )
        else:
            undo_lines.append(
                f"Move-Item -LiteralPath '{m.dst}' -Destination '{m.src}'"
            )
        manifest_rows.append((m.src, m.dst, m.reason, anchors))

    # -- prune directories that became empty (never protected ones) --------
    pruned = []
    for path in sorted(REPO_ROOT.rglob("*"), key=lambda q: len(q.parts),
                       reverse=True):
        if not path.is_dir():
            continue
        rel = path.relative_to(REPO_ROOT)
        # Keep the top-level directories themselves; only their now-empty
        # children are pruned.
        if len(rel.parts) == 1 and rel.parts[0] in PROTECTED_DIRS:
            continue
        if rel.parts and rel.parts[0] == ".git":
            continue
        try:
            if not any(path.iterdir()):
                path.rmdir()
                pruned.append(rel.as_posix())
        except OSError:
            pass

    # -- manifest + undo --------------------------------------------------
    archive = REPO_ROOT / "archive"
    archive.mkdir(exist_ok=True)
    if manifest_rows:
        lines = [
            "# 归档清单（由 tools/reorganize.py 生成）",
            "",
            "本目录里的所有文件都是从仓库其它位置**移动**过来的，内容未做任何修改。",
            "它们要么已被最终方案取代，要么是一次性脚本/调试产物。",
            "",
            "想恢复原样，在仓库根目录执行：`powershell -ExecutionPolicy Bypass -File archive/undo.ps1`",
            "",
            "| 原位置 | 现位置 | 为什么归档 | 修正的路径锚点 |",
            "|---|---|---|---|",
        ]
        for src, dst, reason, anchors in manifest_rows:
            lines.append(f"| `{src}` | `{dst}` | {reason} | {anchors or '-'} |")
        lines += ["", "## 被清空的旧目录", ""]
        lines += [f"- `{d}/`" for d in pruned] or ["- （无）"]
        (archive / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (archive / "undo.ps1").write_text("\n".join(undo_lines) + "\n", encoding="utf-8")

    # -- optional docs bundle ---------------------------------------------
    if install_docs:
        src_dir = Path(install_docs).resolve()
        copied = 0
        for item in sorted(src_dir.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(src_dir)
            target = REPO_ROOT / rel
            if target.exists():
                print(f"  docs: skip existing {rel.as_posix()}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            copied += 1
        print(f"  docs: installed {copied} file(s) from {src_dir}")

    print()
    print(f"done: {len(moves)} moved, {len(pruned)} empty dirs pruned, "
          f"{len(conflicts)} conflicts skipped")
    print(f"manifest: {archive / 'MANIFEST.md'}")
    print(f"undo    : {archive / 'undo.ps1'}")
    if skipped_missing:
        print(f"note    : {len(skipped_missing)} planned move(s) had no source "
              f"(already moved, or never in your clone)")
    return 0


# ----------------------------------------------------------------------
# Safety check: nothing the core imports may have moved
# ----------------------------------------------------------------------

def check_core_intact() -> list[str]:
    problems = []
    for d in CORE_DIRS:
        if not (REPO_ROOT / d).is_dir():
            problems.append(f"core directory missing: {d}/")
    for f in CORE_ROOT_FILES:
        if not (REPO_ROOT / f).is_file():
            problems.append(f"core module missing: {f}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true",
                    help="actually perform the moves (default: dry run)")
    ap.add_argument("--install-docs", metavar="DIR", default=None,
                    help="copy the docs bundle from DIR into the repo root")
    args = ap.parse_args()

    problems = check_core_intact()
    if problems:
        print("refusing to run, the importable core is not where it should be:")
        for p in problems:
            print("  -", p)
        return 2

    return run(build_plan(), args.apply, args.install_docs)


if __name__ == "__main__":
    sys.exit(main())

# Evaluating what a learned prior actually buys in sampling-based planning

> **One line.** A UNet predicts a path heatmap from an obstacle map; this repository asks —
> with ~6 000 controlled planning runs across 2D grids and a 7-DOF KUKA iiwa — **how much of
> the reported benefit is really the prior**, and where a prior is genuinely worth its cost.

[![paper](https://img.shields.io/badge/paper-draft__en.md-blue)](evaluation/paper/draft_en.md)
[![tables](https://img.shields.io/badge/15_tables-auto--generated-green)](evaluation/paper/tables.md)
[![reproduce](https://img.shields.io/badge/reproduce-REPRODUCE.md-orange)](REPRODUCE.md)
[![files](https://img.shields.io/badge/all_418_files-indexed-lightgrey)](FILE_INDEX.md)

### Key results

| Finding | Evidence |
|---|---|
| A **perfect** prior lowers final path cost by only **~3%**; the gain is in time-to-first-solution | oracle-prior upper bound, 2D + public MovingAI |
| On public MovingAI mazes a prior cuts first-solution iterations by **58–60%** but cost changes **+0.4%** | 8 crops × 10 seeds |
| A **0.39 s** training-free pipeline matches the prior-plus-refinement pipeline's cost (**−3.3%**, not significant after Holm correction) while the latter needs **2.74 s** | 6 scenes × 30 seeds, single-process timing |
| Priors buy **reliability**: in hard scenes the classical pipeline solves 0–47%, an offline prior reaches **100%** | 6 hard scenes × 30 seeds |
| …but **42%** of those hard scenes are simply infeasible, where no prior exists either | pre-registered forward validation |
| In a **published** learned method (Neural RRT\*, authors' own code): first-solution iterations **−21.5%**, cost of that first solution **−11.4%**, final cost **−0.4% (p = 0.66)** | reproduction, table 15 |

**Thesis:** a prior buys *reliability and time-to-first-solution*, not *asymptotic optimality* —
and the bar any learned prior must clear is set by near-free classical pipelines.

---

## 这个仓库是什么

**两个顶层目录，对应两段工作：**

| 目录 | 内容 | 需要 GPU？ |
|---|---|---|
| **`evaluation/`** | 后续评测研究：2D 栅格、MovingAI 公开基准、7-DOF 机械臂、论文与表图 | 不需要（复现别人的方法时才要）|
| **`original-approach/`** | 原论文方法 **DG-RRT\***：UNet 回归路径热力图 → 引导 RRT\* 采样 | 训练时需要 |

**最有价值的部分是评测**：先测出上界（完美先验只值 ~3%），再造出最强非学习基线（0.39 秒），
最后用**预注册的前瞻验证**推翻了自己两条结论。

---

## 先看这几处

| 想了解 | 点这里 |
|---|---|
| 论文（英文稿） | [`evaluation/paper/draft_en.md`](evaluation/paper/draft_en.md) |
| 全部数字 | [`evaluation/paper/tables.md`](evaluation/paper/tables.md)（17 张表，全部由脚本从逐次运行记录重算） |
| 图 | [`evaluation/paper/figures/`](evaluation/paper/figures)（4 张，PDF + PNG） |
| 7-DOF 完整研究报告 | [`evaluation/research7d/README.md`](evaluation/research7d/README.md)（800 行，含 5 次失败尝试与每次结论修正） |
| **每个文件是干什么的** | [`FILE_INDEX.md`](FILE_INDEX.md)（418 个文件，逐个一句话） |
| 怎么复现 | [`REPRODUCE.md`](REPRODUCE.md) |
| 一页纸结论 | [`evaluation/docs/06-总结-先验到底买什么.md`](evaluation/docs/06-总结-先验到底买什么.md) |
| 复现别人方法的记录 | [`evaluation/research/REPRODUCTION_NOTES.md`](evaluation/research/REPRODUCTION_NOTES.md) |

---

## 目录结构

```
.
├── README.md / REPRODUCE.md / FILE_INDEX.md     # 门面：概览、复现、文件索引
├── requirements.txt                             # 原方法依赖（torch）
├── requirements-research.txt                    # 评测依赖（无 torch）
│
├── evaluation/                                  # ② 评测研究（本研究的主体）
│   ├── paper/                                   #    论文稿 + 表格生成 + 画图
│   │   ├── draft_en.md  draft.md                #    英文稿（投稿版）/ 中文稿
│   │   ├── build_tables.py  make_figures.py     #    从逐次运行记录重算全部表与图
│   │   └── tables.md  figures/                  #    生成结果
│   ├── research/                                #    2D：先验注入框架、MovingAI、学习先验旁证、复现分析
│   │   ├── harness.py                           #    ★ 先验注入框架
│   │   ├── movingai.py  run_movingai.py         #    公开基准
│   │   ├── learned_prior.py                     #    numpy 训练的小型学习先验
│   │   ├── repro_nirrt_compare.py               #    复现已发表方法的分析
│   │   └── results/                             #    逐次运行记录
│   ├── research7d/                              #    7-DOF：场景、规划器、全部实验
│   │   ├── problem.py  planners7d.py            #    ★ 场景与规划器
│   │   ├── run_*.py  analyze_*.py               #    各实验与统计
│   │   ├── PREREGISTRATION.md                   #    前瞻验证的预注册
│   │   ├── results7d/  figures7d/                #    逐次运行记录与图
│   │   └── README.md                            #    完整研究报告
│   └── docs/                                    #    中文文档 01–06
│
├── original-approach/                           # ① 原论文方法 DG-RRT*
│   ├── planners/  models/  losses/  utils/  train/   # 规划器、UNet、损失、栅格地图、训练
│   ├── data/  experiments/  figures/            # 训练数据脚本、实验记录、论文图
│   ├── config_reproduction.py                   # 论文参数的唯一真源
│   └── *.py                                     # 26 个训练/造数据/评测脚本（各版本）
│
└── tools/                                       # 文件索引生成器、目录整理脚本
```

完整的逐文件说明见 [`FILE_INDEX.md`](FILE_INDEX.md)。

---

## 快速开始

```bash
# ① 只是想看/复现评测研究（不需要 torch，不需要 GPU）
pip install -r requirements-research.txt
python evaluation/paper/build_tables.py     # 15 张表，从 results7d/*.json 重算
python evaluation/paper/make_figures.py     # 4 张图

# ② 原方法（训练需要 torch；必须在 original-approach/ 目录内运行）
pip install -r requirements.txt
cd original-approach
python data_heatmap_3maps.py               # 先造数据
python train_unet_3maps.py                    # 训练 UNet（参数见 config_reproduction.py）
```

> ⚠️ **仓库不含任何模型权重**（`.pt` 未入库），所以 `eval_*` / `diag_*` 脚本直接跑会报
> `FileNotFoundError`。先用 `python data_heatmap_3maps.py` + `python train_unet_3maps.py`
> 重建 `models/final_32/model_best.pt`；各模型与记录目录的说明见
> [`original-approach/models/README.md`](original-approach/models/README.md)。

完整步骤、数据下载与常见坑见 [`REPRODUCE.md`](REPRODUCE.md)。

> ⚠️ 原方法的脚本用相对路径读写 `data/`、`experiments/`、`figures/`，
> **必须在 `original-approach/` 目录内运行**，否则找不到数据。

---

## 已做 / 未做

**已完成**

- [x] 2D oracle 上界：完美先验只降代价 ~3%
- [x] 机制消融：先验当采样分布 vs 当初始解 + 走廊精修
- [x] MovingAI 公开基准复验（−58~60% 首解 / +0.4% 代价）
- [x] 7-DOF：自碰撞、先验内容/质量消融、预算分配
- [x] 最强非学习基线（多次重启 + 重短化）
- [x] 等摊销预算对照（把"保险费"花在重试上，成功率不变）
- [x] 硬场景"保险"实验（0–47% → 100%）
- [x] 前瞻验证（预注册，**推翻自己两条结论**）
- [x] 指标依赖检验（四指标，发现裕度权衡）
- [x] 显著性重算（bootstrap CI + Holm 校正，降级一条结论）
- [x] 复现已发表方法①：Neural RRT\*（作者代码，−21.5% 首解 / −0.4% 最终代价）
- [x] 复现已发表方法②：SIL-RRT\*（无公开代码，按论文重写；最好轮次 −41~−66%，但轮次间震荡远大于收益）
- [x] 决定性对照：强基线自己的路径精修后 5.67 rad，比先验管线（6.01）还好 5.7%
- [x] 统一统计表（17 个检验 / 4 族 / BH-FDR）+ TOST 等价检验
- [x] 跨场景学习先验 vs 重启（2D）：maze +22pp，Holm p=0.036 —— 全文唯一在成功率上显著的结果
- [x] 同源先验 vs 重启（7-DOF）：0 增益，先验不可能超过它的来源
- [x] 自模仿三条稳定化修法全部失败 → 结论改为「只跑一轮」（−36~−57%，吃掉 73–100% 收益）
- [x] 最强渐近最优基线：BIT\*（修复 4 个 bug；等时间下输给先验+tube 11.6%）
- [x] 全部 22 张表 + 7 张图进入投稿 PDF（13 页，v0.2 已按「精修分解」重构）；另有 4 页 workshop 版（投稿包见 [`evaluation/paper/submission/SUBMISSION.md`](evaluation/paper/submission/SUBMISSION.md)）
- [x] 文件索引与复现文档

**未完成 / 已知局限**

- [ ] 7-DOF 场景为自造（公开 7-DOF 基准需要 ROS/MoveIt）
- [ ] BIT\* 实现不足以作正式基线（稠密场景失败、偶发分钟级），仅作抽查
- [ ] SIL-RRT\* / Neural RRT\* 无公开代码，只复现了 Neural RRT\* 的缩小版
- [ ] 论文尚未投稿

---

## 原方法：DG-RRT\*（研究起点，保留）

> 先让 UNet 看着障碍物地图"猜"一条路径大概经过哪里（输出概率热力图），
> 再让 RRT\* 按这张图采样。论文标题《基于数据引导采样的 RRT\* 路径规划方法》。

```
① 造标签          ② 训模型          ③ 预测热力图        ④ 引导规划
Informed RRT*     UNet_Medium       障碍物地图 32×32     以 p=0.3 从热力图采样
跑 1500 次 →     13.7M 参数         ↓ 一次前向          ↓ 否则均匀采样
沿路径取 K=20 点  Dice + BCE        ↓ resize 20×20      ↓ 找到首解后用椭圆约束
```

> **历史备注**：项目最初叫 *Diffusion-Guided RRT\**，用 DDPM 生成热力图；
> 实验发现少步 DDIM 从噪声重建会累积误差、不如直接回归，于是改成 UNet 回归，
> 方法名改为 **Data-Guided**。这段演进本身就是有价值的负结果，
> 代码保留在 `original-approach/models/diffusion*.py`。

---

## 环境

Python 3.10.11 · numpy 1.26.4 · scipy 1.10.1 · matplotlib 3.7.2 · scikit-image 0.25.2 ·
pybullet 3.2.7 ·（可选）torch 2.11.0+cu128 + torchvision 0.26.0（RTX 5060 / sm_120 需要 cu128）

---

## 引用

```bibtex
@misc{dg_rrt_star_eval,
  title  = {What does a learned prior actually buy? An empirical evaluation of
            learning-guided sampling-based planning},
  author = {Yang, Yuxiang},
  year   = {2026},
  note   = {Manuscript in preparation},
  url    = {https://github.com/kohl7614/dg-rrt-star}
}
```

原方法基于 RRT\*（Karaman & Frazzoli, 2011）与 Informed RRT\*（Gammell et al., 2014）；
公开基准来自 MovingAI（Sturtevant, 2012）。完整参考文献见 `evaluation/paper/draft_en.md`。

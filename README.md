# Evaluating what a learned prior actually buys in sampling-based planning

> **One line.** A UNet predicts a path heatmap from an obstacle map; this repository asks —
> with ~6 000 controlled planning runs across 2D grids and a 7-DOF KUKA iiwa — **how much of
> the reported benefit is really the prior**, and where a prior is genuinely worth its cost.

[![paper](https://img.shields.io/badge/paper-draft__en.md-blue)](paper/draft_en.md)
[![tables](https://img.shields.io/badge/15_tables-auto--generated-green)](paper/tables.md)
[![reproduce](https://img.shields.io/badge/reproduce-REPRODUCE.md-orange)](REPRODUCE.md)
[![files](https://img.shields.io/badge/all_416_files-indexed-lightgrey)](FILE_INDEX.md)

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

两件事放在一起：

1. **原论文方法（DG-RRT\*）**：UNet 从障碍物地图回归路径热力图，RRT\* 以概率 `p` 从热力图采样。
   代码在 `planners/`、`models/`、`losses/`、`utils/`、`train/`，训练脚本在根目录。
2. **后续评测研究**：把"先验"当作可注入的外生变量，用 2D 栅格、MovingAI 公开基准、
   7-DOF 机械臂（KUKA iiwa + PyBullet + 自碰撞）三种规模，量化它到底买到了什么。
   代码在 `research/`、`research7d/`，论文在 `paper/`。

**最有价值的部分不是方法，而是评测**：我们先测出上界（完美先验只值 3%），
再造出最强非学习基线（0.39 秒），最后用预注册的前瞻验证推翻了自己两条结论。

---

## 先看这几处

| 想了解 | 点这里 |
|---|---|
| 论文（英文稿） | [`paper/draft_en.md`](paper/draft_en.md) |
| 全部数字 | [`paper/tables.md`](paper/tables.md)（15 张表，全部由脚本从逐次运行记录重算） |
| 图 | [`paper/figures/`](paper/figures)（4 张，PDF + PNG） |
| 7-DOF 完整研究报告 | [`research7d/README.md`](research7d/README.md)（800 行，含 5 次失败尝试与每次结论修正） |
| **每个文件是干什么的** | [`FILE_INDEX.md`](FILE_INDEX.md)（416 个文件，逐个一句话） |
| 怎么复现 | [`REPRODUCE.md`](REPRODUCE.md) |
| 一页纸结论 | [`docs/06-总结-先验到底买什么.md`](docs/06-总结-先验到底买什么.md) |
| 复现别人方法的记录 | [`research/REPRODUCTION_NOTES.md`](research/REPRODUCTION_NOTES.md) |

---

## 目录结构

```
.
├── README.md / REPRODUCE.md / FILE_INDEX.md    # 门面：概览、复现、文件索引
│
├── planners/  models/  losses/  utils/  train/  # ① 原论文方法（DG-RRT*）
├── experiments/  figures/  data/                #    原论文实验结果与图
├── *.py（根目录 30 个）                          #    各版本训练/造数据/评测脚本
├── config_reproduction.py                       #    论文参数的唯一真源
│
├── research/                                    # ② 评测研究：2D
│   ├── harness.py                                #    先验注入框架（★ 核心）
│   ├── movingai.py  run_movingai.py              #    公开基准
│   ├── learned_prior.py                          #    用 numpy 训练的小型学习先验
│   ├── repro_nirrt_compare.py                    #    复现已发表方法
│   └── results/                                  #    逐次运行记录
│
├── research7d/                                  # ② 评测研究：7-DOF
│   ├── problem.py  planners7d.py                 #    场景与规划器（★ 核心）
│   ├── run_*.py                                  #    各实验（基线/消融/预算/保险/前瞻/指标）
│   ├── analyze_*.py                              #    统计（含 bootstrap CI 与 Holm 校正）
│   ├── PREREGISTRATION.md                        #    前瞻验证的预注册
│   ├── results7d/  figures7d/                     #    逐次运行记录与图
│   └── README.md                                 #    完整研究报告
│
├── paper/                                       # 论文稿 + 表格生成 + 画图
└── docs/                                        # 中文文档 01–06
```

完整的逐文件说明见 [`FILE_INDEX.md`](FILE_INDEX.md)。

---

## 快速开始

```bash
# 只需要研究部分时（不需要 torch / GPU）
pip install -r requirements-research.txt
python paper/build_tables.py     # 15 张表，从 results7d/*.json 重算
python paper/make_figures.py     # 4 张图

# 原方法（训练需要 torch）
pip install -r requirements.txt
```

完整步骤、数据下载与常见坑见 [`REPRODUCE.md`](REPRODUCE.md)。

---

## 已做 / 未做

**已完成**

- [x] 2D oracle 上界：完美先验只降代价 3%
- [x] 机制消融：先验当采样分布 vs 当初始解 + 走廊精修
- [x] MovingAI 公开基准复验（−58~60% 首解 / +0.4% 代价）
- [x] 7-DOF：自碰撞、先验内容/质量消融、预算分配
- [x] 最强非学习基线（多次重启 + 重短化）
- [x] 等摊销预算对照（把"保险费"花在重试上，成功率不变）
- [x] 硬场景"保险"实验（0–47% → 100%）
- [x] 前瞻验证（预注册，**推翻自己两条结论**）
- [x] 指标依赖检验（四指标，发现裕度权衡）
- [x] 显著性重算（bootstrap CI + Holm 校正，降级一条结论）
- [x] 复现已发表方法（Neural RRT\*，作者代码，−21.5% 首解 / −0.4% 最终代价）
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
> 方法名改为 **Data-Guided**。这段演进本身就是有价值的负结果，代码仍保留在 `models/diffusion*.py`。

---

## 环境

Python 3.10.11 · numpy 1.26.4 · scipy 1.10.1 · matplotlib 3.7.2 · scikit-image 0.25.2 ·
pybullet 3.2.7 ·（可选）torch 2.11.0+cu128 + torchvision 0.26.0（RTX 5060 / sm_120 需要 cu128）

---

## 引用

如果你用到这里的评测框架或数据，请引用：

```bibtex
@misc{dg_rrt_star_eval,
  title  = {What does a learned prior actually buy? An empirical evaluation of
            learning-guided sampling-based planning},
  author = {Yang, [Name]},
  year   = {2026},
  note   = {Manuscript in preparation},
  url    = {https://github.com/kohl7614/dg-rrt-star}
}
```

原方法基于 RRT\*（Karaman & Frazzoli, 2011）与 Informed RRT\*（Gammell et al., 2014）；
公开基准来自 MovingAI（Sturtevant, 2012）。完整参考文献见 `paper/draft_en.md`。

# DG-RRT* 与研究评测分支

> **这个仓库有两个部分。** 上半部分（`planners/`、`models/`…）是原论文的 DG-RRT\* 方法；
> 下半部分（`research/`、`research7d/`、`paper/`）是后续的**评测研究**，
> 它在 2D 与 7-DOF 上量化了"学习先验到底买什么"，并给出了原方法收益的上界。
> **只想看结论**：读 [`paper/draft_en.md`](paper/draft_en.md) 与 [`docs/06-总结-先验到底买什么.md`](docs/06-总结-先验到底买什么.md)。

| 部分 | 目录 | 内容 | 需要 GPU？ |
|---|---|---|---|
| 原方法 | `planners/` `models/` `losses/` `utils/` `train/`、根目录 `*.py` | UNet 预测路径热力图 → 引导 RRT\* 采样 | 训练时需要 |
| **评测研究** | `research/` | 2D 栅格：oracle 上界、机制消融、MovingAI 公开基准 | **不需要** |
| **评测研究** | `research7d/` | KUKA iiwa 7-DOF：自碰撞、先验消融、硬场景"保险"实验 | **不需要** |
| 论文 | `paper/` | 中英文稿、9 张自动生成的表、4 张图 | 不需要 |
| 文档 | `docs/01-06` | 研究解读、代码阅读路线、仓库整理、问题清单、总结 | 不需要 |

**一键复现**：[`REPRODUCE.md`](REPRODUCE.md)。研究部分的依赖见 [`requirements-research.txt`](requirements-research.txt)
（numpy + scipy + matplotlib + scikit-image + pybullet，**不含 torch**）。

---

# 原论文部分：DG-RRT\*

> **一句话**：先让神经网络看着障碍物地图"猜"出一条路径大概会经过哪里（输出一张概率热力图），
> 再让 RRT\* 按这张图去采样，从而更快找到解。

这是一个 2D 栅格地图上的**采样式路径规划**项目，核心是把"学习到的先验"插进经典规划器的采样环节。
论文标题用的是《基于数据引导采样的 RRT\* 路径规划方法》，方法名缩写 **DG-RRT\***（Data-Guided RRT\*）。

> **历史备注**：项目最初叫 *Diffusion-Guided RRT\**，用 DDPM 扩散模型生成热力图；实验发现少步 DDIM
> 采样从噪声重建热力图会累积误差、质量不如直接回归，于是改成 UNet 直接回归，方法名也随之改为
> **Data-Guided**。仓库里仍保留着扩散模型的代码。这段演进本身就是本项目最有价值的
> 结论之一，不要删。

---

## 1. 方法：四步流水线

```
① 造标签（离线）              ② 训模型（离线）            ③ 预测热力图（在线）        ④ 引导规划（在线）
─────────────────────       ───────────────────       ─────────────────────       ───────────────────
Informed RRT* 在 20×20        UNet_Medium              障碍物地图 M (32×32)         以 p=0.3 的概率从
地图上跑 1500 次               13.7M 参数                  ↓ 一次前向                 热力图抽采样点，
   ↓ 取成功路径                32×32 → 32×32              ↓ sigmoid                  否则均匀采样
沿路径等距取 K=20 个点         损失 Dice + BCE            ↓ resize 到 20×20             ↓
   ↓ 高斯核叠加                 ↓                       路径热力图 H                  找到首解后
```

## 2. 目录结构（与实际仓库一致）

```
.
├── config_reproduction.py     # 论文参数的唯一真源，改参数先改这里
├── planners/                  # 原方法的规划器
│   ├── rrt_star_base.py               # RRT* 基线
│   └── diffusion_guided_rrt_star.py   # DG-RRT*：只重写 _random_sample 与 plan
├── models/                    # UNet 与扩散模型（checkpoints 不入库）
├── losses/                    # Dice+BCE
├── utils/                     # 栅格地图、碰撞检测（Bresenham）、几何
├── train/                     # 训练入口
├── experiments/               # 原论文的实验结果（json + 曲线）
├── data/                      # 训练数据生成脚本
│
├── research/                  # ★ 评测研究：2D
│   ├── harness.py                  # 把"先验"作为外生变量注入的评测框架
│   ├── configs.py methods.py       # 地图、先验构造、方法定义
│   ├── experiments.py              # 主实验（study A）
│   ├── study_d.py study_e.py study_f.py   # 机制消融（先验当分布 / 当初始解）
│   ├── movingai.py                 # MovingAI .map/.scen 解析与裁剪
│   ├── build_movingai_cases.py     # 筛可解的公开基准用例
│   ├── run_movingai.py             # 公开基准对比
│   ├── analyze.py analyze_f.py     # 统计（配对 Wilcoxon / McNemar）
│   └── results/ report*.md         # 逐次运行记录与报告
│
├── research7d/                # ★ 评测研究：7-DOF（KUKA iiwa + PyBullet）
│   ├── problem.py                  # 场景、碰撞、自碰撞、状态缓存
│   ├── planners7d.py               # RRT-Connect / RRT* / Informed / 先验精修
│   ├── bitstar.py                  # BIT*（实现局限见 README §13.1）
│   ├── make_scenarios.py           # 生成 6 个主场景
│   ├── run_baselines.py            # 主实验（5 规划器 × 6 场景）
│   ├── run_classical.py            # 最强非学习基线
│   ├── run_prior_ablation.py       # 先验内容/质量消融
│   ├── run_equal_time.py           # 预算分配
│   ├── run_insurance_suite.py      # 硬场景"保险"实验
│   ├── screen_scenarios.py         # 场景难度筛
│   ├── analyze_*.py                # 各实验的统计脚本
│   ├── results7d/ figures7d/       # 逐次运行记录、图
│   └── README.md                   # ★ 600 行完整研究报告（含 5 次失败记录）
│
├── paper/                     # 论文
│   ├── draft_en.md draft.md        # 英文稿 / 中文稿
│   ├── build_tables.py             # 从逐次运行记录重算 9 张表
│   ├── make_figures.py             # 从逐次运行记录重画 4 张图
│   └── tables.md figures/          # 生成结果
│
├── docs/                      # 中文文档 01-06
└── tools/reorganize.py        # 目录整理脚本（幂等、只移动不删除、可回滚）
```

### 2.1 根目录脚本导航

原方法的开发过程中在根目录留下了 33 个脚本（未移动，避免破坏相对路径导入）。按用途分组：

| 用途 | 脚本 | 说明 |
|---|---|---|
| **参数真源** | `config_reproduction.py` | 论文参数唯一来源，改参数只改这里 |
| **造数据** | `gen_data_final_32.py`、`gen_data_v3.py`、`gen_data_ac.py`、`gen_path_mask_v2.py`、`generate_path_mask_data.py`、`add_conditions_to_data.py` | Informed RRT\* 路径 → 高斯热力图标签；后期版本加入起终点条件 |
| **训练** | `train_final_32.py`（最终）、`train_v2_final.py`、`train_ac.py`、`train_ac_film.py`、`train_final_hattention.py`、`train_ddpm_32.py`（已废弃的扩散路线） | UNet_Medium 13.7M 参数，Dice+BCE |
| **评测** | `eval_multi_dim.py`、`eval_extreme_quick.py`、`eval_final_hattention.py` | 与 RRT\* / Informed RRT\* 对比 |
| **消融** | `run_ablation.py`、`run_ablation_final_32.py`、`run_ablation_ddpm_32.py` | 采样概率 p、模型类型、扩散 vs 回归 |
| **诊断** | `diagnose_bottleneck.py`、`diagnose_heatmap.py`、`analyze_heatmaps.py`、`validate_heatmap_final.py` | 数据质量、损失、热力图指标 |
| **出图** | `generate_figure4_convergence.py` | 论文 Figure 4 收敛曲线 |
| **废弃但保留** | `diffusion_utils.py` | DDPM/DDIM 工具，记录"扩散不如直接回归"这一结论 |

> 这些脚本是原论文的历史产物，命名与目录不统一；`tools/reorganize.py` 可以把它们
> 归到子包里（幂等、只移动、可回滚），但**尚未对真实仓库执行**——它需要你先 dry-run。

## 3. 快速开始

```bash
# 原方法：环境
pip install -r requirements.txt          # 训练需要 torch
python -c "import numpy as np; from utils.grid_map import GridMap; print('ok')"

# 评测研究：环境（不需要 torch / GPU）
pip install -r requirements-research.txt
```

完整复现步骤见 [`REPRODUCE.md`](REPRODUCE.md)。

## 4. 结果（如实记录，含负结果）

原论文的结果见 `experiments/`。**评测研究的主要发现**：

1. **完美先验只能把最终代价降 3%**（首解迭代降 13–60%）——收益集中在"更快找到第一条路"，
   而不是"找到更好的路"。
2. **一个 0.74 秒的经典管线**（RRT-Connect 重启 5 次 + 路径短化）达到了"先验 + 精修"方案
   **97.6% 的代价**与**相同的成功率**，后者需要 5.33 秒。
3. **先验的内容无关、质量相关**（Pearson r = +0.72）。
4. **在经典管线解不出的场景里，离线先验把成功率从 0–47% 拉到 100%**，
   保险费 1.6–57.3 秒、可摊销到 0.07–1.91 秒/查询。

完整推导与全部数字：[`research7d/README.md`](research7d/README.md)、[`paper/draft_en.md`](paper/draft_en.md)。

## 5. 已知问题

- 7-DOF 场景为自造；公开 7-DOF 基准需要 ROS/MoveIt。
- BIT* 实现不足以作为正式基线（稠密场景失败、偶发分钟级），仅作抽查。
- 论文未复现已发表的学习方法，使用的是"先验注入"代理。

## 6. 引用与致谢

原方法基于 RRT\*（Karaman & Frazzoli, 2011）与 Informed RRT\*（Gammell et al., 2014）；
公开基准来自 MovingAI（Sturtevant, 2012）。详见 `paper/draft_en.md` 的参考文献。

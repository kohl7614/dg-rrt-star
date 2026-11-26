# DG-RRT*：用学习到的路径热力图引导 RRT\* 采样

> **一句话**：先让神经网络看着障碍物地图"猜"出一条路径大概会经过哪里（输出一张概率热力图），
> 再让 RRT\* 按这张图去采样，从而更快找到解。

这是一个 2D 栅格地图上的**采样式路径规划**项目，核心是把"学习到的先验"插进经典规划器的采样环节。
论文标题用的是《基于数据引导采样的 RRT\* 路径规划方法》，方法名缩写 **DG-RRT\***（Data-Guided RRT\*）。

> **历史备注**：项目最初叫 *Diffusion-Guided RRT\**，用 DDPM 扩散模型生成热力图；实验发现少步 DDIM
> 采样从噪声重建热力图会累积误差、质量不如直接回归，于是改成 UNet 直接回归，方法名也随之改为
> **Data-Guided**。仓库里仍保留着扩散模型的代码，见 `archive/`。这段演进本身就是本项目最有价值的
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
32×32 路径掩膜 Y（软标签）    f_θ: M → Y                                             用椭圆（Informed
                                                                                      集合）过滤采样点
```

* **为什么要"造标签"**：路径规划没有人工标注数据。这里用**经典规划器的解**当监督信号
  （Informed RRT\* 的成功路径 → 高斯路径掩膜），本质是让网络模仿一个已知较好的解分布。
* **为什么是热力图而不是直接输出路径**：直接回归一条路径很难（输出维度不固定、拓扑会变）；
  输出"每个格子该不该走"的稠密概率图则是一个标准的分割任务，而且能自然地变成采样分布，
  规划器仍保留完整的可行性检查，网络犯错不会直接导致无解。
* **为什么还要 RRT\***：热力图只是**偏置采样**，不替代搜索。碰撞检测、rewire、路径提取仍然
  由 RRT\* 完成，所以算法保留了采样式规划的概率完备性。

### 关键超参数（唯一真源见 `config_reproduction.py`）

| 项 | 值 |
|---|---|
| 地图 | 20×20 栅格，`cell_size=1.0`；网络输入上采样到 32×32 |
| RRT\* | `max_step=2.0`、`rewire_radius=5.0`、`goal_sample_rate=0.05`、`max_iter=2000` |
| 标签 | `K=20` 个等距点，各向同性高斯 `σ=1.0` |
| 模型 | `UNet_Medium`，编码通道 `[64,128,256,512]`，SE 瓶颈，FiLM 条件（起点/终点） |
| 损失 | `Dice + BCE`（BCE 的正样本权重按批内稀疏度自适应） |
| 训练 | AdamW，`lr=2e-4`，`wd=1e-5`，`batch=8`×梯度累积 2，AMP，CosineAnnealing |
| 推理 | `p_guidance=0.3`，采样缓存 200 点，首解后启用椭圆约束 |

---

## 2. 目录结构

```
.
├── config_reproduction.py     # 论文参数的唯一真源，改参数先改这里
├── planners/                  # 规划器
│   ├── rrt_star_base.py           # RRT* 基线（采样→最近邻→steer→碰撞→选父→rewire→回溯）
│   └── diffusion_guided_rrt_star.py  # DG-RRT*：只重写 _random_sample 与 plan 的主循环
├── models/                    # 网络与扩散模型
│   ├── unet_32.py                 # ★ UNet_Medium，最终使用的模型
│   ├── unet.py / unet_light.py    # 早期 CondUNet 变体（已废弃）
│   ├── diffusion.py / diffusion_unet.py  # DDPM 训练与采样（已废弃，保留作对照）
│   └── checkpoints*/              # 各版本训练曲线与权重（*.pt 不入库）
├── losses/                    # Dice+BCE 及平衡版
├── utils/                     # 栅格地图、碰撞检测（Bresenham）、几何工具
├── scripts/                   # ★ 可执行入口
│   ├── data/generate_dataset.py   # 造训练集
│   ├── train/train_heatmap.py     # 训练热力图网络
│   └── eval/evaluate.py           # RRT* / Informed RRT* / DG-RRT* 对比评测
├── experiments/               # 只放实验结果（json + 收敛曲线）
│   ├── final_32_results/          # 最终一组：3 张困难地图 × 50 次
│   └── final_comparison/          # 4 方法 × 6 地图对比
├── paper/                     # 论文与答辩素材
│   ├── tex/                       # 公式、算法伪代码、系统框图（LaTeX 源码）
│   ├── figures/                   # 编译好的 PDF/PNG
│   ├── slides/                    # 答辩 PPT 用图
│   └── prompt/                    # 论文修订提示词 + 最终数字备忘 ★先读这个
├── docs/                      # 中文说明文档（研究解读 / 学习路线 / 整理方案 / 问题清单）
├── tools/reorganize.py        # 目录整理脚本（幂等、只移动不删除、可回滚）
└── archive/                   # 所有被取代/一次性的文件，原样保留，附 MANIFEST.md
```

---

## 3. 快速开始

```bash
# 1. 环境（Python 3.10+，有 CUDA 更好）
pip install -r requirements.txt

# 2. 只跑规划器，不需要模型也不需要 GPU
python -c "
import numpy as np
from utils.grid_map import GridMap
from planners.rrt_star_base import RRTStarBase
m = np.zeros((20,20), bool); m[5:15, 8:10] = True
path, nodes, ok = RRTStarBase(GridMap(m), (1,1), (18,18), max_iter=2000).plan()
print(ok, len(path), sum(np.hypot(*(np.subtract(b,a))) for a,b in zip(path, path[1:])))
"

# 3. 全流程（需要 GPU 与数据；数据文件不入库，先造）
#    注意：generate_dataset.py 没有命令行参数，直接跑即可（3 张图 × 1500 次，耗时较长）
python scripts/data/generate_dataset.py               # 造 data/final_32_{train,val}.pt
python scripts/train/train_heatmap.py  --help         # 训 models/final_32/model_final.pt
python scripts/eval/evaluate.py        --help         # 出 experiments/final_32_results/

# 4. 冒烟测试：规划器 + 模型加载 + 碰撞校验
python planners/diffusion_guided_rrt_star.py
```

> 数据集与权重（`data/*.pt`、`models/**/*.pt`）被 `.gitignore` 排除，需要自己生成。
> 没有模型时规划器会告警并退化为纯 RRT\*，所以第 2、4 步在干净克隆上也能跑。

---

## 4. 结果（如实记录，含负结果）

**主结论**：DG-RRT\* 主要收益是**首次找到解的迭代次数减少约 22–24%**，最终路径质量与
Informed RRT\* **基本持平（略差）**，单次规划耗时更长。

| 地图 | DG-RRT\* 平均代价 | Informed RRT\* | 差距 |
|---|---|---|---|
| narrow_passage | 27.91 | 27.83 | +0.27%（略差）|
| maze | 23.47 | 23.49 | −0.09%（略好）|
| extreme_narrow | 29.02 | 28.55 | +1.61%（略差）|

已尝试并放弃的方向（论文中如实记录）：

| 尝试 | 结果 |
|---|---|
| DDPM/DDIM 扩散模型生成热力图 | 少步采样累积误差大，质量不如直接回归 |
| 自适应 `p_guidance`（0.1→0.5） | 早期引导过少，窄通道反而变差 |
| CondFiLM 注意力 UNet | 条件嵌入仅 +136K 参数，未改善质量 |
| 热力图骨架化 / 锐化后处理 | 对规划性能无显著提升 |

> ⚠️ **两处数字不一致，提交前必须核对**：`experiments/final_32_results/results.json` 的实测值是
> narrow_passage 27.41 vs 27.27、maze 51.58 vs 51.80、extreme_narrow 28.84 vs 28.27，与上表
> 并不相同（maze 差值尤其大：23.47 vs 51.58）。详见 `docs/04-代码问题清单.md` 的 Q1。

---

## 5. 已知问题

代码里有若干"agent 写的代码没和论文对齐"的痕迹，其中几条会直接影响结论的可信度，
清单与定位见 [`docs/04-代码问题清单.md`](docs/04-代码问题清单.md)。最要紧的三条：

1. 训练时**没传条件**、推理时**传了条件** → FiLM 层带着未训练权重参与推理；
2. 官方评测脚本里 DG-RRT\* 的**椭圆约束从未被激活**（`c_best` 没被更新），
   所以论文描述的"首解后启用椭圆约束"在实验里根本没生效；
3. 训练集和测试集是**同 3 张地图**，验证集 loss 不能反映泛化能力。

---

## 6. 引用与致谢

若用到本项目代码，请引用仓库地址。方法背景可参考：

- Gammell et al., *Informed RRT\*: Optimal Sampling-based Path Planning Focused via Direct
  Sampling of an Admissible Ellipsoidal Heuristic*, IROS 2014.
- Karaman & Frazzoli, *Sampling-based Algorithms for Optimal Motion Planning*, IJRR 2011.
- 神经引导采样相关工作：NRRT\*（2020）、Neural Informed RRT\*（2024）、SIL-RRT\*（2024）。

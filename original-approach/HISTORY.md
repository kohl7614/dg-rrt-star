# 原方法的脚本谱系与命名对照

> 这个目录里 26 个根级脚本的命名是**逐次实验留下的痕迹**（`final`、`v2`、`v3`、`ac`、`32`、`hattention`），
> 不同批次之间没有统一规则。本文件记录它们**各自属于哪条演化线、读什么、写什么**，
> 以及 2026-12 统一重命名前后的对照。

---

## 一、演化时间线

项目换过四次主线，每次都在文件名上留下了无法自解释的后缀：

| 阶段 | 做法 | 为什么放弃/保留 | 文件名里的痕迹 |
|---|---|---|---|
| ① 扩散 | DDPM 生成热力图，DDIM 少步采样 | 少步重建累积误差，质量不如直接回归 → **废弃** | `ddpm`、`diffusion_utils`、`gen_data_*` |
| ② 直接回归 | UNet_Medium 直接回归 32×32 热力图 | 成为**论文最终方案** | `final_32`、`32` |
| ③ FiLM 条件 | 把起点/终点坐标作为条件注入 | 想解决"同一地图不同起终点"的问题 | `v2`、`v3`、`ac`、`film` |
| ④ 注意力 + 自适应 p | 注意力 UNet + 障碍感知损失 + p 从 0.1 爬到 0.5 | 后期改进尝试，论文未采用 | `hattention`、`adaptive` |

数字后缀（`32`）指的是**热力图分辨率 32×32**；`ac` 指 "A+C" 数据集（多样地图 × 多样起终点）；
`final` 指"当时认为的最终版"，但出现了 `final_32`、`final_comparison`、`final_hattention` 三种"final"。

---

## 二、重命名约定

```
<阶段>_<对象>_<变体>.py
  data_*   造训练数据
  train_*  训练模型
  eval_*   跑对比实验
  diag_*   诊断/可视化（不产出实验结论）
  fig_*    只出图
```

不带数字前缀：同一个阶段的多个脚本是**并列变体**，不是先后步骤。

---

## 三、对照表

### 3.1 造数据（`data_*`）

| 旧名 | 新名 | 做什么 | 读 | 写 |
|---|---|---|---|---|
| `gen_data_final_32.py` | **`data_heatmap_3maps.py`** | 3 张固定地图 × 1500 次 Informed RRT\* → 32×32 高斯热力图标签（论文主数据集）| `config_reproduction.py` | `data/final_32_{train,val}.pt` |
| `gen_data_v3.py` | `data_heatmap_3maps_ends.py` | 同上，但把起点/终点坐标一并存下来（给 FiLM 用）| 同上 | `data/final_32_{train,val}_v2.pt` |
| `gen_data_ac.py` | `data_heatmap_varied.py` | "A+C"：多样地图 × 多样起终点对 | 同上 | `data/final_32_ac_{train,val}.pt` |
| `generate_path_mask_data.py` | `data_pathmask.py` | 路径掩码标签（高斯盘）| 同上 | `path_mask_{train,val}.pt` |
| `gen_path_mask_v2.py` | `data_pathmask_gauss.py` | 路径掩码变体（半径 1.0 高斯盘）| 同上 | `path_mask_v2_{train,val}.pt` |
| `add_conditions_to_data.py` | `data_add_ends.py` | 给已有 `.pt` 补起终点坐标，避免重跑 4500 次 RRT\* | `data/final_32_*.pt` | `final_32_*_v2.pt` |

### 3.2 训练（`train_*`）

| 旧名 | 新名 | 做什么 | 读 | 写 |
|---|---|---|---|---|
| `train_final_32.py` | **`train_unet_3maps.py`** ★ | **论文最终模型**：UNet_Medium 直接回归（AdamW、lr 2e-4、AMP、Dice+Weighted BCE）| `final_32_*` | `models/final_32/model_best.pt` |
| `train_ddpm_32.py` | `train_ddpm_3maps.py` | DDPM 扩散训练（阶段①，已废弃）| `final_32_*` | `models/ddpm_32/` |
| `train_v2_final.py` | `train_unet_3maps_film.py` | UNet + FiLM（起终点条件），200 epoch | `final_32_*_v2` | `models/final_32_v2/` |
| `train_ac.py` | `train_unet_varied.py` | 纯 UNet，多样数据 | `final_32_ac_*` | `models/final_32_ac/` |
| `train_ac_film.py` | `train_unet_varied_film.py` | UNet + FiLM，多样数据 | `final_32_ac_*` | `models/final_32_ac/` |
| `train_final_hattention.py` | `train_unet_attention.py` | 注意力 UNet + 障碍感知损失（阶段④）| `final_32_*` | `models/final_32/model_hattention.pt` |

### 3.3 评测（`eval_*`）

| 旧名 | 新名 | 做什么 | 读 | 写 |
|---|---|---|---|---|
| `run_ablation.py` | `eval_ablation_p03.py` | p=0.3 消融，用**旧** checkpoint 命名 | `models/checkpoints*/model_final.pt` | `results_p03.json` + `convergence_p03_*.png` |
| `run_ablation_final_32.py` | **`eval_ablation_unet.py`** ★ | 用论文最终模型做消融（"Step 6"）| `models/final_32/model_best.pt` | `results.json` + `convergence_*.png` |
| `run_ablation_ddpm_32.py` | `eval_ablation_ddpm.py` | DDPM 与 UNet 对照 | `models/ddpm_32/` | `results.json` + `convergence_ddpm_*.png` |
| `run_full_experiments_v2.py` | **`eval_reproduction_3maps.py`** ★ | "Step 4"：3 图 × 4 方法 × 50 次 × 2000 迭代完整复现 | 模型 | `figure4_convergence.*` |
| `eval_multi_dim.py` | `eval_multimap.py` | 3 张图上 DG-RRT\* vs RRT\* | 模型 | — |
| `eval_extreme_quick.py` | `eval_extreme_quick.py` | extreme_narrow 上快速验证（骨架化 + 椭圆）| 模型 | — |
| `eval_final_hattention.py` | `eval_attention_adaptive.py` | 注意力 + 自适应采样（p 0.1→0.5）| `model_hattention.pt` | `results.json` + `conv_*.png` |

### 3.4 诊断与出图（`diag_*` / `fig_*`）

| 旧名 | 新名 | 做什么 | 读 | 写 |
|---|---|---|---|---|
| `diagnose_bottleneck.py` | `diag_bottleneck.py` | 数据质量、损失、预测的深度诊断 | `final_32_*_v2` | `figures/data_diagnosis.png` |
| `diagnose_heatmap.py` | `diag_heatmap_diffusion.py` | 新旧扩散模型热力图质量对比 | `models/checkpoints*` | `*.png` + `metrics.json` |
| `analyze_heatmaps.py` | `diag_heatmap_metrics.py` | mask-aware 热力图指标 | `models/checkpoints*` | — |
| `validate_heatmap_final.py` | `diag_heatmap_vs_gt.py` | 与高斯真值比较（论文 Figure 5）| 模型 | `heatmap_metrics.json` + `figure5_*` |
| `generate_figure4_convergence.py` | `fig_convergence.py` | 从 `results_p03.json` 画论文 Figure 4 | `results_p03.json` | `figure4_convergence_*` |

### 3.5 未改名

| 文件 | 原因 |
|---|---|
| `config_reproduction.py` | 论文参数的唯一真源，被十几个脚本引用，名字本身已说明用途 |
| `diffusion_utils.py` | DDPM/DDIM 工具，被 12 个文件 import，改名会波及全部训练脚本 |

---

## 四、论文最终用的是哪几个

如果要复现论文（而不是探索历史），只用这四个：

```bash
cd original-approach
python data_heatmap_3maps.py        # 造数据
python train_unet_3maps.py          # 训练（约 200 epoch）
python eval_reproduction_3maps.py   # 完整对比（Figure 4）
python diag_heatmap_vs_gt.py        # 热力图质量（Figure 5）
```

其余脚本是**阶段①②③④的探索记录**，保留是为了让"为什么最后选直接回归"这件事有据可查。

---

## 五、重命名做了什么、没做什么

- **只改文件名**，没有改文件内容里的路径（脚本读写 `data/`、`models/`、`experiments/` 的相对路径保持不变）；
- 唯一的内容改动：`eval_reproduction_3maps.py` 里一句提示文字（`validate_heatmap_final.py` → `diag_heatmap_vs_gt.py`）；
- 用 `git mv` 完成，**git 历史可追溯**（`git log --follow` 能看到改名前的提交）；
- 旧的对照关系永久保留在本文件；`evaluation/docs/03`、`04` 里出现的旧名字是**当时状态的记录**，
  已加注说明。

---

## 二·补 第 0 代：航点数据 + 条件扩散（`legacy_diffusion/`）

`data/` 与 `train/` 两个子目录原本各有一份**更早的实现**，属于热力图主线之前的一代：

```
跑 Informed RRT*（4 图 × 200 次）
   ↓ 收集路径航点 + 高斯抖动增广（std=0.3，每点扩 2 份）→ 27 134 个航点样本
条件扩散模型（CondUNet + DDPM）从噪声生成热力图
   ↓ 少步 DDIM 采样
引导 RRT*
```

| 旧位置 | 新位置 | 作用 |
|---|---|---|
| `data/generate_training_data.py` | `legacy_diffusion/generate_waypoint_data.py` | 采航点 + 增广 → `data/train_data.npz` |
| `data/metadata.json` | `legacy_diffusion/metadata.json` | 记录 4 图 × 200 次、27 134 样本、seed 42 等 |
| `train/train_diffusion.py` | `legacy_diffusion/train_diffusion.py` | 条件扩散训练（多种损失模式）|
| `train/train_path_mask.py` | `legacy_diffusion/train_path_mask.py` | 路径掩码版（半径 0.5 紧掩码）|
| `train/train_path_mask_v2.py` | `legacy_diffusion/train_path_mask_v2.py` | CondUNet + SpatialTransformer |
| `train/__init__.py` | （删除）| 空包标记，`train` 已不再是包，且无人 import |

**被淘汰的原因**：少步 DDIM 从纯噪声重建热力图会累积误差，质量不如直接回归。
这正是项目改名（Diffusion-Guided → Data-Guided）的由来，也是第 ② 代存在的理由。

**两条线最直接的区别**：这一代用 `models/unet.py` 的 `CondUNet` + DDPM；
主线用 `models/unet_32.py` 的 `UNet_Medium` 直接回归。

另：`data/` 目录本身保留，因为 `data_*.py` 与六个 `train_*.py` 都按相对路径读写它
（它们不会自动创建该目录），现在里面只有一个 `README.md` 说明这件事。

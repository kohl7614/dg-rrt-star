# models/ —— 网络定义与训练记录

> **先说最重要的一件事**：本仓库**不包含任何模型权重**（`.pt` 文件，体积大且可重新训练）。
> 因此 `diag_*` / `eval_*` 脚本直接跑会报 `FileNotFoundError`。
> 先按下面的「如何让评测脚本跑起来」重建权重。

---

## 一、网络定义（6 个文件，4 种架构）

| 文件 | 类 | 架构要点 | 属于 | 被谁 import |
|---|---|---|---|---|
| **`unet_32.py`** ★ | `UNet_Medium` | ResNet 式编码-解码 + SE 瓶颈 + **CondFiLM** 条件 | **论文主线** | 5 个训练/评测脚本 + `experiments/` + `figures/` + `planners/` |
| `unet_pure.py` | `UNet_Medium` | 同上，但**没有 FiLM**（"pure regression"）| 对照变体 | `train_unet_varied.py` |
| `unet.py` | `CondUNet` | 条件 UNet + **SpatialTransformer 瓶颈**（扩散用，升级版）| 第 ① 代 | `legacy_diffusion/train_path_mask_v2.py`、`planners/` |
| `unet_light.py` | `CondUNet` | 轻量条件 UNet（无 SpatialTransformer，扩散噪声预测）| 第 ① 代 | `legacy_diffusion/*`、`diffusion.py`、2 个 diag、`planners/` |
| `diffusion.py` | `GaussianDiffusion` | DDPM / DDIM 采样与损失 | 第 ① 代 | `legacy_diffusion/*`、2 个 diag、`planners/` |
| `diffusion_unet.py` | `DiffusionUNet` | 专为 32×32 热力图去噪设计的 UNet | 第 ① 代 | `train_ddpm_3maps.py`、`planners/` |

**没有重复实现**：`unet.py` 与 `unet_light.py` 都叫 `CondUNet`，但前者多一个 SpatialTransformer 瓶颈；
`unet_32.py` 与 `unet_pure.py` 的差别是有无 FiLM 条件。两条线各有一对「完整版 / 简化版」。
如果你只关心论文结果，**只需要看 `unet_32.py`**。

---

## 二、训练记录目录（8 个）

这些目录里**只有 `history.json`（训练曲线数值）和 epoch 快照 PNG**，没有权重。

| 目录 | 由谁写入 | 内容 | 时代 |
|---|---|---|---|
| `checkpoints/` | `legacy_diffusion/train_diffusion.py` | 21 张 `val_epoch_*.png` + `training_history.json` | ① 均匀采样 |
| `checkpoints_informed/` | 同上（informed 变体）| 14 张 PNG + history | ① informed 采样 |
| `checkpoints_path_mask/` | `legacy_diffusion/train_path_mask.py` | 仅 history | ① 路径掩码 |
| `checkpoints_path_mask_v2/` | `legacy_diffusion/train_path_mask_v2.py` | 仅 history | ① 路径掩码 v2 |
| `ddpm_32/` | `train_ddpm_3maps.py` | `history.json` | ① 32×32 扩散 |
| **`final_32/`** ★ | `train_unet_3maps.py` | `history.json` + `history_hattention.json` | **② 论文主线** |
| `final_32_v2/` | `train_unet_3maps_film.py` | history | ③ FiLM |
| `final_32_ac/` | `train_unet_varied.py` / `..._film.py` | history | ③ 多样数据 |

两套命名（`checkpoints*` vs `final_32*`）不是随意的：**前者属于第 ① 代（CondUNet + 扩散），
后者属于第 ② 代（32×32 热力图 + 直接回归）**。之所以没有统一，是因为这些路径在 36 处被硬编码，
改名要同步改 36 个字符串，收益不足以抵消风险。

---

## 三、如何让评测脚本跑起来

权重不入库，但这四个脚本可以从零重建：

```bash
cd original-approach

# ① 造数据（约 10–30 分钟，取决于机器）
python data_heatmap_3maps.py            # -> data/final_32_{train,val}.pt

# ② 训练论文模型（约 200 epoch；有 GPU 时每 epoch 十几秒）
python train_unet_3maps.py              # -> models/final_32/model_best.pt

# ③ 现在评测脚本可以跑了
python eval_reproduction_3maps.py       # 论文 Figure 4
python diag_heatmap_vs_gt.py            # 论文 Figure 5
```

其余权重（`final_32_v2`、`final_32_ac`、`ddpm_32`、两个 `checkpoints*`）同理，
用对应的 `data_*` + `train_*` 组合重建。

---

## 四、哪些脚本依赖缺失的权重

| 期望的权重 | 谁在等它 |
|---|---|
| `models/final_32/model_best.pt` | 8 个脚本（`eval_reproduction_3maps.py`、`eval_multimap.py`、`eval_extreme_quick.py`、`eval_ablation_unet.py`、`eval_attention_adaptive.py`、`diag_heatmap_vs_gt.py`、`train_unet_attention.py`…）|
| `models/final_32_v2/model_best.pt` | `diag_bottleneck.py`、`train_unet_3maps_film.py` |
| `models/final_32_ac/model_best.pt` | `experiments/run_ac_experiments.py`、`figures/generate_ac_figures.py` |
| `models/checkpoints*/model_final.pt` | `eval_ablation_p03.py`、`diag_heatmap_diffusion.py`、`diag_heatmap_metrics.py`、`experiments/*` |
| `models/ddpm_32/model_best.pt` | `eval_ablation_ddpm.py` |

---

## 五、如果要清理

两个可选的减负操作（都需要先改引用路径，故未自动执行）：

1. **把 35 张 epoch 快照 PNG 精简为关键帧**（如 epoch 5/50/100/200），可省约 1.4 MB；
2. **把 `checkpoints*` 四个目录移进 `legacy_diffusion/`**，让「第 ① 代的东西都在第 ① 代的目录里」，
   需同步修改 9 个脚本里的路径。

完整的脚本谱系见 [`../HISTORY.md`](../HISTORY.md)。

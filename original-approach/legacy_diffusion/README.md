# 第 0 代：航点数据 + 条件扩散（已被淘汰，保留作记录）

> 这条线比 32×32 热力图主线更早。它**不是**当前流程的一部分，
> 只在这份记录里存在：**为什么后来改成热力图直接回归**。

---

## 这一代怎么做的

```
① 跑 Informed RRT*（4 张地图 × 200 次）
        ↓
② 收集路径航点 + 高斯抖动增广（std=0.3，每点扩 2 份）
        ↓  27 134 个航点样本
③ 条件扩散模型（CondUNet + DDPM）从噪声生成“路径热力图”
        ↓
④ 少步 DDIM 采样 → 热力图 → 引导 RRT*
```

数据规模见 [`metadata.json`](metadata.json)：4 张地图（narrow_passage / maze / cluttered /
extreme_narrow），每张 200 次成功运行，原始航点 9 815 个 + 增广 17 319 个 = **27 134 个样本**；
`informed_rrt_star`、`max_iter=3000`、`seed=42`。

---

## 为什么被淘汰

**少步 DDIM 从纯噪声重建热力图会累积误差，质量不如直接回归。**
这条结论来自当时的对比实验（`diag_heatmap_diffusion.py` 就是为诊断它写的），
也是项目后来改名（Diffusion-Guided → Data-Guided）的原因。

于是下一代直接让 UNet 回归热力图（`../train_unet_3maps.py`），
把“生成”换成“回归”，问题从“能不能生成得像”变成“能不能预测得准”。

---

## 文件对照

| 文件 | 作用 | 依赖 |
|---|---|---|
| `generate_waypoint_data.py` | 跑 Informed RRT* 采航点，增广后存 `train_data.npz` + `metadata.json` | `utils/`、`planners/`、tqdm |
| `train_diffusion.py` | 条件扩散模型训练（支持多种损失模式，BCE 等）| `models/unet.CondUNet`、`models/diffusion` |
| `train_path_mask.py` | 路径掩码版本（半径 0.5 的紧掩码），MSE 重建 x0 | 同上 |
| `train_path_mask_v2.py` | 升级版：CondUNet + SpatialTransformer | 同上 |

这三个训练器用的都是 **`models/unet.py` 的 `CondUNet`**，
而不是主线用的 **`models/unet_32.py` 的 `UNet_Medium`**——这是两条线最直接的区别。

---

## 还能跑吗

能，但需要：

```bash
cd original-approach
pip install tqdm                      # 只有这一代用 tqdm
python legacy_diffusion/generate_waypoint_data.py --runs 100
```

> ⚠️ 这个脚本按**当前工作目录**写 `data/train_data.npz`，
> 所以请在 `original-approach/` 下运行，不要 `cd` 进 `legacy_diffusion/`。

---

## 和主线的关系

| | 第 0 代（本目录） | 主线 |
|---|---|---|
| 标签 | 路径**航点**（稀疏点集）+ 高斯增广 | 32×32 **热力图**（稠密图） |
| 模型 | `CondUNet` + DDPM 扩散 | `UNet_Medium` 直接回归 |
| 推理 | DDIM 少步采样（累积误差）| 一次前向 |
| 数据脚本 | `generate_waypoint_data.py` | `../data_heatmap_3maps.py` |
| 训练脚本 | `train_diffusion.py` 等 | `../train_unet_3maps.py` |

完整的四条演化线见 [`../HISTORY.md`](../HISTORY.md)。

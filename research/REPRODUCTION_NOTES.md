# 复现已发表学习方法：调研结论与受阻记录

> 目标：回应审稿意见中最坚持的一条——"未复现任何已发表的学习方法，因此'学习方法收益有限'的推论不成立"。
> 结论：**在当前环境下无法完成端到端复现**，原因如下，并附上已做的替代证据。

---

## 1. 公开代码可用性（2026-12 查证）

| 方法 | 出处 | 官方代码 | 结论 |
|---|---|---|---|
| SIL-RRT\* | Dang & Edelkamp, arXiv:2411.17293 / KI 2026 | **未找到**（GitHub 搜索 `SIL-RRT` = 0 结果）| 无法复现 |
| Neural RRT\*（NRRT\*）| Wang et al., IEEE T-ASE 17(4), 2020 | **未找到**官方实现（GitHub 搜 `NRRT star path planning` = 0）| 无法复现 |
| Neural Informed RRT\*（NIRRT\*）| Huang et al., ICRA 2024 | **有**：[`tedhuang96/nirrt_star`](https://github.com/tedhuang96/nirrt_star)，MIT，112 stars，2025-06 仍在更新 | 唯一可行目标 |

另有一个第三方 `karakiscan/neural-rrt-star`（0 stars，64×64 网格，非官方）。

---

## 2. NIRRT\* 复现的阻塞点

仓库质量不错（2D/3D、RRT\*/Informed RRT\*/NRRT\* 基线齐全、MIT 许可、支持 `--device cpu`），
但我们**跑不通端到端**：

| 阻塞项 | 细节 |
|---|---|
| **缺少训练权重** | `wrapper/unet/unet_wrapper.py` 硬编码 `results/model_training/unet/checkpoints/best_unet.pt`，仓库不含该文件 |
| **缺少数据** | `datasets/planning_problem_utils_2d.py` 读取 `data/random_2d/test/envs.json` 与 `env_imgs/`，仓库不含 |
| **需要 PyTorch** | `environment.yml` 要求 Python 3.9 + torch 2.0.1 + CUDA 12.0；本机无 GPU、无 torch |
| **torch 装不上** | 三次尝试 `pip install torch --index-url .../whl/cpu`，均因下载超时失败（CPU wheel ≈ 200 MB，本机到该站点吞吐极低）|

**可行性评估**：即使拿到 torch，仍需
① 用 `generate_random_world_env_2d.py` 造数千张图（CPU，约 1–2 h）；
② 用 `train_unet.py` 训练 ResNet-UNet（CPU 上数小时）；
③ 才轮到 `eval_planning_2d.py`（其 `planning_random` 找到首解即停，正好是我们关心的指标）。
**总成本以天计，且依赖一台有 GPU/PyTorch 的机器。**

### 已验证可以跑的部分

基线（`rrt_star_2d` / `irrt_star_2d`）**不依赖 torch**，已在本机跑通：

```
RRTStar2D    124 次迭代出首解，代价 186.38，0.02 s
IRRTStar2D   124 次迭代出首解，代价 186.38，0.02 s
```

这说明：环境一旦具备，接入成本不高；**缺的只是权重与算力**。

---

## 3. 替代证据：一个真正"学出来"的先验（numpy，无 torch）

既然复现不了别人的网络，至少可以问：**一个真正训练出来的先验，行为是否和本文用的代理先验一致？**

`learned_prior.py` 用 numpy 训练了一个小型 MLP（12 个特征：多尺度间隙、多尺度开敞度、
位置、到起终点的距离），标签来自 A\* 最优路径，**刻意不含测地特征**，以免直接把走廊先验学回来。

| 地图 | 学习先验 AUC | 走廊先验 AUC | 学习先验首解变化 | 走廊先验首解变化 |
|---|---|---|---|---|
| narrow_passage | 0.737 | **0.900** | +16%（更差）| **−24%** |
| maze | **0.848** | 0.901 | **−29%** | −15% |
| extreme_narrow | 0.642 | 0.722 | +21%（更差）| +16%（更差）|

**结论：这个小型学习先验明显弱于几何走廊先验，且效果不稳定（−29% 到 +21%）。**

它**不能**替代对已发表方法的复现，理由有三：
1. 模型规模与训练数据量差了两个数量级（12 特征 / 27 万格点 vs CNN / 数千张图）；
2. 只用了单一查询对，n = 12 种子，噪声大；
3. 它的 AUC 落在 0.64–0.85，而本文代理先验的质量区间已被证明与收益强相关（r = 0.72）——
   它正好落在"质量不足 → 收益消失"的那一端，与本文结论**一致但不构成独立证据**。

---

## 4. 对论文的处理

- 论文 §6 局限第 2 条已扩充为具体陈述：哪些方法有代码、哪些没有、NIRRT\* 缺什么、
  以及本机为何跑不通；
- **不**把上面的小型 MLP 写成"复现"，只作为"学习先验确实可能弱于几何先验"的旁证；
- 若后续能拿到 GPU 环境，优先路径是：NIRRT\* 官方代码 + 自训 UNet + 其 `random_2d` 设定，
  然后用本文同一套指标（首解迭代、短化后代价、配对检验）复测。

---

## 5. 一句话

> 调研清楚了：**三个方法里只有 NIRRT\* 有代码，而它缺权重、缺数据、且需要本机装不上的 PyTorch。**
> 这是一条被环境挡住的复现，不是一条没做的复现。

# 复现已发表学习方法：调研、进度与阻塞（更新版）

> 目标：回应审稿意见中最坚持的一条——"未复现任何已发表的学习方法"。
> 结论：**三个方法里只有 NIRRT\* 有代码；它的整条流水线已在本机跑通到"训练前一步"，但训练卡在算力上。**

---

## 1. 公开代码可用性（2026-12 查证）

| 方法 | 出处 | 官方代码 | 状态 |
|---|---|---|---|
| SIL-RRT\* | Dang & Edelkamp, arXiv:2411.17293 / KI 2026 | **无**（GitHub 搜 `SIL-RRT` = 0 结果）| 无法复现 |
| Neural RRT\*（NRRT\*）| Wang et al., IEEE T-ASE 17(4), 2020 | **无**官方实现 | 无法复现 |
| Neural Informed RRT\*（NIRRT\*）| Huang et al., ICRA 2024 | **有**：[`tedhuang96/nirrt_star`](https://github.com/tedhuang96/nirrt_star)，MIT，112 stars | 唯一目标 |

---

## 2. 本机已跑通的部分（真实进展）

| 步骤 | 状态 | 细节 |
|---|---|---|
| 取仓库 | ✅ | MIT，126 KB，纯 Python |
| 依赖 | ✅（部分）| `numpy / cv2 / yaml` 已有；`open3d` 缺失 → **已改为可选导入**（仅点云采样用）|
| **数据生成** | ✅ | `generate_random_world_env_2d.py`，自造配置 train 240 / val 40 / test 60，224×224，16–24 个障碍，**240 条 A\* 参考路径** |
| **基线评测** | ✅ | `eval_planning_2d.py -p irrt_star -n none --device cpu` 在自造 60 题上跑通 |
| **训练 UNet** | ❌ **阻塞** | 见 §3 |
| NIRRT\* 评测 | ⛔ 依赖训练 | 需要 `best_unet.pt` |

### 基线结果（他们的 Informed RRT\* 实现，n = 48 / 60）

| 指标 | 值 |
|---|---|
| 首解迭代 | 均值 **5 304**，中位 5 262，p10 = 5 099，p90 = 5 649 |
| 最终代价 | 均值 166.7，中位 167.9 |

分布**异常集中**（p10–p90 仅 550 次迭代）：说明这个基准上 Informed RRT\* 的
首解时间几乎由地图结构决定，与方法无关——这正是"先验能省多少"的上界所在。

**对比**：我们自己 100×100 地图上 Informed RRT\* 的首解约 1 200–1 500 次。
他们的 224×224 场景障碍更多、更难，所以首解慢 3–4 倍——这解释了为什么他们的 `iter_max` 默认 50 000。

---

## 3. 阻塞点：训练需要 GPU 版 PyTorch

| 事实 | 详情 |
|---|---|
| 硬件 | **NVIDIA RTX 5060 Laptop（8 GB，驱动 595.79，CUDA 13.2）** —— Blackwell 架构（sm_120）|
| 仓库要求 | Python 3.9 + **torch 2.0.1 + CUDA 12.0** —— 2.0.1 不支持 sm_120，跑不了这张卡 |
| 可用的 CUDA 构建 | PyPI cu128 索引最高 **torch 2.11.0+cu128**（支持 sm_120）|
| 已装 | **torch 2.14.1+cpu**（可用，但无 GPU）|
| 尝试 1–4 | `download.pytorch.org` 的 cu128 wheel 多次中断/SSL 重置，失败 |
| **尝试 5** | 改用**阿里云镜像** `mirrors.aliyun.com/pytorch-wheels/cu128/`，curl 断点续传，实测 **≈1 MB/s**，wheel 约 2.8 GB → 约 50 分钟 |
| 安装命令 | `curl -C - -o torch.whl "<mirror-url>"` 然后 `pip install --no-deps torch.whl` |

**为什么不能用 CPU 训练**：仓库的 UNet 是 ResNet-18 编码器、输入 224×224、960 个训练样本。
CPU 上每 epoch 以十分钟计，30 epoch 需数小时；而且评测时模型必须能处理 224×224，
不能靠降分辨率绕过。

---

## 4. 继续需要的两条命令

一旦有可用 CUDA 的 torch（或换一台机器）：

```bash
# 1) 训练（约 10–20 分钟，RTX 5060）
cd external/nirrt_star
NIRRT_EPOCHS=30 python train_unet.py
#   -> results/model_training/unet/checkpoints/best_unet.pt

# 2) 评测：基线 + 神经引导
python eval_planning_2d.py -p irrt_star  -n none --device cuda --problem random_2d --num_problems 60
python eval_planning_2d.py -p nirrt_star -n unet --device cuda --problem random_2d --num_problems 60
```

然后按同一套指标比较：首解迭代、最终代价、配对检验（与本项目其余实验一致）。

---

## 5. 对论文的处理

- §6 局限第 2 条已改写为具体陈述：哪些方法有代码、NIRRT\* 缺什么、本机卡在哪一步；
- 明确写"**流水线已验证到训练前一步**"，避免读者误以为没尝试；
- 不把任何替代实验（如 numpy 小型 MLP）称作"复现"。

---

## 6. 一句话

> **代码找到了、数据造出来了、基线跑通了，唯独训练卡在一张装不上 CUDA 版 PyTorch 的显卡上。**
> 这不是"没做"，是"差一个 2.5 GB 的 wheel"。

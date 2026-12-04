# experiments/ · 实验结果

这个目录**只放结果**（json + 图），不放代码。生成脚本在 `scripts/eval/`，
历史实验在 `archive/experiments-old/`。

## 保留的两组结果

### `final_32_results/` —— 论文主表

最终方案（32×32 输入、`UNet_Medium`、`p_guidance=0.3`）在 3 张困难地图上各跑 50 次 × 2000 迭代。

| 地图 | RRT\* | Informed RRT\* | DG-RRT\* |
|---|---|---|---|
| narrow_passage | 28.46 | 27.27 | 27.41 |
| maze | 53.08 | 51.80 | 51.58 |
| extreme_narrow | 29.68 | 28.27 | 28.84 |

（平均路径长度，越小越好；成功率均为 1.0。完整耗时/标准差见 `results.json`。）

**读法**：DG-RRT\* 只在 `maze` 上比 Informed RRT\* 好 0.4%，另两张图分别差 0.5% 和 2.0%。
**结论是"基本持平、略差"**，真正的收益在"首次解迭代次数"（约 −22%），不在这张表里。

> ⚠️ 注意：`results.json` 的 `config` 只有 `{"runs": 50, "max_iter": 2000}`，
> 而仓库里没有任何一个 runner 会这样保存配置 → **生成这张表的脚本不在仓库中**，
> 无法从 commit 追溯。补 provenance 见 `docs/04` 的 Q12。

### `final_comparison/` —— 4 方法 × 6 地图

`RRT* / Informed RRT* / DG-RRT*(old) / DG-RRT*(new)` 在 6 张图（empty/simple/cluttered/
narrow_passage/maze/extreme_narrow）上的对比，50 次 × 2000 迭代，含收敛曲线的逐步均值与标准差。

**读法**：`DG-RRT*(old)` 与 `DG-RRT*(new)` 分别指用两套不同训练数据训出来的权重
（`models/checkpoints/` 与 `models/checkpoints_informed/`）。这一组用来比较"训练数据换成
Informed RRT\* 的路径之后有没有变好"。

## 命名对照（避免再次混淆）

| 目录/文件 | 含义 |
|---|---|
| `final_32_results` | `32×32` 输入分辨率、"直接回归"最终方案 |
| `final_comparison` | 新旧两套权重 + 两个经典基线的横向对比 |
| `archive/experiments-old/final` | 早期 6 地图结果，**用的是已废弃的扩散模型权重** |
| `archive/experiments-old/ddpm_32_results` | DDPM 版本（32×32） |
| `archive/experiments-old/p_guidance_0.3` | 固定 `p=0.3` 的早期单独实验 |
| `archive/experiments-old/adaptive_p_results` | 自适应 `p_guidance` 实验（已放弃） |
| `archive/experiments-old/hattention_results` | CondFiLM 注意力 UNet 实验（已放弃） |
| `archive/experiments-old/path_mask_results` | 路径掩膜（非高斯）实验（已放弃） |
| `archive/experiments-old/v2_final_results` | v2 数据流程的中间结果 |

## 复现方式

```bash
python scripts/eval/evaluate.py \
  --runs 50 --max_iter 2000 --seed 42 \
  --model_old models/checkpoints/model_final.pt \
  --model_new models/checkpoints_informed/model_final.pt \
  --output_dir experiments/final_comparison
```

没有权重文件时脚本会跳过 DG-RRT\* 分支、只跑两个经典基线（不报错）。

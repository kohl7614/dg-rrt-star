# 论文用表（自动生成，勿手改）

所有数字由 `paper/build_tables.py` 从逐次运行记录重新计算。


## 表 1  2D 先验对比（100×100，p=0.3，每格 50 次）

来源：`research/results\study_a.json`

| 地图 | 先验 | 成功率 | 路径代价 | 首解迭代 |
|---|---|---|---|---|
| narrow_passage | RRT* | 90% | 173.94 ± 1.95 | 1231 |
| narrow_passage | Informed RRT* | 90% | 173.90 ± 2.00 | 1231 |
| narrow_passage | Guided-oracle σ=3 | 94% | 173.22 ± 1.25 | 1108 |
| narrow_passage | Guided-oracle σ=1 | 76% | 173.09 ± 2.99 | 1365 |
| narrow_passage | Guided-corridor | 96% | 174.06 ± 1.72 | 1051 |
| narrow_passage | Guided-random | 90% | 174.64 ± 2.36 | 1205 |
| narrow_passage | Guided-flat | 90% | 174.81 ± 1.77 | 1276 |
| narrow_passage | Guided-oracle σ=1 (no ellipse) | 76% | 173.09 ± 2.99 | 1365 |
| maze | RRT* | 98% | 196.37 ± 4.94 | 1369 |
| maze | Informed RRT* | 98% | 196.06 ± 4.94 | 1369 |
| maze | Guided-oracle σ=3 | 100% | 193.41 ± 3.13 | 956 |
| maze | Guided-oracle σ=1 | 100% | 189.99 ± 2.71 | 946 |
| maze | Guided-corridor | 100% | 194.80 ± 3.64 | 1088 |
| maze | Guided-random | 88% | 197.48 ± 3.95 | 1363 |
| maze | Guided-flat | 86% | 196.89 ± 3.79 | 1293 |
| maze | Guided-oracle σ=1 (no ellipse) | 100% | 189.99 ± 2.71 | 946 |
| extreme_narrow | RRT* | 98% | 168.64 ± 0.32 | 634 |
| extreme_narrow | Informed RRT* | 98% | 168.13 ± 0.30 | 634 |
| extreme_narrow | Guided-oracle σ=3 | 100% | 168.35 ± 0.31 | 627 |
| extreme_narrow | Guided-oracle σ=1 | 100% | 168.22 ± 0.36 | 656 |
| extreme_narrow | Guided-corridor | 100% | 168.49 ± 0.28 | 660 |
| extreme_narrow | Guided-random | 100% | 168.52 ± 0.35 | 650 |
| extreme_narrow | Guided-flat | 100% | 168.48 ± 0.25 | 676 |
| extreme_narrow | Guided-oracle σ=1 (no ellipse) | 100% | 168.22 ± 0.36 | 656 |


## 表 2  2D 机制对比：先验当采样分布 vs 当初始解（每格 30 次）

来源：`research/results\study_f.json`

| 方法 | 成功率 | 最终代价 | 提案代价 |
|---|---|---|---|
| informed | 96% | 179.34 ± 12.08 | — |
| guided | 92% | 177.67 ± 10.03 | — |
| adaptive | 91% | 178.05 ± 10.64 | — |
| warm:1 | 100% | 175.21 ± 7.06 | 175.72 |
| warm:1.1 | 100% | 178.15 ± 12.41 | 188.73 |
| warm:1.25 | 100% | 175.96 ± 8.20 | 208.09 |
| warm:1.45 | 97% | 175.08 ± 6.98 | 229.69 |
| tube:1 | 100% | 173.20 ± 6.28 | 175.72 |
| tube:1.1 | 100% | 173.03 ± 7.10 | 188.73 |
| tube:1.25 | 100% | 173.37 ± 7.17 | 208.09 |
| tube:1.45 | 100% | 173.16 ± 7.24 | 229.69 |


## 表 3  7-DOF 主结果（KUKA iiwa，自碰撞开，6 场景 × 30 次，按家族汇总）

来源：`research7d/results7d\baselines_v3.json`

| 家族 | 规划器 | 成功率 | 短化后代价 | 规划时间 (s) |
|---|---|---|---|---|
| cluttered | rrt_connect | 50% | 6.50 | 0.21 |
| cluttered | rrt_star | 12% | 8.51 | 1.82 |
| cluttered | informed | 12% | 8.64 | 1.91 |
| cluttered | warm | 53% | 7.20 | 2.62 |
| cluttered | tube | 53% | 6.70 | 3.79 |
| sparse | rrt_connect | 100% | 5.39 | 0.02 |
| sparse | rrt_star | 77% | 5.76 | 3.58 |
| sparse | informed | 77% | 5.77 | 4.58 |
| sparse | warm | 100% | 5.20 | 3.63 |
| sparse | tube | 100% | 4.91 | 4.44 |
| wall | rrt_connect | 100% | 8.23 | 0.14 |
| wall | rrt_star | 22% | 6.57 | 3.45 |
| wall | informed | 22% | 6.59 | 3.69 |
| wall | warm | 100% | 7.89 | 3.63 |
| wall | tube | 100% | 7.05 | 4.53 |


## 表 4  最强非学习基线对比（6 场景 × 30 次）

来源：`research7d/results7d\classical_baseline.json`

| 方案 | 成功率 | 短化后代价 | 时间 (s) |
|---|---|---|---|
| classical_light | 83% | 6.75 | 0.17 |
| classical_heavy | 84% | 6.28 | 0.74 |
| informed | 37% | 6.21 | 4.14 |
| tube | 84% | 6.13 | 5.33 |


## 表 5  先验来源消融（6 场景 × 30 次）

来源：`research7d/results7d\prior_ablation.json`

| 变体 | 成功率 | 短化后代价 | 先验/最终 代价比（中位） |
|---|---|---|---|
| informed | 37% | 6.19 | — |
| tube_own | 84% | 6.13 | 1.86 |
| tube_other | 84% | 6.13 | 1.86 |
| tube_weak | 84% | 6.13 | 1.80 |
| tube_straight | 84% | 6.13 | 1.86 |


## 表 6  预算分配：便宜先验+4k / +12k / 好先验+4k（6 场景 × 30 次）

来源：`research7d/results7d\equal_time.json`

| 方案 | 成功率 | 短化后代价 | 精修耗时 (s) | 先验构建 (s) |
|---|---|---|---|---|
| cheap+4k | 84% | 6.13 | 13.6 | 0.0 |
| cheap+12k | 84% | 5.90 | 76.9 | 0.0 |
| ref+4k | 100% | 7.37 | 11.3 | 49.6 |


## 表 7  先验质量传递（tube_own 的成功运行）

来源：`research7d/results7d\prior_ablation.json`

n=152；Pearson r=+0.719 (p=2.0e-25)；Spearman=+0.806；线性拟合 最终 ≈ 0.233 × 先验 + 3.27

| 先验分位 | n | 先验代价 | 最终代价 |
|---|---|---|---|
| 最好 25% | 38 | 6.48 | 4.84 |
| 第二 | 38 | 9.69 | 5.61 |
| 第三 | 38 | 13.67 | 6.53 |
| 最差 25% | 38 | 19.26 | 7.55 |


## 表 8  硬场景上的【保险】实验（经典管线失败的场景）

来源：`research7d/results7d\insurance_suite.json`

| 方法 | 场景 | 成功率 | 代价 | 时间 (s) |
|---|---|---|---|---|
| （先验） | cluttered_b | - | 16.47 | 8.6 |
| 经典管线 | cluttered_b | 3% | 17.25 | 2.16 |
| 便宜先验+精修 | cluttered_b | 0% | - | 0.00 |
| 昂贵先验+精修 | cluttered_b | 100% | 15.62 | 3.74 |
| （先验） | cluttered_e | - | 19.28 | 7.1 |
| 经典管线 | cluttered_e | 0% | - | 3.99 |
| 便宜先验+精修 | cluttered_e | 0% | - | 0.00 |
| 昂贵先验+精修 | cluttered_e | 100% | 16.05 | 3.34 |
| （先验） | cluttered_g | - | 9.61 | 2.2 |
| 经典管线 | cluttered_g | 47% | 11.96 | 3.43 |
| 便宜先验+精修 | cluttered_g | 10% | 10.45 | 0.44 |
| 昂贵先验+精修 | cluttered_g | 100% | 9.15 | 3.96 |
| （先验） | cluttered_q | - | 10.28 | 57.3 |
| 经典管线 | cluttered_q | 3% | 12.15 | 3.28 |
| 便宜先验+精修 | cluttered_q | 0% | - | 0.00 |
| 昂贵先验+精修 | cluttered_q | 100% | 8.91 | 2.78 |
| （先验） | cluttered_u | - | 18.59 | 42.3 |
| 经典管线 | cluttered_u | 0% | - | 3.64 |
| 便宜先验+精修 | cluttered_u | 0% | - | 0.00 |
| 昂贵先验+精修 | cluttered_u | 100% | 16.35 | 3.76 |
| （先验） | cluttered_v | - | 18.98 | 6.6 |
| 经典管线 | cluttered_v | 40% | 13.97 | 3.59 |
| 便宜先验+精修 | cluttered_v | 7% | 10.19 | 0.28 |
| 昂贵先验+精修 | cluttered_v | 100% | 14.20 | 4.23 |


## 表 11  精修在*可行先验*之上的增益（成功率由播种机制保证，非经验发现）

来源：`research7d/results7d\insurance_suite.json`

| 场景 | 先验代价 | 精修后代价 | 改善 | 先验构建 (s) |
|---|---|---|---|---|
| cluttered_b | 16.47 | 15.62 | 5.2% | 8.6 |
| cluttered_e | 19.28 | 16.05 | 16.7% | 7.1 |
| cluttered_g | 9.61 | 9.15 | 4.8% | 2.2 |
| cluttered_q | 10.28 | 8.91 | 13.2% | 57.3 |
| cluttered_u | 18.59 | 16.35 | 12.1% | 42.3 |
| cluttered_v | 18.98 | 14.20 | 25.2% | 6.6 |


## 表 10  把保险费花在重试上：等摊销预算的对照

来源：`research7d/results7d\premium_vs_retries.json`

| 场景 | 摊销预算 (s) | 经典×5 | 重试次数 | 等预算重试 | 先验+精修 |
|---|---|---|---|---|---|
| cluttered_b | 4.03 | 3% | 10.9 | 3% | 100% |
| cluttered_e | 3.57 | 0% | 5.4 | 0% | 100% |
| cluttered_g | 4.04 | 47% | 6.5 | 57% | 100% |
| cluttered_q | 4.69 | 3% | 7.6 | 0% | 100% |
| cluttered_u | 5.17 | 0% | 7.2 | 0% | 100% |
| cluttered_v | 4.45 | 40% | 6.9 | 53% | 100% |


## 表 12  单进程墙钟时间（6 场景 × 5 次，无并行争用）

来源：`research7d/results7d\timing_single.json`

| 方案 | n | 成功率 | 均值 (s) | 标准差 (s) |
|---|---|---|---|---|
| RRT-Connect + shortcut | 30 | 83% | 0.06 | 0.07 |
| RRT-Connect x5 + shortcut | 30 | 83% | 0.39 | 0.40 |
| Informed RRT* (4k) | 30 | 40% | 2.29 | 0.91 |
| prior + tube (4k) | 30 | 100% | 2.74 | 0.42 |


## 表 13  指标依赖：换四种代价定义后，先验+tube 相对基线的变化

来源：`research7d/results7d\path_metrics.json`

| 基线 | 指标 | n | 变化 | 95% CI | p |
|---|---|---|---|---|---|
| classical_heavy | 路径长度 | 50 | -0.7% | [-4.6, +3.4]% | 0.4724 |
| classical_heavy | 平滑度 (越小越好) | 50 | +24.0% | [-7.2, +59.4]% | 0.4548 |
| classical_heavy | 时间参数化时长 | 50 | +1.3% | [-3.5, +6.5]% | 0.8245 |
| classical_heavy | 避障裕度 (越大越好) | 50 | +32.9% | [-0.7, +72.4]% | 0.1452 |
| informed | 路径长度 | 22 | -14.6% | [-20.4, -8.5]% | 0.0001 |
| informed | 平滑度 (越小越好) | 22 | -19.4% | [-66.5, +58.7]% | 0.0017 |
| informed | 时间参数化时长 | 22 | -14.0% | [-20.5, -7.3]% | 0.0005 |
| informed | 避障裕度 (越大越好) | 22 | -20.3% | [-40.4, +2.1]% | 0.0056 |


## 表 14  前瞻验证：8 个未参与归纳的新场景（预注册）

来源：`research7d/results7d\forward_validation.json`

| 场景 | 经典成功率 | 先验成功率 | Δ | 代价变化 | 先验构建 (s) |
|---|---|---|---|---|---|
| cluttered_x1 | 0% | 0% | +0 pp | — | 66.3（无解） |
| cluttered_x2 | 0% | 0% | +0 pp | — | 60.6（无解） |
| cluttered_x3 | 100% | 100% | +0 pp | -3.9% | 0.1 |
| cluttered_x4 | 0% | 100% | +100 pp | — | 49.7 |
| cluttered_x5 | 100% | 100% | +0 pp | -2.4% | 0.8 |
| cluttered_x6 | 100% | 100% | +0 pp | +1.8% | 0.8 |
| cluttered_x7 | 100% | 100% | +0 pp | -8.5% | 0.1 |
| cluttered_x8 | 100% | 100% | +0 pp | -9.6% | 0.1 |


## 表 15  复现已发表学习方法：Neural RRT\*（作者 U-Net 流水线）vs RRT\*

来源：`research/results\nirrt_reproduction.json`

| 规划器 | n | 首解迭代（均值） | 中位 | 首解代价 | 最终代价 |
|---|---|---|---|---|---|
| RRT* | 30 | 245 | 208 | 229.9 | 170.4 |
| Informed RRT* | 60 | 326 | 261 | 227.1 | 165.0 |
| Neural RRT* + UNet | 30 | 206 | 110 | 201.7 | 169.9 |

配对比较（Neural RRT\* vs RRT\*）：

| 指标 | 变化 | 95% CI | p |
|---|---|---|---|
| 首解迭代 | -21.5% | [-44.9, +9.0]% | 0.0006 |
| 首解代价 | -11.4% | [-16.3, -6.2]% | 0.0000 |
| 最终代价 | -0.4% | [-2.3, +0.9]% | 0.6554 |
| 首解迭代（对 Informed） | -25.9% | [-54.6, +18.4]% | 0.0002 |


## 表 16  最强渐近最优基线：热启动 BIT* 对比先验+tube（6 场景 × 20 种子）

来源：`research7d/results7d\bitstar_baseline.json`

paired n = 100: BIT* is +11.6% versus prior+tube (6.63 vs 5.94), equal wall clock 5 s.

| 方法 | 成功率 | 代价 | 时间 (s) |
|---|---|---|---|
| BIT* (warm-started) | 100% | 6.63 | 4.93 |
| prior + tube | 100% | 5.94 | 5.26 |


## 表 17  SIL-RRT* 长程实验：自模仿轮次之间的不稳定（11 轮 × 20 种子）

来源：`research/results\sil_long.json`

uniform = round 0; best/worst rounds are selected by first-solution iterations.

| 地图 | uniform | 最好轮次 | 最好 | 最差 | 相对 uniform |
|---|---|---|---|---|---|
| extreme_narrow | 624 | 9 | 212 | 759 | -66% |
| maze | 168 | 1 | 72 | 184 | -57% |
| narrow_passage | 414 | 7 | 243 | 460 | -41% |


## 表 18  该跑几轮：第 1 轮对比随机轮次与最优轮次（11 轮 × 20 种子）

来源：`research/results\sil_long.json`

random round = mean over rounds 1..11; best round = chosen on the same test set (selection bias, upper bound only).

| 地图 | uniform | 第 1 轮 | 随机轮次（期望） | 最优轮 | 第 1 轮相对 uniform |
|---|---|---|---|---|---|
| narrow passage | 414 | 264 | 346 | 243 | -36% |
| maze | 168 | 72 | 116 | 72 | -57% |
| extreme narrow | 624 | 324 | 416 | 212 | -48% |


## 表 19  query 难度分布：同一密度下随机抽 30 个 query

来源：`research7d/results7d\query_difficulty.json`

All three arms run once per query; the last column counts the queries where five restarts fail.

| 障碍数 | 单次 RRT-Connect | 5 次重启 | 先验 + tube | 5 次重启失败 |
|---|---|---|---|---|
| 18 | 77% | 90% | 90% | 3/30 |
| 24 | 37% | 37% | 40% | 19/30 |


## 表 20  学习先验 vs 重启：同一 query 上的配对比较（每格 40 个 query）

来源：`research/results\prior_vs_restart_summary.json`

Both arms get up to five restarts at the same per-run budget; the discordant column counts (uniform fails, learned succeeds). p is exact McNemar, p_holm is Holm across all nine tests.

| 预算 | 地图 | uniform | learned | Δ (pp) | Discordant | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| 200 | narrow passage | 92% | 92% | +0 | 2/2 | 1.000 | 1.000 |
| 200 | maze | 42% | 52% | +10 | 4/0 | 0.125 | 0.875 |
| 200 | extreme narrow | 25% | 30% | +5 | 3/1 | 0.625 | 1.000 |
| 300 | narrow passage | 98% | 90% | -7 | 0/3 | 0.250 | 1.000 |
| 300 | maze | 50% | 68% | +18 | 7/0 | 0.016 | 0.125 |
| 300 | extreme narrow | 42% | 48% | +5 | 3/1 | 0.625 | 1.000 |
| 500 | narrow passage | 100% | 98% | -3 | 0/1 | 1.000 | 1.000 |
| 500 | maze | 62% | 85% | +22 | 9/0 | 0.004 | 0.035 |
| 500 | extreme narrow | 60% | 62% | +3 | 4/3 | 1.000 | 1.000 |


## 表 21  决定性对照：把强基线自己的路径做同样的精修

来源：`research7d/results7d\refine_classical.json`

n = 150 jointly successful pairs; all three paths are shortened. The third row uses no prior at all.

| 臂 | 代价 (rad) | 精修时间 (s) |
|---|---|---|
| classical_heavy (5 restarts + shortcut) | 6.21 | -- |
| prior + tube refinement | 6.01 | -- |
| **refined classical path** | 5.67 | 4.95 |


## 表 22  全文所有检验的统一清单（族内 BH-FDR，SESOI = 5%）

来源：`paper/stats_unified.json`

Every row is recomputed from the per-run records; Benjamini-Hochberg within each family, Holm for the primary family. The last column is the TOST equivalence verdict.

| 族 | 比较 | n | 差异 | p | p (BH) | 等价 |
|---|---|---|---|---|---|---|
| primary | prior+tube vs classical_heavy (cost) | 150 | -3.2% | 0.0505 | 0.0505 | no |
| primary | refined classical vs prior+tube (cost) | 150 | -5.7% | 0.0000 | 0.0000 | no |
| primary | refined classical vs classical_heavy (cost) | 150 | -8.7% | 0.0000 | 0.0000 | no |
| metrics | tube vs classical_heavy: length | 50 | -1.7% | 0.4724 | 0.6298 | no |
| metrics | tube vs classical_heavy: smooth | 50 | -0.5% | 0.4548 | 0.6298 | no |
| metrics | tube vs classical_heavy: duration | 50 | +0.1% | 0.8245 | 0.8245 | yes |
| metrics | tube vs classical_heavy: clearance | 50 | -10.5% | 0.1452 | 0.5808 | no |
| baselines | BIT* vs prior+tube (cost) | 100 | +11.6% | 0.0000 | 0.0000 | no |
| 2d_success | learned vs uniform success, extreme_narrow, 200 iters | 40 | +20.0% | 0.6250 | 0.9375 | -- |
| 2d_success | learned vs uniform success, maze, 200 iters | 40 | +23.5% | 0.1250 | 0.3750 | -- |
| 2d_success | learned vs uniform success, narrow_passage, 200 iters | 40 | +0.0% | 1.0000 | 1.0000 | -- |
| 2d_success | learned vs uniform success, extreme_narrow, 300 iters | 40 | +11.8% | 0.6250 | 0.9375 | -- |
| 2d_success | learned vs uniform success, maze, 300 iters | 40 | +35.0% | 0.0156 | 0.0703 | -- |
| 2d_success | learned vs uniform success, narrow_passage, 300 iters | 40 | -7.7% | 0.2500 | 0.5625 | -- |
| 2d_success | learned vs uniform success, extreme_narrow, 500 iters | 40 | +4.2% | 1.0000 | 1.0000 | -- |
| 2d_success | learned vs uniform success, maze, 500 iters | 40 | +36.0% | 0.0039 | 0.0352 | -- |
| 2d_success | learned vs uniform success, narrow_passage, 500 iters | 40 | -2.5% | 1.0000 | 1.0000 | -- |


## 表 23  场景聚类推断：把场景当作抽样单位重算 7-DOF 的代价比较

来源：`paper/stats_scene_clustered.json`

The pooled CI treats 180 (scene, seed) pairs as independent; the clustered CI resamples scenes.

| 比较 | 场景 | 均值差 | 池化 95% CI | 聚类 95% CI | 同向场景 | 符号检验 p |
|---|---|---|---|---|---|---|
| prior+tube vs classical_heavy | 5 | -0.20 | [-0.37, -0.04] | [-0.41, +0.01] | 4/5 | 0.375 |
| refined classical vs prior+tube | 5 | -0.34 | [-0.48, -0.20] | [-0.59, -0.12] | 5/5 | 0.062 |
| refined classical vs classical_heavy | 6 | -0.56 | [-0.70, -0.43] | [-2.26, -0.27] | 6/6 | 0.031 |


## 表 24  只跑一轮的验证：两个独立查询集上的配对比较

来源：`research/results\sil_one_round.json`

original and fresh are two different query sets; 20 seeds each, paired on seeds where both succeed.

| 查询集 | 地图 | 配对 | uniform | 第 1 轮 | 变化 | p |
|---|---|---|---|---|---|---|
| original | narrow passage | 19 | 414 | 255 | -38% | 0.112 |
| original | maze | 20 | 168 | 142 | -15% | 0.546 |
| original | extreme narrow | 20 | 624 | 369 | -41% | 0.000 |
| fresh | narrow passage | 20 | 439 | 244 | -44% | 0.114 |
| fresh | maze | 20 | 253 | 108 | -57% | 0.006 |
| fresh | extreme narrow | 20 | 594 | 424 | -29% | 0.076 |


## 表 9  公开基准（MovingAI 迷宫 100x100 裁剪，8 例 × 10 次）

来源：`research/results\movingai_runs.json`

| 方法 | 成功率 | 最终代价 | 首解迭代 | 碰撞检测 |
|---|---|---|---|---|
| RRT* | 100% | 93.44 | 1460 | 71614 |
| Informed RRT* | 100% | 92.66 | 1460 | 265003 |
| oracle 先验 | 100% | 93.07 | 608 | 66265 |
| corridor 先验 | 100% | 92.79 | 578 | 63272 |
| random 先验（对照） | 100% | 93.95 | 1484 | 94396 |

# 前瞻验证结果（预注册于 PREREGISTRATION.md）

## 逐场景

| 场景 | 经典成功率 | 先验成功率 | Δ | 共同成功样本的代价变化 | 先验构建 |
|---|---|---|---|---|---|
| cluttered_x1 | 0% | 0% | +0 pp | —（无共同成功样本） | 66.3 s（无解） |
| cluttered_x2 | 0% | 0% | +0 pp | —（无共同成功样本） | 60.6 s（无解） |
| cluttered_x3 | 100% | 100% | +0 pp | -3.9% | 0.1 s |
| cluttered_x4 | 0% | 100% | +100 pp | —（无共同成功样本） | 49.7 s |
| cluttered_x5 | 100% | 100% | +0 pp | -2.4% | 0.8 s |
| cluttered_x6 | 100% | 100% | +0 pp | +1.8% | 0.8 s |
| cluttered_x7 | 100% | 100% | +0 pp | -8.5% | 0.1 s |
| cluttered_x8 | 100% | 100% | +0 pp | -9.6% | 0.1 s |

## 登记的预测

| 编号 | 结果 | 依据 |
|---|---|---|
| P1a | **不成立** | 3 hard scenes; deltas +0pp, +0pp, +100pp; no-prior scenes among them: ['cluttered_x1', 'cluttered_x2'] |
| P1b | **成立** | 5 easy scenes; max delta +0pp |
| P2 | **不成立** | cost change range [-9.6%, +1.8%] over 5 scenes with common successes |
| P3 (as registered) | **成立** | median hard build 60.6s; unsolvable ['cluttered_x1', 'cluttered_x2'] (subset of hard: True) |
| P3 (as coded) | **不成立** | the coded check required *all* hard scenes to be unsolvable; that was an implementation error, not a registered prediction |
| P4 | **成立** | spearman rho=-0.49 (p=0.220, n=8) |

## 汇总效应

- 成功率：先验 − 经典 = **+12.5 pp**，95% CI [+8.3, +16.7]（n = 240）
- 代价（共同成功样本，n = 150）：先验 / 经典 − 1 = **-2.3%**，95% CI [-4.7, +0.3]

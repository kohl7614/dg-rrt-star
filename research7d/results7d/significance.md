# 显著性重算：95% bootstrap CI 与 Holm 校正

配对 bootstrap 10000 次；Holm-Bonferroni 校正覆盖全部 17 项检验。

| 比较 | 类型 | n | 效应 | 95% CI | p | p(Holm) | 判定 |
|---|---|---|---|---|---|---|---|
| classical vs expensive prior [success] | success | 180 | -84.4pp | [-89.4, -78.9]pp | 0.0000 | 0.0000 | **成立** |
| equal-budget retries vs prior [success] | success | 180 | -81.1pp | [-86.7, -75.0]pp | 0.0000 | 0.0000 | **成立** |
| Informed RRT* vs prior+tube [success] | success | 180 | -47.8pp | [-55.0, -40.6]pp | 0.0000 | 0.0000 | **成立** |
| RRT-Connect+shortcut vs prior+tube | cost | 150 | +12.3% | [+9.5, +15.2]% | 0.0000 | 0.0000 | **成立** |
| oracle prior vs Informed [first iter] | cost | 80 | -58.4% | [-73.1, -43.9]% | 0.0000 | 0.0000 | **成立** |
| corridor prior vs Informed [first iter] | cost | 80 | -60.4% | [-75.9, -45.6]% | 0.0000 | 0.0000 | **成立** |
| Informed RRT* vs prior+tube | cost | 66 | +18.7% | [+13.0, +25.4]% | 0.0000 | 0.0000 | **成立** |
| 12k iters vs 4k iters (same prior) | cost | 152 | -3.8% | [-5.5, -2.2]% | 0.0000 | 0.0002 | **成立** |
| oracle prior vs Informed [cost] | cost | 80 | +0.4% | [+0.1, +0.8]% | 0.0001 | 0.0005 | **成立** |
| classical vs expensive prior [cost, common successes] | cost | 28 | +12.5% | [+4.6, +19.9]% | 0.0029 | 0.0232 | 成立 |
| expensive prior vs cheap prior (both 4k) | cost | 152 | +2.7% | [-0.3, +5.6]% | 0.0038 | 0.0268 | 成立 |
| corridor prior vs Informed [cost] | cost | 80 | +0.1% | [-0.2, +0.4]% | 0.0110 | 0.0661 | **校正后不成立** |
| RRT-Connect x5+shortcut vs prior+tube | cost | 150 | +3.3% | [+0.7, +6.1]% | 0.0505 | 0.2523 | 不显著 |
| equal-budget retries vs 5 restarts [success] | success | 180 | +3.3pp | [-2.8, +9.4]pp | 0.3616 | 1.0000 | 不显著 |
| RRT-Connect+shortcut vs prior+tube [success] | success | 180 | -1.1pp | [-2.8, +0.0]pp | 0.5000 | 1.0000 | 不显著 |
| another query's prior vs own prior | cost | 150 | +0.0% | [-2.7, +2.6]% | 0.7448 | 1.0000 | 不显著 |
| RRT-Connect x5+shortcut vs prior+tube [success] | success | 180 | -0.6pp | [-2.8, +1.1]pp | 1.0000 | 1.0000 | 不显著 |

## 校正后被降级的结论

- **corridor prior vs Informed [cost]**：原始 p = 0.0110 → Holm p = 0.0661，效应 +0.1%，CI [-0.2, +0.4]

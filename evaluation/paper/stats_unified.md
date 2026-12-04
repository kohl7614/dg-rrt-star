# 统一统计表

所有比较从逐次记录重算；SESOI = 比较臂均值的 5%（先于看结果声明）。族内 BH-FDR；主族另报 Holm。

| 族 | 比较 | n | A | B | 差异 | 95% CI | p | p_BH | 等价 (TOST) |
|---|---|---|---|---|---|---|---|---|---|
| primary | prior+tube vs classical_heavy (cost) | 150 | 6.006 | 6.206 | -0.200 (-3.2%) | [-0.362, -0.037] | 0.0505 | 0.0505 | 否 |
| primary | refined classical vs prior+tube (cost) | 150 | 5.666 | 6.006 | -0.340 (-5.7%) | [-0.490, -0.202] | 0.0000 | 0.0000 | 否 |
| primary | refined classical vs classical_heavy (cost) | 150 | 5.666 | 6.206 | -0.540 (-8.7%) | [-0.663, -0.419] | 0.0000 | 0.0000 | 否 |
| metrics | tube vs classical_heavy: length | 50 | 5.997 | 6.098 | -0.101 (-1.7%) | [-0.382, +0.173] | 0.4724 | 0.6298 | 否 |
| metrics | tube vs classical_heavy: smooth | 50 | 0.000 | 0.000 | -0.000 (-0.5%) | [-0.000, +0.000] | 0.4548 | 0.6298 | 否 |
| metrics | tube vs classical_heavy: duration | 50 | 0.396 | 0.395 | +0.000 (+0.1%) | [-0.021, +0.023] | 0.8245 | 0.8245 | 是 |
| metrics | tube vs classical_heavy: clearance | 50 | 0.035 | 0.039 | -0.004 (-10.5%) | [-0.013, +0.006] | 0.1452 | 0.5808 | 否 |
| baselines | BIT* vs prior+tube (cost) | 100 | 6.630 | 5.940 | +0.689 (+11.6%) | [+0.448, +0.943] | 0.0000 | 0.0000 | 否 |
| 2d_success | learned vs uniform success, extreme_narrow, 200 iters | 40 | 0.250 | 0.300 | +0.050 (+20.0%) | — | 0.6250 | 0.9375 | — |
| 2d_success | learned vs uniform success, maze, 200 iters | 40 | 0.425 | 0.525 | +0.100 (+23.5%) | — | 0.1250 | 0.3750 | — |
| 2d_success | learned vs uniform success, narrow_passage, 200 iters | 40 | 0.925 | 0.925 | +0.000 (+0.0%) | — | 1.0000 | 1.0000 | — |
| 2d_success | learned vs uniform success, extreme_narrow, 300 iters | 40 | 0.425 | 0.475 | +0.050 (+11.8%) | — | 0.6250 | 0.9375 | — |
| 2d_success | learned vs uniform success, maze, 300 iters | 40 | 0.500 | 0.675 | +0.175 (+35.0%) | — | 0.0156 | 0.0703 | — |
| 2d_success | learned vs uniform success, narrow_passage, 300 iters | 40 | 0.975 | 0.900 | -0.075 (-7.7%) | — | 0.2500 | 0.5625 | — |
| 2d_success | learned vs uniform success, extreme_narrow, 500 iters | 40 | 0.600 | 0.625 | +0.025 (+4.2%) | — | 1.0000 | 1.0000 | — |
| 2d_success | learned vs uniform success, maze, 500 iters | 40 | 0.625 | 0.850 | +0.225 (+36.0%) | — | 0.0039 | 0.0352 | — |
| 2d_success | learned vs uniform success, narrow_passage, 500 iters | 40 | 1.000 | 0.975 | -0.025 (-2.5%) | — | 1.0000 | 1.0000 | — |

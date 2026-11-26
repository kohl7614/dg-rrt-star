# 7-DOF v2 results

_900 runs = 6 scenarios x 5 planners x 30 seeds_

Costs are in radians of joint-space path length. `short` = identical random shortcutting applied to every planner.


## Per scenario

| Scenario | Planner | Success | Cost (raw) | Cost (short) | Plan time (s) | State checks | Prior cost |
|---|---|---|---|---|---|---|---|
| cluttered_a | RRT-Connect | 100% | 16.76 | 10.26 | 0.05 | 947 | - |
| cluttered_a | RRT* | 33% | 12.22 | 9.87 | 2.29 | 27756 | - |
| cluttered_a | Informed RRT* | 33% | 12.24 | 10.11 | 2.43 | 28102 | - |
| cluttered_a | WarmStart | 100% | 14.44 | 10.16 | 2.33 | 29068 | 16.8 |
| cluttered_a | Tube | 100% | 11.35 | 9.33 | 4.01 | 32272 | 16.8 |
| cluttered_b | RRT-Connect | 73% | 10.13 | 5.84 | 0.32 | 3872 | - |
| cluttered_b | RRT* | 40% | 7.45 | 5.43 | 2.43 | 30336 | - |
| cluttered_b | Informed RRT* | 40% | 7.46 | 5.32 | 2.85 | 35189 | - |
| cluttered_b | WarmStart | 90% | 9.56 | 5.90 | 2.87 | 32244 | 10.7 |
| cluttered_b | Tube | 90% | 7.18 | 5.36 | 4.13 | 30558 | 10.7 |
| sparse_a | RRT-Connect | 100% | 9.71 | 6.96 | 0.01 | 296 | - |
| sparse_a | RRT* | 100% | 9.01 | 7.18 | 3.33 | 41622 | - |
| sparse_a | Informed RRT* | 100% | 9.04 | 7.28 | 4.86 | 63083 | - |
| sparse_a | WarmStart | 100% | 9.29 | 6.94 | 3.25 | 42184 | 9.7 |
| sparse_a | Tube | 100% | 8.25 | 6.76 | 4.40 | 34064 | 9.7 |
| sparse_b | RRT-Connect | 100% | 12.00 | 7.50 | 0.04 | 705 | - |
| sparse_b | RRT* | 77% | 10.30 | 7.57 | 3.22 | 39037 | - |
| sparse_b | Informed RRT* | 77% | 10.29 | 7.74 | 4.21 | 47133 | - |
| sparse_b | WarmStart | 100% | 10.76 | 7.42 | 3.33 | 40245 | 12.0 |
| sparse_b | Tube | 100% | 8.33 | 6.91 | 4.32 | 33388 | 12.0 |
| wall_a | RRT-Connect | 100% | 8.86 | 6.02 | 0.01 | 345 | - |
| wall_a | RRT* | 20% | 9.73 | 6.93 | 3.07 | 38237 | - |
| wall_a | Informed RRT* | 20% | 9.64 | 7.31 | 3.33 | 40939 | - |
| wall_a | WarmStart | 100% | 8.33 | 6.00 | 3.08 | 38487 | 8.9 |
| wall_a | Tube | 100% | 7.03 | 5.88 | 3.65 | 28163 | 8.9 |
| wall_b | RRT-Connect | 100% | 16.36 | 8.55 | 0.11 | 1711 | - |
| wall_b | RRT* | 3% | 5.69 | 4.86 | 3.15 | 39360 | - |
| wall_b | Informed RRT* | 3% | 5.69 | 4.86 | 3.23 | 40150 | - |
| wall_b | WarmStart | 100% | 12.97 | 7.97 | 3.31 | 41529 | 16.4 |
| wall_b | Tube | 100% | 9.41 | 6.67 | 4.08 | 35082 | 16.4 |

## Pooled by map family

| Scenario | Planner | Success | Cost (raw) | Cost (short) | Plan time (s) | State checks | Prior cost |
|---|---|---|---|---|---|---|---|
| cluttered | RRT-Connect | 87% | 13.95 | 8.39 | 0.19 | 2410 | - |
| cluttered | RRT* | 37% | 9.62 | 7.45 | 2.36 | 29046 | - |
| cluttered | Informed RRT* | 37% | 9.63 | 7.50 | 2.64 | 31645 | - |
| cluttered | WarmStart | 95% | 12.13 | 8.14 | 2.59 | 30656 | 13.9 |
| cluttered | Tube | 95% | 9.38 | 7.45 | 4.06 | 31415 | 13.9 |
| sparse | RRT-Connect | 100% | 10.85 | 7.23 | 0.02 | 501 | - |
| sparse | RRT* | 88% | 9.57 | 7.35 | 3.27 | 40329 | - |
| sparse | Informed RRT* | 88% | 9.58 | 7.48 | 4.53 | 55108 | - |
| sparse | WarmStart | 100% | 10.02 | 7.18 | 3.29 | 41215 | 10.9 |
| sparse | Tube | 100% | 8.29 | 6.84 | 4.36 | 33726 | 10.9 |
| wall | RRT-Connect | 100% | 12.61 | 7.29 | 0.06 | 1028 | - |
| wall | RRT* | 12% | 9.15 | 6.64 | 3.11 | 38798 | - |
| wall | Informed RRT* | 12% | 9.08 | 6.96 | 3.28 | 40545 | - |
| wall | WarmStart | 100% | 10.65 | 6.98 | 3.19 | 40008 | 12.6 |
| wall | Tube | 100% | 8.22 | 6.27 | 3.86 | 31623 | 12.6 |

## Relative to Informed RRT* (shortened cost / success)

| Scenario | Planner | Δ cost | Wilcoxon p | Δ success | McNemar p |
|---|---|---|---|---|---|
| cluttered_a | RRT-Connect | +1.4% | 0.695 | +67pp | 0.000 |
| cluttered_a | RRT* | -2.4% | 0.249 | +0pp | 1.000 |
| cluttered_a | WarmStart | +0.4% | 1.000 | +67pp | 0.000 |
| cluttered_a | Tube | -7.8% | 0.037 | +67pp | 0.000 |
| cluttered_b | RRT-Connect | +9.9% | 0.328 | +33pp | 0.002 |
| cluttered_b | RRT* | +2.1% | 0.068 | +0pp | 1.000 |
| cluttered_b | WarmStart | +10.8% | 0.033 | +50pp | 0.000 |
| cluttered_b | Tube | +0.7% | 0.519 | +50pp | 0.000 |
| sparse_a | RRT-Connect | -4.4% | 0.038 | +0pp | 1.000 |
| sparse_a | RRT* | -1.4% | 0.363 | +0pp | 1.000 |
| sparse_a | WarmStart | -4.7% | 0.011 | +0pp | 1.000 |
| sparse_a | Tube | -7.1% | 0.000 | +0pp | 1.000 |
| sparse_b | RRT-Connect | -3.1% | 0.179 | +23pp | 0.016 |
| sparse_b | RRT* | -2.1% | 0.239 | +0pp | 1.000 |
| sparse_b | WarmStart | -4.2% | 0.086 | +23pp | 0.016 |
| sparse_b | Tube | -10.7% | 0.001 | +23pp | 0.016 |
| wall_a | RRT-Connect | -17.6% | - | +80pp | 0.000 |
| wall_a | RRT* | -5.2% | - | +0pp | 1.000 |
| wall_a | WarmStart | -17.9% | - | +80pp | 0.000 |
| wall_a | Tube | -19.6% | - | +80pp | 0.000 |
| wall_b | RRT-Connect | +75.9% | - | +97pp | 0.000 |
| wall_b | RRT* | +0.0% | - | +0pp | 1.000 |
| wall_b | WarmStart | +63.8% | - | +97pp | 0.000 |
| wall_b | Tube | +37.1% | - | +97pp | 0.000 |

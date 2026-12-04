# DG-RRT* follow-up — results

_cells: A=1200, B=960, C=240, D=900, E=500_

### Table A — prior comparison (p = 0.3, 50 runs/cell)

| Map | Planner | Succ | Cost | Cost/A*grid | 1st-sol iter | Node/iter | Collision checks |
|---|---|---|---|---|---|---|---|
| narrow_passage | RRT* | 90% | 173.9±2.0 | 0.958 | 1231 | 0.746 | 39041 |
| narrow_passage | Informed RRT* | 90% | 173.9±2.0 | 0.958 | 1231 | 0.777 | 42267 |
| narrow_passage | Guided-oracle σ=3 | 94% | 173.2±1.3 | 0.954 | 1108 | 0.643 | 30569 |
| narrow_passage | Guided-oracle σ=1 | 76% | 173.1±3.0 | 0.953 | 1365 | 0.627 | 28435 |
| narrow_passage | Guided-corridor | 96% | 174.1±1.7 | 0.959 | 1051 | 0.630 | 29661 |
| narrow_passage | Guided-random | 90% | 174.6±2.4 | 0.962 | 1205 | 0.622 | 28066 |
| narrow_passage | Guided-flat | 90% | 174.8±1.8 | 0.963 | 1276 | 0.624 | 27997 |
| narrow_passage | Guided-oracle σ=1 (no ellipse) | 76% | 173.1±3.0 | 0.953 | 1365 | 0.627 | 28435 |
| maze | RRT* | 98% | 196.4±4.9 | 0.973 | 1369 | 0.588 | 32297 |
| maze | Informed RRT* | 98% | 196.1±4.9 | 0.971 | 1369 | 0.611 | 34805 |
| maze | Guided-oracle σ=3 | 100% | 193.4±3.1 | 0.958 | 956 | 0.577 | 34894 |
| maze | Guided-oracle σ=1 | 100% | 190.0±2.7 | 0.941 | 946 | 0.577 | 36053 |
| maze | Guided-corridor | 100% | 194.8±3.6 | 0.965 | 1088 | 0.551 | 31007 |
| maze | Guided-random | 88% | 197.5±3.9 | 0.978 | 1363 | 0.493 | 24097 |
| maze | Guided-flat | 86% | 196.9±3.8 | 0.976 | 1293 | 0.504 | 25108 |
| maze | Guided-oracle σ=1 (no ellipse) | 100% | 190.0±2.7 | 0.941 | 946 | 0.577 | 36053 |
| extreme_narrow | RRT* | 98% | 168.6±0.3 | 0.992 | 634 | 0.310 | 11481 |
| extreme_narrow | Informed RRT* | 98% | 168.1±0.3 | 0.989 | 634 | 0.566 | 38858 |
| extreme_narrow | Guided-oracle σ=3 | 100% | 168.4±0.3 | 0.990 | 627 | 0.369 | 17836 |
| extreme_narrow | Guided-oracle σ=1 | 100% | 168.2±0.4 | 0.990 | 656 | 0.367 | 17494 |
| extreme_narrow | Guided-corridor | 100% | 168.5±0.3 | 0.991 | 660 | 0.369 | 16924 |
| extreme_narrow | Guided-random | 100% | 168.5±0.3 | 0.991 | 650 | 0.369 | 17103 |
| extreme_narrow | Guided-flat | 100% | 168.5±0.2 | 0.991 | 676 | 0.370 | 16935 |
| extreme_narrow | Guided-oracle σ=1 (no ellipse) | 100% | 168.2±0.4 | 0.990 | 656 | 0.367 | 17494 |

### Table A2 — change vs Informed RRT* (Wilcoxon signed-rank, paired seeds)

| Planner | Map | Δcost | p | Δ1st-sol | p |
|---|---|---|---|---|---|
| RRT* | narrow_passage | 0.0% | 0.1428 | 0.0% | - |
| RRT* | maze | 0.2% | 0.6268 | 0.0% | - |
| RRT* | extreme_narrow | 0.3% | 0.0000 | 0.0% | - |
| Guided-oracle σ=3 | narrow_passage | -0.4% | 0.0423 | -9.9% | 0.4189 |
| Guided-oracle σ=3 | maze | -1.4% | 0.0001 | -30.2% | 0.0000 |
| Guided-oracle σ=3 | extreme_narrow | 0.1% | 0.0006 | -1.0% | 0.8360 |
| Guided-oracle σ=1 | narrow_passage | -0.5% | 0.0218 | 10.9% | 0.0026 |
| Guided-oracle σ=1 | maze | -3.1% | 0.0000 | -30.9% | 0.0000 |
| Guided-oracle σ=1 | extreme_narrow | 0.1% | 0.3739 | 3.6% | 0.3478 |
| Guided-corridor | narrow_passage | 0.1% | 0.2228 | -14.6% | 0.0160 |
| Guided-corridor | maze | -0.6% | 0.0929 | -20.5% | 0.0001 |
| Guided-corridor | extreme_narrow | 0.2% | 0.0000 | 4.1% | 0.4530 |
| Guided-random | narrow_passage | 0.4% | 0.2065 | -2.1% | 0.7004 |
| Guided-random | maze | 0.7% | 0.0831 | -0.4% | 0.8437 |
| Guided-random | extreme_narrow | 0.2% | 0.0000 | 2.6% | 0.4412 |
| Guided-flat | narrow_passage | 0.5% | 0.0001 | 3.7% | 0.2163 |
| Guided-flat | maze | 0.4% | 0.2278 | -5.5% | 0.5605 |
| Guided-flat | extreme_narrow | 0.2% | 0.0000 | 6.6% | 0.3529 |
| Guided-oracle σ=1 (no ellipse) | narrow_passage | -0.5% | 0.0218 | 10.9% | 0.0026 |
| Guided-oracle σ=1 (no ellipse) | maze | -3.1% | 0.0000 | -30.9% | 0.0000 |
| Guided-oracle σ=1 (no ellipse) | extreme_narrow | 0.1% | 0.3739 | 3.6% | 0.3478 |

![anytime A](figures/anytime_a.png)

### Table B — guidance probability sweep (20 runs/cell)

| Prior | p | narrow_passage cost / 1st | maze cost / 1st | extreme_narrow cost / 1st |
|---|---|---|---|---|
| Guided-oracle σ=1 | 0.05 | 174.0 / 1322 (90%) | 192.4 / 1219 (95%) | 168.4 / 699 (100%) |
| Guided-oracle σ=1 | 0.1 | 173.0 / 1315 (85%) | 190.8 / 1135 (95%) | 168.3 / 615 (100%) |
| Guided-oracle σ=1 | 0.2 | 173.0 / 1472 (100%) | 189.6 / 1009 (100%) | 168.3 / 698 (100%) |
| Guided-oracle σ=1 | 0.3 | 173.7 / 1482 (75%) | 190.2 / 923 (100%) | 168.3 / 678 (100%) |
| Guided-oracle σ=1 | 0.5 | 172.7 / 1658 (55%) | 190.6 / 826 (100%) | 168.4 / 566 (100%) |
| Guided-oracle σ=1 | 0.7 | 176.6 / 1805 (15%) | 191.6 / 1065 (95%) | 168.6 / 533 (95%) |
| Guided-oracle σ=1 | 0.9 | 174.8 / 557 (5%) | 191.6 / 1306 (55%) | 168.7 / 575 (75%) |
| Guided-oracle σ=1 | 1.0 | 172.1 / 1441 (10%) | 190.5 / 1455 (10%) | 168.8 / 400 (70%) |
| Guided-corridor | 0.05 | 173.6 / 1150 (80%) | 195.4 / 1387 (100%) | 168.5 / 674 (95%) |
| Guided-corridor | 0.1 | 174.2 / 1259 (85%) | 195.5 / 1451 (90%) | 168.4 / 736 (100%) |
| Guided-corridor | 0.2 | 173.5 / 1062 (95%) | 194.6 / 1248 (100%) | 168.4 / 630 (95%) |
| Guided-corridor | 0.3 | 174.2 / 1105 (100%) | 194.8 / 1090 (100%) | 168.5 / 689 (100%) |
| Guided-corridor | 0.5 | 175.6 / 1068 (95%) | 195.9 / 906 (100%) | 168.6 / 725 (95%) |
| Guided-corridor | 0.7 | 175.9 / 1130 (100%) | 199.6 / 1099 (100%) | 168.7 / 722 (90%) |
| Guided-corridor | 0.9 | 177.9 / 827 (70%) | 203.4 / 1038 (95%) | 169.2 / 812 (90%) |
| Guided-corridor | 1.0 | 178.4 / 653 (75%) | 206.5 / 902 (80%) | 169.5 / 664 (50%) |

![p sweep](figures/p_sweep.png)

### Table C — unseen procedural maps (3 layouts × 20 runs)

| Planner | Layout | Succ | Cost | 1st-sol iter |
|---|---|---|---|---|
| Informed RRT* | map0 | 100% | 157.7 | 691 |
| Informed RRT* | map1 | 95% | 149.2 | 391 |
| Informed RRT* | map2 | 90% | 154.1 | 877 |
| Guided-oracle σ=1 | map0 | 100% | 155.5 | 751 |
| Guided-oracle σ=1 | map1 | 95% | 148.5 | 454 |
| Guided-oracle σ=1 | map2 | 95% | 152.9 | 903 |
| Guided-corridor | map0 | 100% | 157.3 | 679 |
| Guided-corridor | map1 | 100% | 149.4 | 387 |
| Guided-corridor | map2 | 100% | 153.3 | 821 |
| Guided-random | map0 | 95% | 158.3 | 580 |
| Guided-random | map1 | 100% | 150.1 | 503 |
| Guided-random | map2 | 100% | 154.5 | 866 |

| Planner | pooled Succ | pooled Cost | pooled 1st-sol |
|---|---|---|---|
| Informed RRT* | 95% | 153.7 | 650 |
| Guided-oracle σ=1 | 97% | 152.4 | 703 |
| Guided-corridor | 100% | 153.3 | 629 |
| Guided-random | 98% | 154.2 | 651 |

### Table D — prior bandwidth dose-response (30 runs/cell)

| Prior | Map | Succ | Cost | 1st-sol iter | Node/iter |
|---|---|---|---|---|---|
| oracle σ=0.75 | narrow_passage | 87% | 172.0 | 1236 | 0.636 |
| oracle σ=0.75 | maze | 100% | 188.8 | 966 | 0.579 |
| oracle σ=0.75 | extreme_narrow | 100% | 168.3 | 678 | 0.365 |
| oracle σ=1 | narrow_passage | 77% | 173.5 | 1478 | 0.626 |
| oracle σ=1 | maze | 100% | 190.2 | 911 | 0.580 |
| oracle σ=1 | extreme_narrow | 100% | 168.3 | 611 | 0.367 |
| oracle σ=1.5 | narrow_passage | 83% | 173.0 | 1455 | 0.631 |
| oracle σ=1.5 | maze | 100% | 191.0 | 944 | 0.584 |
| oracle σ=1.5 | extreme_narrow | 100% | 168.3 | 642 | 0.368 |
| oracle σ=2 | narrow_passage | 97% | 172.8 | 1317 | 0.642 |
| oracle σ=2 | maze | 100% | 191.9 | 880 | 0.595 |
| oracle σ=2 | extreme_narrow | 100% | 168.3 | 647 | 0.367 |
| oracle σ=3 | narrow_passage | 97% | 173.3 | 1033 | 0.646 |
| oracle σ=3 | maze | 100% | 193.0 | 924 | 0.584 |
| oracle σ=3 | extreme_narrow | 100% | 168.3 | 685 | 0.365 |
| oracle σ=5 | narrow_passage | 97% | 173.8 | 1019 | 0.642 |
| oracle σ=5 | maze | 97% | 194.5 | 1177 | 0.536 |
| oracle σ=5 | extreme_narrow | 100% | 168.4 | 633 | 0.371 |
| corridor τ=0.02 | narrow_passage | 97% | 173.3 | 1046 | 0.634 |
| corridor τ=0.02 | maze | 100% | 193.7 | 1138 | 0.541 |
| corridor τ=0.02 | extreme_narrow | 100% | 168.5 | 645 | 0.368 |
| corridor τ=0.05 | narrow_passage | 97% | 174.0 | 1038 | 0.629 |
| corridor τ=0.05 | maze | 100% | 194.7 | 1083 | 0.556 |
| corridor τ=0.05 | extreme_narrow | 100% | 168.5 | 637 | 0.367 |
| corridor τ=0.1 | narrow_passage | 97% | 174.1 | 978 | 0.637 |
| corridor τ=0.1 | maze | 97% | 195.3 | 1131 | 0.538 |
| corridor τ=0.1 | extreme_narrow | 100% | 168.5 | 637 | 0.367 |
| corridor τ=0.2 | narrow_passage | 93% | 174.6 | 1094 | 0.620 |
| corridor τ=0.2 | maze | 97% | 196.9 | 1188 | 0.532 |
| corridor τ=0.2 | extreme_narrow | 100% | 168.5 | 637 | 0.367 |

![dose response](figures/dose_response.png)

### Table E — unseen maps with single-cell bottlenecks (5 layouts × 20 runs)

| Planner | bottleneck0 | bottleneck1 | bottleneck2 | bottleneck3 | bottleneck4 | pooled succ | pooled cost | pooled 1st-sol | McNemar p (succ) |
|---|---|---|---|---|---|---|---|---|---|
| Informed RRT* | 65% / 931 | 65% / 1136 | 85% / 763 | 60% / 1107 | 40% / 1185 | 63% | 156.0 | 994 | 1.0000 |
| Guided-oracle σ=1 | 90% / 472 | 100% / 786 | 80% / 708 | 35% / 901 | 80% / 1168 | 77% | 159.2 | 786 | 0.0385 |
| Guided-oracle σ=3 | 50% / 668 | 80% / 968 | 90% / 561 | 35% / 961 | 80% / 1140 | 67% | 163.3 | 854 | 0.6076 |
| Guided-corridor | 75% / 876 | 70% / 916 | 75% / 939 | 60% / 1030 | 55% / 914 | 67% | 159.6 | 933 | 0.5847 |
| Guided-random | 65% / 851 | 50% / 935 | 75% / 818 | 65% / 1064 | 60% / 1009 | 63% | 163.0 | 930 | 1.0000 |

![bottleneck](figures/bottleneck.png)

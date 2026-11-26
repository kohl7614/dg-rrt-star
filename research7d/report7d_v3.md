# 7-DOF: self-collision on (v3) vs off (v2)

Costs are shortened (identical post-processing). v3 loads the URDF with `URDF_USE_SELF_COLLISION`.


## Per-family comparison

| Family | Planner | v2 succ | v2 cost | v3 succ | v3 cost | v3 time (s) |
|---|---|---|---|---|---|---|
| cluttered | RRT-Connect | 87% | 8.39 | 50% | 6.50 | 0.21 |
| cluttered | RRT* | 37% | 7.45 | 12% | 8.51 | 1.82 |
| cluttered | Informed RRT* | 37% | 7.50 | 12% | 8.64 | 1.91 |
| cluttered | WarmStart | 95% | 8.14 | 53% | 7.20 | 2.62 |
| cluttered | Tube | 95% | 7.45 | 53% | 6.70 | 3.79 |
| sparse | RRT-Connect | 100% | 7.23 | 100% | 5.39 | 0.02 |
| sparse | RRT* | 88% | 7.35 | 77% | 5.76 | 3.58 |
| sparse | Informed RRT* | 88% | 7.48 | 77% | 5.77 | 4.58 |
| sparse | WarmStart | 100% | 7.18 | 100% | 5.20 | 3.63 |
| sparse | Tube | 100% | 6.84 | 100% | 4.91 | 4.44 |
| wall | RRT-Connect | 100% | 7.29 | 100% | 8.23 | 0.14 |
| wall | RRT* | 12% | 6.64 | 22% | 6.57 | 3.45 |
| wall | Informed RRT* | 12% | 6.96 | 22% | 6.59 | 3.69 |
| wall | WarmStart | 100% | 6.98 | 100% | 7.89 | 3.63 |
| wall | Tube | 100% | 6.27 | 100% | 7.05 | 4.53 |

## v3 — relative to Informed RRT*

| Family | Planner | Δ cost | Wilcoxon p | Δ success | McNemar p |
|---|---|---|---|---|---|
| cluttered | RRT-Connect | -24.7% | - | +38pp | 0.000 |
| cluttered | RRT* | -1.6% | - | +0pp | 1.000 |
| cluttered | WarmStart | -16.7% | - | +42pp | 0.000 |
| cluttered | Tube | -22.4% | - | +42pp | 0.000 |
| sparse | RRT-Connect | -6.6% | 0.022 | +23pp | 0.000 |
| sparse | RRT* | -0.1% | 0.845 | +0pp | 1.000 |
| sparse | WarmStart | -9.9% | 0.000 | +23pp | 0.000 |
| sparse | Tube | -14.9% | 0.000 | +23pp | 0.000 |
| wall | RRT-Connect | +24.9% | 0.213 | +78pp | 0.000 |
| wall | RRT* | -0.2% | 0.655 | +0pp | 1.000 |
| wall | WarmStart | +19.8% | 0.328 | +78pp | 0.000 |
| wall | Tube | +7.1% | 0.127 | +78pp | 0.000 |

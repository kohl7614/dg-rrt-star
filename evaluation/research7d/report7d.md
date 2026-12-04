# 7-DOF results

_300 runs, 3 scenarios × 5 planners_


## sparse

| Planner | Success | Cost (mean±sd) | 1st-sol iter | Time (s) | State checks | Prior cost | Prior time (ms) |
|---|---|---|---|---|---|---|---|
| RRT-Connect | 100% | 8.21±1.40 | nan | 0.01 | 135 | - | - |
| RRT* | 100% | 7.84±1.28 | 74 | 2.86 | 47941 | - | - |
| Informed RRT* | 100% | 7.69±1.31 | 74 | 4.73 | 89495 | - | - |
| WarmStart | 100% | 7.63±1.10 | 0 | 2.73 | 48619 | 8.21 | 6 |
| Tube | 100% | 5.73±0.14 | 0 | 21.58 | 291558 | 8.21 | 6 |

## cluttered

| Planner | Success | Cost (mean±sd) | 1st-sol iter | Time (s) | State checks | Prior cost | Prior time (ms) |
|---|---|---|---|---|---|---|---|
| RRT-Connect | 100% | 21.63±4.24 | nan | 0.23 | 3584 | - | - |
| RRT* | 90% | 16.95±2.87 | 1636 | 1.82 | 30448 | - | - |
| Informed RRT* | 90% | 17.05±2.95 | 1636 | 2.90 | 31440 | - | - |
| WarmStart | 100% | 20.42±4.24 | 0 | 2.46 | 40717 | 21.63 | 222 |
| Tube | 100% | 12.67±2.28 | 0 | 13.00 | 198988 | 21.63 | 222 |

## wall

| Planner | Success | Cost (mean±sd) | 1st-sol iter | Time (s) | State checks | Prior cost | Prior time (ms) |
|---|---|---|---|---|---|---|---|
| RRT-Connect | 100% | 10.53±2.86 | nan | 0.07 | 1097 | - | - |
| RRT* | 60% | 9.93±1.97 | 1996 | 2.83 | 47310 | - | - |
| Informed RRT* | 60% | 9.90±2.14 | 1996 | 3.39 | 57105 | - | - |
| WarmStart | 100% | 9.29±1.79 | 0 | 2.92 | 49514 | 10.53 | 64 |
| Tube | 100% | 6.19±0.42 | 0 | 15.24 | 142465 | 10.53 | 64 |

## Change vs Informed RRT*

| Scenario | Planner | Δcost | Δtime | Δstate checks |
|---|---|---|---|---|
| sparse | RRT-Connect | +6.7% | -100% | -100% |
| sparse | RRT* | +2.0% | -39% | -46% |
| sparse | WarmStart | -0.8% | -42% | -46% |
| sparse | Tube | -25.5% | +356% | +226% |
| cluttered | RRT-Connect | +26.9% | -92% | -89% |
| cluttered | RRT* | -0.6% | -37% | -3% |
| cluttered | WarmStart | +19.8% | -15% | +30% |
| cluttered | Tube | -25.7% | +348% | +533% |
| wall | RRT-Connect | +6.3% | -98% | -98% |
| wall | RRT* | +0.3% | -17% | -17% |
| wall | WarmStart | -6.2% | -14% | -13% |
| wall | Tube | -37.5% | +350% | +149% |

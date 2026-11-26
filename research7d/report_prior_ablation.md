# 先验内容消融：内容重要，还是只要可行就行？

_900 runs = 6 scenarios x 5 variants x 30 seeds_

`prior ratio` = prior path cost / final (shortened) path cost. >1 means the prior was worse than the result.


## Pooled

| Variant | Success | Cost (short) | prior ratio (median) | Plan time (s) |
|---|---|---|---|---|
| Informed RRT* | 37% | 6.19±1.45 | nan | 3.47 |
| tube / own prior | 84% | 6.13±1.63 | 1.86 | 4.44 |
| tube / other prior | 84% | 6.13±1.63 | 1.86 | 4.39 |
| tube / weak prior | 84% | 6.13±1.64 | 1.80 | 4.44 |
| tube / straight line | 84% | 6.13±1.63 | 1.86 | 4.57 |

## Per family

| Family | Variant | Success | Cost (short) | prior ratio |
|---|---|---|---|---|
| cluttered | Informed RRT* | 12% | 8.64 | nan |
| cluttered | tube / own prior | 53% | 6.70 | 1.66 |
| cluttered | tube / other prior | 53% | 6.70 | 1.66 |
| cluttered | tube / weak prior | 53% | 6.71 | 1.62 |
| cluttered | tube / straight line | 53% | 6.70 | 1.66 |
| sparse | Informed RRT* | 77% | 5.72 | nan |
| sparse | tube / own prior | 100% | 4.91 | 1.60 |
| sparse | tube / other prior | 100% | 4.91 | 1.60 |
| sparse | tube / weak prior | 100% | 4.89 | 1.54 |
| sparse | tube / straight line | 100% | 4.91 | 1.60 |
| wall | Informed RRT* | 22% | 6.52 | nan |
| wall | tube / own prior | 100% | 7.05 | 2.25 |
| wall | tube / other prior | 100% | 7.05 | 2.25 |
| wall | tube / weak prior | 100% | 7.05 | 2.25 |
| wall | tube / straight line | 100% | 7.05 | 2.25 |

## Versus tube/own prior

| Variant | Δ success | McNemar p | Δ cost | Wilcoxon p (n pairs) |
|---|---|---|---|---|
| Informed RRT* | -48pp | 0.000 | +1.0% | 0.000 (66) |
| tube / other prior | +0pp | 1.000 | +0.0% | 0.745 (150) |
| tube / weak prior | +0pp | 1.000 | -0.1% | 0.753 (152) |
| tube / straight line | +0pp | 1.000 | +0.0% | 1.000 (152) |

## Quality transfer: does the prior's *quality* matter?

n = 152 successful warm-start runs.  prior cost: 12.28 ± 5.03 [4.65, 27.04]

- Pearson(prior, final) = **+0.719** (p=1.98e-25)
- Spearman = **+0.806** (p=4.76e-36)
- linear fit: final ≈ 0.233 × prior + 3.27 → **only 23% of a prior's excess cost survives refinement**

| prior quartile | n | prior cost | final cost |
|---|---|---|---|
| best 25% | 38 | 6.48 | 4.84 |
| 2nd | 38 | 9.69 | 5.61 |
| 3rd | 38 | 13.67 | 6.53 |
| worst 25% | 38 | 19.26 | 7.55 |

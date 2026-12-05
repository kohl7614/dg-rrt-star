# What Does a Learned Prior Actually Buy?

## An Empirical Decomposition of Learning-Guided Sampling-Based Planning

**Yuxiang Yang**  
Guangdong University of Finance and Economics · xiaoda614@qq.com · [github.com/kohl7614](https://github.com/kohl7614)  

*Workshop version. Table numbers follow the full version; the omitted tables, per-scene breakdowns and reproduction commands are in the public repository.*

---

### Abstract

A learning-guided planner inserts a prior -- a heatmap, a demonstration, a path from
another planner -- into an RRT\*-style planner and reports large speed-ups. Such a pipeline
contains three components that can each produce a speed-up alone: the prior, the refinement
that follows it, and the extra compute behind every restart. We inject priors exogenously
into an unmodified RRT\* and hold the other two fixed, which separates them. The result is
that **the gain usually credited to the prior belongs to the refinement**: giving the strong
classical baseline's own path the same refinement reaches 5.67 rad against the prior
pipeline's 6.01 (p < 0.0001). Both arms are prior-plus-refinement; the difference is the seed. What remains attributable to the prior is
time to the first solution, not cost and not reliability over a five-restart RRT-Connect. The
prior earns its place only when it carries information the planner cannot obtain by
restarting itself: a prior built by the planner recovers nothing, a prior trained on other
scenes recovers 22 percentage points on mid-difficulty queries (BH-adjusted p = 0.035).

**Keywords**: sampling-based planning; RRT\*; learning-guided sampling; empirical
evaluation; reproducibility

---

## 1 Introduction

RRT\* and its variants dominate continuous-space path planning, but uniform sampling is
inefficient in narrow corridors. Informed RRT\* restricts sampling to an admissible ellipsoid
once a solution exists [4], and a recent line of work learns the sampling distribution
instead: neural networks predict a path heatmap from the obstacle map [6, 7, 8, 9, 10].
These papers report consistent speed-ups -- fewer iterations to the first solution, and
sometimes a modestly shorter path.

A pipeline that reports such a speed-up contains at least three components, each of which can
produce it alone. The **prior** changes where samples land. The **refinement** that almost
always follows -- a tube around the prior, a shrinking ellipsoid, thousands of iterations of
RRT\* -- improves any feasible path it is given. And the **restarts**, or simply the larger
budget, buy iterations that a single run never had. Most reports vary all three at once, so
the number in the abstract cannot be assigned to any of them.

This paper separates them. We treat the prior as an *exogenous, injectable input* into an
otherwise unmodified RRT\*, which lets us build priors no model can produce -- a Gaussian
corridor around the optimal path, a path from a different query, a random field -- and measure
what each is worth once refinement and budget are fixed. The same framework runs at two
levels: 2D grids with public MovingAI mazes, and a 7-DOF KUKA iiwa in PyBullet with
self-collision enabled.

The claim is not that priors do nothing. It is narrower and, we think, more useful: **the
component that earns the reported gain is usually the refinement, and a prior earns its place
only when it carries information the planner cannot obtain by restarting itself.**

## 2 Related Work

RRT\* adds asymptotic optimality through parent selection and rewiring [2]; RRT-Connect trades
optimality for very fast first solutions via bidirectional greedy growth [3]. Informed RRT\*
focuses sampling on the ellipsoid that can still improve the incumbent [4]. BIT\* organises
sampling-based planning as heuristic search over an implicit random geometric graph [5].

Learning-guided variants replace the sampling distribution with a learned one: a conditional
VAE over demonstrations [6], a U-Net heatmap [7], point-cloud conditioning [8], self-imitation
[9], and attention over the spatial prior [10]. Related reuse frameworks -- Lightning,
experience graphs [13, 14], BIT\*-style informants [12] -- also exploit prior solutions, and
are the closest work; we do not compare against them empirically, which we flag as a
limitation.

## 3 Method

**Injected priors.** We reuse the repository's unmodified `RRTStarBase` and re-implement only
the guided sampling layer, faithful to the reference implementation: a cache of 200 points
drawn in probability order, collision rejection, and an optional Informed-ellipse filter after
the first solution. A "prior" in this paper is therefore an arbitrary heatmap, not a model.

**Two levels.** In 2D we use 100x100 grids, three map families, and eight 100x100 crops of the
public MovingAI `maze512-8-*` set [11], pre-screened for solvability. In 7-DOF we use a KUKA
iiwa in PyBullet with `URDF_USE_SELF_COLLISION`, obstacles inflated by 0.03 m, collision
checks at 0.10 rad resolution, and six scenes (sparse, cluttered, wall).

**Arms.** A cheap prior from RRT-Connect; the same prior consumed as a sampling distribution
or as an initial solution; the strong classical baseline (five RRT-Connect restarts plus
shortcutting); and refinement, which is RRT\* seeded with a path and confined to a shrinking
tube around it.

**Statistics.** Paired seeds on (scenario, seed); Wilcoxon signed-rank; exact McNemar for
success; paired percentile bootstrap (10 000 resamples) for intervals; Benjamini-Hochberg
within each test family and Holm for the primary family, over every test in the paper (22
tests); TOST against a 5% smallest-effect-of-interest where the claim is "no difference". All
tables and figures are regenerated from per-run records by script.

## 4 Results

**4.1 Setting and the ceiling (Tables 9, 1).** On eight public MovingAI mazes (400 runs),
first-solution iterations fall by 58.4% (oracle) and 60.4% (geodesic corridor), p < 0.001,
while final cost changes by +0.4% and +0.1%. A random prior changes iterations by +1.7%
(p = 0.87), so the gain comes from the prior's information rather than from the sampling
mechanism. With an oracle prior -- a Gaussian corridor around the A\*-optimal path, not the
optimal path itself, so the bound is conservative -- on 2D maps iterations fall by at most 30%
while final cost falls 3%. **The ceiling on 2D is large in iterations and small in cost.**

**4.2 Refinement equalises; what remains is seed quality (Tables 2, 4, 6, 12, 21).**
Multi-restart RRT-Connect plus shortcutting reaches 6.28 rad; the prior-plus-refinement
pipeline reaches 6.13 rad. Measured single-process these take 0.39 s and 2.74 s -- 7x the
time for 3.3% of cost -- and that 3.3% does not survive family-wise correction (adjusted
BH-adjusted p = 0.0505).

A scene-clustered bootstrap -- six scenes are what varies, not 180 seeds -- widens that interval
to [-0.41, +0.01] rad, so the prior's advantage over the classical baseline no longer excludes zero
(four of five scenes agree, sign test p = 0.375). The 3.3% was a pooled-sample artefact.

The decisive control is to give the strong baseline's **own path** the same refinement. Taking
the best of its five restarts and running exactly the tube refinement used above yields
**5.67 rad**, a further 5.7% better than the prior pipeline (paired n = 150, 95% CI
[-0.49, -0.20], p < 0.0001).

This does not show that refinement is all that matters. Both arms run the same pipeline -- RRT\*
seeded with a path inside a tube -- so the difference is **seed quality under fixed refinement**,
not prior versus no prior; the control arm's seed is a path, and a path is what our priors are. The
cheap prior is a worse seed than the best of five classical restarts, and refinement does not erase
that gap. Refining the classical path beats refining a prior by a margin
larger than the prior's entire advantage over the unrefined baseline.

| arm | cost (rad) | refinement (s) |
|---|---|---|
| classical_heavy (5 restarts + shortcut) | 6.21 | -- |
| prior + tube refinement | 6.01 | -- |
| **refined classical path** | **5.67** | 4.95 |

The grid that settles this runs three seed sources against {no refinement, tube refinement},
60 cells, with every arm given **5 s of wall clock from before the seed exists**, so an expensive
seed leaves less time to refine:

| seed source | no refinement | + tube | success |
|---|---|---|---|
| classical (5 restarts) | 6.10 | **5.64** | 83% |
| cheap prior | 6.84 | 6.27 | 85% |
| offline (20 restarts) | 7.53 | 7.37 | 100% |

Refinement helps every source (paired -7.5%, -8.4%, -2.1%; all p <= 0.048), so it is an equaliser
rather than a property of our injection framework. Seed quality still matters: at equal time the
classical seed beats the cheap prior by 7.6% (p = 0.012). And the expensive prior buys
**reliability, not cost** -- 20 restarts reach 100% success against 83%, while on jointly successful
runs its cost is indistinguishable from the classical seed (-1.3%, p = 0.25). Reliability scales with
the number of attempts; cost does not. The offline arm is still same-source, so it asks whether a
better same-source prior pays for its construction time, not whether a cross-scene one would.

The few percent this section has been attributing to the prior is attributable to the
**refinement**, and the strong baseline can claim it too. A prior only decides which path the
refinement starts from; starting from a worse path ends worse.

**4.3 Reliability, and which baseline it is measured against (Table 3).** With self-collision
enabled only 30-57% of random configurations are valid. Against **RRT\*** the prior raises
success from 12% to 53% (cluttered), 22% to 100% (wall) and 77% to 100% (sparse). That
comparator matters: a five-restart RRT-Connect succeeds on five of six scenes (cluttered-b reaches
3%, the prior arm 7%), so **against the strongest classical pipeline the pooled reliability gain is
zero**. RRT\* fails here
not because the prior is informative but because RRT\* spends its budget growing one tree and
cannot retry.

**4.4 Where the prior's information comes from (Tables 19, 20, Figures 6, 7).** If the
decomposition above is right, what a prior is worth should depend on whether it carries
anything the planner cannot generate itself. We test both directions.

*Same-source.* Sampling 30 random queries at each of two densities, with a prior acquired by
the same planner but with an independent seed, the prior pipeline is 90% against 90% at 18
obstacles and 40% against 37% at 24; on the queries where five restarts fail it recovers one
query in nineteen. With 30 queries per density that is not distinguishable from zero. A
different seed gives a different path, not a better-informed one.

*Cross-scene.* In 2D we have a prior trained on 40 other maps, used as the sampling
distribution of a guided RRT\*. Both arms get five restarts, the same per-run budget and the
identical query; only the sampling distribution differs.

![Figure 7](figures/fig7_prior_restart.png)

**Learned prior against restarting, at equal budget.** (a) Success for uniform and learned
sampling on three map families at three budgets. (b) The difference: positive wherever the
uniform planner is mid-difficulty, negative where it is already easy.

| budget | map | uniform | learned | delta | discordant | p | p (BH) |
|---|---|---|---|---|---|---|---|
| 300 | maze | 50% | 68% | +18 pp | 7/0 | 0.016 | 0.070 |
| 500 | maze | 62% | 85% | +22 pp | 9/0 | 0.004 | **0.035** |
| 500 | narrow passage | 100% | 98% | -3 pp | 0/1 | 1.000 | 1.000 |
| 500 | extreme narrow | 60% | 62% | +3 pp | 4/3 | 1.000 | 1.000 |

On the mid-difficulty map the learned prior converts failures into successes: 62% to 85%, all
nine discordant pairs favouring the prior, and it is the only success-metric result here that
survives family-wise correction. Where the uniform planner is already easy the prior is
neutral or slightly harmful; where the problem is nearly impossible it does nothing.

## 5 Discussion: Information, Not Priors

A learning-guided pipeline is prior + refinement + budget, and on our evidence the refinement is the
equaliser while the seed is what survives it. Refining the strong baseline's own path gives 5.67 rad against the
prior pipeline's 6.01; the prior's contribution to final cost is indistinguishable from noise
once refinement is held fixed; and spending the same compute on restarts instead of on a prior
is a wash. The one thing the prior reliably changes is how fast a solution appears.

What it is worth beyond that depends on where its information comes from. A prior produced by
the planner cannot exceed that planner; a prior trained on other scenes recovers 22 percentage
points on the map where restarts struggle. The dependency is mechanistic: the prior has to
contain something the planner cannot generate by sampling harder.

This reframes the design question. "Which prior is better" is the wrong question if the priors
under comparison come from the same planner; the question is **which information source the
pipeline is allowed to use** -- demonstrations, other scenes, a simulator, an offline planner
with a much larger budget. It also explains why route identity dominates prior accuracy in our
full ablation: what matters is which route the prior proposes, not how precisely it traces it.

Two methodological consequences. Seeding a feasible path guarantees success at iteration zero,
so a 100% success rate from a seeded prior is a mechanism rather than a finding. And "no
difference" needs an equivalence test rather than a non-significant one: of four cost metrics,
only duration can be shown equivalent at a 5% margin.

## 6 Limitations

The 7-DOF scenes are hand-built: public 7-DOF benchmarks need ROS/MoveIt2, `pip download ompl`
finds no distribution here, and neither conda nor ros2 is installed. Six scenes support
statements about these scenes; we infer on the scene as the unit (§4.2). Most experiments inject priors rather
than run a published method; the exceptions are a reduced-scale reproduction of Neural RRT\*
(authors' code) and a reimplementation of SIL-RRT\*, neither of which we claim is faithful.
BIT\* is our own implementation, with edges capped at 1.5 rad rather than the theoretical
radius. Cost is averaged over successes, and four geometric metrics cannot see execution-level
costs.

## 7 Conclusion

Refinement is the equaliser: under the same tube refinement a better seed still wins, and the
strong classical baseline's own path reaches 5.67 rad against the cheap prior's 6.01. What the prior contributes on its own is time to the first solution,
and -- only when it carries information from outside the query -- some of the successes that
restarting cannot recover. Report the ablation that separates prior, refinement and budget, and
state where the prior's information comes from.

## References

[1] S. M. LaValle, "Rapidly-exploring random trees: A new tool for path planning," TR 98-11, Iowa State University, 1998.

[2] S. Karaman and E. Frazzoli, "Sampling-based algorithms for optimal motion planning," *Int. J. Robotics Research*, 30(7):846-894, 2011.

[3] J. J. Kuffner and S. M. LaValle, "RRT-Connect: An efficient approach to single-query path planning," in *Proc. IEEE ICRA*, 2000, pp. 995-1001.

[4] J. D. Gammell, S. S. Srinivasa, and T. D. Barfoot, "Informed RRT*: Optimal sampling-based path planning focused via direct sampling of an admissible ellipsoidal heuristic," in *Proc. IEEE/RSJ IROS*, 2014, pp. 2997-3004.

[5] J. D. Gammell, S. S. Srinivasa, and T. D. Barfoot, "Batch Informed Trees (BIT*): Sampling-based optimal planning via the heuristically guided search of implicit random geometric graphs," in *Proc. IEEE ICRA*, 2015, pp. 3067-3074.

[6] B. Ichter, J. Harrison, and M. Pavone, "Learning sampling distributions for robot motion planning," in *Proc. IEEE ICRA*, 2018, pp. 7087-7094.

[7] J. Wang, W. Chi, C. Li, C. Wang, and M. Q.-H. Meng, "Neural RRT*: Learning-based optimal path planning," *IEEE Trans. Automation Science and Engineering*, 17(4):1748-1758, 2020.

[8] Z. Huang et al., "Neural Informed RRT*: Learning-based path planning with point cloud state representations under admissible ellipsoidal constraints," in *Proc. IEEE ICRA*, 2024, pp. 8742-8748.

[9] X. Dang and S. Edelkamp, "SIL-RRT*: Learning sampling distribution through self imitation learning," arXiv:2411.17293, 2024.

[10] A. Loulou and M. Ünel, "Hybrid attention-guided RRT*: Learning spatial sampling priors for accelerated path planning," *Robotics and Autonomous Systems*, 198:105338, 2026.

[11] N. R. Sturtevant, "Benchmarks for grid-based pathfinding," *IEEE Trans. Computational Intelligence and AI in Games*, 4(2):144-148, 2012.

[12] M. P. Strub and J. D. Gammell, "Adaptively Informed Trees (AIT*): Fast asymptotically optimal path planning through adaptive heuristics," in *Proc. IEEE ICRA*, 2020, pp. 3191-3198.

[13] D. Berenson, P. Abbeel, and K. Goldberg, "A robot path planning framework that learns from experience," in *Proc. IEEE ICRA*, 2012, pp. 3671-3678.

[14] D. Coleman, I. A. Şucan, M. Moll, K. Okada, and N. Correll, "Experience-based planning with sparse roadmap spanners," in *Proc. IEEE ICRA*, 2015, pp. 900-905.

[15] C. M. Dellin and S. S. Srinivasa, "A unifying formalism for shortest path problems with expensive edge evaluations via lazy best-first search over paths with edge selectors," in *Proc. ICAPS*, 2016; arXiv:1603.03490.

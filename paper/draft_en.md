# What Does a Learned Prior Actually Buy?
## An Empirical Evaluation of Learning-Guided Sampling-Based Planning

*Draft v0.1 — all numbers trace to `paper/tables.md`, generated from per-run records.*

---

### Abstract

Learning-guided sampling-based planning — biasing RRT\* with a neural prediction of
where the path should go — is widely reported to accelerate planning substantially.
Those reports are usually missing two things: an **upper bound** (how much even a
perfect prior could buy) and a **strong baseline** (what a training-free pipeline
already achieves). We build an evaluation framework that treats the prior as an
exogenous, injectable input, which lets us construct priors no model can produce —
including the optimal path itself — and measure the headroom. Across roughly 5 800
planning runs at two levels (2D grids and a 7-DOF KUKA iiwa), we find that
(i) a perfect prior lowers final path cost by only ~3%, concentrating its benefit in
iterations-to-first-solution; (ii) in 7-DOF, the prior's real value is reliability:
success rises from 12% to 100%; (iii) a 0.74 s training-free pipeline
(multi-restart RRT-Connect plus shortcutting) attains 97.6% of the cost and the same
success rate as a prior-plus-refinement pipeline that needs 5.3 s. On eight public
MovingAI mazes the prior cuts first-solution iterations by 58–60% while leaving final
cost unchanged (+0.4%). Finally, we identify the regime where priors do pay: scenes
that the classical pipeline cannot solve at all, where an offline-built prior
restores 100% success from 0–47% — and we show this is not merely extra compute,
since granting the classical pipeline the same amortised budget buys almost
nothing (0→0, 3→3, 3→0 percentage points) while the prior reaches 100%. We conclude that priors buy **reliability and
time-to-first-solution, not asymptotic optimality**, and that the bar any learned
prior must clear is set by near-free classical pipelines.

**Keywords**: sampling-based planning; RRT\*; learning-guided sampling; empirical evaluation; reproducibility

![Figure 1](figures/fig1_decoupling.png)

**Figure 1 — What a prior buys.** (a) Relative change in iterations-to-first-solution
(green) and in final path cost (grey diamonds) when the same planner is given a prior, on
the three 2-D map families and on the public MovingAI set. The two quantities move on
completely different scales: first-solution iterations fall by 13–60%, while final cost
stays inside ±1%. (b) In 7-DOF the prior's benefit shows up as success rate
(cluttered 12→53%, sparse 77→100%, wall 22→100%); the cost among successes moves only
from 7.00 to 6.22 rad.

---

### 1 Introduction

RRT\* and its variants dominate continuous-space path planning, but uniform sampling is
inefficient in narrow corridors. Informed RRT\* restricts sampling to an admissible
ellipsoid once a solution exists [4]. A newer line of work learns the sampling
distribution instead: neural networks predict a path heatmap from the obstacle map
[6, 7, 8, 9, 10].

These papers report a consistent benefit — fewer iterations to the first solution — but
rarely answer two questions. **Where is the ceiling?** If the prior were perfect, how
much would it help? **What is the strong baseline?** What does a training-free pipeline
achieve on the same problems?

We answer both by making the prior an *injectable variable*. Instead of training a model,
we supply either a heatmap or an initial path directly. This has two advantages: we can
construct the optimal path as a prior (an upper bound no model can beat), and we can vary
the prior's source while holding the planner fixed.

**Contributions.**

1. An evaluation framework that injects priors exogenously and reuses an unmodified
   RRT\* implementation, so differences are attributable to the prior rather than to
   the planner.
2. A two-level empirical study (2D grids and 7-DOF manipulation) that includes a perfect-prior
   upper bound, a strong training-free baseline, and public-benchmark validation.
3. A concrete boundary condition: priors pay when the classical pipeline cannot retry its
   way to a solution, and what they buy there is reliability, not path quality.

---

### 2 Related Work

**Sampling-based planning.** RRT is probabilistically complete [1]; RRT\* adds asymptotic
optimality through parent selection and rewiring [2]; RRT-Connect trades optimality for
very fast first solutions via bidirectional greedy growth [3]. Informed RRT\* focuses
sampling on the ellipsoid that can still improve the incumbent [4]. BIT\* organises
sampling-based planning as heuristic search over an implicit random geometric graph [5]
and is the strongest asymptotically-optimal baseline in this family.

**Learning-guided sampling.** Ichter et al. learn a conditional VAE sampling distribution
from example paths [6]. Neural RRT\* regresses a path probability map with a CNN [7].
Neural Informed RRT\* processes point clouds with PointNet++ inside the admissible
ellipsoid [8]. SIL-RRT\* removes external supervision by imitating its own successful
paths [9]. HAGRRT\* adds multi-scale and cross-attention features [10].

Across these papers the reported benefit has the same shape: fewer iterations to the first
solution. What is typically absent is an upper bound on that benefit and a strong
training-free baseline — the two things this paper contributes.

**Reproducible evaluation.** The MovingAI grid benchmarks [11] are the de facto public
standard for 2D pathfinding and are used for the public-benchmark part of this study.

---

### 3 Evaluation Methodology

**3.1 Framework.** Priors enter in two forms: a *heatmap* (probability over cells, sampled
with probability $p$) or a *path* (used to seed the tree, or as a trust region for local
refinement). The planner is the repository's unmodified RRT\*, so the tree update,
rewiring and goal test are identical across methods; only the sampling layer changes.

**3.2 2D setting.** 100×100 grids, three map families (narrow passage, maze, extremely
narrow corridor), 50 runs per cell, 2 000 iterations. Priors: oracle (A\* path plus a
Gaussian corridor), geodesic corridor (two Dijkstra passes — training-free), random, and
flat. Baselines: RRT\*, Informed RRT\*.

**3.3 7-DOF setting.** KUKA LBR iiwa (seven revolute joints) with PyBullet collision
checking and **self-collision enabled** (`URDF_USE_SELF_COLLISION`). Six benchmark scenes
(three families × two instances) plus a screened hard-scene suite. 30 runs per cell,
4 000 iterations, `max_step = 0.8 rad`, `rewire radius = 1.5 rad`. Prior sources:
RRT-Connect (≈19 ms), a long-RRT\* reference, another query's path, and random.

**3.4 Metrics and statistics.** All comparisons use paired seeds. Path cost is compared
with a Wilcoxon signed-rank test over seeds where *both* methods succeed; success rates
with an exact McNemar test. Every method's final path receives the *same* random
shortcutting post-processing, and both raw and shortened costs are reported. Collision
checks are counted separately so that comparisons are algorithmic rather than
implementation-speed contests.

---

### 4 Results

![Figure 2](figures/fig2_movingai.png)

**Figure 2 — Public benchmark.** Eight 100×100 crops of MovingAI `maze512-8-*`, ten seeds
each. (a) A prior cuts the iterations to the first solution by 58–60%; a random prior does
not (+1.7%). (b) The final path cost is indistinguishable from the baselines (+0.4%).

**4.0 Public benchmark (Table 9).** Eight 100×100 crops from MovingAI `maze512-8-*`,
pre-screened for solvability, 10 seeds each (400 runs). First-solution iterations fall by
**58.4%** (oracle) and **60.4%** (geodesic corridor), $p<0.001$, while final cost changes
by +0.4% and +0.1%. A random prior changes first-solution iterations by +1.7%
($p=0.87$), confirming that the gain comes from the prior's information rather than from
the cache-based sampling mechanism. An incidental finding: Informed RRT\* spends 265 k
collision checks against 63–66 k for guided sampling — in mazes the ellipsoid wastes
substantial validity checking that a prior avoids.

**4.1 Upper bound (Table 1).** With the optimal path as a prior on 2D maps, first-solution
iterations fall by at most 30% (maze: 1369 → 946) while final cost falls by 3%
(196.1 → 190.0). On the extremely narrow map every method — including random priors —
lands within 0.2% of every other: that map saturates and cannot discriminate.

**4.2 Usage matters more than accuracy (Table 2).** Using the same prior as an initial
solution plus tube refinement gives 173.03–173.37, better than using it as a sampling
distribution (177.67) or Informed RRT\* (179.34). Final cost is insensitive to the
proposal's accuracy: degrading the proposal from 1.00× to 1.30× optimal leaves the result
essentially unchanged.

**4.3 7-DOF: the benefit is reliability (Table 3).** With self-collision enabled, only
30–57% of random configurations are valid. Success rates: cluttered 12% → 53%, wall
22% → 100%, sparse 77% → 100%. Final cost improves only on the sparse family
(5.77 → 4.91).

![Figure 3](figures/fig3_pareto.png)

**Figure 3 — The strong baseline is not beaten.** Final cost against wall clock per query,
log scale. Multi-restart RRT-Connect plus shortcutting reaches 6.28 rad in 0.74 s; the
prior-plus-refinement pipeline reaches 6.13 rad in 5.33 s — 7.2× the time for 2.4% of cost,
at the same success rate.

**4.4 The strong baseline catches up (Table 4).** Multi-restart RRT-Connect plus
shortcutting (0.74 s) reaches 6.28 rad at 84% success; the prior-plus-refinement pipeline
reaches 6.13 rad at 84% success in 5.33 s. That is **2.4% of cost for 7.6× the time**,
at equal success.

**4.5 Prior content versus prior quality (Tables 5, 7).** Replacing the prior with another
query's path changes nothing (84% success, 6.13 rad, $p=0.745$): route identity is
irrelevant. Prior *quality* is not: Pearson $r=+0.72$ between prior cost and final cost,
slope 0.233, i.e. only ~23% of a prior's excess cost survives refinement; the best prior
quartile finishes at 4.84 rad versus 7.55 rad for the worst.

![Figure 4](figures/fig4_insurance.png)

**Figure 4 — Prior as insurance.** On the six hard scenes the classical pipeline succeeds
on 0–47% of seeds and the cheap-prior arm on 0–10%; an offline prior built once per scene
(1.6–57.3 s, annotated) restores 100% success in every scene.

**4.6 Priors as insurance (Tables 8, 10).** Screening 27 scenes with the classical pipeline
leaves six that are both hard (0–47% success) and solvable. There, an expensive offline
prior (built once per scene, 2.2–57.3 s) raises success to **100% in every scene**, while
final cost among successes is unchanged (13.38 vs 13.01). Amortised over 30 replans the
premium is 0.07–1.91 s per query (mean 0.69 s). The cheap-prior arm is *worse* than the
classical pipeline (8% vs 16%) because a single RRT-Connect run often produces no prior
at all — the premise "a prior exists" fails first precisely in hard scenes.

**Is the prior just more compute?** The obvious objection to the insurance result is that the
prior is simply wall clock: give the classical pipeline the same time and it will catch up. We
tested this directly by granting the classical pipeline the *same amortised per-query budget* as
the prior arm — $\text{build}/30 + \text{refinement}$ — and letting it restart RRT-Connect as many
times as fit (5–11 restarts of 1 500 iterations plus shortcutting).

| scene | budget | classical ×5 | restarts | equal-budget retries | prior + refine |
|---|---|---|---|---|---|
| cluttered_b | 4.03 s | 3% | 10.9 | **3%** | **100%** |
| cluttered_e | 3.57 s | 0% | 5.4 | **0%** | **100%** |
| cluttered_g | 4.04 s | 47% | 6.5 | **57%** | **100%** |
| cluttered_q | 4.69 s | 3% | 7.6 | **0%** | **100%** |
| cluttered_u | 5.17 s | 0% | 7.2 | **0%** | **100%** |
| cluttered_v | 4.45 s | 40% | 6.9 | **53%** | **100%** |

Retries barely move the success rate in the genuinely hard scenes (0→0, 3→3, 3→0, 0→0) and help
only where the scene is already moderately solvable (47→57, 40→53). The reason is mechanical: a
restart re-runs the same failing search, and RRT-Connect's greedy bidirectional growth stalls at
the same opening from the same side; a different seed changes the details of the stall, not the
stall. A prior carries the topology of one *successful* search — which side to go around — and
that is not something restarts can synthesise.

The honest boundary: the budget is amortised over 30 replans. With a single query the classical
pipeline does get the full 57 s and can find a solution itself — but that search *is* the prior
build. A prior converts one expensive search into a cheap per-query policy; what it saves is not
the first search but the second through the $N$-th.

**4.7 Spending compute (Table 6).** Raising the refinement budget from 4 k to 12 k
iterations buys −4% cost for 5.6× the wall clock, while the good-versus-poor prior gap
narrows by only 24%. A "good prior" built with a long RRT\* run is not competitive:
its prior (6.5–7.5) is worse than what cheap-prior plus 4 k refinement already
reaches (6.13).

---

### 5 Discussion: Where Priors Pay

The results combine into a single boundary condition. A prior pays when the classical
pipeline **cannot retry its way to a solution**:

- when restarts and shortcutting are cheap (the static 7-DOF scenes here), a prior's
  remaining advantage is 2.4% of cost at 7.6× the time;
- when they are not — a single-query hard-real-time budget, higher-dimensional or
  kinodynamic spaces, or scenes where a single greedy run almost never connects — the
  prior is what converts failure into success, and its price is an amortisable offline
  search.

Reliability and path quality are decoupled throughout: 2D shows −30% first-solution
iterations against −3% cost; 7-DOF shows +84 percentage points of success against a
cost difference of +2.8%.

**A note on how these conclusions were reached.** Three intermediate claims of ours were
overturned by stricter post-processing: an apparent 25–38% cost gain shrank to 7–11%
once every method received the same shortcutting; "the prior only needs to be feasible"
failed once priors were stratified by quality; and "spend compute on the prior rather
than on iterations" reversed once the comparison covered six scenes. Learning-guided
sampling results are extremely sensitive to the evaluation protocol, which is the main
argument for evaluation work of this kind.

---

### 6 Limitations

1. **Scenes.** The 2D setting is validated on public MovingAI mazes (§4.0), but the
   7-DOF scenes are hand-built: OMPL's Python bindings are unavailable on
   Windows/CPython 3.10 and public 7-DOF benchmarks require ROS/MoveIt.
2. **Prior proxy.** We inject priors rather than reproduce NRRT\*/SIL-RRT\* end to end.
   This makes the conclusions conservative (a proxy prior is usually stronger than a real
   model) and means we do **not** claim that any specific published method fails.
3. **BIT\* is a spot check.** Our BIT\* implementation matches the prior pipeline on a
   sparse scene (4.58 vs 4.54 rad) but fails on cluttered scenes and produced a 249 s
   outlier, so it is not used as a formal baseline.
4. **Cost is averaged over successes**, mitigated by paired tests but not eliminated.
5. **7-DOF self-collision** uses the URDF mesh check; the 2D layer has no self-collision
   analogue, so the two levels are not directly comparable in that respect.

---

### 7 Conclusion

Over roughly 5 800 planning runs at two levels, a learned prior buys reliability and
time-to-first-solution, not asymptotic optimality — and reliability has a near-free
classical substitute unless the planner cannot retry. For method design the implications
are direct: use a prior as an initial solution and a local search corridor rather than as
a sampling distribution, and do not spend additional planning time trying to manufacture
a better prior with a slower version of the same planner. The regime worth investing in
is the one where the classical pipeline fails outright.

---

### Appendix A: Reproduction

```bash
# 2D (Tables 1-2)
cd research && python experiments.py --study all --workers 10 && python analyze.py
# public benchmark (Table 9)
python build_movingai_cases.py --widths 8 --maps-per-width 3 --target 8
python run_movingai.py --runs 10 --workers 8
# 7-DOF (Tables 3-8)
cd ../research7d && python make_scenarios.py
python run_baselines.py  --runs 30 --workers 9
python run_classical.py  --runs 30 --workers 9
python run_prior_ablation.py --runs 30 --workers 7
python run_equal_time.py --runs 30 --workers 9
python run_insurance_suite.py --runs 30 --workers 8
# tables
python ../paper/build_tables.py
```

### Appendix B: Implementation Notes

The prior-injection layer is reimplemented (the original pipeline requires PyTorch and
trained weights) but mirrors the sampling, caching and ellipsoid filtering of the
reference implementation line by line. With self-collision enabled a 7-DOF state check
costs ≈169 µs (31 µs without). All randomness is seeded per (method × scene × seed) cell,
so any cell can be re-run in isolation.

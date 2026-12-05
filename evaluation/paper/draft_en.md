# What Does a Learned Prior Actually Buy?

## An Empirical Decomposition of Learning-Guided Sampling-Based Planning

**Yuxiang Yang**  
Guangdong University of Finance and Economics · xiaoda614@qq.com · [github.com/kohl7614](https://github.com/kohl7614)  

*Draft v0.2 — all numbers trace to `evaluation/paper/tables.md`, generated from per-run records.*

---

### Abstract

Learning-guided sampling-based planning inserts a prior -- a heatmap, a
demonstration, a path from another planner -- into an RRT\*-style planner, and
reports large speed-ups. Such a pipeline contains at least three components that
can each produce a speed-up on their own: the prior, the refinement that follows
it, and the extra compute that every restart buys. Attribution therefore requires
an ablation that most reports omit.

We inject priors exogenously into an unmodified RRT\*, which lets us construct
priors no model could produce, including an oracle bound, and hold every other
component fixed. Across roughly 5 800 runs at two levels (2D grids and a 7-DOF
KUKA iiwa) we find that **the gain usually credited to the prior belongs to the
refinement**: giving the strong classical baseline's own path the same refinement
reaches 5.67 rad against the prior pipeline's 6.01 (p < 0.0001) -- and both arms are the same
pipeline, so what the control isolates is the quality of the *seed*, not the refinement.

What remains attributable to the prior is narrower than reported. It does not
buy optimality (+0.4% cost on eight public MovingAI mazes, against a 58-60% cut
in iterations to first solution), it does not buy reliability over a five-restart
RRT-Connect (100% against 100%), and a prior built by the planner itself cannot
exceed that planner. It does buy one thing: on queries where five restarts fail,
a prior trained on *other* scenes recovers 22 percentage points of success
(BH-adjusted p = 0.035) -- the only success-metric result here that survives
family-wise correction.

The practical rule is therefore about information, not about priors: **a prior is
worth its cost only when it carries something the planner cannot obtain by
restarting itself.**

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


---

## 1 Introduction

RRT\* and its variants dominate continuous-space path planning, but uniform sampling is
inefficient in narrow corridors. Informed RRT\* restricts sampling to an admissible ellipsoid once
a solution exists [4], and a recent line of work learns the sampling distribution instead: neural
networks predict a path heatmap from the obstacle map [6, 7, 8, 9, 10]. These papers report
consistent speed-ups: fewer iterations to the first solution, and sometimes a modestly shorter path.

A pipeline that reports such a speed-up contains at least three components, each of which can
produce it alone. The **prior** changes where samples land. The **refinement** that almost always
follows -- a tube around the prior, a shrinking ellipsoid, thousands of iterations of RRT\* --
improves any feasible path it is given. And the **restarts**, or simply the larger budget, buy
iterations that a single run never had. Most reports vary all three at once, so the number that
ends up in the abstract cannot be assigned to any of them.

This paper separates them. We treat the prior as an *exogenous, injectable input* into an otherwise
unmodified RRT\*, which lets us build priors no model can produce -- a Gaussian corridor around the
optimal path, a path from a different query, a random field -- and measure what each is worth once
refinement and budget are held fixed. The same framework runs at two levels: 2D grids with public
MovingAI mazes, and a 7-DOF KUKA iiwa in PyBullet with self-collision enabled.

We are not claiming that priors do nothing; the field is not wrong that they help. The claim is
narrower and, we think, more useful: **the component that earns the reported gain is usually the
refinement, and a prior earns its place only when it carries information the planner cannot obtain
by restarting itself.** Section 5 states that rule precisely and Section 6 says where our evidence
for it stops.

The contributions are:

1. A decomposition that separates prior, refinement and restart budget, with an oracle prior that
   bounds what any prior could buy (§4.1-4.3).
2. A decisive control the literature omits: give the strong baseline's own path the same refinement
   (§4.2). It beats the prior pipeline, which reattributes the headline gain.
3. Evidence on the information requirement: a same-source prior cannot exceed its source (§4.11),
   while a cross-scene prior recovers failures that restarts cannot (§4.12).
4. A statistical protocol applied consistently -- paired seeds, family-wise correction over every
   test in the paper, and TOST equivalence where the claim is "no difference" (§3.4, §4.7).

## 2 Related Work

**Sampling-based planning.** RRT is probabilistically complete [1]; RRT\* adds asymptotic
optimality through parent selection and rewiring [2]; RRT-Connect trades optimality for very
fast first solutions via bidirectional greedy growth [3]. Informed RRT\* focuses sampling on
the ellipsoid that can still improve the incumbent [4]. BIT\* organises sampling-based
planning as heuristic search over an implicit random geometric graph [5], and AIT\* makes
that heuristic adaptive by reusing information from the tree [12]; together they are the
strongest asymptotically-optimal baselines in this family.

**Learning-guided sampling.** Ichter et al. learn a conditional VAE sampling distribution from
example paths [6]. Neural RRT\* regresses a path probability map with a CNN [7]. Neural
Informed RRT\* processes point clouds with PointNet++ inside the admissible ellipsoid [8].
SIL-RRT\* removes external supervision by imitating its own successful paths [9]. HAGRRT\*
adds multi-scale and cross-attention features [10]. Across these papers the reported benefit
has the same shape — fewer iterations to the first solution — while an upper bound on that
benefit and a strong training-free baseline are typically absent.

**Experience-based and lazy planning.** Reusing a previously computed solution to accelerate
later queries is an old idea: Lightning stores and repairs paths from earlier queries [13],
Thunder builds a sparse roadmap spanner from experience [14], and LazySP formalises when an
edge is worth evaluating at all [15]. Our §4.5 result — a feasible prior guarantees success,
while refinement improves its cost by 4.8–25.2% — is best read as a **measurement of the value
of exactly this reuse** on a 7-DOF manipulator, at a stated amortisation horizon. To our
knowledge that magnitude has not previously been reported alongside an upper bound and a
strong non-learned baseline.

**Reproducible evaluation.** The MovingAI grid benchmarks [11] are the de facto public standard
for 2D pathfinding and are used for the public-benchmark part of this study.

## 3 Evaluation Methodology

**3.1 Framework.** Priors enter in two forms: a *heatmap* (probability over cells, sampled
with probability $p$) or a *path* (used to seed the tree, or as a trust region for local
refinement). The planner is the repository's unmodified RRT\*, so the tree update,
rewiring and goal test are identical across methods; only the sampling layer changes.

**3.2 2D setting.** 100×100 grids, three map families (narrow passage, maze, extremely
narrow corridor), 50 runs per cell, 2 000 iterations. The public-benchmark setting (§4.1) is
**not** the same protocol: 100×100 crops of 512×512 mazes need `max_step` ≈ one corridor width
and 6 000–8 000 iterations, because a 2 000-iteration budget barely grows a tree in a 1-cell-wide
maze. The two 2D experiments are therefore each internally paired but **not** directly comparable
across settings, and are reported separately for that reason. Priors: oracle (A\* path plus a
Gaussian corridor), geodesic corridor (two Dijkstra passes — training-free), random, and
flat. Baselines: RRT\*, Informed RRT\*.

**3.3 7-DOF setting.** KUKA LBR iiwa (seven revolute joints) with PyBullet collision
checking and **self-collision enabled** (`URDF_USE_SELF_COLLISION`). Six benchmark scenes
(three families × two instances) plus a screened hard-scene suite. 30 runs per cell,
4 000 iterations, `max_step = 0.8 rad`, `rewire radius = 1.5 rad`. Prior sources:
RRT-Connect (≈19 ms), a long-RRT\* reference, another query's path, and random.

**3.4 Metrics and statistics.** All comparisons use paired seeds. Path cost is compared
with a Wilcoxon signed-rank test over seeds where *both* methods succeed; success rates with an
exact McNemar test. Every comparison also carries a **paired percentile bootstrap** 95% confidence
interval (10 000 resamples) of the mean difference, and Holm–Bonferroni adjustment is applied
across all 17 tests in the paper; §4.2 discusses one claim that does not survive it. Every method's final path receives the *same* random
shortcutting post-processing, and both raw and shortened costs are reported. Collision
checks are counted separately so that comparisons are algorithmic rather than
implementation-speed contests.

---

## 4 Results

![Figure 2](figures/fig2_movingai.png)

**Figure 2 — Public benchmark.** Eight 100×100 crops of MovingAI `maze512-8-*`, ten seeds
each. (a) A prior cuts the iterations to the first solution by 58–60%; a random prior does
not (+1.7%). (b) The final path cost is indistinguishable from the baselines (+0.4%).

**4.1 Setting and the ceiling (Tables 9, 1).** Eight 100x100 crops from MovingAI
`maze512-8-*`, pre-screened for solvability, 10 seeds each (400 runs). First-solution iterations
fall by **58.4%** (oracle) and **60.4%** (geodesic corridor), $p<0.001$, while final cost changes by
+0.4% and +0.1%. A random prior changes first-solution iterations by +1.7% ($p=0.87$), confirming
that the gain comes from the prior's information rather than from the cache-based sampling
mechanism. An incidental finding: Informed RRT\* spends 265 k collision checks against 63-66 k for
guided sampling -- in mazes the ellipsoid wastes substantial validity checking that a prior avoids.

What is the ceiling for this effect? With an oracle prior -- a Gaussian corridor (sigma = 3 cells)
around the A\*-optimal path, *not* the optimal path itself, so the bound is if anything
conservative -- on 2D maps first-solution iterations fall by at most 30% (maze: 1369 -> 946) while
final cost falls by 3% (196.1 -> 190.0). On the extremely narrow map every method, including random
priors, lands within 0.2% of every other: that map saturates and cannot discriminate. **The ceiling
on the 2D benchmark is therefore large in iterations and small in cost**, which is the pattern every
later experiment reproduces.

**4.2 Refinement equalises; what remains is seed quality (Tables 2, 4, 6, 12, 21).** The prior improves how the
path is *found*, not how good it is. Using the same prior as an initial solution plus tube refinement
gives 173.03-173.37, better than using it as a sampling distribution (177.67) or Informed RRT\*
(179.34); and final cost is insensitive to the proposal's accuracy, since degrading the proposal
from 1.00x to 1.30x optimal leaves the result essentially unchanged.

The comparison that matters is against a baseline that already works. Multi-restart RRT-Connect plus
shortcutting reaches 6.28 rad; the prior-plus-refinement pipeline reaches 6.13 rad. Measured
**single-process** (Table 12, 6 scenes x 5 runs, no worker contention) these take 0.39 s and 2.74 s
respectively -- **7.0x the time for 3.3% of cost** (paired bootstrap CI [+0.7, +6.1]%). That 3.3%
does not survive correction: across every test in the paper (Table 22), where its BH-adjusted p is 0.0505. The honest
statement is therefore not "the prior buys 2.4%", but **"the prior's cost advantage is too small to
distinguish from noise, while a 7x time difference is unambiguous."** Note that the same correction
leaves the prior's advantage over **Informed RRT\*** intact (+18.7%, CI [+13.0, +25.4]%, adjusted
p < 0.001), so the strong baseline, not the absent benefit, is what closes the gap.

Buying a better prior is not a way around this. Raising the refinement budget from 4 k to 12 k
iterations buys -4% cost for 5.6x the wall clock, while the good-versus-poor prior gap narrows by
only 24%; and a "good prior" built with a long RRT\* run is not competitive, its prior (6.5-7.5)
being worse than what cheap-prior plus 4 k refinement already reaches (6.13).

Before trusting any of these differences, the unit of analysis has to be right: the six 7-DOF
scenes are what varies, not the 180 (scene, seed) pairs. A scene-clustered bootstrap -- resample
scenes, then pool within the resample -- widens the interval on the prior's advantage over the
classical baseline to [-0.41, +0.01] rad, i.e. **it no longer excludes zero**, and four of five
scenes go the same way (sign test p = 0.375). The 3.3% was a pooled-sample artefact (Table 23).

The decisive control gives the strong baseline's **own path** the same refinement. Taking the best
of its five restarts and running exactly the tube refinement used above yields **5.67 rad** against
the prior pipeline's 6.01 -- a further 5.7% (paired n = 150, 95% CI [-0.49, -0.20], p < 0.0001;
Table 21).

This control needs a careful reading, because it does **not** show that refinement is all that
matters. Both arms are the same pipeline -- an RRT\* seeded with a path and confined to a tube
around it -- so the difference it measures is **seed quality under a fixed refinement**, not prior
versus no prior. The control arm's seed is a path, and a path is exactly what our priors are. What
the result says is narrower: a cheap prior is a *worse seed* than the best of five classical
restarts, and the refinement does not erase that gap.

| arm | cost (rad) | refinement (s) |
|---|---|---|
| classical_heavy (5 restarts + shortcut) | 6.21 | -- |
| prior + tube refinement | 6.01 | -- |
| **refined classical path** | **5.67** | 4.95 |

What this does establish is that **refinement is a strong equaliser and the seed is what remains**.
In 2D, proposals ranging from 175.7 to 229.7 rad all land at 173.0-173.4 after the same tube
refinement (§4.4, Table 2), so a mediocre seed is largely forgiven; in 7-DOF the gap between a cheap
prior (6.01) and a best-of-five classical seed (5.57-5.67) survives the same refinement. Section
§4.11 and §4.12 then show what makes a seed *better*: not that it is called a prior, but that it
carries information from outside the query.

The same 2x2 run under a **5 s wall clock that includes building the seed** -- three sources
(5-restart classical, the cheap prior, a 20-restart offline prior) x {no refinement, tube
refinement}, 60 cells -- confirms the picture and corrects one claim. Refinement helps every source
(-7.5%, -8.4%, -2.1%; all p <= 0.048), so it is an equaliser rather than a property of our injection
framework. Seed quality still matters: at equal time the classical seed beats the cheap prior by 7.6%
(p = 0.012). And the expensive prior buys **reliability, not cost**: 20 restarts reach 100% success
against 83%, while on jointly successful runs its cost is indistinguishable from the classical seed
(-1.3%, p = 0.25). Reliability scales with the number of attempts; cost does not. The offline arm is
still same-source (every path is an RRT-Connect output), so it tests whether a *better same-source*
prior pays for its construction time -- not whether a cross-scene prior would.

**4.3 7-DOF: what reliability is bought, and against what (Table 3).** With self-collision
enabled only 30–57% of random configurations are valid. Against **RRT\*** the prior raises success
from 12% to 53% (cluttered), 22% to 100% (wall) and 77% to 100% (sparse); final cost improves only
on the sparse family (5.77 → 4.91).

That comparator matters. A five-restart RRT-Connect succeeds on five of the six scenes -- the
exception is cluttered-b, where it reaches 3% and the prior arm 7% -- so **against the strongest
classical pipeline there is no reliability gain in the pooled rate** -- this section
measures what the sampling mechanism contributes, not what beats the best cheap baseline. §4.11
returns to this with a proper restart baseline, and §4.12 with a prior that carries outside
information.

![Figure 3](figures/fig3_pareto.png)

**Figure 3 — The strong baseline is not beaten.** Final cost against wall clock per query,
log scale. Multi-restart RRT-Connect plus shortcutting reaches 6.28 rad in 0.74 s; the
prior-plus-refinement pipeline reaches 6.13 rad in 5.33 s — 7.2× the time for 2.4% of cost,
at the same success rate.

**4.4 Prior content versus prior quality (Tables 5, 7).** Replacing the prior with another
query's path changes nothing (84% success, 6.13 rad, $p=0.745$): route identity is
irrelevant. Prior *quality* is not: Pearson $r=+0.72$ between prior cost and final cost,
slope 0.233, i.e. only ~23% of a prior's excess cost survives refinement; the best prior
quartile finishes at 4.84 rad versus 7.55 rad for the worst.

![Figure 4](figures/fig4_insurance.png)

**Figure 4 — Prior as insurance.** On the six hard scenes the classical pipeline succeeds
on 0–47% of seeds and the cheap-prior arm on 0–10%; an offline prior built once per scene
(1.6–57.3 s, annotated) restores 100% success in every scene.

**4.5 A feasible prior: what is guaranteed and what is not (Tables 8, 10, 11).** Screening 27
scenes with the classical pipeline leaves six that are both hard (0–47% success) and solvable.
An offline prior built once per scene (2.2–57.3 s) raises success to 100% in every scene.

**This 100% is a mechanism, not a finding.** Seeding the tree with a feasible path gives the
planner a feasible solution at iteration zero, so the success rate is 100% by construction,
regardless of how good the prior or the planner is. Reporting it as an empirical result — as an
earlier draft of this paper did — mistakes an identity for a discovery. The questions that are not
tautological are: can such a prior be obtained, at what cost, and does refinement improve it?

Table 11 answers the third. Refinement reduces the prior's cost by **4.8–25.2%** (e.g. 19.28 →
16.05 rad, 18.98 → 14.20 rad). On the seeds where both arms succeed, the classical pipeline finds lower-cost paths in the
*induction* set (+12.5%, CI [+4.6, +19.9]%, n = 28) — but the forward set reverses the sign
(§4.7: −2.3%, CI [−4.7, +0.3]%, n = 150). The honest reading is that **cost is a wash whose sign
depends on the scene set**, not that prior seeding damages path quality.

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
only where the scene is already moderately solvable (47→57, 40→53); pooled, the gain is +3.3 pp
with a 95% CI of [−2.8, +9.4] pp, i.e. indistinguishable from zero. The reason is mechanical: a
restart re-runs the same failing search, and RRT-Connect's greedy bidirectional growth stalls at
the same opening from the same side; a different seed changes the details of the stall, not the
stall. A prior carries the topology of one *successful* search — which side to go around — and
that is not something restarts can synthesise.

The honest boundary: the budget is amortised over 30 replans. With a single query the classical
pipeline does get the full 57 s and can find a solution itself — but that search *is* the prior
build. A prior converts one expensive search into a cheap per-query policy; what it saves is not
the first search but the second through the $N$-th.

**4.6 Is the conclusion an artefact of the cost metric? (Table 13).** Every result above scores a
path by its Euclidean length in joint space after shortcutting, and shortcutting compresses that
metric. We therefore re-scored the four arms on three further metrics: joint-space smoothness (mean
squared acceleration after arclength resampling), time-optimal duration under per-joint velocity
limits, and obstacle clearance (minimum distance to the environment). Comparison is paired on seeds
where both arms succeed.

| vs baseline | metric | n | change | 95% CI | p |
|---|---|---|---|---|---|
| RRT-Connect ×5 | length | 50 | −0.7% | [−4.6, +3.4]% | 0.47 |
| RRT-Connect ×5 | smoothness | 50 | +24.0% | [−7.2, +59.4]% | 0.45 |
| RRT-Connect ×5 | duration | 50 | +1.3% | [−3.5, +6.5]% | 0.82 |
| RRT-Connect ×5 | clearance | 50 | +32.9% | [−0.7, +72.4]% | 0.15 |
| Informed RRT\* | length | 22 | −14.6% | [−20.4, −8.5]% | 0.0001 |
| Informed RRT\* | smoothness | 22 | −19.4% | [−66.5, +58.7]% | 0.0017 |
| Informed RRT\* | duration | 22 | −14.0% | [−20.5, −7.3]% | 0.0005 |
| Informed RRT\* | clearance | 22 | **−20.3%** | [−40.4, +2.1]% | 0.0056 |

The conclusion is **not** metric-dependent in a way that rescues the method, but the four metrics are
not equally decisive and "no difference" has to be stated carefully. Against the strong classical
baseline no metric differs after family-wise correction, yet only **duration** passes a TOST
equivalence test at a 5% margin (Table 22): the interval on smoothness is far too wide to exclude a
large degradation. The honest form is "we could not detect a difference on any metric, and only
duration can be shown equivalent". Against Informed RRT\* the prior arm is shorter,
faster and smoother, but it also **hugs obstacles 20% more closely** — a real trade-off that a
length-only evaluation would have hidden. Note that the pooled means suggest the opposite for
clearance (0.035 vs 0.039 rad); pairing on common successes reverses it, which is a further reminder
that pooled means over different success sets are not comparable.

**4.7 Forward validation of the boundary condition (Table 14).** The boundary condition in §5 —
"priors pay where the classical pipeline cannot retry its way to a solution" — was induced from six
scenes that had been *selected* because the classical pipeline failed there. Testing it on that same
set is circular, so the rule, its quantitative thresholds and the analysis plan were **registered
before** generating any new data (`research7d/PREREGISTRATION.md`), and then evaluated on eight fresh
cluttered scenes (generator seeds 23–30, never used in the induction set).

| scene | classical | prior | Δ | cost change | build |
|---|---|---|---|---|---|
| x1 | 0% | **0%** | +0 pp | — | 66.3 s (no solution) |
| x2 | 0% | **0%** | +0 pp | — | 60.6 s (no solution) |
| x3 | 100% | 100% | +0 pp | −3.9% | 0.1 s |
| x4 | 0% | **100%** | +100 pp | — | 49.7 s |
| x5 | 100% | 100% | +0 pp | −2.4% | 0.8 s |
| x6 | 100% | 100% | +0 pp | +1.8% | 0.8 s |
| x7 | 100% | 100% | +0 pp | −8.5% | 0.1 s |
| x8 | 100% | 100% | +0 pp | −9.6% | 0.1 s |

Three of the five registered predictions held (no gain in easy scenes; expensive builds and
lower solvability concentrated in hard scenes; a negative rank correlation, ρ = −0.49). **Two
failed, and both failures are informative:**

1. **P1a failed**: of the three hard scenes, only x4 gained from the prior. x1 and x2 are
   *unsolvable* — no feasible prior could be built in 60 s, so the prior arm scored 0%. In the
   induction set the same thing happened to 3 of 9 hard scenes (j, m, p), which we had excluded as
   "unusable". Across both sets **5 of 12 hard scenes (42%) admit no solution at any budget tried**.
   The boundary condition is therefore too optimistic as stated: a prior helps only in
   **hard-but-solvable** scenes, and roughly half of the scenes where the classical pipeline fails
   are simply infeasible, where a prior buys nothing.
2. **P2 failed**: the cost change on common successes ranges from −9.6% to +1.8% across scenes, so
   the earlier +12.5% "prior costs quality" finding does not transfer. Pooled over the forward set the
   prior arm is −2.3% (CI [−4.7, +0.3]%) — a wash.

Pooled success gain over the forward set is **+12.5 pp** (CI [+8.3, +16.7], n = 240), but it is
entirely carried by one scene; the median scene gains nothing.

**4.8 Reproduction of a published learned method (Table 15).** The preceding sections use an
injected prior proxy. To check that the conclusions transfer to a real learned method, we ran the
public implementation of Neural Informed RRT\* [8] (MIT, `tedhuang96/nirrt_star`). That repository
implements the U-Net variant only for **Neural RRT\*** [7], not for the informed version, so we
reproduced Neural RRT\*: we regenerated its 224×224 benchmark (240 train / 40 val / 60 test scenes,
240 A\* reference paths), trained its ResNet-U-Net for 100 epochs on the RTX 5060 (17 s/epoch;
validation path-IoU 0.19 — a weaker prior than the paper's 1 000-scene training), and evaluated
30 test scenes with their own scripts.

| planner | n | first solution (mean) | median | cost of first solution | final cost |
|---|---|---|---|---|---|
| RRT\* | 30 | 245 | 208 | 229.9 | 170.4 |
| Informed RRT\* | 60 | 326 | 261 | 227.1 | 165.0 |
| **Neural RRT\* + U-Net** | 30 | **206** | **110** | **201.7** | 169.9 |

Paired against RRT\*: **first-solution iterations −21.5%** (p = 0.0006), **cost of the first
solution −11.4%** (p < 0.0001), and **final cost −0.4%** (p = 0.66). All three planners were
recorded over a similar budget (median 5 111–5 262 iterations), so the final-cost comparison is
budget-matched.

This is the paper's thesis in a published method's own code: a learned prior buys **time to the
first solution and the quality of that first solution**, not the quality of the converged path.
The −21.5% is also consistent with the −13% to −17% our 2D proxies produced, and far below the
−58% to −60% the oracle corridor achieves on the public MovingAI mazes — as it must be, since the
prior here is a trained model rather than near-optimal information.

**4.9 The strongest asymptotically-optimal baseline (Table 16).** The earlier version of this paper
reported BIT\* only as a spot check, because our first implementation stalled in 7-DOF. That
implementation had four defects, each of which had to be fixed before it could serve as a baseline:
samples proposed edges only to each other (an empty queue), the batch was never allowed to end,
informed sampling and vertex pruning were missing, and — most subtly — **the goal vertex was almost
never proposed as an edge**, because a single isolated vertex is rarely inside a vertex's *k*-nearest
neighbourhood, so the graph grew while the incumbent never moved.

One 7-DOF-specific choice is needed on top of the standard algorithm: a BIT\* edge is a long chord
and our collision check discretises at 0.1 rad, so long edges are both expensive and almost always
in collision. Edges are therefore capped at 1.5 rad, the same scale as the RRT\* rewire radius, and
the comparison is made at equal **wall clock** rather than equal collision checks (both are reported).

With the same cheap prior the ``tube`` arm uses, and a 5 s budget, over 6 scenes × 20 seeds:

| arm | success | cost | time | checks |
|---|---|---|---|---|
| BIT\* (warm-started) | 100% | 6.63 | 4.93 s | 27 199 |
| **prior + tube** | 100% | **5.94** | 5.26 s | ≈28 500 |

Paired over 100 seeds, warm-started BIT\* is **+11.6% worse** than the prior-plus-tube arm, and it
loses in every one of the six scenes. BIT\* remains the better *optimiser* when given enough time:
on a sparse scene its cost falls monotonically from 5.60 (200 batches, 24 k checks, 4.2 s) to 4.29
(1 500 batches, 97 k checks, 68.8 s), the last of which beats tube's 4.54. The honest statement is
therefore **"BIT\* needs roughly 3.5× the checks and 15× the time to overtake corridor refinement in
7-DOF"**, not "BIT\* is weak" — its convergence rate in seven dimensions is simply slower than the
topological information a prior supplies.

**4.10 Self-imitation: useful, but only for one round (Tables 17, 18, Figure 5).** Only Neural
RRT\* has public code, so the study rests on one learned method plus injected priors. SIL-RRT\* [9]
learns its sampling distribution by imitating **its own** successful paths -- no expert data and no
pretrained model -- which makes it the cheapest learned baseline to reproduce: the algorithm is
fully described in the paper and the loop is short.

We reimplemented that loop on the 2D benchmark: plan with the current distribution, collect the
paths the planner itself found, fit a per-cell predictor (a 32-unit MLP over clearance, obstacle
density, position and endpoint distances), and plan again with the predicted heatmap at p = 0.3.
Training and evaluation use disjoint queries, and **every** round is evaluated on the same held-out
queries, 20 seeds each.

![Figure 5](figures/fig5_sil_rounds.png)

**Figure 5 - SIL-RRT* is unstable across rounds.** Iterations to first solution (a) and converged
cost (b) after each self-imitation round; round 0 is uniform Informed RRT*. The first-solution
curves swing by a factor of three between rounds while the cost curves are flat.

| map | uniform | round 1 | random round (mean) | best round | round 1 vs uniform |
|---|---|---|---|---|---|
| narrow passage | 414 | 264 | 346 | 243 | -36% |
| maze | 168 | 72 | 116 | 72 | -57% |
| extreme narrow | 624 | 324 | 416 | 212 | -48% |

Self-imitation does cut time-to-first-solution on hard maps and leaves the converged cost alone --
the same shape as every earlier experiment. The problem is that **the benefit is unstable from round
to round**: on the extreme map the best round needs 212 iterations and the worst 759, a 3.6x spread
that dwarfs the difference between methods, and which round is best differs per map. A single-run
report, which is how these methods are usually presented, would show only the good round.

We tried the three obvious fixes, and all three fail:

- *(i) Validation-based early stopping.* Watch a held-out validation query after each round and keep
  the best. The signal is too noisy at 5 seeds: on two of the three maps the selector never saw an
  improvement and **stopped at round 0, i.e. no training at all**; on the third it picked round 3
  when round 2 was best.
- *(ii) Averaging the rounds.* Keep the heatmaps of the last K rounds and average them. No consistent
  win: the average of five rounds is worse than uniform sampling on the narrow map (629 vs 414), and
  the best ensemble member differs per map.
- *(iii) More paths per round.* Training on 18 paths instead of 6 roughly halves the round-to-round
  spread (547 -> 342 on the extreme map, 217 -> 122 on the narrow one) but does **not** make the
  curve monotone, so it treats the symptom rather than the cause.

That recommendation is itself tested, because an earlier draft picked the best round on the very
queries it reported. Running only stage 0 and stage 1 -- with a model trained on six paths and no
peeking -- against **two independent query sets**, round 1 is faster in all six comparisons
(-15% to -57% on iterations to first solution), and significantly so in two of them; on the fresh
query set the gain on the maze is larger than on the original one (-57%, p = 0.006, Table 24). The
direction is consistent, the individual tests are underpowered, and we report both.

What does work is doing *nothing*: run one round and stop. Round 1 is in the top three on every map,
captures 73-100% of the gain the best round achieves, and is within 0-12% of it, whereas a randomly
chosen round is 25-30% worse. The mechanism is a feedback loop with no fixed point: each round's
predictor changes which samples the planner draws, which changes the paths it collects, which
changes the predictor. One step of that loop is informative -- it moves sampling to the corridors
that matter -- and every further step moves it somewhere else. The recommendation is therefore **one
round, no selection**, the same shape as the advice about priors generally: a cheap, correct nudge
is worth more than an expensive optimisation of the nudge.

**4.11 What makes a query hard, and what a same-source prior can add (Table 19, Figure 6).** Two
corrections are needed here, and both are ours.

Our first attempt at a difficulty axis varied the number of obstacles but re-drew the start/goal pair
at every level, which produced a dramatic "collapse at 18 obstacles". That result does not survive a
control: with a single pair held valid at every density, success is 100% at 8 to 36 obstacles and at
every step size we tried. Each point of the original curve was a different query, not a point on a
dose-response curve.

The second error is in this section's own comparison. The prior for the prior-plus-tube arm was
acquired with the *same* seed as the single-attempt arm it is compared against, and `acquire`
escalates its budget over a prefix of the same run, so the prior *was* that arm's path. The
"identical success" reported in an earlier draft was therefore an identity, not a measurement. The
numbers below use an independent prior seed.

Difficulty has to be measured over queries. Sampling 30 random queries at each of two densities,
with all three arms facing the identical query:

| obstacles | one RRT-Connect | five restarts | prior + tube | queries where 5 fail |
|---|---|---|---|---|
| 18 | 77% | 90% | 90% | 3/30 |
| 24 | 37% | 37% | 40% | 19/30 |

![Figure 6](figures/fig6_regime.png)

**Figure 6 - Success over random queries.** (a) At 18 obstacles the strong baseline and the prior
pipeline both solve 90% of queries; at 24 they solve 37% and 40%. (b) Restricted to the queries where
five restarts fail, the prior pipeline adds one success at 24 obstacles (1/19 against 0/19).

Two conclusions, both weaker than what an earlier draft of this section claimed.

First, **density changes the difficulty *distribution* rather than crossing a threshold**: at 18
obstacles 90% of random queries are solvable, at 24 only 37-40%. There is no narrow band to target.

Second, **with an independent seed a same-source prior adds almost nothing**: over all queries it is
90% against 90% and 40% against 37%; on the hard subset it recovers one query in nineteen. With 30
queries per density that difference is not distinguishable from zero. The prior is a path from the
same planner, and a different seed gives a different path, not a better-informed one -- which is what
§4.12 tests properly.

**4.12 A prior from elsewhere does recover what retrying cannot (Table 20, Figure 7).** §4.11 shows
that a prior produced by the planner itself buys nothing over restarting it, because its success is
capped by the source's. The obvious follow-up is whether a prior trained on *other* scenes behaves
differently. In 2D we have exactly that: an MLP trained on 40 other maps, used here as the sampling
distribution of a guided RRT*.

Both arms get the same number of restarts (5), the same per-run budget, and the identical query; only
the sampling distribution differs. A tight budget is used deliberately so that failures exist at all.

![Figure 7](figures/fig7_prior_restart.png)

**Figure 7 - Learned prior against restarting, at equal budget.** (a) Success for uniform and
learned sampling on three map families at three budgets. (b) The difference; it is positive wherever
the uniform planner is mid-difficulty and negative where it is already easy.

| budget | map | uniform | learned | delta | discordant | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| 200 | narrow passage | 92% | 92% | +0 pp | 2/2 | 1.000 | 1.000 |
| 200 | maze | 42% | 52% | +10 pp | 4/0 | 0.125 | 0.875 |
| 200 | extreme narrow | 25% | 30% | +5 pp | 3/1 | 0.625 | 1.000 |
| 300 | narrow passage | 98% | 90% | -7 pp | 0/3 | 0.250 | 1.000 |
| 300 | maze | 50% | 68% | **+18 pp** | 7/0 | **0.016** | 0.128 |
| 300 | extreme narrow | 42% | 48% | +5 pp | 3/1 | 0.625 | 1.000 |
| 500 | narrow passage | 100% | 98% | -3 pp | 0/1 | 1.000 | 1.000 |
| 500 | maze | 62% | 85% | **+22 pp** | 9/0 | **0.004** | **0.036** |
| 500 | extreme narrow | 60% | 62% | +3 pp | 4/3 | 1.000 | 1.000 |

Three readings.

**Where the uniform planner is mid-difficulty, the learned prior converts failures into successes.**
On the maze at 500 iterations per restart it lifts success from 62% to 85% (+22 pp,
BH-adjusted p = 0.035, the only one of the nine cells that survives family-wise correction;
the 300-iteration cell goes from p = 0.016 to 0.070), and all nine
discordant pairs favour the prior -- it never turns a success into a failure. This is the only
result in the paper that survives Holm correction on a *success* metric.

**Where the uniform planner is already easy, the prior is neutral or slightly harmful**: narrow
passage goes 98% to 90% at 300 iterations (not significant, three losses and no gains). A prior that
is wrong in an easy scene costs a restart.

**And the effect is absent where the problem is nearly impossible** (extreme narrow, +3 to +5 pp, all
ns). A prior can reallocate search effort; it cannot manufacture a corridor that is not there.

Together with §4.11 this pins the answer to the paper's question. A learned prior buys exactly one
thing: **the failures that restarting the same planner cannot retry away, provided the prior carries
information from outside the query.** It does not buy optimality (§4.2), it does not buy reliability
that extra restarts already provide (§4.11), and it does not buy solvability where none exists.

## 5 Discussion: Information, Not Priors

The results reduce to one decomposition and one condition.

**The decomposition.** A learning-guided pipeline is prior + refinement + budget, and on our
evidence the refinement is the equaliser while the seed is what survives it. Refining the strong baseline's own path gives 5.67
rad against the prior pipeline's 6.01 (§4.2); the prior's contribution to final cost is
indistinguishable from noise once refinement is held fixed (§4.2); and spending the same compute on
restarts instead of on a prior is a wash (+3.3 pp, 95% CI [-2.8, +9.4], §4.5). The one thing the
prior reliably changes is how fast a solution appears -- 58-60% fewer iterations on public mazes
(§4.1).

**The condition.** What a prior is worth depends on where its information comes from. A prior
produced by the planner itself cannot exceed that planner: on the queries where five restarts fail,
the prior pipeline recovers one query in nineteen (§4.11), and over all queries it is 90% against
90%. A prior trained on *other* scenes recovers 22 percentage points on the mid-difficulty map
(§4.12), the only success-metric result in this paper that survives family-wise correction. The
dependency is mechanistic, not statistical: the prior has to contain something the planner cannot
generate by sampling harder.

This reframes the design question. "Which prior is better" is the wrong question if the priors under
comparison come from the same planner; the question is **which information source the pipeline is
allowed to use** -- demonstrations, other scenes, a simulator, an offline planner with a much larger
budget. It also explains why route identity dominates prior accuracy in our ablation (§4.4): what
matters is *which route* the prior proposes, not how precisely it traces it.

Two methodological consequences follow. First, seeding a feasible path guarantees success at
iteration zero, so a 100% success rate from a seeded prior is a mechanism rather than a finding
(§4.5); reporting it as a discovery is the most common error we had to correct in our own work.
Second, "no difference" needs an equivalence test, not a non-significant one: of the four cost
metrics we score, only duration can be shown equivalent at a 5% margin (§4.6).

## 6 Limitations

1. **Scenes.** The 2D setting is validated on public MovingAI mazes (§4.1), but the 7-DOF scenes
   are hand-built. Public 7-DOF benchmarks need ROS/MoveIt2, and this environment cannot supply
   them: `pip download ompl` reports no matching distribution and neither `conda` nor `ros2` is
   installed. Six scenes with fixed start/goal pairs support statements about *these* scenes; we
   mitigate by reporting per-scene effects and by inferring on the scene as the unit (§4.2,
   Table 23), which widens the intervals as it should.
2. **Prior proxy plus two learned methods.** Most experiments inject priors rather than run a
   published method. §4.8 closes that gap for Neural RRT\* [7] using the authors' own code, at
   reduced scale (240 training scenes, 30 test scenes, one run; validation path-IoU 0.19), and
   §4.10 reimplements SIL-RRT\* [9] from its description. Neither is a faithful re-creation, so we
   do not claim that any published method fails -- only that the measured benefit decomposes the way
   our proxies do.
3. **BIT\* is our own implementation.** §4.9 reports it as a formal baseline after four fixes, but it
   is not OMPL's BIT\*: edges come from a *k*-nearest set capped at 1.5 rad rather than the
   theoretical radius, and it is warm-started with the same prior the tube arm receives.
4. **Cost is averaged over successes**, mitigated by paired tests but not eliminated; §4.6 shows
   that pairing on common successes can reverse a pooled-mean comparison.
5. **Metric coverage.** Four metrics are tested (length, smoothness, duration, clearance), all
   geometric. Execution-level costs -- tracking error, torque limits, dynamic feasibility -- are not
   measured because no controller is present.
7. **The prior-source ablation does not ablate.** Table 5 reports four prior sources (own,
   another query's path, a weak path, a straight line) with identical success (84%) and
   identical shortened cost (6.13), so the comparison that would separate route identity from
   prior accuracy is uninformative in our records; we therefore do not claim the route-identity
   result, and the raw records are published so the defect can be found and fixed.
8. **7-DOF self-collision** uses the URDF mesh check; the 2D layer has no self-collision analogue,
   so the two levels are not directly comparable in that respect.

## 7 Conclusion

Over roughly 5 800 planning runs at two levels, refinement turns out to be the equaliser: under the
same tube refinement a better seed still wins, and the strong classical baseline's own path reaches
5.67 rad against the cheap prior's 6.01. What the prior
contributes on its own is time to the first solution, and -- only when it carries information from
outside the query -- some of the successes that restarting cannot recover.

For method design the implication is direct: report the ablation that separates prior, refinement
and budget, and state where the prior's information comes from. For evaluation, seed a feasible
path only if you are willing to call the resulting success a mechanism rather than a discovery, and
test "no difference" with an equivalence test rather than a null.

## References

[1] S. M. LaValle, "Rapidly-exploring random trees: A new tool for path planning," TR 98-11, Iowa State University, 1998.

[2] S. Karaman and E. Frazzoli, "Sampling-based algorithms for optimal motion planning," *Int. J. Robotics Research*, 30(7):846–894, 2011.

[3] J. J. Kuffner and S. M. LaValle, "RRT-Connect: An efficient approach to single-query path planning," in *Proc. IEEE ICRA*, 2000, pp. 995–1001.

[4] J. D. Gammell, S. S. Srinivasa, and T. D. Barfoot, "Informed RRT\*: Optimal sampling-based path planning focused via direct sampling of an admissible ellipsoidal heuristic," in *Proc. IEEE/RSJ IROS*, 2014, pp. 2997–3004.

[5] J. D. Gammell, S. S. Srinivasa, and T. D. Barfoot, "Batch Informed Trees (BIT\*): Sampling-based optimal planning via the heuristically guided search of implicit random geometric graphs," in *Proc. IEEE ICRA*, 2015, pp. 3067–3074.

[6] B. Ichter, J. Harrison, and M. Pavone, "Learning sampling distributions for robot motion planning," in *Proc. IEEE ICRA*, 2018, pp. 7087–7094.

[7] J. Wang, W. Chi, C. Li, C. Wang, and M. Q.-H. Meng, "Neural RRT\*: Learning-based optimal path planning," *IEEE Trans. Automation Science and Engineering*, 17(4):1748–1758, 2020.

[8] Z. Huang et al., "Neural Informed RRT\*: Learning-based path planning with point cloud state representations under admissible ellipsoidal constraints," in *Proc. IEEE ICRA*, 2024, pp. 8742–8748.

[9] X. Dang and S. Edelkamp, "SIL-RRT\*: Learning sampling distribution through self imitation learning," arXiv:2411.17293, 2024.

[10] A. Loulou and M. Ünel, "Hybrid attention-guided RRT\*: Learning spatial sampling priors for accelerated path planning," *Robotics and Autonomous Systems*, 198:105338, 2026.

[11] N. R. Sturtevant, "Benchmarks for grid-based pathfinding," *IEEE Trans. Computational Intelligence and AI in Games*, 4(2):144–148, 2012.

[12] M. P. Strub and J. D. Gammell, "Adaptively Informed Trees (AIT\*): Fast asymptotically optimal path planning through adaptive heuristics," in *Proc. IEEE ICRA*, 2020, pp. 3191–3198.

[13] D. Berenson, P. Abbeel, and K. Goldberg, "A robot path planning framework that learns from experience," in *Proc. IEEE ICRA*, 2012, pp. 3671–3678.

[14] D. Coleman, I. A. Şucan, M. Moll, K. Okada, and N. Correll, "Experience-based planning with sparse roadmap spanners," in *Proc. IEEE ICRA*, 2015, pp. 900–905.

[15] C. M. Dellin and S. S. Srinivasa, "A unifying formalism for shortest path problems with expensive edge evaluations via lazy best-first search over paths with edge selectors," in *Proc. ICAPS*, 2016; arXiv:1603.03490.


## Appendix A: Reproduction

```bash
# 2D (Tables 1-2)
cd evaluation/research && python experiments.py --study all --workers 10 && python analyze.py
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

## Appendix B: Implementation Notes

The prior-injection layer is reimplemented (the original pipeline requires PyTorch and
trained weights) but mirrors the sampling, caching and ellipsoid filtering of the
reference implementation line by line. With self-collision enabled a 7-DOF state check
costs ≈169 µs (31 µs without). All randomness is seeded per (method × scene × seed) cell,
so any cell can be re-run in isolation.

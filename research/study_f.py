"""Study F - is a prior better used as a *sampler* or as an *initial solution*?

Mechanisms (same three maps, 30 runs each unless noted):

  informed     RRT* + informed ellipse (ellipse only after the first solution)
  guided       heatmap sampling, p = 0.3          <- the submitted method
  adaptive     heatmap sampling, p driven by the *yield* of guided draws
  warm(a)      warm start from a proposal of quality 1+a, ellipse active at t=0
  tube(a)      warm start + sampling confined to a shrinking tube around it

Proposal quality is controlled with ``via_proposal``: a via-point detour on a
pair of Dijkstra fields, string-pulled per leg.  The ratio therefore sets how prior
wrong the prior is, and every warm/tube cell reports its realised ratio, so
the comparison can be made *at matched prior quality* rather than at matched
hyper-parameters.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import harness as H                                    # noqa: E402
import methods as M                                    # noqa: E402
from configs import GOAL_BIAS, MAX_ITER, MAX_STEP, REWIRE, MAPS  # noqa: E402

RATIOS = (1.0, 1.1, 1.25, 1.45)


def _oracle_heat(kind):
    arr, s, g = H.build_map(kind)
    gm = H.FastGridMap(arr)
    hm, _ = H.make_prior("oracle", gm, s, g, sigma=1.0)
    return hm


def _poly_opt(gm, s, g):
    p = M.via_proposal(gm, s, g, 1.0)
    return M.polyline_cost(p) if p else None


def _trial(args):
    label, kind, seed = args
    arr, s, g = H.build_map(kind)
    gm = H.FastGridMap(arr)
    random.seed(seed)
    np.random.seed(seed)
    kw = dict(max_iter=MAX_ITER, max_step=MAX_STEP,
              rewire_radius=REWIRE, goal_sample_rate=GOAL_BIAS)

    proposal, alpha = None, None
    if ":" in label:
        base, a = label.split(":")
        alpha = float(a)
        proposal = M.via_proposal(gm, s, g, alpha, seed=seed)
    else:
        base = label

    if base == "informed":
        planner = H.InformedRRTStar(gm, s, g, **kw)
    elif base == "guided":
        planner = H.GuidedRRTStar(gm, s, g, heatmap=_oracle_heat(kind), p=0.3,
                                  use_ellipse=True, **kw)
    elif base == "adaptive":
        planner = M.YieldAdaptiveGuided(gm, s, g, heatmap=_oracle_heat(kind),
                                         p=0.3, **kw)
    elif base == "warm":
        planner = M.WarmStartRRTStar(gm, s, g, seed_path=proposal, **kw)
    elif base == "tube":
        planner = M.WarmStartRRTStar(gm, s, g, seed_path=proposal,
                                     tube=12.0, **kw)
    else:
        raise ValueError(label)

    res = M.run(planner, MAX_ITER, check_every=50, cache_seed=seed + 10_000)
    res.pop("path", None)

    c_opt = _poly_opt(gm, s, g)
    pc = M.polyline_cost(proposal) if proposal else None
    res.update({"label": label, "base": base, "map": kind, "seed": seed,
                "alpha": alpha, "proposal_cost": pc, "c_poly_opt": c_opt,
                "proposal_ratio": (pc / c_opt) if (pc and c_opt) else None})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    labels = ["informed", "guided", "adaptive"]
    labels += [f"warm:{a:g}" for a in RATIOS]
    labels += [f"tube:{a:g}" for a in RATIOS]

    cells = [(l, k, s) for l in labels for k in MAPS for s in range(args.runs)]
    path = os.path.join(HERE, "results", "study_f.json")
    t0, done = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_trial, c): c for c in cells}
        for i, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if i % 50 == 0 or i == len(cells):
                print(f"  {i}/{len(cells)}  {time.time()-t0:.1f}s", flush=True)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(done, fh)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(done, fh)
    print(f"study_f done in {time.time()-t0:.1f}s -> {path}")


if __name__ == "__main__":
    main()

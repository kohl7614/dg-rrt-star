"""Study D - does a *sharper* prior help monotonically?  (dose-response)

Motivation: in study A the sharp oracle (sigma=1) cut maze iterations by 31%
but *raised* narrow-passage iterations by 11% and dropped its success rate from
90% to 76%.  That contradicts the natural assumption "better prior -> better
planning".  This study sweeps the prior bandwidth to locate the optimum and to
test the explanation: a peaked prior collapses the guided-sample cache onto a
few cells, and the loss of sample diversity costs more than the added
information buys.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import harness as H                                  # noqa: E402
from configs import GOAL_BIAS, MAX_ITER, MAX_STEP, REWIRE, MAPS  # noqa: E402

SIGMAS = (0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
TAUS = (0.02, 0.05, 0.10, 0.20)


def _worker(args):
    kind, prior_kind, param, seed, label = args
    arr, s, g = H.build_map(kind)
    gm = H.FastGridMap(arr)
    if prior_kind == "oracle":
        heat, _ = H.make_prior("oracle", gm, s, g, sigma=param)
    else:
        heat, _ = H.make_prior("corridor", gm, s, g, sigma=1.0,
                               tau_frac=param)
    random.seed(seed)
    np.random.seed(seed)
    planner = H.make_planner("guided", gm, s, g, heat, 0.3, True,
                             MAX_STEP, REWIRE, GOAL_BIAS, MAX_ITER)
    res = H.run_full(planner, MAX_ITER, check_every=50, cache_seed=seed + 10_000)
    res.pop("path", None)
    res.update({"label": label, "map": kind, "map_seed": 0, "seed": seed,
                "p": 0.3, "ellipse": True,
                "prior": prior_kind, "param": param})
    return res


def cells(runs: int):
    out = []
    for sg in SIGMAS:
        for kind in MAPS:
            for seed in range(runs):
                out.append((kind, "oracle", sg, seed,
                            f"oracle σ={sg:g}"))
    for tau in TAUS:
        for kind in MAPS:
            for seed in range(runs):
                out.append((kind, "corridor", tau, seed,
                            f"corridor τ={tau:g}"))
    return out


def cache_diversity():
    """How many distinct cells does the 200-point cache actually cover?"""
    rows = []
    for kind in MAPS:
        arr, s, g = H.build_map(kind)
        gm = H.FastGridMap(arr)
        for spec, label in (
                [(("oracle", sg, 0.05), f"oracle σ={sg:g}") for sg in SIGMAS]
                + [(("corridor", 1.0, tau), f"corridor τ={tau:g}") for tau in TAUS]
                + [(("random", 0.0, 0.05), "random"), (("flat", 0.0, 0.05), "flat")]):
            pkind, psigma, ptau = spec
            heat, _ = H.make_prior(pkind, gm, s, g, sigma=psigma, tau_frac=ptau)
            rnd = random.Random(0)
            pl = H.GuidedRRTStar(gm, s, g, heatmap=heat, p=0.3,
                                 max_iter=1, max_step=MAX_STEP,
                                 rewire_radius=REWIRE,
                                 goal_sample_rate=GOAL_BIAS)
            pl.build_cache(rng_np=np.random.default_rng(0), rng_py=rnd)
            cells_ = {(round(x), round(y)) for x, y in pl.cache}
            rows.append({"map": kind, "prior": label,
                         "n_cache": len(pl.cache),
                         "n_unique_cells": len(cells_),
                         "dup_frac": 1 - len(cells_) / max(1, len(pl.cache))})
    return rows


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    c = cells(args.runs)
    path = os.path.join(HERE, "results", "study_d.json")
    t0 = time.time()
    done = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_worker, x): x for x in c}
        for i, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if i % 50 == 0 or i == len(c):
                print(f"  {i}/{len(c)}  {time.time()-t0:.1f}s", flush=True)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(done, fh)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(done, fh)
    print(f"study_d done in {time.time()-t0:.1f}s -> {path}")

    div = cache_diversity()
    with open(os.path.join(HERE, "results", "cache_diversity.json"), "w",
              encoding="utf-8") as fh:
        json.dump(div, fh, indent=2)
    print("cache diversity ->", os.path.join(HERE, "results",
                                             "cache_diversity.json"))


if __name__ == "__main__":
    main()

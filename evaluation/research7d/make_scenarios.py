"""Generate and cache valid, non-trivial start/goal pairs for each scenario.

A task is only meaningful if
  * both endpoints are collision free,
  * the straight line between them is *not* collision free,
  * (for ``wall``) the two end-effector positions are on opposite sides of the
    partition, so the arm must use the gap.

Rejection sampling with a fixed seed keeps this reproducible.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problem as P  # noqa: E402


def candidate_pairs(prob, n_samples=4000, rng=None):
    rng = rng or np.random.default_rng(0)
    valid = []
    tries = 0
    while len(valid) < n_samples and tries < n_samples * 40:
        tries += 1
        q = prob.lower + (prob.upper - prob.lower) * rng.random(prob.dim)
        if prob.is_valid(q):
            valid.append((q, prob.end_effector(q)))
    return valid


def pick(prob, kind: str, seed: int = 0, max_pairs: int = 1500):
    """Bounded search: filter on geometry first, only then check the edge."""
    rng = np.random.default_rng(seed)
    cand = candidate_pairs(prob, n_samples=250, rng=rng)
    print(f"    {len(cand)} valid configurations sampled")
    if len(cand) < 4:
        return None

    side = P.SIDE_CONSTRAINTS.get(kind)
    idx = rng.permutation(len(cand))
    best, tried = None, 0
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if tried >= max_pairs:
                break
            qa, ea = cand[idx[a]]
            qb, eb = cand[idx[b]]
            dee = float(np.linalg.norm(eb - ea))
            if dee < 0.60:
                continue
            if side is not None and not side(ea, eb):
                continue
            tried += 1
            if prob.is_valid_edge(qa, qb):
                continue                      # trivial: straight line is free
            if best is None or dee > best[0]:
                best = (dee, qa, qb, ea, eb)
        if tried >= max_pairs:
            break
    print(f"    tried {tried} candidate pairs")
    return best


def main():
    out = {}
    for name in P.SCENARIOS:
        print(f"\n== {name}")
        prob = P.Arm7Problem(name, verbose=False)
        res = pick(prob, name, seed=0)
        if res is None:
            print("    NO feasible pair found")
            prob.close()
            continue
        dee, qa, qb, ea, eb = res
        print(f"    |dEE| = {dee:.3f} m")
        print(f"    q_start = {np.round(qa, 3).tolist()}")
        print(f"    q_goal  = {np.round(qb, 3).tolist()}")
        out[name] = {"start": qa.tolist(), "goal": qb.tolist(),
                     "ee_start": ea.tolist(), "ee_goal": eb.tolist(),
                     "straight_free": False}
        prob.close()

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "scenarios.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()

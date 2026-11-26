"""Print a compact view of a results json."""

import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/study_a.json"
rows = json.load(open(path, encoding="utf-8"))
print(f"{len(rows)} rows\n")
for r in rows:
    cost = f"{r['cost']:.1f}" if r["cost"] else "  -  "
    first = r["first_iter"] if r["first_iter"] else 0
    print(f"{r['label'][:34]:34s} {r['map']:15s} succ={str(r['success']):5s} "
          f"cost={cost:>7s} first={first:5d} t={r['time_ms']:6.0f}ms "
          f"edges={r['edge_checks']:5d} guided={r['guided_samples']:4d} "
          f"nodes={r['nodes']:4d}")

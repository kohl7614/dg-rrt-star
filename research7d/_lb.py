import json, numpy as np
lib=json.load(open("results7d/amort_library.json",encoding="utf-8"))
for m,es in lib.items():
    ok=[e for e in es if e.get("path")]
    costs=[e["cost"] for e in ok]
    print(f"{m:14s} entries={len(es):2d} solved={len(ok):2d} "
          f"cost median={np.median(costs) if costs else float('nan'):.2f} "
          f"build median={np.median([e['build_ms'] for e in ok])/1000 if ok else 0:.1f}s")

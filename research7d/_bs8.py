p="bitstar.py"
s=open(p,encoding="utf-8").read()
s=s.replace("                if stalled > 20:","                if stalled > 200:")
s=s.replace("    def __init__(self, prob, batch: int = 100, k_nn: int = 10,\n                 max_checks: int = 40_000, grow: float = 1.0):",
            "    def __init__(self, prob, batch: int = 100, k_nn: int = 25,\n                 max_checks: int = 40_000, trace_every: int = 0):")
s=s.replace("        self.batches = 0\n        self._cap = 4096","        self.batches = 0\n        self.trace_every = trace_every\n        self.trace: List[tuple] = []\n        self._cap = 4096")
s=s.replace("            if self.prob.state_checks == before:","            if self.trace_every and self.batches % self.trace_every == 0:\n                self.trace.append((self.batches, self.c_best))\n            if self.prob.state_checks == before:")
open(p,"w",encoding="utf-8").write(s)
print("patched")

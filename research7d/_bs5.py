p="bitstar.py"
s=open(p,encoding="utf-8").read()

# track connected vertices so every sample can attach to the tree
s=s.replace('''        self._tree = None
        self._tree_len = -1''','''        self._tree = None
        self._tree_len = -1
        self._connected: List[int] = []''')

s=s.replace('''    def _rebuild_tree(self) -> None:''','''    def _attach(self, i: int) -> None:
        """Push the edge from the nearest *connected* vertex to sample i.

        Without this, a batch of fresh samples only ever proposes edges between
        each other (all with g = inf), the queue drains without a single
        collision check, and the batch loop never terminates.  Standard BIT*
        gets this for free because samples join the graph only once connected;
        with eager vertices it has to be done explicitly.
        """
        if not self._connected:
            return
        C = self._Q[self._connected]
        d = np.linalg.norm(C - self.vertices[i].q, axis=1)
        j = self._connected[int(np.argmin(d))]
        self._push(j, i)

    def _rebuild_tree(self) -> None:''')

s=s.replace('''            for i in new:
                for j in self._neighbours(i, self.k_nn):
                    self._push(j, i)
                    self._push(i, j)''','''            for i in new:
                self._attach(i)
                for j in self._neighbours(i, self.k_nn):
                    self._push(j, i)
                    self._push(i, j)''')

s=s.replace('''                vb.parent = a
                vb.g = va.g + c
                va.children.append(b)''','''                vb.parent = a
                vb.g = va.g + c
                va.children.append(b)
                if vb.g < math.inf and b not in self._connected:
                    self._connected.append(b)''')

s=s.replace('''        s = self._add(self.start)
        self.vertices[s].g = 0.0''','''        s = self._add(self.start)
        self.vertices[s].g = 0.0
        self._connected = [s]''')

# hard safety: stop if no progress for many batches
s=s.replace('''        while self.prob.state_checks - base_checks < self.max_checks:
            self.batches += 1''','''        stalled = 0
        while self.prob.state_checks - base_checks < self.max_checks:
            before = self.prob.state_checks
            self.batches += 1''')

s=s.replace('''            # process queue''','''            # process queue''')

s=s.replace('''                for j in self._neighbours(b, self.k_nn):
                    self._push(b, j)
                    self._push(j, b)''','''                for j in self._neighbours(b, self.k_nn):
                    self._push(b, j)
                    self._push(j, b)

            if self.prob.state_checks == before:
                stalled += 1
                if stalled > 20:
                    break
            else:
                stalled = 0''')
open(p,"w",encoding="utf-8").write(s)
print("patched")

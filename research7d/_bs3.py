p="bitstar.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    def _neighbours(self, i: int, k: int) -> List[int]:
        if self._n_vertices <= 1:
            return []
        if self._tree is None or self._tree_len != self._n_vertices:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self._Q[:self._n_vertices])
            self._tree_len = self._n_vertices
        kk = min(k + 1, self._n_vertices)''','''    def _rebuild_tree(self) -> None:
        """Rebuild the KD-tree once per batch (never per query)."""
        from scipy.spatial import cKDTree
        if self._n_vertices == 0:
            self._tree = None
            return
        self._tree = cKDTree(self._Q[:self._n_vertices])
        self._tree_len = self._n_vertices

    def _neighbours(self, i: int, k: int) -> List[int]:
        if self._n_vertices <= 1 or self._tree is None:
            return []
        kk = min(k + 1, self._n_vertices)''')
s=s.replace('''            new = [self._add(self.prob.random_state()) for _ in range(self.batch)]

            for i in new:''','''            new = [self._add(self.prob.random_state()) for _ in range(self.batch)]
            self._rebuild_tree()

            for i in new:''')
open(p,"w",encoding="utf-8").write(s)
print("patched")

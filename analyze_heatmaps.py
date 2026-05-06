"""Deep heatmap analysis with mask-aware metrics."""
import numpy as np, torch, os, sys, random, math
sys.path.insert(0, 'C:/Users/kohl/dg_rrt_star')
from utils.grid_map import GridMap
from utils.geometry import euclidean_distance
from utils.collision import is_collision_free_point, is_collision_free_edge
from models.diffusion import GaussianDiffusion
from models.unet_light import CondUNet
from planners.rrt_star_base import Node, RRTStarBase

device = torch.device('cuda')

# Load models
ckpt_new = torch.load('models/checkpoints_informed/model_final.pt', map_location=device, weights_only=False)
args_new = ckpt_new['args']
enc_n = [int(x) for x in args_new.get('enc_channels','32,64,128').split(',')]
model_new = CondUNet(time_dim=args_new.get('time_dim',128), enc_channels=enc_n).to(device)
model_new.load_state_dict(ckpt_new['model_state_dict'])
model_new.eval()
diff_new = GaussianDiffusion(num_timesteps=1000, device='cuda')

ckpt_old = torch.load('models/checkpoints/model_final.pt', map_location=device, weights_only=False)
args_old = ckpt_old['args']
enc_o = [int(x) for x in args_old.get('enc_channels','64,128,256').split(',')]
model_old = CondUNet(time_dim=args_old.get('time_dim',128), enc_channels=enc_o).to(device)
model_old.load_state_dict(ckpt_old['model_state_dict'])
model_old.eval()
diff_old = GaussianDiffusion(num_timesteps=1000, device='cuda')

print(f'NEW model enc_channels: {enc_n}  params: {sum(p.numel() for p in model_new.parameters()):,}')
print(f'OLD model enc_channels: {enc_o}  params: {sum(p.numel() for p in model_old.parameters()):,}')


@torch.no_grad()
def gen_hm(model, diffusion, start, goal, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    H, W = 20, 20
    cond = torch.tensor([[start[0]/W, start[1]/H, goal[0]/W, goal[1]/H]],
                        device=device, dtype=torch.float32)
    hm = diffusion.ddim_sample(model, (1,1,H,W), cond, steps=5, eta=0.0)
    hm = hm[0,0].cpu().numpy().astype(np.float32)
    hm = np.clip(hm, 0.0, None)
    hm /= hm.sum()
    return hm


def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True


# Informed RRT*
class InfRRT(RRTStarBase):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.c_best = float('inf')
        self._c_min = euclidean_distance(self.start, self.goal)
        self._xc = ((self.start[0]+self.goal[0])/2, (self.start[1]+self.goal[1])/2)
        self._th = math.atan2(self.goal[1]-self.start[1], self.goal[0]-self.start[0])

    def plan(self):
        bc = float('inf')
        bg = None
        for _ in range(self.max_iter):
            s = self._random_sample()
            n = self._nearest(self.nodes, s)
            from utils.geometry import steer
            np_ = steer(n.pt, s, self.max_step)
            if np_ == n.pt: continue
            if not is_collision_free_edge(n.pt, np_, self.grid_map): continue
            nn = Node(np_[0], np_[1], parent=n, cost=n.cost+euclidean_distance(n.pt, np_))
            nr = self._near_nodes(nn)
            self._choose_parent(nn, nr)
            self.nodes.append(nn)
            self._rewire(nn, nr)
            dg = euclidean_distance(nn.pt, self.goal)
            if dg < self.max_step and is_collision_free_edge(nn.pt, self.goal, self.grid_map):
                c = nn.cost + dg
                if c < bc:
                    bc = c
                    self.c_best = bc
                    bg = Node(self.goal[0], self.goal[1], parent=nn, cost=c)
        if bg:
            p = []
            cur = bg
            while cur:
                p.append((cur.x, cur.y))
                cur = cur.parent
            p.reverse()
            return p, bc
        return [], float('inf')

    def _random_sample(self):
        if self.c_best < float('inf') and random.random() < 0.5:
            pt = self._sample_ellipse()
            if pt: return pt
        return super()._random_sample()

    def _sample_ellipse(self):
        a1 = self.c_best/2
        a2 = math.sqrt(max(a1*a1 - (self._c_min/2)**2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random())
            angle = random.random()*2*math.pi
            ux, uy = r*math.cos(angle)*a1, r*math.sin(angle)*a2
            c, s = math.cos(self._th), math.sin(self._th)
            x, y = ux*c - uy*s + self._xc[0], ux*s + uy*c + self._xc[1]
            if is_collision_free_point(x, y, self.grid_map): return (x, y)
        return None


def disk_mask(path, radius=2.0, size=20):
    mask = np.zeros((size, size), dtype=np.float32)
    for px, py in path:
        yy, xx = np.meshgrid(np.arange(size, dtype=np.float32),
                             np.arange(size, dtype=np.float32), indexing='ij')
        dist2 = (xx-px)**2 + (yy-py)**2
        mask[dist2 <= radius*radius] = 1.0
    return mask


def analyze(mname, map_arr, start, goal):
    print(f"\n{'='*60}")
    print(f"MAP: {mname}")
    print(f"{'='*60}")

    gm = GridMap(map_arr)
    planner = InfRRT(gm, start, goal, max_iter=5000, max_step=2.0,
                     rewire_radius=5.0, goal_sample_rate=0.05)
    ref_path, ref_cost = planner.plan()
    print(f"Ref path: {len(ref_path)} pts, cost={ref_cost:.2f}")

    ref_mask = disk_mask(ref_path)
    mask_pct = ref_mask.sum()/400
    print(f"Ref mask coverage: {ref_mask.sum():.0f}/400 = {mask_pct:.1%}")

    for name, model, diffusion in [("NEW", model_new, diff_new), ("OLD", model_old, diff_old)]:
        hm = gen_hm(model, diffusion, start, goal)
        print(f"\n  {name} MODEL:")
        print(f"    min={hm.min():.6f}  max={hm.max():.6f}  mean={hm.mean():.6f}")
        print(f"    max/mean ratio: {hm.max()/hm.mean():.2f}x (uniform=1.0x)")

        # Mass concentration
        n10p = max(1, int(0.10*400))
        n20p = max(1, int(0.20*400))
        sorted_vals = np.sort(hm.ravel())[::-1]
        print(f"    Mass in top 10% pixels: {sorted_vals[:n10p].sum()/hm.sum():.1%}")
        print(f"    Mass in top 20% pixels: {sorted_vals[:n20p].sum()/hm.sum():.1%}")

        # Overlap with ref mask
        overlap = (hm * ref_mask).sum()
        print(f"    Heatmap mass on ref-mask: {overlap:.1%} (random={mask_pct:.1%})")

        # Correlation
        corr = np.corrcoef(hm.ravel(), ref_mask.ravel())[0, 1]
        print(f"    Pearson corr with ref-mask: {corr:+.4f}")

        # Precision/recall at various k
        sorted_idx = np.argsort(hm.ravel())[::-1]
        ref_flat = ref_mask.ravel() > 0
        for k_pct in [0.05, 0.10, 0.20, 0.30]:
            k = max(1, int(k_pct*400))
            top_k = np.zeros(400, dtype=bool)
            top_k[sorted_idx[:k]] = True
            prec = top_k[ref_flat].sum()/k
            rec = top_k[ref_flat].sum()/max(ref_flat.sum(), 1)
            print(f"    Top {k_pct:.0%} pixels: prec={prec:.3f}  recall={rec:.3f}")

        # New: standard deviation of hm as measure of "peakedness"
        print(f"    HM std: {hm.std():.6f} (uniform=0)")

    # Check variance across seeds
    print(f"\n  --- Variance across 10 seeds ---")
    for name, model, diffusion in [("NEW", model_new, diff_new), ("OLD", model_old, diff_old)]:
        hms = [gen_hm(model, diffusion, start, goal, seed=s) for s in range(10)]
        stacked = np.stack(hms)
        px_std = stacked.std(axis=0)
        print(f"    {name}: mean pixel std = {px_std.mean():.8f}  max = {px_std.max():.8f}")
        # Check if all are identical
        all_same = np.allclose(stacked[0], stacked[1:], rtol=1e-6)
        print(f"    All 10 identical: {all_same}")


# narrow_passage
m1 = np.zeros((20, 20), dtype=bool)
_wall_h(m1, row=5, gap_col=7, gap_width=3)
_wall_h(m1, row=10, gap_col=12, gap_width=2)
_wall_h(m1, row=15, gap_col=6, gap_width=3)
analyze("narrow_passage", m1, (3.0, 2.0), (17.0, 18.0))

# extreme_narrow
ch_cols = [3, 6, 9, 12, 15, 17]
m2 = np.ones((20, 20), dtype=bool)
for i, c in enumerate(ch_cols):
    if i % 2 == 0:
        for r in range(1, 19): m2[r, c] = False
    else:
        for r in range(18, 0, -1): m2[r, c] = False
for c in range(ch_cols[0], ch_cols[-1]+1):
    if c not in ch_cols:
        m2[1, c] = False
        m2[18, c] = False
analyze("extreme_narrow", m2, (float(ch_cols[0]), 1.0), (float(ch_cols[-1]), 18.0))

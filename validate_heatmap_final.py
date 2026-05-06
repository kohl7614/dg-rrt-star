"""Comprehensive heatmap validation: UNet_Medium direct regression vs Gaussian ground truth.

Paper-specified pipeline:
1. Load 32x32 obstacle map
2. UNet_Medium forward pass → logits
3. Sigmoid → [0,1] heatmap
4. Bilinear resize to match output resolution
5. NO post-processing (no skeletonization, no normalization beyond sigmoid)

Ground truth: Informed RRT* path → K=20 points → Gaussian disk mask (sigma=1.0, clip [0,1])
"""

from __future__ import annotations

import math, os, random, sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.grid_map import GridMap
from utils.collision import is_collision_free_edge, is_collision_free_point
from utils.geometry import euclidean_distance, steer
from planners.rrt_star_base import Node, RRTStarBase
from models.unet_32 import UNet_Medium

Point = Tuple[float, float]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REPO = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(REPO, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ======================================================================
# Map definitions (exact match with paper)
# ======================================================================

def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True

def build_maps_20():
    maps = {}
    m1 = np.zeros((20, 20), dtype=bool)
    _wall_h(m1, 5, 7, 3)
    _wall_h(m1, 10, 12, 2)
    _wall_h(m1, 15, 6, 3)
    maps["narrow_passage"] = (m1, (3.0, 2.0), (17.0, 18.0))
    m2 = np.zeros((20, 20), dtype=bool)
    _wall_h(m2, 3, 14, 3)
    _wall_h(m2, 7, 3, 3)
    _wall_h(m2, 11, 14, 3)
    _wall_h(m2, 16, 5, 3)
    maps["maze"] = (m2, (2.0, 2.0), (18.0, 18.0))
    ch = [3, 6, 9, 12, 15, 17]
    m3 = np.ones((20, 20), dtype=bool)
    for i, c in enumerate(ch):
        if i % 2 == 0:
            for r in range(1, 19): m3[r, c] = False
        else:
            for r in range(18, 0, -1): m3[r, c] = False
    for c in range(ch[0], ch[-1] + 1):
        if c not in ch:
            m3[1, c] = False
            m3[18, c] = False
    maps["extreme_narrow"] = (m3, (float(ch[0]), 1.0), (float(ch[-1]), 18.0))
    return maps

def upsample_map(m, size=32):
    out = np.zeros((size, size), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            sy = min(int(y / size * 20), 19)
            sx = min(int(x / size * 20), 19)
            out[y, x] = 1.0 if m[sy, sx] else 0.0
    return out

# ======================================================================
# Gaussian ground truth mask (Formula 3, paper 2.5)
# ======================================================================

def gaussian_path_mask(path_pts, size=32, sigma=1.0):
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32),
                         np.arange(size, dtype=np.float32), indexing="ij")
    mask = np.zeros((size, size), dtype=np.float32)
    for px, py in path_pts:
        gx = px / 20.0 * (size - 1)
        gy = py / 20.0 * (size - 1)
        d2 = (xx - gx) ** 2 + (yy - gy) ** 2
        mask += np.exp(-d2 / (2 * sigma * sigma))
    return np.clip(mask, 0.0, 1.0).astype(np.float32)

def uniform_sample_path(path, n_pts=20):
    if len(path) < 2:
        return path * n_pts
    seg_lens = [euclidean_distance(path[i], path[i+1]) for i in range(len(path)-1)]
    total = sum(seg_lens)
    if total < 1e-6:
        return [path[0]] * n_pts
    pts = []
    for j in range(n_pts):
        target = j / (n_pts - 1) * total if n_pts > 1 else 0.0
        cum = 0.0
        for i, sl in enumerate(seg_lens):
            if cum + sl >= target or i == len(seg_lens) - 1:
                t = (target - cum) / sl if sl > 1e-12 else 0.0
                t = max(0.0, min(1.0, t))
                x = path[i][0] + t * (path[i+1][0] - path[i][0])
                y = path[i][1] + t * (path[i+1][1] - path[i][1])
                pts.append((float(x), float(y)))
                break
            cum += sl
    return pts

# ======================================================================
# Informed RRT* for ground truth path
# ======================================================================

class InformedRRTStar(RRTStarBase):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.c_best = float("inf")
        self._c_min = euclidean_distance(self.start, self.goal)
        self._xc = ((self.start[0]+self.goal[0])/2, (self.start[1]+self.goal[1])/2)
        self._th = math.atan2(self.goal[1]-self.start[1], self.goal[0]-self.start[0])

    def plan(self):
        bc = float("inf"); bg = None
        for _ in range(self.max_iter):
            s = self._random_sample()
            n = self._nearest(self.nodes, s)
            np_ = steer(n.pt, s, self.max_step)
            if np_ == n.pt: continue
            if not is_collision_free_edge(n.pt, np_, self.grid_map): continue
            nn = Node(np_[0], np_[1], parent=n, cost=n.cost+euclidean_distance(n.pt, np_))
            nr = self._near_nodes(nn); self._choose_parent(nn, nr)
            self.nodes.append(nn); self._rewire(nn, nr)
            dg = euclidean_distance(nn.pt, self.goal)
            if dg < self.max_step and is_collision_free_edge(nn.pt, self.goal, self.grid_map):
                c = nn.cost + dg
                if c < bc: bc = c; self.c_best = bc
                bg = Node(self.goal[0], self.goal[1], parent=nn, cost=c)
        if bg:
            p = []; cur = bg
            while cur: p.append((cur.x, cur.y)); cur = cur.parent
            p.reverse(); return p, bc
        return [], float("inf")

    def _random_sample(self):
        if self.c_best < float("inf") and random.random() < 0.5:
            pt = self._sample_ellipse()
            if pt is not None: return pt
        return super()._random_sample()

    def _sample_ellipse(self):
        a1 = self.c_best/2; a2 = math.sqrt(max(a1*a1-(self._c_min/2)**2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random()); angle = random.random()*2*math.pi
            ux, uy = r*math.cos(angle)*a1, r*math.sin(angle)*a2
            c, s = math.cos(self._th), math.sin(self._th)
            x, y = ux*c-uy*s+self._xc[0], ux*s+uy*c+self._xc[1]
            if is_collision_free_point(x, y, self.grid_map): return (x, y)
        return None

# ======================================================================
# Model inference (paper Section 2.5 pipeline)
# ======================================================================

@torch.no_grad()
def predict_heatmap(model, obs_map_20, start, goal, size=32):
    """Paper pipeline: upsample map → UNet forward → sigmoid → bilinear resize."""
    obs_32 = upsample_map(obs_map_20, size)
    obs_t = torch.from_numpy(obs_32).float().unsqueeze(0).unsqueeze(0).to(DEVICE)

    has_cond = model.use_condition and model.cond_film is not None
    if has_cond:
        H, W = obs_map_20.shape
        cond = torch.tensor([[
            start[0] / W, start[1] / H,
            goal[0] / W, goal[1] / H,
        ]], device=DEVICE, dtype=torch.float32)
        logits = model(obs_t, cond)
    else:
        logits = model(obs_t)

    hm_32 = torch.sigmoid(logits)
    hm = F.interpolate(hm_32, size=(20, 20), mode="bilinear", align_corners=False)
    hm = hm[0, 0].cpu().numpy().astype(np.float32)
    return np.clip(hm, 0.0, 1.0)

# ======================================================================
# Metrics
# ======================================================================

def dice_coefficient(pred, target, smooth=1.0):
    pred_bin = (pred > 0.5).astype(np.float32)
    target_bin = (target > 0.5).astype(np.float32)
    intersection = (pred_bin * target_bin).sum()
    return (2.0 * intersection + smooth) / (pred_bin.sum() + target_bin.sum() + smooth)

def compute_metrics(hm_pred, hm_true, obs_map):
    mae = np.abs(hm_pred - hm_true).mean()
    dice = dice_coefficient(hm_pred, hm_true)
    corr = np.corrcoef(hm_pred.ravel(), hm_true.ravel())[0, 1]

    # Path core analysis
    path_mask = hm_true > 0.5
    non_path_mask = (hm_true < 0.1) & (~obs_map)
    path_pixels = hm_pred[path_mask]
    non_path_pixels = hm_pred[non_path_mask] if non_path_mask.sum() > 0 else np.array([0])

    path_mean = path_pixels.mean() if len(path_pixels) > 0 else 0.0
    non_path_mean = non_path_pixels.mean() if len(non_path_pixels) > 0 else 0.0

    return {
        "dice": float(dice),
        "mae": float(mae),
        "pearson_corr": float(corr),
        "path_core_mean": float(path_mean),
        "non_path_mean": float(non_path_mean),
        "hm_pred_mean": float(hm_pred.mean()),
        "hm_pred_max": float(hm_pred.max()),
        "hm_true_mean": float(hm_true.mean()),
        "hm_true_max": float(hm_true.max()),
    }

# ======================================================================
# Main
# ======================================================================

def main():
    print(f"Device: {DEVICE}")
    print("=" * 60)

    # Load model
    model_path = os.path.join(REPO, "models", "final_32", "model_best.pt")
    print(f"Loading model: {model_path}")
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    has_cond = "cond_film.mlp.0.weight" in ckpt["model_state_dict"]
    model = UNet_Medium(in_channels=1, out_channels=1, use_condition=has_cond).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,}  has_cond: {has_cond}")
    print(f"  Epoch: {ckpt.get('epoch', 'unknown')}")

    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    maps_20 = build_maps_20()
    all_metrics = {}

    # Prepare figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.patch.set_facecolor("white")

    for idx, (mname, (marr, start, goal)) in enumerate(maps_20.items()):
        print(f"\n{'='*60}")
        print(f"MAP: {mname}")
        print(f"  Obstacles: {marr.sum()}/{400} cells")
        print(f"  Start: {start}  Goal: {goal}")

        # Ground truth path via Informed RRT*
        gm = GridMap(marr)
        planner = InformedRRTStar(gm, start, goal, max_iter=5000, max_step=2.0,
                                  rewire_radius=5.0, goal_sample_rate=0.05)
        ref_path, ref_cost = planner.plan()
        print(f"  Ref path: {len(ref_path)} waypoints, cost={ref_cost:.2f}")

        # Generate ground truth mask
        sampled = uniform_sample_path(ref_path, n_pts=20)
        hm_true = gaussian_path_mask(sampled, size=32, sigma=1.0)
        hm_true_20 = gaussian_path_mask(sampled, size=20, sigma=1.0)
        print(f"  GT mask: mean={hm_true.mean():.4f}, max={hm_true.max():.2f}, "
              f">0.5={(hm_true>0.5).mean():.2%}")

        # Predict heatmap
        hm_pred_raw = predict_heatmap(model, marr, start, goal, size=32)
        print(f"  Pred raw: mean={hm_pred_raw.mean():.4f}, max={hm_pred_raw.max():.4f}, "
              f">0.5={(hm_pred_raw>0.5).mean():.2%}")

        # Normalize prediction for sampling (as planner does)
        hm_pred_norm = hm_pred_raw / hm_pred_raw.sum() if hm_pred_raw.sum() > 1e-12 else hm_pred_raw
        print(f"  Pred norm: mean={hm_pred_norm.mean():.6f}, max={hm_pred_norm.max():.6f}")

        # Metrics
        metrics = compute_metrics(hm_pred_raw, hm_true_20, marr)
        all_metrics[mname] = metrics
        print(f"  Dice={metrics['dice']:.4f}  MAE={metrics['mae']:.4f}  Corr={metrics['pearson_corr']:.4f}")
        print(f"  Path core mean={metrics['path_core_mean']:.4f}  Non-path mean={metrics['non_path_mean']:.4f}")

        # Plot
        ax_pred = axes[0, idx]
        ax_true = axes[1, idx]

        titles = {"narrow_passage": "Narrow Passage", "maze": "Maze",
                   "extreme_narrow": "Extreme Narrow"}

        # Obstacle overlay helper
        obs_alpha = marr.astype(np.float32)

        for ax, hm, label in [(ax_pred, hm_pred_raw, "Predicted"), (ax_true, hm_true_20, "Ground Truth")]:
            ax.clear()
            ax.imshow(marr.T, cmap="gray_r", origin="lower", extent=[0, 20, 0, 20], alpha=0.4)
            im = ax.imshow(hm.T, cmap="hot", origin="lower", extent=[0, 20, 0, 20],
                          alpha=0.75, vmin=0, vmax=1)
            ax.scatter([start[0]], [start[1]], c="lime", s=80, marker="*",
                      edgecolors="black", linewidths=0.5, zorder=5)
            ax.scatter([goal[0]], [goal[1]], c="cyan", s=80, marker="X",
                      edgecolors="black", linewidths=0.5, zorder=5)
            if len(ref_path) >= 2:
                px, py = zip(*ref_path)
                ax.plot(px, py, "c-", linewidth=1.5, alpha=0.6, label="Informed RRT* path")
            ax.set_xlim(0, 20); ax.set_ylim(0, 20)
            ax.set_title(f"{titles[mname]} - {label}", fontsize=11, fontweight="bold")
            ax.set_aspect("equal")

    # Overall title
    fig.suptitle("Figure 5: DG-RRT* Predicted Heatmaps (top) vs. Ground Truth Gaussian Masks (bottom)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = os.path.join(OUT_DIR, "figure5_heatmap_comparison.png")
    fig.savefig(out_path, dpi=200, facecolor="white", edgecolor="none")
    out_pdf = os.path.join(OUT_DIR, "figure5_heatmap_comparison.pdf")
    fig.savefig(out_pdf, dpi=200, facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"\nFigure saved: {out_path}")
    print(f"Figure saved: {out_pdf}")

    # Summary report
    print("\n" + "=" * 60)
    print("QUANTITATIVE VALIDATION REPORT")
    print("=" * 60)
    all_pass = True
    for mname, m in all_metrics.items():
        dice_ok = m["dice"] >= 0.85
        mae_ok = m["mae"] <= 0.05
        path_ok = m["path_core_mean"] >= 0.8
        nonpath_ok = m["non_path_mean"] <= 0.2
        map_pass = dice_ok and mae_ok and path_ok and nonpath_ok
        if not map_pass:
            all_pass = False
        status = "PASS" if map_pass else "FAIL"
        print(f"\n{mname}: [{status}]")
        print(f"  Dice={m['dice']:.4f} (threshold>=0.85) {'OK' if dice_ok else 'FAIL'}")
        print(f"  MAE={m['mae']:.4f} (threshold<=0.05) {'OK' if mae_ok else 'FAIL'}")
        print(f"  Path core={m['path_core_mean']:.4f} (threshold>=0.8) {'OK' if path_ok else 'FAIL'}")
        print(f"  Non-path={m['non_path_mean']:.4f} (threshold<=0.2) {'OK' if nonpath_ok else 'FAIL'}")

    if all_pass:
        print("\nALL HEATMAPS PASS VALIDATION.")
    else:
        print("\nSOME HEATMAPS FAIL VALIDATION. See details above.")

    # Save metrics
    import json
    metrics_path = os.path.join(OUT_DIR, "heatmap_metrics.json")
    serializable = {}
    for k, v in all_metrics.items():
        serializable[k] = {kk: float(vv) for kk, vv in v.items()}
    with open(metrics_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Metrics saved: {metrics_path}")

if __name__ == "__main__":
    main()

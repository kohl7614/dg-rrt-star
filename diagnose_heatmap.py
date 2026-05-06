"""Diagnose diffusion heatmap quality: old vs new model on hard maps.

Generates 20 heatmaps per model per map, computes information-content metrics,
and saves overlay visualisations to ``debug_heatmaps/``.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.grid_map import GridMap
from utils.collision import is_collision_free_edge
from utils.geometry import euclidean_distance
from models.diffusion import GaussianDiffusion
from models.unet_light import CondUNet

Point = Tuple[float, float]

# ======================================================================
# Config
# ======================================================================

MAP_DEFS = {
    "narrow_passage": {
        "array": None,  # built below
        "start": (3.0, 2.0),
        "goal": (17.0, 18.0),
    },
    "extreme_narrow": {
        "array": None,
        "start": (3.0, 1.0),
        "goal": (17.0, 18.0),
    },
}

MODEL_NEW = "models/checkpoints_informed/model_final.pt"
MODEL_OLD = "models/checkpoints/model_final.pt"
DDIM_STEPS = 5
N_HEATMAPS = 20
SEED = 42
OUT_DIR = "debug_heatmaps"


def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True


def build_maps():
    # narrow_passage
    m1 = np.zeros((20, 20), dtype=bool)
    _wall_h(m1, row=5, gap_col=7, gap_width=3)
    _wall_h(m1, row=10, gap_col=12, gap_width=2)
    _wall_h(m1, row=15, gap_col=6, gap_width=3)
    MAP_DEFS["narrow_passage"]["array"] = m1

    # extreme_narrow
    ch_cols = [3, 6, 9, 12, 15, 17]
    m2 = np.ones((20, 20), dtype=bool)
    for i, c in enumerate(ch_cols):
        if i % 2 == 0:
            for r in range(1, 19):
                m2[r, c] = False
        else:
            for r in range(18, 0, -1):
                m2[r, c] = False
    for c in range(ch_cols[0], ch_cols[-1] + 1):
        if c not in ch_cols:
            m2[1, c] = False
            m2[18, c] = False
    MAP_DEFS["extreme_narrow"]["array"] = m2


def load_model(model_path: str, device: torch.device):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    time_dim = ckpt_args.get("time_dim", 128)
    enc_str = ckpt_args.get("enc_channels", "32,64,128")
    enc_channels = [int(x) for x in enc_str.split(",")]
    model = CondUNet(time_dim=time_dim, enc_channels=enc_channels).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    diffusion = GaussianDiffusion(num_timesteps=1000, device=str(device))
    return model, diffusion


@torch.no_grad()
def generate_heatmaps(
    model: CondUNet,
    diffusion: GaussianDiffusion,
    map_arr: np.ndarray,
    start: Point,
    goal: Point,
    device: torch.device,
    n: int = 20,
    ddim_steps: int = 5,
) -> List[np.ndarray]:
    """Generate *n* independent heatmaps for the same condition."""
    H, W = map_arr.shape
    cond = torch.tensor([[
        start[0] / W, start[1] / H, goal[0] / W, goal[1] / H,
    ]], device=device, dtype=torch.float32)

    heatmaps = []
    for _ in range(n):
        shape = (1, 1, H, W)
        hm_tensor = diffusion.ddim_sample(model, shape, cond, steps=ddim_steps, eta=0.0)
        hm = hm_tensor[0, 0].cpu().numpy().astype(np.float32)
        hm = np.clip(hm, 0.0, None)
        s = hm.sum()
        if s > 1e-12:
            hm = hm / s
        else:
            hm[:] = 1.0 / (H * W)
        heatmaps.append(hm)
    return heatmaps


def compute_informed_path(map_arr, start, goal, max_iter=5000):
    """Run Informed RRT* to get a reference optimal-ish path."""
    import random, math
    from planners.rrt_star_base import Node, RRTStarBase
    from utils.collision import is_collision_free_point

    class _Informed(RRTStarBase):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.c_best = float("inf")
            self._c_min = euclidean_distance(self.start, self.goal)
            self._x_center = ((self.start[0]+self.goal[0])/2, (self.start[1]+self.goal[1])/2)
            self._theta = math.atan2(self.goal[1]-self.start[1], self.goal[0]-self.start[0])

        def plan(self):
            best_cost = float("inf")
            best_goal = None
            for _ in range(self.max_iter):
                sample = self._random_sample()
                nearest = self._nearest(self.nodes, sample)
                from utils.geometry import steer
                new_pt = steer(nearest.pt, sample, self.max_step)
                if new_pt == nearest.pt:
                    continue
                if not is_collision_free_edge(nearest.pt, new_pt, self.grid_map):
                    continue
                new_node = Node(new_pt[0], new_pt[1], parent=nearest,
                                cost=nearest.cost + euclidean_distance(nearest.pt, new_pt))
                near_nodes = self._near_nodes(new_node)
                self._choose_parent(new_node, near_nodes)
                self.nodes.append(new_node)
                self._rewire(new_node, near_nodes)
                dg = euclidean_distance(new_node.pt, self.goal)
                if dg < self.max_step and is_collision_free_edge(new_node.pt, self.goal, self.grid_map):
                    c = new_node.cost + dg
                    if c < best_cost:
                        best_cost = c
                        self.c_best = best_cost
                        best_goal = Node(self.goal[0], self.goal[1], parent=new_node, cost=c)
            if best_goal is not None:
                path = []
                cur = best_goal
                while cur is not None:
                    path.append((cur.x, cur.y))
                    cur = cur.parent
                path.reverse()
                return path, best_cost
            return [], float("inf")

        def _random_sample(self):
            if self.c_best < float("inf") and random.random() < 0.5:
                pt = self._sample_ellipse()
                if pt is not None:
                    return pt
            return super()._random_sample()

        def _sample_ellipse(self):
            a1 = self.c_best / 2
            a2 = math.sqrt(max(a1*a1 - (self._c_min/2)**2, 1e-12))
            for _ in range(100):
                r = math.sqrt(random.random())
                angle = random.random()*2*math.pi
                ux, uy = r*math.cos(angle)*a1, r*math.sin(angle)*a2
                c, s = math.cos(self._theta), math.sin(self._theta)
                x, y = ux*c - uy*s + self._x_center[0], ux*s + uy*c + self._x_center[1]
                if is_collision_free_point(x, y, self.grid_map):
                    return (x, y)
            return None

    gm = GridMap(map_arr)
    planner = _Informed(gm, start, goal, max_iter=max_iter, max_step=2.0,
                        rewire_radius=5.0, goal_sample_rate=0.05)
    path, cost = planner.plan()
    return path, cost


def hausdorff_distance(set_a: np.ndarray, set_b: np.ndarray) -> float:
    """One-sided Hausdorff: max_{a in A} min_{b in B} dist(a,b)."""
    if len(set_a) == 0 or len(set_b) == 0:
        return float("nan")
    # For each point in A, find min distance to any point in B
    dists = np.sqrt(((set_a[:, None, :] - set_b[None, :, :]) ** 2).sum(axis=-1))
    return float(dists.min(axis=-1).max())


def compute_metrics(
    heatmaps: List[np.ndarray],
    map_arr: np.ndarray,
    start: Point,
    goal: Point,
    informed_path: List[Point],
) -> Dict:
    """Aggregate information-content metrics across all heatmaps."""
    # Reference: informed path as set of continuous points (interpolated)
    if len(informed_path) >= 2:
        path_pts = []
        for i in range(len(informed_path) - 1):
            seg_len = euclidean_distance(informed_path[i], informed_path[i + 1])
            n_interp = max(2, int(seg_len * 3))
            for j in range(n_interp):
                t = j / (n_interp - 1)
                x = informed_path[i][0] + t * (informed_path[i+1][0] - informed_path[i][0])
                y = informed_path[i][1] + t * (informed_path[i+1][1] - informed_path[i][1])
                path_pts.append((x, y))
        path_arr = np.array(path_pts)
    else:
        path_arr = np.array(informed_path)

    # Start-goal line
    sg_line = np.array([[start[0], start[1]], [goal[0], goal[1]]])

    narrowness = []       # fraction of pixels > 0.5*max
    hausdorff_vals = []   # Hausdorff: hotspot -> informed path
    centroid_dist = []    # centroid to start-goal line distance
    hotspot_coverage = [] # what fraction of map is in the hotspot

    H, W = map_arr.shape
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")

    for hm in heatmaps:
        threshold = 0.5 * hm.max()
        hotspot = hm > threshold
        frac = hotspot.sum() / (H * W)
        narrowness.append(frac)

        # Hotspot pixel coordinates
        hotspot_coords = np.argwhere(hotspot)  # (N, 2) in (row, col) = (y, x)
        if len(hotspot_coords) > 0:
            hotspot_xy = hotspot_coords[:, ::-1].astype(np.float64)  # (N, 2) in (x, y)
            hd = hausdorff_distance(hotspot_xy, path_arr)
            hausdorff_vals.append(hd)

            # Centroid
            cx, cy = hotspot_xy.mean(axis=0)
            # Distance from centroid (cx,cy) to line start->goal
            dx = goal[0] - start[0]
            dy = goal[1] - start[1]
            seg2 = dx*dx + dy*dy
            if seg2 > 1e-12:
                t = max(0, min(1, ((cx-start[0])*dx + (cy-start[1])*dy) / seg2))
                proj_x = start[0] + t*dx
                proj_y = start[1] + t*dy
                cd = np.sqrt((cx-proj_x)**2 + (cy-proj_y)**2)
                centroid_dist.append(cd)
        else:
            hausdorff_vals.append(float("nan"))
            centroid_dist.append(float("nan"))

    return {
        "narrowness_mean": float(np.mean(narrowness)),
        "narrowness_std": float(np.std(narrowness)),
        "hausdorff_mean": float(np.nanmean(hausdorff_vals)) if hausdorff_vals else float("nan"),
        "hausdorff_std": float(np.nanstd(hausdorff_vals)) if hausdorff_vals else float("nan"),
        "centroid_dist_mean": float(np.nanmean(centroid_dist)) if centroid_dist else float("nan"),
        "centroid_dist_std": float(np.nanstd(centroid_dist)) if centroid_dist else float("nan"),
        "narrowness_raw": narrowness,
        "hausdorff_raw": hausdorff_vals,
        "centroid_dist_raw": centroid_dist,
    }


def plot_overlays(heatmaps, map_arr, start, goal, informed_path, model_name, mname, out_dir):
    """Save first 12 heatmaps as overlay figures."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.ravel()

    for i in range(min(12, len(heatmaps))):
        ax = axes[i]
        hm = heatmaps[i]
        # Obstacles
        ax.imshow(map_arr.T, cmap="gray_r", origin="lower", extent=[0, 20, 0, 20], alpha=0.5)
        # Heatmap overlay
        ax.imshow(hm.T, cmap="hot", origin="lower", extent=[0, 20, 0, 20], alpha=0.6, vmin=0, vmax=hm.max())
        # Informed path
        if len(informed_path) >= 2:
            px, py = zip(*informed_path)
            ax.plot(px, py, "c-", linewidth=2, label="Informed path")
        # Start/goal
        ax.scatter([start[0]], [start[1]], c="green", s=60, marker="*", edgecolors="black", zorder=5)
        ax.scatter([goal[0]], [goal[1]], c="blue", s=60, marker="X", edgecolors="black", zorder=5)
        # 0.5*max contour
        threshold = 0.5 * hm.max()
        cs = ax.contour(np.arange(0.5, 20, 1), np.arange(0.5, 20, 1),
                        hm.T, levels=[threshold], colors="yellow", linewidths=1)
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 20)
        ax.set_title(f"#{i+1}  hotspot={hm.max():.1e}", fontsize=8)
        ax.axis("off")

    fig.suptitle(f"{model_name} — {mname}  (DDIM steps={DDIM_STEPS})", fontsize=12)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"overlay_{model_name.replace(' ','_')}.png"), dpi=150)
    plt.close(fig)

    # Also a summary figure: mean heatmap + std heatmap
    stacked = np.stack(heatmaps, axis=0)
    mean_hm = stacked.mean(axis=0)
    std_hm = stacked.std(axis=0)

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.imshow(map_arr.T, cmap="gray_r", origin="lower", extent=[0, 20, 0, 20], alpha=0.4)
    ax1.imshow(mean_hm.T, cmap="hot", origin="lower", extent=[0, 20, 0, 20], alpha=0.7)
    ax1.set_title(f"Mean heatmap ({model_name})")
    if len(informed_path) >= 2:
        ax1.plot(*zip(*informed_path), "c-", linewidth=2)

    ax2.imshow(map_arr.T, cmap="gray_r", origin="lower", extent=[0, 20, 0, 20], alpha=0.4)
    im = ax2.imshow(std_hm.T, cmap="viridis", origin="lower", extent=[0, 20, 0, 20], alpha=0.7)
    ax2.set_title(f"Heatmap std-dev ({model_name})")
    plt.colorbar(im, ax=ax2, fraction=0.046)
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, f"mean_std_{model_name.replace(' ','_')}.png"), dpi=150)
    plt.close(fig2)


# ======================================================================
# Main
# ======================================================================

def main():
    build_maps()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load models
    print(f"Loading new model: {MODEL_NEW}")
    model_new, diff_new = load_model(MODEL_NEW, device)
    print(f"Loading old model: {MODEL_OLD}")
    model_old, diff_old = load_model(MODEL_OLD, device)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    all_metrics = {}

    for mname, mdef in MAP_DEFS.items():
        map_arr = mdef["array"]
        start = mdef["start"]
        goal = mdef["goal"]
        print(f"\n{'='*60}")
        print(f"Map: {mname}")
        print(f"{'='*60}")

        # Reference path via Informed RRT*
        print("  Computing Informed RRT* reference path ...")
        ref_path, ref_cost = compute_informed_path(map_arr, start, goal, max_iter=5000)
        print(f"  Reference path: {len(ref_path)} waypoints, cost={ref_cost:.2f}")

        all_metrics[mname] = {}

        for model_name, model, diffusion in [
            ("new_model", model_new, diff_new),
            ("old_model", model_old, diff_old),
        ]:
            print(f"\n  --- {model_name} ---")
            out_dir = os.path.join(OUT_DIR, mname)
            os.makedirs(out_dir, exist_ok=True)

            print(f"  Generating {N_HEATMAPS} heatmaps ...")
            heatmaps = generate_heatmaps(model, diffusion, map_arr, start, goal, device, n=N_HEATMAPS, ddim_steps=DDIM_STEPS)
            print(f"    Heatmap max values: min={min(h.max() for h in heatmaps):.4f}  "
                  f"mean={np.mean([h.max() for h in heatmaps]):.4f}  "
                  f"max={max(h.max() for h in heatmaps):.4f}")

            print(f"  Computing metrics ...")
            metrics = compute_metrics(heatmaps, map_arr, start, goal, ref_path)
            all_metrics[mname][model_name] = metrics

            # Print key metrics
            print(f"    Narrowness (frac > 0.5*max):  mean={metrics['narrowness_mean']:.4f}  "
                  f"std={metrics['narrowness_std']:.4f}")
            print(f"    Hausdorff (hotspot->path):    mean={metrics['hausdorff_mean']:.2f}  "
                  f"std={metrics['hausdorff_std']:.2f}")
            print(f"    Centroid->SG-line dist:       mean={metrics['centroid_dist_mean']:.2f}  "
                  f"std={metrics['centroid_dist_std']:.2f}")

            print(f"  Plotting overlays ...")
            plot_overlays(heatmaps, map_arr, start, goal, ref_path, model_name, mname, out_dir)

    # ==================================================================
    # Diagnostic report
    # ==================================================================
    print("\n" + "=" * 60)
    print("DIAGNOSTIC REPORT")
    print("=" * 60)

    for mname in MAP_DEFS:
        print(f"\n## {mname}")
        nm = all_metrics[mname]["new_model"]
        om = all_metrics[mname]["old_model"]

        n_frac = nm["narrowness_mean"]
        o_frac = om["narrowness_mean"]
        n_hd = nm["hausdorff_mean"]
        o_hd = om["hausdorff_mean"]
        n_cd = nm["centroid_dist_mean"]
        o_cd = om["centroid_dist_mean"]

        # Uniform distribution would be narrowness = 0.5 (half above 0.5*max)
        # since for uniform, max = 1/(H*W) = 1/400 = 0.0025, all pixels equal
        # Actually for uniform heatmap, max = mean = 1/400, so threshold = 0.5*max = 1/800,
        # and all pixels > 1/800, so narrowness = 1.0 (entire map).
        # For peaked distribution, narrowness should be small.

        uniform_ref = 1.0  # uniform gives fraction=1.0
        print(f"  New narrowness:  {n_frac:.3f}  |  Old: {o_frac:.3f}  (uniform=1.0, narrower=better)")
        print(f"  New Hausdorff:   {n_hd:.2f}  |  Old: {o_hd:.2f}  (lower=closer to optimal path)")
        print(f"  New centroid->SG:{n_cd:.2f}  |  Old: {o_cd:.2f}  (lower=on the straight line)")

        # Classification
        if n_frac > 0.5:
            diagnosis = "A: OUTPUT TOO SMOOTH — heatmap covers >50% of map, diffusion not concentrating. Try more DDIM steps or longer training."
        elif n_hd > 5.0:
            diagnosis = "B: OUTPUT IN WRONG REGION — heatmap is narrow but far from the optimal path. Model learned a biased prior from training data."
        elif n_frac > 0.2 and n_hd > 3.0:
            diagnosis = "C: COVERS ELLIPSE BUT NOT NARROWED — heatmap spans the informed region but lacks the progressive contraction. Needs more late-epoch training or higher guidance probability."
        else:
            diagnosis = "D: HEATMAP IS WELL-CONCENTRATED — narrow, on-target, close to optimal path."

        print(f"  => {diagnosis}")

    # Save metrics
    metrics_path = os.path.join(OUT_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        # Convert numpy types for JSON
        clean = {}
        for mname, models in all_metrics.items():
            clean[mname] = {}
            for mdl, mets in models.items():
                clean[mname][mdl] = {k: v for k, v in mets.items() if not k.endswith("_raw")}
        json.dump(clean, f, indent=2, default=str)
    print(f"\nMetrics saved to {metrics_path}")
    print("Done.")


if __name__ == "__main__":
    main()

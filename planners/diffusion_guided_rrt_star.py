"""Diffusion-guided RRT* with adaptive guidance probability.

The guidance probability starts low (*p_guidance_min*) and is
incrementally raised (up to *p_guidance_max*) each time a strictly
shorter path is discovered.  This prevents the agent from over-trusting
the heatmap before any path exists, then progressively relies on the
model as it proves useful.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import sys
import warnings
from typing import List, Optional, Tuple

import numpy as np
import torch

# -- repo root on path ---------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.collision import is_collision_free_edge, is_collision_free_point  # noqa
from utils.geometry import euclidean_distance, steer                      # noqa
from utils.grid_map import GridMap                                         # noqa
from models.diffusion import GaussianDiffusion                             # noqa
from models.unet_light import CondUNet as CondUNetLight                    # noqa
from models.unet import CondUNet as CondUNetUpgraded                       # noqa
from models.unet_32 import UNet_Medium                                     # noqa
from models.diffusion_unet import DiffusionUNet                            # noqa
from diffusion_utils import DiffusionUtils as DDPMUtils                    # noqa
from planners.rrt_star_base import RRTStarBase, Node, Point, Path          # noqa


class DiffusionGuidedRRTStar(RRTStarBase):
    """RRT* whose sampling distribution is biased by a trained diffusion model.

    Uses **adaptive guidance**: the probability of drawing from the
    model-generated heatmap starts at *p_guidance_min* and is increased
    by *p_guidance_gamma* each time a shorter path is found, up to
    *p_guidance_max*.

    Parameters
    ----------
    grid_map : GridMap
    start, goal : (float, float)
    model_path : str
        Path to a ``model_final.pt`` or ``ckpt_epoch_*.pt`` checkpoint.
    p_guidance : float
        Fixed guidance probability  (ignored when adaptive params are set;
        kept for backward compatibility).
    p_guidance_min : float
        Initial guidance probability (adaptive mode).
    p_guidance_max : float
        Upper bound for guidance probability.
    p_guidance_gamma : float
        Increment added to *current_p_guidance* each time a better path
        is discovered.
    cache_size : int
        Number of candidate points pre-generated per cache refresh.
    ddim_steps : int
        DDIM sampling steps for heatmap generation.
    device : str
        ``"cuda"``, ``"cpu"``, or ``"auto"``.
    **kwargs
        Forwarded to :class:`RRTStarBase` (``max_iter``, ``max_step``, …).
    """

    def __init__(
        self,
        grid_map: GridMap,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        model_path: str,
        p_guidance: float = 0.3,
        p_guidance_min: float = 0.3,
        p_guidance_max: float = 0.30,
        p_guidance_gamma: float = 0.01,
        cache_size: int = 200,
        ddim_steps: int = 5,
        device: str = "auto",
        **kwargs,
    ) -> None:
        super().__init__(grid_map, start, goal, **kwargs)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)

        # Adaptive guidance parameters
        self.p_guidance_min = p_guidance_min
        self.p_guidance_max = p_guidance_max
        self.p_guidance_gamma = p_guidance_gamma
        self.current_p_guidance = p_guidance_min
        # Keep _p_guidance for backward compatibility (used nowhere else)
        self._p_guidance = p_guidance

        self._cache_size = cache_size
        self._ddim_steps = ddim_steps

        # Statistics (reset each plan() call)
        self.guidance_samples_used = 0
        self.cache_refreshes = 0
        self.path_improvements = 0          # how many times p_guidance was raised
        self.best_cost_this_run: float = float("inf")

        # Diffusion components
        self.diffusion: Optional[GaussianDiffusion] = None
        self.model: Optional[CondUNet] = None
        self._direct_model: Optional[UNet_Medium] = None  # direct regression
        self._ddpm_model: Optional[DiffusionUNet] = None   # DDPM diffusion
        self._ddpm_utils: Optional[DDPMUtils] = None
        self._is_direct: bool = False
        self._is_ddpm: bool = False
        self._direct_has_cond: bool = False
        self._load_model(model_path)

        # Heatmap cache
        self.cache: List[Point] = []
        self.cache_condition_hash: int = -1

        # Informed ellipse state (for filtering diffusion samples)
        self.c_best: float = float("inf")
        self._c_min: float = euclidean_distance(self.start, self.goal)
        self._ellipse_center: Tuple[float, float] = (
            (self.start[0] + self.goal[0]) / 2.0,
            (self.start[1] + self.goal[1]) / 2.0,
        )
        self._ellipse_theta: float = math.atan2(
            self.goal[1] - self.start[1], self.goal[0] - self.start[0],
        )

    # ==================================================================
    # Model loading
    # ==================================================================

    def _load_model(self, model_path: str) -> None:
        """Load checkpoint (diffusion or direct regression) or fall back."""
        if not os.path.isfile(model_path):
            warnings.warn(
                f"Model checkpoint not found at '{model_path}'. "
                "Disabling diffusion guidance."
            )
            self.current_p_guidance = 0.0
            self.p_guidance_max = 0.0
            return

        try:
            ckpt = torch.load(model_path, map_location=self._device)
            state_dict = ckpt.get("model_state_dict", {})
            ckpt_args = ckpt.get("args", {})

            # Detect model type from state_dict keys
            has_cond = "cond_film.mlp.0.weight" in state_dict
            if "bottleneck_res.conv1.weight" in state_dict:
                # DDPM DiffusionUNet
                self._is_ddpm = True
                time_dim = ckpt_args.get("time_dim", 128)
                self._ddpm_model = DiffusionUNet(time_dim=time_dim).to(self._device)
                self._ddpm_model.load_state_dict(state_dict)
                self._ddpm_model.eval()
                self._ddpm_utils = DDPMUtils(T=ckpt_args.get("T", 500), device=str(self._device))
            elif "init_conv.0.weight" in state_dict and "time_emb" not in state_dict:
                # Direct regression model (UNet_Medium) — check for condition FiLM
                self._is_direct = True
                use_cond = "cond_film.mlp.0.weight" in state_dict
                self._direct_model = UNet_Medium(in_channels=1, out_channels=1,
                                                  use_condition=use_cond).to(self._device)
                self._direct_model.load_state_dict(state_dict)
                self._direct_model.eval()
                self._direct_has_cond = use_cond
            else:
                # Diffusion model (CondUNet variants)
                self._is_direct = False
                self.diffusion = GaussianDiffusion(
                    num_timesteps=1000, device=str(self._device)
                )
                time_dim = ckpt_args.get("time_dim", 128)
                enc_str = ckpt_args.get("enc_channels", "64,128,256")
                enc_channels = [int(x) for x in enc_str.split(",")]
                if len(enc_channels) >= 4:
                    self.model = CondUNetUpgraded(time_dim=time_dim, enc_channels=enc_channels)
                else:
                    self.model = CondUNetLight(time_dim=time_dim, enc_channels=enc_channels)
                self.model.load_state_dict(state_dict)
                self.model.to(self._device)
                self.model.eval()
        except Exception as exc:
            warnings.warn(
                f"Failed to load model from '{model_path}': {exc}. "
                "Disabling diffusion guidance."
            )
            self.current_p_guidance = 0.0
            self.p_guidance_max = 0.0
            self.model = None

    # ==================================================================
    # Condition hashing
    # ==================================================================

    def _compute_condition_hash(self) -> int:
        """Return an integer hash of the current (map, start, goal)."""
        h = hashlib.md5()
        h.update(self.grid_map.data.tobytes())
        h.update(np.array(self.start, dtype=np.float32).tobytes())
        h.update(np.array(self.goal, dtype=np.float32).tobytes())
        return int(h.hexdigest(), 16) & ((1 << 63) - 1)

    # ==================================================================
    # Heatmap post-processing
    # ==================================================================

    @staticmethod
    def _skeletonize_dilate(hm: np.ndarray, threshold: float = 0.5,
                            sigma: float = 1.0, radius: int = 2) -> np.ndarray:
        """Skeletonize + Gaussian dilate to sharpen heatmap corridors.

        Steps:
        1. Binarize at *threshold*
        2. Skeletonize via skimage (single-pixel width)
        3. Gaussian dilate with *sigma* and *radius*
        4. If skeleton is empty, return original heatmap unchanged
        """
        try:
            from skimage.morphology import skeletonize
            _has_skimage = True
        except ImportError:
            _has_skimage = False

        binary = (hm > threshold).astype(np.uint8)
        if binary.sum() < 2:
            return hm

        if _has_skimage:
            skeleton = skeletonize(binary).astype(np.float32)
        else:
            # NumPy fallback: keep only local-maxima pixels (ridge thinning)
            from scipy.ndimage import maximum_filter
            local_max = (hm >= maximum_filter(hm, size=3)) & (hm > threshold)
            skeleton = local_max.astype(np.float32)

        if skeleton.sum() < 1:
            return hm

        # Gaussian dilate: expand skeleton to wider corridor
        H, W = hm.shape
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32),
                             np.arange(W, dtype=np.float32), indexing="ij")
        dilated = np.zeros((H, W), dtype=np.float32)
        sy, sx = np.where(skeleton > 0)
        for py, px in zip(sy, sx):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    cy, cx = py + dy, px + dx
                    if 0 <= cy < H and 0 <= cx < W:
                        d2 = (cx - px) ** 2 + (cy - py) ** 2
                        val = math.exp(-d2 / (2.0 * sigma * sigma))
                        dilated[cy, cx] = max(dilated[cy, cx], val)

        return dilated.astype(np.float32)

    # ==================================================================
    # Heatmap generation
    # ==================================================================

    @torch.no_grad()
    def _generate_heatmap(self) -> np.ndarray:
        """Produce a (H, W) heatmap: direct regression or DDIM sampling."""
        H, W = self.grid_map.data.shape

        if self._is_ddpm and self._ddpm_model is not None:
            # DDPM: obstacle → resize → DDIM sample → sigmoid → resize back
            import torch.nn.functional as F
            obs = torch.from_numpy(self.grid_map.data.astype(np.float32))
            obs = obs.unsqueeze(0).unsqueeze(0).to(self._device)
            obs_32 = F.interpolate(obs, size=(32, 32), mode="nearest")
            shape = (1, 1, 32, 32)
            hm_32 = self._ddpm_utils.ddim_sample(
                self._ddpm_model, obs_32, shape, steps=self._ddim_steps, eta=0.5)
            hm_32 = torch.sigmoid(hm_32.clamp(-10.0, 10.0))
            hm = F.interpolate(hm_32, size=(H, W), mode="bilinear", align_corners=False)
            hm = hm[0, 0].cpu().numpy().astype(np.float32)
            hm = np.clip(hm, 0.0, None)
            s = hm.sum()
            if s > 1e-12:
                hm /= s
            else:
                hm[:] = 1.0 / (H * W)
            return hm

        if self._is_direct and self._direct_model is not None:
            # Direct regression: resize obstacle map → forward → sigmoid
            import torch.nn.functional as F
            obs = torch.from_numpy(self.grid_map.data.astype(np.float32))
            obs = obs.unsqueeze(0).unsqueeze(0).to(self._device)  # (1, 1, H, W)
            obs_32 = F.interpolate(obs, size=(32, 32), mode="nearest")

            # Pass start/goal condition if model supports it
            if self._direct_has_cond:
                cond_t = torch.tensor([[
                    self.start[0] / H, self.start[1] / H,
                    self.goal[0] / W, self.goal[1] / W,
                ]], device=self._device, dtype=torch.float32)
                logits = self._direct_model(obs_32, cond_t)
            else:
                logits = self._direct_model(obs_32)

            hm_32 = torch.sigmoid(logits)
            hm = F.interpolate(hm_32, size=(H, W), mode="bilinear",
                               align_corners=False)
            hm = hm[0, 0].cpu().numpy().astype(np.float32)
            hm = np.clip(hm, 0.0, 1.0)
            return hm

        # Diffusion path
        if self.model is None or self.diffusion is None:
            return np.ones((H, W), dtype=np.float32) / (H * W)

        cond = torch.tensor([[
            self.start[0] / W,
            self.start[1] / H,
            self.goal[0] / W,
            self.goal[1] / H,
        ]], device=self._device, dtype=torch.float32)

        shape = (1, 1, H, W)
        hm_tensor = self.diffusion.ddim_sample(
            self.model, shape, cond, steps=self._ddim_steps, eta=0.0
        )
        hm = hm_tensor[0, 0].cpu().numpy().astype(np.float32)
        hm = np.clip(hm, 0.0, None)
        s = hm.sum()
        if s > 1e-12:
            hm /= s
        else:
            hm[:] = 1.0 / (H * W)
        return hm

    # ==================================================================
    # Heatmap sampling
    # ==================================================================

    def _sample_from_heatmap(
        self, heatmap: np.ndarray, n_samples: int = 1
    ) -> List[Point]:
        """Draw *n_samples* coordinates weighted by *heatmap*."""
        H, W = heatmap.shape
        flat = heatmap.ravel()
        s = flat.sum()
        if s <= 1e-12:
            flat = np.ones_like(flat) / len(flat)
        else:
            flat = flat / s

        results: List[Point] = []
        max_attempts = max(n_samples * 3, 30)
        attempts = 0

        while len(results) < n_samples and attempts < max_attempts:
            idx = np.random.choice(len(flat), p=flat)
            y = idx // W
            x = idx % W
            jx = x + random.uniform(-0.49, 0.49)
            jy = y + random.uniform(-0.49, 0.49)

            if is_collision_free_point(jx, jy, self.grid_map):
                results.append((float(jx), float(jy)))
            attempts += 1

        while len(results) < n_samples:
            pt = self.grid_map.get_random_free_point()
            results.append((float(pt[0]), float(pt[1])))
        return results

    # ==================================================================
    # Cache management
    # ==================================================================

    def _generate_cache(self) -> None:
        """Regenerate the heatmap cache for the current configuration."""
        condition_hash = self._compute_condition_hash()
        if condition_hash == self.cache_condition_hash and len(self.cache) > 0:
            return
        self.cache_condition_hash = condition_hash
        hm = self._generate_heatmap()
        self.cache = self._sample_from_heatmap(hm, self._cache_size)
        self.cache_refreshes += 1

    # ==================================================================
    # Overridden sampling — uses *current_p_guidance*
    # ==================================================================

    def _random_sample(self) -> Point:
        """With probability *current_p_guidance* draw from the diffusion cache.

        When a best-cost is known, diffusion-sampled points are filtered
        through the informed ellipse (up to 5 retries).  Points outside
        the ellipse are discarded and replaced by a random ellipse sample
        after exhausting retries.
        """
        p = self.current_p_guidance
        if p > 0.0 and random.random() < p:
            self._generate_cache()
            if self.cache:
                self.guidance_samples_used += 1
                pt = self.cache[random.randrange(len(self.cache))]

                # Ellipse constraint: only when a best cost is known
                if self.c_best < float("inf"):
                    # Retry loop: try up to 5 cache points
                    for _ in range(5):
                        if self._point_in_ellipse(pt):
                            return pt
                        pt = self.cache[random.randrange(len(self.cache))]
                    # Fallback: random ellipse sample
                    ept = self._sample_ellipse()
                    if ept is not None:
                        return ept

                return pt
        return super()._random_sample()

    # ------------------------------------------------------------------
    # Ellipse helpers
    # ------------------------------------------------------------------

    def _point_in_ellipse(self, pt: Tuple[float, float]) -> bool:
        """Check whether *pt* lies within the current informed ellipse."""
        d_start = euclidean_distance(pt, self.start)
        d_goal = euclidean_distance(pt, self.goal)
        return (d_start + d_goal) < self.c_best

    def _sample_ellipse(self) -> Optional[Point]:
        """Rejection-free uniform sample from the current informed ellipse."""
        if self.c_best >= float("inf"):
            return None
        a1 = self.c_best / 2.0
        a2 = math.sqrt(max(a1 * a1 - (self._c_min / 2.0) ** 2, 1e-12))
        for _ in range(100):
            r = math.sqrt(random.random())
            angle = random.random() * 2.0 * math.pi
            ux = r * math.cos(angle) * a1
            uy = r * math.sin(angle) * a2
            cos_t, sin_t = math.cos(self._ellipse_theta), math.sin(self._ellipse_theta)
            x = ux * cos_t - uy * sin_t + self._ellipse_center[0]
            y = ux * sin_t + uy * cos_t + self._ellipse_center[1]
            if is_collision_free_point(x, y, self.grid_map):
                return (x, y)
        return None

    # ==================================================================
    # Adaptive-guidance planning loop
    # ==================================================================

    def plan(self) -> Tuple[Path, List[Node], bool]:
        """Run RRT* for *max_iter* with adaptive guidance probability.

        Does **not** stop on the first solution — continues iterating.
        Each time a strictly shorter path to the goal is found,
        *current_p_guidance* is raised by *p_guidance_gamma*
        (capped at *p_guidance_max*).
        """
        # --- reset state ---------------------------------------------------
        self.nodes = [Node(self.start[0], self.start[1], parent=None, cost=0.0)]
        self.guidance_samples_used = 0
        self.cache_refreshes = 0
        self.path_improvements = 0
        self.current_p_guidance = self.p_guidance_min
        self.c_best = float("inf")
        self.cache.clear()
        self.cache_condition_hash = -1

        gm = self.grid_map
        best_path: Path = []
        best_cost = float("inf")
        best_goal_node: Optional[Node] = None

        # --- main loop -----------------------------------------------------
        for _i in range(self.max_iter):
            sample = self._random_sample()
            nearest = self._nearest(self.nodes, sample)

            new_pt = steer(nearest.pt, sample, self.max_step)
            if new_pt == nearest.pt:
                continue

            if not is_collision_free_edge(nearest.pt, new_pt, gm):
                continue

            new_node = Node(
                new_pt[0], new_pt[1],
                parent=nearest,
                cost=nearest.cost + euclidean_distance(nearest.pt, new_pt),
            )
            near_nodes = self._near_nodes(new_node)
            self._choose_parent(new_node, near_nodes)
            self.nodes.append(new_node)
            self._rewire(new_node, near_nodes)

            # --- goal check -------------------------------------------------
            dg = euclidean_distance(new_node.pt, self.goal)
            if dg >= self.max_step:
                continue
            if not is_collision_free_edge(new_node.pt, self.goal, gm):
                continue

            path_cost = new_node.cost + dg
            if path_cost >= best_cost:
                continue

            # --- better path found → update & raise guidance ------------
            best_cost = path_cost
            best_goal_node = Node(
                self.goal[0], self.goal[1],
                parent=new_node, cost=path_cost,
            )
            best_path = self._backtrack(best_goal_node)
            self.best_cost_this_run = best_cost
            self.c_best = best_cost

            # Raise guidance probability
            prev_p = self.current_p_guidance
            self.current_p_guidance = min(
                self.p_guidance_max,
                self.current_p_guidance + self.p_guidance_gamma,
            )
            self.path_improvements += 1

            if self.current_p_guidance > prev_p + 1e-9:
                if self.path_improvements == 1:
                    tag = " (1st path)"
                else:
                    tag = ""
                print(f"  [DG-RRT*]  iter={_i + 1:4d}  "
                      f"cost={best_cost:.2f}  "
                      f"p_guidance: {prev_p:.3f} → {self.current_p_guidance:.3f}"
                      f"{tag}")

        # --- return best ---------------------------------------------------
        if best_cost < float("inf"):
            return best_path, self.nodes, True
        return [], self.nodes, False

    # ==================================================================
    # Backtrack helper
    # ==================================================================

    def _backtrack(self, goal_node: Node) -> Path:
        """Reconstruct path from *goal_node* back to root."""
        path: Path = []
        cur: Optional[Node] = goal_node
        while cur is not None:
            path.append((cur.x, cur.y))
            cur = cur.parent
        path.reverse()
        return path


# ======================================================================
# Smoke test
# ======================================================================

if __name__ == "__main__":
    import numpy as np

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # Build a simple test map
    arr = np.zeros((20, 20), dtype=bool)
    arr[7:13, 7:13] = True  # central block
    gm = GridMap(arr)
    start, goal = (2.0, 2.0), (17.0, 17.0)

    model_path = "models/checkpoints/model_final.pt"

    planner = DiffusionGuidedRRTStar(
        grid_map=gm,
        start=start,
        goal=goal,
        model_path=model_path,
        p_guidance=0.3,
        p_guidance_min=0.3,
        p_guidance_max=0.50,
        p_guidance_gamma=0.03,    # larger for visible effect in test
        cache_size=200,
        ddim_steps=20,
        device=DEVICE,
        max_iter=1000,
        max_step=2.0,
        rewire_radius=5.0,
        goal_sample_rate=0.05,
    )

    for trial in range(3):
        path, nodes, success = planner.plan()
        p_len = len(path) if success else 0
        print(
            f"  => Trial {trial + 1}: "
            f"success={success}, "
            f"path_len={p_len}, "
            f"final_p={planner.current_p_guidance:.3f}, "
            f"improvements={planner.path_improvements}, "
            f"guided_samples={planner.guidance_samples_used}"
        )
        if success:
            from utils.collision import is_collision_free_edge
            for i in range(len(path) - 1):
                assert is_collision_free_edge(path[i], path[i + 1], gm)
        print("    Path verified collision-free.")

    print("All trials complete.")

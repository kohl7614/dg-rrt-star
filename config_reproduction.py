"""DG-RRT* Paper Reproduction — Parameter Configuration File
All parameters locked to match paper descriptions exactly.
Do NOT modify values without updating the paper accordingly.
"""

# =============================================================================
# 1. Grid Map Configuration
# =============================================================================
MAP_CONFIG = {
    "resolution": 32,           # 32x32 grid map
    "cell_size": 1.0,           # each cell = 1x1 unit
}

# =============================================================================
# 2. RRT* Algorithm Parameters (shared across all variants)
# =============================================================================
RRT_STAR_PARAMS = {
    "max_step": 2.0,            # maximum extension step length
    "rewire_radius": 5.0,       # neighborhood radius for rewiring
    "goal_sample_rate": 0.05,   # 5% chance of sampling the goal directly
    "max_iter": 2000,           # maximum iterations per run
}

# =============================================================================
# 3. Gaussian Path Mask Parameters (Formula 3 in paper)
# =============================================================================
GAUSSIAN_MASK_PARAMS = {
    "K": 20,                    # number of equidistant sampling points along path
    "sigma": 1.0,               # Gaussian kernel width
    "clip_min": 0.0,            # pixel value lower bound
    "clip_max": 1.0,            # pixel value upper bound
}

# =============================================================================
# 4. Model Architecture — UNet_Medium (Section 2.3)
# =============================================================================
MODEL_CONFIG = {
    "name": "UNet_Medium",
    "in_channels": 1,           # single-channel obstacle map input
    "out_channels": 1,          # single-channel heatmap output
    "enc_channels": [64, 128, 256, 512],   # encoder channel progression
    "dec_channels": [256, 128, 64],         # decoder channel progression
    "use_condition": True,      # FiLM condition with start/goal coordinates
    "cond_dim": 4,              # (start_x, start_y, goal_x, goal_y)
    "se_reduction": 8,          # Squeeze-and-Excitation reduction ratio
    "num_params": 13656129,     # ~13.7M parameters (with FiLM)
}

# =============================================================================
# 5. Inference Parameters (Section 2.5)
# =============================================================================
INFERENCE_PARAMS = {
    "p_guidance": 0.3,          # fixed guidance probability
    "p_guidance_min": 0.3,      # initial guidance probability
    "p_guidance_max": 0.3,      # max guidance probability (fixed, not adaptive)
    "p_guidance_gamma": 0.0,    # no adaptive increase
    "cache_size": 200,          # pre-generated guided sample cache
    "ellipse_enabled": True,    # enable ellipse constraint after first solution
    "post_processing": "none",  # NO skeletonization or extra processing (paper-correct)
}

# =============================================================================
# 6. Training Configuration (Section 2.6)
# =============================================================================
TRAIN_CONFIG = {
    "optimizer": "AdamW",
    "learning_rate": 2e-4,
    "weight_decay": 1e-5,
    "batch_size": 8,
    "grad_accum_steps": 2,      # effective batch size = 16
    "epochs": 200,
    "mixed_precision": True,    # AMP with GradScaler
    "lr_scheduler": "CosineAnnealingLR",
    "lr_eta_min": 1e-6,
    "early_stopping_patience": 5,  # stop if val Dice doesn't improve for 5 epochs
    "train_samples": 3600,      # 80% of 4500
    "val_samples": 450,         # 10% of 4500
    "test_samples": 450,        # 10% of 4500 (but test uses 3 standard maps only)
    "augmentation": "hflip+vflip",  # random horizontal/vertical flips
}

# =============================================================================
# 7. Loss Function (Section 2.4)
# =============================================================================
LOSS_CONFIG = {
    "type": "Dice + Weighted BCE",
    "dice_smooth": 1.0,
    "bce_pos_weight": "adaptive",  # computed from target sparsity
    "obstacle_weight": 0.1,        # obstacle region penalty factor
}

# =============================================================================
# 8. Experiment Configuration (Section 3.1-3.2)
# =============================================================================
EXPERIMENT_CONFIG = {
    "num_runs": 50,             # independent runs per planner per map
    "max_iter": 2000,           # iterations per run
    "test_maps": [              # 3 standard difficult maps
        "narrow_passage",
        "maze",
        "extreme_narrow",
    ],
    "planners": [
        "RRT*",
        "Informed RRT*",
        "DG-RRT*",
    ],
    "metrics": [
        "mean_path_cost",
        "std_path_cost",
        "first_solution_iter",
        "mean_planning_time_ms",
        "success_rate",
        "gap_vs_informed_pct",
    ],
    "hardware": "8GB VRAM GPU (NVIDIA RTX 3070 or equivalent), CUDA 11.8",
    "software": "Python 3.10, PyTorch 2.x, NumPy, Matplotlib",
}

# =============================================================================
# 9. Test Map Definitions (obstacle layout, start, goal)
# =============================================================================

def _wall_h(m, row, gap_col, gap_width=2):
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True

def build_test_maps():
    """Returns dict: map_name -> (20x20_bool_array, (start_x, start_y), (goal_x, goal_y))"""
    maps = {}

    # narrow_passage: 3 horizontal walls with offset gaps
    m1 = np.zeros((20, 20), dtype=bool)
    _wall_h(m1, 5, 7, 3)
    _wall_h(m1, 10, 12, 2)
    _wall_h(m1, 15, 6, 3)
    maps["narrow_passage"] = (m1, (3.0, 2.0), (17.0, 18.0))

    # maze: 4 staggered horizontal walls
    m2 = np.zeros((20, 20), dtype=bool)
    _wall_h(m2, 3, 14, 3)
    _wall_h(m2, 7, 3, 3)
    _wall_h(m2, 11, 14, 3)
    _wall_h(m2, 16, 5, 3)
    maps["maze"] = (m2, (2.0, 2.0), (18.0, 18.0))

    # extreme_narrow: single-cell-width zigzag corridor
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

# Import numpy for map building
import numpy as np

TEST_MAPS = build_test_maps()

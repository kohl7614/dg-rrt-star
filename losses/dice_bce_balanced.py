"""Balanced Dice + BCE loss with obstacle-aware penalty for heatmap prediction.

Pos_weight adapts to target sparsity. Obstacle penalty discourages the model
from placing probability mass on obstacle cells.
"""

import torch
import torch.nn.functional as F


def balanced_dice_bce(pred_logits: torch.Tensor, target: torch.Tensor,
                      smooth: float = 1.0,
                      obstacle_map: torch.Tensor = None,
                      obstacle_weight: float = 0.1) -> torch.Tensor:
    """Dice + BCE with adaptive positive weight + optional obstacle penalty.

    Parameters
    ----------
    pred_logits : (B, 1, H, W)
        Raw model output (no sigmoid).
    target : (B, 1, H, W)
        Ground-truth heatmap in [0, 1].
    smooth : float
        Smoothing constant for Dice denominator.
    obstacle_map : (B, 1, H, W) or None
        Binary obstacle map (1=obstacle, 0=free). If None, no penalty.
    obstacle_weight : float
        Weight for obstacle penalty term.

    Returns
    -------
    Scalar loss.
    """
    pred = torch.sigmoid(pred_logits)

    # Dice loss (per-sample)
    intersection = (pred * target).sum(dim=[2, 3])
    dice = (2.0 * intersection + smooth) / (pred.sum(dim=[2, 3]) + target.sum(dim=[2, 3]) + smooth)
    dice_loss = (1.0 - dice).mean()

    # BCE with balanced pos_weight
    pos_frac = target.mean().clamp(1e-4, 1.0)
    pos_weight = (1.0 - pos_frac) / pos_frac
    bce = F.binary_cross_entropy_with_logits(pred_logits, target, pos_weight=pos_weight)

    loss = bce + dice_loss

    # Obstacle-aware penalty: fraction of predicted mass on obstacles
    if obstacle_map is not None and obstacle_weight > 0:
        obs = obstacle_map.float()
        mass_on_obs = (pred * obs).sum(dim=[2, 3])
        total_mass = pred.sum(dim=[2, 3]).clamp_min(1e-8)
        obs_penalty = (mass_on_obs / total_mass).mean()
        loss = loss + obstacle_weight * obs_penalty

    return loss

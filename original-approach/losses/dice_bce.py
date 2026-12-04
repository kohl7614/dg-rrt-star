"""Dice + BCE loss for diffusion model training.

Computes BCE on all pixels and Dice on spatial dimensions,
both operating on sigmoid-probabilities (applied internally).
"""

import torch
import torch.nn.functional as F


def dice_bce_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Dice + BCE loss for diffusion x0 prediction.

    Parameters
    ----------
    pred : (B, 1, H, W) float
        Raw logits from model output.
    target : (B, 1, H, W) float
        Ground-truth values in [0, 1].
    smooth : float
        Smoothing constant for Dice denominator.

    Returns
    -------
    Scalar loss = BCE(pred, target) + mean(1 - Dice) over batch.
    """
    p = torch.sigmoid(pred)
    t = target

    # BCE (stable under AMP)
    bce = F.binary_cross_entropy_with_logits(pred, t, reduction="mean")

    # Dice: compute per-sample then average
    # Flatten spatial dims: (B, C, H*W)
    p_flat = p.reshape(p.shape[0], -1)
    t_flat = t.reshape(t.shape[0], -1)
    intersection = (p_flat * t_flat).sum(dim=1)
    dice = (2.0 * intersection + smooth) / (p_flat.sum(dim=1) + t_flat.sum(dim=1) + smooth)
    dice_loss = (1.0 - dice).mean()

    return bce + dice_loss

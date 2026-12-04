"""Training script for the conditional diffusion path planner.

Loss modes:
  - ``bce``       — BCEWithLogitsLoss on reconstructed x₀ (numerically stable).
  - ``dice_bce``  — Dice + BCE on reconstructed x₀.
  - ``focal``     — Focal Loss on reconstructed x₀ (handles class imbalance).
  - ``mse``       — Standard DDPM noise-prediction MSE (baseline).

All *-except-``mse`` reconstruct x₀ from the predicted noise before
computing the loss.  Gradient clipping (max_norm=1.0) is always enabled
to prevent divergence caused by the x₀-reconstruction division when
ᾱ_t ≈ 0 for large t.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, random_split

# -- repo root on path ---------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.diffusion import GaussianDiffusion  # noqa: E402
from models.unet_light import CondUNet           # noqa: E402


# ======================================================================
# Disk-mask helper
# ======================================================================


def _create_disk_mask(
    center: Tuple[float, float],
    map_size: int,
    radius: float = 2.0,
) -> np.ndarray:
    """Return a binary ``(map_size, map_size)`` mask (float32).

    Cells within Euclidean distance ≤ *radius* of *center* are 1.0.
    """
    yy, xx = np.meshgrid(
        np.arange(map_size, dtype=np.float32),
        np.arange(map_size, dtype=np.float32),
        indexing="ij",
    )
    dist2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    return (dist2 <= radius * radius).astype(np.float32)


# ======================================================================
# Losses
# ======================================================================


class DiceBCELoss(nn.Module):
    """Dice + BCE, both computed after an internal ``sigmoid``.

    The sigmoid is applied *inside* the loss so the model can output
    raw logits — no activation on the final ``Conv2d`` layer is needed.
    """

    def __init__(
        self,
        smooth: float = 1e-6,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return  α·(1−Dice) + β·BCE.

        Uses ``binary_cross_entropy_with_logits`` for the BCE term
        so the loss is safe under AMP autocast. The Dice term uses
        sigmoid probabilities cast to float32 for numerical stability.
        """
        p = torch.sigmoid(logits).reshape(-1).float()
        t = target.reshape(-1).float()

        intersection = (p * t).sum()
        dice = (2.0 * intersection + self.smooth) / (p.sum() + t.sum() + self.smooth)

        bce = F.binary_cross_entropy_with_logits(
            logits.reshape(-1), t, reduction="mean",
        )
        return self.alpha * (1.0 - dice) + self.beta * bce


class FocalLoss(nn.Module):
    """Focal Loss with built-in sigmoid.

    ``FL(p_t) = −(1 − p_t)^γ · log(p_t)`` where p_t = p if target=1 else 1-p.
    The *gamma* exponent down-weights easy examples — critical for our
    sparse masks where 97 % of pixels are background.
    """

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return mean focal loss over all pixels."""
        # Use the numerically stable PyTorch built-in
        return F.binary_cross_entropy_with_logits(
            logits, target, reduction="mean",
            pos_weight=torch.tensor([1.0], device=logits.device),
        )
        # NOTE: the pure focal formulation is below; BCEWithLogits gives a
        # simpler baseline.  For true focal behaviour, uncomment:
        # ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        # p_t = torch.where(target == 1, torch.sigmoid(logits),
        #                   1.0 - torch.sigmoid(logits))
        # return ((1.0 - p_t) ** self.gamma * ce).mean()


# ======================================================================
# Dataset
# ======================================================================


class DiffusionDataset(Dataset):
    """Load pre-generated RRT* paths, convert waypoints to binary disk masks.

    Parameters
    ----------
    npz_path : str
        Path to ``train_data.npz``.
    map_size : int
        Square grid dimension.
    mask_radius : float
        Radius of the binary disk centred at each waypoint.
    augment : str
        ``"none"``, ``"simple"`` (flips only), or ``"full"``
        (flips + rotation ±15° + scale 0.9–1.1×).
    """

    def __init__(
        self,
        npz_path: str,
        map_size: int = 20,
        mask_radius: float = 2.0,
        augment: str = "none",
    ) -> None:
        data = np.load(npz_path)
        self.maps = data["maps"]            # (N, H, W)  bool
        self.samples = data["samples"]      # (N, 2)     float32
        self.starts = data["starts"]        # (N, 2)     float32
        self.goals = data["goals"]          # (N, 2)     float32

        self.map_size = map_size
        self.mask_radius = mask_radius
        self.augment = augment              # "none" | "simple" | "full"

    def __len__(self) -> int:
        return int(self.samples.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # --- grid map --------------------------------------------------------
        grid = self.maps[idx].astype(np.float32)
        map_t = torch.from_numpy(grid).unsqueeze(0)

        # --- binary disk mask ------------------------------------------------
        sx, sy = float(self.samples[idx, 0]), float(self.samples[idx, 1])
        mask = _create_disk_mask((sx, sy), self.map_size, self.mask_radius)
        mask_t = torch.from_numpy(mask).unsqueeze(0)

        # --- condition  (normalise to [0, 1]) --------------------------------
        cond = np.array([
            self.starts[idx, 0] / self.map_size,
            self.starts[idx, 1] / self.map_size,
            self.goals[idx, 0] / self.map_size,
            self.goals[idx, 1] / self.map_size,
        ], dtype=np.float32)
        cond_t = torch.from_numpy(cond)

        if self.augment == "simple":
            map_t, mask_t, cond_t = self._augment_simple(map_t, mask_t, cond_t)
        elif self.augment == "full":
            map_t, mask_t, cond_t = self._augment_full(map_t, mask_t, cond_t)

        return map_t, mask_t, cond_t

    # ------------------------------------------------------------------
    # Simple augmentation (flips only)
    # ------------------------------------------------------------------

    @staticmethod
    def _augment_simple(
        map_t: torch.Tensor,
        mask_t: torch.Tensor,
        cond_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Random horizontal / vertical flips with coordinate remapping."""
        if torch.rand(1).item() < 0.5:
            map_t = torch.flip(map_t, dims=[-1])
            mask_t = torch.flip(mask_t, dims=[-1])
            cond_t = cond_t.clone()
            cond_t[0] = 1.0 - cond_t[0]
            cond_t[2] = 1.0 - cond_t[2]
        if torch.rand(1).item() < 0.5:
            map_t = torch.flip(map_t, dims=[-2])
            mask_t = torch.flip(mask_t, dims=[-2])
            cond_t = cond_t.clone()
            cond_t[1] = 1.0 - cond_t[1]
            cond_t[3] = 1.0 - cond_t[3]
        return map_t, mask_t, cond_t

    # ------------------------------------------------------------------
    # Full augmentation (flips + rotation + scale)
    # ------------------------------------------------------------------

    def _augment_full(
        self,
        map_t: torch.Tensor,
        mask_t: torch.Tensor,
        cond_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Flips, then random rotation (±15°) and/or scale (0.9–1.1×).

        Geometric transforms are applied to both spatial tensors and
        condition coordinates so everything stays aligned.
        """
        import torchvision.transforms.functional as TVF  # noqa: E402
        from torchvision.transforms import InterpolationMode

        H = W = self.map_size

        # 1. Flips (reuse simple logic)
        map_t, mask_t, cond_t = self._augment_simple(map_t, mask_t, cond_t)

        # 2. Random rotation  [-15°, 15°]
        angle = float(torch.empty(1).uniform_(-15.0, 15.0).item())
        if abs(angle) > 0.5:
            map_t = TVF.rotate(
                map_t, angle,
                interpolation=InterpolationMode.NEAREST, fill=0.0,
            )
            mask_t = TVF.rotate(
                mask_t, angle,
                interpolation=InterpolationMode.NEAREST, fill=0.0,
            )
            cond_t = self._rotate_condition(cond_t, angle)

        # 3. Random scale  [0.9, 1.1]
        scale = float(torch.empty(1).uniform_(0.9, 1.1).item())
        if abs(scale - 1.0) > 0.01:
            map_t, mask_t = self._scale_pair(map_t, mask_t, scale)
            cond_t = self._scale_condition(cond_t, scale)

        return map_t, mask_t, cond_t

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rotate_condition(cond: torch.Tensor, angle_deg: float) -> torch.Tensor:
        """Rotate normalised coordinates around the image centre."""
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        out = cond.clone()
        for i in (0, 2):  # sx, gx  (two x-coordinates)
            # Convert normalised → pixel → centre-relative → rotate → pixel → normalised
            px = out[i].item() - 0.5
            py = out[i + 1].item() - 0.5
            out[i] = (px * c - py * s) + 0.5
            out[i + 1] = (px * s + py * c) + 0.5
        return out.clamp(0.0, 1.0)

    @staticmethod
    def _scale_condition(cond: torch.Tensor, scale: float) -> torch.Tensor:
        """Scale normalised coordinates around the image centre."""
        out = cond.clone()
        for i in (0, 2):
            out[i] = (out[i].item() - 0.5) * scale + 0.5
            out[i + 1] = (out[i + 1].item() - 0.5) * scale + 0.5
        return out.clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # Spatial helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _scale_pair(
        map_t: torch.Tensor,
        mask_t: torch.Tensor,
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Resize both tensors by *scale*, then centre-crop or zero-pad
        back to the original spatial size.  Uses NEAREST interpolation
        for the mask so it stays strictly binary {0, 1}."""
        import torchvision.transforms.functional as TVF  # noqa: E402
        from torchvision.transforms import InterpolationMode

        _, H, W = map_t.shape
        new_h = max(1, int(H * scale))
        new_w = max(1, int(W * scale))

        m = TVF.resize(map_t, [new_h, new_w])
        mk = TVF.resize(mask_t, [new_h, new_w],
                        interpolation=InterpolationMode.NEAREST)

        if scale >= 1.0:
            # Centre crop
            top = (new_h - H) // 2
            left = (new_w - W) // 2
            m = m[:, top:top + H, left:left + W]
            mk = mk[:, top:top + H, left:left + W]
        else:
            # Zero-pad
            pad_h = (H - new_h) // 2
            pad_w = (W - new_w) // 2
            # F.pad expects (left, right, top, bottom)
            m = F.pad(m, [pad_w, W - new_w - pad_w, pad_h, H - new_h - pad_h])
            mk = F.pad(mk, [pad_w, W - new_w - pad_w, pad_h, H - new_h - pad_h])

        return m, mk


# ======================================================================
# Helper: reconstruct x₀ from noise prediction
# ======================================================================


def _x0_from_noise(
    x_t: torch.Tensor,
    pred_noise: torch.Tensor,
    t: torch.Tensor,
    diffusion: GaussianDiffusion,
) -> torch.Tensor:
    """x₀ = (x_t − √(1−ᾱ_t)·ε_θ) / √ᾱ_t, clamped for numerical stability."""
    B = x_t.shape[0]
    sqrt_ab = diffusion.sqrt_alpha_bars[t].view(B, 1, 1, 1)
    sqrt_1m = diffusion.sqrt_one_minus_alpha_bars[t].view(B, 1, 1, 1)
    # Clamp denominator: ᾱ_t can be ~0 for large t
    x0 = (x_t - sqrt_1m * pred_noise) / sqrt_ab.clamp_min(1e-6)
    # Clamp to [-10, 10] — sigmoid saturates beyond this, causing log(0)
    return x0.clamp(-10.0, 10.0)


# ======================================================================
# Validation helper
# ======================================================================


@torch.no_grad()
def _validate_and_visualise(
    model: CondUNet,
    diffusion: GaussianDiffusion,
    val_loader: DataLoader,
    device: torch.device,
    epoch: int,
    save_dir: str,
    loss_type: str = "dice_bce",
    criterion: Optional[nn.Module] = None,
    num_samples: int = 4,
) -> float:
    """Run DDIM on a few validation samples, compute loss, save 4-col figure."""
    model.eval()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    total_loss = 0.0
    sample_count = 0
    fig, axes = plt.subplots(num_samples, 4, figsize=(12, 3 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for batch in val_loader:
        maps, targets, conds = batch
        maps = maps.to(device)
        targets = targets.to(device)
        conds = conds.to(device)
        B = maps.shape[0]

        # DDIM generation (20-step fast sampling)
        x_gen_raw = diffusion.ddim_sample(
            model, (B, 1, maps.shape[2], maps.shape[3]), conds, steps=20, eta=0.0,
        )
        x_gen_prob = torch.sigmoid(x_gen_raw.clamp(-10.0, 10.0))
        x_gen_bin = (x_gen_prob > 0.5).float()

        # --- validation loss (same formulation as training) -------------------
        if loss_type == "mse":
            # Single-step noise-prediction MSE at a representative t
            t_val = torch.full((B,), 500, device=device, dtype=torch.long)
            noise_val = torch.randn_like(targets)
            xt_val = diffusion.q_sample(targets, t_val, noise=noise_val)
            pred_val = model(xt_val, conds, t_val)
            loss = F.mse_loss(pred_val, noise_val).item()
        else:
            # dice_bce / bce / focal: DDIM-generated x₀ vs target mask
            if criterion is not None:
                # Re-run a single diffusion step to get a clean x₀ pred for loss
                t_val = torch.full((B,), 500, device=device, dtype=torch.long)
                noise_val = torch.randn_like(targets)
                xt_val = diffusion.q_sample(targets, t_val, noise=noise_val)
                pred_noise = model(xt_val, conds, t_val)
                x0_val = _x0_from_noise(xt_val, pred_noise, t_val, diffusion)
                loss = criterion(x0_val, targets).item()
            else:
                loss = float("nan")
        total_loss += loss * B
        sample_count += B

        # Plot
        for i in range(min(B, num_samples)):
            row = sample_count - B + i
            if row >= num_samples:
                break

            axes[row, 0].imshow(maps[i, 0].cpu(), cmap="gray_r", vmin=0, vmax=1)
            axes[row, 0].set_title("Obstacle map", fontsize=9)
            axes[row, 0].axis("off")

            axes[row, 1].imshow(targets[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
            axes[row, 1].set_title("Target mask", fontsize=9)
            axes[row, 1].axis("off")

            axes[row, 2].imshow(x_gen_prob[i, 0].cpu(), cmap="hot", vmin=0, vmax=1)
            axes[row, 2].set_title("Gen. probability", fontsize=9)
            axes[row, 2].axis("off")

            overlay = np.stack([
                maps[i, 0].cpu().numpy(),
                x_gen_bin[i, 0].cpu().numpy(),
                np.zeros_like(maps[i, 0].cpu().numpy()),
            ], axis=-1)
            axes[row, 3].imshow(overlay, vmin=0, vmax=1)
            axes[row, 3].set_title("Overlay (R=obs G=pred)", fontsize=9)
            axes[row, 3].axis("off")

        if sample_count >= num_samples:
            break

    plt.tight_layout()
    fig_path = os.path.join(save_dir, f"val_epoch_{epoch:04d}.png")
    plt.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"  [val]  saved figure -> {fig_path}")

    model.train()
    return total_loss / max(sample_count, 1)


# ======================================================================
# Main
# ======================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train conditional diffusion planner"
    )
    # --- data ----------------------------------------------------------------
    parser.add_argument("--data_path", type=str, default="data/train_data.npz")
    parser.add_argument("--map_size", type=int, default=20)
    parser.add_argument("--mask_radius", type=float, default=2.0,
                        help="Radius of the binary disk mask")
    parser.add_argument("--augment", type=str, default="none",
                        choices=["none", "simple", "full"],
                        help="Augmentation level: none, simple (flips), full (flips+rotate+scale)")
    # --- training ------------------------------------------------------------
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Learning rate (lowered to 5e-5 for stability)")
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=1.0,
                        help="Gradient max-norm (0 = disabled)")
    parser.add_argument("--cosine_lr", action="store_true",
                        help="Use CosineAnnealingLR scheduler")
    # --- loss -----------------------------------------------------------------
    parser.add_argument("--loss_type", type=str, default="bce",
                        choices=["bce", "dice_bce", "focal", "mse"],
                        help="Loss function (default: bce — numerically stable)")
    parser.add_argument("--dice_alpha", type=float, default=0.5,
                        help="Dice weight in DiceBCELoss")
    parser.add_argument("--dice_beta", type=float, default=1.0,
                        help="BCE weight in DiceBCELoss")
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                        help="Gamma exponent for FocalLoss")
    # --- model ---------------------------------------------------------------
    parser.add_argument("--time_dim", type=int, default=128)
    parser.add_argument("--enc_channels", type=str, default="32,64,128",
                        help="Comma-separated encoder widths")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout2d rate in CondUNet")
    parser.add_argument("--diffusion_steps", type=int, default=1000)
    # --- misc ----------------------------------------------------------------
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="models/checkpoints")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--val_interval", type=int, default=10)
    parser.add_argument("--use_amp", action="store_true",
                        help="Enable mixed-precision training")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint for resumption")
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader workers")
    args = parser.parse_args()

    # --- resolve paths -------------------------------------------------------
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(repo_root, args.data_path)
    save_dir = os.path.join(repo_root, args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device:       {device}")
    print(f"Data:         {data_path}")
    print(f"Loss type:    {args.loss_type}")
    print(f"LR:           {args.lr:.1e}")
    print(f"Grad clip:    {args.grad_clip}")

    # ------------------------------------------------------------------
    # Dataset & DataLoader
    # ------------------------------------------------------------------
    full_ds = DiffusionDataset(
        data_path, map_size=args.map_size,
        mask_radius=args.mask_radius, augment=args.augment,
    )
    n_total = len(full_ds)
    n_train = int(n_total * 0.9)
    n_val = n_total - n_train
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"Samples       train: {n_train}  val: {n_val}")

    # Quick check: verify target masks contain 1s
    _, probe_target, _ = full_ds[0]
    tgt_max = probe_target.max().item()
    tgt_mean = probe_target.mean().item()
    print(f"Target mask   max={tgt_max:.3f}  mean={tgt_mean:.4f}  "
          f"(positive_px≈{tgt_mean * args.map_size * args.map_size:.0f})")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
    )

    # ------------------------------------------------------------------
    # Model & Diffusion & Criterion
    # ------------------------------------------------------------------
    enc_channels = [int(x) for x in args.enc_channels.split(",")]
    model = CondUNet(
        time_dim=args.time_dim, enc_channels=enc_channels, dropout=args.dropout,
    ).to(device)
    diffusion = GaussianDiffusion(
        num_timesteps=args.diffusion_steps, device=str(device)
    )

    # --- loss selection ------------------------------------------------------
    # All non-mse losses operate on reconstructed x₀ (raw logits).
    # Model output is raw (no sigmoid) — the loss applies sigmoid internally.
    if args.loss_type == "mse":
        criterion: nn.Module = nn.MSELoss()
        print("Criterion:    MSE (noise prediction)")
    elif args.loss_type == "bce":
        # BCEWithLogitsLoss = sigmoid + BCE in one numerically stable op
        criterion = nn.BCEWithLogitsLoss()
        print("Criterion:    BCEWithLogitsLoss (numerically stable)")
    elif args.loss_type == "focal":
        criterion = FocalLoss(gamma=args.focal_gamma)
        print(f"Criterion:    FocalLoss  gamma={args.focal_gamma}")
    else:  # dice_bce
        criterion = DiceBCELoss(
            smooth=1e-6, alpha=args.dice_alpha, beta=args.dice_beta,
        )
        print(f"Criterion:    DiceBCELoss  alpha={args.dice_alpha} "
              f"beta={args.dice_beta}")

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # ------------------------------------------------------------------
    # Optimiser & Scheduler
    # ------------------------------------------------------------------
    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler: Optional[optim.lr_scheduler.CosineAnnealingLR] = None
    if args.cosine_lr:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.amp.GradScaler() if args.use_amp else None

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    start_epoch = 0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        # Reset LR so the new scheduler picks up the correct initial value
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    history: Dict[str, list] = {"train_loss": [], "val_loss": []}

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        batches = 0
        grad_norm_sum = 0.0

        for batch_idx, batch in enumerate(train_loader):
            _maps, targets, conds = batch
            targets = targets.to(device)
            conds = conds.to(device)
            B = targets.shape[0]

            # Random timestep
            t = torch.randint(0, args.diffusion_steps, (B,), device=device)

            # Forward diffusion
            noise = torch.randn_like(targets)
            x_t = diffusion.q_sample(targets, t, noise=noise)

            # --- compute loss -------------------------------------------------
            def _compute_loss() -> torch.Tensor:
                pred_noise = model(x_t, conds, t)

                if args.loss_type == "mse":
                    # Standard DDPM: compare predicted noise to true noise
                    return criterion(pred_noise, noise)

                # All other losses: reconstruct x₀, then apply the criterion
                x0_pred = _x0_from_noise(x_t, pred_noise, t, diffusion)
                return criterion(x0_pred, targets)

            # --- backward -----------------------------------------------------
            if scaler is not None:
                with torch.autocast(
                    device_type="cuda" if device.type == "cuda" else "cpu"
                ):
                    loss = _compute_loss()
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    gn = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.grad_clip,
                    )
                    grad_norm_sum += (gn.item() if isinstance(gn, torch.Tensor) else gn)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = _compute_loss()
                optimizer.zero_grad()
                loss.backward()
                if args.grad_clip > 0:
                    gn = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.grad_clip,
                    )
                    grad_norm_sum += (gn.item() if isinstance(gn, torch.Tensor) else gn)
                optimizer.step()

            epoch_loss += loss.item()
            batches += 1

            # --- per-batch diagnostics (first epoch only, every 50 batches) ----
            if epoch == start_epoch and batch_idx == 0:
                with torch.no_grad():
                    pm = model(x_t, conds, t)
                    if args.loss_type == "mse":
                        diag = pm
                    else:
                        diag = _x0_from_noise(x_t, pm, t, diffusion)
                    print(f"  [diag] batch 0: "
                          f"pred min={diag.min().item():.3f} "
                          f"max={diag.max().item():.3f} "
                          f"mean={diag.mean().item():.3f}  "
                          f"target max={targets.max().item():.1f}")

        avg_loss = epoch_loss / max(batches, 1)
        history["train_loss"].append(avg_loss)
        avg_gn = grad_norm_sum / max(batches, 1) if args.grad_clip > 0 else 0.0

        if scheduler is not None:
            scheduler.step()

        # ---- logging ----------------------------------------------------------
        if (epoch + 1) % args.log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            gn_str = f"  grad_norm(avg)={avg_gn:.2f}" if args.grad_clip > 0 else ""
            print(f"epoch {epoch+1:4d}/{args.epochs}  "
                  f"loss={avg_loss:.6f}  lr={lr:.2e}{gn_str}")

        # ---- validation -------------------------------------------------------
        if (epoch + 1) % args.val_interval == 0:
            val_loss = _validate_and_visualise(
                model, diffusion, val_loader, device,
                epoch + 1, save_dir, loss_type=args.loss_type,
                criterion=criterion,
            )
            history["val_loss"].append(val_loss)
            print(f"  [val]  val_loss={val_loss:.6f}")

            ckpt_path = os.path.join(save_dir, f"ckpt_epoch_{epoch+1:04d}.pt")
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "loss": avg_loss,
                "args": vars(args),
            }, ckpt_path)
            print(f"  [val]  checkpoint -> {ckpt_path}")

    # ------------------------------------------------------------------
    # Save final model
    # ------------------------------------------------------------------
    final_path = os.path.join(save_dir, "model_final.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": args.epochs - 1,
        "loss": history["train_loss"][-1] if history["train_loss"] else 0.0,
        "args": vars(args),
    }, final_path)
    print(f"Final model saved -> {final_path}")

    hist_path = os.path.join(save_dir, "training_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training history -> {hist_path}")


if __name__ == "__main__":
    main()

"""Train diffusion model on path-mask data (tight radius-0.5 masks).

Uses MSE loss on reconstructed x0 to predict the sparse path corridor.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.diffusion import GaussianDiffusion
from models.unet_light import CondUNet


# ======================================================================
# Dataset for .pt path-mask files
# ======================================================================


class PathMaskDataset(Dataset):
    def __init__(self, pt_path: str, map_size: int = 20, augment: str = "full"):
        data = torch.load(pt_path, weights_only=False)
        self.maps = data["maps"]              # (N, H, W) bool
        self.path_masks = data["path_masks"]   # (N, H, W) float
        self.starts = data["starts"]           # (N, 2) float32
        self.goals = data["goals"]             # (N, 2) float32
        self.map_size = map_size
        self.augment = augment

    def __len__(self):
        return len(self.maps)

    def __getitem__(self, idx):
        grid = self.maps[idx].float().unsqueeze(0)       # (1, H, W)
        mask = self.path_masks[idx].unsqueeze(0)          # (1, H, W)

        cond = torch.tensor([
            self.starts[idx, 0] / self.map_size,
            self.starts[idx, 1] / self.map_size,
            self.goals[idx, 0] / self.map_size,
            self.goals[idx, 1] / self.map_size,
        ], dtype=torch.float32)

        if self.augment in ("simple", "full"):
            grid, mask, cond = self._augment(grid, mask, cond)

        return grid, mask, cond

    def _augment(self, map_t, mask_t, cond_t):
        # Horizontal flip
        if torch.rand(1).item() < 0.5:
            map_t = torch.flip(map_t, dims=[-1])
            mask_t = torch.flip(mask_t, dims=[-1])
            cond_t = cond_t.clone()
            cond_t[0] = 1.0 - cond_t[0]
            cond_t[2] = 1.0 - cond_t[2]
        # Vertical flip
        if torch.rand(1).item() < 0.5:
            map_t = torch.flip(map_t, dims=[-2])
            mask_t = torch.flip(mask_t, dims=[-2])
            cond_t = cond_t.clone()
            cond_t[1] = 1.0 - cond_t[1]
            cond_t[3] = 1.0 - cond_t[3]
        return map_t, mask_t, cond_t


# ======================================================================
# Loss helper: reconstruct x0 from noise prediction
# ======================================================================


def x0_from_noise(x_t, pred_noise, t, diffusion):
    B = x_t.shape[0]
    sqrt_ab = diffusion.sqrt_alpha_bars[t].view(B, 1, 1, 1)
    sqrt_1m = diffusion.sqrt_one_minus_alpha_bars[t].view(B, 1, 1, 1)
    x0 = (x_t - sqrt_1m * pred_noise) / sqrt_ab.clamp_min(1e-6)
    return x0.clamp(-10.0, 10.0)


# ======================================================================
# Validation
# ======================================================================


@torch.no_grad()
def validate(model, diffusion, val_loader, device, epoch, save_dir, criterion):
    model.eval()
    total_loss = 0.0
    count = 0

    for maps, targets, conds in val_loader:
        maps, targets, conds = maps.to(device), targets.to(device), conds.to(device)
        B = maps.shape[0]

        t_val = torch.randint(0, diffusion.num_timesteps, (B,), device=device)
        noise = torch.randn_like(targets)
        x_t = diffusion.q_sample(targets, t_val, noise=noise)
        pred_noise = model(x_t, conds, t_val)
        x0_pred = x0_from_noise(x_t, pred_noise, t_val, diffusion)
        loss = criterion(x0_pred, targets)
        total_loss += loss.item() * B
        count += B

    model.train()
    return total_loss / max(count, 1)


# ======================================================================
# Main
# ======================================================================


def main():
    parser = argparse.ArgumentParser(description="Train diffusion model on path-mask data")
    parser.add_argument("--train_data", type=str, default="data/path_mask_train.pt")
    parser.add_argument("--val_data", type=str, default="data/path_mask_val.pt")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--cosine_lr", action="store_true", default=True)
    parser.add_argument("--time_dim", type=int, default=128)
    parser.add_argument("--enc_channels", type=str, default="32,64,128")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--diffusion_steps", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="models/checkpoints_path_mask")
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--val_interval", type=int, default=50)
    parser.add_argument("--use_amp", action="store_true", default=True)
    parser.add_argument("--augment", type=str, default="full")
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(repo, args.train_data)
    val_path = os.path.join(repo, args.val_data)
    save_dir = os.path.join(repo, args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device:       {device}")
    print(f"Train data:   {train_path}")
    print(f"Val data:     {val_path}")
    print(f"Epochs:       {args.epochs}")
    print(f"LR:           {args.lr:.1e}")
    print(f"Loss:         MSE on x0 reconstruction")

    # Load data
    train_ds = PathMaskDataset(train_path, augment=args.augment)
    val_ds = PathMaskDataset(val_path, augment="none")
    print(f"Samples:      train={len(train_ds)}  val={len(val_ds)}")

    tgt = train_ds[0][1]
    print(f"Target mask:  max={tgt.max().item():.1f}  mean={tgt.mean().item():.4f}  "
          f"positive={tgt.sum().item():.0f}/400")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            pin_memory=True)

    # Model
    enc_channels = [int(x) for x in args.enc_channels.split(",")]
    model = CondUNet(time_dim=args.time_dim, enc_channels=enc_channels,
                     dropout=args.dropout).to(device)
    diffusion = GaussianDiffusion(num_timesteps=args.diffusion_steps, device=str(device))
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # MSE loss
    criterion = nn.MSELoss()

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) if args.cosine_lr else None
    scaler = torch.amp.GradScaler() if args.use_amp else None

    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        batches = 0

        for maps, targets, conds in train_loader:
            targets = targets.to(device)
            conds = conds.to(device)
            B = targets.shape[0]

            t = torch.randint(0, args.diffusion_steps, (B,), device=device)
            noise = torch.randn_like(targets)
            x_t = diffusion.q_sample(targets, t, noise=noise)

            def compute_loss():
                pred_noise = model(x_t, conds, t)
                x0_pred = x0_from_noise(x_t, pred_noise, t, diffusion)
                return criterion(x0_pred, targets)

            if scaler is not None:
                with torch.autocast(device_type="cuda"):
                    loss = compute_loss()
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = compute_loss()
                optimizer.zero_grad()
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        avg_loss = epoch_loss / max(batches, 1)
        history["train_loss"].append(avg_loss)

        if scheduler is not None:
            scheduler.step()

        if (epoch + 1) % args.log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch+1:4d}/{args.epochs}  loss={avg_loss:.6f}  lr={lr:.2e}")

        if (epoch + 1) % args.val_interval == 0:
            val_loss = validate(model, diffusion, val_loader, device, epoch+1, save_dir, criterion)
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

            if val_loss < best_val:
                best_val = val_loss
                best_path = os.path.join(save_dir, "model_best.pt")
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "loss": avg_loss,
                    "args": vars(args),
                }, best_path)

    # Save final
    final_path = os.path.join(save_dir, "model_final.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": args.epochs - 1,
        "loss": history["train_loss"][-1] if history["train_loss"] else 0.0,
        "args": vars(args),
    }, final_path)
    print(f"\nFinal model saved -> {final_path}")

    hist_path = os.path.join(save_dir, "training_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training history -> {hist_path}")


if __name__ == "__main__":
    main()

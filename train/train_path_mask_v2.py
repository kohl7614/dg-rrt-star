"""Train upgraded diffusion model on v2 path-mask data.

- Upgraded CondUNet (models.unet) with SpatialTransformer
- Dice+BCE loss (losses.dice_bce)
- Gaussian disk masks (sigma=1.0)
- AMP + cosine LR
"""

from __future__ import annotations

import argparse, json, os, sys
from typing import Dict, Optional

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.unet import CondUNet
from models.diffusion import GaussianDiffusion
from losses.dice_bce import dice_bce_loss


# ======================================================================
# Dataset
# ======================================================================

class PathMaskV2Dataset(Dataset):
    def __init__(self, pt_path: str, augment: str = "full"):
        data = torch.load(pt_path, weights_only=False)
        self.maps = data["maps"]
        self.masks = data["path_masks"]
        self.starts = data["starts"]
        self.goals = data["goals"]
        self.augment = augment

    def __len__(self):
        return len(self.maps)

    def __getitem__(self, idx):
        grid = self.maps[idx].float().unsqueeze(0)
        mask = self.masks[idx].unsqueeze(0)
        h = w = 20
        cond = torch.tensor([
            self.starts[idx, 0] / w,
            self.starts[idx, 1] / h,
            self.goals[idx, 0] / w,
            self.goals[idx, 1] / h,
        ], dtype=torch.float32)

        if self.augment in ("simple", "full"):
            if torch.rand(1).item() < 0.5:
                grid = torch.flip(grid, dims=[-1])
                mask = torch.flip(mask, dims=[-1])
                cond = cond.clone(); cond[0] = 1 - cond[0]; cond[2] = 1 - cond[2]
            if torch.rand(1).item() < 0.5:
                grid = torch.flip(grid, dims=[-2])
                mask = torch.flip(mask, dims=[-2])
                cond = cond.clone(); cond[1] = 1 - cond[1]; cond[3] = 1 - cond[3]

        return grid, mask, cond


# ======================================================================
# x0 reconstruction helper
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
def validate(model, diffusion, val_loader, device):
    model.eval()
    total = 0.0; n = 0
    for maps, targets, conds in val_loader:
        maps, targets, conds = maps.to(device), targets.to(device), conds.to(device)
        B = targets.shape[0]
        t = torch.randint(0, diffusion.num_timesteps, (B,), device=device)
        noise = torch.randn_like(targets)
        x_t = diffusion.q_sample(targets, t, noise=noise)
        pred_noise = model(x_t, conds, t)
        x0_pred = x0_from_noise(x_t, pred_noise, t, diffusion)
        total += dice_bce_loss(x0_pred, targets).item() * B
        n += B
    model.train()
    return total / max(n, 1)


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Train upgraded UNet on v2 path-mask data")
    parser.add_argument("--train_data", type=str, default="data/path_mask_v2_train.pt")
    parser.add_argument("--val_data", type=str, default="data/path_mask_v2_val.pt")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--cosine_lr", action="store_true", default=True)
    parser.add_argument("--time_dim", type=int, default=128)
    parser.add_argument("--enc_channels", type=str, default="64,128,256,512")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--diffusion_steps", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="models/checkpoints_path_mask_v2")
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
    print(f"Batch size:   {args.batch_size}")
    print(f"LR:           {args.lr:.1e}")

    train_ds = PathMaskV2Dataset(train_path, augment=args.augment)
    val_ds = PathMaskV2Dataset(val_path, augment="none")
    print(f"Samples:      train={len(train_ds)}  val={len(val_ds)}")

    tgt = train_ds[0][1]
    print(f"Target mask:  max={tgt.max().item():.2f}  mean={tgt.mean().item():.4f}  "
          f"frac>0.5={(tgt>0.5).float().mean().item():.2%}")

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

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) if args.cosine_lr else None
    scaler = torch.amp.GradScaler() if args.use_amp else None

    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0; batches = 0

        for maps, targets, conds in train_loader:
            targets, conds = targets.to(device), conds.to(device)
            B = targets.shape[0]
            t = torch.randint(0, args.diffusion_steps, (B,), device=device)
            noise = torch.randn_like(targets)
            x_t = diffusion.q_sample(targets, t, noise=noise)

            def compute_loss():
                pred_noise = model(x_t, conds, t)
                x0_pred = x0_from_noise(x_t, pred_noise, t, diffusion)
                return dice_bce_loss(x0_pred, targets)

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

            epoch_loss += loss.item(); batches += 1

        avg_loss = epoch_loss / max(batches, 1)
        history["train_loss"].append(avg_loss)
        if scheduler is not None:
            scheduler.step()

        if (epoch + 1) % args.log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch+1:4d}/{args.epochs}  loss={avg_loss:.6f}  lr={lr:.2e}")

        if (epoch + 1) % args.val_interval == 0:
            val_loss = validate(model, diffusion, val_loader, device)
            history["val_loss"].append(val_loss)
            print(f"  [val]  val_loss={val_loss:.6f}")

            ckpt_path = os.path.join(save_dir, f"ckpt_epoch_{epoch+1:04d}.pt")
            torch.save({"model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch, "loss": avg_loss, "args": vars(args)}, ckpt_path)

            if val_loss < best_val:
                best_val = val_loss
                torch.save({"model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "epoch": epoch, "loss": avg_loss, "args": vars(args)},
                           os.path.join(save_dir, "model_best.pt"))

    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": args.epochs-1,
                "loss": history["train_loss"][-1] if history["train_loss"] else 0.0,
                "args": vars(args)}, os.path.join(save_dir, "model_final.pt"))
    print(f"\nFinal model -> {save_dir}/model_final.pt")

    with open(os.path.join(save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()

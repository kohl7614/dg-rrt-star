"""Train UNet_Medium WITH FiLM condition on A+C diverse start/goal data.
Paper parameters: AdamW lr=2e-4, batch=8, AMP, Dice+Weighted BCE loss.
Target: Val Dice >= 0.75.
"""
import argparse, json, os, sys, time
from contextlib import nullcontext
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.unet_32 import UNet_Medium

# ============================================================================
# Dice + Weighted BCE Loss (paper Section 2.4)
# ============================================================================

def dice_bce_loss(pred_logits, target, smooth=1.0):
    pred = torch.sigmoid(pred_logits)
    intersection = (pred * target).sum(dim=[2, 3])
    dice = (2.0 * intersection + smooth) / (pred.sum(dim=[2, 3]) + target.sum(dim=[2, 3]) + smooth)
    dice_loss = (1.0 - dice).mean()
    pos_frac = target.mean().clamp(1e-4, 1.0)
    pos_weight = (1.0 - pos_frac) / pos_frac
    bce = nn.functional.binary_cross_entropy_with_logits(pred_logits, target, pos_weight=pos_weight)
    return bce + dice_loss

# ============================================================================
# Dataset with FiLM conditions
# ============================================================================

class HeatmapDatasetAC(Dataset):
    def __init__(self, pt_path: str, augment: bool = True):
        data = torch.load(pt_path, weights_only=False)
        self.maps = data["maps"]
        self.heatmaps = data["heatmaps"]
        self.starts = data["starts"]
        self.goals = data["goals"]
        self.augment = augment

    def __len__(self): return len(self.maps)

    def __getitem__(self, idx):
        m = self.maps[idx]
        h = self.heatmaps[idx]
        s = self.starts[idx]
        g = self.goals[idx]
        cond = torch.cat([s, g])
        if self.augment:
            if torch.rand(1).item() < 0.5:
                m = torch.flip(m, dims=[-1])
                h = torch.flip(h, dims=[-1])
                cond[0] = 1.0 - cond[0]
                cond[2] = 1.0 - cond[2]
            if torch.rand(1).item() < 0.5:
                m = torch.flip(m, dims=[-2])
                h = torch.flip(h, dims=[-2])
                cond[1] = 1.0 - cond[1]
                cond[3] = 1.0 - cond[3]
        return m, h, cond

# ============================================================================
# Validation
# ============================================================================

@torch.no_grad()
def validate(model, val_loader, device):
    model.eval()
    total_loss, total_dice, n = 0.0, 0.0, 0
    for maps, hms, conds in val_loader:
        maps, hms, conds = maps.to(device), hms.to(device), conds.to(device)
        with autocast("cuda") if device.type == "cuda" else nullcontext():
            pred = model(maps, conds)
            loss = dice_bce_loss(pred, hms)
            pred_sig = torch.sigmoid(pred)
            intersection = (pred_sig * hms).sum(dim=[2, 3])
            dice_val = (2.0 * intersection + 1.0) / (pred_sig.sum(dim=[2, 3]) + hms.sum(dim=[2, 3]) + 1.0)
            total_dice += dice_val.sum().item()
        total_loss += loss.item() * maps.shape[0]
        n += maps.shape[0]
    model.train()
    return total_loss / max(n, 1), total_dice / max(n, 1)

# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, default="data/final_32_ac_train.pt")
    parser.add_argument("--val_data", type=str, default="data/final_32_ac_val.pt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accum_steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--save_dir", type=str, default="models/final_32_ac")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--val_interval", type=int, default=2)
    parser.add_argument("--target_dice", type=float, default=0.75)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(repo, args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Train: {args.train_data}  Val: {args.val_data}")

    train_ds = HeatmapDatasetAC(os.path.join(repo, args.train_data), augment=True)
    val_ds = HeatmapDatasetAC(os.path.join(repo, args.val_data), augment=False)
    print(f"Samples: train={len(train_ds)}  val={len(val_ds)}")

    tgt = train_ds[0][1]
    print(f"Heatmap mean={tgt.mean().item():.4f}  >0.5={(tgt>0.5).float().mean().item():.1%}")

    pin_memory_flag = True if device.type == "cuda" else False
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              pin_memory=pin_memory_flag, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            pin_memory=pin_memory_flag, num_workers=0)

    model = UNet_Medium(in_channels=1, out_channels=1, use_condition=True, cond_dim=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params:,}  (FiLM condition ENABLED)")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler("cuda") if device.type == "cuda" else None
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    history = {"train_loss": [], "val_loss": [], "val_dice": []}
    best_val_dice = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    reached_target = False

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        batches = 0
        optimizer.zero_grad()

        for i, (maps, hms, conds) in enumerate(train_loader):
            maps, hms, conds = maps.to(device), hms.to(device), conds.to(device)

            with autocast("cuda") if device.type == "cuda" else nullcontext():
                pred = model(maps, conds)
                loss = dice_bce_loss(pred, hms) / args.accum_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (i + 1) % args.accum_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()

            epoch_loss += loss.item() * args.accum_steps
            batches += 1

        avg_loss = epoch_loss / max(batches, 1)
        history["train_loss"].append(avg_loss)
        scheduler.step()

        if (epoch + 1) % args.log_interval == 0:
            elapsed = time.time() - t0
            lr = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch+1:4d}/{args.epochs}  "
                  f"loss={avg_loss:.6f}  lr={lr:.2e}  time={elapsed:.0f}s")

        if (epoch + 1) % args.val_interval == 0:
            val_loss, val_dice = validate(model, val_loader, device)
            history["val_loss"].append(val_loss)
            history["val_dice"].append(val_dice)
            print(f"  [val] loss={val_loss:.6f}  dice={val_dice:.4f}  "
                  f"best_dice={best_val_dice:.4f}  target={args.target_dice}")

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                best_epoch = epoch + 1
                epochs_no_improve = 0
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch, "loss": avg_loss, "val_dice": val_dice,
                    "args": vars(args),
                }, os.path.join(save_dir, "model_best.pt"))
            else:
                epochs_no_improve += args.val_interval

            if val_dice >= args.target_dice:
                print(f"  >>> Target Dice {args.target_dice} reached at epoch {epoch+1}! Stopping early.")
                reached_target = True
                break

            if (epoch + 1) % 50 == 0:
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch, "loss": avg_loss,
                }, os.path.join(save_dir, f"ckpt_{epoch+1:04d}.pt"))

            if epochs_no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch+1} "
                      f"(no dice improvement for {args.patience} val checks)")
                break

    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch, "loss": avg_loss,
        "args": vars(args),
    }, os.path.join(save_dir, "model_final.pt"))

    final_loss, final_dice = validate(model, val_loader, device)
    print(f"\nBest epoch: {best_epoch}  val_dice={best_val_dice:.4f}")
    print(f"Final val_loss={final_loss:.6f}  dice={final_dice:.4f}")
    print(f"Target reached: {reached_target}")
    print(f"Model -> {save_dir}/model_best.pt")

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

if __name__ == "__main__":
    main()

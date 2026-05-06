"""Train UNet_Medium on 32x32 heatmap prediction (direct, no diffusion).

Optimizations for ~8GB VRAM:
- batch_size=8, grad_accum=2 → effective batch 16
- AMP mixed precision
- CosineAnnealingLR 800 epochs
- Early stopping (120 epochs patience)
"""

import argparse, json, os, sys, time
from typing import Dict

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, random_split
from torch.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.unet_32 import UNet_Medium
from losses.dice_bce_balanced import balanced_dice_bce


# ======================================================================
# Dataset
# ======================================================================

class HeatmapDataset(Dataset):
    def __init__(self, pt_path: str, augment: str = "full"):
        data = torch.load(pt_path, weights_only=False)
        self.maps = data["maps"]          # (N, 1, 32, 32)
        self.heatmaps = data["heatmaps"]  # (N, 1, 32, 32)
        self.augment = augment

    def __len__(self): return len(self.maps)

    def __getitem__(self, idx):
        m = self.maps[idx]
        h = self.heatmaps[idx]
        if self.augment == "full":
            if torch.rand(1).item() < 0.5:
                m = torch.flip(m, dims=[-1])
                h = torch.flip(h, dims=[-1])
            if torch.rand(1).item() < 0.5:
                m = torch.flip(m, dims=[-2])
                h = torch.flip(h, dims=[-2])
        return m, h


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, default="data/final_32_train.pt")
    parser.add_argument("--val_data", type=str, default="data/final_32_val.pt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accum_steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="models/final_32")
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--val_interval", type=int, default=50)
    parser.add_argument("--patience", type=int, default=120)
    parser.add_argument("--augment", type=str, default="full")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(repo, args.train_data)
    val_path = os.path.join(repo, args.val_data)
    save_dir = os.path.join(repo, args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device:       {device}")
    print(f"Train:        {train_path}")
    print(f"Val:          {val_path}")
    print(f"Batch:        {args.batch_size} × {args.accum_steps} = {args.batch_size*args.accum_steps}")

    # Data
    train_ds = HeatmapDataset(train_path, augment=args.augment)
    val_ds = HeatmapDataset(val_path, augment="none")
    print(f"Samples:      train={len(train_ds)}  val={len(val_ds)}")

    tgt = train_ds[0][1]
    print(f"Heatmap:      mean={tgt.mean().item():.4f}  >0.5={(tgt>0.5).float().mean().item():.1%}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              pin_memory=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            pin_memory=True, num_workers=0)

    # Model
    model = UNet_Medium(in_channels=1, out_channels=1).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"Params:       {n:,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    start_epoch = 0

    # Resume
    if args.resume:
        print(f"Resuming from {args.resume} ...")
        ckpt = torch.load(os.path.join(repo, args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        print(f"  Start epoch: {start_epoch}")

    # Scheduler
    remaining = args.epochs - start_epoch
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining, eta_min=1e-6)

    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    if args.resume:
        # Load best known val from existing checkpoints (won't affect training)
        pass

    @torch.no_grad()
    def validate():
        model.eval()
        total, n = 0.0, 0
        for maps, hms in val_loader:
            maps, hms = maps.to(device), hms.to(device)
            with autocast("cuda"):
                pred = model(maps)
                loss = balanced_dice_bce(pred, hms)
            total += loss.item() * maps.shape[0]
            n += maps.shape[0]
        model.train()
        return total / max(n, 1)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        batches = 0
        optimizer.zero_grad()

        for i, (maps, hms) in enumerate(train_loader):
            maps, hms = maps.to(device), hms.to(device)

            with autocast("cuda"):
                pred = model(maps)
                loss = balanced_dice_bce(pred, hms) / args.accum_steps

            scaler.scale(loss).backward()

            if (i + 1) % args.accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * args.accum_steps
            batches += 1

        avg_loss = epoch_loss / max(batches, 1)
        history["train_loss"].append(avg_loss)
        scheduler.step()

        if (epoch + 1) % args.log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0
            print(f"epoch {epoch+1:4d}/{args.epochs}  "
                  f"loss={avg_loss:.6f}  lr={lr:.2e}  time={elapsed:.0f}s")

        if (epoch + 1) % args.val_interval == 0:
            val_loss = validate()
            history["val_loss"].append(val_loss)
            print(f"  [val]  val_loss={val_loss:.6f}  best={best_val:.6f}")

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch + 1
                epochs_no_improve = 0
                torch.save({"model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "epoch": epoch, "loss": avg_loss, "args": vars(args)},
                           os.path.join(save_dir, "model_best.pt"))
            else:
                epochs_no_improve += args.val_interval

            # Regular checkpoint
            torch.save({"model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch, "loss": avg_loss, "args": vars(args)},
                       os.path.join(save_dir, f"ckpt_{epoch+1:04d}.pt"))

            if epochs_no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch+1} (no improvement for {args.patience} epochs)")
                break

    # Save final
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch, "loss": avg_loss, "args": vars(args)},
               os.path.join(save_dir, "model_final.pt"))

    final_val = validate()
    print(f"\nBest epoch: {best_epoch}  val_loss={best_val:.6f}")
    print(f"Final val_loss: {final_val:.6f}")
    print(f"Model -> {save_dir}/model_best.pt")

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()

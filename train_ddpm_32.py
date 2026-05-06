"""Train DDPM diffusion model on 32x32 heatmap data.

Architecture: DiffusionUNet (14.2M params, T=500)
Loss: MSE(noise_pred, noise)
"""

import argparse, json, os, sys, time
from typing import Dict

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.diffusion_unet import DiffusionUNet
from diffusion_utils import DiffusionUtils


class HeatmapDataset(Dataset):
    def __init__(self, pt_path, augment="full"):
        data = torch.load(pt_path, weights_only=False)
        self.maps = data["maps"]
        self.heatmaps = data["heatmaps"]
        self.augment = augment

    def __len__(self): return len(self.maps)

    def __getitem__(self, idx):
        m, h = self.maps[idx], self.heatmaps[idx]
        if self.augment == "full":
            if torch.rand(1).item() < 0.5:
                m = torch.flip(m, dims=[-1]); h = torch.flip(h, dims=[-1])
            if torch.rand(1).item() < 0.5:
                m = torch.flip(m, dims=[-2]); h = torch.flip(h, dims=[-2])
        return m, h


@torch.no_grad()
def validate(model, diffusion, val_loader, device):
    model.eval()
    total, n = 0.0, 0
    for maps, hms in val_loader:
        maps, hms = maps.to(device), hms.to(device)
        B = maps.shape[0]
        t = torch.randint(0, diffusion.T, (B,), device=device)
        noise = torch.randn_like(hms)
        x_t = diffusion.q_sample(hms, t, noise)
        with autocast("cuda"):
            pred = model(x_t, maps, t)
            loss = nn.functional.mse_loss(pred, noise)
        total += loss.item() * B; n += B
    model.train()
    return total / max(n, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, default="data/final_32_train.pt")
    parser.add_argument("--val_data", type=str, default="data/final_32_val.pt")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--T", type=int, default=500)
    parser.add_argument("--time_dim", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="models/ddpm_32")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--val_interval", type=int, default=50)
    parser.add_argument("--patience", type=int, default=150)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(repo, args.train_data)
    val_path = os.path.join(repo, args.val_data)
    save_dir = os.path.join(repo, args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device:     {device}")
    print(f"T:          {args.T}")
    print(f"Batch:      {args.batch_size} x {args.accum} = {args.batch_size*args.accum}")
    print(f"Epochs:     {args.epochs}, LR: {args.lr:.1e}")

    train_ds = HeatmapDataset(train_path, augment="full")
    val_ds = HeatmapDataset(val_path, augment="none")
    print(f"Samples:    train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              pin_memory=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            pin_memory=True, num_workers=0)

    model = DiffusionUNet(time_dim=args.time_dim).to(device)
    diffusion = DiffusionUtils(T=args.T, device=str(device))
    n = sum(p.numel() for p in model.parameters())
    print(f"Params:     {n:,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0; batches = 0
        optimizer.zero_grad()

        for i, (maps, hms) in enumerate(train_loader):
            maps, hms = maps.to(device), hms.to(device)
            B = maps.shape[0]
            t = torch.randint(0, args.T, (B,), device=device)
            noise = torch.randn_like(hms)
            x_t = diffusion.q_sample(hms, t, noise)

            with autocast("cuda"):
                noise_pred = model(x_t, maps, t)
                loss = nn.functional.mse_loss(noise_pred, noise) / args.accum

            scaler.scale(loss).backward()

            if (i + 1) % args.accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * args.accum; batches += 1

        avg_loss = epoch_loss / max(batches, 1)
        history["train_loss"].append(avg_loss)
        scheduler.step()

        if (epoch + 1) % args.log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch+1:3d}/{args.epochs}  "
                  f"loss={avg_loss:.6f}  lr={lr:.2e}  "
                  f"t={int(time.time()-t0)}s")

        if (epoch + 1) % args.val_interval == 0:
            val_loss = validate(model, diffusion, val_loader, device)
            history["val_loss"].append(val_loss)
            print(f"  [val {epoch+1}] val_loss={val_loss:.6f}  best={best_val:.6f}")

            ckpt = {"model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch, "loss": avg_loss, "args": vars(args)}
            torch.save(ckpt, os.path.join(save_dir, f"ckpt_{epoch+1:04d}.pt"))

            if val_loss < best_val:
                best_val = val_loss; best_epoch = epoch + 1
                epochs_no_improve = 0
                torch.save(ckpt, os.path.join(save_dir, "model_best.pt"))
            else:
                epochs_no_improve += args.val_interval
                if epochs_no_improve >= args.patience:
                    print(f"  Early stop at epoch {epoch+1}")
                    break

    # Save final
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": args.epochs - 1, "loss": avg_loss,
                "args": vars(args)}, os.path.join(save_dir, "model_final.pt"))

    print(f"\nBest: epoch={best_epoch}  val_loss={best_val:.6f}")
    print(f"Model -> {save_dir}/model_best.pt")

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()

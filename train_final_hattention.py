"""Train upgraded UNet with condition FiLM + obstacle-aware loss.

Uses existing final_32 data. Trains 200 epochs, batch=8, accum=2.
Initializes from previous best model for faster convergence.
"""

import argparse, json, os, sys, time
from typing import Dict

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.unet_32 import UNet_Medium
from losses.dice_bce_balanced import balanced_dice_bce


class CondHeatmapDataset(Dataset):
    """Returns (obstacle_map, heatmap, obstacle_binary, start, goal)."""

    def __init__(self, pt_path, augment="full"):
        data = torch.load(pt_path, weights_only=False)
        self.maps = data["maps"]
        self.heatmaps = data["heatmaps"]
        self.starts = data.get("starts", torch.zeros(len(data["maps"]), 2))
        self.goals = data.get("goals", torch.zeros(len(data["maps"]), 2))
        self.augment = augment

    def __len__(self): return len(self.maps)

    def __getitem__(self, idx):
        m = self.maps[idx]; h = self.heatmaps[idx]
        s = self.starts[idx]; g = self.goals[idx]
        if self.augment == "full":
            if torch.rand(1).item() < 0.5:
                m = torch.flip(m, dims=[-1]); h = torch.flip(h, dims=[-1])
                s = s.clone(); s[0] = 1 - s[0]; g = g.clone(); g[0] = 1 - g[0]
            if torch.rand(1).item() < 0.5:
                m = torch.flip(m, dims=[-2]); h = torch.flip(h, dims=[-2])
                s = s.clone(); s[1] = 1 - s[1]; g = g.clone(); g[1] = 1 - g[1]
        cond = torch.cat([s / 20.0, g / 20.0])  # normalize to [0,1]
        return m, h, (m > 0.5).float(), cond


@torch.no_grad()
def validate(model, val_loader, device):
    model.eval()
    total, n = 0.0, 0
    for maps, hms, obs, cond in val_loader:
        maps, hms, obs, cond = maps.to(device), hms.to(device), obs.to(device), cond.to(device)
        with autocast("cuda"):
            pred = model(maps, cond)
            loss = balanced_dice_bce(pred, hms, obstacle_map=obs, obstacle_weight=0.1)
        total += loss.item() * maps.shape[0]; n += maps.shape[0]
    model.train()
    return total / max(n, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, default="data/final_32_train.pt")
    parser.add_argument("--val_data", type=str, default="data/final_32_val.pt")
    parser.add_argument("--pretrained", type=str, default="models/final_32/model_best.pt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="models/final_32")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--val_interval", type=int, default=25)
    args = parser.parse_args()

    repo = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(repo, args.train_data)
    val_path = os.path.join(repo, args.val_data)
    save_dir = os.path.join(repo, args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device:     {device}")
    print(f"Batch:      {args.batch_size} x {args.accum}")
    print(f"Epochs:     {args.epochs}, LR: {args.lr:.1e}")

    train_ds = CondHeatmapDataset(train_path, augment="full")
    val_ds = CondHeatmapDataset(val_path, augment="none")
    print(f"Samples:    train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              pin_memory=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            pin_memory=True, num_workers=0)

    model = UNet_Medium(in_channels=1, out_channels=1, use_condition=True).to(device)

    # Load pretrained weights (init_conv, encoders, bottleneck, SE)
    pt_path = os.path.join(repo, args.pretrained)
    if os.path.exists(pt_path):
        pt = torch.load(pt_path, map_location=device, weights_only=False)
        pt_sd = pt["model_state_dict"]
        # Load matching keys
        model_sd = model.state_dict()
        loaded = 0; skipped = 0
        for k in model_sd:
            if k in pt_sd and model_sd[k].shape == pt_sd[k].shape:
                model_sd[k] = pt_sd[k]; loaded += 1
            else:
                skipped += 1
        model.load_state_dict(model_sd)
        print(f"Pretrained:  loaded={loaded} layers, skipped={skipped}")
    else:
        print("Pretrained:  not found, training from scratch")

    n = sum(p.numel() for p in model.parameters())
    print(f"Params:      {n:,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_val = float("inf"); best_epoch = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train(); epoch_loss = 0.0; batches = 0
        optimizer.zero_grad()

        for i, (maps, hms, obs, cond) in enumerate(train_loader):
            maps, hms, obs, cond = maps.to(device), hms.to(device), obs.to(device), cond.to(device)

            with autocast("cuda"):
                pred = model(maps, cond)
                loss = balanced_dice_bce(pred, hms, obstacle_map=obs, obstacle_weight=0.1)
                loss = loss / args.accum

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
            print(f"epoch {epoch+1:3d}/{args.epochs}  loss={avg_loss:.6f}  lr={lr:.2e}  t={int(time.time()-t0)}s")

        if (epoch + 1) % args.val_interval == 0:
            val_loss = validate(model, val_loader, device)
            history["val_loss"].append(val_loss)
            print(f"  [val {epoch+1}] val_loss={val_loss:.6f}  best={best_val:.6f}")

            ckpt = {"model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch, "loss": avg_loss}
            torch.save(ckpt, os.path.join(save_dir, f"ckpt_h_{epoch+1:04d}.pt"))

            if val_loss < best_val:
                best_val = val_loss; best_epoch = epoch + 1
                torch.save(ckpt, os.path.join(save_dir, "model_hattention.pt"))

    torch.save({"model_state_dict": model.state_dict(), "epoch": args.epochs - 1,
                "optimizer_state_dict": optimizer.state_dict()},
               os.path.join(save_dir, "model_hattention_final.pt"))

    print(f"\nBest: epoch={best_epoch}  val_loss={best_val:.6f}")
    print(f"Model -> {save_dir}/model_hattention.pt")

    with open(os.path.join(save_dir, "history_hattention.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()

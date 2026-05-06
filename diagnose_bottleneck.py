"""Deep diagnosis: data quality, loss, model predictions."""
import os, sys, math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load data
repo = os.path.dirname(os.path.abspath(__file__))
train = torch.load(os.path.join(repo, "data/final_32_train_v2.pt"), weights_only=False)
val = torch.load(os.path.join(repo, "data/final_32_val_v2.pt"), weights_only=False)

print("=" * 60)
print("DATA DIAGNOSIS")
print("=" * 60)

# Check data structure
for label, d in [("train", train), ("val", val)]:
    maps = d["maps"]
    hms = d["heatmaps"]
    starts = d["starts"]
    goals = d["goals"]
    print(f"\n[{label}] {len(maps)} samples")
    print(f"  maps:       min={maps.min():.4f} max={maps.max():.4f} unique={len(torch.unique(maps))}")
    print(f"  heatmaps:   min={hms.min():.6f} max={hms.max():.6f} mean={hms.mean():.6f}")
    print(f"  heatmap>0:  {(hms>0).float().mean():.2%}")
    print(f"  heatmap>0.5: {(hms>0.5).float().mean():.2%}")
    print(f"  heatmap=1.0: {(hms==1.0).float().mean():.6%}")
    print(f"  starts:     range=({starts[:,0].min():.3f},{starts[:,0].max():.3f}) x ({starts[:,1].min():.3f},{starts[:,1].max():.3f})")
    print(f"  goals:      range=({goals[:,0].min():.3f},{goals[:,0].max():.3f}) x ({goals[:,1].min():.3f},{goals[:,1].max():.3f})")
    print(f"  unique starts: {len(torch.unique(starts, dim=0))}")
    print(f"  unique goals:  {len(torch.unique(goals, dim=0))}")

# Visualize 10 samples
fig, axes = plt.subplots(5, 4, figsize=(12, 15))
for i in range(5):
    idx = i * 100
    m = train["maps"][idx, 0].numpy()
    h = train["heatmaps"][idx, 0].numpy()
    s = train["starts"][idx].numpy()
    g = train["goals"][idx].numpy()

    # Obstacle map
    axes[i, 0].imshow(m, cmap="gray_r", vmin=0, vmax=1)
    sx_pix = int(s[0] * 31)
    sy_pix = int(s[1] * 31)
    gx_pix = int(g[0] * 31)
    gy_pix = int(g[1] * 31)
    axes[i, 0].scatter(sx_pix, sy_pix, c="green", s=50, marker="o", label="start")
    axes[i, 0].scatter(gx_pix, gy_pix, c="red", s=50, marker="x", label="goal")
    axes[i, 0].set_title(f"Sample {idx} Obstacle Map")

    # Ground truth heatmap
    axes[i, 1].imshow(h, cmap="hot", vmin=0, vmax=1)
    axes[i, 1].set_title(f"GT Heatmap mean={h.mean():.3f}")

    # Heatmap binarized at 0.5
    axes[i, 2].imshow(h > 0.5, cmap="gray")
    axes[i, 2].set_title(f"GT>0.5 {(h>0.5).mean():.1%}")

    # Overlay
    axes[i, 3].imshow(m, cmap="gray_r", vmin=0, vmax=1, alpha=0.6)
    axes[i, 3].imshow(h, cmap="hot", vmin=0, vmax=1, alpha=0.5)
    axes[i, 3].set_title("Overlay")

out_dir = os.path.join(repo, "figures")
os.makedirs(out_dir, exist_ok=True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "data_diagnosis.png"), dpi=150)
plt.close()
print(f"\nSaved: figures/data_diagnosis.png")

# ============================================================================
# Check heatmap generation parameters from first principles
# ============================================================================
print("\n" + "=" * 60)
print("HEATMAP GENERATION ANALYSIS")
print("=" * 60)

# Take one sample and analyze
sample_idx = 0
hm = train["heatmaps"][sample_idx, 0].numpy()
mp = train["maps"][sample_idx, 0].numpy()

# Heatmap statistics per sample
hm_means = []
hm_maxs = []
hm_pos_fracs = []
for i in range(len(train["heatmaps"])):
    h = train["heatmaps"][i, 0].numpy()
    hm_means.append(h.mean())
    hm_maxs.append(h.max())
    hm_pos_fracs.append((h > 0).mean())

hm_means = np.array(hm_means)
hm_maxs = np.array(hm_maxs)
hm_pos_fracs = np.array(hm_pos_fracs)

print(f"Per-sample heatmap mean: {hm_means.mean():.4f} +/- {hm_means.std():.4f}")
print(f"Per-sample heatmap max:  {hm_maxs.mean():.4f} +/- {hm_maxs.std():.4f}")
print(f"Per-sample pos fraction: {hm_pos_fracs.mean():.3f} +/- {hm_pos_fracs.std():.3f}")
print(f"Samples with max<0.5: {(hm_maxs < 0.5).sum()}/{len(hm_maxs)}")
print(f"Samples with max=1.0: {(hm_maxs >= 0.99).sum()}/{len(hm_maxs)}")

# Check if heatmaps overlap with obstacles
overlap_sum = 0
overlap_samples = 0
for i in range(min(100, len(train["heatmaps"]))):
    h = train["heatmaps"][i, 0].numpy()
    m = train["maps"][i, 0].numpy()
    overlap = (h > 0.1) & (m > 0.5)
    if overlap.sum() > 0:
        overlap_sum += overlap.sum()
        overlap_samples += 1
print(f"\nObstacle-heatmap overlap (>0.1): {overlap_sum} pixels in {overlap_samples}/100 samples")

# ============================================================================
# LOSS FUNCTION ANALYSIS
# ============================================================================
print("\n" + "=" * 60)
print("LOSS FUNCTION ANALYSIS")
print("=" * 60)

# Simulate different predictions and their losses
# Use actual batch from training data
batch_maps = train["maps"][:8].cuda() if torch.cuda.is_available() else train["maps"][:8]
batch_hm = train["heatmaps"][:8]
batch_cond = train["starts"][:8] if "starts" in train else torch.zeros(8, 2)
batch_cond2 = train["goals"][:8] if "goals" in train else torch.zeros(8, 2)
conds = torch.cat([batch_cond, batch_cond2], dim=1)

print(f"Target heatmap mean: {batch_hm.mean():.6f}")
print(f"Target heatmap >0.5: {(batch_hm>0.5).float().mean():.2%}")
print(f"Condition range: start=({batch_cond[:,0].min():.2f},{batch_cond[:,0].max():.2f}) goal=({batch_cond2[:,0].min():.2f},{batch_cond2[:,0].max():.2f})")

# Loss breakdown
pos_frac = batch_hm.mean().clamp(1e-4, 1.0)
pos_weight = (1.0 - pos_frac) / pos_frac
print(f"\npos_frac={pos_frac:.4f}  pos_weight={pos_weight:.2f}")

# Baseline: predict all zeros
pred_zeros = torch.full_like(batch_hm, -10.0)  # sigmoid(-10) ≈ 0
bce_zeros = F.binary_cross_entropy_with_logits(pred_zeros, batch_hm, pos_weight=pos_weight)
print(f"\nPredict all-zeros (sigmoid≈0): BCE={bce_zeros:.6f}")

# Predict mean
pred_mean = torch.full_like(batch_hm, math.log(pos_frac / (1 - pos_frac)))
bce_mean = F.binary_cross_entropy_with_logits(pred_mean, batch_hm, pos_weight=pos_weight)
print(f"Predict mean={pos_frac:.4f}: BCE={bce_mean:.6f}")

# Dice for all-zeros
p = torch.sigmoid(pred_zeros)
intersection = (p * batch_hm).sum(dim=[2,3])
dice = (2*intersection + 1) / (p.sum(dim=[2,3]) + batch_hm.sum(dim=[2,3]) + 1)
print(f"Dice (all-zeros): {dice.mean():.4f}")

# What prediction would give Dice=0.85?
# Dice = 2*|I| / (|P| + |T|)
# For target with |T| ≈ 0.1176 * 32 * 32 ≈ 120.4 pixels "on"
# To get Dice=0.85: 0.85 = 2*|I| / (|P| + 120.4)
# 0.85*(|P| + 120.4) = 2*|I|
# If model predicts exactly right: |P| = |I| = 120.4, Dice = 2*120.4/(120.4+120.4) = 1.0
# If model predicts |P| with 80% overlap: |I| = 0.8*|P|, |P| ≈ |T| = 120.4
# Dice = 2*0.8*120.4 / (120.4+120.4) = 0.8
print(f"\nTo reach Dice=0.85 with ideal precision:")
print(f"  Need ~85% overlap between pred and target")
print(f"  Mean abs error < 0.1 on positive pixels")

# ============================================================================
# MODEL PREDICTION ANALYSIS
# ============================================================================
print("\n" + "=" * 60)
print("MODEL PREDICTION ANALYSIS")
print("=" * 60)

from models.unet_32 import UNet_Medium

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet_Medium(in_channels=1, out_channels=1, use_condition=True, cond_dim=4).to(device)

# Load trained model
ckpt_path = os.path.join(repo, "models/final_32_v2/model_best.pt")
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint: epoch={ckpt.get('epoch','?')} val_dice={ckpt.get('val_dice','?'):.4f}")
else:
    print("No checkpoint found")

model.eval()

# Predict on a few samples
with torch.no_grad():
    for i in range(5):
        idx = i * 100
        m = train["maps"][idx:idx+1].to(device)
        s = train["starts"][idx:idx+1].to(device)
        g = train["goals"][idx:idx+1].to(device)
        cond = torch.cat([s, g], dim=1)
        gt = train["heatmaps"][idx, 0].numpy()

        pred = model(m, cond)
        pred_sig = torch.sigmoid(pred)[0, 0].cpu().numpy()

        # Per-sample Dice
        pred_t = torch.sigmoid(pred)[0:1].cpu()
        gt_t = train["heatmaps"][idx:idx+1]
        inter = (pred_t * gt_t).sum(dim=[2,3])
        dice_val = (2*inter + 1) / (pred_t.sum(dim=[2,3]) + gt_t.sum(dim=[2,3]) + 1)
        print(f"\nSample {idx}: Dice={dice_val.item():.4f}")
        print(f"  pred: min={pred_sig.min():.4f} max={pred_sig.max():.4f} mean={pred_sig.mean():.4f}")
        print(f"  pred>0.5: {(pred_sig>0.5).mean():.2%}")
        print(f"  GT:    min={gt.min():.4f} max={gt.max():.4f} mean={gt.mean():.4f}")
        print(f"  GT>0.5: {(gt>0.5).mean():.2%}")

# Visualize predictions
fig, axes = plt.subplots(5, 4, figsize=(14, 16))
with torch.no_grad():
    for i in range(5):
        idx = i * 100
        m = train["maps"][idx:idx+1].to(device)
        s = train["starts"][idx:idx+1].to(device)
        g = train["goals"][idx:idx+1].to(device)
        cond = torch.cat([s, g], dim=1)

        pred = model(m, cond)
        pred_sig = torch.sigmoid(pred)[0, 0].cpu().numpy()
        gt = train["heatmaps"][idx, 0].numpy()
        obs = train["maps"][idx, 0].numpy()

        axes[i, 0].imshow(obs, cmap="gray_r")
        sx = int(s[0,0].item()*31); sy = int(s[0,1].item()*31)
        gx = int(g[0,0].item()*31); gy = int(g[0,1].item()*31)
        axes[i, 0].scatter(sx, sy, c="green", s=40)
        axes[i, 0].scatter(gx, gy, c="red", s=40, marker="x")
        axes[i, 0].set_title(f"Sample {idx} Map")

        axes[i, 1].imshow(gt, cmap="hot", vmin=0, vmax=1)
        axes[i, 1].set_title("GT Heatmap")

        axes[i, 2].imshow(pred_sig, cmap="hot", vmin=0, vmax=1)
        axes[i, 2].set_title(f"Pred mean={pred_sig.mean():.3f}")

        axes[i, 3].imshow(pred_sig > 0.5, cmap="gray")
        axes[i, 3].set_title(f"Pred>0.5 {(pred_sig>0.5).mean():.1%}")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "prediction_diagnosis.png"), dpi=150)
plt.close()
print(f"\nSaved: figures/prediction_diagnosis.png")

# ============================================================================
# CHECK: Does the model just predict the same thing regardless of start/goal?
# ============================================================================
print("\n" + "=" * 60)
print("CONDITION SENSITIVITY CHECK")
print("=" * 60)

m = train["maps"][0:1].to(device)
# Try different conditions on same map
test_conds = [
    ("orig", torch.cat([train["starts"][0:1], train["goals"][0:1]], dim=1).to(device)),
    ("flip_xy", torch.tensor([[0.8, 0.8, 0.2, 0.2]], device=device)),
    ("zero", torch.zeros(1, 4, device=device)),
    ("random", torch.rand(1, 4, device=device)),
]

with torch.no_grad():
    for label, c in test_conds:
        p = torch.sigmoid(model(m, c))[0, 0].cpu().numpy()
        print(f"  {label:10s}: pred mean={p.mean():.4f} max={p.max():.4f} >0.5={(p>0.5).mean():.3f}")

print("\nDiagnosis complete.")

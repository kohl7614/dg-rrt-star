"""UNet_Medium: ResNet-style encoder-decoder with SE bottleneck.

- enc_channels = [64, 128, 256, 512]
- Two Conv+GN+SiLU per residual block
- Strided conv downsampling, nearest-neighbor upsampling
- Squeeze-and-Excitation at bottleneck
- ~10M parameters
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_groups(ch: int, target: int = 8) -> int:
    for g in range(min(target, ch), 0, -1):
        if ch % g == 0: return g
    return 1


class ResBlock(nn.Module):
    """Two Conv+GN+SiLU with residual connection and optional stride."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, stride=stride, bias=False)
        self.gn1 = nn.GroupNorm(_safe_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_safe_groups(out_ch), out_ch)
        self.act = nn.SiLU()

        self.skip = None
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(_safe_groups(out_ch), out_ch),
            )

    def forward(self, x):
        residual = self.skip(x) if self.skip is not None else x
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        h = self.act(h + residual)
        return h


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        reduced = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced),
            nn.SiLU(),
            nn.Linear(reduced, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class DecoderBlock(nn.Module):
    """Upsample → Conv → concat skip → ResBlock."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_in = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.gn_in = nn.GroupNorm(_safe_groups(out_ch), out_ch)
        self.res = ResBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        h = self.up(x)
        h = F.silu(self.gn_in(self.conv_in(h)))
        if h.shape[-2:] != skip.shape[-2:]:
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
        h = torch.cat([h, skip], dim=1)
        return self.res(h)


class CondFiLM(nn.Module):
    """Condition embedding: (start_x, start_y, goal_x, goal_y) → FiLM modulation."""

    def __init__(self, cond_dim: int = 4, hidden: int = 128, out_ch: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, 32), nn.SiLU(),
            nn.Linear(32, hidden), nn.SiLU(),
        )
        self.proj = nn.Linear(hidden, out_ch * 2)

    def forward(self, h, cond):
        """h: (B, C, H, W)  cond: (B, 4) → modulated h."""
        c = self.mlp(cond)               # (B, hidden)
        ss = self.proj(c)                # (B, C*2)
        scale, shift = ss.chunk(2, dim=1)
        return h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class UNet_Medium(nn.Module):
    """ResNet UNet with SE bottleneck + condition FiLM for heatmap prediction.

    Input:  (B, 1, 32, 32) obstacle map, cond (B, 4) optional start/goal
    Output: (B, 1, 32, 32) path heatmap
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 enc_channels=None, se_reduction: int = 8,
                 use_condition: bool = True, cond_dim: int = 4):
        super().__init__()
        if enc_channels is None:
            enc_channels = [64, 128, 256, 512]
        self.enc_channels = enc_channels
        self.use_condition = use_condition

        # Initial
        c0 = enc_channels[0]
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, c0, 3, padding=1, bias=False),
            nn.GroupNorm(_safe_groups(c0), c0),
            nn.SiLU(),
        )

        # Encoder
        self.encoders = nn.ModuleList()
        for i in range(len(enc_channels) - 1):
            self.encoders.append(
                ResBlock(enc_channels[i], enc_channels[i+1], stride=2)
            )

        # Bottleneck
        bn = enc_channels[-1]
        self.bottleneck = ResBlock(bn, bn, stride=1)
        self.se = SEBlock(bn, reduction=se_reduction)
        self.cond_film = CondFiLM(cond_dim=cond_dim, out_ch=bn) if use_condition else None

        # Decoder
        dec_in = enc_channels[-1]
        self.decoders = nn.ModuleList()
        for i in range(len(enc_channels) - 2, -1, -1):
            skip_ch = enc_channels[i]
            out_ch = enc_channels[i]
            self.decoders.append(DecoderBlock(dec_in, skip_ch, out_ch))
            dec_in = out_ch

        # Output
        self.out_conv = nn.Conv2d(enc_channels[0], out_channels, 1)

    def forward(self, x, cond=None):
        """x: (B, C, H, W), cond: (B, 4) optional → (B, out_c, H, W)."""
        h = self.init_conv(x)
        skips = [h]

        for enc in self.encoders:
            h = enc(h)
            skips.append(h)

        h = self.bottleneck(h)
        h = self.se(h)

        if self.use_condition and cond is not None and self.cond_film is not None:
            h = self.cond_film(h, cond)

        for dec, skip in zip(self.decoders, reversed(skips[:-1])):
            h = dec(h, skip)

        return self.out_conv(h)


# ======================================================================
# Quick test
# ======================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = UNet_Medium(in_channels=1, out_channels=1).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n:,}")

    x = torch.randn(4, 1, 32, 32, device=device)
    cond = torch.rand(4, 4, device=device)
    with torch.no_grad():
        out = model(x, cond)
    assert out.shape == x.shape, f"Shape: {out.shape} vs {x.shape}"
    print(f"Forward OK: {tuple(out.shape)}")

    # Test without condition
    with torch.no_grad():
        out2 = model(x)  # should still work
    print(f"Forward (no cond) OK: {tuple(out2.shape)}")

    # Train mode
    model.train()
    y = model(x, cond)
    loss = y.mean()
    loss.backward()
    print(f"Backward OK: loss={loss.item():.4f}")

    # Check memory
    if device.type == "cuda":
        mem = torch.cuda.max_memory_allocated() / 1e6
        print(f"Peak memory: {mem:.1f} MB")

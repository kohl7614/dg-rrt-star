"""Diffusion UNet: noise-prediction network for DDPM heatmap generation.

Input: noisy heatmap x_t (1,32,32) + obstacle map cond (1,32,32) → concatenated to (2,32,32)
Time: sinusoidal embedding → FiLM modulation at each block
Architecture mirrors UNet_Medium with ResBlocks + SE bottleneck
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch, target=8):
    for g in range(min(target, ch), 0, -1):
        if ch % g == 0: return g
    return 1


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class TimeMLP(nn.Module):
    def __init__(self, dim=128, out_dim=None):
        super().__init__()
        if out_dim is None: out_dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.SiLU(),
            nn.Linear(dim * 2, out_dim),
        )

    def forward(self, emb): return self.net(emb)


class FiLM(nn.Module):
    """Apply time embedding as scale+shift to feature maps."""
    def __init__(self, channels: int, time_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(time_dim, channels * 2)

    def forward(self, x, t_emb):
        ss = self.proj(t_emb)
        scale, shift = ss.chunk(2, dim=1)
        return x * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim=128, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, stride=stride, bias=False)
        self.gn1 = nn.GroupNorm(_gn(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_gn(out_ch), out_ch)
        self.film = FiLM(out_ch, time_dim)
        self.act = nn.SiLU()
        self.skip = None
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(_gn(out_ch), out_ch),
            )

    def forward(self, x, t_emb):
        r = self.skip(x) if self.skip is not None else x
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        h = self.film(h, t_emb)
        return self.act(h + r)


class SEBlock(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        red = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, red), nn.SiLU(),
            nn.Linear(red, ch), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)[:, :, None, None]


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, time_dim=128):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.gn = nn.GroupNorm(_gn(out_ch), out_ch)
        self.res = ResBlock(out_ch + skip_ch, out_ch, time_dim)

    def forward(self, x, skip, t_emb):
        h = self.up(x)
        h = F.silu(self.gn(self.conv(h)))
        if h.shape[-2:] != skip.shape[-2:]:
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
        h = torch.cat([h, skip], dim=1)
        return self.res(h, t_emb)


class DiffusionUNet(nn.Module):
    """Noise-prediction UNet for DDPM heatmap generation.

    Input:  x_t (B,1,32,32) + cond (B,1,32,32) → concat → (B,2,32,32)
    Time:   t (B,) → sinusoidal → FiLM at each ResBlock
    Output: predicted noise (B,1,32,32)
    """

    def __init__(self, enc_channels=None, time_dim=128, se_reduction=8):
        super().__init__()
        if enc_channels is None:
            enc_channels = [64, 128, 256, 512]
        self.time_dim = time_dim

        # Time embedding
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            TimeMLP(time_dim, time_dim),
        )

        # Initial: 2 channels (x_t + cond) → enc[0]
        c0 = enc_channels[0]
        self.init_conv = nn.Sequential(
            nn.Conv2d(2, c0, 3, padding=1, bias=False),
            nn.GroupNorm(_gn(c0), c0),
            nn.SiLU(),
        )

        # Encoder
        self.encoders = nn.ModuleList()
        for i in range(len(enc_channels) - 1):
            self.encoders.append(
                ResBlock(enc_channels[i], enc_channels[i + 1], time_dim, stride=2)
            )

        # Bottleneck
        bn = enc_channels[-1]
        self.bottleneck_res = ResBlock(bn, bn, time_dim)
        self.bottleneck_se = SEBlock(bn, se_reduction)

        # Decoder
        dec_in = bn
        self.decoders = nn.ModuleList()
        for i in range(len(enc_channels) - 2, -1, -1):
            self.decoders.append(DecoderBlock(dec_in, enc_channels[i], enc_channels[i], time_dim))
            dec_in = enc_channels[i]

        # Output: single-channel noise
        self.out_conv = nn.Conv2d(enc_channels[0], 1, 1)

    def forward(self, x_t, cond, t):
        """Predict noise.

        x_t:   (B, 1, H, W) noisy heatmap
        cond:  (B, 1, H, W) obstacle map
        t:     (B,) integer timestep
        Returns: (B, 1, H, W) predicted noise
        """
        t_emb = self.time_emb(t)  # (B, time_dim)

        # Concatenate input
        h = torch.cat([x_t, cond], dim=1)  # (B, 2, H, W)
        h = self.init_conv(h)

        skips = [h]
        for enc in self.encoders:
            h = enc(h, t_emb)
            skips.append(h)

        h = self.bottleneck_res(h, t_emb)
        h = self.bottleneck_se(h)

        for dec, skip in zip(self.decoders, reversed(skips[:-1])):
            h = dec(h, skip, t_emb)

        return self.out_conv(h)


# ======================================================================
# Quick test
# ======================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = DiffusionUNet().to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n:,}")

    B = 2
    x_t = torch.randn(B, 1, 32, 32, device=device)
    cond = torch.rand(B, 1, 32, 32, device=device)
    t = torch.randint(0, 1000, (B,), device=device)

    with torch.no_grad():
        out = model(x_t, cond, t)
    assert out.shape == x_t.shape, f"Shape: {out.shape} vs {x_t.shape}"
    print(f"Forward OK: {tuple(out.shape)}")

    model.train()
    y = model(x_t, cond, t)
    loss = y.mean()
    loss.backward()
    print(f"Backward OK: loss={loss.item():.4f}")

    print("All checks passed.")

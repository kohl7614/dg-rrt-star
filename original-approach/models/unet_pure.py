"""UNet_Medium (pure regression): ResNet-style encoder-decoder with SE bottleneck.
No FiLM conditioning — pure obstacle-map → heatmap regression.
Matches paper Section 2.3: enc_channels=[64,128,256,512], dec_channels=[256,128,64], ~13.7M params.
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
        return self.act(h + residual)

class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        reduced = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, reduced), nn.SiLU(),
            nn.Linear(reduced, channels), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)

class DecoderBlock(nn.Module):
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
        return self.res(torch.cat([h, skip], dim=1))

class UNet_Medium(nn.Module):
    """Pure obstacle-map → heatmap UNet. ~13.7M params. No conditioning."""
    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 enc_channels=None, se_reduction: int = 8):
        super().__init__()
        if enc_channels is None:
            enc_channels = [64, 128, 256, 512]
        self.enc_channels = enc_channels

        c0 = enc_channels[0]
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, c0, 3, padding=1, bias=False),
            nn.GroupNorm(_safe_groups(c0), c0), nn.SiLU(),
        )

        self.encoders = nn.ModuleList()
        for i in range(len(enc_channels) - 1):
            self.encoders.append(ResBlock(enc_channels[i], enc_channels[i+1], stride=2))

        bn = enc_channels[-1]
        self.bottleneck = ResBlock(bn, bn, stride=1)
        self.se = SEBlock(bn, reduction=se_reduction)

        dec_in = enc_channels[-1]
        self.decoders = nn.ModuleList()
        for i in range(len(enc_channels) - 2, -1, -1):
            skip_ch = enc_channels[i]
            out_ch = enc_channels[i]
            self.decoders.append(DecoderBlock(dec_in, skip_ch, out_ch))
            dec_in = out_ch

        self.out_conv = nn.Conv2d(enc_channels[0], out_channels, 1)

    def forward(self, x):
        h = self.init_conv(x)
        skips = [h]
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)
        h = self.bottleneck(h)
        h = self.se(h)
        for dec, skip in zip(self.decoders, reversed(skips[:-1])):
            h = dec(h, skip)
        return self.out_conv(h)

# Test
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet_Medium(in_channels=1, out_channels=1).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n:,}")
    x = torch.randn(4, 1, 32, 32, device=device)
    with torch.no_grad():
        out = model(x)
    assert out.shape == x.shape, f"Shape: {out.shape} vs {x.shape}"
    print(f"Forward OK: {tuple(out.shape)}")
    model.train()
    y = model(x); loss = y.mean(); loss.backward()
    print(f"Backward OK: loss={loss.item():.4f}")
    print(f"Compliance: {13_700_000 - 100_000:,} <= {n:,} <= {13_700_000 + 100_000:,} = {13_600_000 <= n <= 13_800_000}")

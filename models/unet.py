"""Upgraded conditional UNet with SpatialTransformer bottleneck.

Architecture: enc [64,128,256,512] → bottleneck transformer → dec [256,128,64]
Parameters: ~3.5M
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Time embedding
# ======================================================================

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device).float() * -emb_scale)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


# ======================================================================
# Building blocks
# ======================================================================

def _safe_groups(channels: int, target: int) -> int:
    for g in range(min(target, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, gn_groups: int = 8):
        super().__init__()
        gi = _safe_groups(in_ch, gn_groups)
        go = _safe_groups(out_ch, gn_groups)
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch)
        self.norm1 = nn.GroupNorm(gi, in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1)
        self.norm2 = nn.GroupNorm(go, out_ch)
        self.act = nn.SiLU()

    def forward(self, x):
        h = self.act(self.norm1(self.depthwise(x)))
        return self.act(self.norm2(self.pointwise(h)))


class TimeCondMod(nn.Module):
    """FiLM modulation: inject time+condition via scale & shift."""
    def __init__(self, channels: int, time_dim: int):
        super().__init__()
        self.proj = nn.Linear(time_dim, channels * 2)

    def forward(self, h, temb):
        ss = self.proj(temb)
        scale, shift = ss.chunk(2, dim=1)
        return h * (1.0 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.1):
        super().__init__()
        self.conv = DepthwiseSeparableConv(in_ch, out_ch)
        self.dropout = nn.Dropout2d(dropout)
        self.mod = TimeCondMod(out_ch, time_dim)
        self.pool = nn.AvgPool2d(2)

    def forward(self, x, temb):
        h = self.conv(x)
        h = self.dropout(h)
        h = self.mod(h, temb)
        return self.pool(h)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.1):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_in = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm_in = nn.GroupNorm(_safe_groups(out_ch, 8), out_ch)
        self.conv_mix = DepthwiseSeparableConv(out_ch * 2, out_ch)
        self.dropout = nn.Dropout2d(dropout)
        self.mod = TimeCondMod(out_ch, time_dim)

    def forward(self, x, skip, temb):
        h = self.up(x)
        # Match spatial size to skip if needed (odd dimensions)
        if h.shape[-2:] != skip.shape[-2:]:
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
        h = F.silu(self.norm_in(self.conv_in(h)))
        h = torch.cat([h, skip], dim=1)
        h = self.conv_mix(h)
        h = self.dropout(h)
        return self.mod(h, temb)


# ======================================================================
# Spatial Transformer (applied at bottleneck)
# ======================================================================

class SpatialTransformer(nn.Module):
    """Multi-head self-attention on spatial feature tokens.

    Input (B, C, H, W) → flatten spatial dims → attention → reshape back.
    """

    def __init__(self, dim: int, heads: int = 8, ff_mult: int = 2):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        assert dim % heads == 0, f"dim {dim} must be divisible by heads {heads}"

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj_out = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Linear(dim * ff_mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # Flatten spatial: (B, C, H, W) → (B, H*W, C)
        tokens = x.reshape(B, C, H * W).permute(0, 2, 1)

        # Self-attention with residual
        residual = tokens
        tokens_norm = self.norm1(tokens)
        qkv = self.qkv(tokens_norm).reshape(B, H * W, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
        # (B, heads, N, head_dim)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.permute(0, 2, 1, 3).reshape(B, H * W, C)
        tokens = residual + self.proj_out(attn)

        # FFN with residual
        tokens = tokens + self.ff(self.norm2(tokens))

        # Reshape back: (B, H*W, C) → (B, C, H, W)
        return tokens.permute(0, 2, 1).reshape(B, C, H, W)


# ======================================================================
# Upgraded CondUNet
# ======================================================================

class CondUNet(nn.Module):
    """Conditional UNet with SpatialTransformer bottleneck.

    Default: enc=[64,128,256,512], bottleneck transformer (512, 8 heads),
    dec=[256,128,64].  ~3.5M parameters.
    """

    def __init__(
        self,
        time_dim: int = 128,
        enc_channels: Optional[List[int]] = None,
        dec_channels: Optional[List[int]] = None,
        dropout: float = 0.1,
        use_transformer: bool = True,
        trans_heads: int = 8,
    ):
        super().__init__()
        if enc_channels is None:
            enc_channels = [64, 128, 256, 512]
        if dec_channels is None:
            dec_channels = [256, 128, 64]

        self.time_dim = time_dim
        self.dropout = dropout

        # Time embedding
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Condition embedding
        self.cond_proj = nn.Sequential(
            nn.Linear(4, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Initial projection: 1 → enc_channels[0]
        c0 = enc_channels[0]
        self.init_conv = nn.Sequential(
            nn.Conv2d(1, c0, 3, padding=1),
            nn.GroupNorm(_safe_groups(c0, 8), c0),
            nn.SiLU(),
        )

        # Encoder
        self.encoders = nn.ModuleList()
        for i in range(len(enc_channels) - 1):
            self.encoders.append(
                EncoderBlock(enc_channels[i], enc_channels[i + 1], time_dim, dropout)
            )

        # Bottleneck
        bn_ch = enc_channels[-1]
        self.bottleneck = nn.Sequential(
            DepthwiseSeparableConv(bn_ch, bn_ch),
            nn.GroupNorm(_safe_groups(bn_ch, 8), bn_ch),
            nn.SiLU(),
            nn.Dropout2d(dropout),
        )
        self.bottleneck_mod = TimeCondMod(bn_ch, time_dim)

        # Spatial Transformer at bottleneck
        self.use_transformer = use_transformer
        if use_transformer:
            self.transformer = SpatialTransformer(bn_ch, heads=trans_heads)

        # Decoder: bn_ch → dec_channels[0] → dec_channels[1] → dec_channels[2]
        dec_in = bn_ch
        self.decoders = nn.ModuleList()
        for i, dc in enumerate(dec_channels):
            in_ch = dec_in if i == 0 else dec_channels[i - 1]
            self.decoders.append(DecoderBlock(in_ch, dc, time_dim, dropout))

        # Output
        self.out_conv = nn.Sequential(
            nn.Conv2d(dec_channels[-1], dec_channels[-1], 3, padding=1),
            nn.GroupNorm(_safe_groups(dec_channels[-1], 8), dec_channels[-1]),
            nn.SiLU(),
            nn.Conv2d(dec_channels[-1], 1, 1),
        )

        self._enc_channels = enc_channels
        self._dec_channels = dec_channels

    def forward(self, x, cond, timestep):
        # Fuse time + condition
        t_emb = self.time_emb(timestep)
        c_emb = self.cond_proj(cond)
        temb = t_emb + c_emb

        h = self.init_conv(x)
        skips = [h]

        # Encoder
        for enc in self.encoders:
            h = enc(h, temb)
            skips.append(h)

        # Bottleneck
        h = self.bottleneck(h)
        h = self.bottleneck_mod(h, temb)

        # Spatial Transformer
        if self.use_transformer:
            h = self.transformer(h)

        # Decoder — skips[:-1] reversed match dec_channels
        dec_skips = list(reversed(skips[:-1]))
        for dec, skip in zip(self.decoders, dec_skips):
            h = dec(h, skip, temb)

        return self.out_conv(h)


# ======================================================================
# Quick test
# ======================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = CondUNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    x = torch.randn(2, 1, 20, 20, device=device)
    cond = torch.rand(2, 4, device=device)
    t = torch.randint(0, 1000, (2,), device=device)

    with torch.no_grad():
        out = model(x, cond, t)
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"
    print(f"Forward OK — output shape: {tuple(out.shape)}")

    # Train mode + grad check
    model.train()
    out2 = model(x, cond, t)
    loss = out2.mean()
    loss.backward()
    print(f"Backward OK — loss={loss.item():.4f}")

    print("All checks passed.")

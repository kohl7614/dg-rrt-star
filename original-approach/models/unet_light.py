"""Lightweight conditional UNet for diffusion-model noise prediction."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Time-step encoding
# ======================================================================


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal position embedding for diffusion timesteps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """*t* : ``(B,)`` or ``(1,)`` int/long tensor → ``(B, dim)``."""
        device = t.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device).float() * -emb_scale)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)  # (B, half_dim)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


# ======================================================================
# Building blocks
# ======================================================================


class DepthwiseSeparableConv(nn.Module):
    """Depthwise 3×3 → Pointwise 1×1, each followed by GroupNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int, gn_groups: int = 8) -> None:
        super().__init__()
        gn_in = _safe_groups(in_ch, gn_groups)
        gn_out = _safe_groups(out_ch, gn_groups)
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch)
        self.norm1 = nn.GroupNorm(gn_in, in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1)
        self.norm2 = nn.GroupNorm(gn_out, out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.depthwise(x)))
        return self.act(self.norm2(self.pointwise(h)))


class TimeCondMod(nn.Module):
    """FiLM-style modulation: inject time+cond via scale & shift."""

    def __init__(self, channels: int, time_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(time_dim, channels * 2)

    def forward(self, h: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale_shift = self.proj(temb)  # (B, C*2)
        scale, shift = scale_shift.chunk(2, dim=1)
        return h * (1.0 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)


class EncoderBlock(nn.Module):
    """Depthwise-separable conv → dropout → time/cond modulation → 2× average-pool."""

    def __init__(
        self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.conv = DepthwiseSeparableConv(in_ch, out_ch)
        self.dropout = nn.Dropout2d(dropout)
        self.mod = TimeCondMod(out_ch, time_dim)
        self.pool = nn.AvgPool2d(2)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """Return features after depthwise-separable conv + dropout + modulation + 2× pool."""
        h = self.conv(x)
        h = self.dropout(h)
        h = self.mod(h, temb)
        return self.pool(h)


class DecoderBlock(nn.Module):
    """Nearest-neighbour upsample → conv → concat skip → DWS conv → dropout → modulation."""

    def __init__(
        self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_in = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm_in = nn.GroupNorm(_safe_groups(out_ch, 8), out_ch)
        # After concat with skip: out_ch (from up) + out_ch (from skip) = 2*out_ch
        self.conv_mix = DepthwiseSeparableConv(out_ch * 2, out_ch)
        self.dropout = nn.Dropout2d(dropout)
        self.mod = TimeCondMod(out_ch, time_dim)

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor, temb: torch.Tensor
    ) -> torch.Tensor:
        h = self.up(x)
        h = F.silu(self.norm_in(self.conv_in(h)))
        h = torch.cat([h, skip], dim=1)
        h = self.conv_mix(h)
        h = self.dropout(h)
        return self.mod(h, temb)


# ======================================================================
# Full UNet
# ======================================================================


class CondUNet(nn.Module):
    """Lightweight conditional UNet with separable convolutions and dropout.

    Parameters
    ----------
    time_dim : int
        Dimension of the time-step embedding and fused condition vector.
    enc_channels : list[int]
        Channel widths for the encoder path (final entry = bottleneck).
        Default ``[32, 64, 128]`` for ≈200 K parameters.
    dropout : float
        Dropout2d rate applied after each depthwise-separable conv block
        (encoder, decoder, bottleneck).  Not applied to the output layer.
    """

    def __init__(
        self,
        time_dim: int = 128,
        enc_channels: Optional[List[int]] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if enc_channels is None:
            enc_channels = [32, 64, 128]

        self.time_dim = time_dim
        self.dropout = dropout

        # --- Time embedding ---------------------------------------------------
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # --- Condition embedding ----------------------------------------------
        self.cond_proj = nn.Sequential(
            nn.Linear(4, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # --- Initial projection -----------------------------------------------
        self.init_conv = nn.Sequential(
            nn.Conv2d(1, enc_channels[0], 3, padding=1),
            nn.GroupNorm(_safe_groups(enc_channels[0], 8), enc_channels[0]),
            nn.SiLU(),
        )

        # --- Encoder ----------------------------------------------------------
        self.encoders = nn.ModuleList()
        for i in range(len(enc_channels) - 1):
            self.encoders.append(
                EncoderBlock(enc_channels[i], enc_channels[i + 1], time_dim, dropout)
            )

        # --- Bottleneck -------------------------------------------------------
        bn_ch = enc_channels[-1]
        self.bottleneck = nn.Sequential(
            DepthwiseSeparableConv(bn_ch, bn_ch),
            nn.GroupNorm(_safe_groups(bn_ch, 8), bn_ch),
            nn.SiLU(),
            nn.Dropout2d(dropout),
        )
        self.bottleneck_mod = TimeCondMod(bn_ch, time_dim)

        # --- Decoder ----------------------------------------------------------
        dec_channels = list(reversed(enc_channels))  # e.g. [128, 64, 32]
        self.decoders = nn.ModuleList()
        for i in range(len(dec_channels) - 1):
            self.decoders.append(
                DecoderBlock(dec_channels[i], dec_channels[i + 1], time_dim, dropout)
            )

        # --- Output (no dropout — keep output stable) -------------------------
        self.out_conv = nn.Sequential(
            nn.Conv2d(enc_channels[0], enc_channels[0], 3, padding=1),
            nn.GroupNorm(_safe_groups(enc_channels[0], 8), enc_channels[0]),
            nn.SiLU(),
            nn.Conv2d(enc_channels[0], 1, 1),
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the noise component added to *x* at *timestep*.

        Parameters
        ----------
        x : (B, 1, H, W)
            Noisy input map.
        cond : (B, 4)
            Normalised [start_x, start_y, goal_x, goal_y].
        timestep : (B,) or (1,)
            Integer diffusion step.

        Returns
        -------
        (B, 1, H, W)
            Predicted noise ε_θ(x_t, cond, t).
        """
        # Fuse time + condition
        t_emb = self.time_emb(timestep)       # (B, time_dim)
        c_emb = self.cond_proj(cond)           # (B, time_dim)
        temb = t_emb + c_emb

        # Initial
        h = self.init_conv(x)                  # (B, C0, H, W)

        # Encoder
        skips: List[torch.Tensor] = [h]
        for enc in self.encoders:
            h = enc(h, temb)
            skips.append(h)

        # Bottleneck
        h = self.bottleneck(h)
        h = self.bottleneck_mod(h, temb)

        # Decoder
        for dec, skip in zip(self.decoders, reversed(skips[:-1])):
            h = dec(h, skip, temb)

        # Output
        return self.out_conv(h)


# ======================================================================
# Helpers
# ======================================================================


def _safe_groups(channels: int, target: int) -> int:
    """Return the largest divisor of *channels* ≤ *target*."""
    for g in range(min(target, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


# ======================================================================
# Quick test
# ======================================================================

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {DEVICE}")

    # Default reduced config
    model = CondUNet(time_dim=128).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters (default): {total_params:,}")

    # Old config for comparison
    model_large = CondUNet(time_dim=128, enc_channels=[64, 128, 256]).to(DEVICE)
    large_params = sum(p.numel() for p in model_large.parameters())
    print(f"Total parameters (large):   {large_params:,}")
    print(f"Reduction: {(1 - total_params / large_params) * 100:.0f}%")

    B = 4
    H = W = 20
    x = torch.randn(B, 1, H, W, device=DEVICE)
    cond = torch.rand(B, 4, device=DEVICE)
    t = torch.randint(0, 1000, (B,), device=DEVICE)

    # Test default model
    with torch.no_grad():
        out = model(x, cond, t)
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"
    print(f"Forward pass — default model  OK  shape={tuple(out.shape)}")

    # Test large model (backward compat)
    with torch.no_grad():
        out_large = model_large(x, cond, t)
    assert out_large.shape == x.shape
    print(f"Forward pass — large model   OK  shape={tuple(out_large.shape)}")

    # Test with dropout disabled
    model_no_drop = CondUNet(time_dim=128, dropout=0.0).to(DEVICE)
    model_no_drop.eval()
    with torch.no_grad():
        out1 = model_no_drop(x, cond, t)
        out2 = model_no_drop(x, cond, t)
    assert torch.allclose(out1, out2), "Deterministic output expected with dropout=0"
    print("Dropout=0 determinism OK.")

    # Test train mode with dropout enabled
    model.train()
    with torch.no_grad():
        out_train = model(x, cond, t)
    print(f"Train mode forward — default model OK  shape={tuple(out_train.shape)}")

    print("All checks passed.")

"""Conditional DDPM / DDIM framework with Gaussian-diffusion helpers."""

from __future__ import annotations

import math
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow running as a script from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.unet_light import CondUNet  # noqa: E402


# ======================================================================
# Heatmap helper
# ======================================================================


def create_heatmap(
    coord: Tuple[float, float],
    map_size: Tuple[int, int] = (20, 20),
    sigma: float = 0.5,
) -> np.ndarray:
    """Create a 2-D Gaussian heatmap centred at *coord*.

    Parameters
    ----------
    coord : (x, y)
        Centre of the Gaussian in grid coordinates.
    map_size : (H, W)
        Output dimensions.
    sigma : float
        Standard deviation in grid-cell units.

    Returns
    -------
    np.ndarray of shape (H, W), dtype float32, values in [0, 1].
    """
    H, W = map_size
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32),
                         np.arange(W, dtype=np.float32),
                         indexing="ij")
    g = np.exp(-((xx - coord[0]) ** 2 + (yy - coord[1]) ** 2) / (2.0 * sigma ** 2))
    return g.astype(np.float32)


# ======================================================================
# Gaussian Diffusion
# ======================================================================


class GaussianDiffusion:
    """DDPM forward / reverse diffusion with DDIM fast sampling.

    Parameters
    ----------
    beta_start, beta_end : float
        Linear schedule endpoints.
    num_timesteps : int
        Total diffusion steps *T*.
    device : str
        Torch device for the precomputed tensors.
    """

    def __init__(
        self,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        num_timesteps: int = 1000,
        device: str = "cuda",
    ) -> None:
        self.num_timesteps = num_timesteps
        self.device = device

        # Linear schedule
        betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        # Buffers
        self.register("betas", betas)
        self.register("alphas", alphas)
        self.register("alpha_bars", alpha_bars)
        self.register("sqrt_alpha_bars", alpha_bars.sqrt())
        self.register("sqrt_one_minus_alpha_bars", (1.0 - alpha_bars).sqrt())
        self.register("sqrt_recip_alpha_bars", (1.0 / alpha_bars).sqrt())

        # DDPM posterior variance (simplified: β_tilde ≈ β_t)
        alpha_bar_prev = F.pad(alpha_bars[:-1], (1, 0), value=1.0)
        posterior_var = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bars)
        posterior_var = torch.clamp(posterior_var, min=1e-20)
        self.register("posterior_variance", posterior_var)
        self.register("posterior_log_var", torch.log(posterior_var))

    # ------------------------------------------------------------------
    # Registration helper
    # ------------------------------------------------------------------

    def register(self, name: str, t: torch.Tensor) -> None:
        self.__dict__[name] = t

    # ------------------------------------------------------------------
    # Forward diffusion
    # ------------------------------------------------------------------

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample from the forward process:  x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε.

        Parameters
        ----------
        x0 : (B, C, H, W)
            Clean data point.
        t : (B,) or (1,)
            Timestep indices.
        noise : (B, C, H, W) or None
            If ``None``, standard Gaussian noise is sampled internally.

        Returns
        -------
        x_t : (B, C, H, W)
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha_bar = _gather(self.sqrt_alpha_bars, t, x0)
        sqrt_one_minus = _gather(self.sqrt_one_minus_alpha_bars, t, x0)
        return sqrt_alpha_bar * x0 + sqrt_one_minus * noise

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def training_loss(
        self,
        model: CondUNet,
        x0: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Single-sample MSE loss.

        Parameters
        ----------
        model : CondUNet
            Noise-prediction network ε_θ.
        x0 : (B, 1, H, W)
            Clean target (e.g. heatmap).
        cond : (B, 4)
            Normalised start/goal coordinates.
        """
        B = x0.shape[0]
        t = torch.randint(0, self.num_timesteps, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise=noise)
        eps_pred = model(xt, cond, t)
        return F.mse_loss(eps_pred, noise)

    # ------------------------------------------------------------------
    # DDPM reverse step
    # ------------------------------------------------------------------

    @torch.no_grad()
    def p_sample(
        self,
        model: CondUNet,
        x: torch.Tensor,
        t: int,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Single DDPM reverse step: x_t → x_{t-1}.

        Parameters
        ----------
        x : (B, 1, H, W)
            Current noisy sample x_t.
        t : int
            Current timestep (≥ 0).
        cond : (B, 4)
        """
        B = x.shape[0]
        t_tensor = torch.full((B,), t, device=x.device, dtype=torch.long)

        eps = model(x, cond, t_tensor)                          # ε_θ(x_t, t, cond)

        beta_t = _gather(self.betas, t_tensor, x)
        alpha_t = _gather(self.alphas, t_tensor, x)
        alpha_bar_t = _gather(self.alpha_bars, t_tensor, x)

        # Mean: 1/√α_t · (x_t - β_t/√(1-ᾱ_t) · ε)
        coef = beta_t / _gather(self.sqrt_one_minus_alpha_bars, t_tensor, x)
        mean = (x - coef * eps) / alpha_t.sqrt()

        if t == 0:
            return mean

        noise = torch.randn_like(x)
        var = _gather(self.posterior_variance, t_tensor, x)
        return mean + var.sqrt() * noise

    # ------------------------------------------------------------------
    # DDPM full reverse (slow)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def p_sample_loop(
        self,
        model: CondUNet,
        shape: Tuple[int, ...],
        cond: torch.Tensor,
        progress: bool = False,
    ) -> torch.Tensor:
        """Iterate DDPM reverse from pure noise → x_0."""
        b = shape[0]
        x = torch.randn(shape, device=self.device)
        iterator = range(self.num_timesteps - 1, -1, -1)
        if progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="DDPM sampling")
        for t in iterator:
            x = self.p_sample(model, x, t, cond)
        return x

    # ------------------------------------------------------------------
    # DDIM fast sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def ddim_sample(
        self,
        model: CondUNet,
        shape: Tuple[int, ...],
        cond: torch.Tensor,
        steps: int = 20,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """DDIM sampling with a sub-sequence of *steps* timesteps.

        Parameters
        ----------
        model : CondUNet
        shape : (B, C, H, W)
        cond : (B, 4)
        steps : int
            Number of DDIM steps (≤ num_timesteps).
        eta : float
            0 = deterministic, 1 = full DDPM stochasticity.

        Returns
        -------
        x_0 : (B, C, H, W)
        """
        B = shape[0]
        device = self.device

        # Uniform sub-sequence + final 0
        stride = self.num_timesteps // steps
        timesteps = list(range(0, self.num_timesteps, stride))[:steps]
        timesteps_next = timesteps[1:] + [0]  # t_{i-1} for each t_i
        timesteps = timesteps[::-1]            # descending
        timesteps_next = timesteps_next[::-1]

        x = torch.randn(shape, device=device)
        for t, t_next in zip(timesteps, timesteps_next):
            t_tensor = torch.full((B,), t, device=device, dtype=torch.long)
            eps = model(x, cond, t_tensor)

            alpha_bar_t = _gather(self.alpha_bars, t_tensor, x)
            alpha_bar_next = _alpha_bar_at(t_next, self.alpha_bars, device, x)

            # Predicted x_0
            x0_pred = (x - (1.0 - alpha_bar_t).sqrt() * eps) / alpha_bar_t.sqrt()
            x0_pred = x0_pred.clamp(-1.0, 1.0)

            # Direction pointing to x_t
            dir_xt = (1.0 - alpha_bar_next).sqrt() * eps

            # Stochastic noise term
            if eta > 0 and t_next > 0:
                sigma = (
                    eta
                    * ((1.0 - alpha_bar_next) / (1.0 - alpha_bar_t)).sqrt()
                    * (1.0 - alpha_bar_t / alpha_bar_next).sqrt()
                )
                noise = torch.randn_like(x)
            else:
                sigma = 0.0
                noise = 0.0

            x = alpha_bar_next.sqrt() * x0_pred + dir_xt + sigma * noise

        return x


# ======================================================================
# Internal helpers
# ======================================================================


def _gather(vals: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Index *vals* by *t* and reshape to broadcast with *x*."""
    out = vals.gather(-1, t.clamp(0, vals.shape[0] - 1))
    return out.reshape([-1] + [1] * (x.ndim - 1))


def _alpha_bar_at(
    t: int,
    alpha_bars: torch.Tensor,
    device: torch.device,
    x: torch.Tensor,
) -> torch.Tensor:
    """Return ᾱ_t as a broadcastable tensor; t=0 → 1.0."""
    if t <= 0:
        return torch.tensor(1.0, device=device).expand_as(x[:, :1, :1, :1])
    val = alpha_bars[t]
    return val.expand_as(x[:, :1, :1, :1])


# ======================================================================
# Quick test
# ======================================================================

if __name__ == "__main__":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # --- Heatmap -----------------------------------------------------------
    hm = create_heatmap((10.0, 10.0), map_size=(20, 20), sigma=0.8)
    print(f"Heatmap shape: {hm.shape}, max={hm.max():.3f}")

    # --- Model & diffusion -------------------------------------------------
    model = CondUNet(time_dim=128, enc_channels=[64, 128, 256]).to(DEVICE)
    diffusion = GaussianDiffusion(num_timesteps=1000, device=DEVICE)

    B, H, W = 4, 20, 20
    x0 = torch.randn(B, 1, H, W, device=DEVICE)
    cond = torch.rand(B, 4, device=DEVICE)

    # Training loss
    loss = diffusion.training_loss(model, x0, cond)
    print(f"Training loss: {loss.item():.6f}")

    # Single DDPM reverse step
    t_mid = 500
    xt = diffusion.q_sample(x0, torch.tensor([t_mid], device=DEVICE))
    x_prev = diffusion.p_sample(model, xt, t_mid, cond)
    assert x_prev.shape == x0.shape
    print(f"DDPM p_sample  shape: {tuple(x_prev.shape)}")

    # DDIM fast sample
    x_ddim = diffusion.ddim_sample(model, (B, 1, H, W), cond, steps=10, eta=0.0)
    assert x_ddim.shape == x0.shape
    print(f"DDIM output   shape: {tuple(x_ddim.shape)}")

    # Deterministic DDIM should be consistent
    x_ddim2 = diffusion.ddim_sample(model, (B, 1, H, W), cond, steps=10, eta=0.0)
    print(f"DDIM consistent: {torch.allclose(x_ddim, x_ddim2)}")

    print("All checks passed.")

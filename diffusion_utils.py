"""DDPM beta schedule and DDIM sampling utilities."""

import torch
import torch.nn.functional as F


class DiffusionUtils:
    """DDPM forward diffusion + DDIM reverse sampling."""

    def __init__(self, T=500, beta_start=1e-4, beta_end=0.02, device="cuda"):
        self.T = T
        self.device = device

        # Linear beta schedule
        betas = torch.linspace(beta_start, beta_end, T, device=device)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bars = alpha_bars

        # Precompute for q_sample
        self.sqrt_alpha_bars = alpha_bars.sqrt()
        self.sqrt_one_minus_alpha_bars = (1.0 - alpha_bars).sqrt()

    def q_sample(self, x0, t, noise=None):
        """Forward diffusion: x_t = sqrt(alpha_bar_t)*x0 + sqrt(1-alpha_bar_t)*noise.

        x0:    (B, C, H, W) clean heatmap
        t:     (B,) integer timesteps in [0, T-1]
        noise: (B, C, H, W) optional pre-sampled noise
        """
        if noise is None:
            noise = torch.randn_like(x0)
        s_ab = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        s_1m = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)
        return s_ab * x0 + s_1m * noise

    @torch.no_grad()
    def ddim_sample(self, model, cond, shape, steps=10, eta=0.5):
        """DDIM reverse sampling from random noise.

        model: noise prediction network model(x_t, cond, t) -> noise
        cond:  (1, C, H, W) obstacle map (repeated for batch if needed)
        shape: (B, C, H, W) desired output shape
        steps: number of DDIM steps (subset of T)
        eta:   0.0 = deterministic, 1.0 = full DDPM stochasticity

        Returns: (B, C, H, W) generated heatmap (logits)
        """
        B = shape[0]
        device = self.device

        # Choose subset of timesteps
        times = torch.linspace(self.T - 1, 0, steps, dtype=torch.long, device=device)
        time_pairs = list(zip(times[:-1].tolist(), times[1:].tolist()))  # (t, t-1)

        # Start from pure noise
        x = torch.randn(shape, device=device)

        for t, t_prev in time_pairs:
            t_tensor = torch.full((B,), t, device=device, dtype=torch.long)
            t_prev_tensor = torch.full((B,), t_prev, device=device, dtype=torch.long)

            noise_pred = model(x, cond, t_tensor)

            # Predict x0
            ab_t = self.alpha_bars[t]
            ab_t_prev = self.alpha_bars[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
            sqrt_ab_t = ab_t.sqrt()
            sqrt_1m_ab_t = (1.0 - ab_t).sqrt()

            x0_pred = (x - sqrt_1m_ab_t * noise_pred) / sqrt_ab_t.clamp_min(1e-6)
            x0_pred = x0_pred.clamp(-10.0, 10.0)

            # Direction pointing to x_t
            dir_xt = (1.0 - ab_t_prev).sqrt()

            # Random noise (eta controls stochasticity)
            sigma_t = eta * ((1.0 - ab_t_prev) / (1.0 - ab_t)).sqrt() * (1.0 - ab_t / ab_t_prev.clamp_min(1e-6)).sqrt()
            noise = torch.randn_like(x) if eta > 0 else torch.zeros_like(x)

            x = ab_t_prev.sqrt() * x0_pred + dir_xt * noise_pred + sigma_t * noise

        return x

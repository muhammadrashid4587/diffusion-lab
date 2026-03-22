"""
Noise Scheduler - The Forward Diffusion Process

The core idea: gradually add Gaussian noise to data over T timesteps until
the data becomes indistinguishable from pure noise.

Beta Schedule:
    β_1, β_2, ..., β_T  (increasing noise levels, e.g., 0.0001 to 0.02)

Key quantities (precomputed for efficiency):
    α_t = 1 - β_t
    ᾱ_t = ∏(α_1 ... α_t)         -- cumulative product
    √ᾱ_t and √(1-ᾱ_t)           -- used in closed-form sampling

The magic: we can sample ANY noisy version x_t directly from x_0:
    q(x_t | x_0) = N(x_t; √ᾱ_t · x_0, (1 - ᾱ_t)I)
    x_t = √ᾱ_t · x_0 + √(1 - ᾱ_t) · ε,  where ε ~ N(0, I)

No need to iterate through t-1 steps — one operation gives us x_t.
"""

import torch
import numpy as np
from typing import Optional


class LinearNoiseScheduler:
    """
    Linear beta schedule as used in the original DDPM paper.

    Args:
        num_timesteps: Total diffusion steps T (e.g., 1000)
        beta_start: Starting noise level (default: 0.0001)
        beta_end: Final noise level (default: 0.02)
        device: torch device

    Example:
        >>> scheduler = LinearNoiseScheduler(num_timesteps=1000)
        >>> x_0 = torch.randn(4, 3, 32, 32)  # batch of images
        >>> t = scheduler.sample_timesteps(4)   # random timesteps
        >>> x_t, noise = scheduler.forward_process(x_0, t)
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cpu",
    ):
        self.num_timesteps = num_timesteps
        self.device = device

        # Linear beta schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)

        # Precompute useful quantities
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        # For reverse process
        self.sqrt_alphas = torch.sqrt(self.alphas)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # Posterior variance: β̃_t = β_t · (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
        alpha_bars_prev = torch.cat([torch.tensor([1.0], device=device), self.alpha_bars[:-1]])
        self.posterior_variance = self.betas * (1.0 - alpha_bars_prev) / (1.0 - self.alpha_bars)

    def forward_process(
        self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Add noise to clean images at timestep t.

        x_t = √ᾱ_t · x_0 + √(1 - ᾱ_t) · ε

        Args:
            x_0: Clean images (batch, C, H, W)
            t: Timestep indices (batch,)
            noise: Pre-generated noise (optional)

        Returns:
            x_t: Noisy images at timestep t
            noise: The noise that was added (needed for training)
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        # Gather coefficients for each sample's timestep
        sqrt_alpha_bar = self.sqrt_alpha_bars[t][:, None, None, None]
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bars[t][:, None, None, None]

        # Closed-form noisy sample
        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise
        return x_t, noise

    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        """Sample random timesteps uniformly from [0, T)."""
        return torch.randint(0, self.num_timesteps, (batch_size,), device=self.device)

    def get_variance(self, t: int) -> torch.Tensor:
        """Get posterior variance for timestep t."""
        if t == 0:
            return torch.tensor(0.0, device=self.device)
        return self.posterior_variance[t]


class CosineNoiseScheduler(LinearNoiseScheduler):
    """
    Cosine beta schedule (Nichol & Dhariwal, 2021).

    Produces a smoother noise schedule that works better in practice,
    especially for high-resolution images. The alpha_bar follows a
    cosine curve instead of being derived from a linear beta.
    """

    def __init__(self, num_timesteps: int = 1000, s: float = 0.008, device: str = "cpu"):
        self.num_timesteps = num_timesteps
        self.device = device

        # Cosine schedule: ᾱ_t = cos²((t/T + s) / (1 + s) · π/2)
        steps = torch.arange(num_timesteps + 1, dtype=torch.float64, device=device)
        f = torch.cos((steps / num_timesteps + s) / (1 + s) * (np.pi / 2)) ** 2
        alpha_bars = f / f[0]

        # Derive betas from alpha_bars (clipped for stability)
        betas = 1 - (alpha_bars[1:] / alpha_bars[:-1])
        self.betas = torch.clip(betas, 0.0001, 0.999).float()

        # Recompute all derived quantities
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)
        self.sqrt_alphas = torch.sqrt(self.alphas)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        alpha_bars_prev = torch.cat([torch.tensor([1.0], device=device), self.alpha_bars[:-1]])
        self.posterior_variance = self.betas * (1.0 - alpha_bars_prev) / (1.0 - self.alpha_bars)

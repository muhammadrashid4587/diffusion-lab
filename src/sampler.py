"""
DDPM Sampler - The Reverse Denoising Process

Starting from pure Gaussian noise x_T ~ N(0, I), we iteratively denoise:
    x_{t-1} = μ_θ(x_t, t) + σ_t · z,  where z ~ N(0, I)

The mean μ_θ is computed using the predicted noise ε_θ:
    μ_θ(x_t, t) = 1/√α_t · (x_t - β_t/√(1-ᾱ_t) · ε_θ(x_t, t))

This is the "reparameterization trick" — we predict noise instead of
directly predicting the clean image, which works much better in practice.
"""

import torch
import torch.nn as nn
from tqdm import tqdm
from typing import Optional

from .noise_scheduler import LinearNoiseScheduler


class DDPMSampler:
    """
    DDPM reverse process sampler.

    Args:
        model: Trained U-Net noise prediction model
        scheduler: Noise scheduler with precomputed coefficients
        device: torch device
    """

    def __init__(
        self,
        model: nn.Module,
        scheduler: LinearNoiseScheduler,
        device: str = "cpu",
    ):
        self.model = model
        self.scheduler = scheduler
        self.device = device

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        image_shape: tuple[int, ...],
        return_intermediates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Generate images by iteratively denoising from pure noise.

        Args:
            num_samples: Number of images to generate
            image_shape: (C, H, W) shape of each image
            return_intermediates: If True, also return intermediate denoising steps

        Returns:
            Generated images (num_samples, C, H, W), optionally with intermediates
        """
        self.model.eval()
        intermediates = []

        # Start from pure noise
        x = torch.randn(num_samples, *image_shape, device=self.device)

        for t in tqdm(reversed(range(self.scheduler.num_timesteps)), desc="Sampling", total=self.scheduler.num_timesteps):
            t_batch = torch.full((num_samples,), t, device=self.device, dtype=torch.long)

            # Predict noise
            predicted_noise = self.model(x, t_batch)

            # Compute mean: μ_θ = 1/√α_t · (x_t - β_t/√(1-ᾱ_t) · ε_θ)
            alpha = self.scheduler.alphas[t]
            alpha_bar = self.scheduler.alpha_bars[t]
            beta = self.scheduler.betas[t]

            mean = (1.0 / torch.sqrt(alpha)) * (
                x - (beta / torch.sqrt(1.0 - alpha_bar)) * predicted_noise
            )

            # Add noise for t > 0 (no noise at final step)
            if t > 0:
                variance = self.scheduler.get_variance(t)
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(variance) * noise
            else:
                x = mean

            if return_intermediates and t % (self.scheduler.num_timesteps // 10) == 0:
                intermediates.append(x.clone().cpu())

        # Clamp to [-1, 1] range
        x = torch.clamp(x, -1.0, 1.0)

        if return_intermediates:
            return x, intermediates
        return x

    @torch.no_grad()
    def sample_ddim(
        self,
        num_samples: int,
        image_shape: tuple[int, ...],
        num_inference_steps: int = 50,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """
        DDIM sampling — faster generation with fewer steps.

        DDIM (Song et al., 2020) is a non-Markovian variant that allows
        skipping steps. With eta=0, it's deterministic.

        Args:
            num_samples: Number of images
            image_shape: (C, H, W)
            num_inference_steps: Number of denoising steps (can be << T)
            eta: Stochasticity parameter (0 = deterministic DDIM, 1 = DDPM)
        """
        self.model.eval()

        # Subset of timesteps
        step_size = self.scheduler.num_timesteps // num_inference_steps
        timesteps = list(range(0, self.scheduler.num_timesteps, step_size))[::-1]

        x = torch.randn(num_samples, *image_shape, device=self.device)

        for i, t in enumerate(tqdm(timesteps, desc="DDIM Sampling")):
            t_batch = torch.full((num_samples,), t, device=self.device, dtype=torch.long)
            predicted_noise = self.model(x, t_batch)

            alpha_bar_t = self.scheduler.alpha_bars[t]

            # Predict x_0 from x_t and predicted noise
            x0_pred = (x - torch.sqrt(1 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alpha_bar_prev = self.scheduler.alpha_bars[t_prev]
            else:
                alpha_bar_prev = torch.tensor(1.0)

            # DDIM update
            sigma = eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_prev))
            direction = torch.sqrt(1 - alpha_bar_prev - sigma**2) * predicted_noise
            x = torch.sqrt(alpha_bar_prev) * x0_pred + direction

            if sigma > 0:
                x = x + sigma * torch.randn_like(x)

        return torch.clamp(x, -1.0, 1.0)

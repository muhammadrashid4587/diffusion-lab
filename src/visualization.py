"""Visualization utilities for diffusion models."""

import torch
import numpy as np
import matplotlib.pyplot as plt
from .dataset import unnormalize
from .noise_scheduler import LinearNoiseScheduler


def plot_noise_schedule(scheduler: LinearNoiseScheduler, save_path: str = "noise_schedule.png"):
    """Visualize beta, alpha, and alpha_bar curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    t = range(scheduler.num_timesteps)

    axes[0].plot(t, scheduler.betas.cpu().numpy())
    axes[0].set_title("β_t (noise added per step)")
    axes[0].set_xlabel("Timestep")

    axes[1].plot(t, scheduler.alphas.cpu().numpy())
    axes[1].set_title("α_t = 1 - β_t")
    axes[1].set_xlabel("Timestep")

    axes[2].plot(t, scheduler.alpha_bars.cpu().numpy())
    axes[2].set_title("ᾱ_t (cumulative signal retention)")
    axes[2].set_xlabel("Timestep")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def show_forward_process(
    x_0: torch.Tensor,
    scheduler: LinearNoiseScheduler,
    num_steps: int = 10,
    save_path: str = "forward_process.png",
):
    """Show an image getting progressively noisier."""
    fig, axes = plt.subplots(1, num_steps + 1, figsize=(2 * (num_steps + 1), 2))
    timesteps = np.linspace(0, scheduler.num_timesteps - 1, num_steps + 1, dtype=int)

    for i, t in enumerate(timesteps):
        t_tensor = torch.tensor([t])
        if t == 0:
            img = x_0[0]
        else:
            x_t, _ = scheduler.forward_process(x_0[:1], t_tensor)
            img = x_t[0]

        img = unnormalize(img).clamp(0, 1)
        if img.shape[0] == 1:
            axes[i].imshow(img.squeeze().cpu(), cmap="gray")
        else:
            axes[i].imshow(img.permute(1, 2, 0).cpu())
        axes[i].set_title(f"t={t}")
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def make_grid(images: torch.Tensor, nrow: int = 8, save_path: str = "samples.png"):
    """Arrange generated images in a grid."""
    images = unnormalize(images).clamp(0, 1)
    n = images.shape[0]
    ncol = min(nrow, n)
    nrow_actual = (n + ncol - 1) // ncol

    fig, axes = plt.subplots(nrow_actual, ncol, figsize=(ncol * 2, nrow_actual * 2))
    if nrow_actual == 1:
        axes = [axes]

    for i in range(nrow_actual):
        for j in range(ncol):
            idx = i * ncol + j
            ax = axes[i][j] if isinstance(axes[i], (list, np.ndarray)) else axes[j]
            if idx < n:
                img = images[idx]
                if img.shape[0] == 1:
                    ax.imshow(img.squeeze().cpu(), cmap="gray")
                else:
                    ax.imshow(img.permute(1, 2, 0).cpu())
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

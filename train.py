"""
DDPM Training Pipeline

Training is surprisingly simple:
1. Sample a clean image x_0 from the dataset
2. Sample a random timestep t ~ Uniform(0, T)
3. Sample noise ε ~ N(0, I)
4. Create noisy image: x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
5. Predict noise: ε_θ(x_t, t)
6. Loss = MSE(ε, ε_θ)

That's it. The model learns to reverse the diffusion process by
learning to predict what noise was added at each timestep.
"""

import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import copy

from src.noise_scheduler import LinearNoiseScheduler, CosineNoiseScheduler
from src.unet import UNet
from src.dataset import get_mnist_dataloader, get_cifar10_dataloader
from src.sampler import DDPMSampler
from src.visualization import make_grid


class EMA:
    """Exponential Moving Average of model weights for smoother generation."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.data.mul_(self.decay).add_(m_param.data, alpha=1 - self.decay)

    def get_model(self) -> nn.Module:
        return self.shadow


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Dataset
    if args.dataset == "mnist":
        dataloader = get_mnist_dataloader(args.batch_size, args.image_size)
        in_channels = 1
    else:
        dataloader = get_cifar10_dataloader(args.batch_size, args.image_size)
        in_channels = 3

    # Model
    model = UNet(
        in_channels=in_channels,
        base_channels=args.base_channels,
        channel_mults=(1, 2, 4),
        time_dim=256,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Noise scheduler
    scheduler = LinearNoiseScheduler(
        num_timesteps=args.timesteps, device=device
    )

    # Training setup
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()
    ema = EMA(model)
    sampler = DDPMSampler(model, scheduler, device)

    # Training loop
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch_idx, (images, _) in enumerate(pbar):
            images = images.to(device)

            # Sample timesteps and noise
            t = scheduler.sample_timesteps(images.shape[0])
            noise = torch.randn_like(images)
            x_t, _ = scheduler.forward_process(images, t, noise)

            # Predict noise
            noise_pred = model(x_t, t)
            loss = criterion(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        lr_scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(f"  Average Loss: {avg_loss:.4f}")

        # Generate samples periodically
        if (epoch + 1) % args.sample_every == 0:
            print("  Generating samples...")
            samples = sampler.sample(16, (in_channels, args.image_size, args.image_size))
            make_grid(samples, save_path=f"samples_epoch_{epoch+1}.png")

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            torch.save({
                "model": model.state_dict(),
                "ema": ema.get_model().state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
            }, f"checkpoint_epoch_{epoch+1}.pt")

    print("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DDPM")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "cifar10"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--sample_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=25)
    args = parser.parse_args()
    train(args)

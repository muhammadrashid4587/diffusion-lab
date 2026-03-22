"""
Dataset utilities for diffusion model training.

Images are normalized to [-1, 1] range because:
1. The forward process adds Gaussian noise centered at 0
2. At t=T, x_T ~ N(0, I) — the data should be in a similar range
3. The model predicts noise ε ~ N(0, I), symmetric around 0
"""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_mnist_dataloader(batch_size: int = 64, image_size: int = 32) -> DataLoader:
    """
    MNIST dataset normalized to [-1, 1].

    We resize to 32x32 for convenience (power of 2 for U-Net downsampling).
    """
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # [0,1] -> [-1,1]
    ])

    dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)


def get_cifar10_dataloader(batch_size: int = 64, image_size: int = 32) -> DataLoader:
    """
    CIFAR-10 dataset normalized to [-1, 1] with augmentation.
    """
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)


def unnormalize(x: torch.Tensor) -> torch.Tensor:
    """Convert from [-1, 1] back to [0, 1] for visualization."""
    return (x + 1.0) / 2.0

"""
U-Net Architecture for Diffusion Models

The denoising network ε_θ(x_t, t) takes a noisy image and a timestep,
and predicts the noise that was added. We use a U-Net architecture because:

1. Skip connections preserve spatial detail (important for image generation)
2. Encoder-decoder structure captures both local and global features
3. Time conditioning lets the same network handle all noise levels

Architecture:
    Encoder: [64] → [128] → [256] → [512]  (downsampling path)
    Bottleneck: [512] with self-attention
    Decoder: [512] → [256] → [128] → [64]  (upsampling path + skip connections)

Time is embedded using sinusoidal encoding (same idea as positional encoding
in Transformers) and injected into every residual block.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    """
    Sinusoidal time embedding, then project through MLP.

    Maps scalar timestep t to a d-dimensional vector that encodes
    "how noisy is this image?" information.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model * 4),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: Timestep indices (batch,)
        Returns:
            Time embeddings (batch, d_model * 4)
        """
        half_dim = self.d_model // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return self.mlp(emb)


class ResidualBlock(nn.Module):
    """
    Residual block with time embedding injection.

    x → GroupNorm → SiLU → Conv → + time_emb → GroupNorm → SiLU → Conv → + x
    """

    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels),
        )
        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        # Add time embedding (broadcast over spatial dims)
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(h)
        return h + self.shortcut(x)


class SelfAttention(nn.Module):
    """Self-attention for spatial feature maps at the bottleneck."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, C, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        attn = torch.einsum("bci,bcj->bij", q, k) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum("bij,bcj->bci", attn, v).reshape(B, C, H, W)
        return x + self.proj(out)


class DownBlock(nn.Module):
    """Encoder block: two ResBlocks + downsample."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, has_attn: bool = False):
        super().__init__()
        self.res1 = ResidualBlock(in_ch, out_ch, time_dim)
        self.res2 = ResidualBlock(out_ch, out_ch, time_dim)
        self.attn = SelfAttention(out_ch) if has_attn else nn.Identity()
        self.downsample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        x = self.attn(x)
        skip = x
        x = self.downsample(x)
        return x, skip


class UpBlock(nn.Module):
    """Decoder block: upsample + concat skip + two ResBlocks."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, has_attn: bool = False):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, in_ch, 4, stride=2, padding=1)
        self.res1 = ResidualBlock(in_ch + out_ch, out_ch, time_dim)  # concat skip
        self.res2 = ResidualBlock(out_ch, out_ch, time_dim)
        self.attn = SelfAttention(out_ch) if has_attn else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        x = self.attn(x)
        return x


class UNet(nn.Module):
    """
    U-Net for noise prediction in diffusion models.

    Args:
        in_channels: Input image channels (1 for MNIST, 3 for RGB)
        base_channels: Base channel count (doubled at each level)
        channel_mults: Channel multipliers per level (default: 1,2,4,8)
        time_dim: Time embedding dimension

    Example:
        >>> model = UNet(in_channels=1, base_channels=64)
        >>> x = torch.randn(4, 1, 32, 32)
        >>> t = torch.randint(0, 1000, (4,))
        >>> noise_pred = model(x, t)  # Same shape as x
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: tuple = (1, 2, 4),
        time_dim: int = 256,
    ):
        super().__init__()
        self.time_embedding = TimeEmbedding(time_dim)
        time_emb_dim = time_dim * 4

        # Input convolution
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Encoder path
        channels = [base_channels * m for m in channel_mults]
        self.down_blocks = nn.ModuleList()
        in_ch = base_channels
        for i, out_ch in enumerate(channels):
            self.down_blocks.append(DownBlock(in_ch, out_ch, time_emb_dim, has_attn=(i == len(channels) - 1)))
            in_ch = out_ch

        # Bottleneck
        self.mid_res1 = ResidualBlock(channels[-1], channels[-1], time_emb_dim)
        self.mid_attn = SelfAttention(channels[-1])
        self.mid_res2 = ResidualBlock(channels[-1], channels[-1], time_emb_dim)

        # Decoder path
        self.up_blocks = nn.ModuleList()
        for i, out_ch in enumerate(reversed(channels)):
            self.up_blocks.append(UpBlock(in_ch, out_ch, time_emb_dim, has_attn=(i == 0)))
            in_ch = out_ch

        # Output
        self.output_conv = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, in_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embedding(t)
        x = self.input_conv(x)

        # Encoder
        skips = []
        for block in self.down_blocks:
            x, skip = block(x, t_emb)
            skips.append(skip)

        # Bottleneck
        x = self.mid_res1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid_res2(x, t_emb)

        # Decoder
        for block in self.up_blocks:
            skip = skips.pop()
            x = block(x, skip, t_emb)

        return self.output_conv(x)

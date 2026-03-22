# Diffusion Lab

Denoising Diffusion Probabilistic Models (DDPM) from scratch in PyTorch.

## How Diffusion Models Work

```
FORWARD PROCESS (Adding Noise):
x_0 ──────► x_1 ──────► x_2 ──────► ... ──────► x_T
(clean)    (slight     (more          ...        (pure
 image)     noise)      noise)                    noise)

REVERSE PROCESS (Denoising - what we learn):
x_T ──────► x_{T-1} ──────► ... ──────► x_1 ──────► x_0
(pure       (slightly        ...        (almost      (generated
 noise)      denoised)                   clean)       image!)
```

## The Math

**Forward Process** (no learning needed):
```
q(x_t | x_0) = N(x_t; √(ᾱ_t) · x_0, (1 - ᾱ_t)I)
```

**Training Objective** (simplified):
```
L = E[||ε - ε_θ(x_t, t)||²]
```
We train a neural network ε_θ to predict the noise that was added.

**Reverse Process** (generation):
```
p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), σ²_t I)
```

## Project Structure

```
diffusion-lab/
├── src/
│   ├── noise_scheduler.py    # Beta schedule and forward process
│   ├── unet.py               # U-Net denoising network
│   ├── sampler.py            # DDPM reverse process sampling
│   ├── dataset.py            # Data loading and transforms
│   └── visualization.py      # Plotting and visualization tools
├── configs/
│   └── default.yaml          # Training hyperparameters
├── train.py                  # Full training pipeline
├── inference.py              # Generate images from trained model
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
python train.py --dataset mnist --epochs 100
python inference.py --checkpoint checkpoints/best.pt --num_samples 16
```

## References

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) - Ho et al., 2020
- [Improved Denoising Diffusion](https://arxiv.org/abs/2102.09672) - Nichol & Dhariwal, 2021

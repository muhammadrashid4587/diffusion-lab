"""Generate images from a trained DDPM model."""

import argparse
import torch
from src.unet import UNet
from src.noise_scheduler import LinearNoiseScheduler
from src.sampler import DDPMSampler
from src.visualization import make_grid


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNet(in_channels=args.channels, base_channels=64, channel_mults=(1, 2, 4)).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint.get("ema", checkpoint.get("model")))

    scheduler = LinearNoiseScheduler(num_timesteps=args.timesteps, device=device)
    sampler = DDPMSampler(model, scheduler, device)

    print(f"Generating {args.num_samples} samples...")
    if args.method == "ddpm":
        samples = sampler.sample(args.num_samples, (args.channels, args.image_size, args.image_size))
    else:
        samples = sampler.sample_ddim(args.num_samples, (args.channels, args.image_size, args.image_size), num_inference_steps=args.ddim_steps)

    make_grid(samples, save_path=args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--method", choices=["ddpm", "ddim"], default="ddpm")
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--output", type=str, default="generated_samples.png")
    main(parser.parse_args())

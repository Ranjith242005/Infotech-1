
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dit.model import ActionConditionedDiT

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    ROOT / "checkpoints/worldforge_dit_normalized.pth",
    map_location=DEVICE,
    weights_only=False
)

model = ActionConditionedDiT(
    latent_channels=checkpoint["latent_channels"],
    context_frames=checkpoint["context_frames"],
    action_dim=checkpoint["action_dim"]
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

data = np.load(
    ROOT / "data/processed/bair_train_500_latents.npz"
)

latents = data["latents"].astype(np.float32)

mean = checkpoint["latent_mean"]
std = checkpoint["latent_std"]

context = torch.from_numpy(
    latents[0, :4]
).unsqueeze(0).to(DEVICE)

context = (context - mean) / std

action = torch.zeros(
    1, checkpoint["action_dim"],
    device=DEVICE
)

betas = torch.linspace(
    1e-4, 0.02, 1000, device=DEVICE
)

alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

timesteps = torch.linspace(
    999, 0, 50, device=DEVICE
).long()

with torch.inference_mode():

    noisy = torch.randn(
        1, 64, 16, 16,
        device=DEVICE
    )

    print("\nDIFFUSION TRAJECTORY DIAGNOSTIC")
    print("Initial noise std:", noisy.std().item())

    for index, timestep in enumerate(timesteps):

        t = timestep.expand(1)

        predicted_noise = model(
            context,
            noisy,
            t,
            action
        )

        alpha_bar = alpha_bars[timestep]

        if index + 1 < len(timesteps):
            previous_alpha = alpha_bars[timesteps[index + 1]]
        else:
            previous_alpha = torch.tensor(
                1.0, device=DEVICE
            )

        predicted_clean = (
            noisy
            - torch.sqrt(1.0 - alpha_bar) * predicted_noise
        ) / torch.sqrt(alpha_bar)

        noisy = (
            torch.sqrt(previous_alpha) * predicted_clean
            + torch.sqrt(1.0 - previous_alpha) * predicted_noise
        )

        if index % 5 == 0 or index == len(timesteps) - 1:

            print(
                f"Step {index + 1:02d}/50 | "
                f"Timestep {timestep.item():03d} | "
                f"Noisy std: {noisy.std().item():.4f} | "
                f"Clean std: {predicted_clean.std().item():.4f} | "
                f"Clean min: {predicted_clean.min().item():.2f} | "
                f"Clean max: {predicted_clean.max().item():.2f}"
            )

            if not torch.isfinite(noisy).all():
                print("Numerical instability detected!")
                break

print("\nTrajectory diagnostic completed.")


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

data = np.load(ROOT / "data/processed/bair_train_500_latents.npz")
latents = data["latents"].astype(np.float32)

mean = checkpoint["latent_mean"]
std = checkpoint["latent_std"]

context = torch.from_numpy(
    latents[0, :4]
).unsqueeze(0).to(DEVICE)

context = (context - mean) / std

target = torch.from_numpy(
    latents[0, 4]
).unsqueeze(0).to(DEVICE)

target = (target - mean) / std

action = torch.zeros(
    1, checkpoint["action_dim"], device=DEVICE
)

betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

print("\nPREDICTED NOISE MAGNITUDE DIAGNOSTIC")
print("Device:", DEVICE)

with torch.inference_mode():

    for timestep in [50, 250, 500, 750, 950, 999]:

        t = torch.tensor([timestep], device=DEVICE)

        noise = torch.randn_like(target)
        alpha_bar = alpha_bars[timestep]

        noisy = (
            torch.sqrt(alpha_bar) * target
            + torch.sqrt(1.0 - alpha_bar) * noise
        )

        predicted_noise = model(context, noisy, t, action)

        clean_estimate = (
            noisy - torch.sqrt(1.0 - alpha_bar) * predicted_noise
        ) / torch.sqrt(alpha_bar)

        print(f"\nTimestep: {timestep}")
        print(f"Actual noise std: {noise.std().item():.4f}")
        print(f"Predicted noise std: {predicted_noise.std().item():.4f}")
        print(f"Noisy latent std: {noisy.std().item():.4f}")
        print(f"Predicted clean std: {clean_estimate.std().item():.4f}")
        print(f"Predicted noise min: {predicted_noise.min().item():.4f}")
        print(f"Predicted noise max: {predicted_noise.max().item():.4f}")

print("\nDiagnostic completed.")

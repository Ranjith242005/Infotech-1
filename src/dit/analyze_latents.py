
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/bair_train_500_latents.npz"

data = np.load(DATA_PATH)

latents = data["latents"].astype(np.float32)

print("\nWORLD FORGE LATENT DISTRIBUTION ANALYSIS")

print("Latent shape:", latents.shape)
print("Overall mean:", latents.mean())
print("Overall std:", latents.std())
print("Overall min:", latents.min())
print("Overall max:", latents.max())

# Calculate statistics independently for each latent channel.
channel_means = latents.mean(axis=(0, 1, 3, 4))
channel_stds = latents.std(axis=(0, 1, 3, 4))

print("\nCHANNEL STATISTICS")

print("Channel mean minimum:", channel_means.min())
print("Channel mean maximum:", channel_means.max())

print("Channel std minimum:", channel_stds.min())
print("Channel std maximum:", channel_stds.max())

print("\nFIRST 10 CHANNELS")

for i in range(min(10, len(channel_means))):
    print(
        f"Channel {i:02d} | "
        f"Mean: {channel_means[i]:.6f} | "
        f"Std: {channel_stds[i]:.6f}"
    )

# Check for numerical problems.
print("\nDATA VALIDATION")

print("Contains NaN:", np.isnan(latents).any())
print("Contains Inf:", np.isinf(latents).any())
print("All finite:", np.isfinite(latents).all())

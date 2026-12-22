
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

data = np.load(
    ROOT / "data/processed/bair_train_500_latents.npz"
)

latents = data["latents"].astype(np.float32)

channel_means = latents.mean(axis=(0, 1, 3, 4))
channel_stds = latents.std(axis=(0, 1, 3, 4))
channel_mins = latents.min(axis=(0, 1, 3, 4))
channel_maxs = latents.max(axis=(0, 1, 3, 4))

print("\nWORLD FORGE CHANNEL HEALTH REPORT")

dead = np.where(channel_stds < 1e-6)[0]
low_variance = np.where(
    (channel_stds >= 1e-6) & (channel_stds < 0.01)
)[0]
active = np.where(channel_stds >= 0.01)[0]

print("Total channels:", len(channel_stds))
print("Inactive channels:", len(dead))
print("Low-variance channels:", len(low_variance))
print("Active channels:", len(active))

print("\nInactive channel indices:", dead.tolist())
print("Low-variance channel indices:", low_variance.tolist())

print("\nCHANNEL DETAILS")

for i in range(len(channel_stds)):
    print(
        f"Channel {i:02d} | "
        f"Mean: {channel_means[i]:.5f} | "
        f"Std: {channel_stds[i]:.5f} | "
        f"Min: {channel_mins[i]:.5f} | "
        f"Max: {channel_maxs[i]:.5f}"
    )

print("\nOVERALL CHANNEL STD PERCENTILES")

for percentile in [0, 10, 25, 50, 75, 90, 100]:
    value = np.percentile(channel_stds, percentile)
    print(f"{percentile}%: {value:.6f}")


from pathlib import Path
import sys
import numpy as np
import torch
import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dit.model import ActionConditionedDiT
from video_tokenizer import VideoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = ROOT / "checkpoints/worldforge_dit_normalized.pth"
LATENT_PATH = ROOT / "data/processed/bair_train_500_latents.npz"
OUTPUT_DIR = ROOT / "outputs/generated/sampling_experiment"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

checkpoint = torch.load(
    CHECKPOINT_PATH,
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

tokenizer = VideoTokenizer(latent_channels=64).to(DEVICE)
tokenizer.load_state_dict(
    torch.load(
        ROOT / "checkpoints/video_tokenizer.pth",
        map_location=DEVICE,
        weights_only=False
    )
)
tokenizer.eval()

data = np.load(LATENT_PATH)
latents = data["latents"].astype(np.float32)

mean = checkpoint["latent_mean"]
std = checkpoint["latent_std"]

context = torch.from_numpy(
    latents[0, :4]
).unsqueeze(0).to(DEVICE)

context = (context - mean) / std

action = torch.zeros(
    1, checkpoint["action_dim"], device=DEVICE
)

betas = torch.linspace(1e-4, 0.02, 1000, device=DEVICE)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

# Updated experimental starting timesteps
START_TIMESTEPS = [200, 150, 100, 50]
INFERENCE_STEPS = 50

# Same initial noise for a fair comparison.
generator = torch.Generator(device=DEVICE).manual_seed(42)

initial_noise = torch.randn(
    (1, 64, 16, 16),
    device=DEVICE,
    generator=generator
)


def generate(start_timestep):

    timesteps = torch.linspace(
        start_timestep, 0, INFERENCE_STEPS,
        device=DEVICE
    ).long()

    noisy = initial_noise.clone()

    with torch.inference_mode():

        for index, timestep in enumerate(timesteps):

            t = timestep.expand(1)

            predicted_noise = model(
                context, noisy, t, action
            )

            alpha_bar = alpha_bars[timestep]

            predicted_clean = (
                noisy
                - torch.sqrt(1.0 - alpha_bar) * predicted_noise
            ) / torch.sqrt(alpha_bar)

            if index + 1 < len(timesteps):
                previous_alpha = alpha_bars[timesteps[index + 1]]
            else:
                previous_alpha = torch.tensor(
                    1.0, device=DEVICE
                )

            noisy = (
                torch.sqrt(previous_alpha) * predicted_clean
                + torch.sqrt(1.0 - previous_alpha) * predicted_noise
            )

    generated_latent = noisy * std + mean

    return generated_latent


def save_video(latent, filename):

    with torch.inference_mode():

        decoded = tokenizer.decoder(latent)

        decoded = decoded.clamp(0, 1)
        decoded = decoded[0].permute(1, 2, 0).cpu().numpy()

        frame = (decoded * 255).astype(np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    output_path = OUTPUT_DIR / filename

    height, width = frame.shape[:2]

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (width, height)
    )

    writer.write(frame)
    writer.release()

    print("Saved:", output_path)


print("\nWORLD FORGE SAMPLING EXPERIMENT")
print("Device:", DEVICE)
print("Checkpoint:", CHECKPOINT_PATH)

with torch.inference_mode():

    for start_timestep in START_TIMESTEPS:

        print(f"\nTesting start timestep: {start_timestep}")

        generated = generate(start_timestep)

        print("Generated latent statistics:")
        print("Mean:", generated.mean().item())
        print("Std:", generated.std().item())
        print("Min:", generated.min().item())
        print("Max:", generated.max().item())

        filename = f"sampling_start_{start_timestep}.mp4"
        save_video(generated, filename)

print("\nSampling experiment completed.")

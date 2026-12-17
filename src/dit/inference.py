
from pathlib import Path
import argparse
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dit.model import ActionConditionedDiT
from video_tokenizer import VideoTokenizer


DIT_CHECKPOINT = ROOT / "checkpoints/worldforge_dit_context4.pth"
TOKENIZER_CHECKPOINT = ROOT / "checkpoints/video_tokenizer.pth"
LATENT_DATA = ROOT / "data/processed/bair_train_500_latents.npz"
OUTPUT_DIR = ROOT / "outputs/generated"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DIFFUSION_STEPS = 1000
INFERENCE_STEPS = 20

# Provisional controls, within the observed BAIR action ranges.
# These are not confirmed semantic equivalents of the original robot controls.
ACTIONS = {
    "IDLE":           [0.0, 0.0, 0.0, 0.0],
    "MOVE_FORWARD":   [0.05, 0.0, 0.0, 0.0],
    "MOVE_BACKWARD":  [-0.05, 0.0, 0.0, 0.0],
    "TURN_LEFT":      [0.0, -0.05, 0.0, 0.0],
    "TURN_RIGHT":     [0.0, 0.05, 0.0, 0.0],
}


def load_models():
    print("Loading WorldForge models...")
    print("Device:", DEVICE)

    dit_checkpoint = torch.load(
        DIT_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model = ActionConditionedDiT(
        latent_channels=dit_checkpoint["latent_channels"],
        context_frames=dit_checkpoint["context_frames"],
        action_dim=dit_checkpoint["action_dim"]
    ).to(DEVICE)

    model.load_state_dict(dit_checkpoint["model_state_dict"])
    model.eval()

    tokenizer = VideoTokenizer(
        latent_channels=dit_checkpoint["latent_channels"]
    ).to(DEVICE)

    tokenizer.load_state_dict(
        torch.load(
            TOKENIZER_CHECKPOINT,
            map_location=DEVICE,
            weights_only=True
        )
    )
    tokenizer.eval()

    print("DiT checkpoint loaded.")
    print("Tokenizer checkpoint loaded.")

    return model, tokenizer, dit_checkpoint


@torch.no_grad()
def generate_next_latent(model, context, action):
    """Generate one future latent using deterministic DDIM sampling."""

    batch_size = context.shape[0]

    noisy = torch.randn(
        batch_size, 64, 16, 16, device=DEVICE
    )

    betas = torch.linspace(
        1e-4, 0.02, DIFFUSION_STEPS, device=DEVICE
    )
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    timesteps = torch.linspace(
        DIFFUSION_STEPS - 1,
        0,
        INFERENCE_STEPS,
        device=DEVICE
    ).long()

    for index, timestep in enumerate(timesteps):
        t = timestep.expand(batch_size)

        predicted_noise = model(
            context,
            noisy,
            t,
            action
        )

        alpha_bar = alpha_bars[timestep]

        if index + 1 < len(timesteps):
            previous_timestep = timesteps[index + 1]
            previous_alpha_bar = alpha_bars[previous_timestep]
        else:
            previous_alpha_bar = torch.tensor(
                1.0, device=DEVICE
            )

        predicted_clean = (
            noisy - torch.sqrt(1.0 - alpha_bar) * predicted_noise
        ) / torch.sqrt(alpha_bar)

        noisy = (
            torch.sqrt(previous_alpha_bar) * predicted_clean
            + torch.sqrt(1.0 - previous_alpha_bar) * predicted_noise
        )

    return noisy


@torch.no_grad()
def decode_latent(tokenizer, latent):
    """Decode one latent into an RGB image."""

    image = tokenizer.decode(latent)
    image = image.clamp(0, 1)

    image = (
        image[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255.0
    )

    return image.astype(np.uint8)


def generate_video(action_name, frame_count):
    model, tokenizer, checkpoint = load_models()

    print("\nLoading initial latent context...")

    data = np.load(LATENT_DATA)
    latents = data["latents"]

    if latents.ndim != 5 or latents.shape[1] < 4:
        raise ValueError(
            f"Unexpected latent dataset shape: {latents.shape}"
        )

    context = torch.from_numpy(
        latents[0, :4].astype(np.float32)
    ).unsqueeze(0).to(DEVICE)

    action = torch.tensor(
        ACTIONS[action_name],
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"worldforge_{action_name.lower()}.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (64, 64)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output video.")

    print("Initial context:", tuple(context.shape))
    print("Action:", action_name, ACTIONS[action_name])
    print("Generating", frame_count, "future frames...")

    try:
        for index in range(frame_count):
            next_latent = generate_next_latent(
                model, context, action
            )

            rgb_frame = decode_latent(tokenizer, next_latent)

            bgr_frame = cv2.cvtColor(
                rgb_frame, cv2.COLOR_RGB2BGR
            )
            writer.write(bgr_frame)

            # Retain the latest four frames for autoregressive generation.
            context = torch.cat(
                [context[:, 1:], next_latent.unsqueeze(1)],
                dim=1
            )

            if (index + 1) % 5 == 0:
                print(f"Generated {index + 1}/{frame_count} frames")

    finally:
        writer.release()

    print("\nGENERATION COMPLETE")
    print("Video:", output_path)
    print("Frames:", frame_count)
    print("Checkpoint epochs:", checkpoint["epochs"])
    print("Training loss:", checkpoint["loss_history"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action",
        choices=list(ACTIONS.keys()),
        default="IDLE"
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=10
    )

    args = parser.parse_args()

    generate_video(args.action, args.frames)

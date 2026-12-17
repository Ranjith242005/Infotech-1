
from pathlib import Path
import sys
import argparse

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dit.model import ActionConditionedDiT
from video_tokenizer import VideoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DIT_PATH = ROOT / "checkpoints/worldforge_dit_normalized.pth"
TOKENIZER_PATH = ROOT / "checkpoints/video_tokenizer.pth"
LATENT_PATH = ROOT / "data/processed/bair_train_500_latents.npz"
OUTPUT_DIR = ROOT / "outputs/generated"

DIFFUSION_STEPS = 1000
INFERENCE_STEPS = 50

ACTIONS = {
    "IDLE": [0.0, 0.0, 0.0, 0.0],
    "MOVE_FORWARD": [0.05, 0.0, 0.0, 0.0],
    "MOVE_BACKWARD": [-0.05, 0.0, 0.0, 0.0],
    "TURN_LEFT": [0.0, -0.05, 0.0, 0.0],
    "TURN_RIGHT": [0.0, 0.05, 0.0, 0.0],
}


def load_models():
    print("Loading normalized WorldForge models...")
    print("Device:", DEVICE)

    checkpoint = torch.load(
        DIT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if not checkpoint.get("normalized", False):
        raise ValueError("Checkpoint is not normalized.")

    model = ActionConditionedDiT(
        latent_channels=checkpoint["latent_channels"],
        context_frames=checkpoint["context_frames"],
        action_dim=checkpoint["action_dim"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = VideoTokenizer(
        latent_channels=checkpoint["latent_channels"]
    ).to(DEVICE)

    tokenizer.load_state_dict(
        torch.load(
            TOKENIZER_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )
    tokenizer.eval()

    mean = checkpoint["latent_mean"]
    std = checkpoint["latent_std"]

    print("Normalized DiT loaded.")
    print("Tokenizer loaded.")
    print("Latent mean:", mean)
    print("Latent std:", std)

    return model, tokenizer, checkpoint


@torch.inference_mode()
def generate_next_latent(model, context, action, checkpoint):

    batch_size = context.shape[0]

    noisy = torch.randn(
        batch_size, 64, 16, 16,
        device=DEVICE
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
            previous_alpha = alpha_bars[previous_timestep]
        else:
            previous_alpha = torch.tensor(1.0, device=DEVICE)

        predicted_clean = (
            noisy - torch.sqrt(1.0 - alpha_bar) * predicted_noise
        ) / torch.sqrt(alpha_bar)

        noisy = (
            torch.sqrt(previous_alpha) * predicted_clean
            + torch.sqrt(1.0 - previous_alpha) * predicted_noise
        )

    mean = checkpoint["latent_mean"]
    std = checkpoint["latent_std"]

    # Convert normalized latent back to original tokenizer scale.
    return noisy * std + mean


@torch.inference_mode()
def decode_frame(tokenizer, latent):

    image = tokenizer.decode(latent).clamp(0, 1)

    image = (
        image[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255
    )

    return image.astype(np.uint8)


def generate_video(action_name, frame_count):

    model, tokenizer, checkpoint = load_models()

    data = np.load(LATENT_PATH)
    latents = data["latents"].astype(np.float32)

    mean = checkpoint["latent_mean"]
    std = checkpoint["latent_std"]

    context = torch.from_numpy(
        latents[0, :4]
    ).unsqueeze(0).to(DEVICE)

    # Normalize initial context before feeding it to the model.
    context = (context - mean) / std

    action = torch.tensor(
        ACTIONS[action_name],
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / (
        f"worldforge_normalized_{action_name.lower()}.mp4"
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (64, 64)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output video.")

    print("Initial normalized context:", tuple(context.shape))
    print("Action:", action_name)
    print("Generating", frame_count, "frames...")

    try:
        for index in range(frame_count):

            normalized_latent = generate_next_latent(
                model,
                context,
                action,
                checkpoint
            )

            # Convert the predicted latent back to normalized scale
            # for the next autoregressive context window.
            next_normalized = (
                normalized_latent - mean
            ) / std

            rgb_frame = decode_frame(
                tokenizer,
                normalized_latent
            )

            bgr_frame = cv2.cvtColor(
                rgb_frame,
                cv2.COLOR_RGB2BGR
            )

            writer.write(bgr_frame)

            context = torch.cat(
                [
                    context[:, 1:],
                    next_normalized.unsqueeze(1)
                ],
                dim=1
            )

            if (index + 1) % 5 == 0:
                print(f"Generated {index + 1}/{frame_count}")

    finally:
        writer.release()

    print("\nNORMALIZED GENERATION COMPLETE")
    print("Output:", output_path)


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

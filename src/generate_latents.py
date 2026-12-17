from pathlib import Path

import numpy as np
import torch

from video_tokenizer import VideoTokenizer


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "bair_train_500.npz"
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "video_tokenizer.pth"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "bair_train_500_latents.npz"

BATCH_SIZE = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    print("Device:", device)
    print("Loading BAIR dataset...")

    dataset = np.load(DATA_PATH)

    frames = dataset["frames"]
    actions = dataset["actions"]

    print("Frames shape:", frames.shape)
    print("Actions shape:", actions.shape)

    model = VideoTokenizer(latent_channels=64).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    sequence_count, frame_count = frames.shape[:2]
    latent_sequences = []

    print("Encoding video sequences...")

    with torch.inference_mode():
        for sequence_index in range(sequence_count):
            sequence_latents = []

            for start in range(0, frame_count, BATCH_SIZE):
                batch = frames[
                    sequence_index,
                    start:start + BATCH_SIZE
                ]

                batch = torch.from_numpy(
                    np.ascontiguousarray(batch)
                ).float()

                if batch.max() > 1:
                    batch = batch / 255.0

                batch = batch.permute(0, 3, 1, 2).to(device)

                latents = model.encode(batch)

                sequence_latents.append(
                    latents.cpu().numpy().astype(np.float32)
                )

            latent_sequences.append(
                np.concatenate(sequence_latents, axis=0)
            )

            if (sequence_index + 1) % 25 == 0:
                print(
                    f"Encoded {sequence_index + 1}/{sequence_count} sequences"
                )

    latent_sequences = np.stack(latent_sequences)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        latents=latent_sequences,
        actions=actions
    )

    print("\nLATENT GENERATION COMPLETE")
    print("Latents shape:", latent_sequences.shape)
    print("Actions shape:", actions.shape)
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
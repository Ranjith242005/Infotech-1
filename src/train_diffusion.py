
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model import ActionConditionedDiT
from video_tokenizer import VideoTokenizer


# ---------------- CONFIGURATION ----------------

DATA_PATH = "data/processed/bair_train_500.npz"
TOKENIZER_PATH = "checkpoints/video_tokenizer.pth"
OUTPUT_PATH = "checkpoints/worldforge_dit_train500_prototype.pth"

BATCH_SIZE = 2
EPOCHS = 1
LEARNING_RATE = 1e-4
DIFFUSION_STEPS = 1000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- DATASET ----------------

class BAIRPairDataset(Dataset):
    def __init__(self, data_path):
        data = np.load(data_path)

        self.frames = data["frames"]
        self.actions = data["actions"]

        if len(self.frames) != len(self.actions):
            raise ValueError("Frame and action counts do not match.")

        self.sequence_length = self.frames.shape[1]

        print("Loaded frames:", self.frames.shape)
        print("Loaded actions:", self.actions.shape)

    def __len__(self):
        return len(self.frames) * (self.sequence_length - 1)

    def __getitem__(self, index):
        sequence_index = index // (self.sequence_length - 1)
        frame_index = index % (self.sequence_length - 1)

        previous_frame = self.frames[sequence_index, frame_index]
        next_frame = self.frames[sequence_index, frame_index + 1]
        action = self.actions[sequence_index, frame_index]

        previous_frame = torch.from_numpy(
            previous_frame.copy()
        ).permute(2, 0, 1).float() / 255.0

        next_frame = torch.from_numpy(
            next_frame.copy()
        ).permute(2, 0, 1).float() / 255.0

        action = torch.from_numpy(action.copy()).float()

        return previous_frame, next_frame, action


# ---------------- LOAD TOKENIZER ----------------

def load_tokenizer():
    tokenizer = VideoTokenizer(latent_channels=64).to(DEVICE)

    checkpoint = torch.load(
        TOKENIZER_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    tokenizer.load_state_dict(checkpoint)
    tokenizer.eval()

    for parameter in tokenizer.parameters():
        parameter.requires_grad = False

    print("Video tokenizer loaded successfully.")

    return tokenizer


# ---------------- DIFFUSION SCHEDULE ----------------

betas = torch.linspace(
    1e-4,
    0.02,
    DIFFUSION_STEPS,
    device=DEVICE
)

alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)


def add_noise(clean_latents, timesteps):
    noise = torch.randn_like(clean_latents)

    alpha_bar = alpha_bars[timesteps].view(-1, 1, 1, 1)

    noisy_latents = (
        torch.sqrt(alpha_bar) * clean_latents
        + torch.sqrt(1.0 - alpha_bar) * noise
    )

    return noisy_latents, noise


# ---------------- TRAINING ----------------

def train():
    print("Using device:", DEVICE)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    dataset = BAIRPairDataset(DATA_PATH)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    tokenizer = load_tokenizer()

    model = ActionConditionedDiT(
        latent_channels=64,
        action_dim=4,
        hidden_dim=128,
        depth=4,
        num_heads=4,
        patch_size=2
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.MSELoss()

    print("\nStarting WorldForge diffusion training...")
    print("Training sequences:", len(dataset.frames))
    print("Training pairs:", len(dataset))
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    loss_history = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_index, (previous, target, actions) in enumerate(loader):

            previous = previous.to(DEVICE)
            target = target.to(DEVICE)
            actions = actions.to(DEVICE)

            # Encode frames into latent representations.
            with torch.no_grad():
                previous_latents = tokenizer.encode(previous)
                target_latents = tokenizer.encode(target)

            # Select random diffusion timesteps.
            timesteps = torch.randint(
                0,
                DIFFUSION_STEPS,
                (previous.shape[0],),
                device=DEVICE
            )

            # Add noise to target latents.
            noisy_latents, noise = add_noise(
                target_latents,
                timesteps
            )

            optimizer.zero_grad(set_to_none=True)

            # Predict noise using previous frame and action.
            predicted_noise = model(
                previous_latents,
                noisy_latents,
                timesteps,
                actions
            )

            loss = criterion(predicted_noise, noise)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()

            if (batch_index + 1) % 200 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_index + 1}/{len(loader)} | "
                    f"Loss: {loss.item():.6f}"
                )

        average_loss = total_loss / len(loader)
        loss_history.append(average_loss)

        print(
            f"\nEpoch {epoch + 1} completed | "
            f"Average Loss: {average_loss:.6f}"
        )

    # ---------------- SAVE LOSS HISTORY ----------------

    np.save(
        "outputs/diffusion_loss_history_train500.npy",
        np.array(loss_history)
    )

    print("Loss history saved successfully.")

    # ---------------- SAVE MODEL ----------------

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epochs": EPOCHS,
            "diffusion_steps": DIFFUSION_STEPS,
            "latent_channels": 64,
            "action_dim": 4,
            "training_data": "BAIR 500 training sequences",
            "tokenizer_note": "Existing tokenizer checkpoint; trained previously on a small test-split sample",
            "loss_history": loss_history
        },
        OUTPUT_PATH
    )

    print("\nTraining completed!")
    print("Checkpoint saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    train()

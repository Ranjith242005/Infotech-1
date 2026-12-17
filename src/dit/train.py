from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dit.dataset import WorldForgeDataset
from dit.model import ActionConditionedDiT


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/bair_train_500_latents.npz"
OUTPUT_PATH = ROOT / "checkpoints/worldforge_dit_context4.pth"
LOSS_PATH = ROOT / "outputs/worldforge_dit_context4_loss.npy"

BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 1e-4
DIFFUSION_STEPS = 1000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train():
    print("WorldForge Context-4 DiT Training")
    print("Device:", DEVICE)

    dataset = WorldForgeDataset(DATA_PATH, context_frames=4)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    model = ActionConditionedDiT(
        latent_channels=64,
        context_frames=4,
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

    betas = torch.linspace(
        1e-4, 0.02, DIFFUSION_STEPS, device=DEVICE
    )
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    loss_history = []

    print("Training samples:", len(dataset))
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_index, (context, actions, target) in enumerate(loader):
            context = context.to(DEVICE, non_blocking=True)
            actions = actions.to(DEVICE, non_blocking=True)
            target = target.to(DEVICE, non_blocking=True)

            timesteps = torch.randint(
                0, DIFFUSION_STEPS,
                (target.shape[0],),
                device=DEVICE
            )

            noise = torch.randn_like(target)

            alpha_bar = alpha_bars[timesteps].view(-1, 1, 1, 1)

            noisy_target = (
                torch.sqrt(alpha_bar) * target
                + torch.sqrt(1.0 - alpha_bar) * noise
            )

            optimizer.zero_grad(set_to_none=True)

            predicted_noise = model(
                context,
                noisy_target,
                timesteps,
                actions
            )

            loss = criterion(predicted_noise, noise)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()
            total_loss += loss.item()

            if (batch_index + 1) % 250 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_index + 1}/{len(loader)} | "
                    f"Loss: {loss.item():.6f}"
                )

        average_loss = total_loss / len(loader)
        loss_history.append(average_loss)

        print(
            f"Epoch {epoch + 1} completed | "
            f"Average loss: {average_loss:.6f}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOSS_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epochs": EPOCHS,
        "diffusion_steps": DIFFUSION_STEPS,
        "latent_channels": 64,
        "context_frames": 4,
        "action_dim": 4,
        "training_samples": len(dataset),
        "loss_history": loss_history
    }, OUTPUT_PATH)

    np.save(LOSS_PATH, np.array(loss_history))

    print("\nTRAINING COMPLETE")
    print("Loss history:", loss_history)
    print("Checkpoint:", OUTPUT_PATH)
    print("Loss file:", LOSS_PATH)


if __name__ == "__main__":
    train()

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from video_tokenizer import VideoTokenizer

DATA_PATH = "data/processed/bair_test_sequences.npz"
OUTPUT_DIR = "checkpoints"
EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)
print("Loading BAIR frames...")

data = np.load(DATA_PATH)
frames = data["frames"]

# Use a small subset for the first pipeline test.
frames = frames[:32].reshape(-1, 64, 64, 3)

# Convert NHWC uint8 images to NCHW float32 tensors.
frames = torch.from_numpy(frames.copy())
frames = frames.permute(0, 3, 1, 2).float() / 255.0

dataset = TensorDataset(frames)
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

model = VideoTokenizer(latent_channels=64).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE
)
criterion = nn.MSELoss()

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Training tokenizer...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for (batch,) in loader:
        batch = batch.to(device)

        optimizer.zero_grad(set_to_none=True)

        reconstructed, latents = model(batch)
        loss = criterion(reconstructed, batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Reconstruction loss: {average_loss:.6f}"
    )

torch.save(
    model.state_dict(),
    os.path.join(OUTPUT_DIR, "video_tokenizer.pth")
)

print("\nTokenizer training completed.")
print("Saved: checkpoints/video_tokenizer.pth")

